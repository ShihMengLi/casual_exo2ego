#!/usr/bin/env python3
"""Project exo depth into EgoHTR ego cameras and export matching ego/exo RGB."""

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from EgoX.datasets.egohtr.depth_estimation.depth_io import CALIBRATION_FILENAMES, load_depth
from EgoX.datasets.egohtr.depth_estimation.export_depth import (
    DEFAULT_PINHOLE_ROOT, PINHOLE_SETTING, discover_clips, load_calibration, resize_intrinsics,
)
from EgoX.datasets.egohtr.depth_estimation.subject_crop import crop_intrinsics
from EgoX.datasets.egohtr.ego_projection.ego_boundary import OutwardFeather
from EgoX.datasets.egohtr.ego_projection import fisheye_refresh
from EgoX.datasets.egohtr.fisheye_camera import PARAMETER_ORDER, fisheye_intrinsics
from EgoX.datasets.egohtr.pinhole_rectification.boundary import reconstruct_mapping
from pi3.utils.geometry import depthmap_to_absolute_camera_coordinates

HERE = Path(__file__).resolve().parent
SCHEMA = "egohtr_exo_to_ego_v2"
LEGACY_SCHEMA = "egohtr_exo_to_rectified_ego_v1"
DEPTH_SCHEMAS = ("egohtr_pi3x_exo_depth_v1", "egohtr_pi3x_exo_depth_v2")
EGO_SETTINGS = ("fisheye", "pinhole_crop", "pinhole_full")
EGO_EXCLUSION_REFERENCE_HW = (448, 448)
DEPTH_INTERPOLATION_MODES = {"bilinear": "bilinear", "nearest": "nearest-exact"}


def read_json(path):
    return json.loads(Path(path).read_text())


def discover_depth_clips(root, selections=None):
    """Discover completed depth exports, excluding auxiliary and staging outputs."""
    if selections:
        # Explicit selections must still fail validation if missing or invalid.
        return discover_clips(root, selections)
    clips = []
    for path in sorted(root.glob("*/*/metadata.json")):
        directory = path.parent
        if any(part.startswith(".") for part in directory.relative_to(root).parts):
            continue
        meta = read_json(path)
        if not isinstance(meta, dict) or meta.get("schema") not in DEPTH_SCHEMAS:
            print(f"Skipping non-depth metadata: {directory}", flush=True)
            continue
        if not meta.get("complete"):
            print(f"Skipping incomplete depth export: {directory}", flush=True)
            continue
        clips.append(directory)
    if not clips:
        raise ValueError(f"No completed depth clips in {root}")
    return clips


def partition_clips(clips, root, num_workers, worker_id):
    """Assign each clip to one worker independently of discovery order or root."""
    assigned = [path for path in clips if int.from_bytes(
        hashlib.sha256(path.relative_to(root).as_posix().encode()).digest()[:8], "big"
    ) % num_workers == worker_id]
    print(f"Worker {worker_id}/{num_workers}: {len(assigned)} of {len(clips)} clips", flush=True)
    return assigned


def load_target_camera(prepared_dir, setting, meta, poses, image_hw, *, view="ego_cam0"):
    """Load a setting's saved camera and authoritative binary support mask."""
    view_index = {"ego_cam0": 0, "exo_cam0": 1}[view]
    directory = prepared_dir / view / setting
    report = read_json(directory / "report.json")
    model = "FISHEYE624" if setting == "fisheye" else "pinhole"
    if report.get("camera_setting") != setting or report.get("camera_model") != model:
        raise ValueError(f"Unexpected target camera setting/model: {directory}")
    n = meta["num_frames"]
    Ks = np.loadtxt(directory / "intrinsics.txt").reshape(n, 3, 3)
    w2cs = np.loadtxt(directory / "extrinsics.txt").reshape(n, 4, 4)
    if (not np.isfinite(Ks).all() or not np.allclose(Ks, report["intrinsics"], atol=1e-6, rtol=1e-7)
            or not np.allclose(w2cs, np.linalg.inv(poses[:, view_index]), atol=1e-5, rtol=1e-6)):
        raise ValueError(f"Target calibration disagrees with report or {view} poses: {directory}")
    native_hw = tuple(report["output_image_size_wh"][::-1])
    mask_path = directory / "valid_mask.png"
    if not mask_path.is_file():
        raise FileNotFoundError(f"Missing target valid mask: {mask_path}")
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != native_hw or not np.isin(mask, [0, 255]).all():
        raise ValueError(f"Expected a binary mask matching the target camera: {mask_path}")
    # INTER_NEAREST_EXACT follows the same half-pixel centers as intrinsics/RGB.
    mask = cv2.resize(mask, image_hw[::-1], interpolation=cv2.INTER_NEAREST_EXACT) == 255
    params, max_solid_angle_rad = None, None
    if setting == "fisheye":
        max_solid_angle_rad = validate_fisheye_max_solid_angle(report.get("source_max_solid_angle_rad"))
        distortion = read_json(directory / "distortion.json")
        if ("max_solid_angle_rad" in distortion
                and distortion["max_solid_angle_rad"] != max_solid_angle_rad):
            raise ValueError(f"Fisheye angular limit disagrees with camera report: {directory}")
        records = distortion["frames"]
        if (distortion.get("model") != model or distortion.get("parameter_order") != PARAMETER_ORDER
                or distortion.get("image_size_wh") != list(native_hw[::-1])
                or [row["source_frame_id"] for row in records] != meta["source_frame_ids"]):
            raise ValueError(f"Fisheye distortion calibration/timeline mismatch: {directory}")
        params = np.asarray([row["projection_params"] for row in records], dtype=np.float64)
        if (params.shape != (n, 15) or not np.isfinite(params).all() or np.any(params[:, 0] <= 0)
                or not np.allclose(params, report["projection_params"], atol=1e-7, rtol=0)
                or not np.allclose(Ks, np.stack([fisheye_intrinsics(p) for p in params]), atol=1e-7, rtol=0)):
            raise ValueError(f"Fisheye parameters disagree with target intrinsics/report: {directory}")
        sy, sx = np.asarray(image_hw) / native_hw
        if not np.isclose(sx, sy):
            raise ValueError("FISHEYE624 requires equal horizontal and vertical resize scales")
        params[:, 0] *= sx
        params[:, 1:3] = (params[:, 1:3] + .5) * sx - .5
    return {"setting": setting, "directory": directory, "report": report, "model": model,
            "Ks": resize_intrinsics(Ks, native_hw, image_hw), "w2cs": w2cs.astype(np.float32),
            "valid_mask": mask, "params": params, "mask_path": mask_path,
            "max_solid_angle_rad": max_solid_angle_rad}


def load_inputs(directory, pinhole_root=None, ffmpeg="ffmpeg"):
    meta = read_json(directory / "metadata.json")
    if (meta.get("schema") not in DEPTH_SCHEMAS
            or not meta.get("complete") or meta.get("depth_definition") != "camera-space Z"
            or meta.get("length_unit") != "meter" or meta.get("extrinsics") != "world_to_camera"
            or meta.get("output_view") != "exo_cam0"):
        raise ValueError(f"Expected completed metric exo Z depth: {directory}")
    if meta.get("pinhole_camera_setting", PINHOLE_SETTING) != PINHOLE_SETTING:
        raise ValueError(f"Expected {PINHOLE_SETTING} depth calibration: {directory}")
    native = meta.get("depth_storage", {}).get("format") == "ffv1"
    calibration_files = {
        "intrinsics": directory / CALIBRATION_FILENAMES["native_intrinsics" if native else "intrinsics"],
        "extrinsics": directory / CALIBRATION_FILENAMES["extrinsics"],
    }
    for path in calibration_files.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing pinhole_crop depth calibration: {path}")
    pinhole_root = Path(pinhole_root or DEFAULT_PINHOLE_ROOT).expanduser().resolve()
    prepared_dir = pinhole_root / directory.parent.name / directory.name
    prepared, source_meta, source, poses, Ks = load_calibration(prepared_dir, pinhole_root)
    if Path(meta["source_clip"]).resolve() != source:
        raise ValueError("Depth and prepared cameras refer to different source clips")
    for key in ("num_frames", "fps", "source_frame_ids", "timestamps_ns", "world_frame",
                "length_unit", "extrinsics", "camera_axes"):
        if meta[key] != prepared[key] or meta[key] != source_meta[key]:
            raise ValueError(f"Depth and prepared/source {key} disagree")
    if not meta["camera_axes"].startswith("opencv:"):
        raise ValueError("Expected upright OpenCV camera axes")

    depth = load_depth(directory, native=native, ffmpeg=ffmpeg)
    n = meta["num_frames"]
    if depth.ndim != 3 or depth.shape[0] != n or min(depth.shape) < 1:
        raise ValueError("Depth dimensions disagree with the camera timeline")
    depth_Ks = np.loadtxt(calibration_files["intrinsics"]).reshape(n, 3, 3)
    depth_w2cs = np.loadtxt(calibration_files["extrinsics"]).reshape(n, 4, 4)
    exo_hw = prepared["views"]["exo_cam0"]["output_image_size_wh"][::-1]
    expected_Ks = resize_intrinsics(Ks[:, 1], exo_hw, depth.shape[1:])
    if (not np.allclose(depth_Ks, expected_Ks, atol=1e-4, rtol=1e-6)
            or not np.allclose(depth_w2cs, np.linalg.inv(poses[:, 1]), atol=1e-5, rtol=0)):
        raise ValueError("Saved depth calibration disagrees with the prepared exo camera")
    meta = {**meta, "depth_calibration_files": {key: str(path.resolve()) for key, path in calibration_files.items()}}
    return meta, prepared, source, prepared_dir, depth, depth_Ks, poses, Ks


def load_crop_inputs(directory, meta, prepared, poses, Ks, ffmpeg="ffmpeg"):
    """Validate the saved crop timeline and cameras before placing its metric Z."""
    crop = meta.get("cropped_exo")
    if not crop or crop.get("output_view") != "exo_cam0_crop" or crop.get("source_view") != "exo_cam0":
        raise ValueError("Combined depth requires an export made with --subject-crop")
    paths = {}
    for key in ("crop_boxes", "intrinsics", "extrinsics"):
        name = crop.get(key)
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError(f"Expected a local crop {key} filename")
        paths[key] = directory / name
    info = read_json(paths["crop_boxes"])
    source_wh = prepared["views"]["exo_cam0"]["output_image_size_wh"]
    n = meta["num_frames"]
    if (info.get("schema") != "egohtr_per_frame_subject_crops_v1" or info.get("source_view") != "exo_cam0"
            or info.get("source_image_size_wh") != source_wh or crop.get("source_image_size_wh") != source_wh):
        raise ValueError("Crop coordinates disagree with the prepared rectified exo image")
    for key in ("source_frame_ids", "timestamps_ns"):
        if info.get(key) != meta[key]:
            raise ValueError(f"Crop {key} disagree with the depth timeline")
    frames = info.get("frames")
    if not isinstance(frames, list) or len(frames) != n:
        raise ValueError("Crop rectangles disagree with the frame count")
    boxes = np.asarray([row["crop_xyxy"] for row in frames])
    w, h = source_wh
    if (boxes.shape != (n, 4) or boxes.dtype.kind not in "iu"
            or np.any(boxes[:, :2] < 0) or np.any(boxes[:, 2:] > [w, h])
            or np.any(boxes[:, 2:] <= boxes[:, :2])
            or np.any(boxes[:, 2] - boxes[:, 0] != boxes[:, 3] - boxes[:, 1])):
        raise ValueError("Expected in-bounds integer square crop rectangles with exclusive upper bounds")
    crop_wh = info.get("output_image_size_wh")
    if (not isinstance(crop_wh, list) or len(crop_wh) != 2
            or any(type(x) is not int or x < 1 for x in crop_wh) or crop_wh[0] != crop_wh[1]
            or crop.get("inference_image_size_wh") != crop_wh or crop.get("output_image_size_wh") != crop_wh
            or crop.get("depth_shape") != [n, *crop_wh[::-1]]
            or np.any(boxes[:, 2] - boxes[:, 0] < crop_wh[0])):
        raise ValueError("Crop depth dimensions disagree with its saved pixel grid")
    crop_Ks = np.loadtxt(paths["intrinsics"]).reshape(n, 3, 3)
    crop_w2cs = np.loadtxt(paths["extrinsics"]).reshape(n, 4, 4)
    expected_Ks = np.stack([crop_intrinsics(K, box, crop_wh[0]) for K, box in zip(Ks[:, 1], boxes)])
    if (not np.allclose(crop_Ks, expected_Ks, atol=1e-4, rtol=1e-6)
            or not np.allclose(crop_w2cs, np.linalg.inv(poses[:, 1]), atol=1e-5, rtol=0)):
        raise ValueError("Saved crop calibration disagrees with its rectangle or full exo camera")
    depth = load_depth(directory, view="exo_cam0_crop", native=True, ffmpeg=ffmpeg)
    if (list(depth.shape) != crop["depth_shape"] or not np.isfinite(depth).all() or np.any(depth <= 0)):
        raise ValueError("Expected finite positive metric crop depth on its saved grid")
    return depth, boxes, info


def resize_source_depth(depth, image_hw, interpolation="bilinear"):
    """Resize metric Z using the same half-pixel centers as RGB/K.

    Nearest uses nearest-exact so noninteger scale factors select the nearest
    source pixel center without blending foreground and background depths.
    """
    mode = DEPTH_INTERPOLATION_MODES[interpolation]
    if tuple(depth.shape) == tuple(image_hw):
        return depth
    return torch.nn.functional.interpolate(
        depth[None, None], size=tuple(image_hw), mode=mode,
        align_corners=False if interpolation == "bilinear" else None,
    )[0, 0]


def combine_source_depth(full_depth, crop_depth, box, interpolation="bilinear"):
    """Replace exactly one source rectangle; preserve the original for comparison."""
    x0, y0, x1, y1 = map(int, box)
    h, w = full_depth.shape
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h and x1-x0 == y1-y0):
        raise ValueError("Crop rectangle must be square and inside the source depth grid")
    resized = resize_source_depth(crop_depth, (y1-y0, x1-x0), interpolation)
    original = full_depth[y0:y1, x0:x1]
    valid = torch.isfinite(original) & (original > 0) & torch.isfinite(resized) & (resized > 0)
    difference = torch.abs(resized - original)
    # Compare both estimates at the same pixels along the crop perimeter. This
    # measures disagreement, not a calibrated error against ground-truth depth.
    boundary = torch.zeros_like(valid)
    boundary[[0, -1], :] = True
    boundary[:, [0, -1]] = True
    boundary &= valid
    diagnostics = {
        "crop_side_px": x1-x0,
        "mean_abs_depth_difference_m": float(difference[valid].mean()) if bool(valid.any()) else None,
        "boundary_mean_abs_depth_difference_m": float(difference[boundary].mean()) if bool(boundary.any()) else None,
        "boundary_max_abs_depth_difference_m": float(difference[boundary].max()) if bool(boundary.any()) else None,
    }
    combined = full_depth.clone()
    combined[y0:y1, x0:x1] = resized
    return combined, diagnostics


def source_pixel_radius_m(source_z, source_K, radius_source_px):
    """Approximate a source pixel cone's radius at its measured camera-space Z.

    The radius is specified on the RGB/depth sampling grid, whose intrinsics
    must be supplied here. It grows linearly with source Z. We use a circular
    cross-section and later render an ego-facing disk, without surface normals
    or the elliptical footprint caused by a change in viewing angle.
    """
    source_focal = torch.sqrt(source_K[0, 0] * source_K[1, 1])
    return radius_source_px * source_z / source_focal


def world_radius_pixels(z, K, radius_m):
    """Project a camera-facing metric disk using target-camera Z and focal length.

    Rectified EgoHTR views have fx == fy. The geometric mean preserves disk
    area when a caller supplies unequal focal lengths (a circular approximation
    to the resulting ellipse). These are splats, not rendered 3D spheres.
    radius_m may be a scalar or a tensor matching z (source-cone mode).
    """
    focal = torch.sqrt(K[0, 0] * K[1, 1])
    return focal * radius_m / z.clamp_min(1e-8)


def project_pinhole(world_points, w2c, K, image_hw, point_radius_m=None):
    """Return pixels, camera Z and center validity, independently of splat radius."""
    camera_points = world_points @ w2c[:3, :3].T + w2c[:3, 3]
    z = camera_points[..., 2]
    pixels_h = camera_points @ K.T
    uv = pixels_h[..., :2] / z.clamp_min(1e-8)[..., None]
    h, w = image_hw
    valid = torch.isfinite(camera_points).all(-1) & torch.isfinite(uv).all(-1) & (z > 1e-8)
    valid &= (uv[..., 0] >= 0) & (uv[..., 0] < w)
    valid &= (uv[..., 1] >= 0) & (uv[..., 1] < h)
    return uv, z, valid


def fisheye_pixels_and_scale(camera_points, params, *, pinhole_weight=0., focal_xy=None):
    """Torch FISHEYE624 pixels and local area-equivalent disk scale (px/m).

    The analytic XY Jacobian includes radial, tangential and thin-prism terms.
    sqrt(abs(det(J))) approximates a camera-facing disk's projected ellipse by
    an equal-area circle, matching sqrt(fx*fy)/Z for a pinhole camera.
    Optional pinhole_weight blends the radial map into tan(theta), fading
    tangential/prism distortion. Zero preserves the calibrated fisheye exactly.
    """
    z = camera_points[..., 2].clamp_min(1e-8)
    xy = camera_points[..., :2] / z[..., None]
    r2 = xy.square().sum(-1)
    r = r2.clamp_min(1e-12).sqrt()
    theta = r.atan()
    radial = torch.ones_like(r)
    derivative = torch.ones_like(r)
    for i in range(6):
        term = params[3 + i] * theta.pow(2 * i + 2)
        radial = radial + term
        derivative = derivative + (2 * i + 3) * term
    g = theta * radial
    a = g / r
    da_over_r = torch.where(r2 > 1e-6, (derivative * r / (1 + r2) - g) / r.pow(3),
                            2 * (params[3] - 1 / 3))
    a = (1-pinhole_weight)*a+pinhole_weight
    da_over_r = (1-pinhole_weight)*da_over_r
    eye = torch.eye(2, dtype=xy.dtype, device=xy.device)
    jac_radial = a[..., None, None] * eye + da_over_r[..., None, None] * xy[..., :, None] * xy[..., None, :]
    distorted = xy * a[..., None]
    d2 = distorted.square().sum(-1)
    p = params[9:11]*(1-pinhole_weight)
    linear, quadratic = params[[11, 13]]*(1-pinhole_weight), params[[12, 14]]*(1-pinhole_weight)
    factor = 1 + 2 * (distorted * p).sum(-1)
    out = (distorted * factor[..., None] + d2[..., None] * p
           + d2[..., None] * linear + d2.square()[..., None] * quadratic)
    jac_distortion = (factor[..., None, None] * eye + 2 * distorted[..., :, None] * p
                      + 2 * p[:, None] * distorted[..., None, :]
                      + 2 * (linear + 2 * d2[..., None] * quadratic)[..., :, None] * distorted[..., None, :])
    jac = jac_distortion @ jac_radial
    determinant = jac[..., 0, 0] * jac[..., 1, 1] - jac[..., 0, 1] * jac[..., 1, 0]
    focal = params[0] if focal_xy is None else focal_xy
    area_focal = params[0] if focal_xy is None else (focal_xy[0]*focal_xy[1]).sqrt()
    scale = area_focal * determinant.abs().sqrt() / z
    return focal * out + params[1:3], scale


def validate_fisheye_max_solid_angle(value):
    """Read the calibrated ray half-angle; never infer it from a 2D mask."""
    if (isinstance(value, (bool, str)) or not np.isscalar(value)
            or not np.isfinite(value) or not 0 < value <= np.pi):
        raise ValueError("Require a finite calibrated fisheye max_solid_angle_rad in (0, pi]")
    return float(value)


def project_fisheye(world_points, w2c, params, image_hw, *, max_solid_angle_rad=None):
    camera = world_points @ w2c[:3, :3].T + w2c[:3, 3]
    z = camera[..., 2]
    valid = torch.isfinite(camera).all(-1) & (z > 1e-8)
    if max_solid_angle_rad is not None:
        limit = validate_fisheye_max_solid_angle(max_solid_angle_rad)
        # Outside the calibrated cone, the distortion polynomial can fold rays
        # back into valid image pixels and produce enormous splat footprints.
        theta = torch.atan2(torch.linalg.vector_norm(camera[..., :2], dim=-1), z)
        valid &= theta <= limit
    uv, scale = fisheye_pixels_and_scale(camera, params)
    h, w = image_hw
    valid &= torch.isfinite(uv).all(-1)
    valid &= (uv[..., 0] >= 0) & (uv[..., 0] < w) & (uv[..., 1] >= 0) & (uv[..., 1] < h)
    return uv, z, valid, scale


def valid_projected_centers(uv, valid_mask):
    """Nearest pixel-center lookup; never clamp an outside point into validity."""
    h, w = valid_mask.shape
    valid = torch.isfinite(uv).all(-1)
    valid &= (uv[..., 0] >= 0) & (uv[..., 0] < w) & (uv[..., 1] >= 0) & (uv[..., 1] < h)
    # Last half-pixel uses the last pixel, as in nearest-neighbor image sampling.
    indices = torch.floor(torch.where(valid[..., None], uv, 0) + .5).long()
    return valid & valid_mask[indices[..., 1].clamp(0, h - 1), indices[..., 0].clamp(0, w - 1)]


def ego_camera_center_source_pixel(source_K, exo_c2w, ego_w2c):
    """Project the calibrated ego optical center onto the exo sampling grid."""
    exo_to_ego = ego_w2c @ exo_c2w
    center_exo = -(exo_to_ego[:3, :3].T @ exo_to_ego[:3, 3])
    if not bool(torch.isfinite(center_exo).all() & (center_exo[2] > 1e-8)):
        return None
    center_h = source_K @ center_exo
    center_uv = center_h[:2] / center_h[2]
    return center_uv if bool(torch.isfinite(center_uv).all()) else None


def ego_camera_exclusion_mask(source_hw, source_K, exo_c2w, ego_w2c, radius_px, *, reference_hw=None):
    """Source-pixel centers within a circle around the projected ego center.

    The camera center comes from calibration, independently of scene depth and
    ego viewing direction. A center behind/on the exo camera plane has no usable
    projection. A center outside the image may still have an overlapping circle.
    Radius is measured in reference_hw pixels (source_hw if omitted). Resizing
    both the source pixel and camera center cancels the half-pixel offsets, so
    their displacement scales directly by reference size / source size.
    """
    empty = torch.zeros(source_hw, dtype=torch.bool, device=source_K.device)
    if radius_px <= 0:
        return empty
    center_uv = ego_camera_center_source_pixel(source_K, exo_c2w, ego_w2c)
    if center_uv is None:
        return empty
    h, w = source_hw
    reference_h, reference_w = source_hw if reference_hw is None else reference_hw
    x = torch.arange(w, device=source_K.device, dtype=source_K.dtype)
    y = torch.arange(h, device=source_K.device, dtype=source_K.dtype)
    dx = (x[None, :] - center_uv[0]) * (reference_w / w)
    dy = (y[:, None] - center_uv[1]) * (reference_h / h)
    return dx.square() + dy.square() <= radius_px**2


def neighbor_mask(uv, valid, dist_thresh_px=5.0, min_large_neighbors=3, *, radii_px=0.0):
    """Reject points disconnected from their four source-grid neighbors.

    Compare the gap between projected circular splats, in output pixels. Radii
    may be a scalar or a source-grid tensor; zero recovers the center-distance
    rule. Invalid neighbors still count as disconnected, regardless of radius.
    """
    radii_px = torch.as_tensor(radii_px, dtype=uv.dtype, device=uv.device).expand_as(valid)
    large = torch.zeros_like(valid, dtype=torch.uint8)
    count = torch.zeros_like(large)
    for a, b in (((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
                 ((slice(None), slice(1, None)), (slice(None), slice(None, -1)))):
        center_distance = torch.linalg.vector_norm(uv[a] - uv[b], dim=-1)
        far = center_distance > radii_px[a] + radii_px[b] + dist_thresh_px
        large[a] += (valid[a] & (~valid[b] | far)).to(torch.uint8)
        large[b] += (valid[b] & (~valid[a] | far)).to(torch.uint8)
        count[a] += valid[a].to(torch.uint8)
        count[b] += valid[b].to(torch.uint8)
    return valid & ~((large >= min_large_neighbors) & (count >= min_large_neighbors))


def rasterize_projection(uv, z, colors, keep, image_hw, point_radius_px=2.0, *,
                         point_radius_m=None, ego_K=None):
    """Use PyTorch3D's depth-sorted point splats and alpha compositing.

    Project explicitly before rasterizing so the neighbor filter and RGB use
    identical target-camera coordinates. Pixel centers map to NDC with +0.5, and
    PyTorch3D's X/Y directions are opposite to OpenCV's. Z remains metric.
    Scalar or per-source-point metric radii become per-point NDC radii using
    ego K and ego-camera Z. Filter radii with the same mask as points/colors.
    """
    from pytorch3d.renderer import AlphaCompositor
    from pytorch3d.renderer.points import rasterize_points
    from pytorch3d.structures import Pointclouds

    h, w = image_hw
    if point_radius_m is not None and ego_K is None:
        raise ValueError("Metric point radius requires target ego intrinsics")
    if not bool(keep.any()):
        return (np.zeros((h, w, 3), np.uint8), np.zeros((h, w), bool),
                np.zeros((h, w), np.float32))
    if torch.is_tensor(point_radius_m) and point_radius_m.ndim:
        if point_radius_m.shape != z.shape:
            raise ValueError("Per-point metric radii must match the source depth shape")
        point_radius_m = point_radius_m[keep]
    uv, z = uv[keep], z[keep]
    colors = colors[keep].float() / 255.0
    scale = 2.0 / min(h, w)
    xy = (torch.tensor([w / 2, h / 2], device=uv.device) - (uv + .5)) * scale
    points = torch.cat((xy, z[:, None]), dim=-1)
    cloud = Pointclouds(points=[points], features=[colors])
    radii = None
    if point_radius_m is not None:
        radii = world_radius_pixels(z, ego_K, point_radius_m) * scale
    elif torch.is_tensor(point_radius_px) and point_radius_px.ndim:
        if point_radius_px.shape != keep.shape:
            raise ValueError("Per-point pixel radii must match the source depth shape")
        radii = point_radius_px[keep] * scale
    if radii is None:
        radius = float(point_radius_px * scale)
    else:
        radius = radii[None]  # PyTorch3D expects [clouds, points].
    idx, zbuf, dists = rasterize_points(cloud, image_size=(h, w), radius=radius, points_per_pixel=20)
    idx_long = idx.long()
    radius_squared = radius**2 if radii is None else radii[idx_long.clamp_min(0)].square()
    # Each fragment must use its own point's radius, not a shared denominator.
    weights = torch.where(idx >= 0, (1 - dists / radius_squared).clamp(0, 1), 0)
    rendered = AlphaCompositor(background_color=(0., 0., 0.))(
        idx_long.permute(0, 3, 1, 2), weights.permute(0, 3, 1, 2), cloud.features_packed().T,
    )[0].permute(1, 2, 0)
    coverage = idx[0, ..., 0] >= 0
    nearest_z = torch.where(coverage, zbuf[0, ..., 0], 0)
    return ((rendered.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy(),
            coverage.cpu().numpy(), nearest_z.cpu().numpy())


def render_depth(depth, colors, source_K, exo_c2w, ego_K, ego_w2c, image_hw, args, *,
                 valid_mask=None, fisheye_params=None, ego_exclusion_reference_hw=None,
                 fisheye_max_solid_angle_rad=None):
    """Project one source depth estimate using shared RGB, cameras and settings."""
    radius_m = args.point_radius_m
    if args.point_radius_source_px is not None:
        radius_m = source_pixel_radius_m(depth, source_K, args.point_radius_source_px)
    world, valid_depth = depthmap_to_absolute_camera_coordinates(depth, source_K, exo_c2w)
    if fisheye_params is None:
        uv, z, valid = project_pinhole(world, ego_w2c, ego_K, image_hw)
        radii_px = args.point_radius_px if radius_m is None else world_radius_pixels(z, ego_K, radius_m)
    else:
        uv, z, valid, scale = project_fisheye(
            world, ego_w2c, fisheye_params, image_hw, max_solid_angle_rad=fisheye_max_solid_angle_rad)
        radii_px = args.point_radius_px if radius_m is None else scale * radius_m
    valid &= valid_depth & torch.isfinite(depth)
    if valid_mask is not None:
        if tuple(valid_mask.shape) != tuple(image_hw):
            raise ValueError("Target valid mask must match the output image dimensions")
        valid &= valid_projected_centers(uv, valid_mask)
    if torch.is_tensor(radii_px):
        valid &= torch.isfinite(radii_px) & (radii_px > 0)
    if args.no_neighbor_filter:
        keep = valid
    else:
        keep = neighbor_mask(uv, valid, args.dist_thresh_px, args.min_large_neighbors, radii_px=radii_px)
    if args.ego_exclude_radius_448_px > 0:
        excluded = ego_camera_exclusion_mask(
            depth.shape, source_K, exo_c2w, ego_w2c, args.ego_exclude_radius_448_px,
            reference_hw=(EGO_EXCLUSION_REFERENCE_HW if ego_exclusion_reference_hw is None
                          else ego_exclusion_reference_hw))
        # Discard these source samples even with neighbor filtering disabled.
        # Apply after that filter so the exclusion doesn't reject extra neighbors.
        keep = keep & ~excluded
    rendered, coverage, _ = rasterize_projection(
        uv, z, colors, keep, image_hw, radii_px)
    return rendered, coverage, int(keep.sum().item())


@contextmanager
def video_writer(path, image_hw, fps, ffmpeg, *, crf=18, preset="fast"):
    h, w = image_hw
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
             "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
             "-pix_fmt", "yuv420p", "-threads", "2", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors,
        )
        try:
            yield lambda frame: process.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
            process.stdin.close()
            if process.wait():
                errors.seek(0)
                raise RuntimeError(f"Video encoding failed: {errors.read().decode(errors='replace')}")
        finally:
            if not process.stdin.closed:
                process.stdin.close()
            if process.poll() is None:
                process.kill()
                process.wait()


def validate_video(path, image_hw, num_frames, fps):
    capture = cv2.VideoCapture(str(path))
    try:
        if (not capture.isOpened() or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != num_frames
                or int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) != image_hw[1]
                or int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) != image_hw[0]
                or not np.isclose(capture.get(cv2.CAP_PROP_FPS), fps, atol=.01)):
            raise ValueError(f"Encoded video dimensions/timeline disagree: {path}")
    finally:
        capture.release()


def save_camera_calibration(stage, camera, meta, n, prefix=""):
    np.savetxt(stage / f"{prefix}intrinsics.txt", camera["Ks"][:n].reshape(n, 9), fmt="%.17g")
    np.savetxt(stage / f"{prefix}extrinsics.txt", camera["w2cs"][:n].reshape(n, 16), fmt="%.17g")
    if not cv2.imwrite(str(stage / f"{prefix}valid_mask.png"), camera["valid_mask"].astype(np.uint8) * 255):
        raise OSError(f"Could not write {prefix}target valid mask")
    if camera["params"] is not None:
        distortion = {"model": "FISHEYE624", "parameter_order": PARAMETER_ORDER,
                      "image_size_wh": list(camera["valid_mask"].shape[::-1]), "pixel_convention": "integer centers",
                      "frames": [{"source_frame_id": frame_id, "projection_params": params.tolist()}
                                 for frame_id, params in zip(meta["source_frame_ids"][:n], camera["params"][:n])]}
        (stage / f"{prefix}distortion.json").write_text(json.dumps(distortion, indent=2, allow_nan=False) + "\n")


def exo_video_metadata(camera, feather_px):
    setting = camera["setting"]
    return {
        "exo_video": "exo_fisheye.mp4" if setting == "fisheye" else "exo_rectified.mp4",
        "exo_camera_setting": setting, "exo_camera_model": camera["model"],
        "exo_camera_directory": str(camera["directory"]),
        "exo_image_size_wh": list(camera["valid_mask"].shape[::-1]),
        "exo_intrinsics_file": "exo_intrinsics.txt", "exo_extrinsics_file": "exo_extrinsics.txt",
        "exo_distortion_file": "exo_distortion.json" if setting == "fisheye" else None,
        "exo_valid_mask_source": str(camera["mask_path"]), "exo_valid_mask_file": "exo_valid_mask.png",
        "exo_outward_feather_px": feather_px,
        "exo_outward_feather": ({
            "method": "nearest valid output RGB extended outward; 1 - smoothstep(distance / width)",
            "color_source": "pixels inside the resized output valid mask only; valid output RGB unchanged",
            "processing_stage": "after standard RGB rectification and resize; no native-resolution masking",
            "scope": "standalone actual exo RGB video; projection source RGB and comparison panels unchanged",
        } if feather_px > 0 else None),
    }


def exo_display_rgb(rectified, camera, feather):
    rgb = cv2.cvtColor(cv2.resize(rectified, camera["valid_mask"].shape[::-1], interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2RGB)
    if feather is not None:
        return feather(rgb)
    if camera["setting"] != "fisheye":
        rgb[~camera["valid_mask"]] = 0
    return rgb


def backfill_exo_clip(destination, args):
    """Add only exo assets and metadata fields to a completed projection clip."""
    manifest = read_json(destination / "metadata.json")
    if manifest.get("schema") != SCHEMA or not manifest.get("complete") or not manifest.get("ego_settings"):
        raise ValueError(f"Expected a completed projection with per-setting subdirectories: {destination}")
    pinhole_root = args.pinhole_root.expanduser().resolve()
    prepared_dir = pinhole_root / destination.parent.name / destination.name
    _, source_meta, source, poses, _ = load_calibration(prepared_dir, pinhole_root)
    if Path(manifest["source_clip"]).resolve() != source:
        raise ValueError("Existing projection and prepared cameras refer to different source clips")
    for protected in (source, prepared_dir):
        if destination == protected or destination in protected.parents or protected in destination.parents:
            raise ValueError("Projection output must be separate from source and prepared inputs")
    settings = [s for s in dict.fromkeys(args.ego_settings) if s in manifest["ego_settings"]]
    if not settings:
        raise ValueError(f"No selected camera settings exist in {destination}")
    for setting in settings:
        output = destination / setting
        metadata_path = output / "metadata.json"
        old = read_json(metadata_path)
        n = old["num_frames"]
        hw = tuple(old["image_size_wh"][::-1])
        if (old.get("schema") != SCHEMA or not old.get("complete") or old.get("target_camera_setting") != setting
                or Path(old["source_clip"]).resolve() != source or not 1 <= n <= source_meta["num_frames"]
                or len(hw) != 2 or any(type(x) is not int or x < 2 or x % 2 for x in hw)
                or old["fps"] != source_meta["fps"]
                or any(old[key] != source_meta[key][:n] for key in ("source_frame_ids", "timestamps_ns"))):
            raise ValueError(f"Existing projection dimensions/timeline/source disagree: {output}")
        ego_video = "ego_fisheye.mp4" if setting == "fisheye" else "ego_rectified.mp4"
        for name in (ego_video, "ego_prior.mp4"):
            validate_video(output / name, hw, n, old["fps"])
        camera = load_target_camera(prepared_dir, setting, source_meta, poses, hw, view="exo_cam0")
        width = old.get("ego_outward_feather_px", 0.0) if args.exo_outward_feather_px is None else args.exo_outward_feather_px
        if not np.isfinite(width) or width < 0:
            raise ValueError(f"Invalid saved ego feather width: {output}")
        extra = exo_video_metadata(camera, width)
        names = [extra[key] for key in ("exo_video", "exo_intrinsics_file", "exo_extrinsics_file",
                                        "exo_valid_mask_file", "exo_distortion_file") if extra[key] is not None]
        complete = all(old.get(key) == value for key, value in extra.items()) and all(
            (output / name).is_file() and (output / name).stat().st_size > 0 for name in names)
        if complete and not args.overwrite:
            try:
                validate_video(output / extra["exo_video"], hw, n, old["fps"])
            except ValueError:
                complete = False
            else:
                print(f"Skipping complete exo export: {output}", flush=True)
                continue
        if old.get("exo_video") and not complete and not args.overwrite:
            # Missing files can be repaired automatically; changed settings need an explicit override.
            if any(old.get(key) != value for key, value in extra.items()):
                raise ValueError(f"Exo settings differ: {output}; use --exo-only --overwrite to replace exo files only")
        mapping = None if setting == "fisheye" else reconstruct_mapping(camera["report"])
        feather = OutwardFeather(camera["valid_mask"], width) if width > 0 else None
        with tempfile.TemporaryDirectory(prefix=".exo-export-", dir=output) as temporary:
            stage = Path(temporary)
            with ExitStack() as stack:
                capture = cv2.VideoCapture(str(source / "exo_cam0.mp4"))
                stack.callback(capture.release)
                if (not capture.isOpened() or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != source_meta["num_frames"]
                        or not np.isclose(capture.get(cv2.CAP_PROP_FPS), old["fps"], atol=.01)):
                    raise ValueError(f"Missing or unsynchronized exo RGB video: {source}")
                write = stack.enter_context(video_writer(stage / extra["exo_video"], hw, old["fps"], args.ffmpeg))
                for i in tqdm(range(n), desc=f"{destination.parent.name}/{destination.name}/{setting}/exo-only"):
                    ok, frame = capture.read()
                    if not ok or list(frame.shape[1::-1]) != camera["report"]["source_image_size_wh"]:
                        raise ValueError(f"Missing or incorrectly sized exo RGB frame {i}")
                    rectified = frame if mapping is None else cv2.remap(frame, mapping["map_x"], mapping["map_y"], cv2.INTER_LINEAR)
                    write(exo_display_rgb(rectified, camera, feather))
            save_camera_calibration(stage, camera, source_meta, n, "exo_")
            validate_video(stage / extra["exo_video"], hw, n, old["fps"])
            (stage / "metadata.json").write_text(json.dumps({**old, **extra}, indent=2, allow_nan=False) + "\n")
            # Never replace the result directory or any ego/projection artifact.
            # Publish metadata last so interrupted exports can be safely retried.
            for name in [*names, "metadata.json"]:
                (stage / name).replace(output / name)
        print(f"Saved exo video: {output / extra['exo_video']}", flush=True)


def annotate_ego_exclusion(exo, source_wh, center_source_px, radius_448_px):
    """Draw the exclusion footprint on a display copy of rectified exo RGB."""
    panel_wh = np.asarray(exo.shape[1::-1])
    center = (np.asarray(center_source_px) + .5) * (panel_wh / source_wh) - .5
    axes = radius_448_px * panel_wh / np.asarray(EGO_EXCLUSION_REFERENCE_HW[::-1])
    if np.any(center + axes < -.5) or np.any(center - axes >= panel_wh - .5):
        return exo
    # Fixed-point coordinates preserve fractional camera centers and radii.
    shift = 8
    center_fixed = tuple(np.rint(center * (1 << shift)).astype(int))
    axes_fixed = tuple(np.rint(axes * (1 << shift)).astype(int))
    color = (255, 70, 70)  # Arrays are RGB, including OpenCV drawing colors.
    tinted = exo.copy()
    cv2.ellipse(tinted, center_fixed, axes_fixed, 0, 0, 360, color, -1, cv2.LINE_AA, shift)
    annotated = cv2.addWeighted(exo, .75, tinted, .25, 0)
    cv2.ellipse(annotated, center_fixed, axes_fixed, 0, 0, 360, (0, 0, 0), 3, cv2.LINE_AA, shift)
    cv2.ellipse(annotated, center_fixed, axes_fixed, 0, 0, 360, color, 1, cv2.LINE_AA, shift)
    cv2.drawMarker(annotated, tuple(np.rint(center).astype(int)), (255, 255, 255),
                   cv2.MARKER_CROSS, 5, 1, cv2.LINE_AA)
    return annotated


def comparison_frame(exo, ego, projection, coverage, source_frame_id, full_projection=None, crop_box=None, *,
                     ego_center_source_px=None, ego_exclude_radius_448_px=0.0, ego_label="Rectified ego"):
    source_wh = np.asarray(exo.shape[1::-1])
    exo = cv2.resize(exo, ego.shape[1::-1], interpolation=cv2.INTER_AREA)
    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        scale = np.asarray(ego.shape[1::-1]) / source_wh
        start = np.rint(np.array([x0, y0]) * scale).astype(int)
        end = np.rint(np.array([x1, y1]) * scale).astype(int) - 1
        cv2.rectangle(exo, tuple(start), tuple(end), (0, 255, 0), 2)
    exo_label = "Rectified exo"
    if ego_center_source_px is not None and ego_exclude_radius_448_px > 0:
        exo = annotate_ego_exclusion(exo, source_wh, ego_center_source_px, ego_exclude_radius_448_px)
        exo_label += " (red: excluded)"
    overlay = ego.copy()
    overlay[coverage] = np.round(.5 * ego[coverage] + .5 * projection[coverage]).astype(np.uint8)
    labeled = [(exo, exo_label), (ego, ego_label)]
    if full_projection is not None:
        labeled += [(full_projection, "Full-exo depth"), (projection, "Combined depth"), (overlay, "Combined 50% overlay")]
    else:
        labeled += [(projection, "Exo projected to ego"), (overlay, "50% overlay")]
    panels = []
    for frame, label in labeled:
        panel = frame.copy()
        cv2.rectangle(panel, (0, 0), (panel.shape[1], 29), (0, 0, 0), -1)
        cv2.putText(panel, f"{label} | {source_frame_id}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    .48, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(panel)
    return np.concatenate(panels, axis=1)


def publish_result(stage, destination, source):
    if destination.exists():
        old = read_json(destination / "metadata.json")
        if old.get("schema") not in (SCHEMA, LEGACY_SCHEMA) or Path(old["source_clip"]).resolve() != source:
            raise ValueError(f"Refusing to replace unrelated output: {destination}")
        backup = stage.with_name(stage.name + "_previous")
        destination.rename(backup)
        try:
            stage.rename(destination)
        except BaseException:
            backup.rename(destination)
            raise
        shutil.rmtree(backup)
    else:
        stage.rename(destination)


@torch.inference_mode()
def render_clip(directory, destination, args):
    if args.fisheye_only and not args.overwrite:
        raise ValueError('Use --fisheye-only --overwrite to refresh existing fisheye outputs')
    if destination.exists() and args.skip_existing:
        print(f"Skipping existing output: {destination}", flush=True)
        return
    if destination.exists() and not args.overwrite:
        if not (destination / "metadata.json").is_file():
            raise FileExistsError(f"Output exists without a completed projection manifest: {destination}; "
                                  "use --skip-existing to leave it untouched")
        print(f"Preserving existing ego projection; checking exo exports: {destination}", flush=True)
        backfill_exo_clip(destination, args)
        return
    # Resuming completed ego results only needs RGB/calibration and works on CPU
    # even when the launch configuration selects a CUDA projection renderer.
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu to render new ego projections")
    inputs = load_inputs(directory, args.pinhole_root, args.ffmpeg)
    meta, prepared, source, prepared_dir, depth, depth_Ks, poses, Ks = inputs
    for protected in (directory.resolve(), prepared_dir, source):
        if destination == protected or destination in protected.parents or protected in destination.parents:
            raise ValueError("Projection output must be separate from depth, source and prepared inputs")
    settings = ['fisheye'] if args.fisheye_only else list(dict.fromkeys(args.ego_settings))
    old = None
    if args.fisheye_only:
        old = fisheye_refresh.validate_existing(destination, (SCHEMA,),
            dict(source_clip=str(source), num_frames=meta['num_frames'], fps=meta['fps']),
            ['fisheye'], checksums=False)
        if 'fisheye' not in old['ego_settings']:
            raise ValueError('Existing clip has no fisheye output to refresh')
    targets = [(load_target_camera(prepared_dir, setting, meta, poses, (args.size, args.size)),
                load_target_camera(prepared_dir, setting, meta, poses, (args.size, args.size), view="exo_cam0"))
               for setting in settings]
    print(f"Depth calibration: {meta['depth_calibration_files']}", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}_", dir=destination.parent))
    try:
        if args.fisheye_only:
            fisheye_refresh.copy_preserved(destination, stage, ['fisheye'])
        for target, exo_target in targets:
            if args.fisheye_only:
                render_target(directory, stage / 'fisheye', args, inputs, target, exo_target,
                              preserved_exo=destination / 'fisheye')
            else:
                render_target(directory, stage / target["setting"], args, inputs, target, exo_target)
        manifest = {"schema": SCHEMA, "complete": True, "source_clip": str(source),
                    "num_frames": min(meta["num_frames"], args.max_frames or meta["num_frames"]),
                    "fps": meta["fps"], "ego_settings": settings,
                    "outputs": {s: f"{s}/metadata.json" for s in settings}}
        if args.fisheye_only:
            manifest = fisheye_refresh.manifest(old, stage, None,
                read_json(stage / 'fisheye/metadata.json'))
        (stage / "metadata.json").write_text(json.dumps(manifest, indent=2) + "\n")
        publish_result(stage, destination, source)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(f"Saved {destination} | ego settings: {', '.join(settings)}", flush=True)


def render_target(directory, destination, args, inputs, target, exo_target, *, preserved_exo=None):
    meta, prepared, source, prepared_dir, depth, depth_Ks, poses, Ks = inputs
    setting = target["setting"]
    print(f"Target camera: {target['directory']}", flush=True)
    n = min(meta["num_frames"], args.max_frames or meta["num_frames"])
    hw = (args.size, args.size)
    combined_mode = args.depth_mode == "combined"
    prepared_hw = tuple(prepared["views"]["exo_cam0"]["output_image_size_wh"][::-1])
    default_source_hw = prepared_hw if combined_mode else tuple(depth.shape[1:])
    source_hw = (args.source_size, args.source_size) if args.source_size else default_source_hw
    crop_depth, crop_boxes, crop_info = None, None, None
    if combined_mode:
        if source_hw != prepared_hw or source_hw[0] != source_hw[1]:
            raise ValueError("Combined depth requires the prepared square exo source grid; "
                             f"omit --source-size or set it to {prepared_hw[1]}")
        crop_depth, crop_boxes, crop_info = load_crop_inputs(directory, meta, prepared, poses, Ks, args.ffmpeg)
    source_Ks = (Ks[:, 1].astype(np.float64) if combined_mode else
                 resize_intrinsics(depth_Ks, depth.shape[1:], source_hw))
    ego_Ks, ego_w2cs = target["Ks"], target["w2cs"]
    device = torch.device(args.device)
    valid_mask = torch.as_tensor(target["valid_mask"], device=device)
    fisheye_params = (None if target["params"] is None else
                      torch.as_tensor(target["params"], dtype=torch.float32, device=device))
    maps = {"exo_cam0": reconstruct_mapping(prepared["views"]["exo_cam0"]),
            "ego_cam0": None if setting == "fisheye" else reconstruct_mapping(target["report"])}
    if setting == "fisheye":
        exo_display_map = None
    elif setting == PINHOLE_SETTING:
        exo_display_map = maps["exo_cam0"]
    else:
        exo_display_map = reconstruct_mapping(exo_target["report"])
    ego_feather = (OutwardFeather(target["valid_mask"], args.ego_outward_feather_px)
                   if args.ego_outward_feather_px > 0 else None)
    exo_feather_px = args.ego_outward_feather_px if args.exo_outward_feather_px is None else args.exo_outward_feather_px
    exo_feather = (OutwardFeather(exo_target["valid_mask"], exo_feather_px)
                   if preserved_exo is None and exo_feather_px > 0 else None)
    exo_metadata = (exo_video_metadata(exo_target, exo_feather_px) if preserved_exo is None else
                    {k: v for k, v in read_json(preserved_exo / 'metadata.json').items() if k.startswith('exo_')})
    ego_video = "ego_fisheye.mp4" if setting == "fisheye" else "ego_rectified.mp4"
    exo_video = "exo_fisheye.mp4" if setting == "fisheye" else "exo_rectified.mp4"
    preview_indices = {0, n // 2, n - 1}
    previews, coverages, fractions, kept_counts = [], [], [], []
    full_coverages, full_fractions, full_kept_counts, crop_diagnostics = [], [], [], []
    comparison_panels = (["rectified_exo_with_crop", setting + "_ego", "full_exo_projection",
                          "combined_projection", "combined_overlay"] if combined_mode else
                         ["rectified_exo", setting + "_ego", "projected_exo", "overlay"])
    comparison_width = len(comparison_panels) * hw[1]
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}_", dir=destination.parent))
    try:
        with ExitStack() as stack:
            captures = {}
            for view in maps:
                capture = cv2.VideoCapture(str(source / f"{view}.mp4"))
                stack.callback(capture.release)
                if (not capture.isOpened() or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != meta["num_frames"]
                        or not np.isclose(capture.get(cv2.CAP_PROP_FPS), meta["fps"], atol=.01)):
                    raise ValueError(f"Missing or unsynchronized RGB video: {view}")
                captures[view] = capture
            write_prior = stack.enter_context(video_writer(stage / "ego_prior.mp4", hw, meta["fps"], args.ffmpeg))
            write_ego = stack.enter_context(video_writer(stage / ego_video, hw, meta["fps"], args.ffmpeg))
            write_exo = (stack.enter_context(video_writer(stage / exo_video, hw, meta["fps"], args.ffmpeg))
                         if preserved_exo is None else None)
            write_comparison = None
            if not args.no_comparison_video:
                write_comparison = stack.enter_context(video_writer(
                    stage / "comparison.mp4", (hw[0], comparison_width), meta["fps"], args.ffmpeg))
            if combined_mode:
                write_full = stack.enter_context(video_writer(stage / "ego_prior_full_exo.mp4", hw, meta["fps"], args.ffmpeg))
            for i in tqdm(range(n), desc=f"{directory.parent.name}/{directory.name}/{setting}"):
                rgb = {}
                for view, capture in captures.items():
                    ok, frame = capture.read()
                    if not ok or list(frame.shape[1::-1]) != prepared["views"][view]["source_image_size_wh"]:
                        raise ValueError(f"Missing or incorrectly sized {view} RGB frame {i}")
                    mapping = maps[view]
                    rectified = (frame if mapping is None else
                                 cv2.remap(frame, mapping["map_x"], mapping["map_y"], cv2.INTER_LINEAR))
                    target_hw = hw if view == "ego_cam0" else source_hw
                    interpolation = cv2.INTER_AREA if view == "ego_cam0" else cv2.INTER_LINEAR
                    rgb[view] = cv2.cvtColor(cv2.resize(rectified, target_hw[::-1], interpolation=interpolation), cv2.COLOR_BGR2RGB)
                    if view == "ego_cam0":
                        if ego_feather is not None:
                            rgb[view] = ego_feather(rgb[view])
                        elif setting != "fisheye":
                            rgb[view][~target["valid_mask"]] = 0
                    elif write_exo is not None:
                        # Export from the native RGB at output resolution. Keep the
                        # pinhole_crop source colors used for projection untouched.
                        if exo_display_map is None:
                            display = frame
                        elif exo_display_map is mapping:
                            display = rectified
                        else:
                            display = cv2.remap(frame, exo_display_map["map_x"], exo_display_map["map_y"], cv2.INTER_LINEAR)
                        exo_rgb = exo_display_rgb(display, exo_target, exo_feather)
                depth_t = resize_source_depth(
                    torch.as_tensor(depth[i], device=device), source_hw, args.depth_interpolation)
                render_args = (torch.as_tensor(rgb["exo_cam0"], device=device),
                               torch.as_tensor(source_Ks[i], dtype=torch.float32, device=device),
                               torch.as_tensor(poses[i, 1], device=device),
                               torch.as_tensor(ego_Ks[i], dtype=torch.float32, device=device),
                               torch.as_tensor(ego_w2cs[i], device=device), hw, args)
                full_projection = None
                target_args = {"valid_mask": valid_mask,
                               "fisheye_params": None if fisheye_params is None else fisheye_params[i],
                               "fisheye_max_solid_angle_rad": target["max_solid_angle_rad"]}
                if combined_mode:
                    full_projection, full_coverage, full_kept = render_depth(depth_t, *render_args, **target_args)
                    write_full(full_projection)
                    full_coverages.append(full_coverage)
                    full_fractions.append(float(full_coverage.mean()))
                    full_kept_counts.append(full_kept)
                    depth_t, diagnostics = combine_source_depth(
                        depth_t, torch.as_tensor(crop_depth[i], device=device), crop_boxes[i],
                        args.depth_interpolation)
                    crop_diagnostics.append(diagnostics)
                projection, coverage, kept = render_depth(depth_t, *render_args, **target_args)
                if write_comparison is not None or i in preview_indices:
                    ego_center_source_px = None
                    if args.ego_exclude_radius_448_px > 0:
                        center = ego_camera_center_source_pixel(render_args[1], render_args[2], render_args[4])
                        if center is not None:
                            ego_center_source_px = center.cpu().numpy()
                    comparison = comparison_frame(rgb["exo_cam0"], rgb["ego_cam0"], projection, coverage,
                                                  meta["source_frame_ids"][i], full_projection,
                                                  crop_boxes[i] if combined_mode else None,
                                                  ego_center_source_px=ego_center_source_px,
                                                  ego_exclude_radius_448_px=args.ego_exclude_radius_448_px,
                                                  ego_label=f"Ego {setting}")
                    if write_comparison is not None:
                        write_comparison(comparison)
                    if i in preview_indices:
                        previews.append(comparison)
                write_prior(projection)
                write_ego(rgb["ego_cam0"])
                if write_exo is not None:
                    write_exo(exo_rgb)
                coverages.append(coverage)
                fractions.append(float(coverage.mean()))
                kept_counts.append(kept)
        coverage_f = np.stack(coverages)
        np.savez_compressed(stage / "coverage.npz", coverage=coverage_f,
                            source_frame_ids=np.asarray(meta["source_frame_ids"][:n]),
                            timestamps_ns=np.asarray(meta["timestamps_ns"][:n]),
                            **({"full_exo_coverage": np.stack(full_coverages)} if combined_mode else {}))
        np.savetxt(stage / "source_intrinsics.txt", source_Ks[:n].reshape(n, 9), fmt="%.17g")
        for camera, prefix in (((target, ""), (exo_target, "exo_")) if preserved_exo is None else ((target, ""),)):
            save_camera_calibration(stage, camera, meta, n, prefix)
        if preserved_exo is not None:
            for path in preserved_exo.glob('exo_*'):
                if path.is_file():
                    shutil.copy2(path, stage / path.name)
        if combined_mode:
            used_crops = {**crop_info, "frames": crop_info["frames"][:n],
                          "source_frame_ids": crop_info["source_frame_ids"][:n],
                          "timestamps_ns": crop_info["timestamps_ns"][:n]}
            (stage / "crop_boxes.json").write_text(json.dumps(used_crops, indent=2, allow_nan=False) + "\n")
        if not cv2.imwrite(str(stage / "preview.jpg"), cv2.cvtColor(np.concatenate(previews), cv2.COLOR_RGB2BGR)):
            raise OSError("Could not write preview")
        # Check finalized video headers before publishing a complete result.
        videos = [("ego_prior.mp4", hw[1]), (ego_video, hw[1])]
        if preserved_exo is None:
            videos.append((exo_video, hw[1]))
        if not args.no_comparison_video:
            videos.append(("comparison.mp4", comparison_width))
        if combined_mode:
            videos.append(("ego_prior_full_exo.mp4", hw[1]))
        for filename, width in videos:
            validate_video(stage / filename, (hw[0], width), n, meta["fps"])
        radius_mode = ("cone" if args.point_radius_source_px is not None else
                       "world" if args.point_radius_m is not None else "screen")
        radius_models = {
            "cone": ("camera-facing disk: radius_source_px * "
                     "sqrt(ego_fx*ego_fy)/sqrt(source_fx*source_fy) * source_camera_Z/ego_camera_Z"),
            "world": "camera-facing disk: sqrt(fx*fy) * radius_m / ego_camera_Z",
            "screen": "constant output-pixel radius",
        }
        if setting == "fisheye":
            radius_models.update(world="camera-facing disk: radius_m * sqrt(abs(det(d pixels / d camera XY)))",
                                 cone="source-pixel cone world radius * sqrt(abs(det(d pixels / d camera XY)))")
        output_meta = {
            "schema": SCHEMA, "complete": True, "source_clip": str(source),
            "depth_directory": str(directory), "depth_signature": meta.get("signature"),
            "depth_calibration_files": meta["depth_calibration_files"],
            "pinhole_directory": str(prepared_dir), "source_view": "exo_cam0", "target_view": "ego_cam0",
            "pinhole_camera_setting": PINHOLE_SETTING, "source_camera_setting": PINHOLE_SETTING,
            "target_camera_setting": setting,
            "pinhole_camera_directories": {"exo_cam0": str(prepared_dir / "exo_cam0" / PINHOLE_SETTING),
                                           "ego_cam0": str(target["directory"])},
            "camera_model": target["model"], "image_size_wh": [hw[1], hw[0]], "ego_video": ego_video,
            **exo_metadata,
            "distortion_file": "distortion.json" if setting == "fisheye" else None,
            "fisheye_max_solid_angle_rad": target["max_solid_angle_rad"],
            "fisheye_angular_validity": "camera ray angle checked before neighbor filtering" if setting == "fisheye" else None,
            "valid_mask_source": str(target["mask_path"]), "valid_mask_file": "valid_mask.png",
            "valid_mask_resize": "nearest-exact; half-pixel centers",
            "valid_mask_filter": "reject centers outside image or nearest mask pixel; before neighbor filter",
            "valid_mask_scope": "point centers; retained splat footprints are not clipped to the mask",
            "ego_outward_feather_px": args.ego_outward_feather_px,
            "ego_outward_feather": ({
                "method": "nearest valid output RGB extended outward; 1 - smoothstep(distance / width)",
                "color_source": "pixels inside the resized output valid mask only; valid output RGB unchanged",
                "processing_stage": "after standard RGB rectification and resize; no native-resolution masking",
                "scope": "actual ego RGB video and its comparison/overlay panels; geometry and coverage unchanged",
            } if ego_feather is not None else None),
            "comparison_video": None if args.no_comparison_video else "comparison.mp4",
            "comparison_image_size_wh": [comparison_width, hw[0]],
            "comparison_panels": comparison_panels,
            "depth_mode": args.depth_mode,
            "depth_input_shape": list(depth.shape), "num_frames": n, "fps": meta["fps"],
            "source_image_size_wh": list(source_hw[::-1]),
            "source_depth_resize": (DEPTH_INTERPOLATION_MODES[args.depth_interpolation]
                                    if tuple(depth.shape[1:]) != source_hw else "none"),
            "source_depth_align_corners": False if args.depth_interpolation == "bilinear" else None,
            "source_frame_ids": meta["source_frame_ids"][:n], "timestamps_ns": meta["timestamps_ns"][:n],
            "world_frame": meta["world_frame"], "length_unit": "meter", "extrinsics": "world_to_camera",
            "camera_axes": meta["camera_axes"], "pixel_convention": "integer centers; resize s*(p+0.5)-0.5",
            "renderer": "PyTorch3D rasterize_points + AlphaCompositor, 20 fragments per pixel",
            "point_radius_mode": radius_mode,
            "point_radius_m": args.point_radius_m,
            "point_radius_px": args.point_radius_px if radius_mode == "screen" else None,
            "point_radius_source_px": args.point_radius_source_px,
            "point_radius_model": radius_models[radius_mode],
            "neighbor_filter": not args.no_neighbor_filter,
            "neighbor_filter_model": "projected_splat_edge_gap" if not args.no_neighbor_filter else None,
            "ego_exclude_radius_448_px": args.ego_exclude_radius_448_px,
            "ego_exclusion_reference_image_size_wh": list(EGO_EXCLUSION_REFERENCE_HW[::-1]),
            "ego_exclusion_scope": "source_pixels" if args.ego_exclude_radius_448_px > 0 else None,
            "ego_exclusion_annotation": ("rectified_exo: red fill/outline, white camera-center cross"
                                         if args.ego_exclude_radius_448_px > 0 else None),
            "dist_thresh_px": args.dist_thresh_px, "min_large_neighbors": args.min_large_neighbors,
            "coverage_fraction_per_frame": fractions, "kept_source_points_per_frame": kept_counts,
            "preview_source_frame_ids": [meta["source_frame_ids"][i] for i in sorted(preview_indices)],
        }
        if combined_mode:
            output_meta.update(
                crop_depth_input_shape=list(crop_depth.shape),
                crop_input_files={key: meta["cropped_exo"][key] for key in ("crop_boxes", "intrinsics", "extrinsics")},
                crop_depth_storage=meta["cropped_exo"]["depth_storage"],
                crop_depth_resize=(f"{DEPTH_INTERPOLATION_MODES[args.depth_interpolation]} to each original crop side"
                                   + ("; align_corners=False" if args.depth_interpolation == "bilinear" else "")),
                depth_combination="crop depth replaces the entire square; full-exo depth elsewhere; no blending or rescaling",
                crop_depth_diagnostics_per_frame=crop_diagnostics,
                full_exo_coverage_fraction_per_frame=full_fractions,
                full_exo_kept_source_points_per_frame=full_kept_counts,
                comparison_baseline="full-exo prediction from the same depth export",
            )
        (stage / "metadata.json").write_text(json.dumps(output_meta, indent=2, allow_nan=False) + "\n")
        publish_result(stage, destination, source)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(f"{setting}: mean ego coverage {np.mean(fractions):.1%}", flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fisheye-only', action='store_true',
                        help='Refresh existing ego fisheye outputs only; preserve pinholes and standalone exo assets')
    parser.add_argument("--depth-root", type=Path, default=HERE.parent / "depth_estimation/results")
    parser.add_argument("--pinhole-root", type=Path, default=DEFAULT_PINHOLE_ROOT,
                        help="Prepared clips with exo pinhole_crop and all selected ego/exo camera settings.")
    parser.add_argument("--ego-settings", nargs="+", choices=EGO_SETTINGS, default=list(EGO_SETTINGS),
                        help="Ego targets to render into separate subdirectories (default: all three).")
    parser.add_argument("--output-root", type=Path, default=HERE / "results")
    parser.add_argument("--exo-only", action="store_true",
                        help="Add exo RGB videos to completed projections under --output-root, without loading depth "
                             "or rerendering ego outputs. Use saved output sizes/timelines; skip matching complete "
                             "exo exports. --overwrite replaces only exo exports in this mode.")
    parser.add_argument("--clips", nargs="+", metavar="SEQUENCE/START_END")
    parser.add_argument("--depth-mode", choices=("full", "combined"), default="full",
                        help="Combined replaces the saved subject square with cropped-exo depth; requires --subject-crop exports.")
    parser.add_argument("--size", type=int, default=448, help="Square output side length (default: 448)")
    parser.add_argument("--ego-outward-feather-px", type=float, default=0.0,
                        help="Extend actual ego RGB outward from its valid mask and fade to black over this many "
                             "output pixels, using only valid output colors after normal rectification/resize "
                             "(try 8; default: 0, legacy appearance). "
                             "Does not change projected exo RGB, geometry, or coverage.")
    parser.add_argument("--exo-outward-feather-px", type=float,
                        help="Outward fade width for the standalone exo RGB video in output pixels "
                             "(default: follow --ego-outward-feather-px; 0 disables). "
                             "Uses the matching exo camera setting and valid mask; projection source RGB is unchanged.")
    parser.add_argument("--source-size", type=int,
                        help="Square exo RGB/depth grid (default: loaded depth grid; combined uses the prepared exo grid)")
    parser.add_argument("--depth-interpolation", choices=tuple(DEPTH_INTERPOLATION_MODES), default="bilinear",
                        help="Full/crop depth resizing (default: bilinear); nearest preserves depth values "
                             "using nearest-exact sampling at half-pixel centers. RGB resizing is unchanged.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_workers", "--num-workers", type=int, default=1,
                        help="Number of separately launched workers sharing the same clip selection and output root.")
    parser.add_argument("--worker_id", "--worker-id", type=int, default=0,
                        help="Zero-based worker index; each clip is assigned to exactly one worker by its path hash.")
    radius = parser.add_mutually_exclusive_group()
    radius.add_argument("--point-radius-px", type=float, default=2.0,
                        help="Fixed output-pixel radius (default: 2 when no radius option is given)")
    radius.add_argument("--point-radius-m", type=float,
                        help="Fixed radius in meters; project each splat with ego focal length / ego-camera Z")
    radius.add_argument("--point-radius-source-px", type=float,
                        help="Source pixel cone radius on the exo sampling grid; world radius grows with exo Z "
                             "(try 1 for overlapping splats). Depth and camera translations must share a scale.")
    parser.add_argument("--dist-thresh-px", type=float, default=5.0,
                        help="Allowed gap between neighboring projected splat edges in output pixels "
                             "(default: 5; 0 requires touching/overlap)")
    parser.add_argument("--min-large-neighbors", type=int, default=3,
                        help="Reject a point with this many disconnected/invalid source-grid neighbors (default: 3)")
    parser.add_argument("--no-neighbor-filter", action="store_true")
    parser.add_argument("--ego-exclude-radius-448-px", type=float, default=0.0,
                        help="Discard exo pixels within this radius of the projected ego camera center, "
                             "measured on a 448x448 exo reference image regardless of source/output resolution; "
                             "even with neighbor filtering disabled (default: 0, disabled)")
    parser.add_argument("--max-frames", type=int, help="Render only the first N frames for a smoke check")
    parser.add_argument("--no-comparison-video", action="store_true",
                        help="Skip comparison.mp4 encoding; keep the first/middle/last comparison stills in preview.jpg")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument("--overwrite", action="store_true",
                          help="Force regeneration of existing projections (exo assets only with --exo-only). "
                               "By default, completed ego results are preserved and missing exo exports are added.")
    existing.add_argument("--skip-existing", action="store_true",
                          help="Preserve every existing clip output and render only missing clips; "
                               "does not check existing outputs for completeness or matching settings.")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.num_workers < 1 or not 0 <= args.worker_id < args.num_workers:
        parser.error("Require --num_workers >= 1 and 0 <= --worker_id < --num_workers")
    if args.fisheye_only and (args.exo_only or args.skip_existing or args.max_frames is not None):
        parser.error('--fisheye-only cannot be combined with --exo-only, --skip-existing, or --max-frames')
    if args.size < 2 or args.size % 2:
        parser.error("--size must be a positive even integer")
    if not np.isfinite(args.ego_outward_feather_px) or args.ego_outward_feather_px < 0:
        parser.error("--ego-outward-feather-px must be finite and nonnegative")
    if args.exo_outward_feather_px is not None and (
            not np.isfinite(args.exo_outward_feather_px) or args.exo_outward_feather_px < 0):
        parser.error("--exo-outward-feather-px must be finite and nonnegative")
    if args.source_size is not None and args.source_size < 1:
        parser.error("--source-size must be positive")
    if args.point_radius_m is not None and (not np.isfinite(args.point_radius_m) or args.point_radius_m <= 0):
        parser.error("--point-radius-m must be finite and positive")
    if args.point_radius_source_px is not None and (
            not np.isfinite(args.point_radius_source_px) or args.point_radius_source_px <= 0):
        parser.error("--point-radius-source-px must be finite and positive")
    if not np.isfinite(args.point_radius_px) or args.point_radius_px <= 0:
        parser.error("--point-radius-px must be finite and positive")
    if not np.isfinite(args.dist_thresh_px) or args.dist_thresh_px < 0:
        parser.error("--dist-thresh-px must be finite and nonnegative")
    if not 1 <= args.min_large_neighbors <= 4:
        parser.error("--min-large-neighbors must be 1..4")
    if not np.isfinite(args.ego_exclude_radius_448_px) or args.ego_exclude_radius_448_px < 0:
        parser.error("--ego-exclude-radius-448-px must be finite and nonnegative")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if args.exo_only and (args.max_frames is not None or args.skip_existing):
        parser.error("--exo-only uses saved frame counts and automatically skips complete exo exports; "
                     "do not combine it with --max-frames or --skip-existing")
    args.ffmpeg = shutil.which(args.ffmpeg)
    if args.ffmpeg is None:
        parser.error("FFmpeg is required")
    args.depth_root, args.output_root = args.depth_root.resolve(), args.output_root.resolve()
    if args.exo_only:
        clips = discover_clips(args.output_root, args.clips)
        for destination in partition_clips(clips, args.output_root, args.num_workers, args.worker_id):
            if any(part.startswith(".") for part in destination.relative_to(args.output_root).parts):
                continue
            manifest = read_json(destination / "metadata.json")
            if not args.clips and (manifest.get("schema") != SCHEMA or not manifest.get("complete")):
                print(f"Skipping incomplete or unrelated projection: {destination}", flush=True)
                continue
            backfill_exo_clip(destination, args)
        return
    clips = discover_depth_clips(args.depth_root, args.clips)
    for directory in partition_clips(clips, args.depth_root, args.num_workers, args.worker_id):
        render_clip(directory, args.output_root / directory.parent.name / directory.name, args)


if __name__ == "__main__":
    main()
