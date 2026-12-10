#!/usr/bin/env python3
"""Export selected Ego-Exo4D clips with calibrated fisheye and pinhole views."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from importlib.metadata import version

import cv2
import numpy as np
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from EgoX.datasets.egohtr import fisheye_camera
from EgoX.datasets.egohtr.pinhole_rectification import boundary

HERE = Path(__file__).resolve().parent
SCHEMA = "egoexo_selected_views_v1"
SCRATCH = Path("data/egoexo")
UPRIGHT_FROM_SENSOR = np.eye(4)
UPRIGHT_FROM_SENSOR[:3, :3] = fisheye_camera.CAMERA_CW90.T


class UnavailableClip(Exception):
    """Required inputs are absent; omit this clip without hiding other errors."""

    def __init__(self, message, gaps):
        self.gaps = gaps
        super().__init__(message + ": " + json.dumps(gaps))


@dataclass(frozen=True)
class Clip:
    take: str
    start: int
    end: int
    split: str

    @property
    def key(self):
        return f"{self.take}/{self.start:06d}_{self.end:06d}"

    @property
    def frames(self):
        return np.arange(self.start, self.end + 1)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def write_image(path, image):
    params = [cv2.IMWRITE_JPEG_QUALITY, 90] if path.suffix.lower() in (".jpg", ".jpeg") else []
    if not cv2.imwrite(str(path), image, params):
        raise OSError(f"Failed to write {path}")


def load_selection(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, delimiter="|")
        if reader.fieldnames != ["task_name", "frame_range", "split"]:
            raise ValueError("Expected pipe-delimited task_name|frame_range|split header")
        clips, seen = [], set()
        for line, row in enumerate(reader, 2):
            take = row["task_name"].strip()
            start, end = map(int, row["frame_range"].split("-"))
            split = row["split"].strip()
            if (not take or Path(take).name != take or take in (".", "..")
                    or start < 0 or end < start or split not in ("train", "val", "test")):
                raise ValueError(f"Invalid clip at CSV line {line}")
            clip = Clip(take, start, end, split)
            if clip.key in seen:
                raise ValueError(f"Duplicate clip at CSV line {line}: {clip.key}")
            seen.add(clip.key)
            clips.append(clip)
    if not clips:
        raise ValueError("Empty clip selection")
    return sorted(clips, key=lambda c: (c.take, c.start, c.end))


def worker_owner(clip, num_workers):
    """Keep ownership stable when the CSV order or selection changes."""
    return int.from_bytes(hashlib.sha256(clip.key.encode("utf-8")).digest()[:8], "big") % num_workers


@contextmanager
def output_lock(path, *, shared=False):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep lock inodes stable. Closing the handle releases the lock, including
    # on interruption; unlinking it could allow simultaneous writers.
    with path.open("a+") as lock:
        try:
            fcntl.flock(lock, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another exporter holds lock: {path}") from error
        yield


def output_size(size, short_side):
    # Even dimensions are required by yuv420p; preserve portrait orientation.
    scale = short_side / min(size)
    return tuple(max(2, 2 * round(value * scale / 2)) for value in size)


def scale_K(K, source_size, target_size):
    scale = np.asarray(target_size) / np.asarray(source_size)
    result = np.asarray(K, dtype=float).copy()
    result[:2] *= scale[:, None]
    result[:2, 2] += (scale - 1) / 2
    return result


def rigid_matrices(values):
    matrices = np.asarray(values, dtype=float)
    if matrices.ndim == 2:
        matrices = matrices[None]
    if matrices.shape[1:] == (3, 4):
        bottom = np.broadcast_to([0., 0., 0., 1.], (len(matrices), 1, 4))
        matrices = np.concatenate((matrices, bottom), axis=1)
    if matrices.shape[1:] != (4, 4) or not np.isfinite(matrices).all():
        raise ValueError("Expected finite 3x4 or 4x4 camera poses")
    rotations = matrices[:, :3, :3]
    if (not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=2e-5)
            or not np.allclose(np.linalg.det(rotations), 1, atol=2e-5)
            or not np.allclose(matrices[:, 3], [0, 0, 0, 1])):
        raise ValueError("Camera pose is not a rigid transformation")
    return matrices


def discover_views(take, args):
    """List candidate RGB cameras, including videos that are currently missing."""
    cameras = {c["cam_id"]: c for c in take["capture"]["cameras"]}
    views = []
    for camera_id, streams in sorted(take["frame_aligned_videos"].items()):
        if camera_id not in cameras:
            continue
        ego = bool(cameras[camera_id]["is_ego"])
        stream = streams.get("rgb" if ego else "0")
        if stream is None or stream.get("is_collage"):
            continue
        relative = Path(stream["relative_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe source path: {relative}")
        video = (args.video_root / "takes" / take["take_name"] / "frame_aligned_videos"
                 / "downscaled" / "448" / relative.name)
        views.append({"id": camera_id, "ego": ego, "video": video})
    if not any(v["ego"] for v in views):
        raise UnavailableClip("No Aria RGB view", [{"reason": "missing_ego_rgb_stream"}])
    if sum(v["ego"] for v in views) != 1:
        raise ValueError("Expected exactly one Aria RGB view")
    return sorted(views, key=lambda v: (not v["ego"], v["id"]))


def take_inputs(take, views, args):
    root = args.calibration_root / take["root_dir"]
    paths = {
        "online": root / "trajectory/online_calibration.jsonl",
        "gopro": root / "trajectory/gopro_calibs.csv",
        "vrs": root / take["vrs_relative_path"],
    }
    if args.pose_root is not None:
        paths["poses"] = args.pose_root / f"{take['take_uid']}.json"
    else:
        # The previous generated directory also contains verbatim released
        # annotations. Prefer those to preserve their calibration and timestamp
        # choices; regenerating from raw trajectories is not always equivalent.
        for split in ("train", "val", "test"):
            released = args.calibration_root / "annotations/ego_pose" / split / "camera_pose" / f"{take['take_uid']}.json"
            if released.is_file():
                paths["poses"] = released
                break
    if "poses" not in paths:
        paths["trajectory"] = root / "trajectory/closed_loop_trajectory.csv"
        paths["timesync"] = args.calibration_root / take["capture"]["root_dir"] / "timesync.csv"
    missing = [{"reason": "missing_input_file", "input": key, "path": str(path)}
               for key, path in paths.items() if not path.is_file()]
    if missing:
        raise UnavailableClip("Missing shared calibration/pose inputs", missing)
    return paths


def load_take_poses(paths, take, args):
    if "poses" in paths:
        return json.loads(paths["poses"].read_text())
    from pi3.utils.egoexo_camera_pose_json import build_camera_pose_json_from_legacy_files

    return build_camera_pose_json_from_legacy_files(
        take_name=take["take_name"], meta_root=str(args.calibration_root), take_meta=take)


def load_take_calibration(paths, take, args):
    from projectaria_tools.core import calibration, data_provider

    # Pose JSON generation uses record zero's T_Device_Camera. Use the same
    # record's projection, and the SDK-loaded sensor size/visibility limits.
    # The SDK can supply defaults when these fields are absent from the VRS.
    with paths["online"].open() as handle:
        record = json.loads(next(handle))
    online = next(c for c in record["CameraCalibrations"] if c["Label"] == "camera-rgb")
    if online["Projection"]["Name"] != "FisheyeRadTanThinPrism":
        raise ValueError("Expected Aria FISHEYE624 online calibration")
    provider = data_provider.create_vrs_data_provider(str(paths["vrs"]))
    factory = provider.get_device_calibration().get_camera_calib("camera-rgb")
    if factory.get_model_name() != calibration.CameraModelType.FISHEYE624:
        raise ValueError("Expected Aria FISHEYE624 VRS calibration")
    params = np.asarray(online["Projection"]["Params"], dtype=float)
    if params.shape != (15,) or not np.isfinite(params).all() or params[0] <= 0:
        raise ValueError("Invalid online RGB projection")
    if online.get("SerialNumber") != factory.get_serial_number():
        raise ValueError("Online and VRS RGB camera serial numbers disagree")
    ego = {"params": params, "size": tuple(map(int, factory.get_image_size())),
           "radius": factory.get_valid_radius(), "angle": factory.get_max_solid_angle(),
           "online_record": 0, "serial": factory.get_serial_number()}
    with paths["gopro"].open(newline="") as handle:
        gopro = {row["cam_uid"]: row for row in csv.DictReader(handle)}
    return {"ego": ego, "gopro": gopro, "poses": load_take_poses(paths, take, args)}


def camera_for_view(view, calibration, clip, source_size):
    obj = calibration["poses"][view["id"]]
    if view["ego"]:
        raw = calibration["ego"]
        if source_size[0] != source_size[1]:
            raise ValueError("Aria RGB source must be square")
        params = fisheye_camera.upright_fisheye624_params(raw["params"], raw["size"], source_size[0])
        # Frame-aligned MP4s are already upright. Rotate the calibration and
        # camera axes CW90 once; do not rotate the decoded pixels again.
        poses = rigid_matrices([obj["camera_extrinsics"][str(i)] for i in clip.frames])
        poses = UPRIGHT_FROM_SENSOR @ poses
        radius = raw["radius"]
        if radius is not None:
            radius *= source_size[0] / raw["size"][0]
        return {"model": "FISHEYE624", "params": params,
                "K": fisheye_camera.fisheye_intrinsics(params), "E": poses,
                "radius": radius, "angle": raw["angle"], "online_record": 0,
                "raw_size": raw["size"], "raw_params": raw["params"].tolist()}
    row = calibration["gopro"][view["id"]]
    if row["intrinsics_type"].upper() not in ("KANNALABRANDTK3", "OPENCV_FISHEYE"):
        raise ValueError(f"Unsupported GoPro calibration: {row['intrinsics_type']}")
    values = np.array([float(row[f"intrinsics_{i}"]) for i in range(8)])
    if not np.isfinite(values).all() or min(values[:2]) <= 0:
        raise ValueError("Invalid GoPro calibration")
    native_size = (int(row["image_width"]), int(row["image_height"]))
    if abs((source_size[0] / source_size[1]) / (native_size[0] / native_size[1]) - 1) > .005:
        raise ValueError("GoPro video orientation/aspect ratio disagrees with calibration")
    K = np.array([[values[0], 0, values[2]], [0, values[1], values[3]], [0, 0, 1.]])
    return {"model": "OPENCV_FISHEYE", "K": scale_K(K, native_size, source_size),
            "D": values[4:], "E": np.repeat(rigid_matrices(obj["camera_extrinsics"]), len(clip.frames), axis=0),
            "raw_size": native_size, "raw_params": values.tolist(), "source_model": row["intrinsics_type"]}


def calibration_gaps(clip, views, poses, gopro):
    """Report incomplete released calibration before any RGB decoding."""
    gaps = []
    for view in views:
        camera_id = view["id"]
        obj = poses.get(camera_id, {})
        if view["ego"]:
            available = obj.get("camera_extrinsics", {})
            missing = [int(i) for i in clip.frames if str(i) not in available]
            if missing:
                gaps.append({"camera": camera_id, "reason": "missing_ego_poses", "source_frame_numbers": missing})
        else:
            if camera_id not in gopro:
                gaps.append({"camera": camera_id, "reason": "missing_raw_gopro_calibration"})
            if "camera_extrinsics" not in obj:
                gaps.append({"camera": camera_id, "reason": "missing_exo_pose"})
    return gaps


def select_available_views(clip, views, calibration):
    """Require complete ego inputs and retain each exo with all required inputs.

    This checks presence only. Malformed parameters and decoding errors remain
    export failures rather than being mistaken for unavailable cameras.
    """
    gaps = calibration_gaps(clip, views, calibration["poses"], calibration["gopro"])
    gaps.extend({"camera": v["id"], "reason": "missing_video", "path": str(v["video"])}
                for v in views if not v["video"].is_file())
    ego_ids = {v["id"] for v in views if v["ego"]}
    if len(ego_ids) != 1:
        raise ValueError("Expected exactly one Aria RGB view")
    if any(g["camera"] in ego_ids for g in gaps):
        raise UnavailableClip("Incomplete ego inputs", gaps)
    skipped = []
    selected = []
    for view in views:
        reasons = [g["reason"] for g in gaps if g["camera"] == view["id"]]
        if reasons:
            skipped.append({"camera": view["id"], "video": str(view["video"]), "reasons": reasons})
        else:
            selected.append(view)
    if not any(not v["ego"] for v in selected):
        raise UnavailableClip("No exo view with video, calibration and pose", gaps)
    return selected, skipped


def cached_take_calibration(clip, take, paths, args, cache):
    """Share one take's calibration between adjacent clips, including dry runs."""
    key = (clip.take, tuple((str(p), identity(p)) for p in paths.values()))
    if cache.get("key") != key:
        calibration = load_take_calibration(paths, take, args)
        pose_meta = calibration["poses"]["metadata"]
        if pose_meta["take_name"] != clip.take or pose_meta["take_uid"] != take["take_uid"]:
            raise ValueError("Camera poses belong to a different take")
        cache.update(key=key, calibration=calibration)
    return cache["calibration"]


def read_clip(video, clip):
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open {video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid FPS: {video}")
        if clip.end >= round(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError(f"Clip ends beyond video: {video}, frame {clip.end}")
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, clip.start):
            raise ValueError(f"Cannot seek {video} to frame {clip.start}")
        frames = []
        for index in clip.frames:
            if abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - index) > .1:
                raise ValueError(f"Frame seek mismatch at {video}:{index}")
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Missing source frame {video}:{index}")
            if frames and frame.shape != frames[0].shape:
                raise ValueError("Video dimensions changed within clip")
            frames.append(frame)
        return frames, fps
    finally:
        cap.release()


def project_gopro(rays, K, distortion):
    xy = rays[..., :2] / rays[..., 2:3]
    radius = np.linalg.norm(xy, axis=-1)
    theta = np.arctan(radius)
    theta_d = theta * (1 + sum(k * theta ** (2 * i + 2) for i, k in enumerate(distortion)))
    xy = xy * np.divide(theta_d, radius, out=np.ones_like(radius), where=radius > 1e-12)[..., None]
    return xy * np.array([K[0, 0], K[1, 1]]) + K[:2, 2]


def gopro_map(camera, support, size, focal, sample_size=None, outer_edges=False):
    width, height = size
    sw, sh = sample_size or size
    start, xmax, ymax = (-.5, width - .5, height - .5) if outer_edges else (0, width - 1, height - 1)
    xx, yy = np.meshgrid(np.linspace(start, xmax, sw), np.linspace(start, ymax, sh))
    rays = np.stack(((xx - (width - 1) / 2) / focal,
                     (yy - (height - 1) / 2) / focal, np.ones_like(xx)), axis=-1)
    pixels = project_gopro(rays, camera["K"], camera["D"])
    mx, my = pixels[..., 0].astype(np.float32), pixels[..., 1].astype(np.float32)
    h, w = support.shape
    x, y = np.floor(mx).astype(int), np.floor(my).astype(int)
    valid = (x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1)
    x, y = np.clip(x, 0, w - 2), np.clip(y, 0, h - 2)
    valid &= support[y, x] & support[y + 1, x] & support[y, x + 1] & support[y + 1, x + 1]
    K = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1.]])
    return mx, my, valid, K


def gopro_crop(camera, support, size, search_edge):
    scale = min(1, search_edge / max(size))
    small = tuple(max(2, round(v * scale)) for v in size)
    lo, hi = max(size) * .01, float(max(size))
    for _ in range(16):
        if gopro_map(camera, support, size, hi, small, True)[2].all():
            break
        hi *= 2
    else:
        raise ValueError("GoPro optical center is outside usable image support")
    for _ in range(28):
        mid = (lo + hi) / 2
        if gopro_map(camera, support, size, mid, small, True)[2].all():
            hi = mid
        else:
            lo = mid
    focal = hi * 1.0001
    for attempt in range(16):
        result = gopro_map(camera, support, size, focal)
        if result[2].all():
            return result
        focal *= 1 + 2 ** attempt / search_edge
    raise ValueError("GoPro crop is not fully valid")


def sdk_angular_contour(params, angle, samples=2048):
    """Continuous source-pixel curve at exactly the SDK cone half-angle."""
    if not np.isfinite(angle) or not 0 < angle < np.pi / 2:
        raise ValueError("A forward pinhole requires an SDK half-angle below 90 degrees")
    phi = np.linspace(0, 2 * np.pi, samples, endpoint=False)
    rays = np.column_stack((np.cos(phi) * np.tan(angle),
                            np.sin(phi) * np.tan(angle), np.ones(samples)))
    return fisheye_camera.project_fisheye624(rays, params)


def sdk_angular_support(params, angle, size):
    """Classify source pixel centers by their SDK-unprojected ray angle.

    The SDK's separate radius restriction is intentionally disabled. Do not
    erode this mask or infer a smaller angular boundary from dark image content.
    """
    from projectaria_tools.core import calibration, sophus

    sdk_angular_contour(params, angle)  # Validate the forward cone.
    width, height = size
    camera = calibration.CameraCalibration(
        "camera-rgb", calibration.CameraModelType.FISHEYE624, params,
        sophus.SE3(), width, height, None, angle, "angular-support")
    yy, xx = np.indices((height, width), dtype=float)
    pixels = np.column_stack((xx.ravel(), yy.ravel()))
    rays = np.asarray([camera.unproject_no_checks(pixel) for pixel in pixels])
    angles = np.arctan2(np.linalg.norm(rays[:, :2], axis=1), rays[:, 2])
    valid = np.isfinite(rays).all(axis=1) & (angles <= angle)
    return valid.reshape(height, width)


def angular_pinhole_map(camera, source_size, size, focal, sample_size=None, outer_edges=False):
    """Check the output ray angle directly, with bilinear *sensor* bounds only.

    Requiring all four neighbours inside an angular source mask would shrink
    the cone by an extra source pixel, so we do not impose that restriction.
    """
    width, height = size
    sw, sh = sample_size or size
    start, xmax, ymax = (-.5, width - .5, height - .5) if outer_edges else (0, width - 1, height - 1)
    xx, yy = np.meshgrid(np.linspace(start, xmax, sw), np.linspace(start, ymax, sh))
    rays = np.stack(((xx - (width - 1) / 2) / focal,
                     (yy - (height - 1) / 2) / focal, np.ones_like(xx)), axis=-1)
    pixels = fisheye_camera.project_fisheye624(rays, camera["params"])
    mx, my = pixels[..., 0].astype(np.float32), pixels[..., 1].astype(np.float32)
    valid = np.isfinite(pixels).all(axis=-1)
    valid &= (mx >= 0) & (mx < source_size[0] - 1) & (my >= 0) & (my < source_size[1] - 1)
    valid &= np.arctan(np.linalg.norm(rays[..., :2], axis=-1)) <= camera["angle"]
    K = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1.]])
    return mx, my, valid, K


def angular_pinhole_views(camera, source_size, size, search_edge):
    # Outer rectangle corners touch the SDK cone. There is no extra FOV margin
    # or 1.0001 focal-length multiplier in this mode.
    angle = camera["angle"]
    sdk_angular_contour(camera["params"], angle)
    minimum_focal = float(np.hypot(size[0] / 2, size[1] / 2) / np.tan(angle))
    scale = min(1., search_edge / max(size))
    small = tuple(max(2, round(v * scale)) for v in size)

    def map_at(focal, coarse=False):
        return angular_pinhole_map(camera, source_size, size, focal,
                                   small if coarse else None, outer_edges=coarse)

    focal = minimum_focal
    # If the source sensor clips the cone, find a rectangle it can actually
    # supply. Every final output pixel must still pass the direct ray test.
    coarse_valid = map_at(focal, True)[2].all()
    crop = map_at(focal)
    if not coarse_valid or not crop[2].all():
        lo, hi = focal, focal * 2
        for _ in range(16):
            if map_at(hi, True)[2].all() and map_at(hi)[2].all():
                break
            hi *= 2
        else:
            raise ValueError("No angular pinhole crop fits the source sensor")
        for _ in range(28):
            mid = (lo + hi) / 2
            if map_at(mid, True)[2].all() and map_at(mid)[2].all():
                hi = mid
            else:
                lo = mid
        focal = hi
        crop = map_at(focal)
    full = map_at((min(size) - 1) / (2 * np.tan(angle)))
    if not full[2].any():
        raise ValueError("SDK cone has no usable pinhole pixels")
    return {"pinhole_full": full, "pinhole_crop": crop}, {
        "angular_only_crop_focal_px": minimum_focal,
        "crop_focal_px": float(focal),
        "sensor_bounds_required_narrowing": bool(focal > minimum_focal),
        "additional_focal_safety_multiplier": 1.0,
    }


def mappings(camera, frames, size, args):
    source_size = frames[0].shape[1::-1]
    margin = args.margin_fraction * min(source_size)
    if camera["model"] == "FISHEYE624" and args.ego_support == "sdk-angle":
        support = sdk_angular_support(camera["params"], camera["angle"], source_size)
        variants, selection = angular_pinhole_views(camera, source_size, size, args.fov_search_edge)
        info = {"support_policy": "sdk-angle", "boundary": {
                    "model": "sdk_angular_limit", "half_angle_rad": camera["angle"],
                    "definition": "projected rays at exactly the SDK half-angle; clipped by the source image"},
                "safety_margin_source_px": 0., "sample_frame_indices": [], "calibration_fallback": False,
                "sdk_max_solid_angle_rad": camera["angle"], "sdk_valid_radius_source_px": camera["radius"],
                "valid_radius_applied": False, "detected_boundary_applied": False,
                "pinhole_sampling": "output-ray angle plus bilinear source-sensor bounds",
                "fov_selection": selection}
    elif camera["model"] == "FISHEYE624":
        ids = np.unique(np.linspace(0, len(frames) - 1, min(args.samples, len(frames)), dtype=int))
        gray = [cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY) for i in ids]
        fit, _, _, _ = boundary.detect_boundary(gray, camera["params"], camera["angle"], source_size)
        if not fit.accepted:
            margin = max(margin, .025 * min(source_size))
        support = boundary.source_support(camera["params"], source_size, camera["radius"], camera["angle"], fit, margin)
        crop = boundary.choose_pinhole(camera["params"], support, camera["angle"], size, search_edge=args.fov_search_edge)
        full = boundary.covering_pinhole(camera["params"], support, camera["angle"], size)
        info = {"support_policy": "conservative", "boundary": fit.to_dict(), "safety_margin_source_px": margin,
                "sdk_max_solid_angle_rad": camera["angle"], "sdk_valid_radius_source_px": camera["radius"],
                "valid_radius_applied": camera["radius"] is not None, "detected_boundary_applied": fit.accepted,
                "sample_frame_indices": ids.tolist(), "calibration_fallback": not fit.accepted}
        variants = {"pinhole_full": full, "pinhole_crop": crop}
    else:
        # GoPros fill their rectangular sensor. Do not interpret dark objects
        # in the scene as a circular Aria-style lens boundary.
        w, h = source_size
        y, x = np.indices((h, w))
        support = (x >= margin) & (x <= w - 1 - margin) & (y >= margin) & (y <= h - 1 - margin)
        variants = {"pinhole_crop": gopro_crop(camera, support, size, args.fov_search_edge)}
        info = {"boundary": {"model": "sensor_rectangle"}, "safety_margin_source_px": margin}
    return support.astype(bool), variants, info


def verify_video(path, count, size, fps):
    cap = cv2.VideoCapture(str(path))
    decoded = 0
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - fps) > 1e-3:
            raise ValueError(f"Encoded video FPS/open failure: {path}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1::-1] != tuple(size):
                raise ValueError(f"Encoded video dimension mismatch: {path}")
            decoded += 1
    finally:
        cap.release()
    if decoded != count:
        raise ValueError(f"Encoded {decoded} frames; expected {count}: {path}")


def encode_video(path, frames, size, fps, args, mapping=None):
    command = [args.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
               "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-crf", str(args.crf), "-preset", args.preset, "-threads", str(args.threads),
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
        try:
            for index, frame in enumerate(frames):
                if mapping is not None:
                    mx, my, valid, _ = mapping
                    output = cv2.remap(frame, mx, my, cv2.INTER_LINEAR)
                    output[~valid] = 0
                elif frame.shape[1::-1] != size:
                    output = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                else:
                    output = frame
                if index == 0:
                    write_image(path.parent / "frame_000000.jpg", output)
                process.stdin.write(output.tobytes())
            process.stdin.close()
            if process.wait() != 0:
                errors.seek(0)
                raise RuntimeError(errors.read().decode(errors="replace"))
        except BaseException:
            if process.poll() is None:
                process.kill()
            process.wait()
            raise
        finally:
            if not process.stdin.closed:
                process.stdin.close()
    verify_video(path, len(frames), size, fps)


def export_view(destination, view, calibration, clip, args):
    frames, fps = read_clip(view["video"], clip)
    source_size = frames[0].shape[1::-1]
    size = output_size(source_size, args.short_side)
    camera = camera_for_view(view, calibration, clip, source_size)
    support, variants, info = mappings(camera, frames, size, args)
    directory = destination / (("ego_" if view["ego"] else "exo_") + view["id"])
    directory.mkdir()
    overlay = frames[0].copy()
    if info.get("support_policy") == "sdk-angle":
        contour = sdk_angular_contour(camera["params"], camera["angle"])
        # Draw the mathematical angular boundary with subpixel coordinates,
        # rather than the staircase edge of the rasterized validity mask.
        cv2.polylines(overlay, [np.rint(contour * 256).astype(np.int32)], True,
                      (0, 255, 0), 2, lineType=cv2.LINE_AA, shift=8)
    else:
        contours, _ = cv2.findContours(support.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)
    mx, my = variants["pinhole_crop"][:2]
    for x, y in [(mx[0], my[0]), (mx[-1], my[-1]), (mx[:, 0], my[:, 0]), (mx[:, -1], my[:, -1])]:
        points = np.rint(np.column_stack((x, y))).astype(np.int32)
        cv2.polylines(overlay, [points], False, (255, 0, 255), 2)
    write_image(directory / "boundary_000000.jpg", overlay)
    reports = {}
    for setting, mapping in {"fisheye": None, **variants}.items():
        output = directory / setting
        output.mkdir()
        if mapping is None:
            K = scale_K(camera["K"], source_size, size)
            valid = cv2.resize(support.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
            distortion = {"model": camera["model"], "image_size_wh": size,
                          "intrinsics": K.tolist(), "source_image_size_wh": source_size,
                          "source_native_size_wh": camera["raw_size"], "source_native_projection_params": camera["raw_params"]}
            if view["ego"]:
                params = camera["params"].copy()
                params[0], params[1:3] = K[0, 0], K[:2, 2]
                sdk_radius = None if camera["radius"] is None else camera["radius"] * size[0] / source_size[0]
                angular_only = info["support_policy"] == "sdk-angle"
                if angular_only and size != source_size:
                    valid = sdk_angular_support(params, camera["angle"], size)
                distortion.update(projection_params=params.tolist(),
                                  parameter_order=fisheye_camera.PARAMETER_ORDER,
                                  max_solid_angle_rad=camera["angle"],
                                  valid_radius_px=None if angular_only else sdk_radius,
                                  source_sdk_valid_radius_px=sdk_radius,
                                  valid_radius_applied=not angular_only and sdk_radius is not None,
                                  support_policy=info["support_policy"],
                                  online_calibration_record=0)
            else:
                distortion.update(distortion_coeffs=camera["D"].tolist(),
                                  coefficient_order=["k1", "k2", "k3", "k4"],
                                  source_model=camera["source_model"])
            write_json(output / "distortion.json", distortion)
        else:
            _, _, valid, K = mapping
        np.savetxt(output / "intrinsics.txt", np.tile(K.reshape(1, 9), (len(frames), 1)), fmt="%.17g")
        np.savetxt(output / "extrinsics.txt", camera["E"].reshape(len(frames), 16), fmt="%.17g")
        write_image(output / "valid_mask.png", valid.astype(np.uint8) * 255)
        encode_video(output / "video.mp4", frames, size, fps, args, mapping)
        report = {"camera_id": view["id"], "camera_setting": setting,
                  "camera_model": camera["model"] if mapping is None else "pinhole",
                  "source_video": str(view["video"]), "source_image_size_wh": source_size,
                  "image_size_wh": size, "intrinsics": K.tolist(), "fps": fps,
                  "num_frames": len(frames), "valid_output_fraction": float(valid.mean()),
                  "valid_mask": "255 = valid, 0 = invalid; fixed for the entire clip",
                  "extrinsics": "world_to_camera", "camera_axes": "x right, y down, z forward; upright image",
                  "image_rotation": "source MP4 pixels remain upright",
                  "pose_rotation": "sensor_to_upright_CW90" if view["ego"] else "identity",
                  "distortion_file": "distortion.json" if mapping is None else None,
                  "video_encoding": {"codec": "libx264", "crf": args.crf, "preset": args.preset, "pixel_format": "yuv420p", "audio": False},
                  **info}
        if mapping is not None:
            fov = np.rad2deg(2 * np.arctan(np.array(size) / (2 * K[0, 0])))
            report.update(horizontal_fov_deg=float(fov[0]), vertical_fov_deg=float(fov[1]),
                          fov_convention="angle between outer pixel edges",
                          source_model=camera["model"],
                          source_intrinsics=camera["K"].tolist(),
                          source_projection_params=(camera["params"].tolist() if view["ego"] else camera["D"].tolist()))
        write_json(output / "report.json", report)
        reports[setting] = report
    tqdm.write(f"  {directory.name}: {size[0]}x{size[1]}, {len(frames)} frames, "
               f"crop FOV {reports['pinhole_crop']['horizontal_fov_deg']:.1f} x {reports['pinhole_crop']['vertical_fov_deg']:.1f} deg")
    return directory.name, reports


def identity(path):
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def signature(clip, views, paths, args):
    files = [args.csv, args.takes_json, *paths.values()]
    inputs = {str(p): identity(p) for p in files}
    # Include every candidate video, even an omitted camera's missing file, so
    # restoring that file invalidates resume and reconsiders camera eligibility.
    inputs.update({str(v["video"]): identity(v["video"]) if v["video"].is_file() else None
                   for v in views})
    settings = {k: getattr(args, k) for k in ("short_side", "crf", "preset", "threads", "samples", "ego_support", "margin_fraction", "fov_search_edge", "ffmpeg")}
    digest = hashlib.sha256()
    modules = [Path(__file__), Path(boundary.__file__), Path(fisheye_camera.__file__)]
    if "poses" not in paths:
        from pi3.utils import egoexo_camera_pose_json, egoexo_take_data

        modules.extend([Path(egoexo_camera_pose_json.__file__), Path(egoexo_take_data.__file__)])
    for module in modules:
        digest.update(module.read_bytes())
    obj = {"clip": clip.__dict__, "settings": settings,
           "implementation": digest.hexdigest(), "inputs": inputs,
           "versions": {"numpy": np.__version__, "opencv": cv2.__version__, "aria": version("projectaria-tools")}}
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def can_resume(destination, expected, *, clip_key=None):
    """Verify saved outputs; expected=None explicitly ignores input/code changes."""
    try:
        state = json.loads((destination / "batch_state.json").read_text())
        metadata = json.loads((destination / "metadata.json").read_text())
        if metadata["schema"] != SCHEMA or metadata["complete"] is not True:
            return False
        if clip_key is not None and metadata["clip"] != clip_key:
            return False
        if expected is not None and state["signature"] != expected:
            return False
        if not isinstance(state["outputs"], dict) or not {"metadata.json", "index.html"}.issubset(state["outputs"]):
            return False
        for name, saved in state["outputs"].items():
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or saved["size"] <= 0 or identity(destination / path) != saved:
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def check_destination(destination, clip, overwrite):
    if not destination.exists():
        return
    if not overwrite:
        raise FileExistsError(f"Output exists; use --resume or --overwrite: {destination}")
    try:
        metadata = json.loads((destination / "metadata.json").read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"Refusing to replace unrecognized output: {destination}") from error
    if metadata.get("schema") != SCHEMA or metadata.get("clip") != clip.key:
        raise ValueError(f"Refusing to replace unrelated output: {destination}")


def write_gallery(stage, reports, clip):
    rows = []
    for view, settings in reports.items():
        cells = []
        for setting in settings:
            path = f"{view}/{setting}"
            cells.append(f'<td><h3>{html.escape(setting)}</h3><a href="{path}/video.mp4">'
                         f'<img width="320" src="{path}/frame_000000.jpg"></a><br>'
                         f'<a href="{path}/valid_mask.png">validity mask</a></td>')
        rows.append(f'<tr><th>{html.escape(view)}<br><a href="{view}/boundary_000000.jpg">boundary</a></th>{"".join(cells)}</tr>')
    (stage / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>EgoExo views</title>'
                                    '<style>body{font-family:sans-serif;background:#eee}td,th{padding:12px}</style>'
                                    f'<h1>{html.escape(clip.key)}</h1><p>Click a preview to open its video.</p><table>{"".join(rows)}</table>')


def install_stage(stage, destination):
    backup = destination.with_name(destination.name + ".previous")
    if backup.exists():
        raise FileExistsError(f"Previous interrupted replacement needs inspection: {backup}")
    replacing = destination.exists()
    if replacing:
        destination.rename(backup)
    try:
        stage.rename(destination)
    except BaseException:
        if replacing:
            backup.rename(destination)
        raise
    if replacing:
        shutil.rmtree(backup)


def process_clip(clip, take, views, paths, calibration, args, expected):
    selected, skipped_exo_views = select_available_views(clip, views, calibration)
    destination = args.output_root / clip.key
    check_destination(destination, clip, args.overwrite)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}.stage-", dir=destination.parent))
    try:
        reports = {}
        for view in selected:
            name, report = export_view(stage, view, calibration, clip, args)
            reports[name] = report
        rates = [next(iter(settings.values()))["fps"] for settings in reports.values()]
        if not np.allclose(rates, rates[0], atol=1e-3, rtol=0):
            raise ValueError("Ego/exo frame rates disagree")
        metadata = {"schema": SCHEMA, "complete": True, "clip": clip.key,
                    "take_name": clip.take, "take_uid": take["take_uid"], "split": clip.split,
                    "source_frame_numbers": clip.frames.tolist(), "frame_range_inclusive": [clip.start, clip.end],
                    "num_frames": len(clip.frames), "fps": rates[0], "length_unit": "meter",
                    "extrinsics": "world_to_camera", "extrinsics_format": "one row per frame, 16 row-major values (4x4)",
                    "intrinsics_format": "one row per frame, 9 row-major values (3x3)",
                    "source_csv": str(args.csv), "calibration_inputs": {k: str(v) for k, v in paths.items()},
                    "pose_source": "camera_pose_json" if "poses" in paths else "trajectory_timesync",
                    "views": {v: {s: f"{v}/{s}/report.json" for s in variants} for v, variants in reports.items()},
                    "skipped_exo_views": skipped_exo_views,
                    "camera_ids_without_frame_aligned_rgb": sorted({c["cam_id"] for c in take["capture"]["cameras"]} - {v["id"] for v in views})}
        write_json(stage / "metadata.json", metadata)
        write_gallery(stage, reports, clip)
        if signature(clip, views, paths, args) != expected:
            raise RuntimeError("Inputs changed while processing; clip was not installed")
        outputs = {str(p.relative_to(stage)): identity(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        write_json(stage / "batch_state.json", {"signature": expected, "outputs": outputs})
        install_stage(stage, destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=SCRATCH.parent / "egox_dataset_info.csv")
    parser.add_argument("--video-root", type=Path, default=SCRATCH, help="Root containing takes/*/frame_aligned_videos/downscaled/448")
    parser.add_argument("--calibration-root", type=Path, default=Path("data/egoexo"))
    parser.add_argument("--pose-root", type=Path,
                        help="Optional camera_pose JSON override; default: released poses under --calibration-root, otherwise derive from trajectories")
    parser.add_argument("--takes-json", type=Path, default=SCRATCH / "ee4d_motion_uniegomotion/takes.json")
    parser.add_argument("--output-root", type=Path, default=HERE / "results")
    parser.add_argument("--short-side", type=int, default=448)
    parser.add_argument("--crf", type=int, default=24)
    parser.add_argument("--preset", choices=["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"], default="medium")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--ego-support", choices=["sdk-angle", "conservative"], default="sdk-angle",
                        help="Aria support: exact SDK angular cone (default), or radius/boundary with safety margin")
    parser.add_argument("--margin-fraction", type=float, default=.01,
                        help="Source border margin for exo and conservative ego mode; ignored by sdk-angle ego mode")
    parser.add_argument("--fov-search-edge", type=int, default=224)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    parser.add_argument("--takes", nargs="+", help="Only these take names")
    parser.add_argument("--clips", nargs="+", help="Only these take/000000_000048 clip keys")
    parser.add_argument("--split", choices=["all", "train", "val", "test"], default="all")
    parser.add_argument("--max-clips", type=int)
    parser.add_argument("--num_workers", "--num-workers", type=int, default=1,
                        help="Total independent workers sharing the clip selection (default: 1)")
    parser.add_argument("--worker_id", "--worker-id", type=int, default=0,
                        help="Zero-based worker index; launch each worker separately (default: 0)")
    parser.add_argument("--dry-run", action="store_true", help="Check video/calibration/pose presence and list eligible views without RGB decoding or writing")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-complete", action="store_true",
                        help="Reuse complete clips with intact saved outputs even when code, settings or inputs changed; check before loading clip inputs")
    parser.add_argument("--overwrite", action="store_true", help="Stage replacements of this exporter's own outputs")
    parser.add_argument("--continue-on-error", action="store_true")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.num_workers < 1 or not 0 <= args.worker_id < args.num_workers:
        parser.error("Require num_workers >= 1 and 0 <= worker_id < num_workers")
    if (args.short_side < 32 or args.short_side % 2 or not 0 <= args.crf <= 51
            or args.threads < 1 or args.samples < 1 or not 0 <= args.margin_fraction < .25
            or args.fov_search_edge < 16 or (args.max_clips is not None and args.max_clips < 1)):
        parser.error("Invalid dimensions, encoding, sampling, margin, or clip limit")
    for name in ("csv", "video_root", "calibration_root", "pose_root", "takes_json", "output_root"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).expanduser().resolve())
    for source in (args.video_root, args.calibration_root, args.pose_root):
        if source is None:
            continue
        if args.output_root == source or args.output_root.is_relative_to(source) or source.is_relative_to(args.output_root):
            parser.error("Output root must be separate from source data")
    clips = load_selection(args.csv)
    if args.takes:
        unknown = set(args.takes) - {c.take for c in clips}
        if unknown:
            parser.error(f"Unknown selected takes: {sorted(unknown)}")
        clips = [c for c in clips if c.take in args.takes]
    if args.clips:
        unknown = set(args.clips) - {c.key for c in clips}
        if unknown:
            parser.error(f"Unknown selected clips: {sorted(unknown)}")
        clips = [c for c in clips if c.key in args.clips]
    clips = [c for c in clips if args.split == "all" or c.split == args.split]
    if args.max_clips:
        clips = clips[:args.max_clips]
    if not clips:
        parser.error("No clips match selection")
    selected_count = len(clips)
    clips = [clip for clip in clips if worker_owner(clip, args.num_workers) == args.worker_id]
    takes = {t["take_name"]: t for t in json.loads(args.takes_json.read_text())} if clips else {}
    cv2.setNumThreads(args.threads)
    print(f"Worker {args.worker_id}/{args.num_workers}: {len(clips)} of {selected_count} clips assigned / "
          f"{len({c.take for c in clips})} takes; output: {args.output_root}", flush=True)
    if args.dry_run:
        total = unavailable = failed = reused = 0
        cache = {}
        for clip in clips:
            try:
                if args.skip_complete and can_resume(args.output_root / clip.key, None, clip_key=clip.key):
                    reused += 1
                    print(f"SKIP COMPLETE {clip.key}: verified saved outputs")
                    continue
                take = takes[clip.take]
                views = discover_views(take, args)
                paths = take_inputs(take, views, args)
                calibration = cached_take_calibration(clip, take, paths, args, cache)
                selected, skipped = select_available_views(clip, views, calibration)
                total += sum(3 if v["ego"] else 2 for v in selected)
                print(f"  {clip.key} [{clip.split}] {len(clip.frames)} frames; "
                      f"eligible views: {', '.join(v['id'] for v in selected)}")
                if skipped:
                    print("    skipped exo views: " + json.dumps(skipped))
            except UnavailableClip as error:
                unavailable += 1
                print(f"UNAVAILABLE {clip.key}: {error}")
            except Exception as error:
                failed += 1
                print(f"FAILED {clip.key}: {type(error).__name__}: {error}")
                if not args.continue_on_error:
                    break
        print(f"Checked input availability; planned videos: {total}; "
              f"{unavailable} unavailable clips; {failed} failures; "
              f"{reused} complete clips skipped. No files written.")
        return int(bool(failed))
    if clips:
        ffmpeg = shutil.which(args.ffmpeg)
        if ffmpeg is None:
            parser.error(f"FFmpeg not found: {args.ffmpeg}")
        args.ffmpeg = ffmpeg
        encoders = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, check=True)
        if "libx264" not in encoders.stdout:
            parser.error("FFmpeg must include libx264")
    args.output_root.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.num_workers == 1 else f".worker_{args.worker_id:03d}_of_{args.num_workers:03d}"
    summary_path = args.output_root / f"batch_summary{suffix}.json"
    temporary = args.output_root / f".batch_summary{suffix}.tmp.json"
    with ExitStack() as locks:
        try:
            # Sharded jobs may coexist; single-worker and legacy exporters
            # retain exclusive access to the root.
            locks.enter_context(output_lock(args.output_root / ".export.lock", shared=args.num_workers > 1))
            if args.num_workers > 1:
                locks.enter_context(output_lock(args.output_root / f".export{suffix}.lock"))
        except RuntimeError as error:
            parser.error(str(error))
        summary = {"selected_clips": selected_count, "assigned_clips": len(clips),
                   "num_workers": args.num_workers, "worker_id": args.worker_id,
                   "skip_complete": args.skip_complete,
                   "worker_partition": "sha256(clip.key) first 8 bytes, big endian, modulo num_workers",
                   "processed": [], "skipped": [], "unavailable": [], "skipped_exo_views": [], "failed": []}
        write_json(temporary, summary)
        temporary.replace(summary_path)
        cache = {}
        for clip in tqdm(clips, desc=f"EgoExo worker {args.worker_id}", unit="clip", file=sys.stdout, dynamic_ncols=True):
            try:
                # Also guard overlapping selections or different worker counts.
                with output_lock(args.output_root / ".clip_locks" / f"{clip.key}.lock"):
                    destination = args.output_root / clip.key
                    if args.skip_complete and can_resume(destination, None, clip_key=clip.key):
                        saved = json.loads((destination / "metadata.json").read_text())
                        if saved.get("skipped_exo_views"):
                            summary["skipped_exo_views"].append({"clip": clip.key, "views": saved["skipped_exo_views"]})
                        summary["skipped"].append(clip.key)
                        tqdm.write(f"SKIP COMPLETE {clip.key}: verified saved outputs")
                        continue
                    take = takes[clip.take]
                    views = discover_views(take, args)
                    paths = take_inputs(take, views, args)
                    expected = signature(clip, views, paths, args)
                    calibration = cached_take_calibration(clip, take, paths, args, cache)
                    _, skipped = select_available_views(clip, views, calibration)
                    if skipped:
                        summary["skipped_exo_views"].append({"clip": clip.key, "views": skipped})
                        tqdm.write(f"SKIP EXO {clip.key}: " + json.dumps(skipped))
                    if args.resume and can_resume(destination, expected, clip_key=clip.key):
                        summary["skipped"].append(clip.key)
                        continue
                    check_destination(args.output_root / clip.key, clip, args.overwrite)
                    tqdm.write(clip.key)
                    process_clip(clip, take, views, paths, calibration, args, expected)
                    summary["processed"].append(clip.key)
            except UnavailableClip as error:
                summary["unavailable"].append({"clip": clip.key, "error": str(error), "gaps": error.gaps})
                tqdm.write(f"UNAVAILABLE {clip.key}: {error}")
            except Exception as error:
                summary["failed"].append({"clip": clip.key, "error": f"{type(error).__name__}: {error}"})
                tqdm.write(f"FAILED {clip.key}: {error}")
                if not args.continue_on_error:
                    break
            finally:
                write_json(temporary, summary)
                temporary.replace(summary_path)
        print(f"Finished: {len(summary['processed'])} processed, {len(summary['skipped'])} resumed, "
              f"{len(summary['unavailable'])} unavailable, {len(summary['failed'])} failed", flush=True)
        return int(bool(summary["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
