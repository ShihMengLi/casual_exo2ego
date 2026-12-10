"""Prepared camera validation and rectangular Aria/GoPro mesh rendering."""

from pathlib import Path

import cv2
import numpy as np

from EgoX.datasets.egohtr.smplx_rendering import geometry, render as shared
from EgoX.datasets.egoexo.pinhole_rectification import prepare_selected_clips as prepared

SETTINGS = ("fisheye", "pinhole_full", "pinhole_crop")


def load_metadata(directory):
    meta = shared.read_json(directory / "metadata.json")
    if (meta.get("schema") != prepared.SCHEMA or meta.get("complete") is not True
            or meta.get("clip") != f"{directory.parent.name}/{directory.name}"
            or meta.get("take_name") != directory.parent.name
            or meta.get("length_unit") != "meter" or meta.get("extrinsics") != "world_to_camera"):
        raise ValueError(f"Require a completed prepared EgoExo clip: {directory}")
    n, fps = meta["num_frames"], meta["fps"]
    start, end = meta["frame_range_inclusive"]
    if (start < 0 or n < 1 or not np.isfinite(fps) or fps <= 0 or n != end - start + 1
            or meta["source_frame_numbers"] != list(range(start, end + 1))):
        raise ValueError("Invalid prepared frame timeline")
    return meta


def selected_settings(meta, views, settings):
    """All existing settings by default; ego/exo are groups, other names exact."""
    available = meta["views"]
    if views:
        for requested in views:
            if requested not in ("ego", "exo") and requested not in available:
                raise ValueError(f"Requested camera absent from {meta['clip']}: {requested}")
    pairs = []
    for view, variants in sorted(available.items()):
        if Path(view).name != view or not view.startswith(("ego_", "exo_")):
            raise ValueError(f"Invalid view name: {view}")
        if views and not any(v == view or view.startswith(v + "_") for v in views):
            continue
        for setting in SETTINGS:
            if setting not in settings or setting not in variants:
                continue
            if variants[setting] != f"{view}/{setting}/report.json":
                raise ValueError(f"Invalid prepared report path: {view}/{setting}")
            pairs.append((view, setting))
    if not pairs:
        raise ValueError(f"No requested camera settings in {meta['clip']}")
    return pairs


def load_camera(directory, meta, view, setting, short_side):
    source = directory / view / setting
    report = shared.read_json(source / "report.json")
    n = meta["num_frames"]
    wh = tuple(report["image_size_wh"])
    model = report["camera_model"]
    expected = ("FISHEYE624" if view.startswith("ego_") else "OPENCV_FISHEYE") if setting == "fisheye" else "pinhole"
    if (model != expected or report.get("camera_setting") != setting
            or report.get("extrinsics") != "world_to_camera" or report["num_frames"] != n
            or not np.isclose(report["fps"], meta["fps"], atol=1e-3, rtol=0)
            or len(wh) != 2 or min(wh) < 2):
        raise ValueError(f"Invalid prepared camera report: {source}")
    Ks = np.loadtxt(source / "intrinsics.txt", ndmin=2)
    Es = np.loadtxt(source / "extrinsics.txt", ndmin=2)
    if Ks.shape != (n, 9) or Es.shape != (n, 16):
        raise ValueError(f"Calibration rows disagree with timeline: {source}")
    Ks = Ks.reshape(n, 3, 3)
    Es = prepared.rigid_matrices(Es.reshape(n, 4, 4))
    if (not np.isfinite(Ks).all() or np.any(Ks[:, (0, 1), (0, 1)] <= 0)
            or not np.allclose(Ks, report["intrinsics"], atol=1e-6, rtol=0)
            or not np.allclose(Ks[:, 2], [0, 0, 1], atol=1e-8)
            or not np.allclose(Ks[:, (0, 1), (1, 0)], 0, atol=1e-8)):
        raise ValueError(f"Invalid fixed prepared intrinsics: {source}")
    mask = cv2.imread(str(source / "valid_mask.png"), cv2.IMREAD_GRAYSCALE)
    if (mask is None or mask.shape != wh[::-1] or not np.isin(mask, [0, 255]).all()
            or not mask.any()):
        raise ValueError(f"Invalid prepared camera mask: {source}")
    target_wh = prepared.output_size(wh, short_side)
    target_Ks = geometry.resize_intrinsics(Ks, wh[::-1], target_wh[::-1])
    mask = cv2.resize(mask, target_wh, interpolation=cv2.INTER_NEAREST_EXACT) == 255
    distortion = None
    if setting == "fisheye":
        distortion = shared.read_json(source / "distortion.json")
        if (distortion.get("model") != model or tuple(distortion["image_size_wh"]) != wh
                or not np.allclose(distortion["intrinsics"], Ks[0], atol=1e-6, rtol=0)):
            raise ValueError(f"Distortion disagrees with prepared camera: {source}")
        if model == "FISHEYE624":
            p = np.asarray(distortion["projection_params"], dtype=float)
            if (p.shape != (15,) or not np.isfinite(p).all()
                    or not np.allclose([p[0], p[0], *p[1:3]], [Ks[0, 0, 0], Ks[0, 1, 1], *Ks[0, :2, 2]])):
                raise ValueError("Invalid FISHEYE624 parameters")
            distortion["projection_params"] = geometry.resize_fisheye(p, wh[::-1], target_wh[::-1]).tolist()
            for key in ("valid_radius_px", "source_sdk_valid_radius_px"):
                if distortion.get(key) is not None:
                    distortion[key] *= target_wh[0] / wh[0]
        else:
            d = np.asarray(distortion["distortion_coeffs"], dtype=float)
            if d.shape != (4,) or not np.isfinite(d).all():
                raise ValueError("Invalid OpenCV fisheye coefficients")
        distortion.update(image_size_wh=list(target_wh), intrinsics=target_Ks[0].tolist(),
                          source_calibration=str(source / "distortion.json"))
    return dict(view=view, setting=setting, source=source, model=model, report=report,
                Ks=target_Ks, Es=Es, mask=mask, image_hw=target_wh[::-1], source_hw=wh[::-1],
                distortion=distortion)


def unproject_pixels(pixels, camera):
    if camera["model"] == "FISHEYE624":
        return geometry.unproject_fisheye624(pixels, camera["distortion"]["projection_params"])
    K = camera["Ks"][0]
    d = np.asarray(camera["distortion"]["distortion_coeffs"], dtype=float)
    xy = cv2.fisheye.undistortPoints(np.asarray(pixels, dtype=float).reshape(-1, 1, 2), K, d,
                                   criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)).reshape(-1, 2)
    rays = np.column_stack((xy, np.ones(len(xy))))
    projected = cv2.fisheye.projectPoints(rays[:, None], np.zeros(3), np.zeros(3), K, d)[0][:, 0]
    error = np.linalg.norm(projected - pixels, axis=1)
    if not np.isfinite(rays).all() or not np.isfinite(error).all() or error.max() > 1e-4:
        raise ValueError(f"OpenCV fisheye inversion failed reprojection: {error.max()} px")
    return rays, float(error.max())


def fisheye_mapping(camera, scale):
    """Cover every valid ray with a rectangular pinhole raster, then resample.

    Supersampling happens in the destination fisheye grid as well as the
    intermediate raster. Pixel centers use OpenCV's integer convention.
    """
    h, w = camera["image_hw"]
    rh, rw = h * scale, w * scale
    valid = cv2.resize(camera["mask"].astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    yy, xx = np.nonzero(valid)
    pixels = (np.column_stack((xx, yy)) + .5) / scale - .5
    rays, error = unproject_pixels(pixels, camera)
    lo, hi = rays[:, :2].min(0), rays[:, :2].max(0)
    focal = float(np.min((np.array([rw, rh]) - 5) / (hi - lo)))
    center = (np.array([rw, rh]) - 1) / 2 - focal * (lo + hi) / 2
    K = np.array([[focal, 0, center[0]], [0, focal, center[1]], [0, 0, 1.]])
    uv = rays[:, :2] * focal + center
    mx, my = np.full((2, rh, rw), -1, dtype=np.float32)
    mx[yy, xx], my[yy, xx] = uv[:, 0], uv[:, 1]
    return K, (mx, my), error


class CameraRenderer:
    def __init__(self, camera, args):
        self.camera, self.args = camera, args
        self.render_hw = tuple(v * args.antialias_scale for v in camera["image_hw"])
        self.mapping, self.inverse_error = None, None
        if camera["model"] == "pinhole":
            self.K = geometry.resize_intrinsics(camera["Ks"][0], camera["image_hw"], self.render_hw)
        else:
            self.K, self.mapping, self.inverse_error = fisheye_mapping(camera, args.antialias_scale)

    def render(self, vertices, E, assets):
        import torch
        from EgoX.exo_mannequin.wireframe import render_wireframe
        from render_utils.colored_smplx import render_colored_smplx_pytorch3d

        K = self.K.copy()
        K[:2, 2] += .5  # PyTorch3D raster samples are at half-integer centers.
        if self.args.style == "quad-wireframe":
            rgb, _, coverage = render_wireframe(
                self.render_hw, vertices @ E[:3, :3].T + E[:3, 3], K, assets.faces,
                torch.as_tensor(assets.colors, dtype=torch.float32, device=self.args.device),
                assets.edge_mask, device=self.args.device, antialias_scale=1, near=self.args.near,
                wire_color=self.args.wire_color, wire_width=self.args.wire_width * self.args.antialias_scale)
        else:
            rgb, _, coverage = render_colored_smplx_pytorch3d(
                self.render_hw, vertices, E, K, None, assets.faces, assets.colors,
                device=self.args.device, near=self.args.near, antialias_scale=1,
                camera_model="pinhole", coord_xform="opencv", return_mask=True)
        if self.mapping is not None:
            rgb = cv2.remap(rgb, *self.mapping, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            coverage = cv2.remap(coverage, *self.mapping, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        size = self.camera["image_hw"][::-1]
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        coverage = cv2.resize(coverage, size, interpolation=cv2.INTER_AREA)
        rgb[~self.camera["mask"]] = 0
        coverage[~self.camera["mask"]] = 0
        return rgb, coverage
