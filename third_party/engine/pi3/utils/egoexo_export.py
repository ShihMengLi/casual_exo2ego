"""Helpers for exporting EgoExo notebook predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


def _normalize_vec(v: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    ok = n[..., 0] > eps
    out = np.zeros_like(v, dtype=np.float32)
    if np.any(ok):
        out[ok] = (v[ok] / n[ok]).astype(np.float32)
    return out, ok


def _normalize_vec_torch(v: torch.Tensor, eps: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor]:
    n = torch.linalg.norm(v, dim=-1, keepdim=True)
    ok = n[..., 0] > eps
    out = torch.zeros_like(v, dtype=torch.float32)
    if bool(ok.any()):
        out[ok] = v[ok] / n[ok]
    return out, ok


def estimate_normals_from_pointmaps(
    points_world: np.ndarray,
    source_cam2world: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimate per-point world-space normals from point maps using finite differences.

    Args:
        points_world: (V,H,W,3) or (H,W,3) point map(s).
        source_cam2world: optional (V,4,4) or (1,4,4) source poses used to orient
            normals toward source cameras.

    Returns:
        normals_flat: (N,3) unit normals (zero where unavailable)
        valid_flat: (N,) bool mask where normal estimation succeeded
    """
    pts = np.asarray(points_world, dtype=np.float32)
    if pts.ndim == 3 and pts.shape[-1] == 3:
        pts_v = pts[None, ...]
    elif pts.ndim == 4 and pts.shape[-1] == 3:
        pts_v = pts
    else:
        raise ValueError(
            "points_world must be (H,W,3) or (V,H,W,3) for normal estimation, "
            f"got {pts.shape}"
        )

    V, H, W, _ = pts_v.shape
    valid_pts = np.isfinite(pts_v).all(axis=-1)

    du = np.zeros_like(pts_v, dtype=np.float32)
    dv = np.zeros_like(pts_v, dtype=np.float32)
    if W > 1:
        du[:, :, 1:-1] = pts_v[:, :, 2:] - pts_v[:, :, :-2]
        du[:, :, 0] = pts_v[:, :, 1] - pts_v[:, :, 0]
        du[:, :, -1] = pts_v[:, :, -1] - pts_v[:, :, -2]
    if H > 1:
        dv[:, 1:-1, :] = pts_v[:, 2:, :] - pts_v[:, :-2, :]
        dv[:, 0, :] = pts_v[:, 1, :] - pts_v[:, 0, :]
        dv[:, -1, :] = pts_v[:, -1, :] - pts_v[:, -2, :]

    n = np.cross(du, dv)
    normals, valid_n = _normalize_vec(n, eps=1e-8)
    valid = valid_pts & valid_n
    normals[~valid] = 0.0

    if source_cam2world is not None:
        src = np.asarray(source_cam2world, dtype=np.float32)
        if src.ndim == 2 and src.shape == (4, 4):
            src = src[None, ...]
        if src.ndim != 3 or src.shape[1:] != (4, 4):
            raise ValueError(f"source_cam2world must be (V,4,4), got {src.shape}")
        if src.shape[0] == 1:
            src = np.repeat(src, V, axis=0)
        if src.shape[0] != V:
            raise ValueError(
                "source_cam2world first dim must match V in points_world. "
                f"Got source {src.shape[0]} vs points {V}."
            )
        src_centers = src[:, :3, 3][:, None, None, :]
        to_src, ok_to_src = _normalize_vec(src_centers - pts_v, eps=1e-8)
        dot = np.sum(normals * to_src, axis=-1)
        flip = valid & ok_to_src & (dot < 0.0)
        normals[flip] *= -1.0

    return normals.reshape(-1, 3), valid.reshape(-1)


def estimate_normals_from_pointmaps_torch(
    points_world: torch.Tensor,
    source_cam2world: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Torch version of normal estimation from point maps.

    Args:
        points_world: (V,H,W,3) or (H,W,3)
        source_cam2world: optional (V,4,4) or (1,4,4)
    """
    pts = torch.as_tensor(points_world, dtype=torch.float32)
    if pts.ndim == 3 and pts.shape[-1] == 3:
        pts_v = pts.unsqueeze(0)
    elif pts.ndim == 4 and pts.shape[-1] == 3:
        pts_v = pts
    else:
        raise ValueError(
            "points_world must be (H,W,3) or (V,H,W,3) for normal estimation, "
            f"got {tuple(pts.shape)}"
        )

    V, H, W, _ = pts_v.shape
    valid_pts = torch.isfinite(pts_v).all(dim=-1)

    du = torch.zeros_like(pts_v)
    dv = torch.zeros_like(pts_v)
    if W > 1:
        du[:, :, 1:-1] = pts_v[:, :, 2:] - pts_v[:, :, :-2]
        du[:, :, 0] = pts_v[:, :, 1] - pts_v[:, :, 0]
        du[:, :, -1] = pts_v[:, :, -1] - pts_v[:, :, -2]
    if H > 1:
        dv[:, 1:-1, :] = pts_v[:, 2:, :] - pts_v[:, :-2, :]
        dv[:, 0, :] = pts_v[:, 1, :] - pts_v[:, 0, :]
        dv[:, -1, :] = pts_v[:, -1, :] - pts_v[:, -2, :]

    n = torch.cross(du, dv, dim=-1)
    normals, valid_n = _normalize_vec_torch(n, eps=1e-8)
    valid = valid_pts & valid_n
    normals = torch.where(valid.unsqueeze(-1), normals, torch.zeros_like(normals))

    if source_cam2world is not None:
        src = torch.as_tensor(source_cam2world, dtype=torch.float32, device=pts_v.device)
        if src.ndim == 2 and tuple(src.shape) == (4, 4):
            src = src.unsqueeze(0)
        if src.ndim != 3 or tuple(src.shape[1:]) != (4, 4):
            raise ValueError(f"source_cam2world must be (V,4,4), got {tuple(src.shape)}")
        if src.shape[0] == 1:
            src = src.repeat(V, 1, 1)
        if src.shape[0] != V:
            raise ValueError(
                "source_cam2world first dim must match V in points_world. "
                f"Got source {src.shape[0]} vs points {V}."
            )
        src_centers = src[:, :3, 3][:, None, None, :]
        to_src, ok_to_src = _normalize_vec_torch(src_centers - pts_v, eps=1e-8)
        dot = torch.sum(normals * to_src, dim=-1)
        flip = valid & ok_to_src & (dot < 0.0)
        normals[flip] *= -1.0

    return normals.reshape(-1, 3), valid.reshape(-1)


def _render_virtual_view_rgb_torch(
    points_world: np.ndarray,
    colors_rgb: np.ndarray,
    cam2world: np.ndarray,
    intrinsics: np.ndarray,
    height: int,
    width: int,
    conf: np.ndarray | None = None,
    conf_min: float = 0.0,
    z_near: float = 1e-4,
    point_radius: int = 0,
    background_color: tuple[int, int, int] = (0, 0, 0),
    source_cam2world: np.ndarray | None = None,
    backface_cull: bool = False,
    backface_cos_thresh: float = 0.0,
    backface_use_normals: bool = False,
    normals_world: np.ndarray | None = None,
    torch_device: str | torch.device | None = None,
    torch3d_points_per_pixel: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Torch/GPU implementation using native PyTorch3D point rasterization."""
    dev = torch.device(torch_device) if torch_device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    pts_raw = torch.as_tensor(points_world, dtype=torch.float32, device=dev)
    cols_raw = torch.as_tensor(colors_rgb, device=dev)
    if pts_raw.ndim < 2 or pts_raw.shape[-1] != 3:
        raise ValueError(f"points_world must have shape (...,3), got {tuple(pts_raw.shape)}")

    pts = pts_raw.reshape(-1, 3)
    cols = cols_raw.reshape(-1, 3)
    if cols.dtype != torch.uint8:
        cols_f = cols.to(torch.float32)
        cols_max = float(cols_f.max().item()) if cols_f.numel() > 0 else 0.0
        if cols_max <= 1.0:
            cols_f = cols_f.clamp(0.0, 1.0) * 255.0
        else:
            cols_f = cols_f.clamp(0.0, 255.0)
        cols = cols_f.to(torch.uint8)
    if pts.shape[0] != cols.shape[0]:
        raise ValueError(f"points/colors length mismatch: {pts.shape[0]} vs {cols.shape[0]}")

    src_centers_per_point = None
    src_cams = None
    if source_cam2world is not None:
        src_cams = torch.as_tensor(source_cam2world, dtype=torch.float32, device=dev)
        if src_cams.ndim != 3 or tuple(src_cams.shape[1:]) != (4, 4):
            raise ValueError(f"source_cam2world must be (V,4,4), got {tuple(src_cams.shape)}")
        if pts_raw.shape[0] == src_cams.shape[0]:
            points_per_view = int(np.prod(pts_raw.shape[1:-1])) if pts_raw.ndim > 2 else 1
            src_centers = src_cams[:, :3, 3]
            src_centers_per_point = src_centers.repeat_interleave(points_per_view, dim=0)
        elif src_cams.shape[0] == 1:
            src_centers_per_point = src_cams[:, :3, 3].repeat(pts.shape[0], 1)
        else:
            raise ValueError(
                "Cannot align source_cam2world with points_world. "
                f"points_world shape={tuple(pts_raw.shape)}, source_cam2world shape={tuple(src_cams.shape)}"
            )
        if src_centers_per_point.shape[0] != pts.shape[0]:
            raise ValueError(
                "source_cam2world alignment mismatch after flattening: "
                f"{src_centers_per_point.shape[0]} vs {pts.shape[0]}"
            )

    normal_per_point = None
    normal_valid_per_point = None
    if backface_use_normals:
        if normals_world is not None:
            normals_t = torch.as_tensor(normals_world, dtype=torch.float32, device=dev).reshape(-1, 3)
            if normals_t.shape[0] != pts.shape[0]:
                raise ValueError(
                    f"normals_world length mismatch: {normals_t.shape[0]} vs {pts.shape[0]}"
                )
            normal_per_point, normal_valid_per_point = _normalize_vec_torch(normals_t, eps=1e-8)
        else:
            normal_per_point, normal_valid_per_point = estimate_normals_from_pointmaps_torch(
                pts_raw, source_cam2world=src_cams
            )
            if normal_per_point.shape[0] != pts.shape[0]:
                raise ValueError(
                    "estimated normals length mismatch: "
                    f"{normal_per_point.shape[0]} vs {pts.shape[0]}"
                )

    if conf is not None:
        conf_t = torch.as_tensor(conf, dtype=torch.float32, device=dev).reshape(-1)
        if conf_t.shape[0] != pts.shape[0]:
            raise ValueError(f"conf length mismatch: {conf_t.shape[0]} vs {pts.shape[0]}")
        keep = conf_t >= float(conf_min)
        pts = pts[keep]
        cols = cols[keep]
        if src_centers_per_point is not None:
            src_centers_per_point = src_centers_per_point[keep]
        if normal_per_point is not None:
            normal_per_point = normal_per_point[keep]
            normal_valid_per_point = normal_valid_per_point[keep]

    if backface_cull:
        if not (-1.0 <= float(backface_cos_thresh) <= 1.0):
            raise ValueError(f"backface_cos_thresh must be in [-1,1], got {backface_cos_thresh}")
        if pts.numel() > 0:
            cam_center = torch.as_tensor(cam2world, dtype=torch.float32, device=dev)[:3, 3][None, :]
            if backface_use_normals:
                if normal_per_point is None or normal_valid_per_point is None:
                    raise ValueError("backface_use_normals=True requires normals.")
                p_to_cam, ok_cam = _normalize_vec_torch(cam_center - pts, eps=1e-8)
                valid = normal_valid_per_point & ok_cam
                cos = torch.ones((pts.shape[0],), dtype=torch.float32, device=dev)
                if bool(valid.any()):
                    cos[valid] = torch.sum(normal_per_point[valid] * p_to_cam[valid], dim=1)
                keep = (~valid) | (cos >= float(backface_cos_thresh))
                pts = pts[keep]
                cols = cols[keep]
            else:
                if src_centers_per_point is None:
                    raise ValueError(
                        "backface_cull=True with backface_use_normals=False requires source_cam2world."
                    )
                p_to_src = src_centers_per_point - pts
                p_to_cam = cam_center - pts
                n_src = torch.linalg.norm(p_to_src, dim=1)
                n_cam = torch.linalg.norm(p_to_cam, dim=1)
                valid = (n_src > 1e-8) & (n_cam > 1e-8)
                cos = torch.full((pts.shape[0],), -1.0, dtype=torch.float32, device=dev)
                if bool(valid.any()):
                    cos[valid] = torch.sum(p_to_src[valid] * p_to_cam[valid], dim=1) / (
                        n_src[valid] * n_cam[valid]
                    )
                keep = cos >= float(backface_cos_thresh)
                pts = pts[keep]
                cols = cols[keep]

    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[...] = np.asarray(background_color, dtype=np.uint8)
    depth = np.full((height, width), np.inf, dtype=np.float32)
    if pts.numel() == 0:
        return rgb, depth

    w2c = torch.linalg.inv(torch.as_tensor(cam2world, dtype=torch.float32, device=dev))
    K_t = torch.as_tensor(intrinsics, dtype=torch.float32, device=dev)
    if tuple(K_t.shape) != (3, 3):
        raise ValueError(f"intrinsics must be (3,3), got {tuple(K_t.shape)}")

    pts_h = torch.cat([pts, torch.ones((pts.shape[0], 1), dtype=torch.float32, device=dev)], dim=1)
    pts_cam = (w2c @ pts_h.T).T[:, :3]
    z = pts_cam[:, 2]
    valid = torch.isfinite(z) & (z > float(z_near))
    if not bool(valid.any()):
        return rgb, depth
    pts_cam = pts_cam[valid]
    cols = cols[valid]
    z = pts_cam[:, 2]

    fx, fy = K_t[0, 0], K_t[1, 1]
    cx, cy = K_t[0, 2], K_t[1, 2]
    u = fx * (pts_cam[:, 0] / z) + cx
    v = fy * (pts_cam[:, 1] / z) + cy

    try:
        from pytorch3d.renderer.points import rasterize_points
        from pytorch3d.structures import Pointclouds
    except Exception as exc:
        raise RuntimeError("pytorch3d is required for backend='torch3d'.") from exc
    if torch3d_points_per_pixel < 1:
        raise ValueError(f"torch3d_points_per_pixel must be >= 1, got {torch3d_points_per_pixel}")

    if width >= height:
        aspect = float(width) / float(max(height, 1))
        x_ndc = -(2.0 * (u / max(width - 1, 1)) - 1.0) * aspect
        y_ndc = 1.0 - 2.0 * (v / max(height - 1, 1))
    else:
        aspect = float(height) / float(max(width, 1))
        x_ndc = -(2.0 * (u / max(width - 1, 1)) - 1.0)
        y_ndc = (1.0 - 2.0 * (v / max(height - 1, 1))) * aspect
    pts_ndc = torch.stack([x_ndc, y_ndc, z], dim=-1).to(torch.float32)
    cols01 = cols.to(torch.float32) / 255.0
    pcl = Pointclouds(points=[pts_ndc], features=[cols01])
    radius_px = float(point_radius) + 0.5
    radius_ndc = max(1e-6, radius_px * 2.0 / float(max(min(height, width), 1)))
    idx, zbuf, _ = rasterize_points(
        pcl,
        image_size=(height, width),
        radius=radius_ndc,
        points_per_pixel=int(torch3d_points_per_pixel),
    )
    idx0 = idx[0, :, :, 0]
    z0 = zbuf[0, :, :, 0]
    valid0 = idx0 >= 0
    rgb_native = torch.zeros((height, width, 3), dtype=torch.float32, device=dev)
    bg_native = torch.tensor(background_color, dtype=torch.float32, device=dev) / 255.0
    rgb_native[:] = bg_native[None, None, :]
    rgb_native[valid0] = cols01[idx0[valid0]]
    depth_native = torch.full((height, width), float("inf"), dtype=torch.float32, device=dev)
    depth_native[valid0] = z0[valid0]
    rgb = (rgb_native.clamp(0.0, 1.0) * 255.0).to(torch.uint8).cpu().numpy()
    depth = depth_native.cpu().numpy()
    return rgb, depth


def to_numpy(x: Any) -> np.ndarray:
    """Convert a tensor/array-like object to a numpy array on CPU."""
    if torch.is_tensor(x):
        x = x.detach().cpu()
    return np.asarray(x)


def collect_preds(res: Mapping[str, Any], imgs: torch.Tensor) -> dict[str, np.ndarray]:
    """
    Build the predictions dictionary consumed by demo_gradio.predictions_to_glb.

    Args:
        res: Model output dictionary.
        imgs: Input image tensor with shape (B, N, C, H, W).
    """
    points = to_numpy(res["points"][0])
    conf = to_numpy(torch.sigmoid(res["conf"][0])).squeeze(-1)
    colors = res.get("colors", None)
    if colors is None:
        images = to_numpy(imgs[0].permute(0, 2, 3, 1))
    else:
        images = to_numpy(colors[0])
    images = np.clip(images, 0.0, 1.0)
    camera_poses = to_numpy(res["camera_poses"][0])
    return {
        "points": points,
        "conf": conf,
        "images": images,
        "camera_poses": camera_poses,
    }


def export_scene(
    preds: Mapping[str, Any],
    glb_path: str,
    camera_scale: float = 5.0,
    conf_thres: float = 50.0,
    filter_by_frames: str = "all",
    demo_gradio_module: Any | None = None,
):
    """Export a scene to GLB using demo_gradio.predictions_to_glb."""
    if demo_gradio_module is None:
        import demo_gradio as demo_gradio_module

    scene = demo_gradio_module.predictions_to_glb(
        preds,
        conf_thres=conf_thres,
        filter_by_frames=filter_by_frames,
        show_cam=True,
        camera_scale=camera_scale,
    )
    scene.export(glb_path)
    return scene


def reshape_preds_by_time(
    preds: Mapping[str, Any],
    num_views: int,
) -> dict[str, np.ndarray]:
    """
    Reshape flattened prediction axis N into (F, V), where N = F * V.

    The expected flattening order is frame-major:
    n = frame_idx * num_views + view_idx.
    """
    if num_views <= 0:
        raise ValueError(f"num_views must be > 0, got {num_views}")

    required = ("points", "conf", "images", "camera_poses")
    for key in required:
        if key not in preds:
            raise KeyError(f"Missing key in preds: {key}")

    points = to_numpy(preds["points"])
    if points.ndim < 2:
        raise ValueError(f"preds['points'] must have shape (N, ...), got {points.shape}")

    num_items = int(points.shape[0])
    if num_items == 0:
        raise ValueError("preds['points'] is empty")
    if num_items % num_views != 0:
        raise ValueError(
            f"N={num_items} is not divisible by num_views={num_views}. "
            "Check view count or dropped frames."
        )

    num_frames = num_items // num_views
    reshaped: dict[str, np.ndarray] = {}
    for key in required:
        arr = to_numpy(preds[key])
        if arr.shape[0] != num_items:
            raise ValueError(
                f"preds['{key}'] first dim {arr.shape[0]} does not match points dim {num_items}"
            )
        reshaped[key] = arr.reshape(num_frames, num_views, *arr.shape[1:])
    return reshaped


def export_glb_sequence(
    preds: Mapping[str, Any],
    num_views: int,
    out_dir: str,
    conf_thres: float = 50.0,
    camera_scale: float = 5.0,
    show_cam: bool = True,
    filename_prefix: str = "frame",
    demo_gradio_module: Any | None = None,
) -> list[str]:
    """
    Export one GLB per timestamp (frame), each containing all views at that time.
    """
    if demo_gradio_module is None:
        import demo_gradio as demo_gradio_module

    preds_fv = reshape_preds_by_time(preds, num_views)
    num_frames = int(preds_fv["points"].shape[0])

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    glb_paths: list[str] = []
    for frame_idx in range(num_frames):
        preds_t = {
            "points": preds_fv["points"][frame_idx],
            "conf": preds_fv["conf"][frame_idx],
            "images": preds_fv["images"][frame_idx],
            "camera_poses": preds_fv["camera_poses"][frame_idx],
        }
        scene = demo_gradio_module.predictions_to_glb(
            preds_t,
            conf_thres=conf_thres,
            filter_by_frames="all",
            show_cam=show_cam,
            camera_scale=camera_scale,
        )
        glb_path = out_path / f"{filename_prefix}_{frame_idx:04d}.glb"
        scene.export(str(glb_path))
        glb_paths.append(str(glb_path))

    return glb_paths


def render_virtual_view_rgb(
    points_world: np.ndarray,
    colors_rgb: np.ndarray,
    cam2world: np.ndarray,
    intrinsics: np.ndarray,
    height: int,
    width: int,
    conf: np.ndarray | None = None,
    conf_min: float = 0.0,
    z_near: float = 1e-4,
    point_radius: int = 0,
    background_color: tuple[int, int, int] = (0, 0, 0),
    source_cam2world: np.ndarray | None = None,
    backface_cull: bool = False,
    backface_cos_thresh: float = 0.0,
    backface_use_normals: bool = False,
    normals_world: np.ndarray | None = None,
    backend: str = "numpy",
    torch_device: str | torch.device | None = None,
    torch3d_points_per_pixel: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Project a colored point cloud to a virtual pinhole camera and render RGB with z-buffering.

    Args:
        points_world: (..., 3) world-space points.
        colors_rgb: (..., 3) colors matching points. Accepts [0,1] float or [0,255] uint8.
        cam2world: (4, 4) virtual camera-to-world transform.
        intrinsics: (3, 3) pinhole intrinsics matrix.
        height: output image height.
        width: output image width.
        conf: optional (...) confidence map matching points.
        conf_min: keep points with conf >= conf_min.
        z_near: keep points with z > z_near in camera frame.
        point_radius: optional splat radius in pixels (0 -> single pixel).
        background_color: RGB background color in uint8.
        source_cam2world: optional (V,4,4) source camera poses matching first dim of
            points/colors/conf (e.g. (V,H,W,...)). Required for back-face culling.
        backface_cull: if True, cull points whose inferred surface direction points away
            from virtual camera.
        backface_cos_thresh: dot threshold in [-1,1] for culling. 0 means keep points
            whose inferred normal has non-negative cosine to virtual viewing direction.
        backface_use_normals: if True, use per-point surface normals for culling.
            If normals_world is None, normals are estimated from point map geometry.
        normals_world: optional explicit normals matching points_world shape (...,3).
        backend: "numpy" (CPU splatting) or "torch3d" (native PyTorch3D on torch device).
        torch_device: torch device for torch3d backend. Default picks CUDA if available.
        torch3d_points_per_pixel: points-per-pixel for PyTorch3D rasterizer.

    Returns:
        rgb: (H, W, 3) uint8
        depth: (H, W) float32, inf where no point is rendered.
    """
    if backend == "torch3d":
        return _render_virtual_view_rgb_torch(
            points_world=points_world,
            colors_rgb=colors_rgb,
            cam2world=cam2world,
            intrinsics=intrinsics,
            height=height,
            width=width,
            conf=conf,
            conf_min=conf_min,
            z_near=z_near,
            point_radius=point_radius,
            background_color=background_color,
            source_cam2world=source_cam2world,
            backface_cull=backface_cull,
            backface_cos_thresh=backface_cos_thresh,
            backface_use_normals=backface_use_normals,
            normals_world=normals_world,
            torch_device=torch_device,
            torch3d_points_per_pixel=torch3d_points_per_pixel,
        )

    pts = np.asarray(points_world, dtype=np.float32).reshape(-1, 3)
    cols = np.asarray(colors_rgb).reshape(-1, 3)
    src_centers_per_point = None
    normal_per_point = None
    normal_valid_per_point = None
    if source_cam2world is not None:
        src_cams = np.asarray(source_cam2world, dtype=np.float32)
        if src_cams.ndim != 3 or src_cams.shape[1:] != (4, 4):
            raise ValueError(f"source_cam2world must be (V,4,4), got {src_cams.shape}")

        pts_arr = np.asarray(points_world, dtype=np.float32)
        if pts_arr.ndim < 2 or pts_arr.shape[-1] != 3:
            raise ValueError(
                f"points_world must have shape (...,3), got {pts_arr.shape}"
            )

        if pts_arr.shape[0] == src_cams.shape[0]:
            points_per_view = int(np.prod(pts_arr.shape[1:-1], dtype=np.int64))
            src_centers = src_cams[:, :3, 3]
            src_centers_per_point = np.repeat(src_centers, points_per_view, axis=0)
        elif src_cams.shape[0] == 1:
            src_centers_per_point = np.repeat(src_cams[:, :3, 3], pts.shape[0], axis=0)
        else:
            raise ValueError(
                "Cannot align source_cam2world with points_world. "
                f"points_world shape={pts_arr.shape}, source_cam2world shape={src_cams.shape}"
            )
        if src_centers_per_point.shape[0] != pts.shape[0]:
            raise ValueError(
                "source_cam2world alignment mismatch after flattening: "
                f"{src_centers_per_point.shape[0]} vs {pts.shape[0]}"
            )
    if backface_use_normals:
        if normals_world is not None:
            normals_arr = np.asarray(normals_world, dtype=np.float32).reshape(-1, 3)
            if normals_arr.shape[0] != pts.shape[0]:
                raise ValueError(
                    f"normals_world length mismatch: {normals_arr.shape[0]} vs {pts.shape[0]}"
                )
            normal_per_point, normal_valid_per_point = _normalize_vec(normals_arr, eps=1e-8)
        else:
            normal_per_point, normal_valid_per_point = estimate_normals_from_pointmaps(
                points_world, source_cam2world=source_cam2world
            )
            if normal_per_point.shape[0] != pts.shape[0]:
                raise ValueError(
                    "estimated normals length mismatch: "
                    f"{normal_per_point.shape[0]} vs {pts.shape[0]}"
                )
    if cols.dtype != np.uint8:
        cols = np.clip(cols, 0.0, 1.0) * 255.0 if cols.max(initial=0.0) <= 1.0 else np.clip(cols, 0.0, 255.0)
        cols = cols.astype(np.uint8)

    if pts.shape[0] != cols.shape[0]:
        raise ValueError(
            f"points/colors length mismatch: {pts.shape[0]} vs {cols.shape[0]}"
        )

    if conf is not None:
        conf_flat = np.asarray(conf, dtype=np.float32).reshape(-1)
        if conf_flat.shape[0] != pts.shape[0]:
            raise ValueError(
                f"conf length mismatch: {conf_flat.shape[0]} vs {pts.shape[0]}"
            )
        keep = conf_flat >= conf_min
        pts = pts[keep]
        cols = cols[keep]
        if src_centers_per_point is not None:
            src_centers_per_point = src_centers_per_point[keep]
        if normal_per_point is not None:
            normal_per_point = normal_per_point[keep]
            normal_valid_per_point = normal_valid_per_point[keep]

    if backface_cull:
        if not (-1.0 <= float(backface_cos_thresh) <= 1.0):
            raise ValueError(
                f"backface_cos_thresh must be in [-1,1], got {backface_cos_thresh}"
            )
        if pts.size > 0:
            cam_center = np.asarray(cam2world, dtype=np.float32)[:3, 3][None, :]
            if backface_use_normals:
                if normal_per_point is None or normal_valid_per_point is None:
                    raise ValueError("backface_use_normals=True requires normals.")
                p_to_cam, ok_cam = _normalize_vec(cam_center - pts, eps=1e-8)
                valid = normal_valid_per_point & ok_cam
                cos = np.full((pts.shape[0],), 1.0, dtype=np.float32)
                if np.any(valid):
                    cos[valid] = np.sum(normal_per_point[valid] * p_to_cam[valid], axis=1)
                # Keep points with invalid normals to avoid large holes.
                keep = (~valid) | (cos >= float(backface_cos_thresh))
                pts = pts[keep]
                cols = cols[keep]
            else:
                if src_centers_per_point is None:
                    raise ValueError(
                        "backface_cull=True with backface_use_normals=False "
                        "requires source_cam2world."
                    )
                p_to_src = src_centers_per_point - pts
                p_to_cam = cam_center - pts
                n_src = np.linalg.norm(p_to_src, axis=1)
                n_cam = np.linalg.norm(p_to_cam, axis=1)
                valid = (n_src > 1e-8) & (n_cam > 1e-8)

                cos = np.full((pts.shape[0],), -1.0, dtype=np.float32)
                if np.any(valid):
                    dot = np.sum(p_to_src[valid] * p_to_cam[valid], axis=1)
                    cos[valid] = dot / (n_src[valid] * n_cam[valid])
                keep = cos >= float(backface_cos_thresh)
                pts = pts[keep]
                cols = cols[keep]

    if backend not in {"numpy", "torch3d"}:
        raise ValueError(f"Unsupported backend={backend}. Use 'numpy' or 'torch3d'.")
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[...] = np.asarray(background_color, dtype=np.uint8)
    depth = np.full((height, width), np.inf, dtype=np.float32)
    if pts.size == 0:
        return rgb, depth

    w2c = np.linalg.inv(np.asarray(cam2world, dtype=np.float32))
    K = np.asarray(intrinsics, dtype=np.float32)
    if K.shape != (3, 3):
        raise ValueError(f"intrinsics must be (3,3), got {K.shape}")

    pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float32)], axis=1)
    pts_cam = (w2c @ pts_h.T).T[:, :3]

    z = pts_cam[:, 2]
    valid = np.isfinite(z) & (z > z_near)
    if not np.any(valid):
        return rgb, depth
    pts_cam = pts_cam[valid]
    cols = cols[valid]
    z = pts_cam[:, 2]

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    u = fx * (pts_cam[:, 0] / z) + cx
    v = fy * (pts_cam[:, 1] / z) + cy

    ui = np.rint(u).astype(np.int32)
    vi = np.rint(v).astype(np.int32)

    in_img = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    if not np.any(in_img):
        return rgb, depth

    ui = ui[in_img]
    vi = vi[in_img]
    z = z[in_img]
    cols = cols[in_img]

    # Draw from far to near so near points overwrite far points.
    order = np.argsort(z)[::-1]
    ui = ui[order]
    vi = vi[order]
    z = z[order]
    cols = cols[order]

    radius = int(max(0, point_radius))
    if radius == 0:
        rgb[vi, ui] = cols
        depth[vi, ui] = z
        return rgb, depth

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            uo = ui + dx
            vo = vi + dy
            ok = (uo >= 0) & (uo < width) & (vo >= 0) & (vo < height)
            if not np.any(ok):
                continue
            rgb[vo[ok], uo[ok]] = cols[ok]
            depth[vo[ok], uo[ok]] = z[ok]

    return rgb, depth


def render_virtual_view_video(
    points_fv: np.ndarray,
    colors_fv: np.ndarray,
    conf_fv: np.ndarray | None,
    cam2world: np.ndarray,
    intrinsics: np.ndarray,
    out_path: str,
    fps: int = 10,
    conf_min: float = 0.0,
    z_near: float = 1e-4,
    point_radius: int = 0,
    background_color: tuple[int, int, int] = (0, 0, 0),
) -> str:
    """
    Render a video from multi-timestamp reconstructions.

    Args:
        points_fv: (F, V, H, W, 3) or (F, ..., 3)
        colors_fv: (F, V, H, W, 3) or (F, ..., 3)
        conf_fv: optional (F, V, H, W) confidence values
        cam2world: (4, 4) fixed virtual camera, or (F, 4, 4) one camera per frame
        intrinsics: (3, 3) virtual camera intrinsics
        out_path: output .mp4 path
    """
    try:
        import cv2
    except Exception as exc:
        raise RuntimeError("OpenCV (cv2) is required for video writing.") from exc

    pts = np.asarray(points_fv)
    cols = np.asarray(colors_fv)
    if pts.shape[0] == 0:
        raise ValueError("points_fv is empty")
    if pts.shape[0] != cols.shape[0]:
        raise ValueError(
            f"points/colors frame mismatch: {pts.shape[0]} vs {cols.shape[0]}"
        )

    num_frames = int(pts.shape[0])
    height = int(cols.shape[-3])
    width = int(cols.shape[-2])

    cam = np.asarray(cam2world, dtype=np.float32)
    if cam.shape == (4, 4):
        cam_per_frame = np.repeat(cam[None], num_frames, axis=0)
    elif cam.shape == (num_frames, 4, 4):
        cam_per_frame = cam
    else:
        raise ValueError(
            f"cam2world must be (4,4) or ({num_frames},4,4), got {cam.shape}"
        )

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_file),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for: {out_path}")

    try:
        for frame_idx in range(num_frames):
            conf_t = None if conf_fv is None else np.asarray(conf_fv)[frame_idx]
            rgb_t, _ = render_virtual_view_rgb(
                pts[frame_idx],
                cols[frame_idx],
                cam2world=cam_per_frame[frame_idx],
                intrinsics=intrinsics,
                height=height,
                width=width,
                conf=conf_t,
                conf_min=conf_min,
                z_near=z_near,
                point_radius=point_radius,
                background_color=background_color,
            )
            writer.write(rgb_t[..., ::-1])  # RGB -> BGR for OpenCV
    finally:
        writer.release()

    return str(out_file)
