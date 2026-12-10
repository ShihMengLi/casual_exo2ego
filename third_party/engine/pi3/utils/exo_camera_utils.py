import cv2
import numpy as np
import torch
from pytorch3d.structures import Pointclouds
from pytorch3d.renderer import (
    AlphaCompositor,
    PointsRasterizationSettings,
    PointsRasterizer,
    PointsRenderer,
)
from pytorch3d.renderer.fisheyecameras import FishEyeCameras
from pytorch3d.renderer import (
    AlphaCompositor,
    PointsRasterizationSettings,
    PointsRasterizer,
    PointsRenderer,
    PerspectiveCameras,
)

_OPENCV_TO_P3D = np.array(
    [
        [-1, 0, 0],
        [0, -1, 0],
        [0, 0, 1],
    ],
    dtype=np.float32,
)

_ARIA_ROT90 = np.array(
    [
        [0, 1, 0],
        [-1, 0, 0],
        [0, 0, 1],
    ],
    dtype=np.float32,
)

_COORD_XFORM = _OPENCV_TO_P3D @ _ARIA_ROT90


def _resolve_coord_xform(coord_xform="opencv"):
    if isinstance(coord_xform, str):
        if coord_xform == "egox":
            return _COORD_XFORM
        if coord_xform == "aria_rot90":
            return _ARIA_ROT90
        if coord_xform == "opencv":
            return _OPENCV_TO_P3D
        if coord_xform == "identity" or coord_xform == "screen":
            return np.eye(3, dtype=np.float32)
        raise ValueError(f"Unsupported coord_xform={coord_xform!r}")

    coord_xform = np.asarray(coord_xform, dtype=np.float32)
    if coord_xform.shape != (3, 3):
        raise ValueError(f"Expected coord_xform shape (3, 3), got {coord_xform.shape}")
    return coord_xform


def _prepare_points_and_colors(
    world_pts_t, point_colors_t, point_mask_t=None, device="cpu"
):
    pts = torch.as_tensor(world_pts_t, dtype=torch.float32, device=device).reshape(
        -1, 3
    )
    cols = torch.as_tensor(point_colors_t, dtype=torch.float32, device=device).reshape(
        -1, 3
    )

    if point_mask_t is not None:
        mask = torch.as_tensor(point_mask_t, dtype=torch.bool, device=device).reshape(
            -1
        )
        if mask.shape[0] != pts.shape[0]:
            raise ValueError("point_mask_t must match the leading shape")
        pts = pts[mask]
        cols = cols[mask]

    valid = torch.isfinite(pts).all(dim=1) & torch.isfinite(cols).all(dim=1)
    pts = pts[valid]
    cols = cols[valid]

    if cols.numel() > 0 and cols.max() > 1.0:
        cols = cols / 255.0

    return pts, cols




def _scale_intrinsics_to_image(K, calib_hw, image_hw):
    K = K.copy().astype(np.float32)
    calib_h, calib_w = calib_hw
    image_h, image_w = image_hw
    sx = image_w / calib_w
    sy = image_h / calib_h
    K[0, 0] *= sx
    K[0, 2] *= sx
    K[1, 1] *= sy
    K[1, 2] *= sy
    return K


def _rotate_pinhole_K_90(K, image_hw, k):
    K = np.asarray(K, dtype=np.float32)
    H, W = image_hw
    k = int(k) % 4
    if k == 0:
        return K.copy()
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    K_rot = np.eye(3, dtype=np.float32)
    if k == 1:
        K_rot[0, 0] = fy
        K_rot[1, 1] = fx
        K_rot[0, 2] = cy
        K_rot[1, 2] = float(W - 1) - cx
    elif k == 2:
        K_rot[0, 0] = fx
        K_rot[1, 1] = fy
        K_rot[0, 2] = float(W - 1) - cx
        K_rot[1, 2] = float(H - 1) - cy
    else:
        K_rot[0, 0] = fy
        K_rot[1, 1] = fx
        K_rot[0, 2] = float(H - 1) - cy
        K_rot[1, 2] = cx
    return K_rot


def _rotate_pinhole_dist_90(dist12, k):
    """Rotate Aria/FishEye distortion coefficients with np.rot90 semantics."""
    dist = np.asarray(dist12, dtype=np.float32)
    if dist.shape[-1] < 12:
        raise ValueError(
            f"Expected at least 12 distortion coefficients, got shape={dist.shape}"
        )

    k = int(k) % 4
    if k == 0:
        return dist.copy()

    dist_rot = dist.copy()
    p0 = dist[..., 6].copy()
    p1 = dist[..., 7].copy()
    s0 = dist[..., 8].copy()
    s1 = dist[..., 9].copy()
    s2 = dist[..., 10].copy()
    s3 = dist[..., 11].copy()

    if k == 1:
        dist_rot[..., 6] = p1
        dist_rot[..., 7] = -p0
        dist_rot[..., 8] = s2
        dist_rot[..., 9] = s3
        dist_rot[..., 10] = -s0
        dist_rot[..., 11] = -s1
    elif k == 2:
        dist_rot[..., 6] = -p0
        dist_rot[..., 7] = -p1
        dist_rot[..., 8] = -s0
        dist_rot[..., 9] = -s1
        dist_rot[..., 10] = -s2
        dist_rot[..., 11] = -s3
    else:
        dist_rot[..., 6] = -p1
        dist_rot[..., 7] = p0
        dist_rot[..., 8] = -s2
        dist_rot[..., 9] = -s3
        dist_rot[..., 10] = s0
        dist_rot[..., 11] = s1
    return dist_rot


def _pix_to_ndc(f, cx, cy, W, H):
    f_ndc = 2.0 * f / W
    cx_ndc = 2.0 * (cx / W) - 1.0
    cy_ndc = 1.0 - 2.0 * (cy / H)
    return f_ndc, cx_ndc, cy_ndc


def _split_aria_distortion_params(ego_dist12_t):
    if ego_dist12_t.numel() < 12:
        raise ValueError(
            f"Expected at least 12 Aria distortion coefficients, got {ego_dist12_t.numel()}"
        )
    radial = ego_dist12_t[:6].unsqueeze(0)
    tangential = ego_dist12_t[6:8].unsqueeze(0)
    thin_prism = ego_dist12_t[8:12].unsqueeze(0)
    return radial, tangential, thin_prism


def _build_aria_fisheye_screen_camera(
    ego_K,
    ego_dist12,
    image_hw,
    device,
):
    """Build a camera-space Aria fisheye model in pixel/screen coordinates."""
    H, W = image_hw
    device = torch.device(device)
    ego_K_t = torch.as_tensor(ego_K, dtype=torch.float32, device=device)
    ego_dist12_t = torch.as_tensor(ego_dist12, dtype=torch.float32, device=device)

    fx = ego_K_t[0, 0]
    fy = ego_K_t[1, 1]
    cx = ego_K_t[0, 2]
    cy = ego_K_t[1, 2]
    f = 0.5 * (fx + fy)
    radial, tangential, thin_prism = _split_aria_distortion_params(ego_dist12_t)

    return FishEyeCameras(
        focal_length=f.reshape(1),
        principal_point=torch.stack((cx, cy)).unsqueeze(0),
        radial_params=radial,
        tangential_params=tangential,
        thin_prism_params=thin_prism,
        R=torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0),
        T=torch.zeros((1, 3), dtype=torch.float32, device=device),
        world_coordinates=False,
        device=device,
        image_size=torch.tensor([[H, W]], dtype=torch.float32, device=device),
    )


def _resolve_torch_device(device):
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return device


def _sample_image_boundary_xy(image_hw, samples_per_edge, device):
    H, W = image_hw
    n = max(2, int(samples_per_edge))
    xs = torch.linspace(0.0, float(W - 1), n, dtype=torch.float32, device=device)
    ys = torch.linspace(0.0, float(H - 1), n, dtype=torch.float32, device=device)
    top = torch.stack((xs, torch.zeros_like(xs)), dim=-1)
    bottom = torch.stack((xs, torch.full_like(xs, float(H - 1))), dim=-1)
    left = torch.stack((torch.zeros_like(ys), ys), dim=-1)
    right = torch.stack((torch.full_like(ys, float(W - 1)), ys), dim=-1)
    return torch.cat((top, bottom, left, right), dim=0)


def _validate_distorted_valid_mask(distorted_valid_mask, image_hw):
    if distorted_valid_mask is None:
        return None
    mask = np.asarray(distorted_valid_mask)
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask.shape != tuple(image_hw):
        raise ValueError(
            "distorted_valid_mask must match image_hw; "
            f"got mask shape={mask.shape}, image_hw={image_hw}"
        )
    return mask.astype(bool)


def overlay_valid_circle_mask(
    frames_rgb,
    valid_mask,
    center_xy,
    radius,
    invalid_alpha=0.65,
    invalid_color=(255, 0, 0),
    boundary_color=(0, 255, 0),
    center_color=(0, 255, 255),
    boundary_width=1.5,
    center_half_size=3,
):
    """Overlay a circular validity mask on RGB frame(s) for visual inspection."""
    frames = np.asarray(frames_rgb)
    squeeze_frame = frames.ndim == 3
    if squeeze_frame:
        frames = frames[None]
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(
            "frames_rgb must have shape (H, W, 3) or (N, H, W, 3); "
            f"got {np.asarray(frames_rgb).shape}"
        )

    H, W = frames.shape[1:3]
    valid_mask = np.asarray(valid_mask, dtype=bool)
    if valid_mask.shape != (H, W):
        raise ValueError(
            f"valid_mask must have shape {(H, W)}, got {valid_mask.shape}"
        )

    center_xy = np.asarray(center_xy, dtype=np.float32)
    if center_xy.shape != (2,):
        raise ValueError(f"center_xy must have shape (2,), got {center_xy.shape}")

    overlay = frames.astype(np.float32).copy()
    invalid = ~valid_mask
    invalid_color = np.asarray(invalid_color, dtype=np.float32)
    boundary_color = np.asarray(boundary_color, dtype=np.float32)
    center_color = np.asarray(center_color, dtype=np.float32)

    overlay[:, invalid] = (
        (1.0 - invalid_alpha) * overlay[:, invalid]
        + invalid_alpha * invalid_color
    )

    yy, xx = np.indices((H, W), dtype=np.float32)
    dist = np.sqrt((xx - center_xy[0]) ** 2 + (yy - center_xy[1]) ** 2)
    boundary = np.abs(dist - float(radius)) <= float(boundary_width)
    overlay[:, boundary] = boundary_color

    cx, cy = np.round(center_xy).astype(int)
    half_size = int(center_half_size)
    x0, x1 = max(0, cx - half_size), min(W, cx + half_size + 1)
    y0, y1 = max(0, cy - half_size), min(H, cy + half_size + 1)
    overlay[:, y0:y1, x0:x1] = center_color

    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    if squeeze_frame:
        return overlay[0]
    return overlay


def _sample_mask_boundary_xy(distorted_valid_mask, samples_per_edge, device):
    mask_u8 = np.asarray(distorted_valid_mask, dtype=np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [c.reshape(-1, 2) for c in contours if c.shape[0] > 0]
    if not contours:
        raise ValueError(
            "Could not estimate undistorted intrinsics: distorted_valid_mask is empty."
        )

    xy = np.concatenate(contours, axis=0).astype(np.float32)
    max_samples = max(32, int(samples_per_edge) * 4)
    if xy.shape[0] > max_samples:
        sample_idx = np.linspace(0, xy.shape[0] - 1, max_samples, dtype=np.int64)
        xy = xy[sample_idx]
    return torch.as_tensor(xy, dtype=torch.float32, device=device)


def _sample_distorted_mask_nearest(distorted_valid_mask, map_x, map_y):
    H, W = distorted_valid_mask.shape
    in_bounds = (
        torch.isfinite(map_x)
        & torch.isfinite(map_y)
        & (map_x >= 0.0)
        & (map_x <= float(W - 1))
        & (map_y >= 0.0)
        & (map_y <= float(H - 1))
    )
    x_idx = map_x.round().long().clamp(0, W - 1)
    y_idx = map_y.round().long().clamp(0, H - 1)
    mask_t = torch.as_tensor(
        distorted_valid_mask, dtype=torch.bool, device=map_x.device
    )
    return in_bounds & mask_t[y_idx, x_idx]


def _sample_output_grid_xy(output_hw, samples_per_edge, device):
    out_h, out_w = output_hw
    nx = min(out_w, max(2, int(samples_per_edge)))
    ny = min(out_h, max(2, int(samples_per_edge)))
    xs = torch.linspace(0.0, float(out_w - 1), nx, dtype=torch.float32, device=device)
    ys = torch.linspace(0.0, float(out_h - 1), ny, dtype=torch.float32, device=device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((grid_x, grid_y), dim=-1).reshape(-1, 2)


def _estimate_mask_crop_scale(
    cam,
    distorted_valid_mask,
    output_hw,
    fx_full,
    fy_full,
    cx_new,
    cy_new,
    samples_per_edge,
    device,
):
    output_xy = _sample_output_grid_xy(output_hw, samples_per_edge, device)
    xs = output_xy[:, 0]
    ys = output_xy[:, 1]

    def scale_is_valid(scale):
        x = (xs - cx_new) / (fx_full * scale)
        y = (ys - cy_new) / (fy_full * scale)
        rays = torch.stack((x, y, torch.ones_like(x)), dim=-1)
        src = cam.transform_points(rays)[..., :2]
        valid = _sample_distorted_mask_nearest(
            distorted_valid_mask, src[:, 0], src[:, 1]
        )
        return bool(valid.all().detach().cpu().item())

    hi = torch.ones((), dtype=torch.float32, device=device)
    for _ in range(32):
        if scale_is_valid(hi):
            break
        hi = hi * 1.25
    else:
        raise ValueError(
            "Could not estimate mask-aware crop intrinsics: no valid focal scale found."
        )

    lo = torch.ones((), dtype=torch.float32, device=device)
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if scale_is_valid(mid):
            hi = mid
        else:
            lo = mid
    return hi


def estimate_aria_undistorted_intrinsics(
    ego_K,
    ego_dist12,
    image_hw,
    output_hw=None,
    balance=0.0,
    samples_per_edge=256,
    distorted_valid_mask=None,
    device="cuda",
):
    """Estimate a pinhole intrinsics matrix for undistorting an Aria ego image.

    The policy is intentionally OpenCV-like but implemented for PyTorch3D's
    FisheyeRadTanThinPrism model:
      - balance=0.0 crops toward a fully valid centered pinhole view.
      - balance=1.0 keeps more of the original fisheye field of view.
    """
    device = _resolve_torch_device(device)
    H, W = image_hw
    if output_hw is None:
        output_hw = (H, W)
    out_h, out_w = int(output_hw[0]), int(output_hw[1])
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"output_hw must be positive, got {output_hw}")

    balance = float(np.clip(balance, 0.0, 1.0))
    distorted_valid_mask = _validate_distorted_valid_mask(
        distorted_valid_mask, (H, W)
    )
    cam = _build_aria_fisheye_screen_camera(
        ego_K=ego_K,
        ego_dist12=ego_dist12,
        image_hw=(H, W),
        device=device,
    )

    if distorted_valid_mask is None:
        boundary_xy = _sample_image_boundary_xy((H, W), samples_per_edge, device)
    else:
        boundary_xy = _sample_mask_boundary_xy(
            distorted_valid_mask, samples_per_edge, device
        )
    xy_depth = torch.cat(
        (boundary_xy, torch.ones((boundary_xy.shape[0], 1), device=device)),
        dim=-1,
    )
    rays = cam.unproject_points(xy_depth, world_coordinates=False)
    xy_norm = rays[..., :2] / rays[..., 2:].clamp_min(1e-8)
    valid = torch.isfinite(xy_norm).all(dim=-1) & (rays[..., 2] > 0)
    xy_norm = xy_norm[valid]
    if xy_norm.numel() == 0:
        raise ValueError(
            "Could not estimate undistorted intrinsics: no valid boundary rays."
        )

    x_min, x_max = xy_norm[:, 0].amin(), xy_norm[:, 0].amax()
    y_min, y_max = xy_norm[:, 1].amin(), xy_norm[:, 1].amax()

    cx_new = 0.5 * float(out_w - 1)
    cy_new = 0.5 * float(out_h - 1)
    eps = torch.tensor(1e-6, dtype=torch.float32, device=device)

    fx_full_candidates = []
    if x_max > eps:
        fx_full_candidates.append(
            torch.tensor(out_w - 1 - cx_new, device=device) / x_max
        )
    if x_min < -eps:
        fx_full_candidates.append(torch.tensor(cx_new, device=device) / (-x_min))
    fy_full_candidates = []
    if y_max > eps:
        fy_full_candidates.append(
            torch.tensor(out_h - 1 - cy_new, device=device) / y_max
        )
    if y_min < -eps:
        fy_full_candidates.append(torch.tensor(cy_new, device=device) / (-y_min))
    if not fx_full_candidates or not fy_full_candidates:
        raise ValueError("Could not estimate full-view undistorted focal length.")

    fx_full = torch.stack(fx_full_candidates).amin()
    fy_full = torch.stack(fy_full_candidates).amin()

    if distorted_valid_mask is None:
        x_inner = torch.minimum(x_max.clamp_min(eps), (-x_min).clamp_min(eps))
        y_inner = torch.minimum(y_max.clamp_min(eps), (-y_min).clamp_min(eps))
        fx_crop = torch.maximum(
            torch.tensor(cx_new, device=device) / x_inner,
            torch.tensor(out_w - 1 - cx_new, device=device) / x_inner,
        )
        fy_crop = torch.maximum(
            torch.tensor(cy_new, device=device) / y_inner,
            torch.tensor(out_h - 1 - cy_new, device=device) / y_inner,
        )
    else:
        crop_scale = _estimate_mask_crop_scale(
            cam=cam,
            distorted_valid_mask=distorted_valid_mask,
            output_hw=(out_h, out_w),
            fx_full=fx_full,
            fy_full=fy_full,
            cx_new=torch.tensor(cx_new, dtype=torch.float32, device=device),
            cy_new=torch.tensor(cy_new, dtype=torch.float32, device=device),
            samples_per_edge=samples_per_edge,
            device=device,
        )
        fx_crop = fx_full * crop_scale
        fy_crop = fy_full * crop_scale

    fx_lo, fx_hi = torch.minimum(fx_full, fx_crop), torch.maximum(fx_full, fx_crop)
    fy_lo, fy_hi = torch.minimum(fy_full, fy_crop), torch.maximum(fy_full, fy_crop)
    fx_new = (1.0 - balance) * fx_hi + balance * fx_lo
    fy_new = (1.0 - balance) * fy_hi + balance * fy_lo

    zero = torch.zeros((), dtype=torch.float32, device=device)
    one = torch.ones((), dtype=torch.float32, device=device)
    cx_new_t = torch.tensor(cx_new, dtype=torch.float32, device=device)
    cy_new_t = torch.tensor(cy_new, dtype=torch.float32, device=device)
    K_new = torch.stack(
        (
            torch.stack((fx_new, zero, cx_new_t)),
            torch.stack((zero, fy_new, cy_new_t)),
            torch.stack((zero, zero, one)),
        )
    )
    return K_new.cpu().numpy()


def build_aria_undistort_map(
    ego_K,
    ego_dist12,
    image_hw,
    output_hw=None,
    undistorted_K=None,
    balance=0.0,
    samples_per_edge=256,
    distorted_valid_mask=None,
    device="cuda",
):
    """Build cv2.remap maps from an undistorted pinhole view to distorted Aria pixels."""
    device = _resolve_torch_device(device)
    H, W = image_hw
    if output_hw is None:
        output_hw = (H, W)
    out_h, out_w = int(output_hw[0]), int(output_hw[1])
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"output_hw must be positive, got {output_hw}")
    distorted_valid_mask = _validate_distorted_valid_mask(
        distorted_valid_mask, (H, W)
    )

    if undistorted_K is None:
        undistorted_K = estimate_aria_undistorted_intrinsics(
            ego_K=ego_K,
            ego_dist12=ego_dist12,
            image_hw=(H, W),
            output_hw=(out_h, out_w),
            balance=balance,
            samples_per_edge=samples_per_edge,
            distorted_valid_mask=distorted_valid_mask,
            device=device,
        )
    K_new_t = torch.as_tensor(undistorted_K, dtype=torch.float32, device=device)
    cam = _build_aria_fisheye_screen_camera(
        ego_K=ego_K,
        ego_dist12=ego_dist12,
        image_hw=(H, W),
        device=device,
    )

    ys, xs = torch.meshgrid(
        torch.arange(out_h, dtype=torch.float32, device=device),
        torch.arange(out_w, dtype=torch.float32, device=device),
        indexing="ij",
    )
    x = (xs - K_new_t[0, 2]) / K_new_t[0, 0]
    y = (ys - K_new_t[1, 2]) / K_new_t[1, 1]
    rays = torch.stack((x, y, torch.ones_like(x)), dim=-1).reshape(-1, 3)
    src = cam.transform_points(rays)[..., :2].reshape(out_h, out_w, 2)

    map_x = src[..., 0]
    map_y = src[..., 1]
    valid = (
        torch.isfinite(map_x)
        & torch.isfinite(map_y)
        & (map_x >= 0.0)
        & (map_x <= float(W - 1))
        & (map_y >= 0.0)
        & (map_y <= float(H - 1))
    )
    if distorted_valid_mask is not None:
        valid = valid & _sample_distorted_mask_nearest(
            distorted_valid_mask, map_x, map_y
        )
    map_x = torch.where(valid, map_x, torch.full_like(map_x, -1.0))
    map_y = torch.where(valid, map_y, torch.full_like(map_y, -1.0))
    return (
        map_x.detach().cpu().numpy().astype(np.float32),
        map_y.detach().cpu().numpy().astype(np.float32),
        K_new_t.detach().cpu().numpy().astype(np.float32),
        valid.detach().cpu().numpy(),
    )


def undistort_aria_ego_image(
    ego_image,
    ego_K,
    ego_dist12,
    output_hw=None,
    undistorted_K=None,
    balance=0.0,
    samples_per_edge=256,
    interpolation=cv2.INTER_LINEAR,
    border_mode=cv2.BORDER_CONSTANT,
    border_value=0,
    distorted_valid_mask=None,
    device="cuda",
    return_map=False,
    calib_rotation_k=0,
):
    """Undistort an Aria ego RGB/BGR image using the PyTorch3D fisheye model.

    Set calib_rotation_k when the input image is display-oriented but the
    calibration is in a different 90-degree-rotated image orientation. The
    image and distorted_valid_mask are rotated by calib_rotation_k before
    undistortion; the undistorted image, K, and valid mask are rotated back
    before returning.
    """
    image = np.asarray(ego_image)
    if image.ndim < 2:
        raise ValueError(
            f"Expected image with at least 2 dims, got shape={image.shape}"
        )
    rot_direc = calib_rotation_k
    image = np.ascontiguousarray(np.rot90(image, k=rot_direc))
    if distorted_valid_mask is not None:
        distorted_valid_mask = np.ascontiguousarray(
            np.rot90(distorted_valid_mask, k=rot_direc)
        )
    image_hw = image.shape[:2]
    map_x, map_y, K_new, valid = build_aria_undistort_map(
        ego_K=ego_K,
        ego_dist12=ego_dist12,
        image_hw=image_hw,
        output_hw=output_hw,
        undistorted_K=undistorted_K,
        balance=balance,
        samples_per_edge=samples_per_edge,
        distorted_valid_mask=distorted_valid_mask,
        device=device,
    )
    undistorted = cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=interpolation,
        borderMode=border_mode,
        borderValue=border_value,
    )
    if calib_rotation_k:
        undistorted_hw = undistorted.shape[:2]
        undistorted = np.ascontiguousarray(
            np.rot90(undistorted, k=-rot_direc)
        )
        K_new = _rotate_pinhole_K_90(K_new, undistorted_hw, k=-rot_direc)
        valid = np.ascontiguousarray(np.rot90(valid, k=-rot_direc))
    if return_map:
        return undistorted, K_new, (map_x, map_y), valid
    return undistorted, K_new

def build_pinhole_camera(
    ego_w2c,
    ego_K,
    image_hw,
    device,
    intrinsics_space="ndc",
    coord_xform="egox",
):
    H, W = image_hw
    device = torch.device(device)

    ego_w2c_t = torch.as_tensor(ego_w2c, dtype=torch.float32, device=device)
    ego_K_t = torch.as_tensor(ego_K, dtype=torch.float32, device=device)
    coord_xform_t = torch.as_tensor(
        _resolve_coord_xform(coord_xform),
        dtype=torch.float32,
        device=device,
    )

    R_cv = ego_w2c_t[:3, :3]
    t_cv = ego_w2c_t[:3, 3]

    # Same convention as build_aria_fisheye_camera.
    R_pt3d = R_cv.transpose(0, 1) @ coord_xform_t
    T_pt3d = coord_xform_t.transpose(0, 1) @ t_cv

    fx = ego_K_t[0, 0]
    fy = ego_K_t[1, 1]
    cx = ego_K_t[0, 2]
    cy = ego_K_t[1, 2]

    if intrinsics_space == "ndc":
        focal_length = torch.stack((2.0 * fx / W, 2.0 * fy / H)).unsqueeze(0)
        principal_point = torch.stack(
            (2.0 * (cx / W) - 1.0, 1.0 - 2.0 * (cy / H))
        ).unsqueeze(0)
        in_ndc = True
        image_size = None
    elif intrinsics_space == "screen":
        focal_length = torch.stack((fx, fy)).unsqueeze(0)
        principal_point = torch.stack((cx, cy)).unsqueeze(0)
        in_ndc = False
        image_size = torch.tensor([[H, W]], dtype=torch.float32, device=device)
    else:
        raise ValueError(f"Unsupported intrinsics_space={intrinsics_space!r}")

    return PerspectiveCameras(
        focal_length=focal_length,
        principal_point=principal_point,
        R=R_pt3d.unsqueeze(0),
        T=T_pt3d.unsqueeze(0),
        in_ndc=in_ndc,
        image_size=image_size,
        device=device,
    )

def build_aria_fisheye_camera(
    ego_w2c,
    ego_K,
    ego_dist12,
    image_hw,
    device,
    intrinsics_space="ndc",
    coord_xform="egox",
):
    H, W = image_hw
    device = torch.device(device)

    ego_w2c_t = torch.as_tensor(ego_w2c, dtype=torch.float32, device=device)
    ego_K_t = torch.as_tensor(ego_K, dtype=torch.float32, device=device)
    ego_dist12_t = torch.as_tensor(ego_dist12, dtype=torch.float32, device=device)
    coord_xform_t = torch.as_tensor(
        _resolve_coord_xform(coord_xform),
        dtype=torch.float32,
        device=device,
    )

    R_cv = ego_w2c_t[:3, :3]
    t_cv = ego_w2c_t[:3, 3]

    # Match the EgoX-EgoPriorRenderer convention.
    R_pt3d = R_cv.transpose(0, 1) @ coord_xform_t
    T_pt3d = coord_xform_t.transpose(0, 1) @ t_cv

    fx = ego_K_t[0, 0]
    fy = ego_K_t[1, 1]
    cx = ego_K_t[0, 2]
    cy = ego_K_t[1, 2]

    # FishEyeCameras uses a single focal value.
    f = 0.5 * (fx + fy)

    if intrinsics_space == "ndc":
        f_ndc, cx_ndc, cy_ndc = _pix_to_ndc(f, cx, cy, W, H)
        focal_length = f_ndc.unsqueeze(0)
        principal_point = torch.stack((cx_ndc, cy_ndc)).unsqueeze(0)
        image_size = None
    elif intrinsics_space == "screen":
        focal_length = f.unsqueeze(0)
        principal_point = torch.stack((cx, cy)).unsqueeze(0)
        image_size = torch.tensor([[H, W]], dtype=torch.float32, device=device)
    else:
        raise ValueError(f"Unsupported intrinsics_space={intrinsics_space!r}")

    radial, tangential, thin_prism = _split_aria_distortion_params(ego_dist12_t)

    camera = FishEyeCameras(
        focal_length=focal_length,
        principal_point=principal_point,
        radial_params=radial,
        tangential_params=tangential,
        thin_prism_params=thin_prism,
        R=R_pt3d.unsqueeze(0),
        T=T_pt3d.unsqueeze(0),
        world_coordinates=True,
        device=device,
        image_size=image_size,
    )
    return camera


def render_world_pts_to_ego_frame(
    world_pts_t,  # (H0, W0, 3) or (P, 3)
    point_colors_t,  # (H0, W0, 3) or (P, 3), uint8 or float
    ego_w2c_t,  # (4, 4)
    ego_K_t,  # (3, 3)
    ego_dist_t,  # (12,)
    ego_image_t,  # (H, W, 3) uint8
    point_mask_t=None,  # (H0, W0) or (P,), True means keep this point
    point_size_px=2.0,
    coord_xform="opencv",
    camera_model="aria_fisheye",  # "pinhole" or "aria_fisheye"
    device="cuda",
):
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    return_numpy = not any(
        torch.is_tensor(x)
        for x in (world_pts_t, point_colors_t, ego_w2c_t, ego_K_t, ego_dist_t, ego_image_t, point_mask_t)
        if x is not None
    )
    H, W = ego_image_t.shape[:2]

    pts, cols = _prepare_points_and_colors(
        world_pts_t, point_colors_t, point_mask_t, device
    )
    if pts.shape[0] == 0:
        rendered_u8 = torch.zeros((H, W, 3), dtype=torch.uint8)
        mask = torch.zeros((H, W), dtype=torch.bool)
        if return_numpy:
            return rendered_u8.numpy(), mask.numpy()
        return rendered_u8, mask
    if camera_model == "aria_fisheye":
        cam = build_aria_fisheye_camera(
            ego_w2c=ego_w2c_t,
            ego_K=ego_K_t,
            ego_dist12=ego_dist_t,
            image_hw=(H, W),
            coord_xform=coord_xform,        
            device=device,
        )
    else:
        cam = build_pinhole_camera(
            ego_w2c=ego_w2c_t,
            ego_K=ego_K_t,
            image_hw=(H, W),
            coord_xform=coord_xform,
            device=device,
        )

    point_cloud = Pointclouds(points=[pts], features=[cols])

    px_to_ndc = 2.0 / max(H, W)
    radius_ndc = max(1e-5, min(0.25, point_size_px * px_to_ndc))

    raster_settings = PointsRasterizationSettings(
        image_size=(H, W),
        radius=radius_ndc,
        points_per_pixel=20,
    )
    renderer = PointsRenderer(
        rasterizer=PointsRasterizer(cameras=cam, raster_settings=raster_settings),
        compositor=AlphaCompositor(background_color=(0.0, 0.0, 0.0)),
    )

    rendered = renderer(point_cloud)[0, ..., :3].detach()
    rendered_u8 = (rendered.clamp(0.0, 1.0) * 255).to(torch.uint8).cpu()
    mask = rendered_u8.any(dim=-1)
    if return_numpy:
        return rendered_u8.numpy(), mask.numpy()
    return rendered_u8, mask


def project_world_pts_to_ego_screen(
    world_pts_t,
    ego_w2c_t,
    ego_K_t,
    ego_dist_t,
    image_hw,
    coord_xform="opencv",
    camera_model="aria_fisheye",    
    device="cuda",
):
    """Project world-space points into the Aria ego fisheye image.

    Args:
        world_pts_t: Array/tensor with shape (..., 3).
        ego_w2c_t: Ego camera extrinsic, world -> camera, shape (4, 4).
        ego_K_t: Ego camera intrinsics, shape (3, 3).
        ego_dist_t: Ego fisheye distortion coefficients, shape (12,).
        image_hw: Target image size as (height, width).
        device: Torch device used for the projection.
        coord_xform: Coordinate transform convention passed to
            build_aria_fisheye_camera. The default "egox" preserves the dense
            ego-rendering path; "aria_rot90" is useful for Aria-frame keypoints.

    Returns:
        uv: Projected screen coordinates with shape (..., 2).
        z: View-space depth with shape (...).
        valid: Boolean visibility mask with shape (...).
    """
    Ht, Wt = image_hw
    return_numpy = not torch.is_tensor(world_pts_t)
    input_shape = tuple(world_pts_t.shape)
    if len(input_shape) == 0 or input_shape[-1] != 3:
        raise ValueError(f"Expected world_pts_t shape (..., 3), got {input_shape}")
    leading_shape = input_shape[:-1]
    
    if camera_model == "aria_fisheye":
        cam = build_aria_fisheye_camera(
            ego_w2c=ego_w2c_t,
            ego_K=ego_K_t,
            ego_dist12=ego_dist_t,
            image_hw=(Ht, Wt),
            device=device,
            intrinsics_space="screen",
            coord_xform=coord_xform,
        )
    elif camera_model == "pinhole":
        cam = build_pinhole_camera(
            ego_w2c=ego_w2c_t,
            ego_K=ego_K_t,
            image_hw=(Ht, Wt),
            device=device,
            intrinsics_space="screen",
            coord_xform=coord_xform,
        )
    pts_t = torch.as_tensor(world_pts_t, dtype=torch.float32, device=device).reshape(1, -1, 3)
    view_pts = cam.get_world_to_view_transform(R=cam.R, T=cam.T).transform_points(pts_t)
    screen = cam.transform_points(pts_t)[0].reshape(*leading_shape, 3)

    uv = screen[..., :2]
    z = view_pts[0, ..., 2].reshape(*leading_shape)

    world_pts = pts_t[0].reshape(*leading_shape, 3)
    valid = torch.isfinite(world_pts).all(dim=-1)
    valid &= torch.isfinite(uv).all(dim=-1)
    valid &= torch.isfinite(z)
    valid &= z > 0
    valid &= (uv[..., 0] >= 0) & (uv[..., 0] < Wt)
    valid &= (uv[..., 1] >= 0) & (uv[..., 1] < Ht)
    if return_numpy:
        return uv.detach().cpu().numpy(), z.detach().cpu().numpy(), valid.detach().cpu().numpy()
    return uv, z, valid


def project_world_pts_to_ego_pinhole_screen(
    world_pts_t,
    ego_w2c_t,
    ego_K_t,
    image_hw,
    device="cuda",
    coord_xform="opencv",
):
    """Project world-space points into an undistorted ego pinhole image."""
    Ht, Wt = image_hw
    return_numpy = not torch.is_tensor(world_pts_t)
    input_shape = tuple(world_pts_t.shape)
    if len(input_shape) == 0 or input_shape[-1] != 3:
        raise ValueError(f"Expected world_pts_t shape (..., 3), got {input_shape}")
    leading_shape = input_shape[:-1]

    device = _resolve_torch_device(device)
    pts_t = torch.as_tensor(world_pts_t, dtype=torch.float32, device=device).reshape(
        -1, 3
    )
    ego_w2c_t = torch.as_tensor(ego_w2c_t, dtype=torch.float32, device=device)
    ego_K_t = torch.as_tensor(ego_K_t, dtype=torch.float32, device=device)
    coord_xform_t = torch.as_tensor(
        _resolve_coord_xform(coord_xform), dtype=torch.float32, device=device
    )

    R_cv = ego_w2c_t[:3, :3]
    t_cv = ego_w2c_t[:3, 3]
    R_pt3d = R_cv.transpose(0, 1) @ coord_xform_t
    T_pt3d = coord_xform_t.transpose(0, 1) @ t_cv
    view_pts = pts_t @ R_pt3d + T_pt3d

    z = view_pts[:, 2]
    z_safe = z.clamp_min(1e-6)
    u = ego_K_t[0, 0] * view_pts[:, 0] / z_safe + ego_K_t[0, 2]
    v = ego_K_t[1, 1] * view_pts[:, 1] / z_safe + ego_K_t[1, 2]
    uv = torch.stack((u, v), dim=-1).reshape(*leading_shape, 2)
    z = z.reshape(*leading_shape)

    world_pts = pts_t.reshape(*leading_shape, 3)
    valid = torch.isfinite(world_pts).all(dim=-1)
    valid &= torch.isfinite(uv).all(dim=-1)
    valid &= torch.isfinite(z)
    valid &= z > 0
    valid &= (uv[..., 0] >= 0) & (uv[..., 0] < Wt)
    valid &= (uv[..., 1] >= 0) & (uv[..., 1] < Ht)
    if return_numpy:
        return uv.detach().cpu().numpy(), z.detach().cpu().numpy(), valid.detach().cpu().numpy()
    return uv, z, valid


def project_world_pts_to_exo_screen(
    world_pts_t,
    exo_w2c_t,
    exo_K_t,
    image_hw,
    coord_xform="screen",
    camera_model="pinhole",
    device="cuda",
):
    """Project world-space points into an exo pinhole image.

    Args:
        world_pts_t: Array/tensor with shape (..., 3).
        exo_w2c_t: Exo camera extrinsic, world -> camera, shape (4, 4).
        exo_K_t: Exo pinhole intrinsics, shape (3, 3).
        image_hw: Target image size as (height, width).
        coord_xform: Optional camera-coordinate transform. The default
            "screen" keeps the standard pinhole image convention.
        camera_model: Only "pinhole" is supported for exo cameras.
        device: Torch device used for the projection.

    Returns:
        uv: Projected pixel coordinates with shape (..., 2).
        z: Camera-space depth with shape (...).
        valid: Boolean visibility mask with shape (...).
    """
    if str(camera_model).lower() != "pinhole":
        raise ValueError(
            "Unsupported camera_model="
            f"{camera_model!r}; exo projection only supports 'pinhole'"
        )

    Ht, Wt = image_hw
    return_numpy = not torch.is_tensor(world_pts_t)
    input_shape = (
        tuple(world_pts_t.shape)
        if torch.is_tensor(world_pts_t)
        else tuple(np.shape(world_pts_t))
    )
    if len(input_shape) == 0 or input_shape[-1] != 3:
        raise ValueError(f"Expected world_pts_t shape (..., 3), got {input_shape}")
    leading_shape = input_shape[:-1]

    device = _resolve_torch_device(device)
    cam = build_pinhole_camera(
        ego_w2c=exo_w2c_t,
        ego_K=exo_K_t,
        image_hw=(Ht, Wt),
        device=device,
        intrinsics_space="screen",
        coord_xform=coord_xform,
    )

    pts_t = torch.as_tensor(world_pts_t, dtype=torch.float32, device=device).reshape(
        1, -1, 3
    )
    view_pts = cam.get_world_to_view_transform(R=cam.R, T=cam.T).transform_points(
        pts_t
    )
    screen = cam.transform_points(pts_t)[0].reshape(*leading_shape, 3)

    uv = screen[..., :2]
    z = view_pts[0, ..., 2].reshape(*leading_shape)

    world_pts = pts_t[0].reshape(*leading_shape, 3)
    valid = torch.isfinite(world_pts).all(dim=-1)
    valid &= torch.isfinite(uv).all(dim=-1)
    valid &= torch.isfinite(z)
    valid &= z > 0
    valid &= (uv[..., 0] >= 0) & (uv[..., 0] < Wt)
    valid &= (uv[..., 1] >= 0) & (uv[..., 1] < Ht)

    if return_numpy:
        return (
            uv.detach().cpu().numpy(),
            z.detach().cpu().numpy(),
            valid.detach().cpu().numpy(),
        )
    return uv, z, valid


def project_world_vertices_to_exo_image(
    vertices_world,
    exo_camera_t,
    exo_K_t,
    image_hw=None,
    coord_xform="screen",
    extrinsics="c2w",
    device="cuda",
    return_valid=False,
):
    """Compatibility wrapper for project_world_pts_to_exo_screen."""
    device = _resolve_torch_device(device)
    exo_camera_t = torch.as_tensor(exo_camera_t, dtype=torch.float32, device=device)
    extrinsics = str(extrinsics).lower()
    if extrinsics in {"c2w", "camera_to_world"}:
        exo_w2c_t = torch.linalg.inv(exo_camera_t)
    elif extrinsics in {"w2c", "world_to_camera"}:
        exo_w2c_t = exo_camera_t
    else:
        raise ValueError(
            f"Unsupported extrinsics={extrinsics!r}; expected 'c2w' or 'w2c'"
        )

    if image_hw is None:
        return_numpy = not torch.is_tensor(vertices_world)
        input_shape = (
            tuple(vertices_world.shape)
            if torch.is_tensor(vertices_world)
            else tuple(np.shape(vertices_world))
        )
        if len(input_shape) == 0 or input_shape[-1] != 3:
            raise ValueError(
                f"Expected vertices_world shape (..., 3), got {input_shape}"
            )
        leading_shape = input_shape[:-1]

        pts_t = torch.as_tensor(vertices_world, dtype=torch.float32, device=device).reshape(
            -1, 3
        )
        exo_K_t = torch.as_tensor(exo_K_t, dtype=torch.float32, device=device)
        coord_xform_t = torch.as_tensor(
            _resolve_coord_xform(coord_xform), dtype=torch.float32, device=device
        )
        R_cv = exo_w2c_t[:3, :3]
        t_cv = exo_w2c_t[:3, 3]
        R_pt3d = R_cv.transpose(0, 1) @ coord_xform_t
        T_pt3d = coord_xform_t.transpose(0, 1) @ t_cv
        view_pts = pts_t @ R_pt3d + T_pt3d
        z = view_pts[:, 2]
        z_safe = z.clamp_min(1e-6)
        u = exo_K_t[0, 0] * view_pts[:, 0] / z_safe + exo_K_t[0, 2]
        v = exo_K_t[1, 1] * view_pts[:, 1] / z_safe + exo_K_t[1, 2]
        uv = torch.stack((u, v), dim=-1).reshape(*leading_shape, 2)
        z = z.reshape(*leading_shape)
        valid = torch.isfinite(pts_t.reshape(*leading_shape, 3)).all(dim=-1)
        valid &= torch.isfinite(uv).all(dim=-1)
        valid &= torch.isfinite(z)
        valid &= z > 0
        if return_numpy:
            uv = uv.detach().cpu().numpy()
            z = z.detach().cpu().numpy()
            valid = valid.detach().cpu().numpy()
        if return_valid:
            return uv, z, valid
        return uv, z

    uv, z, valid = project_world_pts_to_exo_screen(
        vertices_world,
        exo_w2c_t,
        exo_K_t,
        image_hw=image_hw,
        coord_xform=coord_xform,
        camera_model="pinhole",
        device=device,
    )
    if return_valid:
        return uv, z, valid
    return uv, z


def _project_world_pts_to_ego_screen(
    world_pts_t, ego_w2c_t, ego_K_t, ego_dist_t, image_hw, device
):
    return project_world_pts_to_ego_screen(
        world_pts_t=world_pts_t,
        ego_w2c_t=ego_w2c_t,
        ego_K_t=ego_K_t,
        ego_dist_t=ego_dist_t,
        image_hw=image_hw,
        device=device,
    )


def _splat_to_target_view(uv, z, image_hw, radius_px, colors=None):
    Ht, Wt = image_hw
    render = None if colors is None else np.zeros((Ht, Wt, 3), dtype=np.float32)
    depth = np.full((Ht, Wt), np.inf, dtype=np.float32)
    mask = np.zeros((Ht, Wt), dtype=bool)
    radius = max(0, int(radius_px))

    uv_i = np.rint(uv).astype(np.int32)
    for idx, ((u, v), depth_value) in enumerate(zip(uv_i, z)):
        u0 = max(0, u - radius)
        u1 = min(Wt - 1, u + radius)
        v0 = max(0, v - radius)
        v1 = min(Ht - 1, v + radius)
        patch_depth = depth[v0 : v1 + 1, u0 : u1 + 1]
        nearer = depth_value < patch_depth
        if not np.any(nearer):
            continue
        patch_depth[nearer] = depth_value
        mask[v0 : v1 + 1, u0 : u1 + 1] |= nearer
        if render is not None:
            patch_render = render[v0 : v1 + 1, u0 : u1 + 1]
            patch_render[nearer] = colors[idx]

    return render, mask


def render_projected_points_to_ego_screen_debug(
    world_pts_t,  # (Hs, Ws, 3) or (P, 3)
    point_colors_t,  # (Hs, Ws, 3) or (P, 3), uint8 or float
    ego_w2c_t,  # (4, 4)
    ego_K_t,  # (3, 3)
    ego_dist_t,  # (12,)
    ego_image_t,  # (Ht, Wt, 3) uint8/float, only used as background + size
    point_mask_t=None,  # (Hs, Ws) or (P,), True means keep this point
    point_radius_px=1,
    overlay_alpha=0.65,
    return_keep_masks=False,
    keep_base_valid_mask=None,
    keep_dist_thresh_px=12.0,
    keep_min_large_neighbors=3,
    device="cuda",
):
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    Ht, Wt = ego_image_t.shape[:2]
    Hs, Ws = world_pts_t.shape[:2]

    pts, cols = _prepare_points_and_colors(world_pts_t, point_colors_t, point_mask_t)
    if pts.shape[0] == 0:
        blank = np.zeros((Ht, Wt, 3), dtype=np.uint8)
        overlay = ego_image_t.copy()
        mask = np.zeros((Ht, Wt), dtype=bool)
        if return_keep_masks:
            keep_src = np.zeros((Hs, Ws), dtype=bool)
            keep_tgt = np.zeros((Ht, Wt), dtype=bool)
            return blank, overlay, mask, keep_src, keep_tgt
        return blank, overlay, mask

    uv_all, z_all, valid_all = _project_world_pts_to_ego_screen(
        world_pts_t=world_pts_t,
        ego_w2c_t=ego_w2c_t,
        ego_K_t=ego_K_t,
        ego_dist_t=ego_dist_t,
        image_hw=(Ht, Wt),
        device=device,
    )

    render_valid = valid_all.reshape(-1)
    if point_mask_t is not None:
        render_valid &= np.asarray(point_mask_t, dtype=bool).reshape(-1)

    if not np.any(render_valid):
        blank = np.zeros((Ht, Wt, 3), dtype=np.uint8)
        overlay = ego_image_t.copy()
        mask = np.zeros((Ht, Wt), dtype=bool)
        if return_keep_masks:
            keep_src = build_target_neighbor_consistency_mask(
                world_pts_t=world_pts_t,
                ego_w2c_t=ego_w2c_t,
                ego_K_t=ego_K_t,
                ego_dist_t=ego_dist_t,
                ego_image_t=ego_image_t,
                base_valid_mask=keep_base_valid_mask,
                dist_thresh_px=keep_dist_thresh_px,
                min_large_neighbors=keep_min_large_neighbors,
                device=device,
            )
            keep_tgt = np.zeros((Ht, Wt), dtype=bool)
            return blank, overlay, mask, keep_src, keep_tgt
        return blank, overlay, mask

    cols_all = np.asarray(point_colors_t).reshape(-1, 3).astype(np.float32)
    if cols_all.size > 0 and cols_all.max() > 1.0:
        cols_all = cols_all / 255.0
    render, mask = _splat_to_target_view(
        uv=uv_all.reshape(-1, 2)[render_valid],
        z=z_all.reshape(-1)[render_valid],
        image_hw=(Ht, Wt),
        radius_px=point_radius_px,
        colors=cols_all[render_valid],
    )

    render_u8 = (np.clip(render, 0.0, 1.0) * 255).astype(np.uint8)

    if ego_image_t.dtype == np.uint8:
        bg_u8 = ego_image_t.copy()
    else:
        bg_u8 = (np.clip(ego_image_t, 0.0, 1.0) * 255).astype(np.uint8)

    overlay = bg_u8.copy()
    overlay[mask] = (
        overlay_alpha * bg_u8[mask] + (1.0 - overlay_alpha) * render_u8[mask]
    ).astype(np.uint8)

    if not return_keep_masks:
        return render_u8, overlay, mask

    keep_src = build_target_neighbor_consistency_mask(
        world_pts_t=world_pts_t,
        ego_w2c_t=ego_w2c_t,
        ego_K_t=ego_K_t,
        ego_dist_t=ego_dist_t,
        ego_image_t=ego_image_t,
        base_valid_mask=keep_base_valid_mask,
        dist_thresh_px=keep_dist_thresh_px,
        min_large_neighbors=keep_min_large_neighbors,
        device=device,
    )
    keep_valid = keep_src.reshape(-1) & valid_all.reshape(-1)
    _, keep_tgt = _splat_to_target_view(
        uv=uv_all.reshape(-1, 2)[keep_valid],
        z=z_all.reshape(-1)[keep_valid],
        image_hw=(Ht, Wt),
        radius_px=point_radius_px,
        colors=None,
    )
    return render_u8, overlay, mask, keep_src, keep_tgt


def build_target_neighbor_consistency_mask(
    world_pts_t,  # (Hs, Ws, 3): source-view 3D points in world coordinates
    ego_w2c_t,  # (4, 4): target ego camera extrinsic, world -> camera
    ego_K_t,  # (3, 3): target ego intrinsics
    ego_dist_t,  # (12,): target ego distortion params
    ego_image_t,  # (Ht, Wt, 3): target image, only used for size
    base_valid_mask=None,
    dist_thresh_px=12.0,
    min_large_neighbors=3,
    device="cuda",
):
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    return_numpy = not any(
        torch.is_tensor(x) for x in (world_pts_t, ego_w2c_t, ego_K_t, ego_dist_t, ego_image_t, base_valid_mask) if x is not None
    )
    Hs, Ws = world_pts_t.shape[:2]
    Ht, Wt = ego_image_t.shape[:2]

    uv, _, valid = _project_world_pts_to_ego_screen(
        world_pts_t=world_pts_t,
        ego_w2c_t=ego_w2c_t,
        ego_K_t=ego_K_t,
        ego_dist_t=ego_dist_t,
        image_hw=(Ht, Wt),
        device=device,
    )

    # Optionally combine with another mask, e.g. depth-valid or confidence-valid.
    if base_valid_mask is not None:
        valid &= torch.as_tensor(base_valid_mask, dtype=torch.bool, device=device)

    # For each valid source pixel, count:
    # 1. how many source-grid neighbors it can compare against
    # 2. how many of those neighbors are inconsistent in target view
    # A neighbor is inconsistent if it is invalid after projection, or if both
    # points are valid but their target projections are too far apart.
    uv = torch.as_tensor(uv, dtype=torch.float32, device=device)
    valid = torch.as_tensor(valid, dtype=torch.bool, device=device)
    large_count = torch.zeros((Hs, Ws), dtype=torch.uint8, device=device)
    neighbor_count = torch.zeros((Hs, Ws), dtype=torch.uint8, device=device)

    def accumulate(a, b):
        # a and b are matching slices representing neighbor pairs.
        a_valid = valid[a]
        b_valid = valid[b]

        # Distance between projected target positions of neighboring source pixels.
        d = torch.linalg.norm(uv[a] - uv[b], dim=-1)

        # For a valid endpoint, an invalid neighbor is also treated as inconsistent.
        large_a = a_valid & ((~b_valid) | (b_valid & (d > dist_thresh_px)))
        large_b = b_valid & ((~a_valid) | (a_valid & (d > dist_thresh_px)))

        large_count[a] += large_a.to(torch.uint8)
        neighbor_count[a] += a_valid.to(torch.uint8)

        large_count[b] += large_b.to(torch.uint8)
        neighbor_count[b] += b_valid.to(torch.uint8)

    # Vertical neighbors: (y, x) <-> (y-1, x)
    accumulate((slice(1, None), slice(None)), (slice(None, -1), slice(None)))

    # Horizontal neighbors: (y, x) <-> (y, x-1)
    accumulate((slice(None), slice(1, None)), (slice(None), slice(None, -1)))

    # Reject a point if it disagrees with enough of its neighbors.
    reject = (large_count >= min_large_neighbors) & (
        neighbor_count >= min_large_neighbors
    )

    # Final keep mask
    keep = valid & (~reject)
    if return_numpy:
        return keep.cpu().numpy()
    return keep
