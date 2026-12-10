"""EgoExo take loader using annotations/ego_pose/*/camera_pose/<take_uid>.json.

This module provides a drop-in iterator named
`iter_take_frames_with_frames_and_intrinsics` with behavior compatible with
`pi3.utils.egoexo_take_data`, but it sources camera intrinsics/extrinsics from
the ego-pose annotation JSON instead of timesync/trajectory CSV files.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import matplotlib.pyplot as plt
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from pi3.utils.egoexo_take_data import (
    build_undistort_map,
    gopro_intrinsics_to_KD,
    get_frame_aligned_video_paths,
    get_video_size,
    load_gopro_intrinsics,
    load_take_meta,
    scale_intrinsics,
)
from pi3.utils.ego_camera_utils import build_aria_undistort_map
from pi3.utils.exo_camera_utils import project_world_vertices_to_exo_image


def _is_mat3x4(x: object) -> bool:
    arr = np.asarray(x)
    return arr.shape == (3, 4)


def _is_mat4x4(x: object) -> bool:
    arr = np.asarray(x)
    return arr.shape == (4, 4)


def _as_4x4(x: object) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.shape == (4, 4):
        return arr
    if arr.shape == (3, 4):
        out = np.eye(4, dtype=np.float32)
        out[:3, :4] = arr
        return out
    raise ValueError(f"Expected 3x4 or 4x4 extrinsics, got shape={arr.shape}")


def _c2w_from_w2c(w2c: object) -> np.ndarray:
    return np.linalg.inv(_as_4x4(w2c)).astype(np.float32)


def _infer_size_from_k(K: np.ndarray | None) -> tuple[int, int] | None:
    if K is None or K.shape != (3, 3):
        return None
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    w = int(round(cx * 2.0))
    h = int(round(cy * 2.0))
    if w <= 0 or h <= 0:
        return None
    return (w, h)


def scale_pinhole_K(
    K: np.ndarray | None,
    from_size: tuple[int, int] | np.ndarray | None,
    to_size: tuple[int, int] | np.ndarray | None,
) -> np.ndarray | None:
    if K is None:
        return None
    from_size = None if from_size is None else tuple(int(v) for v in from_size)
    to_size = None if to_size is None else tuple(int(v) for v in to_size)
    scaled_K = scale_intrinsics(
        np.asarray(K, dtype=np.float32),
        from_size,
        to_size,
    )
    if scaled_K is None:
        return None
    return np.asarray(scaled_K, dtype=np.float32)


def _k_to_legacy_intrinsics_dict(
    K: np.ndarray | None,
    distortion_coeffs: np.ndarray | None = None,
    orig_size: tuple[int, int] | None = None,
    model: str = "FisheyeRadTan",
) -> dict | None:
    if K is None or K.shape != (3, 3):
        return None
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    params = [fx, fy, cx, cy]
    if distortion_coeffs is not None:
        d = np.asarray(distortion_coeffs, dtype=np.float32).reshape(-1)
        if d.size > 0:
            params.extend(float(v) for v in d)
    intr = {"model": model, "params": params}
    if orig_size is not None:
        intr["image_width"] = int(orig_size[0])
        intr["image_height"] = int(orig_size[1])
    return intr


def _rotate_pinhole_K_90(
    K: np.ndarray, image_hw: tuple[int, int], k: int
) -> np.ndarray:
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


def _rotate_pinhole_dist_90(dist12: np.ndarray, k: int) -> np.ndarray:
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


def _rotate_size_90(size_wh: tuple[int, int], k: int) -> tuple[int, int]:
    w, h = int(size_wh[0]), int(size_wh[1])
    if int(k) % 2:
        return (h, w)
    return (w, h)


def _drop_downscaled_path_segment(path: Path) -> Path:
    parts = list(path.parts)
    if "downscaled" not in parts:
        return path
    idx = parts.index("downscaled")
    if idx + 1 >= len(parts):
        return path
    return Path(*parts[:idx], *parts[idx + 2 :])


def _resolve_torch_device(device: str | torch.device | None):
    if device is None:
        return None
    device_name = str(device).lower()
    if device_name in {"cv2", "opencv", "none"}:
        return None
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        return None
    return device


def _cv_maps_to_float_xy(
    map1: np.ndarray,
    map2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if map1.dtype == np.float32 and map2.dtype == np.float32:
        if map1.ndim == 2 and map2.ndim == 2:
            return np.ascontiguousarray(map1), np.ascontiguousarray(map2)
        if map1.ndim == 3 and map1.shape[-1] == 2:
            return np.ascontiguousarray(map1[..., 0]), np.ascontiguousarray(map1[..., 1])

    map_x, map_y = cv2.convertMaps(map1, map2, cv2.CV_32FC1)
    return np.ascontiguousarray(map_x), np.ascontiguousarray(map_y)


def _build_torch_remap_grid(
    map1: np.ndarray,
    map2: np.ndarray,
    input_hw: tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    input_h, input_w = input_hw
    map_x, map_y = _cv_maps_to_float_xy(map1, map2)
    map_x_t = torch.as_tensor(map_x, dtype=torch.float32, device=device)
    map_y_t = torch.as_tensor(map_y, dtype=torch.float32, device=device)
    grid_x = 2.0 * map_x_t / max(input_w - 1, 1) - 1.0
    grid_y = 2.0 * map_y_t / max(input_h - 1, 1) - 1.0
    return torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)


def get_torch_remap_grid(
    map1: np.ndarray,
    map2: np.ndarray,
    input_hw: tuple[int, int],
    device: str | torch.device | None = "cuda",
) -> torch.Tensor | None:
    device = _resolve_torch_device(device)
    if device is None:
        return None
    try:
        return _build_torch_remap_grid(map1, map2, input_hw=input_hw, device=device)
    except RuntimeError:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return None


def _remap_frame_bgr(
    frame_bgr: np.ndarray,
    map1: np.ndarray,
    map2: np.ndarray,
    torch_grid: torch.Tensor | None,
) -> np.ndarray:
    if torch_grid is None:
        return cv2.remap(frame_bgr, map1, map2, cv2.INTER_LINEAR)

    frame = np.ascontiguousarray(frame_bgr)
    frame_t = torch.from_numpy(frame).to(
        device=torch_grid.device, dtype=torch.float32, non_blocking=True
    )
    frame_t = frame_t.permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        remapped = F.grid_sample(
            frame_t,
            torch_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
    remapped = remapped.squeeze(0).permute(1, 2, 0)
    if frame_bgr.dtype == np.uint8:
        remapped = remapped.round().clamp(0, 255).to(torch.uint8)
        return remapped.cpu().numpy()
    return remapped.cpu().numpy().astype(frame_bgr.dtype, copy=False)


def camera_xy_rot_for_image_rot_90(k):
    k = int(k) % 4
    if k == 0:
        return np.eye(3, dtype=np.float32)
    if k == 1:
        return np.array([
            [0,  1, 0],
            [-1, 0, 0],
            [0,  0, 1],
        ], dtype=np.float32)
    if k == 2:
        return np.array([
            [-1, 0, 0],
            [0, -1, 0],
            [0,  0, 1],
        ], dtype=np.float32)
    return np.array([
        [0, -1, 0],
        [1,  0, 0],
        [0,  0, 1],
    ], dtype=np.float32)


def _select_ego_pose_key(camera_pose_data: dict, ego_stream: str) -> str | None:
    aria_keys = sorted(k for k in camera_pose_data if k.startswith("aria"))
    if not aria_keys:
        return None
    prefix = ego_stream.split("_")[0]
    for k in aria_keys:
        if k.startswith(prefix):
            return k
    return aria_keys[0]


def _resolve_camera_pose_json_path(
    take_meta: dict,
    meta_root: str,
    ego_pose_root: str | None = None,
    ego_pose_split: str | None = None,
) -> Path:
    root = (
        Path(ego_pose_root)
        if ego_pose_root is not None
        else Path(meta_root) / "annotations" / "ego_pose"
    )
    split_folders = ["train", "val", "test", "generated"]
    splits = (
        [ego_pose_split] if ego_pose_split is not None else split_folders
    )
    take_uid = take_meta.get("take_uid")
    if take_uid is None:
        raise FileNotFoundError(
            "camera_pose json lookup requires take_uid, but it is missing in take metadata "
            f"under {root} (searched splits={splits})"
        )
    for split in splits:
        path = root / split / "camera_pose" / f"{take_uid}.json"
        if path.exists():
            return path
    raise FileNotFoundError(
        f"camera_pose json not found for take_uid={take_uid} under {root} "
        f"(searched splits={splits})"
    )


def _parse_ego_extrinsics_dict_to_c2w(
    ego_extrinsics_obj: object,
) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    if isinstance(ego_extrinsics_obj, dict):
        for k, v in ego_extrinsics_obj.items():
            if str(k).isdigit():
                out[int(k)] = _c2w_from_w2c(v)
        return out

    if isinstance(ego_extrinsics_obj, list):
        if len(ego_extrinsics_obj) == 0:
            return out
        # Single 3x4/4x4.
        if _is_mat3x4(ego_extrinsics_obj) or _is_mat4x4(ego_extrinsics_obj):
            out[0] = _c2w_from_w2c(ego_extrinsics_obj)
            return out
        # List of per-frame 3x4/4x4.
        for idx, m in enumerate(ego_extrinsics_obj):
            if _is_mat3x4(m) or _is_mat4x4(m):
                out[idx] = _c2w_from_w2c(m)
        return out

    return out


def _extract_exo_w2c(exo_obj: object) -> np.ndarray | None:
    if exo_obj is None:
        return None
    if _is_mat3x4(exo_obj) or _is_mat4x4(exo_obj):
        return _as_4x4(exo_obj)
    if isinstance(exo_obj, list) and len(exo_obj) > 0:
        # Sometimes stored as list-of-frames for completeness; use first frame.
        first = exo_obj[0]
        if _is_mat3x4(first) or _is_mat4x4(first):
            return _as_4x4(first)
    if isinstance(exo_obj, dict):
        numeric_keys = sorted(int(k) for k in exo_obj.keys() if str(k).isdigit())
        if numeric_keys:
            return _as_4x4(exo_obj[str(numeric_keys[0])])
    return None


def load_aria_distortion_coeffs(
    online_calibration_path: str | Path,
    ego_label: str = "camera-rgb",
    frame_idx: int = 0,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Load Aria distortion coefficients from online_calibration.jsonl.

    Returns:
        radial_distortion_coeffs: [k1..k6] or None
        tangential_distortion_coeffs: [p1, p2] or None
        thin_prism_distortion_coeffs: [s1..s4] or None
        focal_length: [fx, fy] or None
        principal_point: [cx, cy] or None
    """
    path = Path(online_calibration_path)

    lines = path.read_text().splitlines()

    idx = max(0, min(int(frame_idx), len(lines) - 1))
    obj = json.loads(lines[idx])

    aria_calib = None
    for cam_calib in obj.get("CameraCalibrations", []):
        if cam_calib.get("Label") == ego_label:
            aria_calib = cam_calib
            break
    if aria_calib is None:
        return None, None, None, None, None

    projection = aria_calib.get("Projection", {})
    model = str(projection.get("Name", ""))
    params = np.asarray(projection.get("Params", []), dtype=np.float32).reshape(-1)
    if params.size == 0:
        return None, None, None, None, None

    if model == "FisheyeRadTanThinPrism":
        # Expected layout: [f, cx, cy, k1..k6, p1, p2, s1..s4]
        if params.size < 15:
            return None, None, None, None, None
        f = float(params[0])
        focal_length = np.array([f, f], dtype=np.float32)
        principal_point = np.array([params[1], params[2]], dtype=np.float32)
        radial_distortion_coeffs = np.asarray(params[3:9], dtype=np.float32)
        tangential_distortion_coeffs = np.asarray(params[9:11], dtype=np.float32)
        thin_prism_distortion_coeffs = np.asarray(params[11:15], dtype=np.float32)
        return (
            radial_distortion_coeffs,
            tangential_distortion_coeffs,
            thin_prism_distortion_coeffs,
            focal_length,
            principal_point,
        )

    # Legacy layouts with explicit fx/fy/cx/cy first.
    if params.size < 4:
        return None, None, None, None, None
    focal_length = np.array([params[0], params[1]], dtype=np.float32)
    principal_point = np.array([params[2], params[3]], dtype=np.float32)
    d = np.asarray(params[4:], dtype=np.float32)
    radial_distortion_coeffs = d[:6] if d.size >= 1 else None
    tangential_distortion_coeffs = d[6:8] if d.size >= 8 else None
    thin_prism_distortion_coeffs = d[8:12] if d.size >= 12 else None
    return (
        radial_distortion_coeffs,
        tangential_distortion_coeffs,
        thin_prism_distortion_coeffs,
        focal_length,
        principal_point,
    )

def read_frame(
    cap_name: str,
    frame_idx: int,
    caps: dict[str, cv2.VideoCapture],
    current: dict[str, int],
    sequential: bool,
):
    cap = caps.get(cap_name)
    if cap is None:
        return None
    if not sequential:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if ok:
            current[cap_name] = frame_idx + 1
            return frame
        return None

    cur = current.get(cap_name, 0)
    if frame_idx < cur:
        return None
    while cur < frame_idx:
        ok, _ = cap.read()
        if not ok:
            return None
        cur += 1
    ok, frame = cap.read()
    if not ok:
        return None
    current[cap_name] = cur + 1
    return frame


def iter_take_frames_with_frames_and_intrinsics(
    take_name,
    ego_stream="aria01_214-1",
    ego_label="camera-rgb",
    start_frame=None,
    end_frame=None,
    max_frames=None,
    sequential=True,
    exo_video_root=None,
    raw_exo_video_root="/data/egoexo",
    ego_video_root=None,
    meta_root="/data/egoexo",
    exo_downscaled_height=None,
    load_original_exo_frames=False,
    ego_pose_root=None,
    ego_pose_split=None,
    ego_intrinsics_source_size = (2880, 2880),
    ego_calib_rotation_k=1,
    ego_undistort_fxfycxcy=[150.0, 150.0, 255.5, 255.5],
    ego_undistort_output_hw=(512, 512),
    device="cuda",
    **kwargs,
):
    """Yield aligned per-frame payloads using ego_pose camera_pose json.

    The output item schema matches the original iterator from
    `pi3.utils.egoexo_take_data`. When ``load_original_exo_frames`` is true,
    each exo payload also contains an undistorted ``original_frame_bgr`` from
    the original-resolution frame-aligned video under ``raw_exo_video_root``.
    Its resolution-specific intrinsics are used only to build the undistortion
    map and are not stored.
    """

    if exo_video_root is None:
        exo_video_root = meta_root
    if raw_exo_video_root is None:
        raw_exo_video_root = exo_video_root
    if ego_video_root is None:
        ego_video_root = meta_root

    take_meta = load_take_meta(
        take_name, takes_path=str(Path(meta_root) / "takes.json")
    )
    take_root_exo_video = Path(exo_video_root) / take_meta["root_dir"]
    take_root_raw_exo_video = Path(raw_exo_video_root) / take_meta["root_dir"]
    ego_video_root = meta_root if ego_video_root is None else ego_video_root
    take_root_ego_video = Path(ego_video_root) / take_meta["root_dir"]
    take_root_meta = Path(meta_root) / take_meta["root_dir"]

    pose_json_path = _resolve_camera_pose_json_path(
        take_meta=take_meta,
        meta_root=meta_root,
        ego_pose_root=ego_pose_root,
        ego_pose_split=ego_pose_split,
    )
    with pose_json_path.open("r") as f:
        pose_data = json.load(f)

    if exo_downscaled_height is not None:
        exo_downscaled_height = int(exo_downscaled_height)
        if exo_downscaled_height <= 0:
            raise ValueError(
                "exo_downscaled_height must be positive, got "
                f"{exo_downscaled_height}"
            )

    exo_video_paths = get_frame_aligned_video_paths(
        take_root_exo_video, exo_downscaled_height
    )
    original_exo_video_paths = (
        get_frame_aligned_video_paths(
            take_root_raw_exo_video,
            None,
            fallback_to_original=False,
        )
        if load_original_exo_frames
        else {}
    )
    # original_exo_video_base = take_root_exo_video / "frame_aligned_videos"
    # exo_resize_after_load = bool(
    #     exo_downscaled_height is not None
    #     and exo_video_paths
    #     and next(iter(exo_video_paths.values())).parent == original_exo_video_base
    # )
    # if exo_resize_after_load:
    #     downscaled_video_base = (
    #         original_exo_video_base
    #         / "downscaled"
    #         / str(exo_downscaled_height)
    #     )
    #     print(
    #         f"Downscaled exo videos not found at {downscaled_video_base}; "
    #         "using the original videos and resizing decoded frames to "
    #         f"height {exo_downscaled_height}."
    #     )
    ego_video_paths = get_frame_aligned_video_paths(take_root_ego_video, None)
    # if not exo_video_paths:
    #     raise RuntimeError(f"No frame-aligned videos found under {take_root_exo_video}")

    exo_cam_ids = sorted(
        k for k in pose_data.keys() if k.startswith(("cam", "gp")) and k in exo_video_paths
    )
    if len(exo_cam_ids) == 0:
        raise RuntimeError(
            f"No exo camera overlap between pose json and videos for take {take_name}. "
            f"pose_json cams={[k for k in pose_data.keys() if k.startswith('cam')]}, "
            f"video cams={[k for k in exo_video_paths.keys() if k.startswith('cam')]}"
        )
    if load_original_exo_frames:
        missing_original_cams = [
            cam_id for cam_id in exo_cam_ids if cam_id not in original_exo_video_paths
        ]
        if missing_original_cams:
            raise RuntimeError(
                "Original-resolution frame-aligned videos are missing for exo "
                f"cameras {missing_original_cams} under {take_root_raw_exo_video}"
            )

    aria_video_streams = sorted(k for k in ego_video_paths.keys() if k.startswith("aria"))
    chosen_ego_stream = ego_stream if ego_stream in ego_video_paths else None
    if chosen_ego_stream is None and aria_video_streams:
        chosen_ego_stream = aria_video_streams[0]

    ego_pose_key = _select_ego_pose_key(pose_data, chosen_ego_stream or ego_stream)
    ego_intrinsics_K = None
    ego_radial_distortion_coeffs = None
    ego_tangential_distortion_coeffs = None
    ego_thin_prism_distortion_coeffs = None
    ego_distortion_coeffs = None
    ego_pose_c2w_by_frame: dict[int, np.ndarray] = {}
    if chosen_ego_stream is None:
        raise RuntimeError("No aria video stream found.")
    if ego_pose_key is None:
        raise RuntimeError(f"No aria key found in camera_pose json: {pose_json_path}")
    ego_obj = pose_data.get(ego_pose_key, {})
    online_calib_path = take_root_meta / "trajectory" / "online_calibration.jsonl"
    (
        ego_radial_distortion_coeffs,
        ego_tangential_distortion_coeffs,
        ego_thin_prism_distortion_coeffs,
        focal_length,
        principal_point,
    ) = load_aria_distortion_coeffs(
        online_calib_path,
        ego_label=ego_label,
        frame_idx=0,
    )
    assert (
        focal_length is not None and principal_point is not None
    ), "Failed to load valid focal length and principal point from online calibration."
    fx = float(np.asarray(focal_length, dtype=np.float32).reshape(-1)[0])
    fy_arr = np.asarray(focal_length, dtype=np.float32).reshape(-1)
    fy = float(fy_arr[1]) if fy_arr.size > 1 else fx
    pp = np.asarray(principal_point, dtype=np.float32).reshape(-1)
    assert (
        pp.size >= 2
    ), "Failed to load valid principal point from online calibration."
    cx, cy = float(pp[0]), float(pp[1])
    ego_intrinsics_K = np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    d_parts: list[np.ndarray] = []
    d_parts.append(
        np.asarray(ego_radial_distortion_coeffs, dtype=np.float32).reshape(-1)
    )
    d_parts.append(
        np.asarray(ego_tangential_distortion_coeffs, dtype=np.float32).reshape(-1)
    )
    d_parts.append(
        np.asarray(ego_thin_prism_distortion_coeffs, dtype=np.float32).reshape(-1)
    )
    ego_distortion_coeffs = np.concatenate(d_parts, axis=0).astype(np.float32)
    ego_intrinsics_source_size_for_video = (
        tuple(ego_intrinsics_source_size)
        if ego_intrinsics_source_size is not None
        else None
    )

    ego_pose_c2w_by_frame = _parse_ego_extrinsics_dict_to_c2w(
        ego_obj.get("camera_extrinsics")
    )
    assert (
        ego_pose_c2w_by_frame
    ), f"No ego camera_extrinsics found for key '{ego_pose_key}' in {pose_json_path}"

    if ego_calib_rotation_k:
        if ego_intrinsics_source_size is None:
            raise ValueError(
                "ego_intrinsics_source_size is required when "
                "ego_calib_rotation_k is non-zero."
            )
        ego_rotation_k = -int(ego_calib_rotation_k)
        ego_intrinsics_K = _rotate_pinhole_K_90(
            ego_intrinsics_K,
            image_hw=(
                int(ego_intrinsics_source_size[1]),
                int(ego_intrinsics_source_size[0]),
            ),
            k=ego_rotation_k,
        )
        ego_distortion_coeffs = _rotate_pinhole_dist_90(
            ego_distortion_coeffs,
            k=ego_rotation_k,
        )
        ego_intrinsics_source_size_for_video = _rotate_size_90(
            ego_intrinsics_source_size,
            k=ego_rotation_k,
        )
        ego_radial_distortion_coeffs = ego_distortion_coeffs[:6].copy()
        ego_tangential_distortion_coeffs = ego_distortion_coeffs[6:8].copy()
        ego_thin_prism_distortion_coeffs = ego_distortion_coeffs[8:12].copy()

        R90_MAT = camera_xy_rot_for_image_rot_90(ego_rotation_k)
        for frame_idx, c2w in ego_pose_c2w_by_frame.items():
            c2w_new = c2w.copy()
            c2w_new[:3, :3] = c2w[:3, :3] @ R90_MAT.T
            c2w_new[:3, 3] = c2w[:3, 3]
            ego_pose_c2w_by_frame[frame_idx] = c2w_new

    ego_rectified_radial_distortion_coeffs = np.zeros((6,), dtype=np.float32)
    ego_rectified_tangential_distortion_coeffs = np.zeros((2,), dtype=np.float32)
    ego_rectified_thin_prism_distortion_coeffs = np.zeros((4,), dtype=np.float32)

    gopro_calibs_path = take_root_meta / "trajectory" / "gopro_calibs.csv"

    gopro_intrinsics = load_gopro_intrinsics(str(gopro_calibs_path))

    exo_c2w_by_cam: dict[str, np.ndarray] = {}
    exo_intrinsics_K_by_cam: dict[str, np.ndarray] = {}
    exo_intrinsics_source_size_by_cam: dict[str, tuple[int, int]] = {}
    exo_distortion_by_cam: dict[str, np.ndarray] = {}
    for cam_id in exo_cam_ids:
        cam_obj = pose_data.get(cam_id, {})
        w2c = _extract_exo_w2c(cam_obj.get("camera_extrinsics"))
        intr = gopro_intrinsics.get(cam_id)
        K_raw, D_raw = gopro_intrinsics_to_KD(intr)
        if w2c is None or K_raw is None or D_raw is None:
            continue
        exo_c2w_by_cam[cam_id] = np.linalg.inv(w2c).astype(np.float32)
        exo_intrinsics_K_by_cam[cam_id] = np.asarray(K_raw, dtype=np.float32)
        exo_intrinsics_source_size_by_cam[cam_id] = (
            int(intr["image_width"]),
            int(intr["image_height"]),
        )
        exo_distortion_by_cam[cam_id] = np.asarray(D_raw, dtype=np.float32).reshape(-1)[
            :4
        ]

    exo_cam_ids = sorted(k for k in exo_cam_ids if k in exo_c2w_by_cam)
    if len(exo_cam_ids) == 0:
        raise RuntimeError(f"No valid exo intrinsics/extrinsics from {pose_json_path}")

    # Track original sizes to keep intrinsics scaling behavior identical.
    orig_sizes: dict[str, tuple[int, int] | None] = {}

    ego_orig = get_video_size(
        take_root_meta / "frame_aligned_videos" / f"{chosen_ego_stream}.mp4"
    )
    if ego_orig is not None and ego_intrinsics_K is not None:
        ego_intrinsics_K = scale_intrinsics(
            ego_intrinsics_K, ego_intrinsics_source_size_for_video, ego_orig
        )
    orig_sizes[chosen_ego_stream] = ego_orig

    for cam_id in exo_cam_ids:
        orig_sizes[cam_id] = exo_intrinsics_source_size_by_cam.get(cam_id)

    selected_streams = [chosen_ego_stream] + list(exo_cam_ids)
    torch_device = _resolve_torch_device(device)
    projection_device = torch_device if torch_device is not None else torch.device("cpu")

    caps: dict[str, cv2.VideoCapture] = {}
    current: dict[str, int] = {}
    frame_counts: dict[str, int] = {}
    exo_distorted_intrinsics_by_cam: dict[str, np.ndarray] = {}
    exo_distorted_input_size_by_cam: dict[str, tuple[int, int]] = {}
    exo_resize_size_by_cam: dict[str, tuple[int, int]] = {}
    original_exo_cap_name_by_cam: dict[str, str | None] = {}
    original_exo_undistort_maps: dict[
        str,
        tuple[
            np.ndarray | None,
            np.ndarray | None,
            torch.Tensor | None,
        ],
    ] = {}
    undistort_maps: dict[
        str,
        tuple[
            np.ndarray | None,
            np.ndarray | None,
            np.ndarray | None,
            torch.Tensor | None,
        ],
    ] = {}
    for stream_name in selected_streams:
        if stream_name == chosen_ego_stream:
            video_paths = ego_video_paths
        else:
            video_paths = exo_video_paths
        cap = cv2.VideoCapture(str(video_paths[stream_name]))
        if not cap.isOpened():
            raise RuntimeError(
                f"Failed to open video stream: {video_paths[stream_name]}"
            )
        caps[stream_name] = cap
        frame_counts[stream_name] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if stream_name == chosen_ego_stream:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if w <= 0 or h <= 0:
                raise RuntimeError(
                    f"Failed to get video frame size for stream: {video_paths[stream_name]}"
                )
            K = scale_intrinsics(
                ego_intrinsics_K,
                orig_sizes.get(chosen_ego_stream),
                (w, h),
            )
            ego_fx, ego_fy, ego_cx, ego_cy = ego_undistort_fxfycxcy
            map1, map2, rect_K, _ = build_aria_undistort_map(
                K,
                ego_distortion_coeffs,
                image_hw=(h, w),
                output_hw=ego_undistort_output_hw,
                undistorted_K=np.array([[ego_fx, 0.0, ego_cx], [0.0, ego_fy, ego_cy], [0.0, 0.0, 1.0]],dtype=np.float32,),
            )
            torch_grid = get_torch_remap_grid(
                map1, map2, (h, w), torch_device
            )
            undistort_maps[stream_name] = (map1, map2, rect_K, torch_grid)
        elif stream_name in exo_intrinsics_K_by_cam:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if w <= 0 or h <= 0:
                raise RuntimeError(
                    f"Failed to get video frame size for stream: {video_paths[stream_name]}"
                )
            if isinstance(exo_downscaled_height, int):
                target_h = int(exo_downscaled_height)
                target_w = max(1, int(round(w * target_h / h)))
                w, h = target_w, target_h
                exo_resize_size_by_cam[stream_name] = (w, h)
            K = scale_intrinsics(
                exo_intrinsics_K_by_cam[stream_name],
                exo_intrinsics_source_size_by_cam.get(stream_name),
                (w, h),
            )
            D = exo_distortion_by_cam[stream_name]
            map1, map2, rect_K = build_undistort_map(K, D, (w, h))
            torch_grid = get_torch_remap_grid(
                map1, map2, (h, w), torch_device
            )
            undistort_maps[stream_name] = (map1, map2, rect_K, torch_grid)
            exo_distorted_intrinsics_by_cam[stream_name] = K
            exo_distorted_input_size_by_cam[stream_name] = (w, h)

    if load_original_exo_frames:
        for cam_id in exo_cam_ids:
            original_video_path = original_exo_video_paths[cam_id]
            selected_video_path = exo_video_paths[cam_id]
            if original_video_path.resolve() == selected_video_path.resolve():
                original_cap_name = None
                cap = caps[cam_id]
            else:
                original_cap_name = f"__original_exo__{cam_id}"
                cap = cv2.VideoCapture(str(original_video_path))
                if not cap.isOpened():
                    raise RuntimeError(
                        "Failed to open original-resolution video stream: "
                        f"{original_video_path}"
                    )
                caps[original_cap_name] = cap
                frame_counts[original_cap_name] = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )
            original_exo_cap_name_by_cam[cam_id] = original_cap_name

            original_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            original_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if original_w <= 0 or original_h <= 0:
                raise RuntimeError(
                    "Failed to get original-resolution video frame size for "
                    f"stream: {original_video_path}"
                )
            original_K = scale_intrinsics(
                exo_intrinsics_K_by_cam[cam_id],
                exo_intrinsics_source_size_by_cam.get(cam_id),
                (original_w, original_h),
            )
            original_D = exo_distortion_by_cam[cam_id]
            original_map1, original_map2, _ = build_undistort_map(
                original_K,
                original_D,
                (original_w, original_h),
            )
            original_torch_grid = get_torch_remap_grid(
                original_map1,
                original_map2,
                (original_h, original_w),
                torch_device,
            )
            original_exo_undistort_maps[cam_id] = (
                original_map1,
                original_map2,
                original_torch_grid,
            )

    try:
        valid_counts = [v for v in frame_counts.values() if v > 0]
        if len(valid_counts) == 0:
            return
        max_end = min(valid_counts) - 1
        max_end = min(max_end, max(ego_pose_c2w_by_frame.keys()))

        start = 0 if start_frame is None else int(start_frame)
        end = max_end if end_frame is None else int(end_frame)
        end = min(end, max_end)
        if start < 0 or end < 0:
            raise ValueError(
                f"start/end frame must be non-negative, got {start}, {end}"
            )
        if start > end:
            return

        if sequential:
            for stream_name, cap in caps.items():
                if start > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
                current[stream_name] = start

        count = 0
        for local_idx in range(start, end + 1):
            ego_pose_c2w = ego_pose_c2w_by_frame.get(local_idx)
            if ego_pose_c2w is None:
                continue
            ego_frame = read_frame(
                chosen_ego_stream, local_idx, caps, current, sequential
            )
            if ego_frame is None:
                continue
            ego_map1, ego_map2, ego_rect_K, ego_torch_grid = undistort_maps[
                chosen_ego_stream
            ]
            ego_frame = _remap_frame_bgr(
                ego_frame,
                ego_map1,
                ego_map2,
                ego_torch_grid,
            )
            h, w = ego_frame.shape[:2]
            ego_intrinsics = _k_to_legacy_intrinsics_dict(
                ego_rect_K,
                orig_size=(w, h),
                model="pinhole",
            )
            ego_payload = {
                "frame_index": local_idx,
                "frame_number": local_idx,
                "frame_bgr": ego_frame,
                "T_world_cam": ego_pose_c2w,
                "intrinsics": ego_intrinsics,
                "radial_distortion_coeffs": ego_rectified_radial_distortion_coeffs,
                "tangential_distortion_coeffs": (
                    ego_rectified_tangential_distortion_coeffs
                ),
                "thin_prism_distortion_coeffs": (
                    ego_rectified_thin_prism_distortion_coeffs
                ),
                "orig_size": (w, h),
            }

            item = {"global_time": float(local_idx), "ego": ego_payload, "exo": {}}
            ego_camera_center_world = np.ascontiguousarray(
                ego_pose_c2w[:3, 3][None], dtype=np.float32
            )

            for cam_id in exo_cam_ids:
                frame_bgr = read_frame(cam_id, local_idx, caps, current, sequential)
                if frame_bgr is None:
                    continue

                original_frame_bgr = None
                if load_original_exo_frames:
                    original_cap_name = original_exo_cap_name_by_cam[cam_id]
                    if original_cap_name is None:
                        original_frame_bgr = frame_bgr
                    else:
                        original_frame_bgr = read_frame(
                            original_cap_name,
                            local_idx,
                            caps,
                            current,
                            sequential,
                        )
                    if original_frame_bgr is None:
                        continue
                    (
                        original_map1,
                        original_map2,
                        original_torch_grid,
                    ) = original_exo_undistort_maps[cam_id]
                    original_frame_bgr = _remap_frame_bgr(
                        original_frame_bgr,
                        original_map1,
                        original_map2,
                        original_torch_grid,
                    )

                resize_size = exo_resize_size_by_cam.get(cam_id)
                if resize_size is not None:
                    frame_h, frame_w = frame_bgr.shape[:2]
                    interpolation = (
                        cv2.INTER_AREA
                        if resize_size[0] <= frame_w and resize_size[1] <= frame_h
                        else cv2.INTER_LINEAR
                    )
                    frame_bgr = cv2.resize(
                        frame_bgr,
                        resize_size,
                        interpolation=interpolation,
                    )

                D = exo_distortion_by_cam.get(cam_id)
                map1, map2, rect_K, torch_grid = undistort_maps[cam_id]
                undistort_frame_bgr = _remap_frame_bgr(
                    frame_bgr,
                    map1,
                    map2,
                    torch_grid,
                )
                exo_h, exo_w = undistort_frame_bgr.shape[:2]
                ego_camera_uv, ego_camera_depth, ego_camera_visible = (
                    project_world_vertices_to_exo_image(
                        ego_camera_center_world,
                        exo_c2w_by_cam[cam_id],
                        rect_K,
                        image_hw=(exo_h, exo_w),
                        extrinsics="c2w",
                        return_valid=True,
                        device=projection_device,
                    )
                )
                ego_camera_uv[..., 0] = ego_camera_uv[..., 0] / exo_w
                ego_camera_uv[..., 1] = ego_camera_uv[..., 1] / exo_h
                item["exo"][cam_id] = {
                    "frame_index": local_idx,
                    "frame_number": local_idx,
                    "frame_bgr": undistort_frame_bgr,
                    "T_world_cam": exo_c2w_by_cam[cam_id],
                    "intrinsics": rect_K,
                    "distortion_coeffs": D,
                    "orig_size": orig_sizes.get(cam_id),
                    "ego_camera_center_world": ego_camera_center_world[0].copy(),
                    "ego_camera_normalized_uv": np.asarray(
                        ego_camera_uv[0], dtype=np.float32
                    ),
                    "video_path": str(
                        _drop_downscaled_path_segment(
                            exo_video_paths[cam_id].relative_to(Path(exo_video_root))
                        )
                    ),
                    "distorted_input_size": exo_distorted_input_size_by_cam.get(
                        cam_id
                    ),
                    "raw_intrinsics": exo_distorted_intrinsics_by_cam.get(cam_id),
                }
                if load_original_exo_frames:
                    item["exo"][cam_id]["original_frame_bgr"] = original_frame_bgr

            yield item
            count += 1
            if max_frames is not None and count >= max_frames:
                break
    finally:
        for cap in caps.values():
            cap.release()
