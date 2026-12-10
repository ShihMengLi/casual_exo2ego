"""Utilities for loading EgoExo take data and converting it to Pi3 feedforward inputs.

Extracted from notebooks/pi3x_egox.ipynb.
"""

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import projectaria_tools.core as aria_core
from scipy.spatial.transform import Rotation as R

# --- Pose and matrix helpers ---


def quat_to_rot(qx, qy, qz, qw):

    return R.from_quat([qx, qy, qz, qw]).as_matrix()


def pose_matrix(tx, ty, tz, qx, qy, qz, qw):

    R = quat_to_rot(qx, qy, qz, qw)

    return [
        [R[0][0], R[0][1], R[0][2], tx],
        [R[1][0], R[1][1], R[1][2], ty],
        [R[2][0], R[2][1], R[2][2], tz],
        [0.0, 0.0, 0.0, 1.0],
    ]


def matmul(a, b):

    return (np.array(a) @ np.array(b)).tolist()


# --- Calibration loaders ---


def load_gopro_intrinsics(path):

    intr = {}

    with open(path, "r", newline="") as f:

        reader = csv.DictReader(f)

        for r in reader:

            cam = r["cam_uid"]

            intr[cam] = {
                "image_width": int(r["image_width"]),
                "image_height": int(r["image_height"]),
                "model": r["intrinsics_type"],
                "params": [
                    float(r["intrinsics_0"]),
                    float(r["intrinsics_1"]),
                    float(r["intrinsics_2"]),
                    float(r["intrinsics_3"]),
                    float(r["intrinsics_4"]),
                    float(r["intrinsics_5"]),
                    float(r["intrinsics_6"]),
                    float(r["intrinsics_7"]),
                ],
            }

            # breakpoint()

    return intr


def load_aria_intrinsics(path):

    with open(path, "r") as f:

        line = f.readline()

    # Parse once; Aria online_calibration.jsonl does not include DeviceClassInfo.

    obj = json.loads(line)

    # Try to load full calibration via projectaria_tools when available.

    device_calib = None

    if isinstance(obj, dict) and "DeviceClassInfo" in obj:

        device_calib = aria_core.calibration.device_calibration_from_json_string(line)

    intr = {}

    if device_calib is not None:

        for label in device_calib.get_camera_labels():

            calib = device_calib.get_camera_calib(label)

            if calib is not None:

                intr[label] = calib

        if intr:

            return intr

    for cam in obj.get("CameraCalibrations", []):

        proj = cam["Projection"]

        intr[cam["Label"]] = {
            "model": proj["Name"],
            "params": proj["Params"],
        }

    return intr


def load_aria_intrinsics_from_vrs(vrs_path):

    if vrs_path is None:

        return None

    provider = aria_core.data_provider.create_vrs_data_provider(str(vrs_path))

    device_calib = provider.get_device_calibration()

    if device_calib is None:

        return None

    intr = {}

    for label in device_calib.get_camera_labels():

        calib = device_calib.get_camera_calib(label)

        if calib is not None:

            intr[label] = calib

    return intr if intr else None


def load_closed_loop_tracking(path):

    cols = [
        "tracking_timestamp_us",
        "tx_world_device",
        "ty_world_device",
        "tz_world_device",
        "qx_world_device",
        "qy_world_device",
        "qz_world_device",
        "qw_world_device",
    ]

    with open(path, "r") as f:

        header = f.readline().strip().split(",")

    idx = [header.index(c) for c in cols]

    dtype = [
        ("tracking_timestamp_us", "i8"),
        ("tx", "f8"),
        ("ty", "f8"),
        ("tz", "f8"),
        ("qx", "f8"),
        ("qy", "f8"),
        ("qz", "f8"),
        ("qw", "f8"),
    ]

    arr = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=idx, dtype=dtype)

    ts = arr["tracking_timestamp_us"]

    t = np.column_stack([arr["tx"], arr["ty"], arr["tz"]])

    quats = np.column_stack([arr["qx"], arr["qy"], arr["qz"], arr["qw"]])

    rot = R.from_quat(quats).as_matrix()

    mats = np.zeros((len(ts), 4, 4), dtype=np.float64)

    mats[:, :3, :3] = rot

    mats[:, :3, 3] = t

    mats[:, 3, 3] = 1.0

    return ts, mats


def load_gopro_calibs(path):

    cams = {}

    with open(path, "r", newline="") as f:

        reader = csv.DictReader(f)

        for r in reader:

            cam = r["cam_uid"]

            tx = float(r["tx_world_cam"])

            ty = float(r["ty_world_cam"])

            tz = float(r["tz_world_cam"])

            qx = float(r["qx_world_cam"])

            qy = float(r["qy_world_cam"])

            qz = float(r["qz_world_cam"])

            qw = float(r["qw_world_cam"])

            cams[cam] = pose_matrix(tx, ty, tz, qx, qy, qz, qw)

    return cams


def load_device_camera(path, label="camera-rgb"):

    with open(path, "r") as f:

        line = f.readline()

    obj = json.loads(line)

    for cam in obj["CameraCalibrations"]:

        if cam["Label"] == label:

            t = cam["T_Device_Camera"]["Translation"]

            # UnitQuaternion is [qw, [qx, qy, qz]]

            qw = cam["T_Device_Camera"]["UnitQuaternion"][0]

            qx, qy, qz = cam["T_Device_Camera"]["UnitQuaternion"][1]

            return pose_matrix(t[0], t[1], t[2], qx, qy, qz, qw)

    raise ValueError(f"camera label not found: {label}")


def guess_aria_vrs_path(take, take_root_meta, ego_stream):

    ego_cam_id = None

    for cam in take.get("capture", {}).get("cameras", []):

        if cam.get("is_ego") and str(cam.get("cam_id", "")).startswith("aria"):

            ego_cam_id = cam.get("cam_id")

            break

    if ego_cam_id is None and ego_stream:

        ego_cam_id = ego_stream.split("_")[0]

    if not ego_cam_id:

        return None

    candidate = take_root_meta / f"{ego_cam_id}.vrs"

    return candidate if candidate.exists() else None


# --- Take metadata helpers ---


def nearest_pose_array(ts_arr, mats, ts_us):

    i = int(np.searchsorted(ts_arr, ts_us))

    if i <= 0:

        return mats[0]

    if i >= len(ts_arr):

        return mats[-1]

    before = ts_arr[i - 1]

    after = ts_arr[i]

    return mats[i - 1] if (ts_us - before) <= (after - ts_us) else mats[i]


def load_take_meta(take_name, takes_path="/data/egoexo/takes.json"):

    with open(takes_path, "r") as f:

        takes = json.load(f)

    for t in takes:

        if t["take_name"] == take_name:

            return t

    raise ValueError(f"take not found: {take_name}")


def iter_timesync_rows(timesync_path, start_idx, end_idx):

    with open(timesync_path, "r", newline="") as f:

        reader = csv.DictReader(f)

        for i, r in enumerate(reader, start=1):

            if i < start_idx:

                continue

            if i > end_idx:

                break

            yield i, r


def get_frame_aligned_video_paths(
    take_root,
    downscaled_height=None,
    fallback_to_original=True,
):
    """Return requested frame-aligned videos, optionally falling back to originals."""

    original_base = take_root / "frame_aligned_videos"

    base = original_base

    if downscaled_height is not None:

        base = base / "downscaled" / str(downscaled_height)

        if fallback_to_original and not base.exists():

            base = original_base

    video_paths = {}

    if base.exists():

        for path in base.glob("*.mp4"):

            video_paths[path.stem] = path

    return video_paths


def get_video_size(path):

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():

        return None

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.release()

    if w <= 0 or h <= 0:

        return None

    return (w, h)


def scale_intrinsics(K, orig_size, new_size):

    if K is None or orig_size is None or new_size is None:

        return K

    orig_w, orig_h = orig_size

    new_w, new_h = new_size

    if orig_w <= 0 or orig_h <= 0:

        return K

    sx = new_w / orig_w

    sy = new_h / orig_h

    K_adj = K.astype(np.float32).copy()

    K_adj[0, 0] *= sx

    K_adj[0, 2] *= sx

    K_adj[1, 1] *= sy

    K_adj[1, 2] *= sy

    K_adj[0, 1] *= sx

    return K_adj


# --- Frame iterator (ego + exo) ---


def iter_take_frames_with_frames_and_intrinsics(
    take_name,
    ego_stream="aria01_214-1",
    ego_label="camera-rgb",
    ego_vrs_path=None,
    include_ego=True,
    start_frame=None,
    end_frame=None,
    max_frames=None,
    sequential=True,
    video_root=None,
    meta_root="/data/egoexo",
    downscaled_height=None,
):

    # Default to metadata root if a separate video root is not provided.

    if video_root is None:

        video_root = meta_root

    # Resolve take paths for metadata and frame-aligned videos.

    take = load_take_meta(take_name, takes_path=str(Path(meta_root) / "takes.json"))

    capture_root = Path(meta_root) / take["capture"]["root_dir"]

    take_root_meta = Path(meta_root) / take["root_dir"]

    take_root_video = Path(video_root) / take["root_dir"]

    # Take-local slice of capture timesync.

    timesync_path = capture_root / "timesync.csv"

    start_idx = take["timesync_start_idx"] + 1

    end_idx = take["timesync_end_idx"] - 1

    # Load calibration and trajectory files once.

    t0 = time.perf_counter()

    gopro_intrinsics = load_gopro_intrinsics(
        str(take_root_meta / "trajectory" / "gopro_calibs.csv")
    )

    gopro_poses = load_gopro_calibs(
        str(take_root_meta / "trajectory" / "gopro_calibs.csv")
    )

    ts_arr, world_device_mats = (None, None)

    T_device_cam = None

    if include_ego:

        ts_arr, world_device_mats = load_closed_loop_tracking(
            str(take_root_meta / "trajectory" / "closed_loop_trajectory.csv")
        )

        T_device_cam = load_device_camera(
            str(take_root_meta / "trajectory" / "online_calibration.jsonl"),
            label=ego_label,
        )

    if ego_vrs_path is not None:

        ego_vrs_path = Path(ego_vrs_path)

    else:

        ego_vrs_path = guess_aria_vrs_path(take, take_root_meta, ego_stream)

    aria_intrinsics = load_aria_intrinsics_from_vrs(ego_vrs_path)

    if not aria_intrinsics:

        aria_intrinsics = load_aria_intrinsics(
            str(take_root_meta / "trajectory" / "online_calibration.jsonl")
        )

    t1 = time.perf_counter()

    print(f"preload_all: {t1 - t0:.3f}s")

    ego_frame_key = f"{ego_stream}_frame_number"

    ego_ts_key = f"{ego_stream}_capture_timestamp_ns"

    # Map stream names to MP4 paths.

    video_paths = get_frame_aligned_video_paths(
        take_root_video,
        downscaled_height,
        fallback_to_original=False,
    )

    if include_ego and ego_stream not in video_paths:

        raise RuntimeError(f"Ego stream not found: {ego_stream} in {take_root_video}")

    # Track original sizes for intrinsics scaling.

    orig_sizes = {}

    if include_ego:

        ego_orig = get_video_size(
            take_root_meta / "frame_aligned_videos" / f"{ego_stream}.mp4"
        )

        if ego_orig is not None:

            orig_sizes[ego_stream] = ego_orig

    for name in video_paths:

        if name == ego_stream:

            continue

        if name in gopro_intrinsics:

            orig_sizes[name] = (
                int(gopro_intrinsics[name]["image_width"]),
                int(gopro_intrinsics[name]["image_height"]),
            )

        else:

            orig_sizes[name] = get_video_size(
                take_root_meta / "frame_aligned_videos" / f"{name}.mp4"
            )

    # Open video capture handles.

    caps = {}

    current = {}

    undistort_maps = {}

    # try:

    for name in video_paths:

        caps[name] = cv2.VideoCapture(str(video_paths[name]))

    # Read a frame index (sequential by default for speed).

    def read_frame(cap_name, frame_idx):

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

    count = 0

    # Iterate aligned rows and compose ego pose.

    for row_idx, row in iter_timesync_rows(timesync_path, start_idx, end_idx):

        if include_ego and row.get(ego_frame_key) in (None, ""):

            continue

        local_idx = row_idx - start_idx

        if start_frame is not None and local_idx < start_frame:

            continue

        if end_frame is not None and local_idx > end_frame:

            break

        ego_payload = None

        if include_ego:

            ego_frame = int(float(row[ego_frame_key]))

            ego_ts_ns = int(float(row[ego_ts_key]))

            ego_ts_us = int(round(ego_ts_ns / 1000.0))

            T_world_device = nearest_pose_array(ts_arr, world_device_mats, ego_ts_us)

            T_world_camera = matmul(T_world_device, T_device_cam)

            ego_payload = {
                "frame_index": local_idx,
                "frame_number": ego_frame,
                "frame_bgr": read_frame(ego_stream, local_idx),
                "T_world_cam": T_world_camera,
                "intrinsics": aria_intrinsics.get(ego_label),
                "orig_size": orig_sizes.get(ego_stream),
            }

        # Package per-frame data for ego and exo streams.

        item = {
            "global_time": float(row["global_time"]),
            "ego": ego_payload,
            "exo": {},
        }

        # Attach exo frames and undistort if calibration is available.

        for cam_id in sorted(video_paths):

            if cam_id.startswith("aria"):

                continue

            frame_key = f"{cam_id}_frame_number"

            if row.get(frame_key) in (None, ""):

                continue

            frame_number = int(float(row[frame_key]))

            frame_bgr = read_frame(cam_id, local_idx)

            intr = gopro_intrinsics.get(cam_id)

            rect_K = None

            if frame_bgr is not None and intr is not None:

                h, w = frame_bgr.shape[:2]

                map1, map2, new_K = undistort_maps.get(cam_id, (None, None, None))

                if map1 is None or map2 is None or new_K is None:

                    K, D = gopro_intrinsics_to_KD(intr)

                    K = scale_intrinsics(K, orig_sizes.get(cam_id), (w, h))

                    map1, map2, new_K = build_undistort_map(K, D, (w, h))

                    undistort_maps[cam_id] = (map1, map2, new_K)

                if map1 is not None and map2 is not None:

                    frame_bgr = cv2.remap(frame_bgr, map1, map2, cv2.INTER_LINEAR)

                    rect_K = new_K

            if gopro_poses.get(cam_id) is not None:

                item["exo"][cam_id] = {
                    "frame_index": local_idx,
                    "frame_number": frame_number,
                    "frame_bgr": frame_bgr,
                    "T_world_cam": gopro_poses.get(cam_id),
                    "intrinsics": intr,
                    "intrinsics_rectified": rect_K,
                    "orig_size": orig_sizes.get(cam_id),
                }

        if not include_ego and not item["exo"]:

            continue

        yield item

        count += 1

        if max_frames is not None and count >= max_frames:

            break

    # finally:

    for cap in caps.values():

        cap.release()


# --- Intrinsics and undistortion helpers ---


def gopro_intrinsics_to_K(intr):

    if intr is None:

        return None

    fx, fy, cx, cy = intr["params"][:4]

    return np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def gopro_intrinsics_to_KD(intr):

    if intr is None:

        return None, None

    fx, fy, cx, cy = intr["params"][:4]

    K = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    D = np.array(intr["params"][4:8], dtype=np.float32)

    return K, D


def build_undistort_map(K, D, dim, balance=0.0):

    if K is None or D is None:

        return None, None, None

    import cv2

    new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        K, D, dim, np.eye(3), balance=balance
    )

    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K, D, np.eye(3), new_K, dim, cv2.CV_16SC2
    )

    return map1, map2, new_K


def aria_intrinsics_to_K(intr):

    if intr is None:

        return None

    # Support projectaria_tools CameraCalibration objects.

    if hasattr(intr, "get_focal_lengths") and hasattr(intr, "get_principal_point"):

        focal = np.asarray(intr.get_focal_lengths(), dtype=np.float32).reshape(-1)

        pp = np.asarray(intr.get_principal_point(), dtype=np.float32).reshape(-1)

        fx, fy = float(focal[0]), float(focal[1])

        cx, cy = float(pp[0]), float(pp[1])

    else:

        params = intr["params"]

        fx, fy, cx, cy = params[:4]

    return np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def bgr_to_rgb(frame):

    return frame[..., ::-1].copy()


# def to_w2c(T_world_cam):

#     T = np.asarray(T_world_cam, dtype=np.float32)

#     return np.linalg.inv(T)


def to_w2c(T_world_cam):
    """

    Converts Camera-to-World (Aria Convention) to World-to-Camera (OpenCV Convention).

    1. Invert T_WC to get T_CW (still in Aria frame).

    2. Apply basis change to flip X and Y axes (Aria -> OpenCV).

    """

    T_WC = np.asarray(T_world_cam, dtype=np.float32)

    # 1. Invert to get World -> Camera (Aria Frame)

    T_CW_aria = np.linalg.inv(T_WC)

    # 2. Coordinate flip: Aria (X-Left, Y-Up) -> OpenCV (X-Right, Y-Down)

    # This matrix rotates 180 degrees around Z, flipping X and Y.

    # Matrix: diag(-1, -1, 1, 1)

    T_flip = np.array(
        [[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32
    )

    # # Final Extrinsics: T_flip * T_CW_aria

    # T_CW_cv = T_flip @ T_CW_aria

    return T_CW_aria  # T_CW_aria # T_CW_cv


# --- Conversion to Feedforward model inputs ---


def item_to_ff_inputs(item, include_ego=True, include_exo=True, return_distortion=False):

    images = []

    exts = []

    ixts = []

    dists = []

    def append_view(frame_bgr, T_world_cam, K, distortion=None):

        if frame_bgr is None or T_world_cam is None or K is None:

            return

        K = np.asarray(K, dtype=np.float32)

        if K.shape != (3, 3):

            return

        T = np.asarray(T_world_cam, dtype=np.float32)

        if T.shape != (4, 4):

            return

        images.append(bgr_to_rgb(frame_bgr))

        exts.append(to_w2c(T))

        ixts.append(K)

        if return_distortion:

            if distortion is None:

                dists.append(None)

            else:

                d = np.asarray(distortion, dtype=np.float32).reshape(-1)

                dists.append(d if d.size > 0 else None)

    ego = item.get("ego")

    if include_ego and ego and ego.get("frame_bgr") is not None:

        frame = ego["frame_bgr"]

        h, w = frame.shape[:2]

        ego_intr = ego.get("intrinsics")
        K = aria_intrinsics_to_K(ego_intr)

        K = scale_intrinsics(K, ego.get("orig_size"), (w, h))

        ego_distortion = None
        if isinstance(ego, dict):
            d_parts = []
            radial = ego.get("radial_distortion_coeffs")
            tangential = ego.get("tangential_distortion_coeffs")
            thin_prism = ego.get("thin_prism_distortion_coeffs")
            d_parts.append(np.asarray(radial, dtype=np.float32).reshape(-1))
            d_parts.append(np.asarray(tangential, dtype=np.float32).reshape(-1))
            d_parts.append(np.asarray(thin_prism, dtype=np.float32).reshape(-1))
            ego_distortion = np.concatenate(d_parts, axis=0).astype(np.float32)

        append_view(frame, ego.get("T_world_cam"), K, ego_distortion)

    if include_exo:

        for cam_id in sorted(item.get("exo", {})):

            cam = item["exo"][cam_id]

            frame = cam.get("frame_bgr")

            if frame is None:

                continue

            h, w = frame.shape[:2]

            intr = cam.get("intrinsics")
            K = np.asarray(intr, dtype=np.float32)
            exo_distortion = None
            append_view(frame, cam.get("T_world_cam"), K, exo_distortion)

    if not images:

        if return_distortion:

            return (
                [],
                np.zeros((0, 4, 4), dtype=np.float32),
                np.zeros((0, 3, 3), dtype=np.float32),
                [],
            )

        return (
            [],
            np.zeros((0, 4, 4), dtype=np.float32),
            np.zeros((0, 3, 3), dtype=np.float32),
        )

    if return_distortion:

        return images, np.stack(exts), np.stack(ixts), dists

    return images, np.stack(exts), np.stack(ixts)


def _resize_and_pad_view_with_intrinsics(image, intrinsics, target_hw):

    target_h, target_w = int(target_hw[0]), int(target_hw[1])

    if target_h <= 0 or target_w <= 0:

        raise ValueError(f"target size must be positive, got {(target_h, target_w)}")

    src_h, src_w = image.shape[:2]

    if src_h <= 0 or src_w <= 0:

        raise ValueError(f"invalid image size {(src_h, src_w)}")

    K = np.asarray(intrinsics, dtype=np.float32).copy()

    if K.shape != (3, 3):

        raise ValueError(f"intrinsics must be 3x3, got {K.shape}")

    if src_h == target_h and src_w == target_w:

        return image, K

    scale = min(float(target_w) / float(src_w), float(target_h) / float(src_h))

    resized_w = max(1, int(round(float(src_w) * scale)))

    resized_h = max(1, int(round(float(src_h) * scale)))

    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR

    resized = cv2.resize(image, (resized_w, resized_h), interpolation=interpolation)

    pad_x = int((target_w - resized_w) // 2)

    pad_y = int((target_h - resized_h) // 2)

    canvas = np.zeros((target_h, target_w, image.shape[2]), dtype=image.dtype)

    canvas[pad_y : pad_y + resized_h, pad_x : pad_x + resized_w] = resized

    K[0, 0] *= scale

    K[0, 1] *= scale

    K[0, 2] = (K[0, 2] * scale) + float(pad_x)

    K[1, 0] *= scale

    K[1, 1] *= scale

    K[1, 2] = (K[1, 2] * scale) + float(pad_y)

    return canvas, K


def _normalize_view_shapes(images, intrinsics, target_hw=None):

    if not images:

        return images, intrinsics, target_hw

    if target_hw is None:

        target_h = max(img.shape[0] for img in images)

        target_w = max(img.shape[1] for img in images)

        target_hw = (target_h, target_w)

    norm_images = []

    norm_intrinsics = []

    for image, K in zip(images, intrinsics):

        image_out, K_out = _resize_and_pad_view_with_intrinsics(image, K, target_hw)

        norm_images.append(image_out)

        norm_intrinsics.append(K_out)

    return norm_images, np.stack(norm_intrinsics), target_hw


def _resize_and_pad_normalized_uv(normalized_uv, src_hw, target_hw):
    uv = np.asarray(normalized_uv, dtype=np.float32).reshape(-1)
    if uv.size < 2:
        return np.full((2,), np.nan, dtype=np.float32)

    uv = uv[:2].astype(np.float32, copy=True)
    if not np.isfinite(uv).all():
        return uv

    src_h, src_w = int(src_hw[0]), int(src_hw[1])
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    if src_h <= 0 or src_w <= 0 or target_h <= 0 or target_w <= 0:
        return np.full((2,), np.nan, dtype=np.float32)
    if src_h == target_h and src_w == target_w:
        return uv

    scale = min(float(target_w) / float(src_w), float(target_h) / float(src_h))
    resized_w = max(1, int(round(float(src_w) * scale)))
    resized_h = max(1, int(round(float(src_h) * scale)))
    pad_x = int((target_w - resized_w) // 2)
    pad_y = int((target_h - resized_h) // 2)

    u = (float(uv[0]) * float(src_w) * scale + float(pad_x)) / float(target_w)
    v = (float(uv[1]) * float(src_h) * scale + float(pad_y)) / float(target_h)
    return np.asarray([u, v], dtype=np.float32)


def _normalize_view_shape_uvs(normalized_uvs, src_shapes, target_hw):
    return [
        _resize_and_pad_normalized_uv(uv, shape[:2], target_hw)
        for uv, shape in zip(normalized_uvs, src_shapes)
    ]


def frames_to_ff_input_views(
    frames,
    include_ego=True,
    drop_incomplete=True,
    normalize_view_shapes=False,
):
    """
    Stack per-frame views into arrays.

    Returns split exo/ego payloads:
        {
            "exo_images": (F, V, H, W, 3),
            "exo_original_images": (F, V, H_raw, W_raw, 3),
            "exo_extrinsics": (F, V, 4, 4),
            "exo_intrinsics": (F, V, 3, 3),
            "exo_video_paths": (V,),
            "exo_distorted_input_sizes": (F, V, 2),
            "exo_raw_intrinsics": (F, V, 3, 3),
            "exo_distortion_coeffs": (F, V, 4),
            "ego_camera_normalized_uv": (F, V, 2),
            "ego_images": (F, H, W, 3),
            "ego_extrinsics": (E, 4, 4),
            "ego_intrinsics": (E, 3, 3),
            "ego_distortion_coeffs": (E, D),
            "source_frame_numbers": (F,),
        }
    """

    images_stack = []
    original_images_stack = []
    exts_stack = []
    ixts_stack = []
    exo_video_paths_ref = None
    exo_distorted_input_sizes_stack = []
    exo_raw_ixts_stack = []
    exo_dists_stack = []
    ego_camera_normalized_uvs_stack = []
    n_views = None
    view_shape = None
    original_view_shape = None
    original_images_enabled = None
    dropped = 0

    ego_images_out = []
    ego_exts_out = []
    ego_ixts_out = []
    ego_dists_out = []
    source_frame_numbers = []

    def exo_metadata_for_item(item):
        video_paths = []
        distorted_input_sizes = []
        raw_ixts = []
        dists = []
        ego_camera_normalized_uvs = []
        original_images = []

        for cam_id in sorted(item.get("exo", {})):
            cam = item["exo"][cam_id]
            frame = cam.get("frame_bgr")
            T = np.asarray(cam.get("T_world_cam"), dtype=np.float32)
            intr = cam.get("intrinsics")
            if frame is None or intr is None or T.shape != (4, 4):
                continue

            original_frame = cam.get("original_frame_bgr")
            original_images.append(
                None if original_frame is None else bgr_to_rgb(original_frame)
            )

            raw_intr = cam.get("raw_intrinsics")
            if raw_intr is None:
                raw_K = np.full((3, 3), np.nan, dtype=np.float32)
            else:
                raw_K = np.asarray(raw_intr, dtype=np.float32)
                if raw_K.shape != (3, 3):
                    raw_K = np.full((3, 3), np.nan, dtype=np.float32)

            distorted_input_size = cam.get("distorted_input_size")
            if distorted_input_size is None:
                h, w = frame.shape[:2]
                size = np.asarray([w, h], dtype=np.int32)
            else:
                size = np.asarray(distorted_input_size, dtype=np.int32).reshape(-1)
                if size.size < 2:
                    size = np.asarray([-1, -1], dtype=np.int32)
                else:
                    size = size[:2]

            video_paths.append(str(cam.get("video_path", "")))
            distorted_input_sizes.append(size)
            raw_ixts.append(raw_K)
            dist = cam.get("distortion_coeffs")
            if dist is None:
                dist_arr = np.full((4,), np.nan, dtype=np.float32)
            else:
                dist_arr = np.asarray(dist, dtype=np.float32).reshape(-1)
                if dist_arr.size < 4:
                    dist_arr = np.full((4,), np.nan, dtype=np.float32)
                else:
                    dist_arr = dist_arr[:4]
            dists.append(dist_arr)

            uv = cam.get("ego_camera_normalized_uv")
            if uv is None:
                uv_arr = np.full((2,), np.nan, dtype=np.float32)
            else:
                uv_arr = np.asarray(uv, dtype=np.float32).reshape(-1)
                if uv_arr.size < 2:
                    uv_arr = np.full((2,), np.nan, dtype=np.float32)
                else:
                    uv_arr = uv_arr[:2]
            ego_camera_normalized_uvs.append(uv_arr.astype(np.float32, copy=False))

        return (
            video_paths,
            distorted_input_sizes,
            raw_ixts,
            dists,
            ego_camera_normalized_uvs,
            original_images,
        )

    for idx, item in enumerate(frames):
        if include_ego:
            ego_images, ego_exts, ego_ixts, ego_dists = item_to_ff_inputs(
                item,
                include_ego=True,
                include_exo=False,
                return_distortion=True,
            )
        else:
            ego_images = []
            ego_exts = np.zeros((0, 4, 4), dtype=np.float32)
            ego_ixts = np.zeros((0, 3, 3), dtype=np.float32)
            ego_dists = []

        images, exts, ixts = item_to_ff_inputs(
            item,
            include_ego=False,
            include_exo=True,
        )
        (
            exo_video_paths,
            exo_distorted_input_sizes,
            exo_raw_ixts,
            exo_dists,
            ego_camera_normalized_uvs,
            original_images,
        ) = exo_metadata_for_item(item)

        if not images:
            if drop_incomplete:
                dropped += 1
                continue
            raise RuntimeError(f"frame {idx} has no images")

        view_shapes = [img.shape for img in images]

        if len(set(view_shapes)) != 1:
            if normalize_view_shapes:
                src_view_shapes = view_shapes
                images, ixts, target_hw = _normalize_view_shapes(images, ixts)
                ego_camera_normalized_uvs = _normalize_view_shape_uvs(
                    ego_camera_normalized_uvs, src_view_shapes, target_hw
                )
                view_shapes = [img.shape for img in images]
            else:
                if drop_incomplete:
                    dropped += 1
                    continue
                raise RuntimeError(f"frame {idx} has mixed view sizes: {view_shapes}")

        if n_views is None:
            n_views = len(images)
            view_shape = view_shapes[0]

        if len(images) != n_views:
            if drop_incomplete:
                dropped += 1
                continue
            raise RuntimeError(f"frame {idx} has {len(images)} views, expected {n_views}")

        if view_shapes[0] != view_shape:
            if normalize_view_shapes:
                src_view_shapes = view_shapes
                images, ixts, target_hw = _normalize_view_shapes(images, ixts, target_hw=view_shape[:2])
                ego_camera_normalized_uvs = _normalize_view_shape_uvs(
                    ego_camera_normalized_uvs, src_view_shapes, target_hw
                )
                view_shapes = [img.shape for img in images]
            else:
                if drop_incomplete:
                    dropped += 1
                    continue
                raise RuntimeError(
                    f"frame {idx} view size {view_shapes[0]} does not match {view_shape}"
                )

        if view_shapes[0] != view_shape:
            if drop_incomplete:
                dropped += 1
                continue
            raise RuntimeError(
                f"frame {idx} normalized size {view_shapes[0]} does not match {view_shape}"
            )

        if len(exo_video_paths) != len(images):
            if drop_incomplete:
                dropped += 1
                continue
            raise RuntimeError(
                f"frame {idx} has {len(exo_video_paths)} exo metadata entries, "
                f"expected {len(images)}"
            )
        if len(ego_camera_normalized_uvs) != len(images):
            if drop_incomplete:
                dropped += 1
                continue
            raise RuntimeError(
                f"frame {idx} has {len(ego_camera_normalized_uvs)} ego-camera uv entries, "
                f"expected {len(images)}"
            )

        original_presence = [image is not None for image in original_images]
        if any(original_presence) and not all(original_presence):
            if drop_incomplete:
                dropped += 1
                continue
            raise RuntimeError(
                f"frame {idx} has original exo images for only some views"
            )
        item_has_original_images = bool(original_images) and all(original_presence)
        if original_images_enabled is None:
            original_images_enabled = item_has_original_images
        elif item_has_original_images != original_images_enabled:
            if drop_incomplete:
                dropped += 1
                continue
            raise RuntimeError(
                f"frame {idx} original exo image availability does not match "
                "the first kept frame"
            )

        original_images_arr = None
        if item_has_original_images:
            original_view_shapes = [image.shape for image in original_images]
            if len(set(original_view_shapes)) != 1:
                if drop_incomplete:
                    dropped += 1
                    continue
                raise RuntimeError(
                    f"frame {idx} has mixed original exo image sizes: "
                    f"{original_view_shapes}"
                )
            if original_view_shape is None:
                original_view_shape = original_view_shapes[0]
            elif original_view_shapes[0] != original_view_shape:
                if drop_incomplete:
                    dropped += 1
                    continue
                raise RuntimeError(
                    f"frame {idx} original exo image size "
                    f"{original_view_shapes[0]} does not match "
                    f"{original_view_shape}"
                )
            original_images_arr = np.stack(original_images, axis=0)

        images_stack.append(np.stack(images, axis=0))
        if original_images_arr is not None:
            original_images_stack.append(original_images_arr)
        exts_stack.append(exts)
        ixts_stack.append(ixts)
        exo_video_paths_arr = np.asarray(exo_video_paths, dtype=object)
        if exo_video_paths_ref is None:
            exo_video_paths_ref = exo_video_paths_arr
        elif not np.array_equal(exo_video_paths_ref, exo_video_paths_arr):
            if drop_incomplete:
                dropped += 1
                images_stack.pop()
                if original_images_arr is not None:
                    original_images_stack.pop()
                exts_stack.pop()
                ixts_stack.pop()
                continue
            raise RuntimeError(
                f"frame {idx} exo video paths do not match the first kept frame"
            )
        exo_distorted_input_sizes_stack.append(
            np.stack(exo_distorted_input_sizes, axis=0).astype(np.int32)
        )
        exo_raw_ixts_stack.append(np.stack(exo_raw_ixts, axis=0).astype(np.float32))
        exo_dists_stack.append(np.stack(exo_dists, axis=0).astype(np.float32))
        ego_camera_normalized_uvs_stack.append(
            np.stack(ego_camera_normalized_uvs, axis=0).astype(np.float32)
        )
        source_frame_numbers.append(int(float(item.get("global_time", idx))))

        if include_ego and len(ego_images) > 0:
            ego_images_out.append(ego_images[0])
            ego_exts_out.append(np.asarray(ego_exts[0], dtype=np.float32))
            ego_ixts_out.append(np.asarray(ego_ixts[0], dtype=np.float32))
            if len(ego_dists) > 0 and ego_dists[0] is not None:
                ego_dists_out.append(np.asarray(ego_dists[0], dtype=np.float32).reshape(-1))
            else:
                ego_dists_out.append(np.zeros((0,), dtype=np.float32))

    if dropped:
        print(f"frames_to_da3_views: dropped {dropped} frame(s)")

    if not images_stack:
        if not drop_incomplete:
            raise RuntimeError("no frames left after filtering")
        images_out = np.zeros((0, 0, 0, 0, 3), dtype=np.uint8)
        original_images_out = np.zeros((0, 0, 0, 0, 3), dtype=np.uint8)
        exts_out = np.zeros((0, 0, 4, 4), dtype=np.float32)
        ixts_out = np.zeros((0, 0, 3, 3), dtype=np.float32)
        exo_video_paths_out = np.zeros((0,), dtype=object)
        exo_distorted_input_sizes_out = np.zeros((0, 0, 2), dtype=np.int32)
        exo_raw_ixts_out = np.zeros((0, 0, 3, 3), dtype=np.float32)
        exo_dists_out = np.zeros((0, 0, 4), dtype=np.float32)
        ego_camera_normalized_uvs_out = np.zeros((0, 0, 2), dtype=np.float32)
        source_frame_numbers_arr = np.zeros((0,), dtype=np.int64)
    else:
        images_out = np.stack(images_stack, axis=0)
        if original_images_stack:
            original_images_out = np.stack(original_images_stack, axis=0)
        else:
            original_images_out = np.zeros((0, 0, 0, 0, 3), dtype=np.uint8)
        exts_out = np.stack(exts_stack, axis=0)
        ixts_out = np.stack(ixts_stack, axis=0)
        exo_video_paths_out = np.asarray(exo_video_paths_ref, dtype=object)
        exo_distorted_input_sizes_out = np.stack(
            exo_distorted_input_sizes_stack, axis=0
        )
        exo_raw_ixts_out = np.stack(exo_raw_ixts_stack, axis=0)
        exo_dists_out = np.stack(exo_dists_stack, axis=0)
        ego_camera_normalized_uvs_out = np.stack(ego_camera_normalized_uvs_stack, axis=0)
        source_frame_numbers_arr = np.asarray(source_frame_numbers, dtype=np.int64)

    if len(ego_exts_out) > 0:
        ego_images_out = np.stack(ego_images_out, axis=0)
        ego_exts_arr = np.stack(ego_exts_out, axis=0)
        ego_ixts_arr = np.stack(ego_ixts_out, axis=0)
    else:
        ego_images_out = np.zeros((0, 0, 0, 3), dtype=np.uint8)
        ego_exts_arr = np.zeros((0, 4, 4), dtype=np.float32)
        ego_ixts_arr = np.zeros((0, 3, 3), dtype=np.float32)
    if len(ego_dists_out) > 0:
        dist_dim = int(ego_dists_out[0].shape[0])
        if any(int(d.shape[0]) != dist_dim for d in ego_dists_out):
            print("[WARN] ego distortion vector size mismatch across frames; returning empty.")
            ego_dists_arr = np.zeros((0, 0), dtype=np.float32)
        else:
            ego_dists_arr = np.stack(ego_dists_out, axis=0)
    else:
        ego_dists_arr = np.zeros((0, 0), dtype=np.float32)

    return {
        "exo_images": images_out,
        "exo_original_images": original_images_out,
        "exo_extrinsics": exts_out,
        "exo_intrinsics": ixts_out,
        "exo_video_paths": exo_video_paths_out,
        "exo_distorted_input_sizes": exo_distorted_input_sizes_out,
        "exo_raw_intrinsics": exo_raw_ixts_out,
        "exo_distortion_coeffs": exo_dists_out,
        "ego_camera_normalized_uv": ego_camera_normalized_uvs_out,
        "ego_images": ego_images_out,
        "ego_extrinsics": ego_exts_arr,
        "ego_intrinsics": ego_ixts_arr,
        "ego_distortion_coeffs": ego_dists_arr,
        "source_frame_numbers": source_frame_numbers_arr,
    }
