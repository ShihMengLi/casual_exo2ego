"""File formats and geometry shared by the demo reconstruction stages."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
STAGES = ("pi3", "body", "contacts", "optimize", "smplx", "preview")
OUTPUTS = {
    "pi3": ("pi3.npz",),
    "body": ("body.npz", "masks.npz", "person.json"),
    "contacts": ("smpl_contacts.npz",),
    "optimize": ("scene.pkl", "scene.npz", "optimization.json"),
    "smplx": ("smplx_world.npz",),
    "preview": ("overlay.mp4", "overlay.jpg"),
}
OPTIONS = {
    "pi3": ("model_id", "cache_dir", "pixel_limit", "head_chunk_size"),
    "body": ("sam_checkpoint_root", "body_model_root", "body_batch_size", "person_score", "min_person_area"),
    "contacts": ("deco_checkpoint", "body_model_root", "smpl_fit_iters"),
    "optimize": ("mast3r_model_id", "cache_dir", "opt_interval", "coarse_iters", "fine_iters"),
    "smplx": ("body_model_root", "transfer_root", "transfer_batch_size", "transfer_iters", "lbfgs_iters"),
    "preview": ("preview_long_side", "ffmpeg"),
}


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    tmp.replace(path)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for key, value in arrays.items():
        a = np.asarray(value)
        if a.dtype.kind == "O":
            raise TypeError(f"Object arrays are not permitted in {path}: {key}")
        if a.dtype.kind in "fc" and not np.isfinite(a).all():
            raise ValueError(f"Non-finite values in {path}: {key}")
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def decode_video(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if len(frames) < 2 or not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Need at least two decoded frames and valid FPS: {path}")
    return np.stack(frames), fps


def check_frames(data, frames):
    if not np.array_equal(data["frame_indices"], np.arange(len(frames))):
        raise ValueError("Saved frame indices do not match the complete input video")
    if tuple(data["image_hw"]) != frames.shape[1:3]:
        raise ValueError("Saved calibration and decoded video dimensions differ")


def main_person_box(boxes, scores, image_hw, min_area_fraction):
    """Main person = largest qualifying box in the first frame with detections."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores).reshape(-1)
    if len(boxes) != len(scores):
        raise ValueError("Detection box/score length mismatch")
    h, w = image_hw
    boxes = np.clip(boxes, [0, 0, 0, 0], [w, h, w, h])
    areas = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0), axis=1)
    valid = np.flatnonzero((areas >= h * w * min_area_fraction) & np.isfinite(scores))
    if not len(valid):
        return None
    index = max(valid, key=lambda i: (areas[i], scores[i], -i))
    return boxes[index], float(scores[index])


def mask_boxes(masks):
    boxes = np.zeros((len(masks), 4), dtype=np.float32)
    valid = np.zeros(len(masks), dtype=bool)
    for i, mask in enumerate(masks):
        ys, xs = np.nonzero(mask)
        if len(xs):
            boxes[i] = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
            valid[i] = True
    return boxes, valid


def scene_alignment(raw_c2w, selected_indices, optimized_c2w, depth_scale):
    """Recover shared scale and rigid gauge without losing unsampled camera motion."""
    raw_c2w = np.asarray(raw_c2w, dtype=np.float64)
    target = np.asarray(optimized_c2w, dtype=np.float64)
    source = raw_c2w[np.asarray(selected_indices)]
    distances = np.linalg.norm(source[:, None, :3, 3] - source[None, :, :3, 3], axis=-1)
    target_distances = np.linalg.norm(target[:, None, :3, 3] - target[None, :, :3, 3], axis=-1)
    valid = np.triu(distances > 1e-6, k=1)
    scale = float(np.median(target_distances[valid] / distances[valid])) if valid.any() else float(depth_scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid optimized scene scale: {scale}")
    scaled = raw_c2w.copy()
    scaled[:, :3, 3] *= scale
    transform = target[0] @ np.linalg.inv(scaled[selected_indices[0]])
    aligned = transform @ scaled
    if not np.allclose(aligned[selected_indices], target, atol=2e-3, rtol=2e-3):
        raise ValueError("JOSH poses no longer follow a shared-scale Pi3X trajectory")
    if not np.isclose(scale, depth_scale, atol=2e-3, rtol=0.02):
        raise ValueError(f"Camera scale {scale:g} disagrees with depth scale {depth_scale:g}")
    return scale, aligned.astype(np.float32)


def body_models_from_npz(data):
    """Recreate the existing conversion helper's schema using numeric NPZ data."""
    params = {key[6:]: value for key, value in data.items() if key.startswith("param_")}
    obj = {"parameters": params, "empty_ids": np.flatnonzero(~data["observed"])}
    if "vertices" in data:
        obj["vertices"] = data["vertices"]
    return {"smplx": {"faces": data["faces"], "objects": {int(data["track_id"]): obj}}}


def fingerprint(args, video, stage, predecessor):
    stat = video.stat()
    relevant = {key: str(getattr(args, key)) for key in OPTIONS[stage]}
    # Version the local implementation too: never silently reuse results from edited code.
    code = hashlib.sha256()
    for name in ("common.py", "stages.py", "run.py"):
        code.update(Path(__file__).with_name(name).read_bytes())
    payload = {"schema": 1, "video": str(video.resolve()), "size": stat.st_size,
               "mtime_ns": stat.st_mtime_ns, "stage": stage, "options": relevant,
               "predecessor": predecessor, "code": code.hexdigest()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
