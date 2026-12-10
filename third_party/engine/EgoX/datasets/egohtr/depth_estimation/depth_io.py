"""Lossless FFV1 storage of bfloat16 exo depth, with explicit pixel-grid recovery."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import ml_dtypes
import numpy as np


CALIBRATION_FILENAMES = {
    "intrinsics": "pinhole_crop_intrinsics.txt",
    "native_intrinsics": "pinhole_crop_native_intrinsics.txt",
    "extrinsics": "pinhole_crop_extrinsics.txt",
}


def calibration_path(directory, kind):
    """Find depth calibration, allowing older exports with unprefixed filenames."""
    directory = Path(directory)
    path = directory / CALIBRATION_FILENAMES[kind]
    return path if path.is_file() else directory / f"{kind}.txt"


def check_ffmpeg(ffmpeg="ffmpeg"):
    executable = shutil.which(str(ffmpeg))
    if executable is None:
        raise FileNotFoundError(f"FFmpeg not found: {ffmpeg}; supply --ffmpeg PATH")
    result = subprocess.run([executable, "-hide_banner", "-h", "encoder=ffv1"],
                            capture_output=True, text=True, check=True)
    if "gray16le" not in result.stdout + result.stderr:
        raise RuntimeError(f"{executable} needs an FFV1 encoder with gray16le support")
    return executable


def nearest_indices(source_hw, output_hw):
    """Capture OpenCV's exact nearest mapping, including floating-point boundaries."""
    h, w = map(int, source_hw)
    H, W = map(int, output_hw)
    if min(h, w, H, W) < 1:
        raise ValueError("Image dimensions must be positive")
    rows = cv2.resize(np.arange(h, dtype=np.float32)[:, None], (1, H),
                      interpolation=cv2.INTER_NEAREST).ravel().astype(np.int32)
    cols = cv2.resize(np.arange(w, dtype=np.float32)[None, :], (W, 1),
                      interpolation=cv2.INTER_NEAREST).ravel().astype(np.int32)
    return rows, cols


def words_sha256(words):
    return hashlib.sha256(np.ascontiguousarray(words, dtype="<u2")).hexdigest()


def write_ffv1_words(path, words, fps, *, ffmpeg="ffmpeg", threads=4):
    """Encode uint16 bit patterns without numeric conversion, color transforms or resizing."""
    path = Path(path)
    if words.ndim != 3 or words.dtype.kind != "u" or words.dtype.itemsize != 2 or min(words.shape) < 1:
        raise ValueError("Expected nonempty uint16 [frames, height, width]")
    if not np.isfinite(fps) or fps <= 0 or threads < 1:
        raise ValueError("FPS and thread count must be positive")
    _, h, w = words.shape
    command = [str(ffmpeg), "-hide_banner", "-v", "error", "-y", "-f", "rawvideo",
               "-pix_fmt", "gray16le", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
               "-an", "-c:v", "ffv1", "-level", "3", "-coder", "2", "-context", "1",
               "-g", "1", "-slicecrc", "1", "-slices", "4", "-threads", str(threads),
               "-pix_fmt", "gray16le", str(path)]
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
        try:
            try:
                for frame in words:
                    proc.stdin.write(np.ascontiguousarray(frame, dtype="<u2").tobytes())
                proc.stdin.close()
            except BrokenPipeError:
                pass
            code = proc.wait()
            if code:
                errors.seek(0)
                raise RuntimeError(f"FFV1 encode failed ({code}): {errors.read().decode(errors='replace')}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if proc.stdin and not proc.stdin.closed:
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    pass


def read_ffv1_words(path, shape, *, ffmpeg="ffmpeg", threads=4):
    """Decode with exact frame-count/shape checks; reject decoder errors and extra frames."""
    if len(shape) != 3 or any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 1 for x in shape):
        raise ValueError("Invalid stored depth shape")
    words = np.empty(shape, dtype="<u2")
    frame_bytes = int(shape[1]) * int(shape[2]) * 2
    command = [str(ffmpeg), "-hide_banner", "-v", "error", "-xerror", "-err_detect", "explode",
               "-threads", str(threads), "-i", str(path), "-map", "0:v:0", "-an", "-vsync", "0",
               "-f", "rawvideo", "-pix_fmt", "gray16le", "pipe:1"]
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
        try:
            for i in range(shape[0]):
                payload = proc.stdout.read(frame_bytes)
                if len(payload) != frame_bytes:
                    raise ValueError(f"FFV1 depth is truncated or has wrong dimensions at frame {i}")
                words[i] = np.frombuffer(payload, dtype="<u2").reshape(shape[1:])
            if proc.stdout.read(1):
                raise ValueError("FFV1 depth has more data than its declared shape")
            code = proc.wait()
            if code:
                errors.seek(0)
                raise RuntimeError(f"FFV1 decode failed ({code}): {errors.read().decode(errors='replace')}")
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    return words


def save_ffv1_depth(path, depth, fps, output_hw, *, ffmpeg="ffmpeg", threads=4, allow_invalid_zero=False):
    """Round to bfloat16 once, save the native grid, then verify every decoded bit."""
    invalid = depth < 0 if allow_invalid_zero else depth <= 0
    if depth.ndim != 3 or not np.isfinite(depth).all() or np.any(invalid):
        raise ValueError("Expected finite positive exo depth [frames, height, width]")
    quantized = np.ascontiguousarray(depth, dtype=ml_dtypes.bfloat16)
    if (not np.isfinite(quantized.astype(np.float32)).all()
            or np.any((quantized == 0) & (depth > 0))):
        raise ValueError("Depth cannot be represented as finite positive bfloat16")
    words = quantized.view(np.uint16)
    write_ffv1_words(path, words, fps, ffmpeg=ffmpeg, threads=threads)
    decoded = read_ffv1_words(path, list(words.shape), ffmpeg=ffmpeg, threads=threads)
    if not np.array_equal(decoded, words):
        raise RuntimeError("FFV1 verification failed: decoded bfloat16 bits differ")
    rows, cols = nearest_indices(depth.shape[1:], output_hw)
    return {"format": "ffv1", "filename": Path(path).name, "dtype": "bfloat16",
            "shape": list(words.shape), "pixel_format": "gray16le", "byte_order": "little",
            "encoding": "bfloat16 bits reinterpreted as uint16", "ffv1_level": 3,
            "coder": 2, "context": 1, "slices": 4, "threads": threads,
            "round_trip_verified": True, "bits_sha256": words_sha256(words),
            "output_rows": rows.tolist(), "output_cols": cols.tolist()}


def load_depth(directory, *, native=False, ffmpeg="ffmpeg", view="exo_cam0"):
    """Return float32 meters on the grid of pinhole_crop_intrinsics.txt by default.

    For FFV1, native=True returns the stored inference grid, paired with
    pinhole_crop_native_intrinsics.txt. Legacy and explicit NPZ exports are also readable.
    view="exo_cam0_crop" returns cropped depth on its inference grid; pair it
    with crop_intrinsics.txt, crop_extrinsics.txt, and crop_boxes.json.
    """
    directory = Path(directory)
    meta = json.loads((directory / "metadata.json").read_text())
    if not meta.get("complete"):
        raise ValueError("Depth export is incomplete")
    if view == "exo_cam0_crop":
        if "cropped_exo" not in meta:
            raise ValueError("This export has no cropped exo depth")
        meta = meta["cropped_exo"]
    elif view != "exo_cam0":
        raise ValueError(f"Unknown depth view: {view}")
    storage = meta.get("depth_storage", {"format": "npz", "filename": "exo_depth.npz"})
    filename = storage["filename"]
    if Path(filename).name != filename:
        raise ValueError("Depth filename must be local to its clip directory")
    if storage["format"] == "npz":
        with np.load(directory / filename, allow_pickle=False) as data:
            depth = data["depth"].astype(np.float32, copy=False)
        if list(depth.shape) != meta["depth_shape"]:
            raise ValueError("NPZ dimensions disagree with metadata")
        if native and list(depth.shape[1:][::-1]) != meta["inference_image_size_wh"]:
            raise ValueError("This NPZ stores the output grid; use native=False")
        return depth
    if storage["format"] != "ffv1" or storage["dtype"] != "bfloat16" or storage["pixel_format"] != "gray16le":
        raise ValueError("Unsupported depth encoding")
    words = read_ffv1_words(directory / filename, storage["shape"], ffmpeg=ffmpeg)
    if words_sha256(words) != storage["bits_sha256"]:
        raise ValueError("Decoded depth checksum disagrees with metadata")
    depth = words.astype(np.uint16, copy=False).view(ml_dtypes.bfloat16).astype(np.float32)
    if native:
        return depth
    rows, cols = np.asarray(storage["output_rows"]), np.asarray(storage["output_cols"])
    if (rows.dtype.kind not in "iu" or cols.dtype.kind not in "iu" or rows.ndim != 1 or cols.ndim != 1
            or len(rows) != meta["depth_shape"][1] or len(cols) != meta["depth_shape"][2]
            or words.shape[0] != meta["depth_shape"][0]
            or np.any(rows < 0) or np.any(rows >= depth.shape[1])
            or np.any(cols < 0) or np.any(cols >= depth.shape[2])):
        raise ValueError("Invalid depth reconstruction map")
    return depth[:, rows[:, None], cols[None, :]]
