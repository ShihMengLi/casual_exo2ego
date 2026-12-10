"""Small video I/O helpers for colorization notebooks and scripts."""

from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch


def _to_numpy(value, dtype=None):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _as_uint8_rgb(value):
    rgb = _to_numpy(value)
    if rgb.dtype == np.uint8:
        return np.ascontiguousarray(rgb)
    rgb = np.nan_to_num(rgb.astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
    if rgb.max(initial=0.0) <= 1.0:
        rgb = rgb * 255.0
    return np.ascontiguousarray(rgb.clip(0.0, 255.0).round().astype(np.uint8))


def _write_rgb_video(path, frames_rgb, fps):
    frames_rgb = _as_uint8_rgb(frames_rgb)
    if frames_rgb.ndim != 4 or frames_rgb.shape[-1] != 3:
        raise ValueError(
            f"Expected frames_rgb shape (F, H, W, 3), got {frames_rgb.shape}"
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fps_rate = Fraction(str(float(fps))).limit_denominator(1000)
    height, width = frames_rgb.shape[1:3]
    pad_h = height % 2
    pad_w = width % 2
    if pad_h or pad_w:
        frames_rgb = np.pad(
            frames_rgb,
            ((0, 0), (0, pad_h), (0, pad_w), (0, 0)),
            mode="edge",
        )
        height, width = frames_rgb.shape[1:3]

    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps_rate)
        stream.width = int(width)
        stream.height = int(height)
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18"}
        for img in frames_rgb:
            frame = av.VideoFrame.from_ndarray(
                np.ascontiguousarray(img), format="rgb24"
            )
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
