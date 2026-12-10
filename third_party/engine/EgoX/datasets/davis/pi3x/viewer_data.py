"""Read-only, CPU-only access to DAVIS Pi3X reconstructions."""
from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np


def discover_clips(root):
    required = ("points.npy", "depth.npy", "confidence.npy", "cameras.npz")
    clips = {}
    for marker in sorted(Path(root).glob("*/complete.json")):
        if all((marker.parent / name).is_file() for name in required):
            clips[marker.parent.name] = marker.parent
    if not clips:
        raise ValueError(f"No completed Pi3X clips in {root}")
    return clips


def depth_edges(depth):
    edge = np.zeros(depth.shape, dtype=bool)
    for axis in (0, 1):
        a, b = [slice(None)] * 2, [slice(None)] * 2
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        jump = abs(depth[a] - depth[b]) > .03 * np.minimum(depth[a], depth[b])
        edge[a] |= jump
        edge[b] |= jump
    return edge


def load_ego_cameras(root, name, source_c2w, frame_indices):
    """Optional postprocessed eye cameras; reject a different scene or timeline."""
    folder = Path(root) / name
    if not (folder / "complete.json").is_file():
        return None
    with np.load(folder / "ego_cameras.npz", allow_pickle=False) as z:
        data = dict(z)
    n = len(frame_indices)
    p = len(data["track_ids"])
    if (data["ego_c2w"].shape != (p,n,4,4) or data["valid"].shape != (p,n)
            or not np.array_equal(data["frame_indices"],frame_indices)
            or data["source_c2w"].shape != source_c2w.shape
            or not np.allclose(data["source_c2w"],source_c2w,atol=1e-6)):
        raise ValueError("Ego cameras do not match this Pi3X reconstruction")
    valid = data["ego_c2w"][data["valid"]]
    if not np.isfinite(valid).all():
        raise ValueError("Non-finite valid ego camera poses")
    return data


class ClipData:
    def __init__(self, folder, input_root=None):
        self.folder = Path(folder)
        self.name = self.folder.name
        self.marker = json.loads((self.folder / "complete.json").read_text())
        original = Path(self.marker["source"])
        self.video = Path(input_root) / original.name if input_root else original
        self.points = np.load(self.folder / "points.npy", mmap_mode="r", allow_pickle=False)
        self.depth = np.load(self.folder / "depth.npy", mmap_mode="r", allow_pickle=False)
        self.confidence = np.load(self.folder / "confidence.npy", mmap_mode="r", allow_pickle=False)
        with np.load(self.folder / "cameras.npz", allow_pickle=False) as archive:
            self.c2w = archive["c2w"]
            self.K = archive["intrinsics"]
            self.fps = float(archive["fps"])
            self.frame_indices = archive["frame_indices"]
            self.timestamps = archive["timestamps"]
        self.n, self.h, self.w = self.depth.shape
        if (self.points.shape != (self.n, self.h, self.w, 3) or
                self.confidence.shape != self.depth.shape or self.c2w.shape != (self.n, 4, 4) or
                self.K.shape != (self.n, 3, 3) or not np.isfinite(self.c2w).all() or
                not np.isfinite(self.K).all() or self.fps <= 0 or
                not np.array_equal(self.frame_indices, np.arange(self.n))):
            raise ValueError(f"Invalid geometry or frame metadata in {self.folder}")
        self.rgb = self._decode_rgb()
        sampled_depth = self.depth[:, ::16, ::16].ravel()
        sampled_depth = sampled_depth[np.isfinite(sampled_depth) & (sampled_depth > 0)]
        if not len(sampled_depth):
            raise ValueError("No finite positive depths")
        self.depth_percentiles = np.percentile(sampled_depth, np.arange(101))
        self.scale = max(float(self.depth_percentiles[50]), .05)
        self._frames = OrderedDict()
        self._overview_key = None
        self._overview = None

    def _decode_rgb(self):
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is required to read source video colors")
        result = subprocess.run([
            ffmpeg, "-v", "error", "-threads", "1", "-i", str(self.video),
            "-filter_threads", "1", "-vf", f"scale={self.w}:{self.h}:flags=bilinear",
            "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            capture_output=True, check=True, timeout=120)
        expected = self.n * self.h * self.w * 3
        if len(result.stdout) != expected:
            raise ValueError(f"{self.video}: RGB byte count {len(result.stdout)} != expected {expected}")
        return np.frombuffer(result.stdout, np.uint8).reshape(self.n, self.h, self.w, 3)

    def _indices(self, frame, budget, confidence, far_percentile, hide_edges):
        depth = self.depth[frame]
        mask = ((self.confidence[frame] >= confidence) & np.isfinite(depth) & (depth > 0) &
                np.isfinite(self.points[frame]).all(axis=-1))
        if far_percentile < 100:
            mask &= depth <= self.depth_percentiles[int(far_percentile)]
        if hide_edges:
            mask &= ~depth_edges(depth)
        indices = np.flatnonzero(mask)
        if len(indices) > budget:
            # Stable samples prevent flicker when returning to the same frame.
            indices = np.random.default_rng(frame).choice(indices, budget, replace=False)
        return indices

    def frame_cloud(self, frame, budget, confidence, far_percentile, hide_edges):
        if not 0 <= frame < self.n:
            raise IndexError(frame)
        key = (frame, budget, confidence, far_percentile, hide_edges)
        if key not in self._frames:
            idx = self._indices(*key)
            self._frames[key] = (np.ascontiguousarray(self.points[frame].reshape(-1, 3)[idx]),
                                 np.ascontiguousarray(self.rgb[frame].reshape(-1, 3)[idx]))
            while len(self._frames) > 8:
                self._frames.popitem(last=False)
        self._frames.move_to_end(key)
        return self._frames[key]

    def overview_cloud(self, budget, confidence, far_percentile, hide_edges, through=None):
        key = (budget, confidence, far_percentile, hide_edges)
        if key != self._overview_key:
            xyz, rgb, frame_ids = [], [], []
            for frame in range(self.n):
                quota = budget // self.n + int(frame < budget % self.n)
                idx = self._indices(frame, quota, confidence, far_percentile, hide_edges)
                xyz.append(self.points[frame].reshape(-1, 3)[idx])
                rgb.append(self.rgb[frame].reshape(-1, 3)[idx])
                frame_ids.append(np.full(len(idx), frame, np.int32))
            self._overview = (np.concatenate(xyz), np.concatenate(rgb), np.concatenate(frame_ids))
            self._overview_key = key
        xyz, rgb, frames = self._overview
        if through is not None:
            end = np.searchsorted(frames, through, side="right")
            return xyz[:end], rgb[:end]
        return xyz, rgb

    def close(self):
        self._frames.clear()
        self._overview = None
        self.rgb = None
        for array in (self.points, self.depth, self.confidence):
            array._mmap.close()
