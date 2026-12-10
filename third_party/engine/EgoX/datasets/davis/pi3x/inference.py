"""RGB-only Pi3X inference and numeric/colored-cloud exports."""
import gc
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from pi3.utils.geometry import recover_intrinsic_from_rays_d
from pi3.utils.image_utils import _choose_resize_hw_from_pixel_limit


class Resources:
    def __init__(self, args):
        self.args = args
        self.model = None

    def initialize(self):
        if self.model is None:
            from pi3.models.pi3x import Pi3X
            start = time.monotonic()
            torch.set_num_threads(2)
            torch.manual_seed(0)
            cv2.setNumThreads(1)
            print(f"Loading {self.args.checkpoint} on {self.args.device}", flush=True)
            self.model = Pi3X.from_pretrained(str(self.args.checkpoint), local_files_only=True)
            self.model = self.model.to(self.args.device).eval()
            print(f"Model ready in {time.monotonic() - start:.1f}s", flush=True)

    def release_temporaries(self):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def decode(video, hw, expected_frames):
    capture = cv2.VideoCapture(str(video))
    images = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame = cv2.resize(frame, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR)
            images.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if len(images) != expected_frames:
        raise ValueError(f"Decoded {len(images)} frames; expected {expected_frames}: {video}")
    return np.stack(images)


def save_array(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
    tmp.replace(path)


def infer(args, video, folder, resources, source):
    resources.initialize()
    start = time.monotonic()
    hw = _choose_resize_hw_from_pixel_limit(source["height"], source["width"], args.pixel_limit, 14)
    rgb = decode(video, hw, source["num_frames"])
    images = torch.from_numpy(rgb).permute(0, 3, 1, 2).unsqueeze(0).to(args.device, dtype=torch.float32) / 255
    torch.cuda.reset_peak_memory_stats(args.device)
    print(f"Joint inference: {len(rgb)} frames at {hw[1]}x{hw[0]}", flush=True)
    tick = time.monotonic()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred = resources.model(imgs=images, with_prior=False, head_chunk_size=args.head_chunk_size)
    torch.cuda.synchronize(args.device)
    inference_seconds = time.monotonic() - tick
    peak_gib = torch.cuda.max_memory_allocated(args.device) / 2**30
    print(f"Inference finished: {inference_seconds:.1f}s, peak {peak_gib:.1f} GiB", flush=True)
    with torch.inference_mode():
        K = recover_intrinsic_from_rays_d(pred["rays"][0].float(), force_center_principal_point=True).cpu().numpy()
    native_K = K.copy()
    # OpenCV resize uses pixel-center mapping: u_native=(u_inference+0.5)*scale-0.5.
    for axis, scale in enumerate((source["width"] / hw[1], source["height"] / hw[0])):
        native_K[:, axis, :] *= scale
        native_K[:, axis, 2] += 0.5 * (scale - 1)
    for name, tensor in (("depth", pred["local_points"][0, ..., 2]),
                         ("confidence", pred["conf"][0, ..., 0].sigmoid()),
                         ("points", pred["points"][0])):
        array = tensor.float().cpu().numpy()
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite Pi3X {name}")
        save_array(folder / f"{name}.npy", array)
    cameras = dict(c2w=pred["camera_poses"][0].float().cpu().numpy(),
                   intrinsics=K, intrinsics_native=native_K,
                   frame_indices=np.arange(len(rgb), dtype=np.int32),
                   timestamps=np.arange(len(rgb), dtype=np.float64) / source["fps"],
                   fps=np.float64(source["fps"]),
                   inference_hw=np.array(hw), native_hw=np.array([source["height"], source["width"]]),
                   metric_scale=pred["metric"].float().cpu().numpy(),
                   coordinate_system=np.array("OpenCV: x right, y down, z forward; c2w camera-to-world"))
    with (folder / "cameras.npz.tmp").open("wb") as stream:
        np.savez_compressed(stream, **cameras)
    (folder / "cameras.npz.tmp").replace(folder / "cameras.npz")
    return dict(inference_hw=list(hw), inference_seconds=round(inference_seconds, 3),
                inference_and_save_seconds=round(time.monotonic() - start, 3), peak_gpu_gib=peak_gib,
                torch_version=torch.__version__, gpu=torch.cuda.get_device_name(args.device),
                metric_scale=float(cameras["metric_scale"].item()),
                geometry="Per-video world frame, model-estimated metric scale; no external calibration or Body4D alignment",
                intrinsics_description="Per-frame centered pinhole fit to predicted rays, approximate; points.npy preserves exact predicted geometry",
                rgb_resize="OpenCV INTER_LINEAR, all source frames, no crop")


PLY_DTYPE = np.dtype([(k, "<f4") for k in ("x", "y", "z")] +
                     [(k, "u1") for k in ("red", "green", "blue")] +
                     [("frame_index", "<i4"), ("confidence", "<f4")])


def cloud_mask(depth, confidence, threshold):
    # Suppress depth discontinuities on both sides, with a 3% relative jump threshold.
    edge = np.zeros(depth.shape, dtype=bool)
    for axis in (0, 1):
        a, b = [slice(None)] * 2, [slice(None)] * 2
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        jump = abs(depth[a] - depth[b]) > 0.03 * np.minimum(depth[a], depth[b])
        edge[a] |= jump
        edge[b] |= jump
    return np.isfinite(depth) & (depth > 0) & (confidence >= threshold) & ~edge


def export(args, video, folder):
    depth = np.load(folder / "depth.npy", mmap_mode="r")
    confidence = np.load(folder / "confidence.npy", mmap_mode="r")
    points = np.load(folder / "points.npy", mmap_mode="r")
    rgb = decode(video, depth.shape[1:], len(depth))
    rng = np.random.default_rng(0)
    rows = []
    budget = args.max_cloud_points // len(depth)
    for index in range(len(depth)):
        valid = np.flatnonzero(cloud_mask(depth[index], confidence[index], args.confidence_threshold))
        count = min(len(valid), budget + int(index < args.max_cloud_points % len(depth)))
        chosen = rng.choice(valid, count, replace=False)
        row = np.empty(count, dtype=PLY_DTYPE)
        xyz = points[index].reshape(-1, 3)[chosen]
        colors = rgb[index].reshape(-1, 3)[chosen]
        for axis, key in enumerate(("x", "y", "z")):
            row[key] = xyz[:, axis]
        for axis, key in enumerate(("red", "green", "blue")):
            row[key] = colors[:, axis]
        row["frame_index"] = index
        row["confidence"] = confidence[index].ravel()[chosen]
        rows.append(row)
    vertices = np.concatenate(rows)
    if not len(vertices):
        raise ValueError("No valid scene points at the requested confidence threshold")
    header = ("ply\nformat binary_little_endian 1.0\n"
              "comment Accumulated across time; frame_index identifies the source frame\n"
              f"element vertex {len(vertices)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              "property int frame_index\nproperty float confidence\nend_header\n")
    with (folder / "scene.ply.tmp").open("wb") as stream:
        stream.write(header.encode())
        vertices.tofile(stream)
    (folder / "scene.ply.tmp").replace(folder / "scene.ply")
    # Four RGB/depth pairs for quick visual inspection, one shared depth color range.
    indices = np.linspace(0, len(depth) - 1, 4, dtype=int)
    lo, hi = np.percentile(depth[indices], [2, 98])
    panels = []
    for index in indices:
        normalized = np.clip((depth[index] - lo) / max(hi - lo, 1e-6), 0, 1)
        colored = cv2.applyColorMap(np.uint8(normalized * 255), cv2.COLORMAP_TURBO)
        panel = np.hstack((cv2.cvtColor(rgb[index], cv2.COLOR_RGB2BGR), colored))
        cv2.putText(panel, f"frame {index} | depth {lo:.2f}..{hi:.2f} (near blue, far red)",
                    (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        panels.append(panel)
    if not cv2.imwrite(str(folder / "depth_preview.jpg"), np.vstack(panels)):
        raise RuntimeError("Failed to write depth preview")


def verify(folder, source):
    depth = np.load(folder / "depth.npy", mmap_mode="r")
    conf = np.load(folder / "confidence.npy", mmap_mode="r")
    points = np.load(folder / "points.npy", mmap_mode="r")
    n, h, w = depth.shape
    if n != source["num_frames"] or conf.shape != depth.shape or points.shape != (*depth.shape, 3):
        raise ValueError("Export frame counts or array shapes do not match")
    for name, data in (("depth", depth), ("confidence", conf), ("points", points)):
        if data.dtype != np.float32 or any(not np.isfinite(frame).all() for frame in data):
            raise ValueError(f"Invalid {name} values/dtype")
    if depth.min() <= 0 or conf.min() < 0 or conf.max() > 1:
        raise ValueError("Depth must be positive and confidence must be in [0,1]")
    with np.load(folder / "cameras.npz", allow_pickle=False) as cams:
        poses = cams["c2w"]
        if poses.shape != (n, 4, 4) or not np.isfinite(poses).all():
            raise ValueError("Invalid camera poses")
        if not np.array_equal(cams["frame_indices"], np.arange(n)):
            raise ValueError("Frame indices changed")
        if abs(float(cams["fps"]) - source["fps"]) > 1e-5:
            raise ValueError("Frame rate changed")
        if not np.allclose(cams["timestamps"], np.arange(n) / source["fps"]):
            raise ValueError("Incorrect timestamps")
        if not np.array_equal(cams["inference_hw"], [h, w]):
            raise ValueError("Camera/image dimensions differ")
        for key in ("intrinsics", "intrinsics_native"):
            K = cams[key]
            if K.shape != (n, 3, 3) or not np.isfinite(K).all() or (K[:, (0, 1), (0, 1)] <= 0).any():
                raise ValueError(f"Invalid {key}")
        rotation = poses[:, :3, :3]
        if not np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), atol=1e-4):
            raise ValueError("Camera rotations are not orthonormal")
        if not np.allclose(np.linalg.det(rotation), 1, atol=1e-4) or not np.allclose(poses[:, 3], [0, 0, 0, 1]):
            raise ValueError("Invalid rigid camera transforms")
        # Numeric invariant independent of approximate pinhole K: camera-space world Z equals depth.
        sampled = points[:, ::31, ::31] - poses[:, None, None, :3, 3]
        z = np.einsum("nhwj,nj->nhw", sampled, rotation[:, :, 2])
        if not np.allclose(z, depth[:, ::31, ::31], rtol=1e-4, atol=1e-4):
            raise ValueError("Saved depth, point maps and c2w are inconsistent")
    with (folder / "scene.ply").open("rb") as stream:
        count = None
        for _ in range(30):
            line = stream.readline().decode("ascii").strip()
            if line.startswith("element vertex "):
                count = int(line.split()[-1])
            if line == "end_header":
                break
        else:
            raise ValueError("Invalid PLY header")
        if not count or (folder / "scene.ply").stat().st_size != stream.tell() + count * PLY_DTYPE.itemsize:
            raise ValueError("Truncated or empty PLY")
    if cv2.imread(str(folder / "depth_preview.jpg")) is None:
        raise ValueError("Missing/corrupt depth preview")
    return dict(num_frames=n, fps=source["fps"], inference_hw=[h, w], cloud_points=count,
                output_bytes=sum((folder / p).stat().st_size for p in
                                 ("depth.npy", "confidence.npy", "points.npy", "cameras.npz", "scene.ply", "depth_preview.jpg")))
