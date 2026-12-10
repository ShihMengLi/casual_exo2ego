#!/usr/bin/env python3
"""Estimate full and optionally cropped exo depth from a calibrated ego/exo clip."""

import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback

import cv2
import ml_dtypes
import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from EgoX.datasets.egohtr.exo_visibility.adapter import load_pinhole_camera, model_path
from EgoX.datasets.egohtr.pinhole_rectification.boundary import reconstruct_mapping
from EgoX.datasets.egohtr.depth_estimation import depth_io
from EgoX.datasets.egohtr.depth_estimation import subject_crop
from EgoX.datasets.nymeria_dataset.exo_visibility import workers
from pi3.utils.image_utils import _choose_resize_hw_from_pixel_limit
from pi3.utils.compilation import COMPILE_MODES, COMPILE_SCOPE, configure_pi3x_compilation

HERE = Path(__file__).resolve().parent
DEFAULT_PINHOLE_ROOT = HERE.parent / "pinhole_rectification/results/all_views"
PINHOLE_SETTING = "pinhole_crop"
VIEWS = ("ego_cam0", "exo_cam0")
CROP_VIEW = "exo_cam0_crop"
SCHEMA = "egohtr_pi3x_exo_depth_v2"
LEGACY_SCHEMA = "egohtr_pi3x_exo_depth_v1"


def log(message, *, file=None):
    stream = sys.stdout if file is None else file
    tqdm.write(message, file=stream)
    stream.flush()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pinhole-root", type=Path, default=DEFAULT_PINHOLE_ROOT,
                        help="Prepared clips; reads SEQUENCE/CLIP/VIEW/pinhole_crop calibration and reports.")
    parser.add_argument("--output-root", type=Path, default=HERE / "results")
    parser.add_argument("--clips", nargs="+", metavar="SEQUENCE/START_END")
    parser.add_argument("--max-clips", type=int,
                        help="Limit the global clip selection before partitioning across workers.")
    parser.add_argument("--num_workers", "--num-workers", type=int, default=1,
                        help="Number of independently launched clip workers (default: 1).")
    parser.add_argument("--worker_id", "--worker-id", type=int, default=0,
                        help="Zero-based clip worker ID; select its GPU separately with --device.")
    parser.add_argument("--pixel-limit", type=int, default=255000,
                        help="Inference pixels per image, rounded to multiples of 14 (square: 504x504).")
    parser.add_argument("--subject-crop", action="store_true",
                        help="Add a per-frame SMPL-X exo crop as a third input and export its depth too.")
    parser.add_argument("--crop-padding", type=float, default=0.0,
                        help="Fraction added to the body bbox's longest side before enforcing the minimum crop size.")
    parser.add_argument("--smplx-model-dir", type=Path, default=REPO_ROOT / "sam_body4d/body_models/smplx")
    parser.add_argument("--output-resolution", choices=("pinhole", "inference"), default="pinhole",
                        help="Grid returned by the loader and used by output calibration; FFV1 always stores the native grid.")
    parser.add_argument("--output-format", choices=("ffv1", "npz"), default="ffv1",
                        help="Native bfloat16 depth in FFV1 (default), or float32 compressed NPZ.")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable for FFV1 encoding/verification.")
    parser.add_argument("--ffmpeg-threads", type=int, default=4)
    parser.add_argument("--model-id", default="yyfz233/Pi3X")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-conf", action="store_true",
                        help="Skip Pi3X confidence decoder/head to reduce GPU memory; only depth is exported.")
    parser.add_argument("--head-chunk-size", type=int, default=0, metavar="IMAGES",
                        help="Images per complete point/confidence convolutional-head call; "
                             "0 disables chunking. The transformer keeps the full clip.")
    parser.add_argument("--compile-mode", choices=COMPILE_MODES, default="none",
                        help="Compile repeated decoder/pose blocks once per model. "
                             "The first inference for each shape includes compilation/autotuning.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-progress", action="store_true",
                        help="Disable the per-worker clip progress bar (also hidden outside terminals).")
    return parser


def discover_clips(root, selections=None, max_clips=None):
    if selections:
        clips = []
        for selection in selections:
            relative = Path(selection)
            if relative.is_absolute() or len(relative.parts) != 2 or ".." in relative.parts:
                raise ValueError(f"Expected SEQUENCE/START_END, got {selection!r}")
            clips.append(root / relative)
        if len(set(clips)) != len(clips):
            raise ValueError("Duplicate clip selections")
    else:
        clips = sorted(p.parent for p in root.glob("*/*/metadata.json"))
    if not clips:
        raise ValueError(f"No prepared clips in {root}")
    return clips[:max_clips] if max_clips else clips


def load_calibration(directory, pinhole_root):
    prepared = read_json(directory / "metadata.json")
    source = Path(prepared["source_clip"]).resolve()
    metadata = read_json(source / "metadata.json")
    n = metadata["num_frames"]
    if (metadata.get("length_unit") != "meter" or n < 1
            or len(metadata["source_frame_ids"]) != n or len(metadata["timestamps_ns"]) != n
            or np.any(np.diff(metadata["source_frame_ids"]) <= 0)
            or np.any(np.diff(metadata["timestamps_ns"]) <= 0)
            or not np.isfinite(metadata["fps"]) or metadata["fps"] <= 0):
        raise ValueError("Expected synchronized, increasing frame IDs/timestamps and meter-scale poses")
    if directory.resolve() != (pinhole_root / source.parent.name / source.name).resolve():
        raise ValueError("Prepared clip path disagrees with its source clip")
    cameras = [load_pinhole_camera(source, view, metadata, pinhole_root,
                                   camera_setting=PINHOLE_SETTING) for view in VIEWS]
    # RGB remapping, resizing and output calibration must use these same reports.
    prepared = {**prepared, "views": {view: camera["report"] for view, camera in zip(VIEWS, cameras)}}
    if not all(camera["valid"].all() for camera in cameras):
        raise ValueError("Every ego/exo frame must have a valid camera pose")
    sizes = [prepared["views"][v]["output_image_size_wh"] for v in VIEWS]
    if sizes[0] != sizes[1]:
        raise ValueError("Prepared ego/exo images must have matching dimensions")
    poses = np.stack([np.linalg.inv(c["transforms"]) for c in cameras], axis=1)
    Ks = np.stack([np.array([c["intrinsics"] for c in cam["calibration"]]) for cam in cameras], axis=1)
    baseline = np.linalg.norm(poses[:, 0, :3, 3] - poses[:, 1, :3, 3], axis=-1)
    if not np.isfinite(baseline).all() or np.any(baseline < 1e-4):
        raise ValueError("Ego/exo baseline is invalid or too small to recover metric scale")
    return prepared, metadata, source, poses.astype(np.float32), Ks.astype(np.float32)


def resize_intrinsics(Ks, source_hw, target_hw):
    """Match OpenCV resize's half-pixel centers while preserving the angular footprint."""
    result = Ks.copy()
    for axis, scale in enumerate((target_hw[1] / source_hw[1], target_hw[0] / source_hw[0])):
        result[..., axis, :] *= scale
        result[..., axis, 2] += (scale - 1) / 2
    return result


def load_images(prepared, source, inference_hw, crop_info=None):
    n = prepared["num_frames"]
    h, w = inference_hw
    images = np.empty((n, 3 if crop_info is not None else 2, h, w, 3), dtype=np.uint8)
    for view_idx, view in enumerate(VIEWS):
        report = prepared["views"][view]
        mapping = reconstruct_mapping(report)
        capture = cv2.VideoCapture(str(source / f"{view}.mp4"))
        try:
            if not capture.isOpened():
                raise ValueError(f"Cannot open {source / (view + '.mp4')}")
            if not np.isclose(capture.get(cv2.CAP_PROP_FPS), prepared["fps"], atol=.01):
                raise ValueError(f"{view}: video FPS disagrees with metadata")
            for index in range(n):
                ok, frame = capture.read()
                if not ok or list(frame.shape[1::-1]) != report["source_image_size_wh"]:
                    raise ValueError(f"{view}: missing or incorrectly sized frame {index}")
                rectified = cv2.remap(frame, mapping["map_x"], mapping["map_y"], cv2.INTER_LINEAR)
                resized = cv2.resize(rectified, (w, h), interpolation=cv2.INTER_LINEAR)
                images[index, view_idx] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                if view == "exo_cam0" and crop_info is not None:
                    x0, y0, x1, y1 = crop_info["frames"][index]["crop_xyxy"]
                    crop = rectified[y0:y1, x0:x1]
                    if crop.shape[:2] != (y1 - y0, x1 - x0) or min(crop.shape[:2]) < max(h, w):
                        raise ValueError(f"Invalid or undersized subject crop at frame {index}")
                    if crop.shape[:2] != (h, w):
                        crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
                    images[index, 2] = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            if capture.read()[0]:
                raise ValueError(f"{view}: video has more than {n} frames")
        finally:
            capture.release()
        log(f"  Loaded {n} {view} images at {w}x{h}")
    return images


def select_metric_depth(local_points, n, views, view_index, scale):
    depth = local_points[0, view_index::views, ..., 2].detach().float().cpu().numpy().copy()
    depth /= scale
    if depth.shape[0] != n or not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError(f"Invalid predicted depth for view {view_index}")
    return depth


def exo_depth_in_meters(local_points, predicted_poses, input_poses):
    """Recover scale from ego/full-exo baselines; a crop adds no new baseline."""
    n, views = input_poses.shape[:2]
    predicted = predicted_poses.detach().float().cpu().numpy().reshape(n, views, 4, 4)
    baseline_in = np.linalg.norm(input_poses[:, 0, :3, 3] - input_poses[:, 1, :3, 3], axis=-1)
    baseline_out = np.linalg.norm(predicted[:, 0, :3, 3] - predicted[:, 1, :3, 3], axis=-1)
    if (not np.isfinite(baseline_in).all() or np.any(baseline_in < 1e-4)
            or not np.isfinite(baseline_out).all() or np.any(baseline_out <= 0)):
        raise ValueError("Invalid input or predicted ego/exo baseline")
    ratios = baseline_out / baseline_in
    scale = float(np.median(ratios))
    if not np.isfinite(scale) or scale <= 1e-6:
        raise ValueError(f"Invalid scale correction: {scale}")
    depth = select_metric_depth(local_points, n, views, 1, scale)
    diagnostics = {"input_to_prediction_scale": scale,
                   "input_baseline_m_min_median_max": np.percentile(baseline_in, [0, 50, 100]).tolist(),
                   "baseline_scale_p05_p50_p95": np.percentile(ratios, [5, 50, 95]).tolist()}
    return depth, diagnostics


def infer(model, images, poses, Ks, device, seed, enable_conf_head=True, head_chunk_size=0):
    n, views, h, w, _ = images.shape
    if views not in (2, 3) or poses.shape != (n, views, 4, 4) or Ks.shape != (n, views, 3, 3):
        raise ValueError("Expected matching ego/exo[/exo-crop] images and cameras")
    if views == 3 and not np.array_equal(poses[:, 1], poses[:, 2]):
        raise ValueError("The exo crop must share the full exo camera pose")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rgb = torch.from_numpy(images).reshape(1, n * views, h, w, 3).permute(0, 1, 4, 2, 3)
    rgb = rgb.to(device=device, dtype=torch.float32) / 255
    c2ws = torch.from_numpy(poses).reshape(1, n * views, 4, 4).to(device)
    intrinsics = torch.from_numpy(Ks).reshape(1, n * views, 3, 3).to(device)
    enabled = torch.ones((1, n * views), dtype=torch.bool, device=device)
    autocast = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    start = time.monotonic()
    log(f"  Inference: ONE full window, {n} times x {views} views = {views*n} images, {w}x{h}")
    log(f"  Confidence prediction: {'enabled' if enable_conf_head else 'disabled'}")
    log(f"  Convolutional head chunk size: {head_chunk_size or 'full batch'}")
    with torch.inference_mode(), autocast:
        result = model(imgs=rgb, poses=c2ws, intrinsics=intrinsics,
                       mask_add_pose=enabled, mask_add_ray=enabled,
                       mask_add_depth=torch.zeros_like(enabled), enable_conf_head=enable_conf_head,
                       head_chunk_size=head_chunk_size)
    # Select exo Z before moving to CPU or resizing. Confidence is never exported.
    depth, stats = exo_depth_in_meters(result["local_points"], result["camera_poses"], poses)
    depths = {"exo_cam0": depth}
    if views == 3:
        depths[CROP_VIEW] = select_metric_depth(result["local_points"], n, views, 2,
                                                stats["input_to_prediction_scale"])
    stats["inference_seconds"] = time.monotonic() - start
    if device.type == "cuda":
        stats["peak_gpu_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
        stats["peak_gpu_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2**30
    log(f"  Inference finished: {json.dumps(stats)}")
    return depths, stats


def signature(directory, source, args):
    files = [directory / "metadata.json", source / "metadata.json", Path(__file__),
             Path(depth_io.__file__), Path(subject_crop.__file__),
             HERE.parent / "exo_visibility/adapter.py", HERE.parent / "pinhole_rectification/boundary.py",
             HERE.parent / "fisheye_camera.py", REPO_ROOT / "pi3/models/pi3x.py",
             REPO_ROOT / "pi3/models/layers/pos_embed.py", REPO_ROOT / "pi3/utils/compilation.py"]
    for view in VIEWS:
        files += [directory / view / PINHOLE_SETTING / name
                  for name in ("report.json", "intrinsics.txt", "extrinsics.txt")]
        files.append(source / f"{view}.mp4")
    if args.subject_crop:
        files += [source / "human_pose0.npz", model_path(source, args.smplx_model_dir)]
    inputs = {str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in files}
    settings = {key: getattr(args, key) for key in
                ("pixel_limit", "output_resolution", "output_format", "ffmpeg", "ffmpeg_threads",
                 "model_id", "seed", "no_conf", "head_chunk_size", "compile_mode", "subject_crop", "crop_padding")}
    return hashlib.sha256(json.dumps([inputs, settings], sort_keys=True).encode()).hexdigest()


def can_resume(destination, fingerprint):
    try:
        meta = read_json(destination / "metadata.json")
        storage = meta["depth_storage"]
        required = {storage["filename"], "exo_depth_preview.jpg", *depth_io.CALIBRATION_FILENAMES.values()}
        if CROP_VIEW in meta.get("input_views", []):
            crop = meta["cropped_exo"]
            required |= {crop["depth_storage"]["filename"], "crop_intrinsics.txt", "crop_extrinsics.txt",
                         "crop_boxes.json", "exo_crop_depth_preview.jpg", "exo_crop_boxes_preview.jpg"}
        sizes = meta["output_sizes"]
        return (meta.get("schema") == SCHEMA and meta.get("complete")
                and meta.get("signature") == fingerprint
                and storage["format"] in ("ffv1", "npz") and required <= sizes.keys()
                and all(Path(name).name == name and size > 0 and (destination / name).stat().st_size == size
                        for name, size in sizes.items()))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def write_depth_artifacts(stage, depth, rgb, prepared, output_hw, args, prefix="exo", *, allow_invalid_zero=False,
                          write_preview=True):
    """Write and verify one view; return its storage description and statistics."""
    inference_hw = depth.shape[-2:]
    if write_preview:
        samples = depth[depth > 0] if allow_invalid_zero else depth
        near, far = np.percentile(samples, [2, 98]) if samples.size else (0., 0.)
        rows = []
        for i in sorted({0, len(depth)//2, len(depth)-1}):
            value = np.clip((depth[i] - near) / max(float(far-near), 1e-6), 0, 1)
            colors = cv2.applyColorMap((value * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            if allow_invalid_zero:
                colors[depth[i] == 0] = 0
            row = np.concatenate([cv2.cvtColor(rgb[i], cv2.COLOR_RGB2BGR), colors], axis=1)
            cv2.putText(row, f"{prefix} frame {prepared['source_frame_ids'][i]} | depth {near:.2f}..{far:.2f} m",
                        (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
            rows.append(row)
        if not cv2.imwrite(str(stage / f"{prefix}_depth_preview.jpg"), np.concatenate(rows, axis=0)):
            raise OSError("Failed to write depth preview")
    if args.output_format == "ffv1":
        storage = depth_io.save_ffv1_depth(stage / f"{prefix}_depth.mkv", depth, prepared["fps"], output_hw,
                                           ffmpeg=args.ffmpeg, threads=args.ffmpeg_threads,
                                           allow_invalid_zero=allow_invalid_zero)
        depth = depth.astype(ml_dtypes.bfloat16).astype(np.float32)
    else:
        if output_hw != inference_hw:
            depth = np.stack([cv2.resize(d, output_hw[::-1], interpolation=cv2.INTER_NEAREST) for d in depth])
        filename = f"{prefix}_depth.npz"
        np.savez_compressed(stage / filename, depth=depth.astype(np.float32, copy=False))
        with np.load(stage / filename, allow_pickle=False) as saved:
            if not np.array_equal(saved["depth"], depth):
                raise RuntimeError("NPZ depth verification failed")
        storage = {"format": "npz", "filename": filename, "dtype": "float32", "shape": list(depth.shape)}
    return {"depth_storage": storage, "depth_shape": [len(depth), *output_hw], "depth_dtype": storage["dtype"],
            "inference_image_size_wh": list(inference_hw[::-1]), "output_image_size_wh": list(output_hw[::-1]),
            "output_resize": "nearest" if output_hw != inference_hw else "none",
            "depth_m_p00_p02_p50_p98_p100": np.percentile(depth, [0, 2, 50, 98, 100]).tolist(),
            "depth_statistics_grid": "stored"}


def write_crop_boxes_preview(stage, images, crop_info):
    rows = []
    source_wh = np.asarray(crop_info["source_image_size_wh"])
    for i in sorted({0, len(images)//2, len(images)-1}):
        full = cv2.cvtColor(images[i, 1], cv2.COLOR_RGB2BGR)
        x0, y0, x1, y1 = crop_info["frames"][i]["crop_xyxy"]
        scale = np.asarray(full.shape[1::-1]) / source_wh
        start = np.rint(np.array([x0, y0]) * scale).astype(int)
        end = np.rint(np.array([x1, y1]) * scale).astype(int) - 1
        cv2.rectangle(full, tuple(start), tuple(end), (0, 255, 0), 2)
        cv2.putText(full, f"frame {crop_info['source_frame_ids'][i]} | {x1-x0}px square",
                    (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        rows.append(np.concatenate([full, cv2.cvtColor(images[i, 2], cv2.COLOR_RGB2BGR)], axis=1))
    if not cv2.imwrite(str(stage / "exo_crop_boxes_preview.jpg"), np.concatenate(rows, axis=0)):
        raise OSError("Failed to write crop preview")


def save_result(destination, depths, images, prepared, Ks, poses, stats, fingerprint, args, crop_info=None):
    depth = depths["exo_cam0"]
    if (CROP_VIEW in depths) != (crop_info is not None):
        raise ValueError("Cropped depth requires matching crop metadata")
    output_wh = prepared["views"]["exo_cam0"]["output_image_size_wh"]
    inference_hw = depth.shape[-2:]
    output_hw = tuple(reversed(output_wh)) if args.output_resolution == "pinhole" else inference_hw
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}_", dir=destination.parent))
    try:
        full_info = write_depth_artifacts(stage, depth, images[:, 1], prepared, output_hw, args)
        output_Ks = resize_intrinsics(Ks[:, 1], inference_hw, output_hw)
        np.savetxt(stage / depth_io.CALIBRATION_FILENAMES["intrinsics"], output_Ks.reshape(-1, 9), fmt="%.17g")
        np.savetxt(stage / depth_io.CALIBRATION_FILENAMES["native_intrinsics"], Ks[:, 1].reshape(-1, 9), fmt="%.17g")
        np.savetxt(stage / depth_io.CALIBRATION_FILENAMES["extrinsics"],
                   np.linalg.inv(poses[:, 1]).reshape(-1, 16), fmt="%.17g")
        cropped = {}
        if crop_info is not None:
            crop_depth = depths[CROP_VIEW]
            if crop_depth.shape != depth.shape or len(crop_info["frames"]) != len(depth):
                raise ValueError("Cropped depth and crop timeline must match full exo depth")
            cropped = write_depth_artifacts(stage, crop_depth, images[:, 2], prepared, inference_hw, args,
                                             prefix="exo_crop")
            np.savetxt(stage / "crop_intrinsics.txt", Ks[:, 2].reshape(-1, 9), fmt="%.17g")
            np.savetxt(stage / "crop_extrinsics.txt", np.linalg.inv(poses[:, 2]).reshape(-1, 16), fmt="%.17g")
            write_json(stage / "crop_boxes.json", crop_info)
            write_crop_boxes_preview(stage, images, crop_info)
            cropped.update(output_view=CROP_VIEW, source_view="exo_cam0", intrinsics="crop_intrinsics.txt",
                           extrinsics="crop_extrinsics.txt", crop_boxes="crop_boxes.json",
                           source_image_size_wh=crop_info["source_image_size_wh"],
                           scale_source="same ego/full-exo baseline correction as full exo depth")
        input_views = [*VIEWS, CROP_VIEW] if crop_info is not None else list(VIEWS)
        meta = {"schema": SCHEMA, "complete": True, "signature": fingerprint,
                "source_clip": prepared["source_clip"], "pinhole_root": str(args.pinhole_root),
                "pinhole_camera_setting": PINHOLE_SETTING,
                "input_views": input_views,
                "input_order": ("time-major: ego_t0, exo_t0, exo_crop_t0, ego_t1, exo_t1, exo_crop_t1, ..."
                                if cropped else "time-major: ego_t0, exo_t0, ego_t1, exo_t1, ..."),
                "output_view": "exo_cam0", "num_frames": len(depth), "input_images": len(input_views)*len(depth),
                "window": "full_clip", "depth_definition": "camera-space Z", "length_unit": "meter",
                **full_info, "fps": prepared["fps"],
                "source_frame_ids": prepared["source_frame_ids"], "timestamps_ns": prepared["timestamps_ns"],
                "world_frame": prepared["world_frame"], "extrinsics": "world_to_camera",
                "camera_axes": prepared["camera_axes"], "pixel_limit": args.pixel_limit,
                "model_id": args.model_id, "seed": args.seed, "device": args.device,
                "worker_id": args.worker_id, "num_workers": args.num_workers,
                "worker_partition": workers.PARTITION,
                "enable_conf_head": not args.no_conf,
                "head_chunk_size": args.head_chunk_size,
                "compile_mode": args.compile_mode,
                "compile_scope": COMPILE_SCOPE if args.compile_mode != "none" else None,
                "torch_version": torch.__version__,
                **stats, "output_sizes": {p.name: p.stat().st_size for p in stage.iterdir()}}
        if cropped:
            meta["cropped_exo"] = cropped
        write_json(stage / "metadata.json", meta)
        if destination.exists():
            backup = stage.with_name(stage.name + "_previous")
            destination.rename(backup)
            try:
                stage.rename(destination)
            except BaseException:
                backup.rename(destination)
                raise
            shutil.rmtree(backup)
        else:
            stage.rename(destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    for info in ([full_info, cropped] if cropped else [full_info]):
        storage = info["depth_storage"]
        log(f"  Saved {destination / storage['filename']}: stored {storage['shape']}, {storage['dtype']} meters; "
            f"loader output {info['depth_shape']}")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        workers.validate_worker(args.worker_id, args.num_workers)
    except ValueError as error:
        parser.error(str(error))
    if args.pixel_limit < 196 or (args.max_clips is not None and args.max_clips < 1):
        parser.error("--pixel-limit must be >=196 and --max-clips must be positive")
    if args.head_chunk_size < 0:
        parser.error("--head-chunk-size must be nonnegative (0 disables chunking)")
    if args.ffmpeg_threads < 1:
        parser.error("--ffmpeg-threads must be positive")
    if not np.isfinite(args.crop_padding) or args.crop_padding < 0:
        parser.error("--crop-padding must be finite and nonnegative")
    if args.compile_mode != "none" and torch.device(args.device).type != "cuda":
        parser.error("--compile-mode requires a CUDA device")
    args.pinhole_root = args.pinhole_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    args.cache_dir = args.cache_dir.expanduser().resolve()
    args.smplx_model_dir = args.smplx_model_dir.expanduser().resolve()
    clips = discover_clips(args.pinhole_root, args.clips, args.max_clips)
    assigned = [clip for clip in clips if workers.owner(clip, args.num_workers) == args.worker_id]
    log(f"Worker {args.worker_id}/{args.num_workers}: {len(assigned)} of {len(clips)} clips; "
        f"device {args.device}")
    if not assigned:
        return 0
    if args.output_format == "ffv1" and not args.dry_run:
        depth_io.check_ffmpeg(args.ffmpeg)
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is not None and not args.dry_run:
        torch.cuda.set_device(device)
    model = None
    failed = 0
    with tqdm(total=len(assigned), desc=f"Worker {args.worker_id}/{args.num_workers}",
              unit="clip", dynamic_ncols=True,
              bar_format="{desc}: {percentage:3.0f}%|{bar:10}| {n_fmt}/{total_fmt} "
                         "[{elapsed}<{remaining}]{postfix}",
              disable=args.no_progress or not sys.stderr.isatty()) as progress:
        for directory in assigned:
            clip_name = f"{directory.parent.name}/{directory.name}"

            def show_stage(stage):
                progress.set_postfix_str(f"{stage} | {clip_name}")

            show_stage("checking calibration")
            log(f"Clip: {clip_name}")
            try:
                prepared, _, source, poses, Ks = load_calibration(directory, args.pinhole_root)
                destination = args.output_root / directory.parent.name / directory.name
                if (destination.is_relative_to(source) or destination.is_relative_to(directory)
                        or source.is_relative_to(destination) or directory.is_relative_to(destination)):
                    raise ValueError("Depth output must be separate from source and prepared camera directories")
                orig_hw = tuple(reversed(prepared["views"][VIEWS[0]]["output_image_size_wh"]))
                inference_hw = _choose_resize_hw_from_pixel_limit(*orig_hw, args.pixel_limit, 14)
                if args.subject_crop and (orig_hw[0] != orig_hw[1] or inference_hw[0] != inference_hw[1]):
                    raise ValueError("--subject-crop requires square prepared views and inference images")
                fingerprint = signature(directory, source, args)
                views = 3 if args.subject_crop else 2
                log(f"  {len(poses)} synchronized times, {views*len(poses)} images; prepared {orig_hw}, inference {inference_hw}")
                if args.dry_run:
                    show_stage("checked")
                    continue
                if args.resume and can_resume(destination, fingerprint):
                    show_stage("resume skipped")
                    log("  Resume: matching completed output")
                    continue
                if destination.exists():
                    if not args.overwrite:
                        raise FileExistsError(f"Output exists: {destination}; use --resume or --overwrite")
                    old = read_json(destination / "metadata.json")
                    if old.get("schema") not in (SCHEMA, LEGACY_SCHEMA) or old.get("source_clip") != str(source):
                        raise ValueError("Refusing to replace an unrelated output directory")
                input_Ks = resize_intrinsics(Ks, orig_hw, inference_hw)
                crop_info = None
                if args.subject_crop:
                    show_stage("projecting SMPL-X subject crops")
                    crop_info, crop_Ks = subject_crop.build_subject_crops(
                        source, args.pinhole_root, args.smplx_model_dir, inference_hw[0], args.crop_padding)
                    input_Ks = np.concatenate([input_Ks, crop_Ks[:, None]], axis=1)
                    poses = np.concatenate([poses, poses[:, 1:2]], axis=1)
                    sizes = [row["crop_xyxy"][2] - row["crop_xyxy"][0] for row in crop_info["frames"]]
                    fallbacks = sum("fallback" in row["status"] for row in crop_info["frames"])
                    log(f"  Per-frame subject crops: {min(sizes)}..{max(sizes)} px; "
                        f"{fallbacks} marked full-frame fallbacks")
                show_stage("loading images")
                images = load_images(prepared, source, inference_hw, crop_info)
                if model is None:
                    show_stage("loading model")
                    from pi3.models.pi3x import Pi3X
                    log(f"Loading {args.model_id} on {device}...")
                    model = Pi3X.from_pretrained(args.model_id, cache_dir=str(args.cache_dir)).to(device).eval()
                    if args.compile_mode != "none":
                        log(f"Configuring {args.compile_mode}: {COMPILE_SCOPE}. "
                            "First inference for a new shape includes compilation/autotuning.")
                        configure_pi3x_compilation(model, args.compile_mode)
                show_stage("inference (may compile)" if args.compile_mode != "none" else "inference")
                depths, stats = infer(model, images, poses, input_Ks, device, args.seed,
                                     enable_conf_head=not args.no_conf, head_chunk_size=args.head_chunk_size)
                if signature(directory, source, args) != fingerprint:
                    raise RuntimeError("Inputs changed during inference; rerun this clip")
                show_stage("saving and verifying")
                save_result(destination, depths, images, prepared, input_Ks, poses, stats, fingerprint, args, crop_info)
                del depths, images
                show_stage("saved")
            except Exception:
                failed += 1
                show_stage("failed")
                log(traceback.format_exc().rstrip(), file=sys.stderr)
                if not args.continue_on_error:
                    return 1
            finally:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                progress.update(1)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
