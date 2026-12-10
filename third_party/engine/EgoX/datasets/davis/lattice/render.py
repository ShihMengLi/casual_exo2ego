"""Render the selected DAVIS ego-camera trajectories with the EgoExo lattice."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "EgoX/datasets/davis"
sys.path.insert(0, str(ROOT))

from EgoX.datasets.davis.ego_body.render import select_tracks, write_json

DEFAULT_SOURCE = DATA / "diagnostics/selected_body_fallback_10cm_20261109/projections"
DEFAULT_OUTPUT = DATA / "lattice/results_body_fallback_10cm_fov100_640_interpolated"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_poses(poses, atol=1e-5):
    if (not np.isfinite(poses).all()
            or not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-7, rtol=0)
            or not np.allclose(poses[:, :3, :3] @ poses[:, :3, :3].transpose(0, 2, 1),
                               np.eye(3), atol=atol, rtol=0)
            or not np.allclose(np.linalg.det(poses[:, :3, :3]), 1, atol=atol, rtol=0)):
        raise ValueError("Camera poses must be finite, proper rigid transforms")


def interpolate_poses(poses, valid, timestamps, max_gap=None):
    """Fill bounded gaps in world space; retain input poses exactly at anchors."""
    poses = np.asarray(poses, dtype=np.float64).copy()
    valid = np.asarray(valid)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    n = len(timestamps)
    if (timestamps.shape != (n,) or n == 0 or not np.isfinite(timestamps).all()
            or np.any(np.diff(timestamps) <= 0) or poses.shape != (n, 4, 4)
            or valid.shape != (n,) or valid.dtype != bool
            or max_gap is not None and max_gap < 0):
        raise ValueError("Invalid pose timeline, validity mask, or gap limit")
    check_poses(poses[valid])
    poses[~valid] = np.nan
    filled = np.zeros(n, bool)
    starts = np.flatnonzero(~valid & ~np.r_[False, ~valid[:-1]])
    ends = np.flatnonzero(~valid & ~np.r_[~valid[1:], False]) + 1
    gaps = []
    for start, end in zip(starts, ends):
        bounded = start > 0 and end < n
        fill = bounded and (max_gap is None or end - start <= max_gap)
        gaps.append(dict(first_index=int(start), last_index=int(end - 1),
                         num_frames=int(end - start), bounded=bool(bounded), filled=bool(fill),
                         anchor_indices=[int(start - 1), int(end)] if bounded else None))
        if not fill:
            continue
        left, right = start - 1, end
        alpha = (timestamps[start:end] - timestamps[left]) / (timestamps[right] - timestamps[left])
        poses[start:end] = np.eye(4)
        poses[start:end, :3, 3] = ((1 - alpha[:, None]) * poses[left, :3, 3]
                                 + alpha[:, None] * poses[right, :3, 3])
        poses[start:end, :3, :3] = Slerp(
            timestamps[[left, right]], Rotation.from_matrix(poses[[left, right], :3, :3])
        )(timestamps[start:end]).as_matrix()
        filled[start:end] = True
    available = valid | filled
    check_poses(poses[available])
    return poses, available, filled, gaps


def load_camera(path, max_gap):
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    frames, times = data["frame_indices"], data["timestamps"]
    n = len(frames)
    h, w = map(int, data["ego_image_hw"])
    fps = float(data["fps"])
    K, support = data["ego_intrinsics"], data["target_support"]
    if (frames.shape != (n,) or frames.dtype.kind not in "iu" or np.any(np.diff(frames) <= 0)
            or not np.isfinite(fps) or fps <= 0 or h < 2 or w < 2 or h % 2 or w % 2
            or K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0, 0, 1]) or not np.allclose(K[(0, 1), (1, 0)], 0)
            or support.shape != (h, w) or support.dtype != bool or not support.any()
            or times.shape != (n,) or not np.allclose(np.diff(times), np.diff(frames) / fps)):
        raise ValueError(f"Invalid source camera calibration: {path}")
    poses, available, filled, gaps = interpolate_poses(data["ego_c2w"], data["valid"], times, max_gap)
    if not available.any():
        raise ValueError(f"No available camera for {path}")
    reference = int(np.flatnonzero(data["valid"])[0])
    relative = np.full_like(poses, np.nan)
    relative[available] = np.linalg.inv(poses[reference])[None] @ poses[available]
    # Inversion/composition accumulates the float32 source rotations' error.
    check_poses(relative[available], atol=3e-5)
    distance = np.linalg.norm(poses[available, :3, 3] - poses[reference, :3, 3], axis=1)
    rebase_error = float(np.max(np.abs(distance - np.linalg.norm(relative[available, :3, 3], axis=1))))
    # Source camera rotations originated in float32. Preserve them exactly and
    # allow their checked rigidity tolerance in this distance comparison.
    if not np.allclose(distance, np.linalg.norm(relative[available, :3, 3], axis=1), atol=1e-6, rtol=1e-5):
        raise ValueError("Rebasing changed translation scale")
    yy, xx = np.mgrid[:h, :w]
    pixels = np.stack([xx, yy, np.ones((h, w))], axis=-1)
    rays = pixels @ np.linalg.inv(K).T
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    projected = rays @ K.T
    ray_error = float(np.max(np.abs(projected[..., :2] / projected[..., 2:] - pixels[..., :2])))
    if ray_error > 1e-5:
        raise ValueError("Pinhole ray round-trip failed")
    rgba = np.concatenate([rays, support[..., None]], axis=-1).astype("f4")
    return SimpleNamespace(source=data, poses=poses, available=available, filled=filled, gaps=gaps,
                           relative=relative, reference=reference, rays=rgba, support=support,
                           wh=(w, h), n=n, fps=fps, rebase_error=rebase_error, ray_error=ray_error)


def verify(folder, camera, report, decode=True):
    from EgoX.datasets.egoexo.render_views.data import validate_video

    for filename, checksum in report["output_sha256"].items():
        if digest(folder / filename) != checksum:
            raise ValueError(f"Output checksum changed: {folder / filename}")
    with np.load(folder / "cameras.npz", allow_pickle=False) as z:
        for key, expected in (("ego_c2w", camera.poses), ("camera_to_lattice", camera.relative),
                              ("valid", camera.available), ("new_interpolated", camera.filled),
                              ("source_valid", camera.source["valid"]),
                              ("frame_indices", camera.source["frame_indices"]),
                              ("timestamps", camera.source["timestamps"]),
                              ("ego_intrinsics", camera.source["ego_intrinsics"]),
                              ("target_support", camera.support)):
            if not np.array_equal(z[key], expected, equal_nan=True):
                raise ValueError(f"Saved camera field mismatch: {key}")
        if not np.array_equal(z["ego_c2w"][z["source_valid"]], camera.source["ego_c2w"][z["source_valid"]]):
            raise ValueError("An accepted source pose was modified")
    if decode:
        validate_video(folder / "lattice.mp4", camera)


def render_track(args, clip, track, style, code):
    import cv2
    from EgoX.datasets.egoexo.render_views.renderers import smooth_render, video_writer
    from EgoX.lattice_representation.render_lattice import Renderer

    source = args.source_root / clip / f"track_{track}/cameras.npz"
    camera = load_camera(source, args.max_gap)
    recipe = dict(source=str(source.resolve()), source_sha256=digest(source), clip=clip, track_id=track,
                  code_sha256=code, style=style, max_gap=args.max_gap,
                  interpolation="linear world position and shortest-path rotation SLERP using timestamps",
                  edge_policy="black frames; NaN cameras; no extrapolation",
                  reference="first source-valid ego camera; preserve Pi3X translation scale",
                  background=[0, 0, 0])
    signature = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    destination = args.output_root / clip / f"track_{track}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / f".track_{track}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if destination.exists():
            report = json.loads((destination / "complete.json").read_text())
            if report["signature"] != signature:
                raise ValueError(f"Existing output has different inputs/settings; choose a new output root: {destination}")
            verify(destination, camera, report)
            return dict(report, reused=True, directory=str(destination))
        with tempfile.TemporaryDirectory(prefix=f".track_{track}_", dir=destination.parent) as tmp:
            folder = Path(tmp)
            renderer = Renderer(camera.wh, SimpleNamespace(**style, egl_device_index=args.egl_device))
            renderer.set_rays(camera.rays)
            preview = int(np.flatnonzero(camera.available)[len(np.flatnonzero(camera.available)) // 2])
            try:
                with video_writer(folder / "lattice.mp4", camera, args.ffmpeg) as write:
                    for i in range(camera.n):
                        if camera.available[i]:
                            frame = smooth_render(renderer.render(camera.relative[i]), camera.support,
                                                  (0, 0, 0), style["smooth_sigma_px"])
                        else:
                            frame = np.zeros((*camera.wh[::-1], 3), np.uint8)
                        write(frame)
                        if i == preview:
                            if not cv2.imwrite(str(folder / "preview.png"), frame[..., ::-1]):
                                raise RuntimeError("Failed to save preview")
            finally:
                renderer.release()
            flags = {f"source_{k}": camera.source[k] for k in
                     ("valid", "reliable", "interpolated", "body_supported", "position_source", "orientation_source")
                     if k in camera.source}
            np.savez_compressed(folder / "cameras.npz", ego_c2w=camera.poses, camera_to_lattice=camera.relative,
                valid=camera.available, new_interpolated=camera.filled, **flags,
                **{k: camera.source[k] for k in ("ego_intrinsics", "ego_image_hw", "frame_indices", "timestamps", "fps", "target_support")},
                reference_frame_index=camera.source["frame_indices"][camera.reference],
                coordinate_system="Pi3X estimated world scale; ego OpenCV x right, y down, z forward; c2w")
            report = dict(schema="davis_selected_lattice_v1", signature=signature, recipe=recipe,
                clip=clip, track_id=track, num_frames=camera.n, fps=camera.fps, image_wh=list(camera.wh),
                source_valid_frames=int(camera.source["valid"].sum()), new_interpolated_frames=int(camera.filled.sum()),
                rendered_frames=int(camera.available.sum()), unavailable_frames=int((~camera.available).sum()),
                unavailable_frame_indices=camera.source["frame_indices"][~camera.available].tolist(),
                gaps=camera.gaps, reference_frame_index=int(camera.source["frame_indices"][camera.reference]),
                preview_frame_index=int(camera.source["frame_indices"][preview]),
                rebase_error=camera.rebase_error, ray_roundtrip_error_px=camera.ray_error,
                output_sha256={f: digest(folder / f) for f in ("lattice.mp4", "preview.png", "cameras.npz")})
            # video_writer fully decoded the video; validate the persisted camera and source before publication.
            if digest(source) != recipe["source_sha256"]:
                raise ValueError("Source cameras changed during rendering")
            verify(folder, camera, report, decode=False)
            write_json(folder / "complete.json", report)
            folder.rename(destination)
    return dict(report, reused=False, directory=str(destination))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selections", type=Path, default=DATA / "track_selection/selections/results_fov100_640/selections.json")
    p.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--clips", nargs="+")
    p.add_argument("--max-gap", type=int, default=None, help="Maximum missing frames to interpolate; default: every bounded gap")
    p.add_argument("--egl-device", type=int, default=0)
    p.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.max_gap is not None and args.max_gap < 0:
        p.error("max-gap must be nonnegative")
    snapshot = json.loads(args.selections.read_text())
    tracks = select_tracks(snapshot, args.clips)
    # Load/check every selected camera before writing or initializing EGL.
    planned = []
    for clip, track in tracks:
        c = load_camera(args.source_root / clip / f"track_{track}/cameras.npz", args.max_gap)
        planned.append(dict(clip=clip, track_id=track, num_frames=c.n,
                            source_valid_frames=int(c.source["valid"].sum()),
                            new_interpolated_frames=int(c.filled.sum()), unavailable_frames=int((~c.available).sum())))
    totals = {k: sum(r[k] for r in planned) for k in
              ("num_frames", "source_valid_frames", "new_interpolated_frames", "unavailable_frames")}
    print(json.dumps(dict(selected_tracks=len(tracks), **totals)), flush=True)
    if args.dry_run:
        return 0
    from EgoX.datasets.egoexo.render_views.renderers import LATTICE_STYLE

    code_paths = [Path(__file__), DATA / "ego_body/render.py",
                  ROOT / "EgoX/datasets/egoexo/render_views/renderers.py",
                  ROOT / "EgoX/datasets/egoexo/render_views/data.py",
                  ROOT / "EgoX/lattice_representation/render_lattice.py",
                  ROOT / "EgoX/lattice_representation/lattice.frag"]
    code = {str(path.relative_to(ROOT)): digest(path) for path in code_paths}
    args.output_root.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_{os.getpid()}"
    run_root = args.output_root / "runs" / run_id
    run_root.mkdir(parents=True)
    write_json(run_root / "selection_snapshot.json", snapshot)
    summary = dict(schema="davis_lattice_batch_v1", settings=vars(args), totals=totals, results=[])
    failures = 0
    for index, (clip, track) in enumerate(tracks):
        start = time.monotonic()
        try:
            record = render_track(args, clip, track, LATTICE_STYLE, code)
            record["status"] = "complete"
        except Exception as exc:
            failures += 1
            traceback.print_exc()
            record = dict(clip=clip, track_id=track, status="failed", error=str(exc))
        record["seconds"] = round(time.monotonic() - start, 2)
        summary["results"].append(record)
        write_json(run_root / "summary.json", summary)
        print(f"[{index + 1}/{len(tracks)}] {clip}/track_{track}: {record['status']} ({record['seconds']}s)", flush=True)
    final_choices = select_tracks(json.loads(args.selections.read_text()), args.clips)
    summary.update(failed=failures, completed=len(tracks) - failures, selections_unchanged=final_choices == tracks)
    write_json(run_root / "summary.json", summary)
    print(f"Summary: {run_root / 'summary.json'}", flush=True)
    return int(failures > 0 or final_choices != tracks)


if __name__ == "__main__":
    raise SystemExit(main())
