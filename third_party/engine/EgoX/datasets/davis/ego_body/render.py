"""Render selected DAVIS bodies from their own eyes, without scene alignment."""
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

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "EgoX/datasets/davis"
sys.path.insert(0, str(ROOT))


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, default=str, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(path)


def select_tracks(snapshot, clips=None):
    if snapshot.get("schema") != "davis_one_track_per_example_v1":
        raise ValueError("Expected the DAVIS one-person-per-example selections")
    selected = []
    for clip, choice in sorted(snapshot["selections"].items()):
        if choice["status"] != "selected":
            continue
        if Path(clip).name != clip or clip.startswith("."):
            raise ValueError(f"Invalid clip name: {clip}")
        track = choice["track_id"]
        if type(track) is not int or track < 1:
            raise ValueError(f"Invalid selected track for {clip}")
        selected.append((clip, track))
    if clips:
        unknown = set(clips) - {clip for clip, _ in selected}
        if unknown:
            raise ValueError(f"Clips are not selected: {sorted(unknown)}")
        selected = [(clip, track) for clip, track in selected if clip in clips]
    if not selected:
        raise ValueError("No selected tracks")
    return selected


def eye_transforms(eyes, rotations):
    """Rigid eye-to-body and body-to-eye transforms, using column vectors."""
    eyes, rotations = np.asarray(eyes), np.asarray(rotations)
    n = len(eyes)
    if (eyes.shape != (n, 2, 3) or rotations.shape != (n, 3, 3)
            or not np.isfinite(eyes).all() or not np.isfinite(rotations).all()
            or not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-6)
            or not np.allclose(np.linalg.det(rotations), 1, atol=1e-6)):
        raise ValueError("Invalid eye centers or camera rotations")
    center = eyes.mean(axis=1)
    c2b = np.repeat(np.eye(4)[None], n, axis=0)
    c2b[:, :3, :3], c2b[:, :3, 3] = rotations, center
    b2c = np.repeat(np.eye(4)[None], n, axis=0)
    b2c[:, :3, :3] = rotations.transpose(0, 2, 1)
    b2c[:, :3, 3] = -np.einsum("nij,nj->ni", b2c[:, :3, :3], center)
    return c2b, b2c


def load_track(folder, track, model):
    with np.load(folder / "body.npz", allow_pickle=False) as z:
        ids = z["track_ids"].tolist()
        if len(ids) != len(set(ids)) or track not in ids:
            raise ValueError(f"Selected track {track} missing or duplicated: {folder}")
        person = ids.index(track)
        vertices, observed = z["vertices"][person], z["observed"][person]
        frames, fps = z["frame_indices"], float(z["fps"])
        params = {k[6:]: z[k][person] for k in z.files if k.startswith("param_")}
        if not np.array_equal(z["faces"], model.faces):
            raise ValueError("Saved body topology differs from the reference SMPL-X model")
    with np.load(folder / "camera.npz", allow_pickle=False) as z:
        timestamps = z["timestamps"]
        if not np.array_equal(z["frame_indices"], frames) or not np.isclose(z["fps"], fps):
            raise ValueError("Body and source camera timelines disagree")
    complete = json.loads((folder / "complete.json").read_text())
    n = len(frames)
    if (n < 1 or frames.shape != (n,) or frames.dtype.kind not in "iu"
            or np.any(np.diff(frames) <= 0) or timestamps.shape != (n,)
            or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0)
            or not np.isfinite(fps) or fps <= 0 or complete["num_frames"] != n
            or not np.isclose(complete["fps"], fps) or observed.shape != (n,)
            or observed.dtype != bool or vertices.shape != (n, 10475, 3)):
        raise ValueError("Invalid source geometry/timeline")
    valid_ids = np.flatnonzero(observed)
    if not len(valid_ids):
        raise ValueError("Selected body has no observed frames")
    if not np.isfinite(vertices[observed]).all():
        raise ValueError("Observed body contains nonfinite vertices")
    if any(len(v) != n or not np.isfinite(v[observed]).all() for v in params.values()):
        raise ValueError("Observed body contains invalid pose parameters")
    eyes = np.full((n, 2, 3), np.nan)
    c2b = np.full((n, 4, 4), np.nan)
    b2c = c2b.copy()
    eyes[observed], rotations, _ = model.evaluate({k: v[observed] for k, v in params.items()})
    c2b[observed], b2c[observed] = eye_transforms(eyes[observed], rotations)
    checks = valid_ids[np.unique(np.linspace(0, len(valid_ids) - 1, min(5, len(valid_ids))).astype(int))]
    error = model.check_vertices({k: v[checks] for k, v in params.items()}, vertices[checks])
    return dict(vertices=vertices, observed=observed, frame_indices=frames, timestamps=timestamps,
                fps=fps, eyes=eyes, ego_to_body=c2b, body_to_ego=b2c, mesh_check_error_m=error)


def identity(path):
    stat = path.stat()
    return dict(path=str(path.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def implementation_signature():
    paths = [Path(__file__), DATA / "ego_camera/geometry.py"]
    paths += [ROOT / name for name in (
        "EgoX/datasets/egoexo/render_views/renderers.py",
        "EgoX/datasets/egoexo/render_views/data.py",
        "EgoX/datasets/egoexo/body4d/render.py",
        "EgoX/datasets/egoexo/smplx_rendering/cameras.py",
        "EgoX/datasets/egohtr/smplx_rendering/render.py",
        "EgoX/datasets/egohtr/smplx_rendering/geometry.py",
        "EgoX/exo_mannequin/wireframe.py",
        "human_model_colorization/smplx_harmonic_vertex_colors.py")]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def verify_outputs(folder, report, ffprobe):
    from EgoX.datasets.egohtr.smplx_rendering.render import verify_video
    verify_video(folder / "body4d.mp4", report["num_frames"], report["image_hw"], report["fps"], ffprobe)
    for name in ("cameras.npz", "coverage.npz", "preview.png"):
        if not (folder / name).is_file() or not (folder / name).stat().st_size:
            raise ValueError(f"Missing output: {folder / name}")
    with np.load(folder / "cameras.npz", allow_pickle=False) as z:
        observed = z["observed"]
        c2b, b2c = z["ego_to_body"], z["body_to_ego"]
        if (len(observed) != report["num_frames"] or int(observed.sum()) != report["observed_frames"]
                or int(z["track_id"]) != report["track_id"]
                or not np.allclose(c2b[observed] @ b2c[observed], np.eye(4), atol=1e-6)
                or not np.allclose(c2b[observed, :3, 3], z["eye_centers_body"][observed].mean(axis=1))
                or not np.isnan(c2b[~observed]).all() or not np.isnan(b2c[~observed]).all()):
            raise ValueError("Output eye-camera validation failed")
    with np.load(folder / "coverage.npz", allow_pickle=False) as z:
        counts = z["rendered_pixels"]
        masks = np.unpackbits(z["mask_bits"], axis=-1, count=report["image_hw"][1], bitorder="little")
        if (not np.array_equal(counts, masks.sum(axis=(1, 2))) or np.any(counts[~observed])
                or int(np.count_nonzero(counts)) != report["nonempty_frames"]):
            raise ValueError("Output coverage validation failed")


def render_track(args, clip, track, model, resources, code):
    import cv2
    import torch
    from EgoX.datasets.egoexo.render_views.renderers import BODY_STYLE, smooth_render, video_writer
    from EgoX.datasets.egoexo.smplx_rendering.cameras import CameraRenderer

    source = args.body_root / clip
    folder = args.output_root / clip / f"track_{track}"
    folder.mkdir(parents=True, exist_ok=True)
    recipe = dict(schema="davis_ego_body_v1", clip=clip, track_id=track,
                  inputs=[identity(source / name) for name in ("body.npz", "camera.npz", "complete.json")],
                  model=identity(resources.body_args().body_model_root / "smplx/SMPLX_NEUTRAL.npz"),
                  segmentation=identity(resources.body_args().segmentation), implementation=code,
                  fov_deg=args.fov, size=args.size, style=BODY_STYLE, background_rgb=[255, 255, 255],
                  camera="eye midpoint and posed head rotation in Body4D coordinates",
                  scene_alignment=False, missing_body_policy="white frame; NaN camera; no interpolation")
    signature = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = folder / "complete.json"
        if marker.exists():
            report = json.loads(marker.read_text())
            if report["signature"] == signature:
                verify_outputs(folder, report, args.ffprobe)
                return dict(report, resumed=True, output=str(folder))
            raise ValueError(f"Completed output has different inputs/settings; choose a new output root: {folder}")
        data = load_track(source, track, model)
        n, observed = len(data["frame_indices"]), data["observed"]
        focal = args.size / (2 * np.tan(np.deg2rad(args.fov) / 2))
        K = np.array([[focal, 0, (args.size - 1) / 2], [0, focal, (args.size - 1) / 2], [0, 0, 1.]])
        hw = (args.size, args.size)
        support = np.ones(hw, bool)
        renderer = CameraRenderer(dict(model="pinhole", image_hw=hw, Ks=K[None], mask=support,
                                       distortion=None), resources.body_args())
        assets = resources.body4d_assets()
        camera = SimpleNamespace(wh=hw[::-1], n=n, fps=data["fps"])
        mask_bits = np.zeros((n, hw[0], (hw[1] + 7) // 8), np.uint8)
        counts = np.zeros(n, np.int64)
        white = np.full((*hw, 3), 255, np.uint8)
        preview, preview_i, best = white, 0, -1
        video = folder / "body4d.partial.mp4"
        with torch.inference_mode(), video_writer(video, camera, args.ffmpeg) as write:
            for i in range(n):
                frame = white.copy()
                if observed[i]:
                    rgb, cover = renderer.render(data["vertices"][i], data["body_to_ego"][i], assets)
                    alpha = cover[..., None].clip(0, 1)
                    frame = np.clip(frame * (1 - alpha) + rgb * alpha, 0, 255).astype(np.uint8)
                    frame = smooth_render(frame, support, (255, 255, 255), BODY_STYLE["smooth_sigma_px"])
                    mask = cover > 0
                    mask_bits[i] = np.packbits(mask, axis=-1, bitorder="little")
                    counts[i] = mask.sum()
                if counts[i] > best:
                    preview, preview_i, best = frame, i, counts[i]
                write(frame)
        video.replace(folder / "body4d.mp4")
        if not cv2.imwrite(str(folder / "preview.png"), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)):
            raise RuntimeError("Could not save render preview")
        np.savez_compressed(folder / "cameras.npz", schema="davis_ego_body_camera_v1", track_id=track,
                            body_to_ego=data["body_to_ego"], ego_to_body=data["ego_to_body"],
                            eye_centers_body=data["eyes"], intrinsics=K, image_hw=hw,
                            observed=observed, frame_indices=data["frame_indices"], timestamps=data["timestamps"],
                            fps=data["fps"], coordinate_system="Body4D source-camera meters; OpenCV axes",
                            camera_origin="eye midpoint", orientation="posed head; includes roll", scene_alignment=False)
        np.savez_compressed(folder / "coverage.npz", mask_bits=mask_bits, image_hw=hw,
                            rendered_pixels=counts, observed=observed, frame_indices=data["frame_indices"],
                            bitorder="little")
        report = dict(signature=signature, recipe=recipe, clip=clip, track_id=track, num_frames=n,
                      fps=data["fps"], image_hw=hw, observed_frames=int(observed.sum()),
                      missing_frames=data["frame_indices"][~observed].tolist(),
                      nonempty_frames=int(np.count_nonzero(counts)),
                      observed_out_of_view_frames=int(np.count_nonzero(observed & (counts == 0))),
                      mesh_check_error_m=data["mesh_check_error_m"], mesh_selection=assets.selection,
                      preview_frame=int(data["frame_indices"][preview_i]), preview_policy="largest visible body area")
        verify_outputs(folder, report, args.ffprobe)
        write_json(marker, report)
        return dict(report, resumed=False, output=str(folder))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selections", type=Path, default=DATA / "track_selection/selections/results_fov100_640/selections.json")
    p.add_argument("--body-root", type=Path, default=DATA / "body4d/results")
    p.add_argument("--output-root", type=Path, default=DATA / "ego_body/results_fov100_640")
    p.add_argument("--clips", nargs="+")
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--fov", type=float, default=100.)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    p.add_argument("--ffprobe", default=shutil.which("ffprobe") or "ffprobe")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.size < 2 or args.size % 2 or not 0 < args.fov < 180:
        p.error("Require even size >= 2 and 0 < FOV < 180")
    if not 0 <= args.shard_index < args.shard_count:
        p.error("Require 0 <= shard-index < shard-count")
    snapshot_bytes = args.selections.read_bytes()
    snapshot = json.loads(snapshot_bytes)
    tracks = select_tracks(snapshot, args.clips)[args.shard_index::args.shard_count]
    for clip, _ in tracks:
        for name in ("body.npz", "camera.npz", "complete.json"):
            if not (args.body_root / clip / name).is_file():
                raise FileNotFoundError(args.body_root / clip / name)
    print(f"Selected {len(tracks)} tracks, shard {args.shard_index}/{args.shard_count}", flush=True)
    if args.dry_run:
        print(json.dumps(tracks))
        return 0
    from EgoX.datasets.davis.ego_camera.geometry import HeadModel
    from EgoX.datasets.egoexo.render_views.renderers import Resources
    resources = Resources(args.device)
    model = HeadModel(resources.body_args().body_model_root / "smplx/SMPLX_NEUTRAL.npz")
    resources.body4d_assets()
    code = implementation_signature()
    args.output_root.mkdir(parents=True, exist_ok=True)
    snapshot_hash = hashlib.sha256(snapshot_bytes).hexdigest()
    write_json(args.output_root / f"selection_snapshot.{snapshot_hash[:12]}.json", snapshot)
    summary_path = args.output_root / f"summary.{os.getpid()}.json"
    summary = dict(selection_sha256=snapshot_hash, settings=vars(args), results=[])
    for i, (clip, track) in enumerate(tracks):
        start = time.monotonic()
        print(f"[{i + 1}/{len(tracks)}] {clip}/person {track}", flush=True)
        try:
            result = render_track(args, clip, track, model, resources, code)
            result = {k: v for k, v in result.items() if k not in ("recipe", "mesh_selection")}
            result["status"] = "complete"
        except Exception as exc:
            traceback.print_exc()
            result = dict(clip=clip, track_id=track, status="failed", error=str(exc))
        result["seconds"] = round(time.monotonic() - start, 2)
        summary["results"].append(result)
        write_json(summary_path, summary)
        print(f"  {result['status']} ({result['seconds']} s)", flush=True)
    summary["selection_unchanged"] = args.selections.read_bytes() == snapshot_bytes
    summary["complete"] = all(r["status"] == "complete" for r in summary["results"])
    write_json(summary_path, summary)
    print(f"Summary: {summary_path}", flush=True)
    return 0 if summary["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
