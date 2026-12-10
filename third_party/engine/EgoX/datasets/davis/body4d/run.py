"""Run SAM-Body4D on exactly the DAVIS videos marked valid in the review CSV."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "EgoX/datasets/davis"
sys.path.insert(0, str(ROOT))


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    tmp.replace(path)


def select_videos(reviews, input_root, clips=None):
    input_root = Path(input_root).resolve()
    with Path(reviews).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"filename", "path", "status"} <= set(reader.fieldnames or []):
            raise ValueError("Review CSV requires filename, path, and status columns")
        rows = list(reader)
    seen, valid = set(), []
    for row in rows:
        name = row["filename"]
        if name in seen or Path(name).name != name or Path(name).suffix.lower() != ".mp4":
            raise ValueError(f"Duplicate or invalid video filename: {name!r}")
        seen.add(name)
        if row["status"].strip().lower() != "valid":
            continue
        path = input_root / name
        if path.resolve() != Path(row["path"]).resolve() or path.resolve().parent != input_root:
            raise ValueError(f"Review/input-root path mismatch: {name}")
        if not path.is_file():
            raise FileNotFoundError(path)
        valid.append(path)
    valid.sort()
    if clips:
        requested = {Path(c).stem for c in clips}
        unknown = requested - {v.stem for v in valid}
        if unknown:
            raise ValueError(f"Requested clips are not valid reviewed videos: {sorted(unknown)}")
        valid = [v for v in valid if v.stem in requested]
    if not valid:
        raise ValueError("No valid reviewed videos selected")
    return valid


def probe(path, executable):
    result = subprocess.run([executable, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,nb_frames,r_frame_rate", "-of", "json", str(path)],
        check=True, capture_output=True, text=True)
    stream = json.loads(result.stdout)["streams"][0]
    numerator, denominator = map(float, stream["r_frame_rate"].split("/"))
    return dict(width=int(stream["width"]), height=int(stream["height"]),
                num_frames=int(stream["nb_frames"]), fps=numerator / denominator)


def signature(args, video):
    def stat(path):
        path = Path(path)
        s = path.stat()
        return [str(path.resolve()), s.st_size, s.st_mtime_ns]
    payload = dict(video=stat(video), settings={key: getattr(args, key) for key in
        ("body_batch_size", "person_score", "min_person_area", "max_people", "input_long_side", "preview_long_side")},
        checkpoints=[stat(args.sam_checkpoint_root / p) for p in
            ("sam3/sam3.pt", "sam-3d-body-dinov3/model.ckpt", "sam-3d-body-dinov3/model_config.yaml",
             "sam-3d-body-dinov3/assets/mhr_model.pt", "moge-2-vitl-normal/model.pt")],
        body_model=stat(args.body_model_root / "smplx/SMPLX_NEUTRAL.npz"))
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode())
    for path in [Path(__file__), Path(__file__).with_name("inference.py"), Path(__file__).with_name("selection.py"),
                 ROOT / "EgoX/datasets/demo/pi3x_body4d_josh/stages.py",
                 ROOT / "EgoX/datasets/demo/pi3x_body4d_josh/common.py",
                 ROOT / "sam_body4d/scripts/offline_app.py"]:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reviews", type=Path, default=DATA / "DAVIS/Videos/davis_reviews.csv")
    p.add_argument("--input-root", type=Path, default=DATA / "DAVIS/Videos/Full-Resolution")
    p.add_argument("--output-root", type=Path, default=DATA / "body4d/results")
    p.add_argument("--sam-checkpoint-root", type=Path, default=ROOT / "sam_body4d/cache_ckpts")
    p.add_argument("--body-model-root", type=Path, default=ROOT / "sam_body4d/body_models")
    p.add_argument("--clips", nargs="+")
    p.add_argument("--max-clips", type=int)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--body-batch-size", type=int, default=8)
    p.add_argument("--person-score", type=float, default=0.35)
    p.add_argument("--min-person-area", type=float, default=0.002)
    p.add_argument("--max-people", type=int, choices=(1, 2, 3), default=3,
                   help="Track up to this many largest people in the first qualifying detection frame")
    p.add_argument("--input-long-side", type=int, default=1920,
                   help="Maximum RGB dimension; all frames and aspect ratio are preserved")
    p.add_argument("--preview-long-side", type=int, default=1280)
    p.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    p.add_argument("--ffprobe", default=shutil.which("ffprobe") or "ffprobe")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    if not 0 <= args.shard_index < args.shard_count:
        p.error("Require 0 <= shard-index < shard-count")
    if min(args.body_batch_size, args.input_long_side, args.preview_long_side) < 1:
        p.error("Batch size and image sizes must be positive")
    if args.max_clips is not None and args.max_clips < 1:
        p.error("max-clips must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    videos = select_videos(args.reviews, args.input_root, args.clips)
    if args.max_clips:
        videos = videos[:args.max_clips]
    videos = videos[args.shard_index::args.shard_count]
    print(f"Selected {len(videos)} valid videos; shard {args.shard_index}/{args.shard_count}", flush=True)
    # Check all selected inputs and assets before loading any GPU models.
    plans = [dict(video=v, source=probe(v, args.ffprobe), signature=signature(args, v)) for v in videos]
    print(f"Total input frames: {sum(p['source']['num_frames'] for p in plans)}", flush=True)
    if args.dry_run:
        print(json.dumps(plans, indent=2, default=str))
        return 0

    os.environ.setdefault("MOMENTUM_ENABLED", "0")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from EgoX.datasets.davis.body4d.inference import Resources, infer, render, verify
    resources = Resources(args.device)
    resources.initialize()
    args.output_root.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_root / f"summary.shard{args.shard_index}.json"
    summary = dict(reviews=str(args.reviews), review_sha256=hashlib.sha256(args.reviews.read_bytes()).hexdigest(),
                   settings=vars(args), selected=[v.name for v in videos], results=[])
    write_json(summary_path, summary)
    for index, plan in enumerate(plans):
        video, fingerprint = plan["video"], plan["signature"]
        folder = args.output_root / video.stem
        folder.mkdir(exist_ok=True)
        start = time.monotonic()
        record = dict(video=video.name, output=str(folder))
        print(f"[{index + 1}/{len(plans)}] {video.name}", flush=True)
        with (folder / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                # Review labels may change while a long batch is running.
                current = select_videos(args.reviews, args.input_root)
                if video not in current:
                    record.update(status="no_longer_valid")
                    continue
                manifest = folder / "inference.json"
                cached = json.loads(manifest.read_text()) if manifest.exists() else None
                if cached and cached["signature"] != fingerprint and not args.overwrite:
                    raise RuntimeError("Cached settings/input changed; use --overwrite or a new output root")
                complete = folder / "complete.json"
                if not args.overwrite and complete.exists() and json.loads(complete.read_text())["signature"] == fingerprint:
                    details = verify(args, folder, plan["source"])
                    record.update(status="complete", resumed=True, **details)
                    continue
                # A failed rerun must never leave a stale completion marker.
                complete.unlink(missing_ok=True)
                if args.overwrite or not cached or cached["signature"] != fingerprint:
                    manifest.unlink(missing_ok=True)
                    infer(args, video, folder, resources, plan["source"])
                    write_json(manifest, dict(signature=fingerprint, source=plan["source"]))
                render(args, video, folder)
                details = verify(args, folder, plan["source"])
                write_json(complete, dict(signature=fingerprint, source=str(video), **details))
                (folder / "error.json").unlink(missing_ok=True)
                record.update(status="complete", **details)
            except BlockingIOError:
                record.update(status="locked", error="Another worker owns this clip")
            except Exception as exc:
                traceback.print_exc()
                record.update(status="failed", error=str(exc))
                write_json(folder / "error.json", dict(error=str(exc), traceback=traceback.format_exc()))
            finally:
                record["seconds"] = round(time.monotonic() - start, 2)
                summary["results"].append(record)
                write_json(summary_path, summary)
                resources.release_clip()
                print(f"  {record.get('status')}: {record['seconds']:.1f}s", flush=True)
    counts = {state: sum(r["status"] == state for r in summary["results"])
              for state in ("complete", "failed", "no_longer_valid", "locked")}
    print(json.dumps(counts), flush=True)
    return int(counts["failed"] > 0 or counts["locked"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
