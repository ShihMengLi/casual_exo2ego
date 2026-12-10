"""Full-sequence Pi3X for valid DAVIS clips with completed Body4D results."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from EgoX.datasets.davis.body4d.run import DATA, probe, select_videos, write_json


def eligible_videos(reviews, input_root, body_root, clips=None):
    selected, excluded = [], []
    for video in select_videos(reviews, input_root):
        folder = Path(body_root) / video.stem
        marker = folder / "complete.json"
        if not marker.is_file():
            excluded.append(video.name)
            continue
        data = json.loads(marker.read_text())
        if Path(data["source"]).resolve() != video.resolve():
            raise ValueError(f"Body4D source mismatch: {marker}")
        for name in ("body.npz", "camera.npz", "overlay.mp4"):
            if not (folder / name).is_file() or (folder / name).stat().st_size == 0:
                raise ValueError(f"Incomplete Body4D result: {folder / name}")
        selected.append(video)
    if clips:
        requested = {Path(c).stem for c in clips}
        unknown = requested - {v.stem for v in selected}
        if unknown:
            raise ValueError(f"Clips lack valid reviews/completed Body4D: {sorted(unknown)}")
        selected = [v for v in selected if v.stem in requested]
    if not selected:
        raise ValueError("No valid videos with completed Body4D outputs")
    return selected, excluded


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reviews", type=Path, default=DATA / "DAVIS/Videos/davis_reviews.csv")
    p.add_argument("--input-root", type=Path, default=DATA / "DAVIS/Videos/Full-Resolution")
    p.add_argument("--body-root", type=Path, default=DATA / "body4d/results")
    p.add_argument("--output-root", type=Path, default=DATA / "pi3x/results")
    cache = ROOT / "checkpoints/models--yyfz233--Pi3X"
    p.add_argument("--checkpoint", type=Path, default=cache / "snapshots" / (cache / "refs/main").read_text().strip())
    p.add_argument("--clips", nargs="+")
    p.add_argument("--manifest", type=Path, help="Frozen selection from batch.py")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--pixel-limit", type=int, default=255000)
    p.add_argument("--head-chunk-size", type=int, default=8)
    p.add_argument("--confidence-threshold", type=float, default=0.1)
    p.add_argument("--max-cloud-points", type=int, default=500000)
    p.add_argument("--ffprobe", default=shutil.which("ffprobe") or "ffprobe")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    if not 0 <= args.shard_index < args.shard_count:
        p.error("Require 0 <= shard-index < shard-count")
    if min(args.pixel_limit, args.head_chunk_size, args.max_cloud_points) < 1:
        p.error("Pixel limit, head chunk size and max cloud points must be positive")
    if not 0 <= args.confidence_threshold < 1:
        p.error("Require 0 <= confidence-threshold < 1")
    for name in ("config.json", "model.safetensors"):
        if not (args.checkpoint / name).is_file():
            p.error(f"Missing local checkpoint: {args.checkpoint / name}")
    return args


def plans_for(args):
    videos, excluded = eligible_videos(args.reviews, args.input_root, args.body_root, args.clips)
    if args.manifest:
        frozen = [Path(p["video"]) for p in json.loads(args.manifest.read_text())["plans"]]
        if not set(frozen) <= set(videos):
            raise ValueError("Frozen selection is no longer eligible")
        videos = frozen
    code = hashlib.sha256()
    for path in sorted((ROOT / "pi3/models").rglob("*.py")) + [
        ROOT / "pi3/utils/image_utils.py", ROOT / "pi3/utils/geometry.py",
        Path(__file__), Path(__file__).with_name("inference.py")]:
        code.update(str(path.relative_to(ROOT)).encode())
        code.update(path.read_bytes())
    settings = {k: getattr(args, k) for k in
                ("pixel_limit", "head_chunk_size", "confidence_threshold", "max_cloud_points")}
    weights = args.checkpoint / "model.safetensors"
    weight_stat = weights.stat()
    base = dict(settings=settings, code_sha256=code.hexdigest(), checkpoint=str(args.checkpoint.resolve()),
                weights_size=weight_stat.st_size, weights_mtime_ns=weight_stat.st_mtime_ns,
                model_config=(args.checkpoint / "config.json").read_text())
    plans = []
    for video in videos[args.shard_index::args.shard_count]:
        source = probe(video, args.ffprobe)
        marker = args.body_root / video.stem / "complete.json"
        body = json.loads(marker.read_text())
        if source["num_frames"] != body["num_frames"] or abs(source["fps"] - body["fps"]) > 1e-5:
            raise ValueError(f"Body4D frame count/fps mismatch: {video}")
        stat = video.stat()
        payload = dict(base, source=str(video), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
        fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        plans.append(dict(video=str(video), source=source, signature=fingerprint,
                          body4d_signature=body["signature"], provenance=payload))
    return plans, excluded


def main(argv=None):
    args = parse_args(argv)
    plans, excluded = plans_for(args)
    print(f"Selected {len(plans)} clips / {sum(p['source']['num_frames'] for p in plans)} frames; "
          f"excluded without Body4D success: {excluded}", flush=True)
    if args.dry_run:
        print(json.dumps(plans, indent=2))
        return 0
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from EgoX.datasets.davis.pi3x.inference import Resources, infer, export, verify
    args.output_root.mkdir(parents=True, exist_ok=True)
    run_dir = args.run_dir or args.output_root / "runs" / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{os.getpid()}")
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / f"summary.shard{args.shard_index}.json"
    summary = dict(pid=os.getpid(), settings=vars(args), selected=[p["video"] for p in plans], results=[])
    resources = Resources(args)
    write_json(summary_path, summary)
    for index, plan in enumerate(plans):
        video = Path(plan["video"])
        folder = args.output_root / video.stem
        folder.mkdir(exist_ok=True)
        record = dict(video=video.name, output=str(folder), num_frames=plan["source"]["num_frames"])
        start = time.monotonic()
        summary["current"] = video.name
        write_json(summary_path, summary)
        print(f"[{index + 1}/{len(plans)}] {video.name}", flush=True)
        with (folder / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                eligible_videos(args.reviews, args.input_root, args.body_root, [video.stem])
                manifest = folder / "inference.json"
                cached = json.loads(manifest.read_text()) if manifest.exists() else None
                if cached and cached["signature"] != plan["signature"] and not args.overwrite:
                    raise ValueError("Cached code/settings/input changed; use --overwrite or a new output root")
                complete = folder / "complete.json"
                if not args.overwrite and complete.exists():
                    if json.loads(complete.read_text())["signature"] != plan["signature"]:
                        raise ValueError("Completion signature changed; use --overwrite or a new output root")
                    details = verify(folder, plan["source"])
                    record.update(status="complete", resumed=True, **details)
                    continue
                complete.unlink(missing_ok=True)
                if args.overwrite or not cached:
                    manifest.unlink(missing_ok=True)
                    details = infer(args, video, folder, resources, plan["source"])
                    write_json(manifest, dict(plan, **details))
                export(args, video, folder)
                details = verify(folder, plan["source"])
                write_json(complete, dict(signature=plan["signature"], source=str(video), **details))
                (folder / "error.json").unlink(missing_ok=True)
                record.update(status="complete", resumed=False, **details)
            except BlockingIOError:
                record.update(status="locked")
            except Exception as exc:
                traceback.print_exc()
                record.update(status="failed", error=str(exc))
                write_json(folder / "error.json", dict(error=str(exc), traceback=traceback.format_exc()))
            finally:
                resources.release_temporaries()
                record["elapsed_seconds"] = round(time.monotonic() - start, 3)
                summary["results"].append(record)
                summary["current"] = None
                write_json(summary_path, summary)
                print(json.dumps(record), flush=True)
    return int(any(r["status"] != "complete" for r in summary["results"]))


if __name__ == "__main__":
    raise SystemExit(main())
