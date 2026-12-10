#!/usr/bin/env python3
"""Prepare three camera settings and validity masks for each completed EgoHTR clip."""

import hashlib
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import sys

import cv2
import numpy as np
from tqdm import tqdm
from tqdm.contrib import DummyTqdmFile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from EgoX.datasets.egohtr.pinhole_rectification import boundary, rectify


def discover_clips(root):
    """Accept a dataset root, a sequence directory, or one clip; do not scan results."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Input directory does not exist: {root}")
    if (root / "metadata.json").is_file():
        paths = [root / "metadata.json"]
    else:
        paths = sorted(set(root.glob("[0-9]*_[0-9]*/metadata.json"))
                       | set(root.glob("*/[0-9]*_[0-9]*/metadata.json")))
    clips = []
    for path in paths:
        metadata = json.loads(path.read_text())
        if metadata.get("complete") and metadata.get("camera_model") == "FISHEYE624":
            clips.append(path.parent.resolve())
    if not clips:
        raise ValueError(f"No completed EgoHTR FISHEYE624 clips found in {root}")
    return sorted(set(clips))


def file_identity(path):
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def settings(args):
    keys = ("views", "width", "height", "samples", "analysis_edge", "fov_search_edge", "percentile",
            "dark_threshold", "boundary_model", "margin_fraction", "write_videos", "debug_images", "ffmpeg", "ego_support")
    return {key: getattr(args, key) for key in keys}


def implementation_signature():
    digest = hashlib.sha256()
    for module in (rectify, boundary):
        digest.update(Path(module.__file__).read_bytes())
    digest.update((rectify.HERE.parent / "fisheye_camera.py").read_bytes())
    digest.update(f"numpy={np.__version__};opencv={cv2.__version__}".encode())
    return digest.hexdigest()


def input_signature(clip, args, implementation):
    files = [clip / "metadata.json"]
    for view in args.views:
        files.extend(clip / f"{view}{suffix}" for suffix in
                     (".mp4", "_distortion.json", "_intrinsics.txt", "_extrinsics.txt"))
    values = {"source_clip": str(clip), "settings": settings(args), "implementation": implementation,
              "inputs": {path.name: file_identity(path) for path in files}}
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def can_resume(destination, clip, signature):
    """Only completed outputs with the same settings/input identities may be skipped."""
    try:
        state = json.loads((destination / "batch_state.json").read_text())
        metadata = json.loads((destination / "metadata.json").read_text())
        if (metadata.get("schema") != rectify.SCHEMA or not metadata.get("complete")
                or metadata.get("source_clip") != str(clip) or state.get("signature") != signature):
            return False
        outputs = state["outputs"]
        if not outputs or "metadata.json" not in outputs or "index.html" not in outputs:
            return False
        for name, identity in outputs.items():
            path = Path(name)
            if path.is_absolute() or ".." in path.parts:
                return False
            if identity["size"] <= 0 or file_identity(destination / path) != identity:
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def save_state(destination, signature, args):
    outputs = {str(path.relative_to(destination)): file_identity(path)
               for path in sorted(destination.rglob("*")) if path.is_file()}
    state = {"signature": signature, "settings": settings(args), "outputs": outputs}
    temporary = destination / ".batch_state.tmp.json"
    rectify.write_json(temporary, state)
    temporary.replace(destination / "batch_state.json")


def clip_arguments(clip, args):
    arguments = [str(clip), "--output-root", str(args.output_root), "--views", *args.views]
    for key, value in settings(args).items():
        if key in ("views", "write_videos", "debug_images"):
            continue
        arguments += ["--" + key.replace("_", "-"), str(value)]
    if args.write_videos:
        arguments.append("--write-videos")
    if args.debug_images:
        arguments.append("--debug-images")
    if args.overwrite:
        arguments.append("--overwrite")
    return arguments


def build_parser():
    parser = rectify.build_parser()
    parser.description = __doc__
    parser.set_defaults(output_root=rectify.HERE / "results" / "all_views")
    parser.add_argument("--resume", action="store_true", help="Skip completed outputs when inputs, settings, and saved files still match")
    parser.add_argument("--continue-on-error", action="store_true", help="Record failures and process remaining clips; exit nonzero if any failed")
    parser.add_argument("--max-clips", type=int, help="Limit the sorted clip selection for a pilot run")
    parser.add_argument("--dry-run", action="store_true", help="List the selection without decoding videos or writing outputs")
    parser.add_argument("--no-progress", action="store_true", help="Hide the progress bar for plain-text logs")
    # Preserve the single-clip argument name so its option parser remains reusable.
    for action in parser._actions:
        if action.dest == "clip":
            action.help = "EgoHTR dataset root, sequence directory, or one exported subclip"
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    rectify.validate_args(parser, args)
    if args.max_clips is not None and args.max_clips < 1:
        parser.error("--max-clips must be positive")
    root = args.clip.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    clips = discover_clips(root)
    if args.max_clips:
        clips = clips[:args.max_clips]
    print(f"Selected {len(clips)} clips across {len({p.parent for p in clips})} sequences; "
          f"views: {', '.join(args.views)}; output: {args.output_root}", flush=True)
    if args.dry_run:
        for clip in clips[:10]:
            print(clip)
        if len(clips) > 10:
            print(f"... and {len(clips) - 10} more clips")
        return 0

    summary = {"input_root": str(root), "output_root": str(args.output_root),
               "settings": settings(args), "selected_clips": len(clips),
               "processed": [], "skipped": [], "failed": []}
    implementation = implementation_signature()
    with tqdm(total=len(clips), desc="EgoHTR", unit="clip", dynamic_ncols=True,
              bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}{postfix}]",
              file=sys.stdout, disable=args.no_progress) as progress:
        progress.set_postfix_str("ok=0, skip=0, fail=0", refresh=False)
        # Print diagnostics above the bar, including messages from the single-clip tool.
        with redirect_stdout(DummyTqdmFile(sys.stdout)), redirect_stderr(DummyTqdmFile(sys.stderr)):
            for index, clip in enumerate(clips, 1):
                destination = args.output_root / clip.parent.name / clip.name
                print(f"[{index}/{len(clips)}] {clip.parent.name}/{clip.name}", flush=True)
                try:
                    signature = input_signature(clip, args, implementation)
                    if args.resume and can_resume(destination, clip, signature):
                        print("  Resume: verified saved file identities; skipping", flush=True)
                        summary["skipped"].append(str(clip))
                        continue
                    code = rectify.main(clip_arguments(clip, args))
                    if code:
                        raise RuntimeError(f"Rectification returned exit code {code}")
                    # An input changed while it was being read: do not mark it resumable.
                    if input_signature(clip, args, implementation) != signature:
                        raise RuntimeError("Source files changed during processing; rerun this clip")
                    save_state(destination, signature, args)
                    summary["processed"].append(str(clip))
                except (Exception, SystemExit) as error:
                    message = f"{type(error).__name__}: {error}"
                    print(f"  FAILED: {message}", flush=True)
                    summary["failed"].append({"clip": str(clip), "error": message})
                    if not args.continue_on_error:
                        break
                finally:
                    counts = {key: len(summary[key]) for key in ("processed", "skipped", "failed")}
                    progress.set_postfix_str(
                        f"ok={counts['processed']}, skip={counts['skipped']}, fail={counts['failed']}",
                        refresh=False)
                    progress.update(sum(counts.values()) - progress.n)
    args.output_root.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_root / "batch_summary.json"
    rectify.write_json(summary_path, summary)
    print(f"Finished: {len(summary['processed'])} processed, {len(summary['skipped'])} skipped, "
          f"{len(summary['failed'])} failed. Summary: {summary_path}", flush=True)
    return int(bool(summary["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
