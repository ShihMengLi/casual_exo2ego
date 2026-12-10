#!/usr/bin/env python3
"""Estimate the Aria wearer from exo RGB and render independent left-eye views."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from EgoX.datasets.egoexo.body4d.geometry import project_ego_centers
from EgoX.datasets.egoexo.body4d.runtime import Runtime
from EgoX.datasets.egoexo.depth_estimation import adapter, depth_io
from EgoX.datasets.egoexo.pinhole_rectification import prepare_selected_clips as prepared
from EgoX.datasets.egoexo.smplx_rendering import cameras
from EgoX.datasets.egohtr.smplx_rendering import render as shared

HERE = Path(__file__).resolve().parent
SCHEMA = "egoexo_body4d_left_eye_v1"
PATH_ARGS = ("camera_root", "output_root", "sam_checkpoint_root", "body_model_root", "segmentation")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera-root", type=Path, default=HERE.parent / "pinhole_rectification/results")
    p.add_argument("--output-root", type=Path, default=HERE / "results")
    p.add_argument("--sam-checkpoint-root", type=Path, default=ROOT / "sam_body4d/cache_ckpts")
    p.add_argument("--body-model-root", type=Path, default=ROOT / "sam_body4d/body_models")
    p.add_argument("--segmentation", type=Path, default=ROOT / "sam_body4d/body_models/smplx_vert_segmentation.json")
    p.add_argument("--clips", nargs="+")
    p.add_argument("--takes", nargs="+")
    p.add_argument("--views", "--view", nargs="+", help="Explicit exo sources; bypass automatic selection")
    p.add_argument("--exo-selection", choices=("all", "caption-or-pi3x", "pi3x-coverage"), default="all",
                   help="Choose one exo per clip/ego using the selected-exo Pi3X runner's rule")
    p.add_argument("--depth-root", type=Path, default=HERE.parent / "depth_estimation/results_multi_exo_pi3x",
                   help="Saved Pi3X reference depths used only for automatic camera selection")
    p.add_argument("--completed-depth-only", action="store_true",
                   help="Select completed Pi3X references; full runs check only this worker's clips")
    p.add_argument("--caption-meta", nargs="+", type=Path,
                   default=[HERE.parent / "egoexo4D_caption" / f"meta_{split}.json"
                            for split in ("train", "seen", "unseen")])
    p.add_argument("--egos", nargs="+", help="Target ego names; default all prepared egos")
    p.add_argument("--settings", nargs="+", choices=cameras.SETTINGS, default=list(cameras.SETTINGS))
    p.add_argument("--source-size", type=int, default=672, help="Exo inference long edge; K resized with RGB")
    p.add_argument("--size", type=int, default=448, help="Ego output short side; matches MoGe's square ego views")
    p.add_argument("--body-batch-size", type=int, default=8)
    p.add_argument("--person-score", type=float, default=.4)
    p.add_argument("--min-person-area", type=float, default=.005)
    p.add_argument("--anchor-radius-fraction", type=float, default=.04,
                   help="Max distance from projected Aria camera to person mask / source long edge")
    p.add_argument("--ambiguity-margin-fraction", type=float, default=.01)
    p.add_argument("--eye-offset", nargs=3, type=float, default=[0., 0., 0.], metavar=("LEFT", "UP", "FORWARD"),
                   help="Offset from anatomical left-eye joint in SMPL-X head-local model units")
    p.add_argument("--style", choices=("quad-wireframe", "shaded"), default="quad-wireframe")
    p.add_argument("--wire-color", type=shared.rgb_color, default=(30, 30, 30))
    p.add_argument("--wire-width", type=float, default=.5)
    p.add_argument("--antialias-scale", type=int, default=2)
    p.add_argument("--near", type=float, default=.03)
    p.add_argument("--overlay-alpha", type=float, default=.5)
    p.add_argument("--ego-overlay-crf", type=int, default=18,
                   help="H.264 quality for ego_overlay.mp4 (0-51; higher is smaller/lower quality; 26 is moderate)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--stage", choices=("all", "body", "render-only"), default="all")
    p.add_argument("--max-clips", type=int)
    p.add_argument("--num-workers", "--num_workers", type=int, default=1)
    p.add_argument("--worker-id", "--worker_id", type=int, default=0)
    p.add_argument("--no-progress", action="store_true", help="Disable the overall per-worker clip progress bar")
    for flag in ("resume", "overwrite", "continue-on-error", "dry-run"):
        p.add_argument("--" + flag, action="store_true")
    for binary in ("ffmpeg", "ffprobe"):
        p.add_argument("--" + binary, default=shutil.which(binary) or f"/sw/contrib/forsyth-src/ffmpeg/bin/{binary}")
    args = p.parse_args(argv)
    if not 0 <= args.ego_overlay_crf <= 51:
        p.error("ego-overlay-crf must be between 0 and 51")
    if not 0 <= args.worker_id < args.num_workers:
        p.error("Require 0 <= worker-id < num-workers")
    if args.size < 16 or args.size % 2 or args.source_size < 16 or args.source_size % 2:
        p.error("size and source-size must be even and >=16")
    if args.body_batch_size < 1 or args.antialias_scale < 1 or (args.max_clips is not None and args.max_clips < 1):
        p.error("Batch size, antialias scale and max-clips must be positive")
    if not all(np.isfinite(v) for v in [*args.eye_offset, args.near, args.wire_width, args.anchor_radius_fraction,
                                       args.ambiguity_margin_fraction, args.min_person_area, args.person_score, args.overlay_alpha]):
        p.error("Numeric options must be finite")
    if not (0 < args.anchor_radius_fraction < 1 and 0 <= args.ambiguity_margin_fraction < args.anchor_radius_fraction
            and 0 < args.min_person_area < 1 and 0 <= args.person_score <= 1
            and 0 <= args.overlay_alpha <= 1 and args.near > 0 and args.wire_width > 0):
        p.error("Invalid selection/render thresholds")
    for key in PATH_ARGS:
        setattr(args, key, getattr(args, key).expanduser().resolve())
    args.depth_root = args.depth_root.expanduser().resolve()
    if args.completed_depth_only:
        if args.exo_selection == "all" or args.views:
            p.error("--completed-depth-only requires automatic exo selection")
        if not args.depth_root.is_dir():
            p.error(f"Reference depth root does not exist: {args.depth_root}")
    if args.exo_selection != "all" and not args.views:
        if args.output_root.is_relative_to(args.depth_root) or args.depth_root.is_relative_to(args.output_root):
            p.error("output-root must be separate from reference depths")
    if (args.output_root == args.camera_root or args.output_root in args.camera_root.parents
            or args.camera_root in args.output_root.parents):
        p.error("output-root must be separate from camera-root")
    if not args.camera_root.is_dir():
        p.error(f"Camera root does not exist: {args.camera_root}")
    for path in assets(args):
        if not path.is_file():
            p.error(f"Missing model asset: {path}")
    return args


def assets(args):
    return [args.sam_checkpoint_root / p for p in ("sam3/sam3.pt", "sam-3d-body-dinov3/model.ckpt",
            "sam-3d-body-dinov3/model_config.yaml", "sam-3d-body-dinov3/assets/mhr_model.pt")] + [
            args.body_model_root / "smplx/SMPLX_NEUTRAL.npz", args.segmentation]


def selected_views(meta, requested, prefix):
    available = sorted(v for v in meta["views"] if v.startswith(prefix + "_"))
    selected = available if requested is None else list(dict.fromkeys(requested))
    if not selected or any(v not in available or Path(v).name != v for v in selected):
        raise ValueError(f"Requested {prefix} views {selected} unavailable; available: {available}")
    return selected


def exo_choices(directory, meta, args, captions):
    """Choose sources before body inference; dry runs defer coverage rendering."""
    egos = selected_views(meta, args.egos, "ego")
    if args.views or args.exo_selection == "all":
        choices = [dict(source="manual" if args.views else "all", winner=view)
                   for view in selected_views(meta, args.views, "exo")]
        return {ego: choices for ego in egos}

    from EgoX.datasets.egoexo.ego_projection import adapter as projection_adapter
    from EgoX.datasets.egoexo.moge_relocalization import camera_selection

    key = f"{directory.parent.name}/{directory.name}"
    inputs = projection_adapter.load_inputs(args.depth_root / key, args.camera_root, args.size, args.source_size)
    inputs["egos"] = egos
    choice = (camera_selection.plan(inputs, captions) if args.exo_selection == camera_selection.MODE else
              dict(source="pi3x", reason="explicit_saved_pi3x_coverage_selection", candidate_views=inputs["views"]))
    inputs["selection_plan"] = choice
    if args.dry_run and "winner" not in choice:
        return {ego: [dict(choice)] for ego in egos}
    # Use the same coverage defaults as exo_depth_alignment, without loading Pi3X.
    coverage_args = camera_selection.projection.build_parser(diagnostics=False).parse_args([])
    for key in ("device", "size", "source_size", "ffmpeg", "no_progress"):
        setattr(coverage_args, key, getattr(args, key))
    selected = camera_selection.select(inputs, coverage_args)
    return {ego: [decision] for ego, decision in selected["preselected_exos"].items()}


def load_inputs(directory, ego, exo, args):
    meta = cameras.load_metadata(directory)
    cameras.selected_settings(meta, [exo], ["pinhole_crop"])
    pairs = cameras.selected_settings(meta, [ego], args.settings)
    report = shared.read_json(directory / exo / "pinhole_crop/report.json")
    wh = report["image_size_wh"]
    source = cameras.load_camera(directory, meta, exo, "pinhole_crop", min(wh))
    adapter.check_video(source["source"] / "video.mp4", wh, meta["num_frames"], meta["fps"])
    source_hw = source["image_hw"]
    # Use the same source grid rule as the MoGe pipeline, including portrait views.
    hw = tuple(max(1, round(d * args.source_size / max(source_hw))) for d in source_hw)
    source["Ks"] = adapter.resize_intrinsics(source["Ks"], source_hw, hw)
    source["mask"] = cv2.resize(source["mask"].astype(np.uint8), hw[::-1], interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    source["image_hw"] = hw
    targets = [cameras.load_camera(directory, meta, *pair, args.size) for pair in pairs]
    if any(not np.allclose(t["Es"], targets[0]["Es"], atol=1e-6) for t in targets):
        raise ValueError("Prepared ego settings disagree on upright axes/poses")
    exo_fisheye = cameras.load_camera(directory, meta, exo, "fisheye", args.size)
    if not np.allclose(exo_fisheye["Es"], source["Es"], atol=1e-6, rtol=0):
        raise ValueError("Prepared exo pinhole/fisheye axes or poses disagree")
    adapter.check_video(exo_fisheye["source"] / "video.mp4", list(exo_fisheye["source_hw"][::-1]),
                        meta["num_frames"], meta["fps"])
    uv, valid, local = project_ego_centers(source["Es"], targets[0]["Es"], source["Ks"], hw)
    # Keep calibrated inputs even without visible anchors. Inference records a
    # no_valid_camera_anchors skip and the renderer writes synchronized blanks.
    return dict(meta=meta, source=source, targets=targets, exo_fisheye=exo_fisheye,
                anchor_uv=uv, anchor_valid=valid, anchor_exo=local, ego=ego, exo=exo)


def signature(args, inputs, phase, inference_root):
    source, meta = inputs["source"], inputs["meta"]
    folders = [source["source"]]
    if phase == "render":
        folders += [t["source"] for t in inputs["targets"]]
        folders.append(inputs["exo_fisheye"]["source"])
    files = [args.camera_root / meta["clip"] / "metadata.json"]
    files += [folder / name for folder in folders for name in ("report.json", "intrinsics.txt", "extrinsics.txt", "valid_mask.png")]
    files += [source["source"] / "video.mp4"]
    files += [args.camera_root / meta["clip"] / inputs["ego"] / "fisheye/extrinsics.txt"]
    files += [t["source"] / "distortion.json" for t in inputs["targets"] if phase == "render" and t["model"] != "pinhole"]
    if phase == "inference":
        files += assets(args)
        options = ("source_size", "body_batch_size", "person_score", "min_person_area", "anchor_radius_fraction", "ambiguity_margin_fraction")
        code = ["inference.py", "human.py", "geometry.py", "run.py", "runtime.py"]
        external = ["EgoX/datasets/demo/pi3x_body4d_josh/stages.py", "EgoX/datasets/demo/pi3x_body4d_josh/common.py",
                    "EgoX/datasets/demo/ego_projection/camera.py", "sam_body4d/scripts/offline_app.py", "sam_body4d/configs/body4d.yaml"]
    else:
        files += [inference_root / "manifest.json", args.segmentation, args.body_model_root / "smplx/SMPLX_NEUTRAL.npz"]
        files += [t["source"] / "video.mp4" for t in inputs["targets"]]
        files += [inputs["exo_fisheye"]["source"] / name for name in ("video.mp4", "distortion.json")]
        options = ("source_size", "size", "settings", "eye_offset", "style", "wire_color", "wire_width", "antialias_scale", "near", "overlay_alpha", "ego_overlay_crf", "body_batch_size")
        code = ["render.py", "human.py", "geometry.py", "run.py", "runtime.py"]
        external = ["EgoX/datasets/egoexo/smplx_rendering/body.py", "EgoX/datasets/egohtr/smplx_rendering/render.py",
                    "EgoX/datasets/egohtr/smplx_rendering/geometry.py", "EgoX/exo_mannequin/wireframe.py",
                    "human_model_colorization/smplx_harmonic_vertex_colors.py", "render_utils/colored_smplx.py",
                    "EgoX/datasets/demo/pi3x_body4d_josh/common.py", "EgoX/datasets/demo/ego_projection/camera.py"]
    external += ["EgoX/datasets/egoexo/smplx_rendering/cameras.py", "EgoX/datasets/egoexo/depth_estimation/adapter.py",
                 "EgoX/datasets/egoexo/pinhole_rectification/prepare_selected_clips.py"]
    code_hashes = {str(p): shared.sha256(p) for p in [*[HERE / s for s in code], *[ROOT / s for s in external]]}
    # Only exact audited runner revisions may reuse a phase's existing outputs.
    # Any later, unlisted runner edit keeps its own hash and invalidates them.
    aliases = shared.read_json(HERE / "resume_compatibility.json").get(f"{phase}_runner_hashes", {})
    runner = str(HERE / "run.py")
    code_hashes[runner] = aliases.get(code_hashes[runner], code_hashes[runner])
    payload = dict(schema=SCHEMA, phase=phase, ego=inputs["ego"], exo=inputs["exo"],
                   files={str(p): shared.file_identity(p) for p in files},
                   code=code_hashes,
                   options={key: getattr(args, key) for key in options})
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def complete(folder, fingerprint, phase):
    try:
        m = shared.read_json(folder / "manifest.json")
        required = ({"human.npz", "masks.npz", "person.json", "camera_inputs.npz"} if phase == "inference"
                    else {"render.json", "exo_fisheye/exo_body.mp4", "exo_fisheye/exo_overlay.mp4"})
        if phase == "inference" and "body_skipped.json" in m["outputs"]:
            skipped = shared.read_json(folder / "body_skipped.json")
            if (skipped["body_inference"] != "skipped"
                    or skipped["skip_reason"] not in {"ambiguous_people", "anchor_track_disagreement", "no_valid_camera_anchors"}
                    or (folder / "human.npz").exists()):
                return False
            required = (required - {"human.npz"}) | {"body_skipped.json"}
        return (m["schema"] == SCHEMA and m["phase"] == phase and m["complete"] is True
                and m["signature"] == fingerprint and required <= m["outputs"].keys()
                and all(not Path(p).is_absolute() and ".." not in Path(p).parts
                        and shared.file_identity(folder / p) == identity for p, identity in m["outputs"].items()))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def run_phase(args, inputs, phase, pair_root, runtime):
    destination, inference_root = pair_root / phase, pair_root / "inference"
    fingerprint = signature(args, inputs, phase, inference_root)
    if args.resume and complete(destination, fingerprint, phase):
        print(f"  Resume {phase}: {destination}", flush=True)
        return "skipped"
    if destination.exists():
        prior = shared.read_json(destination / "manifest.json")
        if (prior.get("schema") != SCHEMA or prior.get("clip") != inputs["meta"]["clip"]
                or prior.get("ego") != inputs["ego"] or prior.get("exo") != inputs["exo"] or prior.get("phase") != phase):
            raise ValueError(f"Refusing to replace unrelated output: {destination}")
        if not args.overwrite:
            raise FileExistsError(f"Existing outputs need --overwrite: {destination}")
    pair_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{phase}-", dir=pair_root) as temp:
        temporary = Path(temp)
        stage = temporary / "output"
        stage.mkdir()
        print(f"  Running {phase}: {inputs['exo']} -> {inputs['ego']}", flush=True)
        runtime.execute(args, inputs, phase, stage, inference_root)
        if signature(args, inputs, phase, inference_root) != fingerprint:
            raise RuntimeError("Inputs changed while processing; refusing to install outputs")
        outputs = {str(p.relative_to(stage)): shared.file_identity(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        shared.write_json(stage / "manifest.json", dict(schema=SCHEMA, phase=phase, complete=True,
            signature=fingerprint, clip=inputs["meta"]["clip"], ego=inputs["ego"], exo=inputs["exo"],
            source_clip=str(args.camera_root / inputs["meta"]["clip"]),
            source_frame_numbers=inputs["meta"]["source_frame_numbers"], outputs=outputs))
        if not complete(stage, fingerprint, phase):
            raise RuntimeError("Worker did not produce the required outputs")
        backup = temporary / "previous"
        if destination.exists():
            destination.rename(backup)
        try:
            stage.rename(destination)
        except BaseException:
            if backup.exists():
                backup.rename(destination)
            raise
    return "completed"


def worker(path):
    """Compatibility entry point for a previously serialized single job."""
    job = json.loads(Path(path).read_text())
    args = argparse.Namespace(**job["args"])
    for key in PATH_ARGS:
        setattr(args, key, Path(getattr(args, key)))
    inputs = load_inputs(args.camera_root / job["clip"], job["ego"], job["exo"], args)
    Runtime(args.device).execute(args, inputs, job["phase"], Path(job["output"]), Path(job["inference_root"]))


def selected_clips(args, *, for_worker=False):
    print(f"Discovering prepared clips in {args.camera_root}", flush=True)
    clips = adapter.discover_clips(args.camera_root, args.clips, args.takes)
    print(f"Found {len(clips)} prepared clips", flush=True)
    # Ownership depends only on the clip key, so filtering and sharding commute.
    # Keep the global filtering order when --max-clips limits the ready dataset.
    sharded = for_worker and args.max_clips is None
    if sharded:
        clips = [p for p in clips if adapter.worker_owner(
            f"{p.parent.name}/{p.name}", args.num_workers) == args.worker_id]
    if getattr(args, "completed_depth_only", False):
        ready = []
        print(f"Checking {len(clips)} reference manifests"
              + (f" assigned to worker {args.worker_id}/{args.num_workers}" if sharded
                 else " before applying the dataset limit and worker assignment"), flush=True)
        with tqdm(clips, desc=f"Reference scan worker {getattr(args, 'worker_id', 0)}",
                  unit="clip", mininterval=1.0, dynamic_ncols=True, file=sys.stderr,
                  disable=getattr(args, "no_progress", False)) as progress:
            for directory in progress:
                key = directory.relative_to(args.camera_root)
                progress.set_postfix_str(key.as_posix(), refresh=False)
                path = args.depth_root / key / "metadata.json"
                if not path.is_file():
                    continue
                meta = adapter.read_json(path)
                if meta.get("complete") is True and meta.get("schema") == depth_io.SCHEMA:
                    ready.append(directory)
        print(f"Completed-depth-only: selected {len(ready)} of {len(clips)} prepared clips; "
              f"excluded {len(clips) - len(ready)} without completed Pi3X references", flush=True)
        if not ready and not sharded:
            raise ValueError("No completed Pi3X reference clips match the selection")
        clips = ready
    if args.max_clips is not None:
        clips = clips[:args.max_clips]
    if for_worker and not sharded:
        clips = [p for p in clips if adapter.worker_owner(
            f"{p.parent.name}/{p.name}", args.num_workers) == args.worker_id]
    return clips


def main(argv=None):
    args = parse_args(argv)
    cv2.setNumThreads(2)
    clips = selected_clips(args, for_worker=True)
    print(f"Body4D worker {args.worker_id}/{args.num_workers}: {len(clips)} assigned clips", flush=True)
    if not clips:
        print("No clips assigned to this worker.")
        return 0
    captions = None
    if args.exo_selection == "caption-or-pi3x" and not args.views:
        from EgoX.datasets.egoexo.moge_relocalization import camera_selection
        captions = camera_selection.load_captions(args.caption_meta)
    results = []
    runtime = Runtime(args.device)  # No CUDA/model loading until an uncached stage runs.
    counts = dict(done=0, resumed=0, failed=0)
    if args.dry_run:
        counts["validated"] = 0
    with ExitStack() as stack:
        # Keep stdout unwrapped: wandb patches stream.write during model imports.
        # DummyTqdmFile forwards that assignment and creates a recursive write loop.
        progress = stack.enter_context(tqdm(total=len(clips),
            desc=f"Body4D worker {args.worker_id}/{args.num_workers}", unit="clip",
            dynamic_ncols=True, file=sys.stderr, disable=args.no_progress))
        progress.set_postfix(counts, refresh=False)
        for directory in clips:
            key = f"{directory.parent.name}/{directory.name}"
            first_result, clip_resumed = len(results), True
            clip_finished = False
            try:
                with ExitStack() as locks:
                    if not args.dry_run:
                        locks.enter_context(prepared.output_lock(args.output_root / ".clip_locks" / f"{key}.lock"))
                        locks.enter_context(prepared.output_lock(args.camera_root / ".clip_locks" / f"{key}.lock", shared=True))
                    meta = cameras.load_metadata(directory)
                    for ego, choices in exo_choices(directory, meta, args, captions).items():
                        for choice in choices:
                            if "winner" not in choice:
                                print(f"{key}: {ego}; exo selection requires saved Pi3X coverage in a full run", flush=True)
                                results.append(dict(clip=key, ego=ego, status="selection-pending", selection=choice))
                                continue
                            exo = choice["winner"]
                            try:
                                inputs = load_inputs(directory, ego, exo, args)
                                print(f"{key}: {exo} -> {ego}; projected camera inside {int(inputs['anchor_valid'].sum())}/{meta['num_frames']} frames", flush=True)
                                if args.dry_run:
                                    results.append(dict(clip=key, ego=ego, exo=exo, status="validated", selection=choice))
                                    continue
                                pair_root = args.output_root / key / ego / f"from_{exo}"
                                if args.stage == "render-only":
                                    fingerprint = signature(args, inputs, "inference", pair_root / "inference")
                                    if not complete(pair_root / "inference", fingerprint, "inference"):
                                        raise ValueError("render-only requires matching completed inference; run --stage all first")
                                else:
                                    if run_phase(args, inputs, "inference", pair_root, runtime) != "skipped":
                                        clip_resumed = False
                                if args.stage != "body":
                                    if run_phase(args, inputs, "render", pair_root, runtime) != "skipped":
                                        clip_resumed = False
                                results.append(dict(clip=key, ego=ego, exo=exo, status="completed", output=str(pair_root), selection=choice))
                            except Exception as exc:
                                results.append(dict(clip=key, ego=ego, exo=exo, status="failed", error=str(exc)))
                                tqdm.write(f"FAILED {key} {exo} -> {ego}: {exc}", file=sys.stderr)
                                if not args.continue_on_error:
                                    raise
                    clip_finished = True
            except Exception as exc:
                if not results or results[-1].get("status") != "failed" or results[-1].get("clip") != key:
                    results.append(dict(clip=key, status="failed", error=str(exc)))
                clip_finished = True
                if not args.continue_on_error:
                    if not args.dry_run:
                        shared.write_json(args.output_root / f"summary.worker_{args.worker_id:03d}.json", results)
                    raise
            finally:
                if clip_finished:
                    if any(r["status"] == "failed" for r in results[first_result:]):
                        counts["failed"] += 1
                    elif args.dry_run:
                        counts["validated"] += 1
                    elif clip_resumed:
                        counts["resumed"] += 1
                    else:
                        counts["done"] += 1
                    progress.set_postfix(counts, refresh=False)
                    progress.update(1)
            if not args.dry_run:
                shared.write_json(args.output_root / f"summary.worker_{args.worker_id:03d}.json", results)
    print(json.dumps(results, indent=2))
    return int(any(r["status"] == "failed" for r in results))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker-job":
        worker(sys.argv[2])
    else:
        raise SystemExit(main())
