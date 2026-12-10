#!/usr/bin/env python3
"""Render Ego-Exo4D-HM bodies and hands in every saved EgoExo camera setting."""

import argparse
from contextlib import ExitStack
import hashlib
import html
import json
from pathlib import Path
import shutil
import sys
import tempfile

import cv2
import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from EgoX.datasets.egohtr.smplx_rendering import geometry, render as shared
from EgoX.datasets.egoexo.pinhole_rectification import prepare_selected_clips as prepared
from EgoX.datasets.egoexo.smplx_rendering import body, cameras
from EgoX.datasets.nymeria_dataset.exo_visibility import workers
from EgoX.datasets.nymeria_dataset.smplx_rendering import colors

HERE = Path(__file__).resolve().parent
SCHEMA = "egoexo_smplh_render_v1"


def discover_clips(args):
    if not args.camera_root.is_dir():
        raise FileNotFoundError(args.camera_root)
    requested = set(args.clips or [])
    if requested:
        for key in requested:
            path = Path(key)
            if path.is_absolute() or len(path.parts) != 2 or any(p.startswith(".") for p in path.parts):
                raise ValueError(f"Expected TAKE/START_END: {key}")
        candidates = [args.camera_root / key for key in sorted(requested)]
    else:
        candidates = sorted(p.parent for p in args.camera_root.glob("*/*/metadata.json")
                            if not any(part.startswith(".") for part in p.relative_to(args.camera_root).parts))
    clips = []
    for directory in candidates:
        if args.takes and directory.parent.name not in args.takes:
            continue
        meta = shared.read_json(directory / "metadata.json")
        if meta.get("schema") == prepared.SCHEMA and meta.get("complete") is True:
            clips.append(directory)
        elif requested:
            raise ValueError(f"Requested clip is not a completed prepared export: {directory}")
    return clips if args.max_clips is None else clips[:args.max_clips]


def asset_paths(args):
    return [args.smplh_model, args.smplx_reference, args.segmentation,
            args.color_segmentation, args.color_transfer]


def identities(paths, optional=False):
    return {str(p): shared.file_identity(p) if p.is_file() else None if optional else shared.file_identity(p)
            for p in paths}


def input_signature(directory, args, meta, pairs):
    paths = [directory / "metadata.json"]
    for view, setting in pairs:
        source = directory / view / setting
        paths.extend(source / name for name in ("report.json", "intrinsics.txt", "extrinsics.txt",
                                               "valid_mask.png"))
        if not args.minimal_output:
            paths.extend(source / name for name in ("frame_000000.jpg", "video.mp4"))
        if setting == "fisheye":
            paths.append(source / "distortion.json")
    human = args.human_root / meta["take_name"] / body.FILENAME
    code = [Path(__file__), Path(body.__file__), Path(cameras.__file__), Path(geometry.__file__),
            Path(shared.__file__), Path(colors.__file__), Path(prepared.__file__), Path(workers.__file__),
            REPO_ROOT / "EgoX/datasets/egohtr/fisheye_camera.py",
            REPO_ROOT / "EgoX/exo_mannequin/wireframe.py",
            REPO_ROOT / "render_utils/colored_smplx.py", REPO_ROOT / "pi3/utils/ego_camera_utils.py",
            REPO_ROOT / "human_model_colorization/smplx_harmonic_vertex_colors.py"]
    settings = {k: getattr(args, k) for k in ("short_side", "antialias_scale", "style", "near",
                "wire_color", "wire_width", "overlay_alpha", "views", "settings", "exo_only", "no_hands", "minimal_output")}
    payload = dict(schema=SCHEMA, inputs=identities(paths), human=identities([human], optional=True),
                   assets=identities(asset_paths(args)), code={str(p): shared.sha256(p) for p in code},
                   settings=settings)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def outputs_match(destination, meta):
    minimal = meta.get("rendering", {}).get("minimal_output", False)
    required = set() if minimal else {"index.html"}
    names = (("body.mp4",) if minimal else
             ("body.mp4", "body_000000.jpg", "overlay_000000.jpg", "body_mask_000000.png",
              "report.json", "intrinsics.txt", "extrinsics.txt", "valid_mask.png"))
    for key, report in meta["cameras"].items():
        required.update(f"{key}/{name}" for name in names)
        if not minimal and report["camera_setting"] == "fisheye":
            required.add(f"{key}/distortion.json")
    if not meta["cameras"] or not required <= meta["outputs"].keys():
        return False
    return all(not Path(name).is_absolute() and ".." not in Path(name).parts
               and shared.file_identity(destination / name) == identity
               for name, identity in meta["outputs"].items())


def can_resume(destination, signature, *, exo_only=False):
    if signature is None:
        return False
    try:
        meta = shared.read_json(destination / "metadata.json")
        saved = meta.get("exo_refresh", {}).get("signature") if exo_only else meta.get("signature")
        return (meta.get("schema") == SCHEMA and meta.get("complete") is True
                and saved == signature and outputs_match(destination, meta))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def validate_exo_refresh(destination, directory, meta, pairs, *, minimal_output=False):
    """Accept legacy all-view manifests without claiming their inputs are current."""
    if not (destination / "metadata.json").is_file():
        raise ValueError(f"--exo-only requires existing completed renders: {destination}")
    prior = shared.read_json(destination / "metadata.json")
    if prior.get("rendering", {}).get("minimal_output", False) != minimal_output:
        raise ValueError("--exo-only requires the same output layout; use a full render to change --minimal-output")
    expected = dict(schema=SCHEMA, complete=True, source_clip=str(directory),
                    **{k: meta[k] for k in ("clip", "take_name", "take_uid", "split", "source_frame_numbers",
                                           "frame_range_inclusive", "num_frames", "fps", "length_unit", "extrinsics")})
    for key, value in expected.items():
        if prior.get(key) != value:
            raise ValueError(f"Existing renders disagree with --exo-only inputs: {key}")
    if not all(view.startswith("exo_") and f"{view}/{setting}" in prior["cameras"]
               for view, setting in pairs):
        raise ValueError("--exo-only requires existing outputs for every selected exo camera setting")
    if not outputs_match(destination, prior):
        raise ValueError(f"Existing rendered outputs are missing or changed: {destination}")
    return prior


def merge_exo_refresh(prior, current):
    result = dict(prior)
    if prior.get("signature") is not None:
        result["full_render_signature"] = prior["signature"]
    # Preserved ego outputs were not rendered with the new code/settings.
    result["signature"] = None
    result["exo_refresh"] = dict(signature=current["signature"], cameras=list(current["cameras"]),
                                 body=current["body"], rendering=current["rendering"])
    result["cameras"] = {**prior["cameras"], **current["cameras"]}
    old_body = dict(prior["body"])
    legacy_mesh = old_body.pop("mesh", None)
    old_body.pop("excluded_parts", None)
    old_body["views"] = {**{key.split("/")[0]: report.get("mesh", legacy_mesh)
                            for key, report in prior["cameras"].items()},
                         **old_body.get("views", {}), **current["body"]["views"]}
    hand_modes = {(report.get("mesh") or {}).get("hands_rendered",
                  current["body"]["hands_rendered"] if key in current["cameras"] else prior["body"].get("hands_rendered"))
                  for key, report in result["cameras"].items()}
    # A partial refresh can leave different hand visibility in different cameras.
    old_body["hands_rendered"] = hand_modes.pop() if len(hand_modes) == 1 else None
    result["body"] = old_body
    result["outputs"] = current["outputs"]
    return result


def write_camera(directory, camera):
    np.savetxt(directory / "intrinsics.txt", camera["Ks"].reshape(-1, 9), fmt="%.17g")
    np.savetxt(directory / "extrinsics.txt", camera["Es"].reshape(-1, 16), fmt="%.17g")
    shared.write_mask(directory / "valid_mask.png", camera["mask"])
    if camera["distortion"] is not None:
        shared.write_json(directory / "distortion.json", camera["distortion"])


def write_gallery(stage, reports):
    parts = ["<!doctype html><meta charset='utf-8'><title>EgoExo SMPL-H</title>",
             "<style>body{font-family:sans-serif;background:white;color:#222}section{display:inline-block;vertical-align:top;margin:12px}img,video{max-width:448px;max-height:448px}</style>",
             "<h1>EgoExo SMPL-H: body renders</h1>",
             "<p>Head and neck retained in exo views, removed and capped in ego views. White frames indicate missing/invalid poses or a body outside the camera. Overlays do not model scene occlusion.</p>"]
    for key in reports:
        safe = html.escape(key, quote=True)
        parts.append(f"<section><h2>{safe}</h2><video controls loop preload='none' poster='{safe}/body_000000.jpg' src='{safe}/body.mp4'></video><br><a href='{safe}/overlay_000000.jpg'><img src='{safe}/overlay_000000.jpg'></a></section>")
    (stage / "index.html").write_text("\n".join(parts))


def render_clip(stage, meta, human, targets, assets, args):
    vertices = {}
    valid_ids = np.flatnonzero(human["render_valid"])
    for start in range(0, len(valid_ids), 32):
        batch = valid_ids[start:start + 32]
        vertices.update(zip(batch.tolist(), assets.reconstruct(human, batch)))
    reports = {}
    for camera in targets:
        key = f"{camera['view']}/{camera['setting']}"
        directory = stage / key
        directory.mkdir(parents=True)
        view_assets = assets.by_view[camera["view"].split("_", 1)[0]] if assets else None
        renderer = cameras.CameraRenderer(camera, args) if vertices else None
        counts = []
        with shared.video_writer(directory / "body.mp4", camera["image_hw"], meta["fps"], args.ffmpeg) as write:
            for i in tqdm(range(meta["num_frames"]), desc=f"{meta['clip']} {key}", disable=args.no_progress):
                if i in vertices:
                    rgb, coverage = renderer.render(vertices[i], camera["Es"][i], view_assets)
                else:
                    rgb = np.zeros((*camera["image_hw"], 3), dtype=np.uint8)
                    coverage = np.zeros(camera["image_hw"], dtype=np.float32)
                display = shared.overlay_rgb(np.full_like(rgb, 255), rgb, coverage, 1.)
                write(display)
                counts.append(int(np.count_nonzero(coverage)))
                if i == 0 and not args.minimal_output:
                    source = cv2.imread(str(camera["source"] / "frame_000000.jpg"))
                    if source is None or source.shape[:2] != camera["source_hw"]:
                        raise ValueError(f"Invalid prepared RGB preview: {camera['source']}")
                    source = cv2.resize(cv2.cvtColor(source, cv2.COLOR_BGR2RGB), camera["image_hw"][::-1], interpolation=cv2.INTER_AREA)
                    source[~camera["mask"]] = 255
                    shared.write_rgb(directory / "body_000000.jpg", display)
                    shared.write_rgb(directory / "overlay_000000.jpg", shared.overlay_rgb(source, rgb, coverage, args.overlay_alpha))
                    shared.write_mask(directory / "body_mask_000000.png", coverage)
        shared.verify_video(directory / "body.mp4", meta["num_frames"], camera["image_hw"], meta["fps"], args.ffprobe)
        if not args.minimal_output:
            write_camera(directory, camera)
        report = dict(camera_setting=camera["setting"], camera_model=camera["model"],
                      source_report=str(camera["source"] / "report.json"),
                      image_size_wh=list(camera["image_hw"][::-1]), fps=meta["fps"], num_frames=meta["num_frames"],
                      intrinsics=camera["Ks"][0].tolist(), extrinsics="world_to_camera",
                      camera_axes="x right, y down, z forward; upright image", length_unit="meter",
                      mesh=view_assets.selection if view_assets else None,
                      render_valid=human["render_valid"].tolist(), frame_status=human["reasons"].tolist(),
                      rendered_body_pixels_per_frame=counts,
                      empty_visible_frames=[i for i, count in enumerate(counts) if human["render_valid"][i] and not count],
                      inverse_projection_max_error_px=renderer.inverse_error if renderer else None,
                      render_method="pinhole" if camera["model"] == "pinhole" else "covering_pinhole_then_fisheye_ray_remap")
        if args.minimal_output:
            report["source_camera"] = dict(directory=str(camera["source"]),
                                           image_size_wh=list(camera["source_hw"][::-1]),
                                           calibration_resize="pixel_center", valid_mask_resize="INTER_NEAREST_EXACT")
        else:
            shared.write_json(directory / "report.json", report)
        reports[key] = report
    if not args.minimal_output:
        write_gallery(stage, reports)
    return reports


def missing_human_skip(meta, human, args):
    if not args.skip_missing_human or human["render_valid"].any():
        return None
    return dict(clip=meta["clip"], status="skipped", reason="no_valid_human_frames",
                valid_body_frames=0, num_frames=meta["num_frames"],
                blank_reasons={r: int(np.count_nonzero(human["reasons"] == r))
                               for r in sorted(set(human["reasons"]))})


def process_clip(directory, args, cache):
    key = f"{directory.parent.name}/{directory.name}"
    destination = args.output_root / key
    with ExitStack() as locks:
        locks.enter_context(prepared.output_lock(args.output_root / ".clip_locks" / f"{key}.lock"))
        locks.enter_context(prepared.output_lock(args.camera_root / ".clip_locks" / f"{key}.lock", shared=True))
        meta = cameras.load_metadata(directory)
        human = body.load_human(args.human_root / meta["take_name"] / body.FILENAME, meta["source_frame_numbers"])
        skipped = missing_human_skip(meta, human, args)
        if skipped is not None:
            return skipped
        pairs = cameras.selected_settings(meta, args.views, args.settings)
        prior = (validate_exo_refresh(destination, directory, meta, pairs, minimal_output=args.minimal_output)
                 if args.exo_only else None)
        signature = input_signature(directory, args, meta, pairs)
        if args.resume and can_resume(destination, signature, exo_only=args.exo_only):
            return dict(clip=key, output=str(destination), status="skipped")
        if destination.exists():
            prior = shared.read_json(destination / "metadata.json")
            if prior.get("schema") != SCHEMA or prior.get("source_clip") != str(directory) or prior.get("clip") != key:
                raise ValueError(f"Refusing to replace unrelated outputs: {destination}")
            if not args.overwrite:
                raise FileExistsError(f"Stale/incomplete outputs exist; use --overwrite: {destination}")
        targets = [cameras.load_camera(directory, meta, *pair, args.short_side) for pair in pairs]
        assets = None
        if human["render_valid"].any():
            identity = dict(assets=identities(asset_paths(args)), style=args.style,
                            no_hands=args.no_hands, device=args.device)
            if cache.get("identity") != identity:
                cache["body"] = body.BodyAssets(args)
                cache["identity"] = identity
            assets = cache["body"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{destination.name}.render-", dir=destination.parent) as temporary:
            stage = Path(temporary) / "output"
            stage.mkdir()
            if args.exo_only:
                # Independent copies preserve contents/mtime and isolate staged writes.
                shutil.copytree(destination, stage, dirs_exist_ok=True)
                for view, setting in pairs:
                    shutil.rmtree(stage / view / setting)
            reports = render_clip(stage, meta, human, targets, assets, args)
            if args.exo_only and not args.minimal_output:
                write_gallery(stage, {**prior["cameras"], **reports})
            if input_signature(directory, args, meta, pairs) != signature:
                raise RuntimeError("Inputs changed during rendering; outputs were not installed")
            outputs = {str(p.relative_to(stage)): shared.file_identity(p) for p in sorted(stage.rglob("*"))
                       if p.is_file() and p != stage / "metadata.json"}
            manifest = {
                "schema": SCHEMA, "complete": True, "signature": signature, "source_clip": str(directory),
                **{k: meta[k] for k in ("clip", "take_name", "take_uid", "split", "source_frame_numbers",
                                       "frame_range_inclusive", "num_frames", "fps", "length_unit", "extrinsics")},
                "body": dict(model_type="smplh", gender="male", model=str(args.smplh_model),
                             source=human["source"], valid=human["render_valid"].tolist(),
                             frame_status=human["reasons"].tolist(), num_betas=16,
                             hand_pose="45 PCA coefficients per hand; SMPL-X basis and nonflat mean",
                             hands_rendered=not args.no_hands,
                             views={camera["view"]: reports[f"{camera['view']}/{camera['setting']}"]["mesh"]
                                    for camera in targets},
                             model_sha256=assets.model_sha256 if assets else None),
                "rendering": dict(style=args.style, short_side=args.short_side, antialias_scale=args.antialias_scale,
                                  minimal_output=args.minimal_output,
                                  background="white", near_m=args.near, wire_color_rgb=args.wire_color,
                                  wire_width_px=args.wire_width, scene_occlusion=False,
                                  colorization=assets.colorization if assets else None,
                                  video_encoding="libx264, CRF 18, fast, yuv420p, no audio"),
                "cameras": reports, "outputs": outputs}
            if args.exo_only:
                manifest = merge_exo_refresh(prior, manifest)
            shared.write_json(stage / "metadata.json", manifest)
            backup = Path(temporary) / "previous"
            if destination.exists():
                destination.rename(backup)
            try:
                stage.rename(destination)
            except BaseException:
                if backup.exists():
                    backup.rename(destination)
                raise
    return dict(clip=key, output=str(destination), status="rendered", cameras=len(targets),
                valid_body_frames=int(human["render_valid"].sum()), num_frames=meta["num_frames"])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-root", type=Path, default=HERE.parent / "pinhole_rectification/results")
    parser.add_argument("--human-root", type=Path, default=Path("data/egoexo/egoexo4d_hm"))
    parser.add_argument("--output-root", type=Path, default=HERE / "results_quad_wireframe")
    parser.add_argument("--smplh-model", type=Path, default=REPO_ROOT / "smplfitter/body_models/smplh16/male/model.npz")
    parser.add_argument("--smplx-reference", type=Path, default=colors.DEFAULT_MODEL,
                        help="Hand PCA/mean and harmonic color reference; geometry remains native SMPL-H")
    parser.add_argument("--segmentation", type=Path, default=REPO_ROOT / "sam_body4d/body_models/smpl_vert_segmentation.json")
    parser.add_argument("--color-segmentation", type=Path, default=colors.DEFAULT_SEGMENTATION)
    parser.add_argument("--color-transfer", type=Path, default=REPO_ROOT / "sam_body4d/body_models/model_transfer/smplx2smplh_deftrafo_setup.pkl")
    parser.add_argument("--clips", nargs="+", help="Exact TAKE/START_END prepared clip keys")
    parser.add_argument("--takes", nargs="+")
    parser.add_argument("--views", nargs="+", help="ego/exo groups or exact saved names, e.g. exo_cam01; default all")
    parser.add_argument("--exo-only", action="store_true",
                        help="Refresh existing exo renders while preserving ego and other unselected output files")
    parser.add_argument("--skip-missing-human", action="store_true",
                        help="Skip clips with no valid human poses in their source frame range; keep partially valid clips")
    parser.add_argument("--no-hands", action="store_true",
                        help="Remove hands and fingers in ego/exo views and cap the wrists; keep forearms")
    parser.add_argument("--minimal-output", action="store_true",
                        help="Write only body videos and clip metadata; reference source cameras and omit previews/camera copies")
    parser.add_argument("--settings", nargs="+", choices=cameras.SETTINGS, default=list(cameras.SETTINGS),
                        help="Render requested settings present in each view; exo has no pinhole_full")
    parser.add_argument("--short-side", "--image-size", type=int, default=448)
    parser.add_argument("--antialias-scale", type=int, default=2)
    parser.add_argument("--style", choices=("quad-wireframe", "shaded"), default="quad-wireframe")
    parser.add_argument("--wire-color", type=shared.rgb_color, default=(30, 30, 30))
    parser.add_argument("--wire-width", type=float, default=.5)
    parser.add_argument("--near", type=float, default=.03)
    parser.add_argument("--overlay-alpha", type=float, default=.65)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-clips", type=int)
    parser.add_argument("--num-workers", "--num_workers", type=int, default=1)
    parser.add_argument("--worker-id", "--worker_id", type=int, default=0)
    for flag in ("resume", "overwrite", "continue-on-error", "dry-run", "no-progress"):
        parser.add_argument("--" + flag, action="store_true")
    for binary in ("ffmpeg", "ffprobe"):
        parser.add_argument("--" + binary, default=shutil.which(binary) or f"/sw/contrib/forsyth-src/ffmpeg/bin/{binary}")
    args = parser.parse_args(argv)
    if args.exo_only:
        if args.views and any(view != "exo" and not view.startswith("exo_") for view in args.views):
            parser.error("--exo-only can only select exo views")
        args.views = args.views or ["exo"]
    try:
        workers.validate_worker(args.worker_id, args.num_workers)
    except ValueError as exc:
        parser.error(str(exc))
    if args.short_side < 16 or args.short_side % 2 or args.antialias_scale < 1:
        parser.error("short-side must be even and >=16; antialias-scale must be >=1")
    if not np.isfinite(args.near) or args.near <= 0 or not 0 <= args.overlay_alpha <= 1:
        parser.error("near must be positive and finite; overlay-alpha must be in [0,1]")
    if not np.isfinite(args.wire_width) or args.wire_width <= 0:
        parser.error("wire-width must be positive and finite")
    if args.max_clips is not None and args.max_clips < 1:
        parser.error("max-clips must be positive")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    for source in (args.camera_root, args.human_root):
        if args.output_root == source or source in args.output_root.parents or args.output_root in source.parents:
            parser.error("output-root must be separate from camera-root and human-root")
    if not args.human_root.is_dir():
        parser.error(f"human-root does not exist: {args.human_root}; refusing to classify a missing dataset as absent takes")
    for path in asset_paths(args):
        if not path.is_file():
            parser.error(f"Missing model asset: {path}")
    return args


def write_summary(args, results, selected, assigned):
    name = "batch_summary.json" if args.num_workers == 1 else f"batch_summary.worker_{args.worker_id:03d}_of_{args.num_workers:03d}.json"
    payload = dict(worker_id=args.worker_id, num_workers=args.num_workers, selected_clips=selected,
                   assigned_clips=assigned, partition=workers.PARTITION, results=results)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output_root, prefix=f".{name}.", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
    try:
        temporary.replace(args.output_root / name)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    args = parse_args(argv)
    selected = discover_clips(args)
    clips = [clip for clip in selected if workers.owner(clip, args.num_workers) == args.worker_id]
    print(f"Selected {len(selected)} prepared clips; worker {args.worker_id}/{args.num_workers}: {len(clips)} clips; short side {args.short_side}.", flush=True)
    cv2.setNumThreads(2)
    results, cache = [], {}
    with ExitStack() as locks:
        if not args.dry_run:
            locks.enter_context(prepared.output_lock(args.output_root / ".render.lock", shared=args.num_workers > 1))
            if args.num_workers > 1:
                locks.enter_context(prepared.output_lock(args.output_root / f".worker_{args.worker_id:03d}_of_{args.num_workers:03d}.lock"))
            write_summary(args, results, len(selected), len(clips))
            if clips:
                import torch
                torch.set_num_threads(2)
        for directory in tqdm(clips, desc=f"Worker {args.worker_id}: clips", disable=args.no_progress):
            try:
                if args.dry_run:
                    meta = cameras.load_metadata(directory)
                    human = body.load_human(args.human_root / meta["take_name"] / body.FILENAME, meta["source_frame_numbers"])
                    result = missing_human_skip(meta, human, args)
                    if result is None:
                        pairs = cameras.selected_settings(meta, args.views, args.settings)
                        if args.exo_only:
                            validate_exo_refresh(args.output_root / meta["clip"], directory, meta, pairs,
                                                 minimal_output=args.minimal_output)
                        for pair in pairs:
                            cameras.load_camera(directory, meta, *pair, args.short_side)
                        result = dict(clip=meta["clip"], status="validated", cameras=len(pairs), num_frames=meta["num_frames"],
                                      valid_body_frames=int(human["render_valid"].sum()),
                                      blank_reasons={r: int(np.count_nonzero(human["reasons"] == r)) for r in sorted(set(human["reasons"]) - {"valid"})})
                else:
                    result = process_clip(directory, args, cache)
            except Exception as exc:
                result = dict(clip=f"{directory.parent.name}/{directory.name}", status="failed", error=f"{type(exc).__name__}: {exc}")
                results.append(result)
                if not args.dry_run:
                    write_summary(args, results, len(selected), len(clips))
                if not args.continue_on_error:
                    raise
                tqdm.write(json.dumps(result))
                continue
            results.append(result)
            tqdm.write(json.dumps(result))
            if not args.dry_run:
                write_summary(args, results, len(selected), len(clips))
    counts = {status: sum(r["status"] == status for r in results) for status in ("rendered", "skipped", "validated", "failed")}
    print(f"Finished: {counts}", flush=True)
    return int(counts["failed"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
