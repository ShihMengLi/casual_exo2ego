#!/usr/bin/env python3
"""Render calibrated EgoHTR bodies: head visible in exo, hidden in ego; no hands."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import html
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from EgoX.datasets.egohtr.exo_visibility import adapter
from EgoX.datasets.egohtr.fisheye_camera import PARAMETER_ORDER, fisheye_intrinsics
from EgoX.datasets.egohtr.pinhole_rectification.rectify_dataset import discover_clips
from EgoX.datasets.egohtr.smplx_rendering import geometry

HERE = Path(__file__).resolve().parent
SCHEMA = "egohtr_smplx_render_v1"
VIEWS = ("ego_cam0", "exo_cam0")
SETTINGS = ("fisheye", "pinhole_full", "pinhole_crop")
DEFAULT_CAMERAS = HERE.parent / "pinhole_rectification/results/all_views"


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_rgb(path, image):
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Could not save {path}")


def write_mask(path, mask):
    if not cv2.imwrite(str(path), np.rint(np.asarray(mask)*255).astype(np.uint8)):
        raise RuntimeError(f"Could not save {path}")


def file_identity(path):
    stat = Path(path).stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rgb_color(value):
    try:
        rgb = tuple(int(c) for c in value.split(","))
        if len(rgb) != 3 or min(rgb) < 0 or max(rgb) > 255:
            raise ValueError
        return rgb
    except ValueError:
        raise argparse.ArgumentTypeError("Use three RGB integers from 0 to 255, e.g. 185,185,185")


def body_wire_edges(reference_vertices, retained_faces, closed_faces):
    """Infer the body's display quads; preserve cut outlines and cap triangles."""
    from EgoX.exo_mannequin.wireframe import quad_edge_mask

    if not np.array_equal(closed_faces[:len(retained_faces)], retained_faces):
        raise ValueError("Capped mesh must preserve the retained body faces in order")
    body_edges, pairs = quad_edge_mask(reference_vertices, retained_faces)
    edges = np.ones((len(closed_faces), 3), dtype=bool)
    edges[:len(retained_faces)] = body_edges
    return edges, {"inferred_quad_pairs": pairs, "unpaired_body_triangles": len(retained_faces)-2*pairs,
                   "cap_triangles": len(closed_faces)-len(retained_faces),
                   "method": "exo_mannequin.quad_edge_mask on retained reference-pose body",
                   "cap_edges": "all visible; no pairing across the cut boundaries"}


def build_body_view_assets(faces, reference, colors, segmentation, view, style, *, include_hands=False):
    """Prepare independent watertight display topology for one camera view."""
    if view not in geometry.VIEW_EXCLUDED_PARTS:
        raise ValueError(f"Unsupported body view: {view}")
    excluded = geometry.VIEW_EXCLUDED_PARTS[view]
    if include_hands:
        excluded = tuple(part for part in excluded if part not in geometry.HAND_PARTS)
    selected, keep = geometry.select_body_faces(faces, segmentation, len(colors), excluded_parts=excluded)
    closed, closure = geometry.cap_body_mesh(selected, reference)
    selection = {"excluded_parts": list(excluded), "head_rendered": "head" not in excluded,
                 "neck_rendered": "neck" not in excluded, "original_faces": len(faces),
                 "retained_faces": len(selected), "retained_vertices": int(keep.sum()),
                 "cut_policy": "Remove excluded parts and seal all open boundaries using existing vertices",
                 "closure": closure}
    edge_mask = None
    if style == "quad-wireframe":
        edge_mask, wire_info = body_wire_edges(reference, selected, closed)
        selection["wireframe"] = wire_info
    return SimpleNamespace(faces=closed, colors=colors, edge_mask=edge_mask, selection=selection)


def load_target(clip, prepared, meta, view, setting, image_hw):
    directory = prepared / view / setting
    report = read_json(directory / "report.json")
    model = "FISHEYE624" if setting == "fisheye" else "pinhole"
    if report.get("camera_setting") != setting or report.get("camera_model") != model:
        raise ValueError(f"Unexpected camera setting/model in {directory}")
    if Path(report["source_video"]).resolve() != (clip / f"{view}.mp4").resolve():
        raise ValueError(f"Camera report refers to another source video: {directory}")
    n = meta["num_frames"]
    Ks = np.loadtxt(directory / "intrinsics.txt").reshape(n, 3, 3)
    Es = np.loadtxt(directory / "extrinsics.txt").reshape(n, 4, 4)
    source_Es = np.loadtxt(clip / f"{view}_extrinsics.txt").reshape(n, 4, 4)
    valid = adapter.camera_validity(Es, meta["views"][view], n, view)
    if (not valid.all() or not np.allclose(Es, source_Es, rtol=0, atol=1e-7)
            or not np.isfinite(Ks).all() or np.any(Ks[:, [0, 1], [0, 1]] <= 0)
            or not np.allclose(Ks[:, 2], [0, 0, 1]) or np.any(Ks[:, [0, 1], [1, 0]] != 0)
            or not np.allclose(Ks, report["intrinsics"], rtol=0, atol=1e-7)):
        raise ValueError(f"Camera poses/intrinsics disagree with the source/report: {directory}")
    source_distortion = read_json(clip / f"{view}_distortion.json")
    source_params = np.asarray([row["projection_params"] for row in source_distortion["frames"]])
    if (source_distortion.get("model") != "FISHEYE624"
            or source_distortion.get("parameter_order") != PARAMETER_ORDER
            or [row["source_frame_id"] for row in source_distortion["frames"]] != meta["source_frame_ids"]
            or source_params.shape != (n, 15) or not np.isfinite(source_params).all()
            or not np.allclose(source_params, report["source_projection_params"], atol=1e-7, rtol=0)
            or source_distortion["image_size_wh"] != report["source_image_size_wh"]
            or source_distortion["image_size_wh"] != meta["views"][view]["image_size_wh"]):
        raise ValueError(f"Prepared/source fisheye calibration or timeline disagree: {directory}")
    native_hw = tuple(report["output_image_size_wh"][::-1])
    mask = cv2.imread(str(directory / "valid_mask.png"), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != native_hw or not np.isin(mask, [0, 255]).all():
        raise ValueError(f"Missing or incompatible binary valid mask: {directory}")
    mask = cv2.resize(mask, image_hw[::-1], interpolation=cv2.INTER_NEAREST_EXACT) == 255
    if not mask.any() or (setting == "pinhole_crop" and not mask.all()):
        raise ValueError(f"Unexpected camera validity mask: {directory}")
    params = None
    if setting == "fisheye":
        distortion = read_json(directory / "distortion.json")
        records = distortion["frames"]
        if (distortion.get("model") != model or distortion.get("parameter_order") != PARAMETER_ORDER
                or distortion["image_size_wh"] != list(native_hw[::-1])
                or [row["source_frame_id"] for row in records] != meta["source_frame_ids"]):
            raise ValueError(f"Fisheye timeline/calibration mismatch: {directory}")
        params = np.asarray([row["projection_params"] for row in records], dtype=np.float64)
        if (params.shape != (n, 15) or not np.isfinite(params).all()
                or not np.allclose(params, report["projection_params"], atol=1e-7, rtol=0)
                or not np.allclose(params, geometry.resize_fisheye(
                    source_params, source_distortion["image_size_wh"][::-1], native_hw), atol=1e-7, rtol=0)
                or not np.allclose(Ks, np.stack([fisheye_intrinsics(p) for p in params]), atol=1e-7, rtol=0)):
            raise ValueError(f"Fisheye parameters disagree with intrinsics: {directory}")
        params = geometry.resize_fisheye(params, native_hw, image_hw)
    return {"view": view, "setting": setting, "report": report, "directory": directory,
            "Ks": geometry.resize_intrinsics(Ks, native_hw, image_hw), "Es": Es,
            "params": params, "mask": mask, "image_hw": image_hw}


def load_inputs(clip, args):
    meta, human, valid, _ = adapter.load_inputs(clip, args.views[0])
    if not valid.all() or not meta.get("camera_axes", "").startswith("opencv:"):
        raise ValueError("Expected valid SMPL-X frames and upright OpenCV camera axes")
    prepared = args.camera_root / clip.parent.name / clip.name
    camera_meta = read_json(prepared / "metadata.json")
    if (camera_meta.get("schema") != "egohtr_pinhole_rectification_v1"
            or not camera_meta.get("complete") or Path(camera_meta["source_clip"]).resolve() != clip):
        raise ValueError(f"Expected completed camera preparation for {clip}")
    for key in ("num_frames", "fps", "source_frame_ids", "timestamps_ns", "world_frame", "length_unit", "extrinsics"):
        if meta[key] != camera_meta.get(key):
            raise ValueError(f"Prepared/source {key} disagree: {clip}")
    cameras = [load_target(clip, prepared, meta, v, s, (args.image_size, args.image_size))
               for v in args.views for s in args.settings]
    return meta, human, cameras, prepared


def input_signature(clip, prepared, model, args):
    paths = [clip / "metadata.json", clip / "human_pose0.npz", prepared / "metadata.json",
             model, args.segmentation]
    for view in args.views:
        paths.extend(clip / f"{view}{suffix}" for suffix in
                     (".mp4", "_intrinsics.txt", "_extrinsics.txt", "_distortion.json"))
        for setting in args.settings:
            paths.extend(prepared / view / setting / name for name in
                         ("report.json", "intrinsics.txt", "extrinsics.txt", "valid_mask.png"))
            if setting == "fisheye":
                paths.append(prepared / view / setting / "distortion.json")
    code = [Path(__file__), Path(geometry.__file__), Path(adapter.__file__),
            HERE.parent / "fisheye_camera.py", REPO_ROOT / "render_utils/colored_smplx.py",
            REPO_ROOT / "pi3/utils/ego_camera_utils.py",
            REPO_ROOT / "human_model_colorization/smplx_harmonic_vertex_colors.py"]
    if args.style == "quad-wireframe":
        code.append(REPO_ROOT / "EgoX/exo_mannequin/wireframe.py")
    settings = {k: getattr(args, k) for k in ("views", "settings", "image_size", "antialias_scale", "near", "overlay_alpha",
                                            "style", "color", "wire_color", "wire_width")}
    payload = {"inputs": {str(p): file_identity(p) for p in paths}, "settings": settings,
               "implementation": {str(p): sha256(p) for p in code}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def can_resume(destination, signature):
    try:
        meta = read_json(destination / "metadata.json")
        outputs = meta["outputs"]
        if meta.get("schema") != SCHEMA or not meta.get("complete") or meta.get("signature") != signature:
            return False
        if not outputs or "index.html" not in outputs:
            return False
        for name, identity in outputs.items():
            p = Path(name)
            if p.is_absolute() or ".." in p.parts or file_identity(destination / p) != identity:
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


class BodyAssets:
    def __init__(self, path, segmentation, device, *, style="shaded", color=None, views=VIEWS):
        from human_model_colorization.smplx_harmonic_vertex_colors import compute_smplx_harmonic_vertex_colors

        self.model_sha256 = sha256(path)
        self.body = adapter.BodyModel(path, {"torch_threads": 2}, device)
        colors = compute_smplx_harmonic_vertex_colors(model_path=path, segmentation_path=segmentation)
        if not np.array_equal(colors["faces"], self.body.faces):
            raise ValueError("Color and body mesh topologies disagree")
        self.colors = np.asarray(colors["vertex_rgb"], dtype=np.float32)
        if color is not None:
            self.colors = np.tile(np.asarray(color, dtype=np.float32)/255., (len(self.colors), 1))
        reference = self.body.model.v_template.detach().cpu().numpy()
        segments = read_json(segmentation)
        self.by_view = {view: build_body_view_assets(self.body.faces, reference, self.colors, segments, view, style)
                        for view in views}


class CameraRenderer:
    def __init__(self, camera, args):
        self.camera, self.args = camera, args
        h, w = camera["image_hw"]
        self.render_hw = (h*args.antialias_scale, w*args.antialias_scale)
        self.mapping = None
        self.inverse_error = None
        if camera["params"] is not None:
            K, mx, my, error = geometry.fisheye_render_mapping(
                camera["params"][0], camera["mask"], self.render_hw[0])
            self.K, self.mapping, self.inverse_error = K, (mx, my), error
        else:
            self.K = geometry.resize_intrinsics(camera["Ks"][0], (h, w), self.render_hw)

    def render(self, vertices, E, assets):
        """Return premultiplied body RGB and coverage for background compositing."""
        from render_utils.colored_smplx import render_colored_smplx_pytorch3d

        # PyTorch3D screen coordinates place raster samples at half integers;
        # dataset/OpenCV coordinates put pixel centers at integers.
        raster_K = self.K.copy()
        raster_K[:2, 2] += .5
        if self.args.style == "quad-wireframe":
            import torch
            from EgoX.exo_mannequin.wireframe import render_wireframe

            camera_vertices = vertices @ E[:3, :3].T + E[:3, 3]
            colors = torch.as_tensor(assets.colors, dtype=torch.float32, device=self.args.device)
            rgb, _, coverage = render_wireframe(
                self.render_hw, camera_vertices, raster_K, assets.faces, colors, assets.edge_mask,
                device=self.args.device, antialias_scale=1, near=self.args.near,
                wire_color=self.args.wire_color, wire_width=self.args.wire_width*self.args.antialias_scale)
        else:
            rgb, _, coverage = render_colored_smplx_pytorch3d(
                self.render_hw, vertices, E, raster_K, None, assets.faces, assets.colors,
                device=self.args.device, near=self.args.near, antialias_scale=1,
                camera_model="pinhole", coord_xform="opencv", return_mask=True)
        if self.mapping is not None:
            rgb = cv2.remap(rgb, *self.mapping, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            coverage = cv2.remap(coverage, *self.mapping, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        else:
            size = self.camera["image_hw"][::-1]
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
            coverage = cv2.resize(coverage, size, interpolation=cv2.INTER_AREA)
        rgb[~self.camera["mask"]] = 0
        coverage[~self.camera["mask"]] = 0
        return rgb, coverage


@contextmanager
def video_writer(path, image_hw, fps, ffmpeg, *, crf=18):
    h, w = image_hw
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
             "-preset", "fast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-threads", "2",
             "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=errors)
        try:
            yield lambda frame: process.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
            process.stdin.close()
            if process.wait():
                errors.seek(0)
                raise RuntimeError(f"FFmpeg failed: {errors.read().decode(errors='replace')}")
        finally:
            if not process.stdin.closed:
                process.stdin.close()
            if process.poll() is None:
                process.kill()
                process.wait()


def verify_video(path, n, image_hw, fps, ffprobe):
    result = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
                             "-show_entries", "stream=width,height,nb_read_frames,avg_frame_rate",
                             "-of", "json", str(path)], check=True, capture_output=True, text=True)
    info = json.loads(result.stdout)["streams"][0]
    num, den = map(int, info["avg_frame_rate"].split("/"))
    if ((info["height"], info["width"]) != tuple(image_hw) or int(info["nb_read_frames"]) != n
            or not np.isclose(num/den, fps, rtol=1e-5)):
        raise ValueError(f"Encoded video failed dimension/frame-count/FPS verification: {path}")


def source_previews(clip, view, indices, n, source_wh):
    capture = cv2.VideoCapture(str(clip / f"{view}.mp4"))
    frames = {}
    try:
        for i in range(n):
            ok, bgr = capture.read()
            if not ok or tuple(bgr.shape[1::-1]) != tuple(source_wh):
                raise ValueError(f"Source video dimensions/frame count mismatch: {clip}/{view}, frame {i}")
            if i in indices:
                frames[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()
    return frames


def target_rgb(source, camera, mapping):
    if mapping is None:
        rgb = cv2.resize(source, camera["image_hw"][::-1], interpolation=cv2.INTER_AREA)
    else:
        rgb = cv2.remap(source, *mapping, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    rgb[~camera["mask"]] = 255
    return rgb


def overlay_rgb(rgb, body, coverage, opacity):
    # Body RGB already contains black-background coverage at silhouette edges.
    return np.rint(body.astype(float)*opacity + rgb*(1-opacity*coverage[..., None])).clip(0, 255).astype(np.uint8)


def write_camera(directory, camera, meta):
    n = meta["num_frames"]
    np.savetxt(directory / "intrinsics.txt", camera["Ks"].reshape(n, 9), fmt="%.12g")
    np.savetxt(directory / "extrinsics.txt", camera["Es"].reshape(n, 16), fmt="%.12g")
    write_mask(directory / "valid_mask.png", camera["mask"])
    if camera["params"] is not None:
        write_json(directory / "distortion.json", {
            "model": "FISHEYE624", "image_size_wh": list(camera["image_hw"][::-1]),
            "parameter_order": PARAMETER_ORDER,
            "source_calibration": str(camera["directory"] / "distortion.json"),
            "frames": [{"source_frame_id": frame_id, "projection_params": p.tolist()}
                       for frame_id, p in zip(meta["source_frame_ids"], camera["params"])]})


def write_comparisons(stage, cameras, indices, previews, meta):
    views = list(dict.fromkeys(c["view"] for c in cameras))
    settings = list(dict.fromkeys(c["setting"] for c in cameras))
    gallery = ["<!doctype html><meta charset='utf-8'><title>EgoHTR SMPL-X renders</title>",
               "<style>body{font-family:sans-serif;background:#fff;color:#222}img{max-width:100%}video{width:448px}</style>",
               "<h1>SMPL-X: head visible in exo, hidden in ego</h1>",
               "<p>Exo includes head and neck. Ego excludes both. Hands are removed in both views.</p>",
               "<p>Rows: ego then exo. Columns: selected camera settings. Overlays do not model scene occlusion.</p>"]
    for i in indices:
        for kind in ("body", "overlay"):
            rows = []
            for view in views:
                tiles = []
                for setting in settings:
                    panel = previews[(view, setting, i, kind)]
                    label = np.full((30, panel.shape[1], 3), 255, dtype=np.uint8)
                    cv2.putText(label, f"{view} / {setting}", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .55,
                                (0, 0, 0), 1, cv2.LINE_AA)
                    tiles.append(np.concatenate((label, panel), axis=0))
                rows.append(np.concatenate(tiles, axis=1))
            name = f"comparison_{kind}_{i:06d}.png"
            write_rgb(stage / name, np.concatenate(rows, axis=0))
            gallery.append(f"<h2>{kind}: source frame {meta['source_frame_ids'][i]}</h2><img src='{name}'>")
    for c in cameras:
        name = f"{c['view']}/{c['setting']}/body.mp4"
        gallery.append(f"<h2>{html.escape(c['view']+' / '+c['setting'])}</h2><video controls loop src='{name}'></video>")
    (stage / "index.html").write_text("\n".join(gallery))


def render_clip(stage, clip, meta, human, cameras, assets, args):
    import torch

    if assets.model_sha256 != meta["human_pose0"]["model_sha256"]:
        raise ValueError("SMPL-X model hash differs from the original EgoHTR export")
    n = meta["num_frames"]
    vertices, _ = assets.body.reconstruct(human, np.arange(n))
    indices = [0]  # Save still previews only for the first frame; videos include all frames.
    previews, camera_reports, sources = {}, {}, {}
    for view in args.views:
        sources[view] = source_previews(clip, view, indices, n, meta["views"][view]["image_size_wh"])
    with torch.inference_mode():
        for camera in cameras:
            view, setting = camera["view"], camera["setting"]
            view_assets = assets.by_view[view]
            directory = stage / view / setting
            directory.mkdir(parents=True)
            renderer = CameraRenderer(camera, args)
            mapping = (None if setting == "fisheye" else geometry.pinhole_rgb_mapping(
                camera["Ks"][0], camera["image_hw"], camera["report"]["source_projection_params"]))
            counts = []
            with video_writer(directory / "body.mp4", camera["image_hw"], meta["fps"], args.ffmpeg) as write:
                for i in tqdm(range(n), desc=f"{clip.parent.name}/{clip.name} {view}/{setting}", disable=args.no_progress):
                    body, coverage = renderer.render(vertices[i], camera["Es"][i], view_assets)
                    counts.append(int(np.count_nonzero(coverage)))
                    # Composite after remapping/antialiasing so silhouette edges
                    # blend into white; retain premultiplied RGB for source overlays.
                    display = overlay_rgb(np.full_like(body, 255), body, coverage, 1.)
                    write(display)
                    if i in indices:
                        rgb = target_rgb(sources[view][i], camera, mapping)
                        overlay = overlay_rgb(rgb, body, coverage, args.overlay_alpha)
                        write_rgb(directory / f"body_{i:06d}.png", display)
                        write_rgb(directory / f"overlay_{i:06d}.png", overlay)
                        write_mask(directory / f"body_mask_{i:06d}.png", coverage)
                        previews[(view, setting, i, "body")] = display
                        previews[(view, setting, i, "overlay")] = overlay
            verify_video(directory / "body.mp4", n, camera["image_hw"], meta["fps"], args.ffprobe)
            write_camera(directory, camera, meta)
            report = {"camera_setting": setting, "camera_model": camera["report"]["camera_model"],
                      "body": view_assets.selection,
                      "image_size_wh": list(camera["image_hw"][::-1]), "source_report": str(camera["directory"] / "report.json"),
                      "valid_fraction": float(camera["mask"].mean()), "rendered_body_pixels_per_frame": counts,
                      "empty_frames": [i for i, count in enumerate(counts) if count == 0],
                      "render_method": "covering_pinhole_then_fisheye_ray_remap" if setting == "fisheye" else "pinhole",
                      "inverse_projection_max_error_px": renderer.inverse_error,
                      "preview_frame_indices": indices}
            write_json(directory / "report.json", report)
            camera_reports[f"{view}/{setting}"] = report
            if not any(counts):
                print(f"No retained body parts visible in {view}/{setting}; saved background-only video.", flush=True)
    write_comparisons(stage, cameras, indices, previews, meta)
    return camera_reports


def process_clip(clip, args, asset_cache):
    destination = args.output_root / clip.parent.name / clip.name
    prepared = args.camera_root / clip.parent.name / clip.name
    if destination == clip or clip in destination.parents or destination == prepared or prepared in destination.parents:
        raise ValueError("Render outputs must be separate from source clips and prepared cameras")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / f".{clip.name}.render.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        model = adapter.model_path(clip, args.model_dir)
        signature = input_signature(clip, prepared, model, args)
        if args.resume and can_resume(destination, signature):
            return {"clip": str(clip), "output": str(destination), "status": "skipped"}
        if destination.exists():
            prior = read_json(destination / "metadata.json")
            if prior.get("schema") != SCHEMA or prior.get("source_clip") != str(clip):
                raise ValueError(f"Refusing to replace unrelated outputs: {destination}")
            if not args.overwrite:
                raise FileExistsError(f"Outputs exist with different/missing files or settings: {destination}; use --overwrite")
        meta, human, cameras, _ = load_inputs(clip, args)
        if model not in asset_cache:
            asset_cache[model] = BodyAssets(model, args.segmentation, args.device,
                                           style=args.style, color=args.color, views=args.views)
        assets = asset_cache[model]
        with tempfile.TemporaryDirectory(prefix=f".{clip.name}.render-", dir=destination.parent) as temporary:
            stage = Path(temporary) / "output"
            stage.mkdir()
            reports = render_clip(stage, clip, meta, human, cameras, assets, args)
            outputs = {str(p.relative_to(stage)): file_identity(p) for p in sorted(stage.rglob("*")) if p.is_file()}
            write_json(stage / "metadata.json", {
                "schema": SCHEMA, "complete": True, "source_clip": str(clip), "signature": signature,
                **{k: meta[k] for k in ("num_frames", "fps", "source_frame_ids", "timestamps_ns", "world_frame",
                                       "length_unit", "extrinsics", "camera_axes")},
                "body": {"views": {view: assets.by_view[view].selection for view in args.views},
                         "model": str(model), "model_sha256": assets.model_sha256},
                "rendering": {"image_size": args.image_size, "antialias_scale": args.antialias_scale,
                              "near_m": args.near, "background": "white", "overlay_alpha": args.overlay_alpha,
                              "style": args.style, "surface_colors": "harmonic" if args.color is None else "uniform",
                              "color_rgb": args.color, "wire_color_rgb": args.wire_color, "wire_width_px": args.wire_width,
                              "scene_occlusion": False, "mask_resize": "INTER_NEAREST_EXACT"},
                "cameras": reports, "outputs": outputs})
            backup = Path(temporary) / "previous"
            if destination.exists():
                destination.rename(backup)
            try:
                stage.rename(destination)
            except BaseException:
                if backup.exists():
                    backup.rename(destination)
                raise
        return {"clip": str(clip), "output": str(destination), "status": "rendered"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=Path("data/egohtr_data"),
                        help="Dataset root, sequence directory, or one source clip")
    parser.add_argument("--camera-root", type=Path, default=DEFAULT_CAMERAS)
    parser.add_argument("--output-root", type=Path,
                        help="Default: results for shaded, results_quad_wireframe for quad-wireframe")
    parser.add_argument("--model-dir", type=Path, default=REPO_ROOT / "sam_body4d/body_models/smplx")
    parser.add_argument("--segmentation", type=Path, default=REPO_ROOT / "sam_body4d/body_models/smplx_vert_segmentation.json")
    parser.add_argument("--views", nargs="+", choices=VIEWS, default=list(VIEWS))
    parser.add_argument("--settings", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--antialias-scale", type=int, default=2)
    parser.add_argument("--style", choices=("shaded", "quad-wireframe"), default="shaded")
    parser.add_argument("--color", type=rgb_color, help="Uniform surface RGB, e.g. 185,185,185; default keeps harmonic colors")
    parser.add_argument("--wire-color", type=rgb_color, default=(30, 30, 30))
    parser.add_argument("--wire-width", type=float, default=.5, help="Stroke width in output pixels before fisheye distortion")
    parser.add_argument("--near", type=float, default=.03, help="Camera-space near clipping plane in meters")
    parser.add_argument("--overlay-alpha", type=float, default=.65)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-clips", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    for binary in ("ffmpeg", "ffprobe"):
        parser.add_argument("--"+binary, default=shutil.which(binary) or f"/sw/contrib/forsyth-src/ffmpeg/bin/{binary}")
    args = parser.parse_args(argv)
    if args.image_size < 16 or args.image_size % 2 or args.antialias_scale < 1:
        parser.error("image-size must be even and >=16; antialias-scale must be >=1")
    if not np.isfinite(args.near) or args.near <= 0 or not 0 <= args.overlay_alpha <= 1:
        parser.error("near must be finite and positive; overlay-alpha must be in [0,1]")
    if args.max_clips is not None and args.max_clips < 1:
        parser.error("max-clips must be positive")
    if not np.isfinite(args.wire_width) or args.wire_width <= 0:
        parser.error("wire-width must be finite and positive")
    if args.output_root is None:
        args.output_root = HERE / ("results_quad_wireframe" if args.style == "quad-wireframe" else "results")
    for key in ("input", "camera_root", "output_root", "model_dir", "segmentation"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    args.views, args.settings = list(dict.fromkeys(args.views)), list(dict.fromkeys(args.settings))
    return args


def main(argv=None):
    args = parse_args(argv)
    clips = discover_clips(args.input)
    if args.max_clips is not None:
        clips = clips[:args.max_clips]
    print(f"Selected {len(clips)} clip(s), {len(args.views)*len(args.settings)} renders each at {args.image_size} square.", flush=True)
    if args.dry_run:
        for clip in clips:
            print(f"{clip} -> {args.output_root / clip.parent.name / clip.name}")
        return 0
    import torch
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; select --device cpu for a slower render")
    torch.set_num_threads(2)
    results, assets = [], {}
    args.output_root.mkdir(parents=True, exist_ok=True)
    for clip in tqdm(clips, desc="Clips", disable=args.no_progress):
        try:
            result = process_clip(clip, args, assets)
        except Exception as exc:
            result = {"clip": str(clip), "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            if not args.continue_on_error:
                results.append(result)
                write_json(args.output_root / "batch_summary.json", {"results": results})
                raise
            tqdm.write(f"Failed {clip}: {exc}")
        results.append(result)
        temporary = args.output_root / ".batch_summary.tmp.json"
        write_json(temporary, {"results": results})
        temporary.replace(args.output_root / "batch_summary.json")
    print(f"Finished: {sum(r['status']=='rendered' for r in results)} rendered, "
          f"{sum(r['status']=='skipped' for r in results)} resumed, {sum(r['status']=='failed' for r in results)} failed.")
    return int(any(r["status"] == "failed" for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
