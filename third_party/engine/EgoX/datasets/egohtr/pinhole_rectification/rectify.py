#!/usr/bin/env python3
"""Prepare original fisheye, covering pinhole and cropped pinhole cameras and masks."""

import argparse
import html
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from EgoX.datasets.egohtr.fisheye_camera import fisheye_intrinsics
from EgoX.datasets.egohtr.pinhole_rectification.boundary import (
    choose_pinhole, covering_pinhole, detect_boundary, source_support,
    choose_angular_pinhole, sdk_angular_contour, sdk_angular_support,
)

HERE = Path(__file__).resolve().parent
SCHEMA = "egohtr_pinhole_rectification_v1"
CAMERA_SETTINGS = ("fisheye", "pinhole_full", "pinhole_crop")
MASK_CONVENTION = {"file": "valid_mask.png", "valid_value": 255, "invalid_value": 0,
                   "coordinates": "output image pixel grid", "scope": "fixed for every frame in this subclip"}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not write {path}")


def write_gallery(directory, reports, metadata):
    rows = []
    for view, report in reports.items():
        fit = report["boundary"]
        description = (f"{view}: {fit['model']}; "
                       f"FOV {report['horizontal_fov_deg']:.2f}° × {report['vertical_fov_deg']:.2f}°; "
                       f"valid output: {100 * report['valid_output_fraction']:.0f}%")
        rows.append(f"<h2>{html.escape(description)}</h2>")
        if "camera_settings" in report:
            rows.append('<div class="settings">')
            for name, setting in report["camera_settings"].items():
                width, height = setting["image_size_wh"]
                preview = ""
                if "preview" in setting:
                    preview = (f'<a href="{view}/{setting["preview"]}">'
                               f'<img src="{view}/{setting["preview"]}" '
                               f'alt="{name} first-frame preview"></a>')
                rows.append(f'<figure><figcaption>{name}: {width} × {height}<br>'
                            f'{100 * setting["valid_output_fraction"]:.1f}% valid · '
                            f'<a href="{view}/{setting["report"]}">calibration/report</a></figcaption>'
                            + preview +
                            f'<a href="{view}/{setting["mask"]}"><img src="{view}/{setting["mask"]}" '
                            f'alt="{name} validity mask"></a></figure>')
            rows.append('</div>')
        if report["calibration_fallback"]:
            rows.append(f"<p>Calibration fallback: {html.escape(fit['reason'])}.</p>")
        if report["video_written"]:
            rows.append(f'<video controls preload="metadata" src="{view}/pinhole.mp4"></video>')
        debug_images = report.get("debug_images_written", True)
        indices = report.get("preview_frame_indices", sorted({0, metadata["num_frames"] // 2, metadata["num_frames"] - 1}))
        for index in indices:
            source_id = metadata["source_frame_ids"][index]
            layout = "pair" if debug_images else "single"
            row = (f'<p>Clip frame {index} · source frame {source_id}</p><div class="{layout}">'
                   f'<img src="{view}/boundary_{index:06d}.jpg" alt="Detected boundary and retained view">')
            if debug_images:
                row += f'<img src="{view}/pinhole_{index:06d}.png" alt="Clean pinhole view">'
            rows.append(row + '</div>')
    page = ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>EgoHTR pinhole previews</title><style>'
            'body{font:16px system-ui;background:#181a1f;color:#eee;max-width:1200px;margin:24px auto;padding:16px}'
            '.pair{display:flex;gap:16px;align-items:flex-start}.pair img{width:calc(50% - 8px);height:auto}'
            '.single img{width:100%;max-width:768px;height:auto}'
            '.settings{display:flex;gap:16px;flex-wrap:wrap}.settings figure{margin:0;flex:1;min-width:180px}'
            '.settings img{width:100%;border:1px solid #777}.settings figcaption{margin-bottom:8px}a{color:#8ecaff}'
            'video{max-width:448px;width:100%}h2{margin-top:48px;font-size:20px}'
            '</style><h1>EgoHTR boundary and pinhole previews</h1>'
            '<p>Yellow: fitted boundary. Cyan/red points: accepted/rejected candidates. '
            'Green: usable region under the selected support policy. Magenta: retained pinhole footprint.</p>'
            '<p>The magenta outline defines one fixed pinhole camera throughout the clip.</p>'
            '<p>Each camera setting has a fixed mask: white = valid, black = invalid. '
            'Fisheye uses the original pixels; pinhole_full covers the green region; '
            'pinhole_crop retains the magenta rectangle.</p>'
            + ''.join(rows) + '</html>')
    (directory / "index.html").write_text(page)


def load_camera(clip, view, metadata):
    if (metadata.get("camera_model") != "FISHEYE624" or not metadata.get("complete")
            or metadata.get("extrinsics") != "world_to_camera"):
        raise ValueError("Expected a completed, upright EgoHTR FISHEYE624 clip with world-to-camera poses")
    n = metadata["num_frames"]
    if (n < 2 or not np.isfinite(metadata["fps"]) or metadata["fps"] <= 0
            or len(metadata["source_frame_ids"]) != n or len(metadata["timestamps_ns"]) != n
            or np.any(np.diff(metadata["timestamps_ns"]) <= 0)):
        raise ValueError("Invalid frame count, FPS, or timeline")
    camera = json.loads((clip / f"{view}_distortion.json").read_text())
    if camera.get("model") != "FISHEYE624":
        raise ValueError(f"Expected FISHEYE624 for {view}")
    if camera.get("calibration_axes") != "x right, y down, z forward in saved upright image":
        raise ValueError("Expected calibration for the saved upright pixels")
    records = camera["frames"]
    if [row["source_frame_id"] for row in records] != metadata["source_frame_ids"]:
        raise ValueError("Distortion and metadata frame IDs disagree")
    params = np.asarray([row["projection_params"] for row in records], dtype=np.float64)
    if params.shape != (n, 15) or not np.isfinite(params).all() or np.any(params[:, 0] <= 0):
        raise ValueError("Invalid FISHEYE624 parameters")
    if not np.allclose(params, params[0], atol=1e-10, rtol=0):
        raise ValueError("This tool requires fixed source calibration within the clip")
    size = camera["image_size_wh"]
    if (len(size) != 2 or min(size) < 16
            or size != metadata["views"][view]["image_size_wh"]):
        raise ValueError("Source image dimensions disagree")
    angle, radius = camera["max_solid_angle_rad"], camera.get("valid_radius_px")
    if (not np.isfinite(angle) or not 0 < angle < np.pi
            or (radius is not None and (not np.isfinite(radius) or radius <= 0))):
        raise ValueError("Invalid calibrated angular/radius limits")
    K = np.loadtxt(clip / f"{view}_intrinsics.txt").reshape(n, 3, 3)
    if not np.allclose(K, fisheye_intrinsics(params[0]), atol=1e-7, rtol=0):
        raise ValueError("Intrinsics and distortion sidecar disagree")
    E = np.loadtxt(clip / f"{view}_extrinsics.txt").reshape(n, 4, 4)
    R = E[:, :3, :3]
    if (not np.isfinite(E).all() or not np.allclose(E[:, 3], [0, 0, 0, 1])
            or not np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(R), 1, atol=1e-5)
            or not all(metadata["views"][view]["camera_pose_valid"])):
        raise ValueError("Invalid camera poses")
    return camera, params[0], E


def read_samples(video, size, n, fps, samples, analysis_edge, preview_all=False):
    sample_ids = set(np.linspace(0, n - 1, min(samples, n), dtype=int).tolist())
    preview_ids = {0, n // 2, n - 1} if preview_all else {0}
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {video}")
    gray, previews = [], {}
    scale = min(1., analysis_edge / max(size))
    small_size = tuple(max(1, round(value * scale)) for value in size)
    try:
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        if abs(video_fps - fps) > 1e-3:
            raise ValueError(f"Video FPS {video_fps} disagrees with metadata {fps}")
        for index in range(n):
            ok, frame = cap.read()
            if not ok or list(frame.shape[1::-1]) != list(size):
                raise ValueError(f"Missing frame or incorrect size: {video}, frame {index}")
            if index in sample_ids:
                small = cv2.resize(frame, small_size, interpolation=cv2.INTER_AREA)
                gray.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
            if index in preview_ids:
                previews[index] = frame
        if cap.read()[0]:
            raise ValueError(f"Video contains more than {n} frames: {video}")
    finally:
        cap.release()
    return gray, previews, sorted(sample_ids)


def boundary_overlay(frame, support, fit, points, inliers, map_x, map_y, *, angular_contour=None):
    overlay = frame.copy()
    if angular_contour is not None:
        cv2.polylines(overlay, [np.rint(angular_contour * 256).astype(np.int32)], True,
                      (0, 255, 0), 2, lineType=cv2.LINE_AA, shift=8)
    else:
        contours, _ = cv2.findContours(support, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 0), 3)
    if fit is not None and fit.accepted:
        cv2.ellipse(overlay, (tuple(fit.center), tuple(2 * np.asarray(fit.radii)), fit.angle_deg),
                    (0, 220, 255), 2)
    for point, inlier in zip(points, inliers):
        cv2.circle(overlay, tuple(np.rint(point).astype(int)), 2,
                   (255, 255, 0) if inlier else (0, 0, 255), -1)
    # The four pinhole image edges are curves in the source fisheye image.
    for x, y in [(map_x[0], map_y[0]), (map_x[-1], map_y[-1]),
                 (map_x[:, 0], map_y[:, 0]), (map_x[:, -1], map_y[:, -1])]:
        line = np.rint(np.column_stack((x, y))).astype(np.int32)
        cv2.polylines(overlay, [line], False, (255, 0, 255), 3)
    return overlay


def encode_video(source, output, map_x, map_y, n, fps, ffmpeg, valid_mask=None):
    height, width = map_x.shape
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps),
               "-i", "pipe:0", "-an", "-c:v", "libx264", "-crf", "18",
               "-preset", "medium", "-threads", "2", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(output)]
    cap = cv2.VideoCapture(str(source))
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
        try:
            for index in range(n):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Failed to decode frame {index} from {source}")
                remapped = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR)
                if valid_mask is not None:
                    remapped[~valid_mask] = 0
                process.stdin.write(remapped.tobytes())
            process.stdin.close()
            if process.wait() != 0:
                errors.seek(0)
                raise RuntimeError(errors.read().decode(errors="replace"))
        except BaseException:
            if process.poll() is None:
                process.kill()
            process.wait()
            raise
        finally:
            cap.release()
            if not process.stdin.closed:
                process.stdin.close()
    # Decode the complete result; container frame counts alone are insufficient.
    cap = cv2.VideoCapture(str(output))
    count = 0
    try:
        if abs(cap.get(cv2.CAP_PROP_FPS) - fps) > 1e-3:
            raise ValueError("Encoded FPS mismatch")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[:2] != (height, width):
                raise ValueError("Encoded resolution mismatch")
            count += 1
    finally:
        cap.release()
    if count != n:
        raise ValueError(f"Encoded video has {count} frames; expected {n}")


def write_camera_settings(directory, clip, view, camera, crop_report, support,
                          crop_mapping, previews, metadata, args):
    """Write independent calibrations and binary masks, keeping legacy crop paths."""
    params = np.asarray(crop_report["source_projection_params"])
    sampling = np.ones_like(support) if crop_report.get("support_policy") == "sdk-angle" else support
    full_mapping = covering_pinhole(params, sampling, camera["max_solid_angle_rad"],
                                    (args.width, args.height))
    manifest = {}
    for name in CAMERA_SETTINGS:
        target = directory / name
        target.mkdir()
        report = dict(crop_report)
        report.update(camera_setting=name, valid_mask=dict(MASK_CONVENTION))
        if name == "fisheye":
            K = fisheye_intrinsics(params)
            valid = support.astype(bool)
            mx = my = None
            for key in ("horizontal_fov_deg", "vertical_fov_deg", "fov_convention", "fov_selection"):
                report.pop(key, None)
            report.update(camera_model="FISHEYE624", output_image_size_wh=camera["image_size_wh"],
                          projection_params=params.tolist(), distortion_file="distortion.json",
                          image_mapping="identity", video_written=False,
                          limitation="Use the FISHEYE624 distortion parameters together with intrinsics; mask marks the green source support.")
            # Preserve the source calibration and frame correspondence exactly.
            shutil.copyfile(clip / f"{view}_distortion.json", target / "distortion.json")
            shutil.copyfile(clip / f"{view}_intrinsics.txt", target / "intrinsics.txt")
        else:
            mx, my, valid, K = full_mapping if name == "pinhole_full" else crop_mapping
            report["image_mapping"] = "fisheye624_to_pinhole"
            if name == "pinhole_full":
                fov = np.rad2deg(2 * np.arctan(np.array([args.width, args.height]) / (2 * K[0, 0])))
                report.update(horizontal_fov_deg=float(fov[0]), vertical_fov_deg=float(fov[1]),
                              fov_selection={"method": "cover_calibrated_cone",
                                             "cone_half_angle_rad": camera["max_solid_angle_rad"]},
                              limitation="The canvas covers the green region. Pixels outside the valid mask are excluded and rendered black.")
            np.savetxt(target / "intrinsics.txt", np.tile(K.reshape(1, 9), (metadata["num_frames"], 1)), fmt="%.17g")
        report.update(intrinsics=K.tolist(), valid_output_fraction=float(valid.mean()))
        shutil.copyfile(clip / f"{view}_extrinsics.txt", target / "extrinsics.txt")
        write_image(target / "valid_mask.png", valid.astype(np.uint8) * 255)
        frame = previews[0]
        preview = frame.copy() if mx is None else cv2.remap(frame, mx, my, cv2.INTER_LINEAR)
        # Original fisheye pixels stay intact; the mask is a separate artifact.
        if mx is not None:
            preview[~valid] = 0
        write_image(target / "frame_000000.png", preview)
        if args.write_videos and name != "fisheye":
            if name == "pinhole_crop":
                (target / "pinhole.mp4").hardlink_to(directory / "pinhole.mp4")
            else:
                encode_video(clip / f"{view}.mp4", target / "pinhole.mp4", mx, my,
                             metadata["num_frames"], metadata["fps"], args.ffmpeg, valid_mask=valid)
        write_json(target / "report.json", report)
        manifest[name] = {"report": f"{name}/report.json", "mask": f"{name}/valid_mask.png",
                          "preview": f"{name}/frame_000000.png",
                          "camera_model": report["camera_model"], "image_size_wh": report["output_image_size_wh"],
                          "valid_output_fraction": report["valid_output_fraction"]}
    return manifest


def process_view(clip, directory, view, metadata, args):
    camera, params, E = load_camera(clip, view, metadata)
    size = camera["image_size_wh"]
    video = clip / f"{view}.mp4"
    gray, previews, sample_ids = read_samples(video, size, metadata["num_frames"], metadata["fps"],
                                             args.samples, args.analysis_edge)
    angular = view == "ego_cam0" and args.ego_support == "sdk-angle"
    search_info = {}
    angular_contour = None
    if angular:
        angle = camera["max_solid_angle_rad"]
        support = sdk_angular_support(params, size, angle)
        angular_contour = sdk_angular_contour(params, angle)
        map_x, map_y, valid, K = choose_angular_pinhole(
            params, size, angle, (args.width, args.height),
            search_edge=args.fov_search_edge, diagnostics=search_info)
        margin, fit, aggregate = 0., None, None
        points, inliers = [], []
        boundary_info = {"model": "sdk_angular_limit", "accepted": False, "half_angle_rad": angle,
                         "reason": "Exact saved SDK angular cone; source sensor bounds only"}
        calibration_fallback = False
        print(f"  {view}: SDK cone half-angle {angle:g} radians; no radius/boundary/margin clipping", flush=True)
    else:
        fit, points, inliers, aggregate = detect_boundary(
            gray, params, camera["max_solid_angle_rad"], size, percentile=args.percentile,
            dark_threshold=args.dark_threshold, model=args.boundary_model)
        print(f"  {view}: {fit.model}, {fit.inlier_count}/{fit.candidate_count} inliers; {fit.reason}", flush=True)
        margin = args.margin_fraction * min(size)
        if not fit.accepted:
            margin = max(margin, .025 * min(size))
        support = source_support(params, size, camera.get("valid_radius_px"),
                                 camera["max_solid_angle_rad"], fit, margin)
        map_x, map_y, valid, K = choose_pinhole(params, support, camera["max_solid_angle_rad"],
                                              (args.width, args.height), search_edge=args.fov_search_edge,
                                              diagnostics=search_info)
        boundary_info, calibration_fallback = fit.to_dict(), not fit.accepted
    directory.mkdir()
    write_image(directory / "valid_mask.png", valid.astype(np.uint8) * 255)
    if args.debug_images:
        write_image(directory / "source_valid_mask.png", support * 255)
        write_image(directory / "pinhole_valid_mask.png", valid.astype(np.uint8) * 255)
        if aggregate is not None:
            write_image(directory / "temporal_percentile.png", np.clip(aggregate, 0, 255).astype(np.uint8))
    np.savetxt(directory / "intrinsics.txt", np.tile(K.reshape(1, 9), (len(E), 1)), fmt="%.17g")
    # Rectification preserves camera axes; retain the input poses exactly.
    shutil.copyfile(clip / f"{view}_extrinsics.txt", directory / "extrinsics.txt")
    for index, frame in previews.items():
        overlay = boundary_overlay(frame, support, fit, points, inliers, map_x, map_y,
                                   angular_contour=angular_contour)
        write_image(directory / f"boundary_{index:06d}.jpg", overlay)
        if args.debug_images:
            rectified = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR)
            write_image(directory / f"pinhole_{index:06d}.png", rectified)
    if args.write_videos:
        encode_video(video, directory / "pinhole.mp4", map_x, map_y, len(E), metadata["fps"], args.ffmpeg)
    fov = np.rad2deg(2 * np.arctan(np.array([args.width, args.height]) / (2 * K[0, 0])))
    report = {"source_video": str(video), "source_image_size_wh": size,
              "output_image_size_wh": [args.width, args.height], "camera_model": "pinhole",
              "camera_setting": "pinhole_crop", "valid_mask": dict(MASK_CONVENTION),
              "fov_selection": search_info,
              "intrinsics": K.tolist(), "horizontal_fov_deg": float(fov[0]),
              "vertical_fov_deg": float(fov[1]), "fov_convention": "angle between outer pixel edges",
              "valid_output_fraction": float(valid.mean()), "safety_margin_source_px": margin,
              "boundary": boundary_info, "sample_frame_indices": [] if angular else sample_ids,
              "support_policy": "sdk-angle" if angular else "conservative",
              "valid_radius_applied": not angular and camera.get("valid_radius_px") is not None,
              "detected_boundary_applied": not angular and not calibration_fallback,
              "percentile": args.percentile, "dark_threshold": args.dark_threshold,
              "source_projection_params": params.tolist(),
              "source_max_solid_angle_rad": camera["max_solid_angle_rad"],
              "source_valid_radius_px": camera.get("valid_radius_px"),
              "video_written": args.write_videos,
              "debug_images_written": args.debug_images,
              "preview_frame_indices": sorted(previews),
              "calibration_fallback": calibration_fallback,
              "limitation": "All output pixels have valid source support; naturally dark scene content may remain."}
    if angular:
        report["pinhole_sampling"] = "output-ray angle plus bilinear source-sensor bounds; no angular mask erosion"
    report["camera_settings"] = write_camera_settings(
        directory, clip, view, camera, report, support, (map_x, map_y, valid, K), previews, metadata, args)
    write_json(directory / "report.json", report)
    sw, sh = search_info["search_image_size_wh"]
    print(f"  {view}: search {sw}x{sh}, output {args.width}x{args.height}; "
          f"crop FOV {fov[0]:.2f} x {fov[1]:.2f} deg; all {valid.size} crop pixels valid", flush=True)
    full = report["camera_settings"]["pinhole_full"]
    print(f"  {view}: saved fisheye, pinhole_full ({100 * full['valid_output_fraction']:.1f}% valid), "
          "and pinhole_crop calibrations + masks", flush=True)
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path, help="Existing directory containing one exported EgoHTR subclip")
    parser.add_argument("--output-root", type=Path, default=HERE / "results")
    parser.add_argument("--views", nargs="+", choices=["ego_cam0", "exo_cam0"], default=["ego_cam0", "exo_cam0"])
    parser.add_argument("--width", type=int, default=448, help="Output width for both pinhole settings; fisheye keeps source dimensions")
    parser.add_argument("--height", type=int, default=448, help="Output height for both pinhole settings; fisheye keeps source dimensions")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--analysis-edge", type=int, default=768)
    parser.add_argument("--fov-search-edge", type=int, default=448,
                        help="Maximum edge of the FOV search grid, independent of output width/height")
    parser.add_argument("--percentile", type=float, default=90.)
    parser.add_argument("--dark-threshold", type=float, default=12., help="Grayscale candidate threshold on the 0..255 scale")
    parser.add_argument("--boundary-model", choices=["auto", "circle"], default="auto")
    parser.add_argument("--ego-support", choices=["sdk-angle", "conservative"], default="conservative",
                        help="Ego support: exact saved SDK angular cone, or boundary/radius/margin (default)")
    parser.add_argument("--margin-fraction", type=float, default=.01,
                        help="Source margin for exo and conservative ego; ignored by sdk-angle ego")
    parser.add_argument("--write-videos", action="store_true", help="Also encode complete pinhole_full and pinhole_crop clips; fisheye references the source video")
    parser.add_argument("--debug-images", action="store_true", help="Also save source masks, temporal aggregate and frame-0 crop diagnostics; each setting always gets a frame-0 preview and validity mask")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "/sw/contrib/forsyth-src/ffmpeg/bin/ffmpeg")
    parser.add_argument("--overwrite", action="store_true", help="Replace an output previously created by this tool for the same source clip")
    return parser


def validate_args(parser, args):
    if (min(args.width, args.height) < 16 or args.samples < 3 or args.analysis_edge < 64 or args.fov_search_edge < 16
            or not 50 <= args.percentile <= 100 or not 0 < args.dark_threshold < 128
            or not 0 <= args.margin_fraction <= .1 or len(set(args.views)) != len(args.views)):
        parser.error("Invalid dimensions, sampling, thresholds, margin, or duplicate views")
    if args.write_videos and (args.width % 2 or args.height % 2):
        parser.error("H.264 output requires even dimensions")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    cv2.setNumThreads(2)
    clip = args.clip.expanduser().resolve()
    destination = args.output_root.expanduser().resolve() / clip.parent.name / clip.name
    if clip == destination or clip in destination.parents or destination in clip.parents:
        parser.error("Output must be separate from the source clip")
    if destination.is_symlink():
        parser.error("Output directory cannot be a symlink")
    if destination.exists():
        marker = destination / "metadata.json"
        old = json.loads(marker.read_text()) if marker.is_file() else {}
        if not args.overwrite or old.get("schema") != SCHEMA or old.get("source_clip") != str(clip):
            parser.error(f"Output exists: {destination}; use --overwrite only for this tool's own outputs")
    metadata = json.loads((clip / "metadata.json").read_text())
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{clip.name}_", dir=destination.parent))
    try:
        print(f"Inspecting {clip}", flush=True)
        reports = {view: process_view(clip, stage / view, view, metadata, args) for view in args.views}
        write_gallery(stage, reports, metadata)
        write_json(stage / "metadata.json", {
            "schema": SCHEMA, "complete": True, "source_clip": str(clip),
            "num_frames": metadata["num_frames"], "fps": metadata["fps"],
            "source_frame_ids": metadata["source_frame_ids"], "timestamps_ns": metadata["timestamps_ns"],
            "world_frame": metadata.get("world_frame"), "length_unit": metadata.get("length_unit"),
            "extrinsics": "world_to_camera", "camera_axes": "opencv: x right, y down, z forward in upright image",
            "camera_settings": list(CAMERA_SETTINGS), "default_camera_setting": "pinhole_crop",
            "views": reports})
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
    print(f"Saved {destination}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
