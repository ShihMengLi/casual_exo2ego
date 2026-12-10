#!/usr/bin/env python3
"""Render the saved MAMMA human in calibrated exo views, without Blender."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from common import (
    DEFAULT_FACES, DEFAULT_MOTION, DEFAULT_PI3, REPO_ROOT,
    SourceVideo, VideoWriter, composite, load_clip, project_vertices, write_rgb,
)


def rgb_color(value):
    try:
        rgb = tuple(int(c) for c in value.split(","))
        if len(rgb) != 3 or min(rgb) < 0 or max(rgb) > 255:
            raise ValueError
        return rgb
    except ValueError:
        raise argparse.ArgumentTypeError("Use three RGB integers from 0 to 255, e.g. 190,195,205.")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--pi3-dir", type=Path, default=DEFAULT_PI3)
    p.add_argument("--motion-dir", type=Path, default=DEFAULT_MOTION)
    p.add_argument("--faces", type=Path, default=DEFAULT_FACES)
    p.add_argument("--body-id", type=int, default=0)
    p.add_argument("--output-dir", type=Path, help="Default: outputs/<clip> beside this script.")
    p.add_argument("--views", type=int, nargs="+", help="Exo view indices; default: all.")
    p.add_argument("--mode", choices=("both", "mesh", "overlay"), default="both")
    p.add_argument("--preview-only", action="store_true", help="Render selected preview frames without writing videos.")
    p.add_argument("--preview-frames", type=int, nargs="+", help="Zero-based exported indices; default: first, middle, last.")
    p.add_argument("--max-frames", type=int, help="Render only the first N exported frames.")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N.")
    p.add_argument("--color", type=rgb_color, default=(190, 195, 205))
    p.add_argument("--style", choices=("shaded", "quad-wireframe", "triangle-wireframe"), default="shaded")
    p.add_argument("--lighting", type=Path, help="lighting.npz produced by estimate_lighting.py.")
    p.add_argument("--light-exposure", type=float, default=0.0, help="Additional exposure in stops for HDR lighting.")
    p.add_argument("--light-contrast", type=float, default=1.0, help="Directional lighting strength: 1 preserves the estimate, larger values deepen shading.")
    p.add_argument("--wire-color", type=rgb_color, default=(30, 30, 30))
    p.add_argument("--wire-width", type=float, default=0.5, help="Wire stroke width in output pixels.")
    p.add_argument("--template", type=Path, default=REPO_ROOT / "sam_body4d/body_models/smplx/SMPLX_NEUTRAL.npz",
                   help="SMPL-X rest template used to infer stable quad-style edges.")
    p.add_argument("--output-scale", type=int, choices=(1, 2, 3, 4), default=1, help="Scale image size and intrinsics together; 2 makes the grid easier to see.")
    p.add_argument("--background", type=rgb_color, default=(245, 245, 245))
    p.add_argument("--opacity", type=float, default=0.7, help="Overlay opacity; standalone mannequin stays opaque.")
    p.add_argument("--antialias", type=int, choices=(1, 2, 3, 4), default=2, help="Render at this scale and downsample.")
    p.add_argument("--overwrite", action="store_true", help="Replace files in an existing output directory.")
    args = p.parse_args()
    if not 0 <= args.opacity <= 1:
        p.error("--opacity must be between 0 and 1.")
    if not np.isfinite(args.wire_width) or args.wire_width <= 0:
        p.error("--wire-width must be finite and positive.")
    if not np.isfinite(args.light_exposure):
        p.error("--light-exposure must be finite.")
    if not np.isfinite(args.light_contrast) or args.light_contrast < 0:
        p.error("--light-contrast must be finite and nonnegative.")
    if args.body_id < 0 or (args.max_frames is not None and args.max_frames < 1):
        p.error("--body-id must be nonnegative and --max-frames must be positive.")
    return args


def labeled(rgb, text):
    result = np.pad(rgb, ((30, 0), (0, 0), (0, 0)), constant_values=255)
    cv2.putText(result, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1, cv2.LINE_AA)
    return result


def run(args):
    clip = load_clip(args.pi3_dir, args.motion_dir, args.faces, args.body_id)
    limit = min(args.max_frames or clip.frames, clip.frames)
    selected = args.views if args.views is not None else list(range(clip.mapping["num_views"]))
    if len(set(selected)) != len(selected) or any(v < 0 or v >= clip.mapping["num_views"] for v in selected):
        raise ValueError("--views must contain unique, valid exo view indices.")
    preview_frames = sorted(set(args.preview_frames if args.preview_frames is not None else [0, limit // 2, limit - 1]))
    if any(f < 0 or f >= limit for f in preview_frames):
        raise ValueError(f"Preview frames must be exported indices between 0 and {limit - 1}.")
    indices = preview_frames if args.preview_only else list(range(limit))
    suffix = "" if args.style == "shaded" else "_" + args.style
    if args.lighting is not None:
        suffix += "_relit"
        if args.light_contrast != 1:
            suffix += f"_contrast-{args.light_contrast:g}"
    output = args.output_dir or Path(__file__).resolve().parent / "outputs" / (clip.mapping["clip_tag"] + suffix)
    image_hw = tuple(x * args.output_scale for x in clip.image_hw)
    wire_edges, quad_pairs = None, 0
    if args.style != "shaded" or args.lighting is not None:
        from wireframe import quad_edge_mask, render_wireframe
        wire_edges = np.full((len(clip.faces), 3), args.style != "shaded", dtype=bool)
        if args.style == "quad-wireframe":
            with np.load(args.template, allow_pickle=False) as data:
                template_vertices, template_faces = data["v_template"], data["f"]
            if template_vertices.shape != clip.vertices.shape[1:] or not np.array_equal(template_faces, clip.faces):
                raise ValueError("Rest template topology must exactly match the saved mesh faces and vertices.")
            wire_edges, quad_pairs = quad_edge_mask(template_vertices, clip.faces)
            print(f"Display topology: {quad_pairs} inferred quads, {len(clip.faces) - 2 * quad_pairs} remaining triangles", flush=True)
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is not empty: {output}. Choose another directory or pass --overwrite.")
    output.mkdir(parents=True, exist_ok=True)
    # A failed overwrite must not leave a previous successful manifest behind.
    manifest_path = output / "manifest.json"
    manifest_path.unlink(missing_ok=True)

    import torch
    sys.path.insert(0, str(REPO_ROOT))
    from render_utils.colored_smplx import render_colored_smplx_pytorch3d

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    vertex_rgb = torch.tensor(np.tile(np.array(args.color) / 255.0, (clip.vertices.shape[1], 1)), dtype=torch.float32, device=device)
    faces = torch.as_tensor(clip.faces, dtype=torch.int64, device=device)
    lighting = None
    if args.lighting is not None:
        from lighting import EnvironmentLighting
        lighting = EnvironmentLighting(args.lighting, device=device, exposure=args.light_exposure,
                                       contrast=args.light_contrast,
                                       expected_clip=clip.mapping["clip_tag"])
    manifest = {
        "clip_tag": clip.mapping["clip_tag"], "body_id": args.body_id,
        "pi3_dir": str(args.pi3_dir.resolve()), "motion_dir": str(args.motion_dir.resolve()),
        "faces_file": str(args.faces.resolve()), "device": device,
        "renderer": "render_utils.colored_smplx.render_colored_smplx_pytorch3d" if args.style == "shaded" and lighting is None else "exo_mannequin.wireframe.render_wireframe",
        "lighting_file": str(args.lighting.resolve()) if args.lighting else None,
        "lighting_model": "world-space diffuse HDR environment (order-2 SH)" if lighting else "studio directional",
        "light_exposure_stops": args.light_exposure,
        "light_contrast": args.light_contrast,
        "scene_occlusion": False, "mesh_coordinates": "saved world coordinates; no extra transform",
        "fps": float(clip.mapping["fps"]), "image_hw": image_hw, "source_image_hw": clip.image_hw,
        "style": args.style, "output_scale": args.output_scale,
        "wire_color_rgb": args.wire_color, "wire_width": args.wire_width,
        "quad_template": str(args.template.resolve()) if args.style == "quad-wireframe" else None,
        "inferred_quad_pairs": quad_pairs,
        "color_rgb": args.color, "background_rgb": args.background,
        "overlay_opacity": args.opacity, "antialias_scale": args.antialias,
        "mode": args.mode, "preview_only": args.preview_only,
        "exported_frame_indices": indices,
        "source_frame_numbers": [clip.mapping["frames"][i]["source_frame_number"] for i in indices],
        "views": [],
    }
    by_index = {view["view_index"]: view for view in clip.mapping["views"]}
    for vi in selected:
        view = by_index[vi]
        ci = view["camera_parameters_view_index"]
        stem = f"exo-{vi}_body-{args.body_id:02d}"
        info = {"view_index": vi, "camera_id": view["camera_id"], "camera_parameters_view_index": ci,
                "videos": {}, "previews": [], "frames": []}
        writers = {}
        # ExitStack closes readers and encoders even when rendering raises.
        with ExitStack() as stack:
            source = None
            if args.mode in ("overlay", "both"):
                source = SourceVideo(clip.root / view["exo_input_video"], clip.image_hw, clip.frames)
                stack.callback(source.close)
            if not args.preview_only:
                modes = ("mesh", "overlay") if args.mode == "both" else (args.mode,)
                for mode in modes:
                    path = output / f"{stem}_{mode}.mp4"
                    writer = VideoWriter(path, manifest["fps"], image_hw)
                    # Context callbacks receive the exception state on exit.
                    def finish(exc_type, exc, tb, writer=writer):
                        writer.close(success=exc_type is None)
                        return False
                    stack.push(finish)
                    writers[mode] = writer
                    info["videos"][mode] = path.name
            for offset, frame in enumerate(indices):
                k, w2c = clip.intrinsics[frame, ci].copy(), clip.w2c[frame, ci]
                k[:2] *= args.output_scale
                xy, z = project_vertices(clip.vertices[frame], k, w2c)
                front = z > 0
                if not front.any():
                    raise ValueError(f"All mesh vertices are behind exo view {vi}, frame {frame}; check coordinate alignment.")
                # Camera-space vertices keep the studio light fixed relative to
                # each viewing camera. World-to-camera is applied exactly once.
                verts_camera = clip.vertices[frame] @ w2c[:3, :3].T + w2c[:3, 3]
                with torch.inference_mode():
                    if args.style == "shaded" and lighting is None:
                        mesh_black, face_count, coverage = render_colored_smplx_pytorch3d(
                            image_hw, verts_camera, np.eye(4, dtype=np.float32), k, None,
                            faces, vertex_rgb, device=device, camera_model="pinhole", coord_xform="opencv",
                            antialias_scale=args.antialias, ambient=0.45, diffuse=0.65,
                            specular=0.0, use_lighting=True, background_color=(0, 0, 0), return_mask=True,
                        )
                    else:
                        mesh_black, face_count, coverage = render_wireframe(
                            image_hw, verts_camera, k, faces, vertex_rgb, wire_edges,
                            device=device, antialias_scale=args.antialias,
                            wire_color=args.wire_color, wire_width=args.wire_width,
                            lighting=lighting, camera_rotation=w2c[:3, :3],
                        )
                visible_pixels = int(np.count_nonzero(coverage))
                if not visible_pixels:
                    raise ValueError(f"Empty render for exo view {vi}, frame {frame}; check camera/mesh alignment.")
                images = {"mesh": composite(mesh_black, coverage, args.background)}
                rgb = source.read(frame) if source is not None else None
                if rgb is not None and args.output_scale != 1:
                    rgb = cv2.resize(rgb, (image_hw[1], image_hw[0]), interpolation=cv2.INTER_LINEAR)
                if rgb is not None:
                    images["overlay"] = composite(mesh_black, coverage, rgb, args.opacity)
                for mode, writer in writers.items():
                    writer.write(images[mode])
                if frame in preview_frames:
                    source_frame = clip.mapping["frames"][frame]["source_frame_number"]
                    panels = []
                    if rgb is not None:
                        panels.append(labeled(rgb, f"{view['camera_id']} | source {source_frame}"))
                    panels.append(labeled(images["mesh"], args.style.replace("-", " ").capitalize() + " mannequin"))
                    if "overlay" in images:
                        panels.append(labeled(images["overlay"], f"Overlay | opacity {args.opacity:g}"))
                    path = output / f"{stem}_frame-{frame:04d}_preview.jpg"
                    write_rgb(path, np.concatenate(panels, axis=1))
                    info["previews"].append(path.name)
                    mesh_path = output / f"{stem}_frame-{frame:04d}_mesh.png"
                    write_rgb(mesh_path, images["mesh"])
                    info["previews"].append(mesh_path.name)
                info["frames"].append({
                    "exported_frame_index": frame,
                    "source_frame_number": clip.mapping["frames"][frame]["source_frame_number"],
                    "projected_bbox_xyxy": [*xy[front].min(0).tolist(), *xy[front].max(0).tolist()],
                    "vertices_in_front_fraction": float(front.mean()),
                    "camera_z_range": [float(z.min()), float(z.max())],
                    "visible_pixels": visible_pixels, "visible_faces": face_count,
                })
                if offset == 0 or (offset + 1) % 10 == 0 or offset + 1 == len(indices):
                    print(f"{view['camera_id']}: {offset + 1}/{len(indices)} frames, {visible_pixels} body pixels", flush=True)
        manifest["views"].append(info)
    manifest["status"] = "complete"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved renders and manifest to {output.resolve()}", flush=True)


if __name__ == "__main__":
    run(parse_args())
