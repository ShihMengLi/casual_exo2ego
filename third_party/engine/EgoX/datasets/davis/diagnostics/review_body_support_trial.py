"""Combine accepted trial candidates and render comparisons without new fitting."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion

from EgoX.datasets.davis.ego_camera import run
from EgoX.datasets.davis.ego_camera.geometry import HeadModel, rasterize, resize_intrinsics, depth_edges
from EgoX.datasets.davis.ego_camera.preview import decode_rgb, splat
from EgoX.datasets.davis.diagnostics.body_support_trial import DATA, camera_metrics, stats, verify_hybrid


def combine(folder, baseline):
    """Prefer accepted torso, then broader body; reject cross-region conflicts.

    The 10 cm conflict gate is in body-model units, and only applies if both
    candidates independently pass all their acceptance tests. No loosening of
    their existing support or residual thresholds is performed.
    """
    torso = run.load_npz(folder / "torso_hybrid.npz")
    body = run.load_npz(folder / "body_hybrid.npz")
    out = {key: value.copy() for key, value in torso.items()}
    out["fallback_region"] = np.where(torso["body_supported"], "torso", "none").astype("U16")
    out["region_conflict"] = np.zeros_like(baseline["valid"])
    for i, tid in enumerate(baseline["track_ids"]):
        source = "head_scale" if np.isfinite(baseline["scale"][i]) else "body_scale"
        a = run.load_npz(folder / f"track_{tid}_torso_{source}_candidates.npz")
        b = run.load_npz(folder / f"track_{tid}_body_{source}_candidates.npz")
        both = a["accepted"] & b["accepted"]
        scale = baseline["scale"][i] if np.isfinite(baseline["scale"][i]) else a["scale"]
        difference = np.linalg.norm(a["centers_world"]-b["centers_world"], axis=1)/scale
        conflict = both & (difference > .1) & ~baseline["valid"][i]
        use_body = body["body_supported"][i] & ~torso["valid"][i] & ~conflict
        # Per-frame arrays only. These have identical schema in the two variants.
        for key in ("valid", "body_supported", "ego_c2w", "body_to_world", "eye_centers_world",
                    "raw_eye_midpoint_world", "position_source", "position_scale", "orientation_source"):
            out[key][i, use_body] = body[key][i, use_body]
        out["fallback_region"][i, use_body] = "body"
        out["region_conflict"][i] = conflict
        for frame in np.flatnonzero(conflict):
            out["valid"][i, frame] = out["body_supported"][i, frame] = False
            for key in ("ego_c2w", "body_to_world", "eye_centers_world", "raw_eye_midpoint_world"):
                out[key][i, frame] = np.nan
            out["position_source"][i, frame] = "region_conflict"
            out["orientation_source"][i, frame] = "unavailable"
            out["fallback_region"][i, frame] = "none"
        if not np.isfinite(out["scale"][i]) and use_body.any():
            out["scale"][i] = body["scale"][i]
    return out


def fit_image(array, box):
    image = Image.fromarray(array)
    image.thumbnail(box, Image.Resampling.LANCZOS)
    return image


def draw_source(rgb, data, arrays, model, i, frame):
    """Approximate-pinhole diagnostic: original RGB plus aligned mesh and eyes."""
    h, w = rgb.shape[:2]
    source = rgb.copy()
    person = data["chosen"][i]
    mask = data["masks"][person, frame]
    outline = mask & ~binary_erosion(mask)
    source[outline] = [50, 240, 90]
    color = np.array([255, 170, 50]) if arrays["body_supported"][i, frame] else np.array([40, 200, 240])
    pose = data["pc"]["c2w"][frame]
    if arrays["reliable"][i, frame] or arrays["body_supported"][i, frame]:
        T = arrays["body_to_world"][i, frame]
        world = data["body"]["vertices"][person, frame] @ T[:3, :3].T + T[:3, 3]
        local = (world-pose[:3, 3]) @ pose[:3, :3]
        _, owner, _ = rasterize(local[None], model.faces, model.regions, np.ones(1, bool),
                               data["pc"]["intrinsics"][frame], h, w)
        surface = owner == 0
        source[surface] = (.65*source[surface]+.35*color).astype(np.uint8)
    image = Image.fromarray(source)
    if arrays["valid"][i, frame]:
        ego = arrays["ego_c2w"][i, frame]
        scale = arrays["position_scale"][i, frame]
        points = np.stack((ego[:3, 3], ego[:3, 3]+.25*scale*ego[:3, 2]))
        local = (points-pose[:3, 3]) @ pose[:3, :3]
        if (local[:, 2] > 0).all():
            uv = local @ data["pc"]["intrinsics"][frame].T
            uv = uv[:, :2]/uv[:, 2:]
            if np.max(abs(uv)) < 10000:
                draw = ImageDraw.Draw(image)
                draw.line([tuple(v) for v in uv], fill=(255, 230, 30), width=3)
                u, v = uv[0]
                draw.ellipse((u-4, v-4, u+4, v+4), fill=(255, 230, 30))
    return np.asarray(image)


def render(folder, data, baseline, combined, model, args):
    n, h, w = data["depth"].shape
    rgb = decode_rgb(data["source"], n, h, w)
    K = resize_intrinsics(data["bc"]["intrinsics"], data["bc"]["image_hw"], (h, w))
    size, fov = 480, 100
    focal = .5*size/np.tan(np.deg2rad(fov)/2)
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 15) if Path(font_path).exists() else ImageFont.load_default()
    for i, tid in enumerate(baseline["track_ids"]):
        output = folder / f"track_{tid}_comparison.mp4"
        if output.exists():
            raise FileExistsError(output)
        writer = subprocess.Popen([shutil.which("ffmpeg"), "-v", "error", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{3*size}x{size}", "-r", str(float(baseline["fps"])),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p",
            "-threads", "2", str(output)], stdin=subprocess.PIPE)
        recovered = np.flatnonzero(combined["body_supported"][i])
        screenshots = set(np.linspace(0, n-1, 4, dtype=int))
        if len(recovered):
            screenshots.update(recovered[np.linspace(0, len(recovered)-1, 4, dtype=int)].tolist())
        frames = []
        try:
            for frame in range(n):
                canvas = Image.new("RGB", (3*size, size), (20, 20, 20))
                source = draw_source(rgb[frame], data, combined, model, i, frame)
                whole = fit_image(source, (size, 245))
                canvas.paste(whole, ((size-whole.width)//2, 38))
                yy, xx = np.where(data["masks"][data["chosen"][i], frame])
                if len(xx):
                    margin = 20
                    crop = source[max(0, yy.min()-margin):min(h, yy.max()+margin+1),
                                  max(0, xx.min()-margin):min(w, xx.max()+margin+1)]
                    zoom = fit_image(crop, (size-15, 160))
                    canvas.paste(zoom, ((size-zoom.width)//2, 285))
                _, owner, region = rasterize(data["body"]["vertices"][:, frame], model.faces, model.regions,
                    data["body"]["observed"][:, frame], K[frame], h, w)
                keep = ((data["confidence"][frame] >= args.confidence)
                        & ~depth_edges(data["depth"][frame], args.edge_threshold)
                        & np.isfinite(data["points"][frame]).all(axis=-1)
                        & ~((owner == data["chosen"][i]) & (region == 1)))
                for panel, arrays in enumerate((baseline, combined), start=1):
                    if arrays["valid"][i, frame]:
                        ego = arrays["ego_c2w"][i, frame]
                        scale = arrays.get("position_scale", np.broadcast_to(arrays["scale"][:, None], arrays["valid"].shape))[i, frame]
                        selected = keep & (np.linalg.norm(data["points"][frame]-ego[:3, 3], axis=-1) > .12*scale)
                        image = splat(data["points"][frame][selected].astype(np.float64), rgb[frame][selected],
                                      ego[:3, :3], ego[:3, 3], size, focal, .01*scale)
                        canvas.paste(Image.fromarray(image), (panel*size, 0))
                draw = ImageDraw.Draw(canvas)
                draw.rectangle((0, 0, 3*size, 35), fill=(20, 20, 20))
                draw.rectangle((0, size-34, 3*size, size), fill=(20, 20, 20))
                draw.text((10, 8), f"{folder.name} / person {tid} / frame {frame}", font=font, fill="white")
                old = "head" if baseline["reliable"][i, frame] else ("interpolated" if baseline["valid"][i, frame] else "unavailable")
                new = combined["fallback_region"][i, frame] if combined["body_supported"][i, frame] else old
                draw.text((size+10, 8), f"Original camera: {old}", font=font, fill="white")
                draw.text((2*size+10, 8), f"Hybrid camera: {new}", font=font, fill="white")
                draw.text((8, size-27), "Green: person mask | mesh + yellow eye arrow", font=font, fill="white")
                draw.text((size+8, size-27), "100 deg | dark = missing source coverage", font=font, fill="white")
                text = "Head direction inferred by Body4D" if combined["body_supported"][i, frame] else "Existing camera preserved"
                draw.text((2*size+8, size-27), text, font=font, fill="white")
                writer.stdin.write(np.asarray(canvas).tobytes())
                if frame in screenshots:
                    path = folder / f"track_{tid}_frame_{frame:03d}.jpg"
                    canvas.save(path, quality=93)
                    frames.append(canvas.copy())
            writer.stdin.close()
            if writer.wait() != 0:
                raise RuntimeError("ffmpeg comparison export failed")
        except BaseException:
            writer.terminate()
            writer.wait()
            raise
        contact = Image.new("RGB", (3*size, size*len(frames)))
        for row, frame_image in enumerate(frames):
            contact.paste(frame_image, (0, row*size))
        contact.save(folder / f"track_{tid}_contact_sheet.jpg", quality=91)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial", type=Path)
    p.add_argument("--no-render", action="store_true")
    args = p.parse_args()
    experiment = json.loads((args.trial / "experiment.json").read_text())
    summaries = []
    for name in experiment["clips"]:
        print("Review", name, flush=True)
        folder = args.trial / name
        baseline = run.load_npz(folder / "baseline.npz")
        combined = combine(folder, baseline)
        settings = run.parse_args([])
        meta = json.loads((folder / "summary.json").read_text())
        for key, value in meta["settings"].items():
            setattr(settings, key, value)
        model = HeadModel(settings.body_model)
        data = run.load_inputs(settings, name, model)
        verify_hybrid(baseline, combined, data)
        np.savez_compressed(folder / "combined_hybrid.npz", **combined)
        K = resize_intrinsics(data["bc"]["intrinsics"], data["bc"]["image_hw"], data["depth"].shape[1:])
        for i, tid in enumerate(baseline["track_ids"]):
            summaries.append(dict(clip=name, track_id=int(tid), frames=len(baseline["frame_indices"]),
                baseline=camera_metrics(baseline, i), hybrid=camera_metrics(combined, i),
                recovered=int(combined["body_supported"][i].sum()),
                torso_recovered=int((combined["fallback_region"][i] == "torso").sum()),
                body_recovered=int((combined["fallback_region"][i] == "body").sum()),
                region_conflicts=int(combined["region_conflict"][i].sum()),
                body_to_pi3x_focal_ratio=stats(K[:, 0, 0]/data["pc"]["intrinsics"][:, 0, 0])))
        if not args.no_render:
            render(folder, data, baseline, combined, model, settings)
        run.write_json(args.trial / "combined_summary.json", dict(
            code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), summaries=summaries))
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
