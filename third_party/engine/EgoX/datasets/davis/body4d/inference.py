"""DAVIS adapter for the existing demo's SAM tracking and Body4D SMPL-X stage."""
from __future__ import annotations

import gc
import json
import shutil

import cv2
import numpy as np
import torch

from EgoX.datasets.demo.pi3x_body4d_josh.common import load_npz, save_json, save_npz
from EgoX.datasets.davis.body4d.selection import draw_person_boxes, largest_people
from EgoX.datasets.davis.video import probe, video_writer
from EgoX.datasets.egoexo.body4d.runtime import Runtime, asset_key


class Resources(Runtime):
    def fov(self, checkpoint):
        from sam_body4d.models.sam_3d_body.tools.build_fov_estimator import FOVEstimator
        return self.cached("MoGe-2 FOV", (asset_key(checkpoint), self.device),
                           lambda: FOVEstimator(name="moge2", device=self.device, path=str(checkpoint)))


def resized_hw(h, w, long_side):
    scale = min(1.0, long_side / max(h, w))
    return max(2, round(h * scale / 2) * 2), max(2, round(w * scale / 2) * 2)


def read_frames(video, long_side, source):
    cap = cv2.VideoCapture(str(video))
    h, w = resized_hw(source["height"], source["width"], long_side)
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[:2] != (source["height"], source["width"]):
                raise ValueError("Source video changed dimensions")
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if len(frames) != source["num_frames"]:
        raise ValueError("Decoded video frame count differs from the source count")
    return np.stack(frames)


def track(args, video, frames, cfg, resources):
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor

    model, tracker = resources.sam3(cfg)
    processor = Sam3Processor(model.detector, confidence_threshold=args.person_score, device=args.device)
    seed = None
    n, h, w = frames.shape[:3]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i, rgb in enumerate(frames):
            detection = processor.set_image(Image.fromarray(rgb))
            detection = processor.set_text_prompt("person", detection)
            people = largest_people(detection["boxes"].float().cpu().numpy(),
                                    detection["scores"].float().cpu().numpy(),
                                    (h, w), args.min_person_area, args.person_score, args.max_people)
            if people:
                seed = i, people
                break
        if seed is None:
            raise RuntimeError("No qualifying person detected in any frame")
        index, people = seed
        print(f"  Selected {len(people)} people at frame {index}, ranked by box area", flush=True)
        state = tracker.init_state(video_path=str(video), offload_video_to_cpu=True)
        if state["num_frames"] != n:
            raise ValueError("SAM tracker and video decoder disagree on frame count")
        for person in people:
            box = np.asarray(person["seed_box_xyxy"])
            tracker.add_new_points_or_box(state, frame_idx=index, obj_id=person["track_id"],
                box=(box / [w, h, w, h]).reshape(1, 4).astype(np.float32))
        masks = np.zeros((len(people), n, h, w), np.uint8)
        visited = set()
        for reverse in ([False, True] if index else [False]):
            for result in tracker.propagate_in_video(state, start_frame_idx=index,
                    max_frame_num_to_track=n, reverse=reverse, propagate_preflight=True):
                frame_index, ids, _, logits = result[:4]
                if set(ids) != {person["track_id"] for person in people}:
                    raise ValueError("SAM tracker changed the selected identity set")
                for person_index, person in enumerate(people):
                    mask = (logits[list(ids).index(person["track_id"])] > 0).cpu().numpy().squeeze()
                    masks[person_index, frame_index] = cv2.resize(mask.astype(np.uint8), (w, h),
                                                                interpolation=cv2.INTER_NEAREST_EXACT)
                visited.add(int(frame_index))
        if visited != set(range(n)):
            raise ValueError("SAM tracker did not return every input frame")
        del state
    return masks, dict(track_ids=[p["track_id"] for p in people], people=people, seed_frame=index,
        max_people=args.max_people, selection="up to three largest qualifying person boxes in first frame with detections",
        tracking_image_hw=[h, w])


def infer(args, video, folder, resources, source, *, tracking=None):
    from omegaconf import OmegaConf
    from EgoX.datasets.demo.pi3x_body4d_josh.common import ROOT
    from EgoX.datasets.demo.pi3x_body4d_josh.stages import NoBodyMeshError, body
    from PIL import Image

    for name, replacement in (("LINEAR", Image.Resampling.BILINEAR),
                              ("CUBIC", Image.Resampling.BICUBIC), ("ANTIALIAS", Image.Resampling.LANCZOS)):
        if not hasattr(Image, name):
            setattr(Image, name, replacement)
    frames = read_frames(video, args.input_long_side, source)
    cfg = OmegaConf.load(ROOT / "sam_body4d/configs/body4d.yaml")
    cfg.paths.ckpt_root = str(args.sam_checkpoint_root)
    masks, selection = track(args, video, frames, cfg, resources) if tracking is None else tracking
    if tracking is not None and torch.cuda.get_device_properties(0).major >= 8:
        # SAM3's builder normally enables TF32 before MoGe; retain that policy
        # when the SAM3 CUDA context has already exited in a separate process.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    selection["native_image_hw"] = [source["height"], source["width"]]
    n, h, w = frames.shape[:3]
    print("  Estimating per-frame focal lengths with the standard MoGe-2 FOV estimator", flush=True)
    fov = resources.fov(args.sam_checkpoint_root / "moge-2-vitl-normal/model.pt")
    intrinsics = []
    with torch.inference_mode():
        for rgb in frames:
            K = fov.get_cam_intrinsics(rgb).detach().cpu().numpy().reshape(3, 3)
            if not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
                raise ValueError("Invalid MoGe focal length")
            intrinsics.append(K)
    save_npz(folder / "camera.npz", intrinsics=np.asarray(intrinsics, np.float32), image_hw=[h, w],
        native_image_hw=[source["height"], source["width"]], frame_indices=np.arange(n),
        fps=source["fps"], timestamps=np.arange(n) / source["fps"],
        method="SAM-3D-Body MoGe-2 per-frame focal estimator; OpenCV camera space; no world poses")
    # Each person gets a fresh Body4D temporal/shape state. The pretrained models
    # and conversion assets are shared, while identities never share smoothing.
    work = folder / "tracks_work"
    work.mkdir(exist_ok=True)
    bodies = []
    kept_indices = []
    missing_ids = []
    for person_index, person in enumerate(selection["people"]):
        track_id = person["track_id"]
        output = work / f"{track_id:03d}"
        output.mkdir(exist_ok=True)
        print(f"  Estimating body for track {track_id}/{len(selection['people'])}", flush=True)
        track_selection = dict(person, seed_frame=selection["seed_frame"])
        try:
            body(args, video, output, camera_path=folder / "camera.npz", frame_data=(frames, source["fps"]),
                 person_tracker=lambda *_: (masks[person_index], track_selection), resources=resources)
        except NoBodyMeshError as exc:
            print(f"  Skipping person {track_id}: {exc}", flush=True)
            missing_ids.append(track_id)
            continue
        finally:
            resources.release_clip()
        data = load_npz(output / "body.npz")
        if bodies and not np.array_equal(data["faces"], bodies[0]["faces"]):
            raise ValueError("People have different SMPL-X mesh topology")
        person.update(observed_frames=int(data["observed"].sum()),
                      missing_frames=np.flatnonzero(~data["observed"]).tolist())
        bodies.append(data)
        kept_indices.append(person_index)
    if not bodies:
        raise ValueError("Could not reconstruct any detected person in this clip")
    if missing_ids:
        selection["people"] = [selection["people"][i] for i in kept_indices]
        selection["track_ids"] = [person["track_id"] for person in selection["people"]]
        selection["unreconstructed_track_ids"] = missing_ids
        masks = masks[kept_indices]
    params = {key for key in bodies[0] if key.startswith("param_")}
    if any({key for key in data if key.startswith("param_")} != params for data in bodies):
        raise ValueError("People have different SMPL-X parameter schemas")
    track_ids = np.array(selection["track_ids"], np.int64)
    save_npz(folder / "body.npz", schema_version=2, track_ids=track_ids,
        **{key: np.stack([data[key] for data in bodies]) for key in sorted(params | {"vertices", "observed"})},
        faces=bodies[0]["faces"], frame_indices=np.arange(n), image_hw=[h, w], fps=source["fps"],
        axes="person, frame, ...; person axis follows track_ids",
        coordinate_system="OpenCV camera space in meters; missing observations filled by Body4D")
    save_npz(folder / "masks.npz", schema_version=2, masks=masks, track_ids=track_ids,
             frame_indices=np.arange(n), image_hw=[h, w], axes="person, frame, height, width")
    selection.update(num_people=len(bodies), total_frames=n)
    save_json(folder / "people.json", selection)
    shutil.rmtree(work)
    del frames, masks
    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def render(args, video, folder):
    from PIL import Image
    from render_utils.colored_smplx import render_colored_smplx_pytorch3d

    camera, human = load_npz(folder / "camera.npz"), load_npz(folder / "body.npz")
    selection = json.loads((folder / "people.json").read_text())
    n = len(camera["frame_indices"])
    h, w = map(int, camera["image_hw"])
    rh, rw = resized_hw(h, w, args.preview_long_side)
    colors = [(0.12, 0.65, 0.95), (1.0, 0.45, 0.12), (0.55, 0.85, 0.25)]
    palette = torch.tensor(colors, dtype=torch.float32, device=args.device)
    vertex_count = human["vertices"].shape[2]
    faces = torch.as_tensor(human["faces"], dtype=torch.long, device=args.device)
    pose = torch.eye(4, device=args.device)
    cap = cv2.VideoCapture(str(video))
    try:
        with video_writer(folder / "overlay.mp4", (rh, rw), float(camera["fps"]), preset="medium") as write_frame:
            for i in range(n):
                ok, bgr = cap.read()
                if not ok:
                    raise ValueError("Source decoder ended before the mesh timeline")
                rgb = cv2.cvtColor(cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                if i == selection["seed_frame"]:
                    preview = Image.fromarray(rgb)
                    draw_person_boxes(preview, selection)
                    preview.save(folder / "overlay.jpg", quality=95)
                active = np.flatnonzero(human["observed"][:, i])
                if len(active):
                    K = camera["intrinsics"][i].copy()
                    K[0] *= rw / w
                    K[1] *= rh / h
                    # Rasterize all visible people together so depth resolves overlaps.
                    verts = torch.as_tensor(human["vertices"][active, i], device=args.device)
                    ids = torch.as_tensor(human["track_ids"][active] - 1, device=args.device)
                    textures = palette[ids, None].expand(-1, vertex_count, -1)
                    offsets = torch.arange(len(active), device=args.device) * vertex_count
                    scene_faces = faces[None] + offsets[:, None, None]
                    # SAM can leave autocast enabled. PyTorch3D's rasterizer requires float32.
                    with torch.autocast(torch.device(args.device).type, enabled=False):
                        rgb, _ = render_colored_smplx_pytorch3d(
                            (rh, rw), verts.reshape(-1, 3), pose, K, None, scene_faces.reshape(-1, 3),
                            textures.reshape(-1, 3), device=args.device, camera_model="pinhole",
                            coord_xform="opencv", near=0.001, rgb_frame=rgb,
                            overlay_on_rgb=True, overlay_alpha=0.65,
                        )
                for person_index, track_id in enumerate(human["track_ids"]):
                    label = f"ID {track_id}" + (" (missing)" if person_index not in active else "")
                    origin = (12, 28 + 30 * person_index)
                    color = tuple(round(255 * c) for c in colors[track_id - 1])
                    cv2.putText(rgb, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                    cv2.putText(rgb, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                write_frame(rgb)
            if cap.read()[0]:
                raise ValueError("Source has more frames than the mesh timeline")
    finally:
        cap.release()


def verify(args, folder, source):
    data, camera, masks = (load_npz(folder / name) for name in ("body.npz", "camera.npz", "masks.npz"))
    n = source["num_frames"]
    for archive in (data, camera, masks):
        if not np.array_equal(archive["frame_indices"], np.arange(n)):
            raise ValueError("Output does not preserve the full input timeline")
        for key, value in archive.items():
            if value.dtype.kind in "fc" and not np.isfinite(value).all():
                raise ValueError(f"Non-finite output: {key}")
    ids = data["track_ids"]
    people = len(ids)
    if (int(data["schema_version"]) != 2 or not 1 <= people <= args.max_people
            or ids.shape != (people,) or ids.dtype.kind not in "iu"
            or ids.min() < 1 or ids.max() > args.max_people or not np.all(ids[1:] > ids[:-1])
            or not np.array_equal(masks["track_ids"], ids)):
        raise ValueError("Invalid multi-person output schema or track IDs")
    if data["vertices"].shape != (people, n, 10475, 3) or data["observed"].shape != (people, n):
        raise ValueError("Invalid SMPL-X mesh/observation shape")
    if not data["observed"].any(axis=1).all():
        raise ValueError("A selected person has no observed body frames")
    if masks["masks"].shape != (people, n, *camera["image_hw"]) or not np.isin(masks["masks"], [0, 1]).all():
        raise ValueError("Invalid mask grid")
    for name in ("param_left_hand_pose", "param_right_hand_pose"):
        if data[name].shape != (people, n, 45):
            raise ValueError(f"Invalid hand parameters: {name}")
    selection = json.loads((folder / "people.json").read_text())
    if (selection["track_ids"] != ids.tolist() or selection["num_people"] != people
            or [person["track_id"] for person in selection["people"]] != ids.tolist()):
        raise ValueError("People manifest and mesh archive disagree")
    info = probe(folder / "overlay.mp4")
    if info["frames"] != n or not np.isclose(info["fps"], source["fps"]):
        raise ValueError("Overlay frame count/FPS differs from the input")
    if not (folder / "overlay.jpg").is_file():
        raise ValueError("Missing overlay preview")
    return dict(num_frames=n, num_people=people, track_ids=ids.tolist(),
                observed_frames={str(tid): int(data["observed"][i].sum()) for i, tid in enumerate(ids)},
                missing_frames={str(tid): np.flatnonzero(~data["observed"][i]).tolist() for i, tid in enumerate(ids)},
                fps=source["fps"],
                inference_hw=camera["image_hw"].tolist(), overlay_hw=[info["height"], info["width"]],
                coordinate_system="OpenCV camera space, meters; no world camera motion estimated")
