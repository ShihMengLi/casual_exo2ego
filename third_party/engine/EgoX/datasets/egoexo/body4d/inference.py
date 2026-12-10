"""Calibrated person selection, SAM3 tracking, and direct Body4D SMPL-X output."""

import json
import shutil

import cv2
import numpy as np

from EgoX.datasets.demo.pi3x_body4d_josh.common import decode_video, load_npz, save_json, save_npz
from EgoX.datasets.egoexo.body4d.geometry import choose_person, mask_distance
from EgoX.datasets.egoexo.body4d.human import reconstruct, save_human


class SkipBodyInference(Exception):
    """An identity check rejected the whole clip before Body4D was initialized."""

    def __init__(self, selection, reason, frames):
        self.selection = dict(selection, body_inference="skipped", skip_reason=reason,
                              skip_frames=frames, observed_frames=0)
        super().__init__(f"{reason} at frames {frames}")


def track_person(args, video, frames, cfg, anchor_uv, anchor_valid, *, resources=None):
    n, h, w = frames.shape[:3]
    radius = args.anchor_radius_fraction * max(h, w)
    margin = args.ambiguity_margin_fraction * max(h, w)
    attempts, seed = [], None
    selection = dict(track_id=1, seed_frame=None, seed_score=None,
        selection="unique SAM3 person mask near projected calibrated Aria RGB camera center",
        anchor_radius_px=radius, ambiguity_margin_px=margin, seed_attempts=attempts,
        total_frames=n,
        limitation="2D proximity cannot resolve every occlusion or overlapping person; identity-check failures skip the whole clip")
    if not np.any(anchor_valid):
        selection.update(frame_status=["anchor_outside_source"] * n, anchor_mask_distance_px=[None] * n)
        raise SkipBodyInference(selection, "no_valid_camera_anchors", list(range(n)))

    import torch
    from PIL import Image
    from sam_body4d.scripts.offline_app import build_sam3_from_config
    from sam3.model.sam3_image_processor import Sam3Processor

    model, tracker = build_sam3_from_config(cfg) if resources is None else resources.sam3(cfg)
    processor = Sam3Processor(model.detector, confidence_threshold=args.person_score, device=args.device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for index in np.flatnonzero(anchor_valid):
            state = processor.set_image(Image.fromarray(frames[index]))
            state = processor.set_text_prompt("person", state)
            masks = state["masks"].detach().cpu().numpy().reshape(-1, h, w) > 0
            scores = state["scores"].detach().float().cpu().numpy()
            selected, reason = choose_person(masks, scores, anchor_uv[index],
                min_area=h*w*args.min_person_area, max_distance=radius, ambiguity_margin=margin)
            attempts.append(dict(frame=int(index), status=reason, candidates=len(scores)))
            if reason == "ambiguous_people":
                statuses = ["not_tracked"] * n
                statuses[index] = reason
                selection.update(frame_status=statuses, anchor_mask_distance_px=[None] * n)
                raise SkipBodyInference(selection, reason, [int(index)])
            if selected is not None:
                seed = int(index), masks[selected], float(scores[selected])
                break
        if seed is None:
            raise RuntimeError(f"No unambiguous person near the projected Aria camera: {attempts}")
        index, seed_mask, score = seed
        selection.update(seed_frame=index, seed_score=score)
        print(f"Selected wearer at frame {index}, SAM3 score {score:.3f}, anchor {anchor_uv[index].round(1)}", flush=True)
        state = tracker.init_state(video_path=str(video), offload_video_to_cpu=True)
        if state["num_frames"] != n:
            raise ValueError("SAM3 tracking and prepared video timelines disagree")
        # Tracker decodes the original video. Resize only masks, never re-encode RGB.
        native_mask = cv2.resize(seed_mask.astype(np.uint8),
                                (state["video_width"], state["video_height"]), interpolation=cv2.INTER_NEAREST_EXACT)
        tracker.add_new_mask(state, frame_idx=index, obj_id=1, mask=torch.from_numpy(native_mask > 0))
        tracked = np.zeros((n, h, w), dtype=np.uint8)
        visited = set()
        for reverse in ([False, True] if index else [False]):
            for result in tracker.propagate_in_video(state, start_frame_idx=index,
                    max_frame_num_to_track=n, reverse=reverse, propagate_preflight=True):
                frame_index, object_ids, _, logits = result[:4]
                mask = (logits[list(object_ids).index(1)] > 0).detach().cpu().numpy().squeeze()
                tracked[frame_index] = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
                visited.add(frame_index)
        if visited != set(range(n)):
            raise ValueError("SAM3 did not track the complete prepared timeline")
    statuses, distances = [], []
    for i, mask in enumerate(tracked):
        distance = mask_distance(mask, anchor_uv[i]) if anchor_valid[i] else float("inf")
        reason = ("anchor_outside_source" if not anchor_valid[i] else "empty_mask" if not mask.any()
                  else "anchor_track_disagreement" if distance > radius else "observed")
        statuses.append(reason)
        distances.append(distance if np.isfinite(distance) else None)
        if reason != "observed":
            tracked[i] = 0
    selection.update(frame_status=statuses, anchor_mask_distance_px=distances)
    drift_frames = [i for i, status in enumerate(statuses) if status == "anchor_track_disagreement"]
    if drift_frames:
        raise SkipBodyInference(selection, "anchor_track_disagreement", drift_frames)
    if not tracked.any():
        raise RuntimeError("Every tracked frame failed the calibrated wearer-location check")
    return tracked, selection


def run(args, inputs, output, *, resources=None):
    from EgoX.datasets.demo.pi3x_body4d_josh.stages import body as estimate_body

    source, meta = inputs["source"], inputs["meta"]
    video = source["source"] / "video.mp4"
    frames, fps = decode_video(video)
    if (len(frames) != meta["num_frames"] or frames.shape[1:3] != source["source_hw"]
            or not np.isclose(fps, meta["fps"], atol=1e-3)):
        raise ValueError("Decoded exo video disagrees with prepared timeline/calibration")
    h, w = source["image_hw"]
    if frames.shape[1:3] != (h, w):
        frames = np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in frames])
    save_npz(output / "camera_inputs.npz", intrinsics=source["Ks"], image_hw=[h, w],
        frame_indices=np.arange(len(frames)), source_frame_numbers=meta["source_frame_numbers"], fps=fps,
        exo_w2c=source["Es"], ego_w2c=inputs["targets"][0]["Es"],
        anchor_uv=inputs["anchor_uv"], anchor_valid=inputs["anchor_valid"], anchor_exo=inputs["anchor_exo"])

    def selector(a, v, f, cfg):
        return track_person(a, v, f, cfg, inputs["anchor_uv"], inputs["anchor_valid"], resources=resources)

    try:
        estimate_body(args, video, output, camera_path=output / "camera_inputs.npz",
                      frame_data=(frames, fps), person_tracker=selector, resources=resources)
    except SkipBodyInference as exc:
        save_json(output / "person.json", exc.selection)
        save_npz(output / "masks.npz", masks=np.zeros((len(frames), h, w), dtype=np.uint8),
                 frame_indices=np.arange(len(frames)), track_id=1)
        save_json(output / "body_skipped.json", dict(
            body_inference="skipped", skip_reason=exc.selection["skip_reason"],
            skip_frames=exc.selection["skip_frames"], num_frames=len(frames), fps=fps,
            source_frame_numbers=meta["source_frame_numbers"]))
        print(f"Skipping Body4D for this clip/view pair: {exc}; rendering white body videos", flush=True)
        return
    data = load_npz(output / "body.npz")
    human = reconstruct(data, args.body_model_root, device=args.device, batch_size=args.body_batch_size,
                        resources=resources)
    error = float(np.max(np.abs(human["vertices"] - data["vertices"])))
    if error > 1e-3:
        raise ValueError(f"SMPL-X parameters fail to reproduce Body4D vertices: {error}")
    human.update(
        source_frame_numbers=meta["source_frame_numbers"], image_hw=[h, w], fps=fps,
        coordinate_system="prepared OpenCV exo camera axes; independent Body4D model scale",
        regenerated_vertex_max_error=error)
    save_human(output / "human.npz", human, args.body_model_root, resources=resources)
    # The parameters reproduce geometry; do not retain a second mesh archive.
    (output / "body.npz").unlink()
    shutil.rmtree(output / "body_work")
