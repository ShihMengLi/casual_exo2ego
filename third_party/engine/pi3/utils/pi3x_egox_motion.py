"""Motion-scoring helpers for selecting high-motion clips."""

from contextlib import nullcontext
from typing import Callable

import cv2
import numpy as np
import torch


MOTION_SCORE_HEIGHT_PX = 224


def load_raft_components(
    motion_device: torch.device,
) -> tuple[torch.nn.Module, Callable]:
    try:
        from torchvision.models.optical_flow import (
            Raft_Small_Weights,
            raft_small,
        )
    except ImportError as exc:
        raise RuntimeError(
            "RAFT motion scoring requires torchvision with optical flow models."
        ) from exc

    weights = Raft_Small_Weights.C_T_V2
    raft = raft_small(weights=weights, progress=True)

    raft = raft.to(motion_device).eval()
    return raft, weights.transforms()


def extract_item_frame_index(item: dict) -> int:
    for exo_payload in item.get("exo", {}).values():
        frame_idx = exo_payload.get("frame_index")
        if frame_idx is not None:
            return int(frame_idx)
    ego_payload = item.get("ego")
    if isinstance(ego_payload, dict):
        frame_idx = ego_payload.get("frame_index")
        if frame_idx is not None:
            return int(frame_idx)
    raise RuntimeError("Failed to determine take-local frame index for a frame item.")


def _resize_exo_frame_for_motion(
    frame_bgr: np.ndarray, target_height: int | None
) -> torch.Tensor:
    if frame_bgr.dtype != np.uint8:
        frame_bgr = np.clip(frame_bgr, 0, 255).astype(np.uint8)
    if target_height is not None and target_height > 0 and frame_bgr.shape[0] != target_height:
        scale = float(target_height) / float(frame_bgr.shape[0])
        target_width = max(1, int(round(float(frame_bgr.shape[1]) * scale)))
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        frame_bgr = cv2.resize(
            frame_bgr,
            (target_width, target_height),
            interpolation=interpolation,
        )
    frame_rgb = np.ascontiguousarray(frame_bgr[..., ::-1])
    return torch.from_numpy(frame_rgb).permute(2, 0, 1)


def _pad_images_to_8(
    img1: torch.Tensor,
    img2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    h, w = int(img1.shape[-2]), int(img1.shape[-1])
    pad_h = (8 - (h % 8)) % 8
    pad_w = (8 - (w % 8)) % 8
    if pad_h == 0 and pad_w == 0:
        return img1, img2, 0, 0
    img1 = torch.nn.functional.pad(img1, (0, pad_w, 0, pad_h), mode="replicate")
    img2 = torch.nn.functional.pad(img2, (0, pad_w, 0, pad_h), mode="replicate")
    return img1, img2, pad_h, pad_w


def select_top_motion_clips(
    take_name: str,
    range_start: int,
    range_end: int,
    indexed_clip_ranges: list[tuple[int, int, int]],
    frame_items: list[tuple[int, dict]],
    motion_top_k: int,
    raft_model: torch.nn.Module,
    raft_preprocess: Callable,
    motion_device: torch.device,
    use_smallest_camera_idx: bool = False,
) -> list[tuple[int, int, int, float]]:
    if len(indexed_clip_ranges) == 0:
        return []

    n_frames = (range_end - range_start) + 1
    frame_scores = np.zeros(n_frames, dtype=np.float32)
    frame_scored = np.zeros(n_frames, dtype=bool)
    prev_frames_by_cam: dict[str, torch.Tensor] = {}

    selected_cam_ids: list[str] | None = None
    for frame_idx, item in frame_items:
        exo = item.get("exo", {})
        if selected_cam_ids is None:
            if use_smallest_camera_idx:
                selected_cam_ids = sorted(exo.keys())[:1]
            else:
                selected_cam_ids = sorted(exo.keys())
            if selected_cam_ids:
                print(f"Motion scoring exo cameras: {selected_cam_ids}")
            else:
                print("No exo cameras available for RAFT motion scoring.")
        if not selected_cam_ids:
            continue

        current_frames_by_cam: dict[str, torch.Tensor] = {}
        for cam_id in selected_cam_ids:
            cam_payload = exo.get(cam_id)
            if cam_payload is None:
                continue
            frame_bgr = cam_payload.get("frame_bgr")
            if frame_bgr is None:
                continue
            current_frames_by_cam[cam_id] = _resize_exo_frame_for_motion(
                frame_bgr,
                MOTION_SCORE_HEIGHT_PX,
            )

        batch_prev: list[torch.Tensor] = []
        batch_curr: list[torch.Tensor] = []
        for cam_id, current_frame in current_frames_by_cam.items():
            prev_frame = prev_frames_by_cam.get(cam_id)
            if prev_frame is not None and prev_frame.shape == current_frame.shape:
                batch_prev.append(prev_frame)
                batch_curr.append(current_frame)
            prev_frames_by_cam[cam_id] = current_frame

        if not batch_prev:
            continue

        img1 = torch.stack(batch_prev, dim=0).to(motion_device, non_blocking=True)
        img2 = torch.stack(batch_curr, dim=0).to(motion_device, non_blocking=True)
        img1, img2 = raft_preprocess(img1, img2)
        img1, img2, pad_h, pad_w = _pad_images_to_8(img1, img2)

        autocast_ctx = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if motion_device.type == "cuda"
            else nullcontext()
        )
        with torch.no_grad():
            with autocast_ctx:
                flow = raft_model(img1, img2)[-1]
        if pad_h > 0:
            flow = flow[..., :-pad_h, :]
        if pad_w > 0:
            flow = flow[..., :, :-pad_w]
        motion_mag = torch.linalg.vector_norm(flow.float(), ord=2, dim=1)
        score = float(motion_mag.mean(dim=(1, 2)).mean().item())

        frame_pos = frame_idx - range_start
        if 0 <= frame_pos < n_frames:
            frame_scores[frame_pos] = score
            frame_scored[frame_pos] = True

    scored_clips: list[tuple[int, int, int, float]] = []
    for clip_idx, clip_start, clip_end in indexed_clip_ranges:
        pair_start = clip_start + 1
        if pair_start > clip_end:
            clip_score = 0.0
        else:
            s = pair_start - range_start
            e = (clip_end - range_start) + 1
            if s >= e:
                clip_score = 0.0
            else:
                clip_score = float(frame_scores[s:e].mean()) if frame_scored[s:e].any() else 0.0
        scored_clips.append((clip_idx, clip_start, clip_end, clip_score))

    scored_sorted = sorted(scored_clips, key=lambda x: (-x[3], x[1], x[0]))
    top_k = min(int(motion_top_k), len(scored_sorted))
    selected = sorted(scored_sorted[:top_k], key=lambda x: x[1])

    print(f"Motion-ranked clips for take {take_name}: keeping top {top_k}/{len(scored_clips)}")
    for rank_idx, (clip_idx, clip_start, clip_end, score) in enumerate(scored_sorted[:top_k], start=1):
        print(
            f"  rank={rank_idx:02d} clip_idx={clip_idx:03d} "
            f"range=[{clip_start}, {clip_end}] motion_score={score:.6f}"
        )

    return selected
