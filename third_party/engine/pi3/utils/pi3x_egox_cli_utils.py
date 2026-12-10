"""Shared helper functions for notebooks/pi3x_egox.py CLI flow."""

import argparse
import csv
from pathlib import Path
import re

import numpy as np
import torch

from pi3.utils.egoexo_take_data import load_take_meta


def parse_fixed_cycle_order(fixed_cycle_order: str | None) -> list[int] | None:
    if fixed_cycle_order is None:
        return None
    order = [int(x.strip()) for x in fixed_cycle_order.split(",") if x.strip()]
    return order if order else None


def to_numpy(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def get_take_local_frame_count(take_name: str, meta_root: str) -> int:
    take = load_take_meta(take_name, takes_path=str(Path(meta_root) / "takes.json"))
    start_idx = int(take["timesync_start_idx"]) + 1
    end_idx = int(take["timesync_end_idx"]) - 1
    total = end_idx - start_idx + 1
    if total <= 0:
        raise RuntimeError(
            f"Invalid take-local frame count for {take_name}: start_idx={start_idx}, end_idx={end_idx}"
        )
    return total


def resolve_requested_range(
    take_name: str,
    meta_root: str,
    start_frame: int | None,
    end_frame: int | None,
) -> tuple[int, int, int]:
    total_frames = get_take_local_frame_count(take_name, meta_root)
    start = 0 if start_frame is None else int(start_frame)
    end = (total_frames - 1) if end_frame is None else int(end_frame)

    if start < 0:
        start += total_frames
    if end < 0:
        end += total_frames

    if start < 0 or start >= total_frames:
        raise ValueError(
            f"start_frame ({start_frame}) resolves to {start}, which is out of range "
            f"for take {take_name} with {total_frames} frames."
        )
    if end < 0 or end >= total_frames:
        raise ValueError(
            f"end_frame ({end_frame}) resolves to {end}, which is out of range "
            f"for take {take_name} with {total_frames} frames."
        )
    if start > end:
        raise ValueError(f"start_frame ({start}) must be <= end_frame ({end})")
    return start, end, total_frames


def build_clip_ranges(
    start_frame: int,
    end_frame: int,
    clip_length: int | None,
    clip_stride: int | None,
) -> list[tuple[int, int]]:
    if clip_length is None:
        return [(start_frame, end_frame)]
    if clip_length <= 0:
        raise ValueError(f"clip_length must be > 0, got {clip_length}")
    stride = clip_length if clip_stride is None else int(clip_stride)
    if stride <= 0:
        raise ValueError(f"clip_stride must be > 0, got {stride}")

    clips: list[tuple[int, int]] = []
    s = start_frame
    while s <= end_frame:
        e = min(s + clip_length - 1, end_frame)
        clips.append((s, e))
        s += stride
    return clips


def _parse_frame_range(frame_range: str) -> tuple[int, int]:
    match = re.match(r"^\s*(\d+)\s*[-:]\s*(\d+)\s*$", frame_range)
    if match is None:
        raise ValueError(
            f"Invalid frame_range '{frame_range}'. Expected format like '877-925'."
        )
    start = int(match.group(1))
    end = int(match.group(2))
    if start > end:
        raise ValueError(f"Invalid frame_range '{frame_range}': start > end.")
    return start, end


def _load_clip_ranges_csv(
    csv_path: Path,
) -> dict[str, list[tuple[int, int, int]]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Clip ranges CSV not found: {csv_path}")
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    if len(lines) == 0:
        raise ValueError(f"Clip ranges CSV is empty: {csv_path}")
    first_line = lines[0].strip()
    delimiter = "|" if "|" in first_line else ","
    clips_by_take: dict[str, list[tuple[int, int, int]]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.reader(fp, delimiter=delimiter)
        first_row = next(reader, None)
        if first_row is None:
            raise ValueError(f"Clip ranges CSV is empty: {csv_path}")
        first_row_is_header = len(first_row) >= 2 and (
            first_row[0].strip().lower() in {"task_name", "take_name"}
            or first_row[1].strip().lower() == "frame_range"
        )
        if not first_row_is_header:
            row = first_row
            if len(row) < 2:
                raise ValueError(
                    f"Malformed clip range row 1 in {csv_path}: expected >=2 columns."
                )
            take_name = row[0].strip()
            frame_range = row[1].strip()
            if not take_name:
                raise ValueError(f"Missing take name in row 1 of {csv_path}.")
            start, end = _parse_frame_range(frame_range)
            clips_by_take.setdefault(take_name, []).append((1, start, end))
        for csv_row_idx, row in enumerate(reader, start=2):
            if len(row) == 0 or all(not x.strip() for x in row):
                continue
            if len(row) < 2:
                raise ValueError(
                    f"Malformed clip range row {csv_row_idx} in {csv_path}: expected >=2 columns."
                )
            take_name = row[0].strip()
            frame_range = row[1].strip()
            if not take_name:
                raise ValueError(
                    f"Missing take name in row {csv_row_idx} of {csv_path}."
                )
            start, end = _parse_frame_range(frame_range)
            clips_by_take.setdefault(take_name, []).append((csv_row_idx, start, end))
    if len(clips_by_take) == 0:
        raise ValueError(f"No clip ranges found in {csv_path}.")
    return clips_by_take


def path_with_suffix(path: str, suffix: str) -> str:
    p = Path(path)
    return str(p.with_name(f"{p.stem}_{suffix}{p.suffix}"))


def resolve_take_output_dir(output_root: str, take_name: str) -> Path:
    out_dir = Path(output_root) / "takes" / take_name
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def resolve_export_path(
    args: argparse.Namespace,
    take_output_dir: Path,
    output_suffix: str | None,
) -> Path | None:
    if args.export_predictions_npz is None:
        return None
    export_path = Path(args.export_predictions_npz)
    if not export_path.is_absolute():
        export_path = take_output_dir / export_path
    if output_suffix is not None:
        export_path = Path(path_with_suffix(str(export_path), output_suffix))
    return export_path


def clip_outputs_exist(
    args: argparse.Namespace,
    take_output_dir: Path,
    output_suffix: str | None,
) -> bool:
    has_expected_outputs = False

    export_path = resolve_export_path(args, take_output_dir, output_suffix)
    if export_path is not None:
        has_expected_outputs = True
        if not export_path.exists():
            return False

    return has_expected_outputs
