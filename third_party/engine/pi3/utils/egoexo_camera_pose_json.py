"""Build and validate EgoExo camera_pose JSON from legacy take files.

This module is independent from the camera-pose-based frame loader
(`pi3.utils.egoexo_take_data_pose_json`) and focuses on:
1) deriving `camera_pose/<take_uid>.json` from timesync/trajectory files, and
2) validating generated JSON against a reference `camera_pose` file.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - optional dependency
    tqdm = None

from pi3.utils.egoexo_take_data import (
    aria_intrinsics_to_K,
    gopro_intrinsics_to_KD,
    iter_timesync_rows,
    load_aria_intrinsics,
    load_closed_loop_tracking,
    load_device_camera,
    load_gopro_calibs,
    load_gopro_intrinsics,
    load_take_meta,
)

DEFAULT_EGO_CANONICAL_INTRINSICS = np.array(
    [[150.0, 0.0, 255.5], [0.0, 150.0, 255.5], [0.0, 0.0, 1.0]], dtype=np.float64
)
DEFAULT_EXO_UNDISTORT_BALANCE = 0.8


def _nearest_pose_after_on_tie(
    ts_arr: np.ndarray,
    mats: np.ndarray,
    ts_us: int,
) -> np.ndarray:
    """Nearest pose with tie-break toward the later sample.

    Reference camera_pose annotations are closer to this policy than the
    legacy iterator helper (`nearest_pose_array`) which ties toward "before".
    """
    i = int(np.searchsorted(ts_arr, ts_us))
    if i <= 0:
        return mats[0]
    if i >= len(ts_arr):
        return mats[-1]
    before = ts_arr[i - 1]
    after = ts_arr[i]
    return mats[i - 1] if (ts_us - before) < (after - ts_us) else mats[i]


def _find_ego_cam_id(take_meta: dict, ego_stream: str | None) -> str:
    for cam in take_meta.get("capture", {}).get("cameras", []):
        cam_id = str(cam.get("cam_id", ""))
        if cam.get("is_ego") and cam_id.startswith("aria"):
            return cam_id
    if ego_stream is not None and ego_stream.startswith("aria"):
        return ego_stream.split("_")[0]
    raise ValueError(
        f"Could not infer ego aria cam_id from take metadata for take={take_meta.get('take_name')}"
    )


def _select_ego_stream_key(
    fieldnames: list[str], aria_cam_id: str, requested_ego_stream: str | None
) -> str:
    frame_suffix = "_frame_number"
    candidates = sorted(
        key[: -len(frame_suffix)]
        for key in fieldnames
        if key.startswith(f"{aria_cam_id}_") and key.endswith(frame_suffix)
    )
    if requested_ego_stream is not None and requested_ego_stream in candidates:
        return requested_ego_stream

    preferred = f"{aria_cam_id}_214-1"
    if preferred in candidates:
        return preferred
    if len(candidates) > 0:
        return candidates[0]
    if requested_ego_stream is not None:
        return requested_ego_stream
    raise ValueError(f"No ego stream columns found in timesync.csv for {aria_cam_id}")


def _as_float_list(arr: np.ndarray) -> list:
    return np.asarray(arr, dtype=np.float64).tolist()


def _build_ego_intrinsics_from_mode(
    ego_intrinsics_mode: str,
    online_calibration_path: Path,
    ego_label: str,
) -> np.ndarray:
    if ego_intrinsics_mode == "canonical":
        return DEFAULT_EGO_CANONICAL_INTRINSICS.copy()
    if ego_intrinsics_mode == "online":
        aria_intrinsics = load_aria_intrinsics(str(online_calibration_path))
        intr = aria_intrinsics.get(ego_label)
        K = aria_intrinsics_to_K(intr)
        if K is None or np.asarray(K).shape != (3, 3):
            raise ValueError(
                f"Failed to build ego intrinsics from online calibration for label={ego_label}"
            )
        return np.asarray(K, dtype=np.float64)
    raise ValueError(
        f"Unsupported ego_intrinsics_mode={ego_intrinsics_mode}. "
        "Expected one of: canonical, online."
    )


def build_camera_pose_json_from_legacy_files(
    take_name: str,
    meta_root: str = "/data/egoexo",
    ego_stream: str | None = None,
    ego_label: str = "camera-rgb",
    ego_intrinsics_mode: str = "canonical",
    exo_undistort_balance: float = DEFAULT_EXO_UNDISTORT_BALANCE,
    *,
    take_meta: dict | None = None,
) -> dict:
    """Build poses in memory, optionally reusing an already loaded take record."""
    if take_meta is None:
        take_meta = load_take_meta(take_name, takes_path=str(Path(meta_root) / "takes.json"))
    if take_meta["take_name"] != take_name:
        raise ValueError("Take metadata belongs to a different take")
    take_root_meta = Path(meta_root) / take_meta["root_dir"]
    capture_root = Path(meta_root) / take_meta["capture"]["root_dir"]

    gopro_intrinsics = load_gopro_intrinsics(str(take_root_meta / "trajectory" / "gopro_calibs.csv"))
    gopro_poses = load_gopro_calibs(str(take_root_meta / "trajectory" / "gopro_calibs.csv"))
    ts_arr, world_device_mats = load_closed_loop_tracking(
        str(take_root_meta / "trajectory" / "closed_loop_trajectory.csv")
    )
    T_device_cam = np.asarray(
        load_device_camera(
            str(take_root_meta / "trajectory" / "online_calibration.jsonl"),
            label=ego_label,
        ),
        dtype=np.float64,
    )
    ego_intrinsics_K = _build_ego_intrinsics_from_mode(
        ego_intrinsics_mode=ego_intrinsics_mode,
        online_calibration_path=take_root_meta / "trajectory" / "online_calibration.jsonl",
        ego_label=ego_label,
    )

    timesync_path = capture_root / "timesync.csv"
    with timesync_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []

    aria_cam_id = _find_ego_cam_id(take_meta, ego_stream)
    selected_ego_stream = _select_ego_stream_key(fieldnames, aria_cam_id, ego_stream)
    ego_frame_key = f"{selected_ego_stream}_frame_number"
    ego_ts_key = f"{selected_ego_stream}_capture_timestamp_ns"
    if ego_frame_key not in fieldnames or ego_ts_key not in fieldnames:
        raise KeyError(
            f"timesync.csv missing expected ego columns: {ego_frame_key}, {ego_ts_key}"
        )

    start_idx = int(take_meta["timesync_start_idx"]) + 1
    # camera_pose annotations stop one row earlier than the legacy iterator bound.
    end_idx = int(take_meta["timesync_end_idx"]) - 2

    camera_pose: dict[str, dict] = {
        "metadata": {
            "take_name": take_meta["take_name"],
            "take_uid": take_meta["take_uid"],
        }
    }

    exo_cam_ids = sorted(
        cam_id for cam_id in gopro_intrinsics.keys() if cam_id.startswith("cam") and cam_id in gopro_poses
    )
    for cam_id in exo_cam_ids:
        intr = gopro_intrinsics[cam_id]
        K_raw, D = gopro_intrinsics_to_KD(intr)
        if K_raw is None or D is None:
            continue
        width = int(intr["image_width"])
        height = int(intr["image_height"])
        K_rect = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            np.asarray(K_raw, dtype=np.float64),
            np.asarray(D, dtype=np.float64),
            (width, height),
            np.eye(3, dtype=np.float64),
            balance=float(exo_undistort_balance),
        )
        T_world_cam = np.asarray(gopro_poses[cam_id], dtype=np.float64)
        T_cam_world = np.linalg.inv(T_world_cam)[:3, :4]
        camera_pose[cam_id] = {
            "camera_intrinsics": _as_float_list(K_rect),
            "camera_extrinsics": _as_float_list(T_cam_world),
            "distortion_coeffs": _as_float_list(np.asarray(D, dtype=np.float64).reshape(-1)[:4]),
        }

    ego_w2c_by_frame: dict[str, list] = {}
    for row_idx, row in iter_timesync_rows(str(timesync_path), start_idx, end_idx):
        if row.get(ego_frame_key) in (None, ""):
            continue
        ts_ns_raw = row.get(ego_ts_key)
        if ts_ns_raw in (None, ""):
            continue
        ts_ns = int(float(ts_ns_raw))
        ts_us = ts_ns // 1000
        local_idx = int(row_idx - start_idx)
        T_world_device = np.asarray(
            _nearest_pose_after_on_tie(ts_arr, world_device_mats, ts_us), dtype=np.float64
        )
        T_world_cam = T_world_device @ T_device_cam
        T_cam_world = np.linalg.inv(T_world_cam)[:3, :4]
        ego_w2c_by_frame[str(local_idx)] = _as_float_list(T_cam_world)

    camera_pose[aria_cam_id] = {
        "camera_intrinsics": _as_float_list(ego_intrinsics_K),
        "camera_extrinsics": ego_w2c_by_frame,
    }
    return camera_pose


def _max_abs_diff(a: object, b: object) -> float:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        return float("inf")
    if arr_a.size == 0:
        return 0.0
    return float(np.max(np.abs(arr_a - arr_b)))


def compare_camera_pose_json_dicts(
    reference: dict,
    candidate: dict,
    atol: float = 1e-5,
) -> dict:
    """Compare two camera_pose json payloads and return a structured report."""
    report = {
        "all_match": True,
        "max_abs_diff": 0.0,
        "num_differences": 0,
        "differences": [],
    }

    def _note_diff(message: str, diff: float | None = None) -> None:
        report["all_match"] = False
        report["num_differences"] += 1
        report["differences"].append(message)
        if diff is not None and np.isfinite(diff):
            report["max_abs_diff"] = max(float(report["max_abs_diff"]), float(diff))

    ref_top = set(reference.keys())
    cand_top = set(candidate.keys())
    missing_top = sorted(ref_top - cand_top)
    extra_top = sorted(cand_top - ref_top)
    if missing_top:
        _note_diff(f"Missing top-level keys: {missing_top}")
    if extra_top:
        _note_diff(f"Unexpected top-level keys: {extra_top}")

    shared_top = sorted(ref_top & cand_top)
    for key in shared_top:
        if key == "metadata":
            ref_meta = reference.get("metadata", {})
            cand_meta = candidate.get("metadata", {})
            if ref_meta != cand_meta:
                _note_diff(
                    f"metadata mismatch: reference={ref_meta}, candidate={cand_meta}"
                )
            continue

        ref_cam = reference.get(key, {})
        cand_cam = candidate.get(key, {})
        if not isinstance(ref_cam, dict) or not isinstance(cand_cam, dict):
            _note_diff(f"{key}: non-dict camera entry")
            continue

        for field in ("camera_intrinsics", "distortion_coeffs"):
            if field in ref_cam or field in cand_cam:
                if field not in ref_cam:
                    _note_diff(f"{key}.{field} missing in reference")
                    continue
                if field not in cand_cam:
                    _note_diff(f"{key}.{field} missing in candidate")
                    continue
                diff = _max_abs_diff(ref_cam[field], cand_cam[field])
                if not np.isfinite(diff) or diff > float(atol):
                    _note_diff(f"{key}.{field} diff={diff:.6g} > atol={atol}", diff)
                else:
                    report["max_abs_diff"] = max(float(report["max_abs_diff"]), float(diff))

        if "camera_extrinsics" in ref_cam or "camera_extrinsics" in cand_cam:
            if "camera_extrinsics" not in ref_cam:
                _note_diff(f"{key}.camera_extrinsics missing in reference")
                continue
            if "camera_extrinsics" not in cand_cam:
                _note_diff(f"{key}.camera_extrinsics missing in candidate")
                continue
            ref_extr = ref_cam["camera_extrinsics"]
            cand_extr = cand_cam["camera_extrinsics"]
            if isinstance(ref_extr, dict) and isinstance(cand_extr, dict):
                ref_frames = set(ref_extr.keys())
                cand_frames = set(cand_extr.keys())
                missing_frames = sorted(ref_frames - cand_frames, key=lambda x: int(x))
                extra_frames = sorted(cand_frames - ref_frames, key=lambda x: int(x))
                if missing_frames:
                    _note_diff(
                        f"{key}.camera_extrinsics missing frame keys "
                        f"(count={len(missing_frames)}): {missing_frames[:10]}"
                    )
                if extra_frames:
                    _note_diff(
                        f"{key}.camera_extrinsics unexpected frame keys "
                        f"(count={len(extra_frames)}): {extra_frames[:10]}"
                    )
                for frame_key in sorted(ref_frames & cand_frames, key=lambda x: int(x)):
                    diff = _max_abs_diff(ref_extr[frame_key], cand_extr[frame_key])
                    if not np.isfinite(diff) or diff > float(atol):
                        _note_diff(
                            f"{key}.camera_extrinsics[{frame_key}] diff={diff:.6g} > atol={atol}",
                            diff,
                        )
                    else:
                        report["max_abs_diff"] = max(float(report["max_abs_diff"]), float(diff))
            else:
                diff = _max_abs_diff(ref_extr, cand_extr)
                if not np.isfinite(diff) or diff > float(atol):
                    _note_diff(
                        f"{key}.camera_extrinsics diff={diff:.6g} > atol={atol}",
                        diff,
                    )
                else:
                    report["max_abs_diff"] = max(float(report["max_abs_diff"]), float(diff))

    return report


def compare_camera_pose_json_paths(
    reference_json_path: str | Path,
    candidate_json_path: str | Path,
    atol: float = 1e-5,
) -> dict:
    with Path(reference_json_path).open("r") as f:
        reference = json.load(f)
    with Path(candidate_json_path).open("r") as f:
        candidate = json.load(f)
    return compare_camera_pose_json_dicts(reference=reference, candidate=candidate, atol=atol)


def generate_camera_pose_json_for_take(
    take_name: str,
    output_json_path: str | Path,
    meta_root: str = "/data/egoexo",
    ego_stream: str | None = None,
    ego_label: str = "camera-rgb",
    ego_intrinsics_mode: str = "canonical",
    exo_undistort_balance: float = DEFAULT_EXO_UNDISTORT_BALANCE,
) -> Path:
    camera_pose = build_camera_pose_json_from_legacy_files(
        take_name=take_name,
        meta_root=meta_root,
        ego_stream=ego_stream,
        ego_label=ego_label,
        ego_intrinsics_mode=ego_intrinsics_mode,
        exo_undistort_balance=exo_undistort_balance,
    )
    out_path = Path(output_json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(camera_pose, f, indent=2)
    return out_path


def _resolve_camera_pose_json_path(
    take_meta: dict,
    meta_root: str,
    ego_pose_root: str | None = None,
    ego_pose_split: str | None = None,
) -> Path:
    root = (
        Path(ego_pose_root)
        if ego_pose_root is not None
        else Path(meta_root) / "annotations" / "ego_pose"
    )
    splits = [ego_pose_split] if ego_pose_split is not None else ["train", "val", "test"]
    take_uid = take_meta.get("take_uid")
    if take_uid is None:
        raise FileNotFoundError(
            "camera_pose json lookup requires take_uid, but it is missing in take metadata "
            f"under {root} (searched splits={splits})"
        )
    for split in splits:
        path = root / split / "camera_pose" / f"{take_uid}.json"
        if path.exists():
            return path
    raise FileNotFoundError(
        f"camera_pose json not found for take_uid={take_uid} under {root} "
        f"(searched splits={splits})"
    )


def _resolve_default_generated_camera_pose_path(
    take_name: str,
    meta_root: str,
    output_root: str | None = None,
) -> Path:
    take_meta = load_take_meta(take_name, takes_path=str(Path(meta_root) / "takes.json"))
    if output_root is None:
        base = Path(meta_root) / "annotations" / "ego_pose" / "generated" / "camera_pose"
    else:
        base = Path(output_root)
    return base / f"{take_meta['take_uid']}.json"


def _resolve_default_generated_output_dir(meta_root: str, output_root: str | None = None) -> Path:
    if output_root is None:
        return Path(meta_root) / "annotations" / "ego_pose" / "generated" / "camera_pose"
    return Path(output_root)


def _load_all_take_names(meta_root: str) -> list[str]:
    takes_path = Path(meta_root) / "takes.json"
    with takes_path.open("r") as f:
        takes = json.load(f)
    names = sorted(
        str(t["take_name"])
        for t in takes
        if isinstance(t, dict) and t.get("take_name") is not None
    )
    return names


def _process_one_take(
    args: argparse.Namespace,
    take_name: str,
    output_path_override: Path | None = None,
    log_fn=print,
) -> tuple[bool, str]:
    take_meta = load_take_meta(take_name, takes_path=str(Path(args.meta_root) / "takes.json"))
    output_path = (
        output_path_override
        if output_path_override is not None
        else _resolve_default_generated_camera_pose_path(
            take_name=take_name,
            meta_root=args.meta_root,
            output_root=args.output_root,
        )
    )
    existing_reference_path: Path | None = None
    try:
        existing_reference_path = _resolve_camera_pose_json_path(
            take_meta=take_meta,
            meta_root=args.meta_root,
            ego_pose_root=None,
            ego_pose_split=None,
        )
    except FileNotFoundError:
        existing_reference_path = None

    if args.use_existing_reference_if_available and existing_reference_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.resolve() == existing_reference_path.resolve():
            generated_path = output_path
            log_fn(f"[{take_name}] using existing reference in place: {existing_reference_path}")
        else:
            shutil.copy2(existing_reference_path, output_path)
            generated_path = output_path
            log_fn(
                f"[{take_name}] copied existing reference: "
                f"{existing_reference_path} -> {generated_path}"
            )
    else:
        generated_path = generate_camera_pose_json_for_take(
            take_name=take_name,
            output_json_path=output_path,
            meta_root=args.meta_root,
            ego_stream=args.ego_stream,
            ego_label=args.ego_label,
            ego_intrinsics_mode=args.ego_intrinsics_mode,
            exo_undistort_balance=args.exo_undistort_balance,
        )
        log_fn(f"[{take_name}] wrote: {generated_path}")

    reference_path: Path | None = None
    if args.validate_against_json is not None:
        reference_path = Path(args.validate_against_json)
    elif args.validate_existing:
        reference_path = existing_reference_path
        if reference_path is None:
            msg = f"[{take_name}] [WARN] no reference camera_pose found."
            log_fn(msg)
            return True, msg

    if reference_path is not None:
        report = compare_camera_pose_json_paths(
            reference_json_path=reference_path,
            candidate_json_path=generated_path,
            atol=float(args.atol),
        )
        msg = (
            f"[{take_name}] validation: all_match={report['all_match']}, "
            f"max_abs_diff={report['max_abs_diff']:.6g}, "
            f"num_differences={report['num_differences']}"
        )
        log_fn(msg)
        if report["differences"]:
            for diff_msg in report["differences"][:10]:
                log_fn(f"  - {diff_msg}")
        return bool(report["all_match"]), msg

    return True, f"[{take_name}] generated without validation"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate ego_pose camera_pose json from legacy EgoExo files "
            "(timesync + trajectory csv/jsonl), and optionally validate against "
            "an existing camera_pose json."
        )
    )
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument("--take-name", help="Single EgoExo take_name.")
    target_group.add_argument(
        "--all-takes",
        action="store_true",
        help="Iterate over all takes in <meta-root>/takes.json.",
    )
    parser.add_argument("--meta-root", default="/data/egoexo", help="EgoExo metadata root")
    parser.add_argument(
        "--output-json",
        default=None,
        help=(
            "Output json path. If omitted, defaults to "
            "<meta-root>/annotations/ego_pose/generated/camera_pose/<take_uid>.json"
        ),
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Optional output folder when --output-json is omitted.",
    )
    parser.add_argument(
        "--ego-stream",
        default=None,
        help="Optional ego stream key prefix, e.g. aria02_214-1.",
    )
    parser.add_argument(
        "--ego-label",
        default="camera-rgb",
        help="Aria label in online_calibration.jsonl for ego extrinsics.",
    )
    parser.add_argument(
        "--ego-intrinsics-mode",
        choices=["canonical", "online"],
        default="canonical",
        help=(
            "Ego intrinsics source for generated camera_pose aria entry. "
            "'canonical' matches existing annotations (150/255.5)."
        ),
    )
    parser.add_argument(
        "--exo-undistort-balance",
        type=float,
        default=DEFAULT_EXO_UNDISTORT_BALANCE,
        help="Balance used to derive exo rectified intrinsics from gopro_calibs.",
    )
    parser.add_argument(
        "--validate-existing",
        action="store_true",
        help="Validate generated json against existing annotations/ego_pose/*/camera_pose/<take_uid>.json.",
    )
    parser.add_argument(
        "--validate-against-json",
        default=None,
        help="Validate generated json against this reference json path.",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-5,
        help="Absolute tolerance for numeric validation.",
    )
    parser.add_argument(
        "--max-takes",
        type=int,
        default=None,
        help="Optional cap when using --all-takes (for debugging).",
    )
    parser.add_argument(
        "--use-existing-reference-if-available",
        action="store_true",
        help=(
            "If reference camera_pose json exists for a take, copy/use it directly "
            "as output instead of regenerating from legacy files."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.all_takes and args.output_json is not None:
        raise ValueError("--output-json cannot be used with --all-takes. Use --output-root instead.")

    if args.take_name is not None:
        output_override = Path(args.output_json) if args.output_json is not None else None
        ok, _ = _process_one_take(args, args.take_name, output_override, log_fn=print)
        if not ok:
            raise SystemExit(1)
        return

    take_names = _load_all_take_names(args.meta_root)
    if args.max_takes is not None:
        take_names = take_names[: max(0, int(args.max_takes))]
    out_dir = _resolve_default_generated_output_dir(args.meta_root, args.output_root)
    print(f"Output directory: {out_dir}")
    print(f"Processing takes: {len(take_names)}")

    failed: list[tuple[str, str]] = []
    succeeded = 0
    log_fn = print
    take_iter = take_names
    if tqdm is not None:
        take_iter = tqdm(take_names, total=len(take_names), desc="Takes", unit="take")
        log_fn = tqdm.write
    for idx, take_name in enumerate(take_iter, start=1):
        log_fn(f"\n[{idx}/{len(take_names)}] {take_name}")
        try:
            ok, msg = _process_one_take(args, take_name, log_fn=log_fn)
            if ok:
                succeeded += 1
            else:
                failed.append((take_name, msg))
        except Exception as exc:  # continue and report at the end
            msg = f"{type(exc).__name__}: {exc}"
            failed.append((take_name, msg))
            log_fn(f"[{take_name}] [ERROR] {msg}")

    print(
        f"\nDone. succeeded={succeeded}, failed={len(failed)}, total={len(take_names)}"
    )
    if failed:
        print("Failed takes:")
        for take_name, msg in failed[:100]:
            print(f"  - {take_name}: {msg}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
