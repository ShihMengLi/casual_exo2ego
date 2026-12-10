"""Isolated visible-body camera trial. Production modules/results are read-only.

Compare torso and balanced torso/pelvis/limb fits with the saved head-supported
baseline. Export fixed-head-scale and independently body-scaled candidates, plus
a hybrid that preserves every previously valid camera exactly. Nothing here
claims that a body-supported camera has a measured head orientation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.ndimage import binary_erosion

from EgoX.datasets.davis.ego_camera import run
from EgoX.datasets.davis.ego_camera.geometry import HeadModel, rasterize, resize_intrinsics, depth_edges
from EgoX.datasets.davis.ego_camera.robust import ransac_scale_translation, robust_center, sequence_scale

DATA = ROOT / "EgoX/datasets/davis"
# Body meters; deliberately keep the production residual tolerance unchanged.
MIN_BODY_POINTS = 60
MIN_BODY_FRACTION = .6
MIN_REGION_POINTS = 20
REGION_MASS = {2: .45, 3: .35, 4: .05, 5: .05, 6: .05, 7: .05}
REGION_NAMES = {1: "head", 2: "torso", 3: "pelvis", 4: "left_leg", 5: "right_leg",
                6: "left_arm", 7: "right_arm"}


def finite(x):
    return float(x) if np.isfinite(x) else None


def stats(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return {"n": int(len(a)), "median": finite(np.median(a)) if len(a) else None,
            "p90": finite(np.percentile(a, 90)) if len(a) else None,
            "max": finite(a.max()) if len(a) else None}


def extended_regions(model, path):
    """Preserve existing head/torso labels; subdivide previously unused faces."""
    with np.load(path, allow_pickle=False) as z:
        weights = z["weights"]
    groups = {3: [0, 1, 2], 4: [4, 7, 10], 5: [5, 8, 11],
              6: [16, 18, 20], 7: [17, 19, 21]}
    labels = list(groups)
    scores = np.stack([weights[:, joints].sum(axis=1)[model.faces].mean(axis=1)
                       for joints in groups.values()], axis=1)
    regions = model.regions.copy()
    eligible = (regions == 0) & (scores.max(axis=1) > .5)
    regions[eligible] = np.array(labels)[scores[eligible].argmax(axis=1)]
    return regions


def collect_body_samples(args, data, model):
    """Same-pixel visible surface matches, masked and confidence/edge filtered."""
    n, h, w = data["depth"].shape
    K = resize_intrinsics(data["bc"]["intrinsics"], data["bc"]["image_hw"], (h, w))
    regions = extended_regions(model, args.body_model)
    samples = [[None] * n for _ in data["chosen"]]
    for frame in range(n):
        z, owner, region = rasterize(data["body"]["vertices"][:, frame], model.faces, regions,
                                    data["body"]["observed"][:, frame], K[frame], h, w)
        good = ((data["confidence"][frame] >= args.confidence)
                & np.isfinite(data["points"][frame]).all(axis=-1)
                & ~depth_edges(data["depth"][frame], args.edge_threshold))
        for index, person in enumerate(data["chosen"]):
            if not data["body"]["observed"][person, frame]:
                continue
            mask = binary_erosion(data["masks"][person, frame], iterations=1)
            chunks = []
            for label in REGION_MASS:
                select = good & mask & binary_erosion((owner == person) & (region == label))
                ids = np.flatnonzero(select)
                # Region-local seed: removing another region never changes these samples.
                rng = np.random.default_rng(frame * 101 + person * 100003 + label)
                if len(ids) > args.samples:
                    ids = rng.choice(ids, args.samples, replace=False)
                if not len(ids):
                    continue
                yy, xx = np.unravel_index(ids, (h, w))
                body_z = z[yy, xx]
                x = np.column_stack(((xx-K[frame, 0, 2])*body_z/K[frame, 0, 0],
                                     (yy-K[frame, 1, 2])*body_z/K[frame, 1, 1], body_z))
                x -= data["eyes"][index, frame].mean(axis=0)
                pose = data["pc"]["c2w"][frame]
                y = (data["points"][frame, yy, xx]-pose[:3, 3]) @ pose[:3, :3]
                confidence = data["confidence"][frame, yy, xx].astype(float)
                chunks.append((x, y, confidence, np.full(len(ids), label, np.int8),
                               np.column_stack((xx, yy))))
            if chunks:
                samples[index][frame] = tuple(np.concatenate([c[k] for c in chunks]) for k in range(5))
        if frame % 25 == 0 or frame == n-1:
            print(f"  body samples {frame+1}/{n}", flush=True)
    return samples


def select_sample(sample, mode):
    if sample is None:
        return None
    labels = sample[3]
    keep = labels == 2 if mode == "torso" else labels >= 2
    if keep.sum() < MIN_BODY_POINTS:
        return None
    x, y, confidence, labels, pixels = [a[keep] for a in sample]
    weights = np.zeros(len(x))
    for label in np.unique(labels):
        region = labels == label
        weights[region] = REGION_MASS[int(label)] * confidence[region] / confidence[region].sum()
    return x, y, weights, labels, pixels


def support_check(sample, inliers):
    """Require distributed support including torso/pelvis, not a lone limb."""
    x, _, weights, labels, _ = sample
    count = int(inliers.sum())
    balanced_fraction = float(weights[inliers].sum()/weights.sum())
    supported = [int(label) for label in np.unique(labels)
                 if np.count_nonzero(inliers & (labels == label)) >= MIN_REGION_POINTS
                 and np.mean(inliers[labels == label]) >= MIN_BODY_FRACTION]
    spread = np.zeros(3)
    if count >= 3:
        centered = x[inliers] - np.median(x[inliers], axis=0)
        _, _, axes = np.linalg.svd(centered, full_matrices=False)
        projected = centered @ axes.T
        spread = np.percentile(projected, 90, axis=0)-np.percentile(projected, 10, axis=0)
    accepted = (count >= MIN_BODY_POINTS and balanced_fraction >= MIN_BODY_FRACTION
                and any(label in supported for label in (2, 3))
                and spread[0] >= .12 and spread[1] >= .06)
    return bool(accepted), dict(inliers=count, balanced_fraction=balanced_fraction,
                               supported_regions=supported, span_major_m=float(spread[0]),
                               span_minor_m=float(spread[1]))


def fit_body_sequence(args, sequence, mode, reference_scale=np.nan):
    """Fit independent body scale; also evaluate the saved head-derived scale."""
    n = len(sequence)
    chosen = [select_sample(s, mode) for s in sequence]
    frame_scales, quality = np.full(n, np.nan), np.zeros(n)
    for frame, sample in enumerate(chosen):
        if sample is None:
            continue
        fit = ransac_scale_translation(*sample[:3], seed=701+frame,
                                       iterations=args.ransac_iterations, tolerance=args.tolerance)
        if fit is None:
            continue
        scale, _, inliers = fit
        accepted, info = support_check(sample, inliers)
        if accepted:
            frame_scales[frame], quality[frame] = scale, info["balanced_fraction"]
    independent_scale, consistent = sequence_scale(frame_scales, quality)
    if consistent.sum() < args.min_scale_frames:
        independent_scale = np.nan
    result = {}
    for source, scale in (("head_scale", reference_scale), ("body_scale", independent_scale)):
        centers = np.full((n, 3), np.nan)
        accepted = np.zeros(n, bool)
        details = []
        for frame, sample in enumerate(chosen):
            info = dict(reason="insufficient_body_samples", samples=0 if sample is None else len(sample[0]))
            if sample is not None and np.isfinite(scale):
                x, y, weights, _, pixels = sample
                center, inliers, distances = robust_center(x, y, weights, scale, args.tolerance)
                ok, checks = support_check(sample, inliers)
                info.update(checks, residual_median_body_m=finite(np.median(distances[inliers])/scale)
                            if inliers.any() else None)
                ok = ok and center[2] > 0 and np.isfinite(center).all()
                # A free-scale fit that strongly disagrees with the shared scale is evidence against it.
                scale_conflict = (np.isfinite(frame_scales[frame])
                                  and abs(np.log(frame_scales[frame]/scale)) > .15)
                ok = ok and not scale_conflict
                info["reason"] = "accepted" if ok else ("scale_conflict" if scale_conflict else "body_consensus_failed")
                if ok:
                    centers[frame], accepted[frame] = center, True
            elif sample is not None:
                info["reason"] = "no_shared_scale"
            details.append(info)
        result[source] = dict(scale=scale, centers=centers, accepted=accepted, details=details)
    result["frame_scales"] = frame_scales
    result["scale_frames"] = consistent
    return result


def make_hybrid(baseline, data, candidates):
    """Add supported positions without changing any previously valid transform.

    New points are deliberately exported without temporal interpolation/smoothing
    so coverage gains are actual body observations and raw instability is visible.
    """
    out = {key: value.copy() for key, value in baseline.items()}
    p, n = baseline["valid"].shape
    out["position_source"] = np.where(baseline["reliable"], "head", np.where(
        baseline["valid"], "baseline_interpolated", "unavailable")).astype("U32")
    out["body_supported"] = np.zeros((p, n), bool)
    out["body_scale"] = np.full(p, np.nan)
    out["position_scale"] = np.broadcast_to(baseline["scale"][:, None], (p, n)).copy()
    out["orientation_source"] = np.where(baseline["valid"], "baseline", "unavailable").astype("U32")
    for index, result in enumerate(candidates):
        # Use anchored head scale when available; body-only scale for tracks without it.
        source = "head_scale" if np.isfinite(baseline["scale"][index]) else "body_scale"
        fit = result[source]
        scale = fit["scale"]
        out["body_scale"][index] = result["body_scale"]["scale"]
        if not np.isfinite(scale):
            continue
        if not np.isfinite(out["scale"][index]):
            out["scale"][index] = scale
        recover = fit["accepted"] & ~baseline["valid"][index]
        for frame in np.flatnonzero(recover):
            pose = data["pc"]["c2w"][frame]
            R = pose[:3, :3]
            center = R @ fit["centers"][frame] + pose[:3, 3]
            eye = data["eyes"][index, frame].mean(axis=0)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = scale*R, center-scale*(R @ eye)
            out["body_to_world"][index, frame] = T
            out["eye_centers_world"][index, frame] = data["eyes"][index, frame] @ T[:3, :3].T + T[:3, 3]
            camera = np.eye(4)
            camera[:3, :3] = R @ data["rotations"][index, frame]
            camera[:3, 3] = center
            out["ego_c2w"][index, frame] = camera
            out["raw_eye_midpoint_world"][index, frame] = center
            out["valid"][index, frame] = True
            out["body_supported"][index, frame] = True
            out["position_source"][index, frame] = "body_" + source
            out["orientation_source"][index, frame] = "body4d_head_pose_unverified"
            out["position_scale"][index, frame] = scale
    out["schema_version"] = np.array(2)
    out["experimental"] = np.array(True)
    return out


def verify_hybrid(baseline, hybrid, data):
    valid = baseline["valid"]
    for key in ("ego_c2w", "body_to_world", "eye_centers_world"):
        np.testing.assert_allclose(hybrid[key][valid], baseline[key][valid], rtol=0, atol=0, equal_nan=True)
    assert not np.any(hybrid["body_supported"] & baseline["valid"])
    assert not np.any(hybrid["body_supported"] & ~data["body"]["observed"][data["chosen"]])
    run.verify(hybrid)
    new = hybrid["body_supported"]
    # Body eye coordinates and scene rotations can be float32. Transforming each
    # eye and transforming their midpoint differ by float32 rounding; keep the
    # existing exact checks for previously valid cameras above.
    np.testing.assert_allclose(hybrid["eye_centers_world"][new].mean(axis=1),
                               hybrid["ego_c2w"][new, :3, 3], rtol=1e-6, atol=1e-6)


def camera_metrics(arrays, index):
    valid = arrays["valid"][index]
    centers = arrays["ego_c2w"][index, :, :3, 3]
    scale = arrays["scale"][index]
    triplets = valid[:-2] & valid[1:-1] & valid[2:]
    second = np.linalg.norm(np.diff(centers, n=2, axis=0), axis=1) / scale
    return dict(valid=int(valid.sum()), raw_second_difference_body_m=stats(second[triplets]))


def run_clip(name, output, tracks):
    folder = output / name
    folder.mkdir()
    args = run.parse_args([])
    metadata = json.loads((DATA / "ego_camera/results" / name / "alignment.json").read_text())
    for key, value in metadata["provenance"]["settings"].items():
        setattr(args, key, value)
    args.tracks = tracks
    args.preview = False
    model = HeadModel(args.body_model)
    _, provenance = run.fingerprint(args, name)
    # Include saved baseline results in the input immutability check.
    saved_path = DATA / "ego_camera/results" / name / "ego_cameras.npz"
    before = {r["path"]: (r["bytes"], r["mtime_ns"]) for r in provenance["inputs"]}
    before[str(saved_path)] = (saved_path.stat().st_size, saved_path.stat().st_mtime_ns)
    data = run.load_inputs(args, name, model)
    original_samples = run.collect_samples(args, data, model)
    baseline = run.fit_tracks(args, data, original_samples)
    saved = run.load_npz(saved_path)
    indices = [list(saved["track_ids"]).index(t) for t in baseline["track_ids"]]
    for key in ("valid", "reliable", "interpolated", "ego_c2w", "frame_scale", "head_samples", "scale"):
        np.testing.assert_allclose(baseline[key], saved[key][indices], rtol=1e-6, atol=1e-7, equal_nan=True)
    np.savez_compressed(folder / "baseline.npz", **baseline)
    samples = collect_body_samples(args, data, model)
    summaries, rows = [], []
    variants = {}
    for mode in ("torso", "body"):
        candidates = [fit_body_sequence(args, sequence, mode, baseline["scale"][i])
                      for i, sequence in enumerate(samples)]
        hybrid = make_hybrid(baseline, data, candidates)
        verify_hybrid(baseline, hybrid, data)
        np.savez_compressed(folder / f"{mode}_hybrid.npz", **hybrid)
        variants[mode] = hybrid
        for i, tid in enumerate(baseline["track_ids"]):
            result = candidates[i]
            summary = dict(clip=name, track_id=int(tid), mode=mode,
                           frames=len(baseline["frame_indices"]), baseline=camera_metrics(baseline, i),
                           hybrid=camera_metrics(hybrid, i), recovered=int(hybrid["body_supported"][i].sum()),
                           head_scale=finite(baseline["scale"][i]),
                           body_scale=finite(result["body_scale"]["scale"]),
                           independent_scale_frames=int(result["scale_frames"].sum()))
            for source in ("head_scale", "body_scale"):
                fit = result[source]
                world = np.einsum("nij,nj->ni", data["pc"]["c2w"][:, :3, :3], fit["centers"]) + data["pc"]["c2w"][:, :3, 3]
                overlap = fit["accepted"] & baseline["reliable"][i]
                # Units normalized by the reference body scale, not claimed ground-truth meters.
                difference = np.linalg.norm(world-baseline["raw_eye_midpoint_world"][i], axis=1) / baseline["scale"][i]
                summary[source + "_holdout"] = dict(reference_frames=int(baseline["reliable"][i].sum()),
                    accepted=int(overlap.sum()), difference_body_m=stats(difference[overlap]),
                    over_10cm=int(np.count_nonzero(difference[overlap] > .10)),
                    over_20cm=int(np.count_nonzero(difference[overlap] > .20)))
                np.savez_compressed(folder / f"track_{tid}_{mode}_{source}_candidates.npz",
                    centers_source=fit["centers"], centers_world=world, accepted=fit["accepted"],
                    scale=fit["scale"], frame_scale=result["frame_scales"],
                    reference_difference_body_m=difference)
                for frame, detail in enumerate(fit["details"]):
                    row = dict(clip=name, track_id=int(tid), mode=mode, scale_source=source, frame=frame,
                               observed=bool(data["body"]["observed"][data["chosen"][i], frame]),
                               baseline_valid=bool(baseline["valid"][i, frame]),
                               baseline_head_supported=bool(baseline["reliable"][i, frame]),
                               accepted=bool(fit["accepted"][frame]),
                               reference_difference_body_m=finite(difference[frame]) if overlap[frame] else None,
                               shared_scale=finite(fit["scale"]), frame_scale=finite(result["frame_scales"][frame]), **detail)
                    row["supported_regions"] = ";".join(REGION_NAMES[k] for k in row.get("supported_regions", []))
                    rows.append(row)
            summaries.append(summary)
    # Save enough input provenance to reproduce this trial; no source array is written.
    for path, expected in before.items():
        st = Path(path).stat()
        assert (st.st_size, st.st_mtime_ns) == expected, f"Input changed: {path}"
    run.write_json(folder / "summary.json", dict(clip=name, replay_matches_saved=True, inputs_unchanged=True,
        settings=vars(SimpleNamespace(**{k: v for k, v in vars(args).items() if not isinstance(v, Path)})),
        provenance=provenance, summaries=summaries))
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with (folder / "frames.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summaries, indent=2), flush=True)
    return summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clips", nargs="+", default=["hoverboard", "skate-park", "boxing", "dance-twirl", "parkour"])
    p.add_argument("--tracks", nargs="+", type=int, default=[1])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    # Refuse existing output directories; experiments never overwrite saved results.
    args.output.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    run.write_json(args.output / "experiment.json", dict(clips=args.clips, tracks=args.tracks,
        code_sha256=digest, min_body_points=MIN_BODY_POINTS, min_body_fraction=MIN_BODY_FRACTION,
        min_region_points=MIN_REGION_POINTS, region_mass=REGION_MASS,
        policy="preserve baseline valid cameras; body fallback only; no new temporal fill or smoothing"))
    summaries = []
    for name in args.clips:
        print(name, flush=True)
        summaries.extend(run_clip(name, args.output, args.tracks))
        run.write_json(args.output / "summary.json", summaries)


if __name__ == "__main__":
    main()
