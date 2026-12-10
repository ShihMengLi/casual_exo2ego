"""Offline camera-only smoothing; no body/scene fitting or horizon correction."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from EgoX.datasets.davis.lattice.render import check_poses, interpolate_poses


LEVELS = {"original": None, "gap_only": 0., "light": .04, "medium": .10, "strong": .20}


def smooth_poses(poses, valid, timestamps, sigma_seconds):
    """Symmetric Gaussian position and sign-continuous quaternion smoothing.

    The window extends 3 sigma on each side, clipped to each contiguous valid
    run. Times, not frame numbers, determine the weights. Endpoint windows are
    truncated and renormalized. Quaternion signs follow the shortest adjacent
    arc before averaging; normalize the result onto the unit sphere. This avoids
    Euler wraparound and mean-orientation branch switching on broad windows.
    This is offline and can attenuate real motion; no horizon lock is applied.
    """
    out = np.asarray(poses, dtype=np.float64).copy()
    valid = np.asarray(valid)
    times = np.asarray(timestamps, dtype=np.float64)
    if (not np.isfinite(sigma_seconds) or sigma_seconds < 0 or valid.dtype != bool
            or valid.ndim != 1 or out.shape != (len(valid), 4, 4)
            or times.shape != valid.shape or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError("Invalid trajectory, time axis, or smoothing strength")
    check_poses(out[valid])
    out[~valid] = np.nan
    if sigma_seconds == 0:
        return out
    starts = np.flatnonzero(valid & ~np.r_[False, valid[:-1]])
    ends = np.flatnonzero(valid & ~np.r_[valid[1:], False]) + 1
    for start, end in zip(starts, ends):
        indices = np.arange(start, end)
        quaternions = Rotation.from_matrix(poses[start:end, :3, :3]).as_quat()
        for j in range(1, len(quaternions)):
            if quaternions[j - 1] @ quaternions[j] < 0:
                quaternions[j] *= -1
        for i in indices:
            neighbors = indices[np.abs(times[indices] - times[i]) <= 3 * sigma_seconds + 1e-12]
            weights = np.exp(-.5 * ((times[neighbors] - times[i]) / sigma_seconds) ** 2)
            weights /= weights.sum()
            out[i, :3, 3] = weights @ poses[neighbors, :3, 3]
            mean = weights @ quaternions[neighbors - start]
            if np.linalg.norm(mean) < 1e-6:
                raise ValueError("Ambiguous orientation window; reduce smoothing strength")
            out[i, :3, :3] = Rotation.from_quat(mean).as_matrix()
    check_poses(out[valid])
    return out


def variants(source, max_gap=None):
    """Original, bounded-gap interpolation, then three independent smoothings."""
    poses, available, filled, gaps = interpolate_poses(
        source["ego_c2w"], source["valid"], source["timestamps"], max_gap)
    results = {}
    for name, sigma in LEVELS.items():
        results[name] = dict(
            ego_c2w=source["ego_c2w"].copy() if sigma is None else
                smooth_poses(poses, available, source["timestamps"], sigma),
            valid=source["valid"].copy() if sigma is None else available.copy(),
            new_interpolated=np.zeros_like(filled) if sigma is None else filled.copy(),
            sigma_seconds=sigma)
    return results, gaps


def motion_metrics(poses, valid, times, reference, reference_valid):
    """Motion roughness and departure from source, not ground-truth accuracy."""
    dt = np.diff(times)
    adjacent = valid[:-1] & valid[1:]
    velocity = np.full((len(dt), 3), np.nan)
    velocity[adjacent] = np.diff(poses[:, :3, 3], axis=0)[adjacent] / dt[adjacent, None]
    angular_velocity = np.full_like(velocity, np.nan)
    # Rotation increments in fixed world axes, so consecutive vectors compare.
    delta = poses[1:][adjacent, :3, :3] @ poses[:-1][adjacent, :3, :3].transpose(0, 2, 1)
    angular_velocity[adjacent] = Rotation.from_matrix(delta).as_rotvec() / dt[adjacent, None]
    triples = adjacent[:-1] & adjacent[1:]
    step = .5 * (dt[:-1] + dt[1:])
    acceleration = np.linalg.norm(np.diff(velocity, axis=0)[triples] / step[triples, None], axis=1)
    angular_acceleration = np.linalg.norm(
        np.diff(angular_velocity, axis=0)[triples] / step[triples, None], axis=1) * 180 / np.pi
    shared = valid & reference_valid
    displacement = np.linalg.norm(poses[shared, :3, 3] - reference[shared, :3, 3], axis=1)
    rotation_change = Rotation.from_matrix(
        reference[shared, :3, :3].transpose(0, 2, 1) @ poses[shared, :3, :3]).magnitude() * 180 / np.pi
    rms = lambda x: float(np.sqrt(np.mean(x ** 2))) if len(x) else None
    return dict(valid_frames=int(valid.sum()), position_acceleration_rms=rms(acceleration),
                angular_acceleration_rms_deg_s2=rms(angular_acceleration),
                position_change_rms=rms(displacement), orientation_change_rms_deg=rms(rotation_change),
                position_change_max=float(displacement.max(initial=0)),
                orientation_change_max_deg=float(rotation_change.max(initial=0)))
