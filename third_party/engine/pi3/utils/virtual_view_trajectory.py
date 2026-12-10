"""Utilities for virtual camera trajectories between reference viewpoints."""

from __future__ import annotations

from itertools import permutations
from typing import Sequence

import numpy as np
import torch


def _normalize_quat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        raise ValueError("Zero-norm quaternion")
    return q / n


def _rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return _normalize_quat(np.array([w, x, y, z], dtype=np.float64))


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = _normalize_quat(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0 = _normalize_quat(q0)
    q1 = _normalize_quat(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        return _normalize_quat((1.0 - t) * q0 + t * q1)
    theta_0 = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_theta_0 = np.sin(theta_0)
    theta_t = t * theta_0
    s0 = np.sin(theta_0 - theta_t) / sin_theta_0
    s1 = np.sin(theta_t) / sin_theta_0
    return _normalize_quat(s0 * q0 + s1 * q1)


def interpolate_cam2world(cam_a: np.ndarray, cam_b: np.ndarray, alpha: float) -> np.ndarray:
    """Interpolate between two cam2world poses via SLERP + linear translation."""
    q_a = _rotmat_to_quat(cam_a[:3, :3])
    q_b = _rotmat_to_quat(cam_b[:3, :3])
    q_t = _slerp(q_a, q_b, float(alpha))

    cam_t = np.eye(4, dtype=np.float32)
    cam_t[:3, :3] = _quat_to_rotmat(q_t).astype(np.float32)
    cam_t[:3, 3] = ((1.0 - alpha) * cam_a[:3, 3] + alpha * cam_b[:3, 3]).astype(np.float32)
    return cam_t


def _normalize_vec(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < eps:
        return np.zeros_like(v, dtype=np.float32)
    return (v / n).astype(np.float32)


def interpolate_position_outward_arc(
    pos_a: np.ndarray,
    pos_b: np.ndarray,
    ring_center: np.ndarray,
    alpha: float,
    outward_scale: float,
) -> np.ndarray:
    """
    Quadratic Bézier translation with a control point pushed outward from ring center.

    The control point is `mid + outward_dir * outward_scale * chord_length`.
    """
    a = np.asarray(pos_a, dtype=np.float32)
    b = np.asarray(pos_b, dtype=np.float32)
    c0 = np.asarray(ring_center, dtype=np.float32)
    u = float(alpha)

    mid = 0.5 * (a + b)
    chord = float(np.linalg.norm(b - a))
    outward = _normalize_vec(mid - c0)
    if float(np.linalg.norm(outward)) < 1e-8:
        # Degenerate case: midpoint near center; use radial fallback from world origin.
        outward = _normalize_vec(mid)
        if float(np.linalg.norm(outward)) < 1e-8:
            outward = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    control = mid + outward * (float(outward_scale) * chord)
    return ((1.0 - u) ** 2) * a + 2.0 * (1.0 - u) * u * control + (u**2) * b


def closest_pair_by_center(cams: np.ndarray) -> tuple[tuple[int, int], float]:
    """Return the closest pair of camera indices by Euclidean center distance."""
    centers = np.asarray(cams, dtype=np.float32)[:, :3, 3]
    num_cams = int(centers.shape[0])
    if num_cams < 2:
        raise ValueError(f"Need >=2 cameras, got {num_cams}")

    best_pair = (0, 1)
    best_dist = float("inf")
    for i in range(num_cams):
        for j in range(i + 1, num_cams):
            dist = float(np.linalg.norm(centers[i] - centers[j]))
            if dist < best_dist:
                best_dist = dist
                best_pair = (i, j)
    return best_pair, best_dist


def select_reference_pair(
    camera_poses_t: np.ndarray,
    ref_pool: Sequence[int],
    fixed_pair: tuple[int, int] | None = None,
) -> tuple[int, int, float]:
    """
    Select view pair (a, b) from one timestamp camera poses.

    Args:
        camera_poses_t: (V, 4, 4) cam2world array for one timestamp.
        ref_pool: candidate view indices.
        fixed_pair: explicit pair to force; if None, choose closest pair in ref_pool.
    """
    cam_t = np.asarray(camera_poses_t)
    num_views = int(cam_t.shape[0])

    if fixed_pair is not None:
        view_a, view_b = int(fixed_pair[0]), int(fixed_pair[1])
        if not (0 <= view_a < num_views and 0 <= view_b < num_views):
            raise ValueError(f"fixed_pair {fixed_pair} is outside [0, {num_views})")
        dist = float(np.linalg.norm(cam_t[view_a, :3, 3] - cam_t[view_b, :3, 3]))
        return view_a, view_b, dist

    pool = list(ref_pool)
    if len(pool) < 2:
        raise ValueError(f"Need >=2 views in ref_pool, got {len(pool)}")
    for idx in pool:
        if idx < 0 or idx >= num_views:
            raise ValueError(f"ref_pool index {idx} is outside [0, {num_views})")

    pair_local, dist = closest_pair_by_center(cam_t[pool])
    view_a = int(pool[pair_local[0]])
    view_b = int(pool[pair_local[1]])
    return view_a, view_b, dist


def rotation_distance_rad(cam_a: np.ndarray, cam_b: np.ndarray) -> float:
    """Geodesic rotation distance between two cam2world poses (in radians)."""
    R_a = np.asarray(cam_a, dtype=np.float64)[:3, :3]
    R_b = np.asarray(cam_b, dtype=np.float64)[:3, :3]
    R_rel = R_a @ R_b.T
    cos_theta = (float(np.trace(R_rel)) - 1.0) * 0.5
    return float(np.arccos(np.clip(cos_theta, -1.0, 1.0)))


def _cycle_cost_by_rotation(cam_t: np.ndarray, order: Sequence[int]) -> float:
    n = len(order)
    return float(
        sum(rotation_distance_rad(cam_t[order[i]], cam_t[order[(i + 1) % n]]) for i in range(n))
    )


def _best_rotation_cycle_order(cam_t: np.ndarray, pool: Sequence[int]) -> list[int]:
    """
    Return a cyclic order minimizing total adjacent rotation distance.

    Uses exact search up to 8 views, otherwise a greedy nearest-neighbor fallback.
    """
    p = [int(v) for v in pool]
    n = len(p)
    if n <= 2:
        return p

    if n <= 8:
        first = p[0]
        best_order = None
        best_cost = float("inf")
        for perm in permutations(p[1:]):
            order = [first, *perm]
            cost = _cycle_cost_by_rotation(cam_t, order)
            if cost < best_cost:
                best_cost = cost
                best_order = order
        assert best_order is not None
        return best_order

    remaining = set(p[1:])
    order = [p[0]]
    while remaining:
        cur = order[-1]
        nxt = min(remaining, key=lambda j: rotation_distance_rad(cam_t[cur], cam_t[j]))
        remaining.remove(nxt)
        order.append(nxt)
    return order


def select_neighbor_cycle_pairs_by_rotation(
    camera_poses_t: np.ndarray | torch.Tensor,
    ref_pool: Sequence[int],
    fixed_order: Sequence[int] | None = None,
) -> tuple[list[int], list[tuple[int, int]], list[float]]:
    """
    Select adjacent reference pairs from a cyclic ordering by rotation similarity.

    Args:
        camera_poses_t: (V, 4, 4) cam2world array for one timestamp.
        ref_pool: candidate view indices to include in the cycle.
        fixed_order: explicit cyclic order to force; if None, auto-select.

    Returns:
        order: selected cyclic order of view indices.
        pairs: adjacent directed pairs in the cycle [(v0,v1), ..., (vN-1,v0)].
        rot_dists_rad: rotation distance for each pair, in radians.
    """
    if isinstance(camera_poses_t, torch.Tensor):
        camera_poses_t = camera_poses_t.cpu().numpy()
    cam_t = np.asarray(camera_poses_t)
    num_views = int(cam_t.shape[0])

    pool = [int(v) for v in ref_pool]
    if len(pool) < 2:
        raise ValueError(f"Need >=2 views in ref_pool, got {len(pool)}")
    for idx in pool:
        if idx < 0 or idx >= num_views:
            raise ValueError(f"ref_pool index {idx} is outside [0, {num_views})")

    if fixed_order is not None:
        order = [int(v) for v in fixed_order]
        if len(order) != len(pool):
            raise ValueError(f"fixed_order length {len(order)} must match ref_pool length {len(pool)}")
        if sorted(order) != sorted(pool):
            raise ValueError("fixed_order must contain exactly the same indices as ref_pool")
    else:
        order = _best_rotation_cycle_order(cam_t, pool)

    n = len(order)
    pairs = [(order[i], order[(i + 1) % n]) for i in range(n)]
    rot_dists = [rotation_distance_rad(cam_t[a], cam_t[b]) for (a, b) in pairs]
    return order, pairs, rot_dists


def build_alphas(num_frames: int, loop_back: bool = False) -> np.ndarray:
    """Build interpolation scalar per frame."""
    if num_frames < 2:
        raise ValueError(f"Need at least 2 frames, got {num_frames}")
    if loop_back:
        half = np.linspace(0.0, 1.0, (num_frames + 1) // 2, dtype=np.float32)
        return np.concatenate([half, half[-2::-1]])[:num_frames]
    return np.linspace(0.0, 1.0, num_frames, dtype=np.float32)


def build_camera_trajectory(
    camera_poses_fv: np.ndarray,
    intrinsics_fv: np.ndarray,
    view_a: int,
    view_b: int,
    alphas: np.ndarray,
    translation_mode: str = "linear",
    ref_pool: Sequence[int] | None = None,
    arc_outward_scale: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build per-frame virtual cam2world and intrinsics from two reference views.

    Args:
        camera_poses_fv: (F, V, 4, 4)
        intrinsics_fv: (F, V, 3, 3)
        view_a: source reference view id
        view_b: target reference view id
        alphas: (F,) interpolation values in [0,1]
        translation_mode: "linear" or "arc_outward"
        ref_pool: reference ids for estimating ring center in arc mode.
            Defaults to [view_a, view_b] if None.
        arc_outward_scale: arc magnitude in units of endpoint chord length.
    """
    cams_fv = np.asarray(camera_poses_fv, dtype=np.float32)
    ks_fv = np.asarray(intrinsics_fv, dtype=np.float32)
    a = np.asarray(alphas, dtype=np.float32)

    num_frames = int(cams_fv.shape[0])
    if a.shape != (num_frames,):
        raise ValueError(f"alphas must be ({num_frames},), got {a.shape}")
    if ks_fv.shape[0] != num_frames:
        raise ValueError(f"intrinsics frame mismatch: {ks_fv.shape[0]} vs {num_frames}")
    if translation_mode not in {"linear", "arc_outward"}:
        raise ValueError(
            f"Unsupported translation_mode={translation_mode}. Use 'linear' or 'arc_outward'."
        )
    if arc_outward_scale < 0.0:
        raise ValueError(f"arc_outward_scale must be >= 0, got {arc_outward_scale}")

    if ref_pool is None:
        center_pool = [int(view_a), int(view_b)]
    else:
        center_pool = [int(v) for v in ref_pool]
        if len(center_pool) < 2:
            raise ValueError(f"Need >=2 views in ref_pool, got {len(center_pool)}")
    num_views = int(cams_fv.shape[1])
    for idx in center_pool:
        if idx < 0 or idx >= num_views:
            raise ValueError(f"ref_pool index {idx} is outside [0, {num_views})")

    cam_path = []
    k_path = []
    for t_idx, alpha in enumerate(a):
        cam_t = interpolate_cam2world(cams_fv[t_idx, view_a], cams_fv[t_idx, view_b], float(alpha))
        if translation_mode == "arc_outward":
            ring_center = np.mean(cams_fv[t_idx, center_pool, :3, 3], axis=0)
            pos_t = interpolate_position_outward_arc(
                cams_fv[t_idx, view_a, :3, 3],
                cams_fv[t_idx, view_b, :3, 3],
                ring_center,
                float(alpha),
                outward_scale=float(arc_outward_scale),
            )
            cam_t[:3, 3] = np.asarray(pos_t, dtype=np.float32)
        cam_path.append(cam_t)
        k_t = (1.0 - alpha) * ks_fv[t_idx, view_a] + alpha * ks_fv[t_idx, view_b]
        k_path.append(k_t.astype(np.float32))

    return np.stack(cam_path, axis=0), np.stack(k_path, axis=0)


__all__ = [
    "build_alphas",
    "build_camera_trajectory",
    "closest_pair_by_center",
    "interpolate_cam2world",
    "interpolate_position_outward_arc",
    "rotation_distance_rad",
    "select_neighbor_cycle_pairs_by_rotation",
    "select_reference_pair",
]
