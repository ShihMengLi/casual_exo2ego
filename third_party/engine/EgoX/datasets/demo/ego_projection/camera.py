"""Virtual OpenCV eye cameras from the optimized SMPL-X sequence."""
from __future__ import annotations

import cv2
import numpy as np


def pinhole_full(size=448, half_angle=1.0, support="cone"):
    """Use EgoHTR's covering canvas: the cone touches outer pixel centers.

    The angle is measured from the optical axis, NOT across the full image.
    There is no physical fisheye sensor or safety margin for this virtual camera.
    """
    if size < 2 or not np.isfinite(half_angle) or not 0 < half_angle < np.pi / 2:
        raise ValueError("Need size >= 2 and 0 < cone half-angle < pi/2")
    if support not in {"cone", "rectangle"}:
        raise ValueError(f"Unknown target support: {support}")
    center = (size - 1) / 2
    focal = center / np.tan(half_angle)
    K = np.array([[focal, 0, center], [0, focal, center], [0, 0, 1]], dtype=np.float64)
    y, x = np.mgrid[:size, :size]
    valid = (x - center)**2 + (y - center)**2 <= center**2 + 1e-8
    if support == "rectangle":
        valid[:] = True
    return K, valid


def eye_cameras(human, parents):
    """Return c2w using the eye-joint midpoint and full head kinematic chain.

    SMPL-X rest axes: +X anatomical left, +Y up, +Z forward. Convert to
    OpenCV right/down/forward using diag(-1, -1, 1). Eye local rotations
    intentionally do not steer this head-forward approximation.
    """
    root = np.asarray(human["global_orient"], dtype=np.float64)
    body = np.asarray(human["body_pose"], dtype=np.float64)
    joints = np.asarray(human["joints"], dtype=np.float64)
    n = len(root)
    if root.shape != (n, 3) or body.shape != (n, 63) or joints.ndim != 3 or joints.shape[0] != n or joints.shape[1] < 25 or joints.shape[2] != 3:
        raise ValueError("Expected SMPL-X root (N,3), body (N,63), joints (N,>=25,3)")
    if not all(np.isfinite(x).all() for x in (root, body, joints)):
        raise ValueError("Non-finite SMPL-X camera inputs")
    parents = np.asarray(parents, dtype=np.int64)
    if parents.ndim != 1 or len(parents) < 25 or tuple(parents[23:25]) != (15, 15):
        raise ValueError("Expected SMPL-X eye joints 23/24 parented to head joint 15")
    chain, joint = [], 15
    while joint != 0:
        if joint in chain or not 0 < joint < 22:
            raise ValueError("Invalid SMPL-X head kinematic chain")
        chain.append(joint)
        joint = int(parents[joint])
    chain.append(0)
    local = np.concatenate((root[:, None], body.reshape(n, 21, 3)), axis=1)
    c2w = np.repeat(np.eye(4)[None], n, axis=0)
    for frame in range(n):
        rotation = np.eye(3)
        for joint in reversed(chain):
            rotation = rotation @ cv2.Rodrigues(local[frame, joint])[0]
        c2w[frame, :3, :3] = rotation @ np.diag([-1., -1., 1.])
    c2w[:, :3, 3] = joints[:, [23, 24]].mean(axis=1)
    return c2w


def validate_alignment(scene, human, frames, fps):
    """Reject frame, scale/world convention, or calibration mismatches early."""
    n, h, w = frames.shape[:3]
    expected = np.arange(n)
    if not np.array_equal(scene["frame_indices"], expected) or not np.array_equal(human["frame_indices"], expected):
        raise ValueError("Scene, human, and complete source video must have identical frame indices")
    if tuple(scene["image_hw"]) != (h, w) or scene["depth"].shape != (n, h, w):
        raise ValueError("Depth, RGB, and source intrinsics must use the same native grid")
    if not np.isclose(float(scene["fps"]), fps, atol=.01) or not np.allclose(scene["timestamps"], expected / fps, atol=1e-5):
        raise ValueError("Scene and RGB timelines disagree")
    if "normalized JOSH scene" not in str(scene["coordinate_system"]) or "scene.npz world" not in str(human["coordinate_system"]):
        raise ValueError("Use aligned scene.npz and smplx_world.npz, not raw pi3.npz")
    if np.shape(human["observed"]) != (n,):
        raise ValueError("Missing per-frame human observation flags")
    K, c2w = scene["intrinsics"], scene["c2w"]
    if K.shape != (n, 3, 3) or c2w.shape != (n, 4, 4) or not np.isfinite(K).all() or not np.isfinite(c2w).all():
        raise ValueError("Invalid source calibration arrays")
    if np.any(K[:, [0, 1], [0, 1]] <= 0) or not np.allclose(K[:, 2], [0, 0, 1]):
        raise ValueError("Invalid source pinhole intrinsics")
    R = c2w[:, :3, :3]
    if not np.allclose(c2w[:, 3], [0, 0, 0, 1]) or not np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-4) or not np.allclose(np.linalg.det(R), 1, atol=1e-4):
        raise ValueError("Source c2w must contain proper rigid transforms")
