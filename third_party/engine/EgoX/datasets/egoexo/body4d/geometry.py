"""Keep calibrated rotations and independently estimated body translations."""

import cv2
import numpy as np

LEFT_EYE_JOINT = 23  # SMPL-X left_eye_smplhf, not a face surface landmark.


def rigid_sequence(value):
    value = np.asarray(value, dtype=np.float64)
    if (value.ndim != 3 or value.shape[1:] != (4, 4) or not np.isfinite(value).all()
            or not np.allclose(value[:, 3], [0, 0, 0, 1])
            or not np.allclose(value[:, :3, :3] @ value[:, :3, :3].transpose(0, 2, 1), np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(value[:, :3, :3]), 1, atol=1e-4)):
        raise ValueError("Expected finite rigid [N,4,4] camera transforms")
    return value


def project_ego_centers(exo_w2c, ego_w2c, intrinsics, image_hw):
    exo, ego = rigid_sequence(exo_w2c), rigid_sequence(ego_w2c)
    K = np.asarray(intrinsics, dtype=np.float64)
    if exo.shape != ego.shape or K.shape != (len(exo), 3, 3) or not np.isfinite(K).all():
        raise ValueError("Camera timelines/intrinsics disagree")
    centers = np.linalg.inv(ego)[:, :3, 3]
    local = np.einsum("nij,nj->ni", exo[:, :3, :3], centers) + exo[:, :3, 3]
    q = np.einsum("nij,nj->ni", K, local)
    uv = np.zeros((len(exo), 2))
    front = local[:, 2] > 1e-6
    uv[front] = q[front, :2] / q[front, 2:]
    h, w = image_hw
    valid = front & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    return uv, valid, local


def mask_distance(mask, point):
    """Pixel distance to a visible person; camera may sit just outside its mask."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return float("inf")
    return float(np.sqrt(np.min((xs - point[0])**2 + (ys - point[1])**2)))


def choose_person(masks, scores, point, *, min_area, max_distance, ambiguity_margin):
    """Select only an unambiguous nearby mask; never fall back to largest person."""
    masks = np.asarray(masks, dtype=bool)
    scores = np.asarray(scores).reshape(-1)
    if masks.ndim != 3 or len(masks) != len(scores):
        raise ValueError("Expected [people,H,W] masks and matching scores")
    candidates = []
    for index, (mask, score) in enumerate(zip(masks, scores)):
        if mask.sum() < min_area or not np.isfinite(score):
            continue
        distance = mask_distance(mask, point)
        if distance <= max_distance:
            candidates.append((distance, index))
    candidates.sort()
    if not candidates:
        return None, "no_nearby_person"
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] <= ambiguity_margin:
        return None, "ambiguous_people"
    return candidates[0][1], "selected"


def left_eye_camera(joints, exo_w2c, ego_w2c, *, head_rotation=None, offset=(0., 0., 0.)):
    """Return c2exo and exo2camera with Aria rotation and model left-eye center.

    Offset uses SMPL-X head-local axes: +X anatomical left, +Y up, +Z forward.
    No measured ego translation or scene depth is applied to the estimated mesh.
    """
    exo, ego = rigid_sequence(exo_w2c), rigid_sequence(ego_w2c)
    joints, offset = np.asarray(joints), np.asarray(offset, dtype=float)
    if (exo.shape != ego.shape or joints.ndim != 3 or joints.shape[0] != len(exo)
            or joints.shape[1] <= LEFT_EYE_JOINT or joints.shape[2] != 3
            or not np.isfinite(joints).all() or offset.shape != (3,) or not np.isfinite(offset).all()):
        raise ValueError("Invalid joints, offset, or camera timelines")
    center = joints[:, LEFT_EYE_JOINT].astype(np.float64).copy()
    if np.any(offset):
        head_rotation = np.asarray(head_rotation)
        if head_rotation.shape != (len(exo), 3, 3) or not np.isfinite(head_rotation).all():
            raise ValueError("Nonzero offset requires a finite head rotation for every frame")
        center += np.einsum("nij,j->ni", head_rotation, offset)
    c2exo = np.repeat(np.eye(4)[None], len(exo), axis=0)
    c2exo[:, :3, :3] = exo[:, :3, :3] @ ego[:, :3, :3].transpose(0, 2, 1)
    c2exo[:, :3, 3] = center
    return c2exo, np.linalg.inv(c2exo)
