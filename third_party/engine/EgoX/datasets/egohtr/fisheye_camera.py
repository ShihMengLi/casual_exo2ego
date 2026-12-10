"""Upright Aria FISHEYE624 calibration and NumPy projection.

Model convention: Project Aria's FisheyeRadTanThinPrism (single focal length),
https://github.com/facebookresearch/projectaria_tools/blob/main/core/calibration/camera_projections/FisheyeRadTanThinPrism.h
Pixel centers use integer coordinates, including during rotation and resizing.
"""

import cv2
import numpy as np


CAMERA_CW90 = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
PARAMETER_ORDER = ["f", "cx", "cy", "k0", "k1", "k2", "k3", "k4", "k5",
                   "p0", "p1", "s0", "s1", "s2", "s3"]


def upright_fisheye624_params(params, source_size_wh, image_size):
    """Rotate raw pixels CW90, then resize the entire square sensor image.

    The camera coordinates become (-Y, X, Z). Radial terms stay fixed;
    the tangential vector and the two thin-prism vectors rotate with those axes.
    Scaling follows OpenCV/Aria pixel centers: u' = scale * (u + .5) - .5.
    """
    params = np.asarray(params, dtype=np.float64)
    width, height = source_size_wh
    if params.shape != (15,) or not np.isfinite(params).all() or params[0] <= 0:
        raise ValueError("Expected 15 finite FISHEYE624 parameters with positive focal length.")
    if width != height or width <= 0 or image_size <= 0:
        raise ValueError("Fisheye export requires square source and output images.")
    scale = image_size / width
    upright = params.copy()
    upright[0] *= scale
    upright[1:3] = scale * (np.array([height - 1 - params[2], params[1]]) + .5) - .5
    upright[9:11] = [-params[10], params[9]]
    upright[11:15] = [-params[13], -params[14], params[11], params[12]]
    return upright


def raw_to_upright_pixels(source_size_wh, image_size):
    width, height = source_size_wh
    if width != height or width <= 0 or image_size <= 0:
        raise ValueError("Fisheye export requires square source and output images.")
    scale = image_size / width
    return np.array([[0, -scale, scale * (height - .5) - .5],
                     [scale, 0, .5 * scale - .5], [0, 0, 1.]])


def fisheye_intrinsics(params):
    f, cx, cy = np.asarray(params)[:3]
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.]])


def project_fisheye624(points, params):
    """Project (..., 3) upright-camera points to distorted pixels (..., 2).

    Uses all 15 Aria parameters, including cross terms in tangential distortion.
    Nonfinite points and points on/behind the camera plane return NaN. Sensor
    bounds and the calibrated valid radius/FOV must be checked by the caller.
    """
    points = np.asarray(points, dtype=np.float64)
    params = np.asarray(params, dtype=np.float64)
    valid = np.isfinite(points).all(axis=-1) & (points[..., 2] > 1e-9)
    xy = points[..., :2] / np.where(valid, points[..., 2], 1)[..., None]
    radius = np.linalg.norm(xy, axis=-1)
    theta = np.arctan(radius)
    radial = 1 + sum(params[3 + i] * theta ** (2 * i + 2) for i in range(6))
    xy = xy * (radial * np.divide(theta, radius, out=np.ones_like(radius), where=radius > 1e-12))[..., None]
    r2 = np.sum(xy * xy, axis=-1)
    # Aria p0/p1 form a 2D vector, unlike OpenCV's Brown parameter ordering.
    out = xy * (1 + 2 * np.sum(xy * params[9:11], axis=-1))[..., None] + r2[..., None] * params[9:11]
    out[..., 0] += params[11] * r2 + params[12] * r2 ** 2
    out[..., 1] += params[13] * r2 + params[14] * r2 ** 2
    return np.where(valid[..., None], params[0] * out + params[1:3], np.nan)


def upright_fisheye_image(raw, image_size):
    """Rotate and resize only: retain the original lens distortion and coverage."""
    upright = cv2.rotate(raw, cv2.ROTATE_90_CLOCKWISE)
    if upright.shape[:2] == (image_size, image_size):
        return upright
    interpolation = cv2.INTER_AREA if image_size < upright.shape[0] else cv2.INTER_LINEAR
    return cv2.resize(upright, (image_size, image_size), interpolation=interpolation)
