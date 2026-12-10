import numpy as np
import cv2


def project_and_splat_to_target(
    tgt_pts: np.ndarray,  # (H, W, 3) in target-camera coordinates
    tgt_k: np.ndarray,  # (3, 3)
    src_img: np.ndarray,  # (H, W, C), colors attached to tgt_pts
    tgt_img: np.ndarray,  # (Ht, Wt, C), background to draw onto
    z_positive: bool = True,  # set False if your camera uses -Z as forward
    eps: float = 1e-6,
):
    """
    Returns:
      debug   : tgt_img with projected dots
      warped  : forward-splatted source colors in target image plane
      overlay : blend of tgt_img and warped
      valid   : (H, W) mask of points that project inside target image
    """
    X = tgt_pts[..., 0]
    Y = tgt_pts[..., 1]
    Z = tgt_pts[..., 2]

    fx, fy = tgt_k[0, 0], tgt_k[1, 1]
    cx, cy = tgt_k[0, 2], tgt_k[1, 2]

    if z_positive:
        denom = Z + eps
        valid_z = Z > eps
    else:
        denom = -Z + eps
        valid_z = Z < -eps

    u = fx * (X / denom) + cx
    v = fy * (Y / denom) + cy

    u_i = np.round(u).astype(np.int32)
    v_i = np.round(v).astype(np.int32)

    Ht, Wt = tgt_img.shape[:2]
    in_bounds = (u_i >= 0) & (u_i < Wt) & (v_i >= 0) & (v_i < Ht)
    valid = valid_z & in_bounds

    # Debug points
    debug = tgt_img.copy()
    # if debug.dtype == np.uint8:
    #     debug[v_i[valid], u_i[valid]] = np.array([0, 255, 0], dtype=np.uint8)
    # else:
    #     debug[v_i[valid], u_i[valid]] = np.array([0.0, 1.0, 0.0], dtype=debug.dtype)

    # Forward splat with painter's algorithm (far -> near)
    warped = np.zeros_like(tgt_img)
    rr, cc = np.where(valid)
    uu, vv, zz = u_i[rr, cc], v_i[rr, cc], Z[rr, cc]
    order = np.argsort(zz)[::-1] if z_positive else np.argsort(zz)  # far first

    warped[vv[order], uu[order]] = src_img[rr[order], cc[order]]

    # Overlay for quick visualization
    if tgt_img.dtype == np.uint8:
        overlay = cv2.addWeighted(tgt_img, 0.6, warped, 0.4, 0.0)
    else:
        overlay = 0.6 * tgt_img + 0.4 * warped

    return debug, warped, overlay, valid

