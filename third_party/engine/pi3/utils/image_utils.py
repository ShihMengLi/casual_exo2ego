import math
import torch
import torch.nn.functional as F

def _round_to_multiple_candidates(x, multiple):
    if multiple <= 0:
        raise ValueError("multiple must be > 0")
    lo = int(math.floor(x / multiple) * multiple)
    hi = int(math.ceil(x / multiple) * multiple)
    lo = max(multiple, lo)
    hi = max(multiple, hi)
    return {lo, hi}


def _choose_resize_hw(h, w, target_long_side, multiple):
    if target_long_side <= 0:
        raise ValueError("target_long_side must be > 0")
    if h <= 0 or w <= 0:
        raise ValueError("invalid input size")
    long_side = max(h, w)
    scale = target_long_side / long_side
    h_scaled = max(1.0, h * scale)
    w_scaled = max(1.0, w * scale)
    candidates_h = _round_to_multiple_candidates(h_scaled, multiple)
    candidates_w = _round_to_multiple_candidates(w_scaled, multiple)
    orig_ratio = h / w
    best = None
    best_key = None
    for hh in candidates_h:
        for ww in candidates_w:
            ratio_err = abs((hh / ww) / orig_ratio - 1.0)
            long_err = abs(max(hh, ww) - target_long_side) / target_long_side
            key = (ratio_err, long_err)
            if best_key is None or key < best_key:
                best_key = key
                best = (hh, ww)
    return best


def _choose_resize_hw_from_pixel_limit(h, w, pixel_limit, multiple):
    if pixel_limit <= 0:
        raise ValueError(f"pixel_limit must be > 0, got {pixel_limit}")
    if h <= 0 or w <= 0:
        raise ValueError("invalid input size")

    scale = min(1.0, math.sqrt(float(pixel_limit) / float(h * w)))
    target_long_side = max(1, int(round(max(h, w) * scale)))
    resize_h, resize_w = _choose_resize_hw(h, w, target_long_side, multiple)

    while (
        resize_h * resize_w > pixel_limit or resize_h > h or resize_w > w
    ) and target_long_side > 1:
        target_long_side -= 1
        resize_h, resize_w = _choose_resize_hw(h, w, target_long_side, multiple)

    if resize_h * resize_w > pixel_limit or resize_h > h or resize_w > w:
        raise ValueError(
            f"Could not find a valid resize for pixel_limit={pixel_limit} and "
            f"multiple={multiple}. Minimum possible area is {multiple * multiple}."
        )

    return resize_h, resize_w


def _normalize_imgs_intrinsics(imgs, intrinsics):
    if imgs.ndim == 3:
        imgs5 = imgs.unsqueeze(0).unsqueeze(0)
        out_ndim = 3
    elif imgs.ndim == 4:
        imgs5 = imgs.unsqueeze(0)
        out_ndim = 4
    elif imgs.ndim == 5:
        imgs5 = imgs
        out_ndim = 5
    else:
        raise ValueError("imgs must have shape (3, H, W), (N, 3, H, W), or (B, N, 3, H, W)")

    if intrinsics is None:
        intr5 = None
    elif intrinsics.ndim == 2:
        if intrinsics.shape != (3, 3):
            raise ValueError("intrinsics must have shape (3, 3)")
        intr5 = intrinsics.unsqueeze(0).unsqueeze(0)
    elif intrinsics.ndim == 3:
        if intrinsics.shape[-2:] != (3, 3):
            raise ValueError("intrinsics must have shape (N, 3, 3)")
        intr5 = intrinsics.unsqueeze(0)
    elif intrinsics.ndim == 4:
        if intrinsics.shape[-2:] != (3, 3):
            raise ValueError("intrinsics must have shape (B, N, 3, 3)")
        intr5 = intrinsics
    else:
        raise ValueError("intrinsics must have shape (3, 3), (N, 3, 3), or (B, N, 3, 3)")

    if intr5 is not None:
        if intr5.shape[0] != imgs5.shape[0] or intr5.shape[1] != imgs5.shape[1]:
            raise ValueError("intrinsics leading dims must match imgs")
    return imgs5, intr5, out_ndim


def _restore_leading_dims(imgs5, intr5, out_ndim):
    if out_ndim == 3:
        imgs_out = imgs5[0, 0]
        intr_out = intr5[0, 0] if intr5 is not None else None
    elif out_ndim == 4:
        imgs_out = imgs5[0]
        intr_out = intr5[0] if intr5 is not None else None
    else:
        imgs_out = imgs5
        intr_out = intr5
    return imgs_out, intr_out


def resize_bfhwc(x, new_h, new_w, mode="bilinear"):
    """
    Resize a tensor with shape (B, F, H, W, C) over its spatial dimensions.

    Args:
        x: Input tensor of shape (B, F, H, W, C).
        new_h: Output height.
        new_w: Output width.
        mode: Interpolation mode passed to torch.nn.functional.interpolate.
    Returns:
        Tensor of shape (B, F, new_h, new_w, C).
    """
    if x.ndim != 5:
        raise ValueError("x must have shape (B, F, H, W, C)")

    B, F_, H, W, C = x.shape
    if new_h == H and new_w == W:
        return x

    x_in = x
    if not x.is_floating_point():
        x_in = x.float()

    x_flat = x_in.permute(0, 1, 4, 2, 3).reshape(B * F_, C, H, W)
    if mode in ("linear", "bilinear", "bicubic", "trilinear"):
        x_resized = F.interpolate(
            x_flat, size=(new_h, new_w), mode=mode, align_corners=False
        )
    else:
        x_resized = F.interpolate(x_flat, size=(new_h, new_w), mode=mode)

    x_resized = x_resized.reshape(B, F_, C, new_h, new_w).permute(0, 1, 3, 4, 2)

    if x.is_floating_point():
        return x_resized.to(x.dtype)

    info = torch.iinfo(x.dtype)
    return x_resized.clamp(info.min, info.max).round().to(x.dtype)


def resize_intrinsics(intrinsics, orig_h, orig_w, new_h, new_w):
    """
    Rescale pinhole intrinsics after resizing images from (orig_h, orig_w)
    to (new_h, new_w).

    Args:
        intrinsics: Tensor with shape (..., 3, 3).
        orig_h: Original image height.
        orig_w: Original image width.
        new_h: Resized image height.
        new_w: Resized image width.
    Returns:
        Tensor with shape (..., 3, 3).
    """
    if intrinsics.shape[-2:] != (3, 3):
        raise ValueError("intrinsics must have shape (..., 3, 3)")
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError("orig_h and orig_w must be > 0")
    if new_h <= 0 or new_w <= 0:
        raise ValueError("new_h and new_w must be > 0")

    resized_intrinsics = intrinsics.clone()
    resized_intrinsics[..., 0, :] *= new_w / orig_w
    resized_intrinsics[..., 1, :] *= new_h / orig_h
    return resized_intrinsics


def resize_imgs_and_intrinsics_to_multiple(
    imgs,
    intrinsics,
    target_long_side,
    multiple=14,
    mode="bilinear",
):
    """
    Resize imgs to multiples of `multiple` with aspect ratio close to original.
    Also rescales intrinsics accordingly.

    Args:
        imgs: (3, H, W) or (N, 3, H, W) or (B, N, 3, H, W)
        intrinsics: (3, 3) or (N, 3, 3) or (B, N, 3, 3) or None
        target_long_side: desired long side before rounding to multiple
        multiple: size multiple (default 14)
    Returns:
        resized_imgs, resized_intrinsics, (new_h, new_w)
    """
    imgs5, intr5, out_ndim = _normalize_imgs_intrinsics(imgs, intrinsics)
    B, N, C, H, W = imgs5.shape
    new_h, new_w = _choose_resize_hw(H, W, target_long_side, multiple)
    if new_h == H and new_w == W:
        imgs_out, intr_out = _restore_leading_dims(imgs5, intr5, out_ndim)
        return imgs_out, intr_out, (new_h, new_w)

    imgs_in = imgs5
    if not imgs5.is_floating_point():
        imgs_in = imgs5.float()

    imgs_flat = imgs_in.reshape(B * N, C, H, W)
    if mode in ("linear", "bilinear", "bicubic", "trilinear"):
        imgs_resized = F.interpolate(
            imgs_flat, size=(new_h, new_w), mode=mode, align_corners=False
        )
    else:
        imgs_resized = F.interpolate(imgs_flat, size=(new_h, new_w), mode=mode)
    imgs_resized = imgs_resized.reshape(B, N, C, new_h, new_w)

    if not imgs5.is_floating_point():
        info = torch.iinfo(imgs5.dtype)
        imgs_resized = imgs_resized.clamp(info.min, info.max).round().to(imgs5.dtype)
    else:
        imgs_resized = imgs_resized.to(imgs5.dtype)

    if intr5 is None:
        imgs_out, _ = _restore_leading_dims(imgs_resized, None, out_ndim)
        return imgs_out, None, (new_h, new_w)

    scale_x = new_w / W
    scale_y = new_h / H
    K = intr5.clone()
    K[..., 0, 0] *= scale_x
    K[..., 0, 1] *= scale_x
    K[..., 0, 2] *= scale_x
    K[..., 1, 1] *= scale_y
    K[..., 1, 2] *= scale_y

    imgs_out, intr_out = _restore_leading_dims(imgs_resized, K, out_ndim)
    return imgs_out, intr_out, (new_h, new_w)
