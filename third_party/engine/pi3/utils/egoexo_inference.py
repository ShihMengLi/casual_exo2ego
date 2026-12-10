"""Inference-prep helpers for EgoExo notebook pipelines."""

import numpy as np
import torch

from pi3.utils import image_utils


def ensure_rgb_images(images):
    if images.size == 0:
        raise RuntimeError("images is empty; load frames first.")
    if images.ndim == 4:
        images = images[..., None]
    if images.shape[-1] == 1:
        images = np.repeat(images, 3, axis=-1)
    return images


def flatten_views(images, extrinsics, intrinsics):
    images_all = images.reshape(-1, images.shape[2], images.shape[3], images.shape[4])
    exts = extrinsics.reshape(-1, 4, 4)
    ixts = intrinsics.reshape(-1, 3, 3)

    if exts.shape[0] != len(images_all):
        raise RuntimeError("extrinsics count does not match images.")
    if ixts.shape[0] != len(images_all):
        raise RuntimeError("intrinsics count does not match images.")

    return images_all, exts, ixts


def build_inference_tensors(
    images_all,
    extrinsics,
    intrinsics,
    device,
    pixel_limit=255000,
    multiple=14,
):
    imgs = (
        torch.from_numpy(images_all)
        .permute(0, 3, 1, 2)[None]
        .to(dtype=torch.float32, device=device)
        / 255.0
    )
    intrinsics = torch.from_numpy(intrinsics)[None].to(device)
    extrinsics = torch.from_numpy(extrinsics)[None].to(device)
    camera_poses = torch.linalg.inv(extrinsics).to(device)

    input_h, input_w = int(imgs.shape[-2]), int(imgs.shape[-1])
    resize_h, resize_w = image_utils._choose_resize_hw_from_pixel_limit(
        input_h, input_w, pixel_limit, multiple
    )
    target_long_side = max(resize_h, resize_w)

    imgs, intrinsics, (resize_h, resize_w) = (
        image_utils.resize_imgs_and_intrinsics_to_multiple(
            imgs, intrinsics, target_long_side=target_long_side, multiple=multiple
        )
    )
    return imgs, intrinsics, extrinsics, camera_poses, resize_h, resize_w
