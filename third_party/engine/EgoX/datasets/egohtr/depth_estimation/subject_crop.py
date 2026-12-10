"""Per-frame square subject crops in the prepared exo pinhole image."""

import numpy as np

from EgoX.datasets.egohtr.exo_visibility.adapter import BodyModel, load_inputs, model_path


def square_crop(vertices, w2c, K, image_hw, min_size, padding=0.0):
    """Return an integer, half-open crop and the unclipped projected mesh bbox.

    Shift the square at image boundaries instead of shrinking it. A mesh that
    crosses the camera plane or misses the image gets an explicitly marked
    full-frame fallback; it cannot supply a reliable subject crop.
    """
    h, w = image_hw
    if h != w or not 0 < min_size <= h or not np.isfinite(padding) or padding < 0:
        raise ValueError("Subject crops require a square source >= min_size and nonnegative padding")
    full = [0, 0, w, h]
    camera = np.asarray(vertices) @ w2c[:3, :3].T + w2c[:3, 3]
    if not len(camera) or not np.isfinite(camera).all() or np.any(camera[:, 2] <= 1e-6):
        return full, None, "invalid_projection_fallback_full_frame"
    projected = camera @ K.T
    uv = projected[:, :2] / projected[:, 2:3]
    if not np.isfinite(uv).all():
        return full, None, "invalid_projection_fallback_full_frame"
    low, high = uv.min(axis=0), uv.max(axis=0)
    bbox = [*low.tolist(), *high.tolist()]
    if high[0] < 0 or high[1] < 0 or low[0] >= w or low[1] >= h:
        return full, bbox, "outside_image_fallback_full_frame"
    # Include every projected pixel, including an integer-valued maximum.
    lo = np.floor(np.clip(low, [0, 0], [w - 1, h - 1])).astype(int)
    hi = np.minimum(np.ceil(np.clip(high, [0, 0], [w - 1, h - 1])).astype(int) + 1, [w, h])
    side = min(h, max(min_size, int(np.ceil(max(hi - lo) * (1 + padding)))))
    origin = np.floor((lo + hi - side) / 2).astype(int)
    origin = np.clip(origin, 0, [w - side, h - side])
    box = [int(origin[0]), int(origin[1]), int(origin[0] + side), int(origin[1] + side)]
    clipped = np.any(low < 0) or np.any(high > [w - 1, h - 1])
    return box, bbox, "clipped_to_image" if clipped else "ok"


def crop_intrinsics(K, box, output_size):
    """Match integer slicing followed by OpenCV's half-pixel-center resize."""
    x0, y0, x1, y1 = box
    if x1 - x0 != y1 - y0 or x1 <= x0:
        raise ValueError("Expected a nonempty square crop")
    scale = output_size / (x1 - x0)
    transform = np.array([[scale, 0, scale * (.5 - x0) - .5],
                          [0, scale, scale * (.5 - y0) - .5], [0, 0, 1]], dtype=np.float64)
    return transform @ K


def build_subject_crops(source, pinhole_root, model_dir, output_size, padding=0.0):
    """Reconstruct the original SMPL-X mesh in batches, without retaining meshes."""
    metadata, human, valid, camera = load_inputs(source, "exo_cam0", pinhole_root=pinhole_root,
                                                camera_setting="pinhole_crop")
    image_wh = camera["calibration"][0]["image_size_wh"]
    w, h = image_wh
    if w != h or output_size > h:
        raise ValueError("Subject crops require square prepared exo images >= the inference size")
    engine = BodyModel(model_path(source, model_dir), {"torch_threads": 2}, device="cpu")
    n = metadata["num_frames"]
    rows = [{"crop_xyxy": [0, 0, w, h], "body_bbox_xyxy": None,
             "status": "invalid_smplx_fallback_full_frame"} for _ in range(n)]
    indices = np.flatnonzero(valid & camera["valid"])
    for start in range(0, len(indices), 16):
        batch = indices[start:start + 16]
        vertices, _ = engine.reconstruct(human, batch)
        for j, i in enumerate(batch):
            box, bbox, status = square_crop(vertices[j], camera["transforms"][i],
                                            camera["calibration"][i]["intrinsics"],
                                            (h, w), output_size, padding)
            rows[i] = {"crop_xyxy": box, "body_bbox_xyxy": bbox, "status": status}
    Ks = np.stack([crop_intrinsics(c["intrinsics"], row["crop_xyxy"], output_size)
                   for c, row in zip(camera["calibration"], rows)])
    info = {"schema": "egohtr_per_frame_subject_crops_v1", "source_view": "exo_cam0",
            "source_image_size_wh": image_wh, "output_image_size_wh": [output_size, output_size],
            "crop_box_convention": "integer [x0, y0, x1, y1], exclusive upper bounds; rectified pixels",
            "body_bbox_convention": "floating [xmin, ymin, xmax, ymax] of the projected SMPL-X mesh",
            "min_crop_size": output_size, "padding_fraction": padding,
            "resize": "OpenCV INTER_LINEAR, half-pixel centers; no upscaling",
            "source_frame_ids": metadata["source_frame_ids"], "timestamps_ns": metadata["timestamps_ns"],
            "frames": rows}
    return info, Ks.astype(np.float32)
