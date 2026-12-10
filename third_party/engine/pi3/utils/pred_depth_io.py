"""Utilities for encoding/decoding exported predicted depth arrays."""

from pathlib import Path

import numpy as np
import torch


def decode_pred_depth_array(
    pred_depth: np.ndarray,
    pred_depth_storage: str | np.ndarray | None = None,
) -> np.ndarray:
    """
    Decode exported pred_depth into float32.

    Supports current storage:
    - "bfloat16_bits_uint16": uint16 bit-patterns of torch.bfloat16 values.

    Falls back to float32 cast for already-numeric arrays.
    """
    storage = pred_depth_storage
    if isinstance(storage, np.ndarray) and storage.shape == ():
        storage = storage.item()
    if storage == "bfloat16_bits_uint16":
        arr = np.asarray(pred_depth)
        if arr.dtype == np.uint16:
            bits = arr
        elif arr.dtype.kind == "V" and arr.dtype.itemsize == 2:
            bits = arr.view(np.uint16)
        else:
            raise ValueError(
                f"Unsupported pred_depth dtype for bfloat16 bit decode: {arr.dtype}"
            )
        return (
            torch.from_numpy(np.ascontiguousarray(bits))
            .view(torch.bfloat16)
            .to(torch.float32)
            .cpu()
            .numpy()
        )
    return np.asarray(pred_depth, dtype=np.float32)


def load_pred_depth_float32(npz_path: str | Path) -> np.ndarray:
    """Load exported pred_depth from an .npz and decode it to float32."""
    with np.load(npz_path) as data:
        pred_depth = data["pred_depth"]
        storage = data["pred_depth_storage"] if "pred_depth_storage" in data else None
        return decode_pred_depth_array(pred_depth, storage)
