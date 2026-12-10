"""Display-only RGB boundary feathering, using valid output-resolution colors."""

import numpy as np
from scipy.ndimage import distance_transform_edt


class OutwardFeather:
    """Cache a fixed nearest-valid-pixel extension with a smooth fade to black.

    Apply after normal rectification/resizing. Valid output pixels are copied
    unchanged; original invalid output pixels are never read.
    Distances/width are in output pixels; there is no extension past the canvas.
    """

    def __init__(self, valid_mask, width_px):
        if not np.isfinite(width_px) or width_px < 0:
            raise ValueError("Outward feather width must be finite and nonnegative")
        self.valid_mask = np.asarray(valid_mask, dtype=bool).copy()
        self.band = np.zeros(self.valid_mask.shape, dtype=bool)
        self.nearest = (np.empty(0, dtype=int), np.empty(0, dtype=int))
        self.alpha = np.empty((0, 1), dtype=np.float32)
        if width_px == 0 or not self.valid_mask.any() or self.valid_mask.all():
            return
        distance, indices = distance_transform_edt(~self.valid_mask, return_indices=True)
        self.band = ~self.valid_mask & (distance < width_px)
        self.nearest = tuple(axis[self.band] for axis in indices)
        t = (distance[self.band] / width_px).astype(np.float32)
        self.alpha = (1 - t * t * (3 - 2 * t))[:, None]

    def __call__(self, rgb):
        if rgb.shape != (*self.valid_mask.shape, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB matching the output valid mask")
        output = np.zeros_like(rgb)
        output[self.valid_mask] = rgb[self.valid_mask]
        output[self.band] = (rgb[self.nearest].astype(np.float32) * self.alpha).round().astype(np.uint8)
        return output
