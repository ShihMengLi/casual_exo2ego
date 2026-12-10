"""Run in the DiffusionLight environment to exchange EXR pixels via NumPy."""

import argparse
import ezexr
import numpy as np

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    image = np.asarray(ezexr.imread(args.input), dtype=np.float32)[..., :3]
    if image.ndim != 3 or image.shape[2] != 3 or not np.isfinite(image).all() or image.min() < 0:
        raise ValueError("Expected a finite, nonnegative RGB HDR environment.")
    np.save(args.output, image)
