"""Native first-person video sizes, in (width, height) order."""
from fractions import Fraction
from math import isfinite

MIN_SIDE = 384
SIZE_STEP = 64
MAX_PIXELS = 640 * 640
VALID_SIZES = tuple(
    (width, height)
    for width in range(MIN_SIDE, MAX_PIXELS // MIN_SIDE + 1, SIZE_STEP)
    for height in range(MIN_SIDE, MAX_PIXELS // width + 1, SIZE_STEP)
    if 9 * max(width, height) <= 16 * min(width, height)
)


def output_dimensions(size):
    """Accept a width/height pair or a square size from an older config."""
    if isinstance(size, (tuple, list)):
        if len(size) != 2:
            raise ValueError('Enter both a width and a height in pixels.')
        width, height = size
    else:
        width = height = size
    if (width, height) in VALID_SIZES:
        return int(width), int(height)
    if not all(type(v) is int or (type(v) is float and isfinite(v)) for v in (width, height)):
        raise ValueError('Enter both a width and a height in pixels. Try 512 × 512.')

    # Exact squared distance also works for large, out-of-range whole numbers.
    width, height = Fraction(width), Fraction(height)
    w, h = min(VALID_SIZES, key=lambda pair: (pair[0] - width) ** 2 + (pair[1] - height) ** 2)
    raise ValueError(f'Unsupported output resolution. Nearest valid size: {w} × {h} px.')
