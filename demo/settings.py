"""Generation settings shared by the browser interface and its worker."""
import math

DEMO_OUTPUT_SIZE = 640
DEMO_MIN_STEPS = 18
DEMO_MAX_STEPS = 50
DEMO_STEPS = 50
DEFAULT_FOV = 100


def checked_fov(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 75 <= value <= 110:
        raise ValueError('Choose a field of view between 75 and 110 degrees.')
    return float(value)
