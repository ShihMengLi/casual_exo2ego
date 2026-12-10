"""Load calibrated EgoExo Z depth, including target-specific aligned MoGe exports."""

from pathlib import Path

import numpy as np

from EgoX.datasets.egoexo.depth_estimation import compact
from EgoX.datasets.egoexo.depth_estimation.adapter import read_json
from EgoX.datasets.egohtr.depth_estimation.depth_io import load_depth as _load_depth

SCHEMA = 'egoexo_pi3x_exo_depth_v1'
DA3_SCHEMA = 'egoexo_da3_exo_depth_v1'
SCHEMAS = (SCHEMA, DA3_SCHEMA)
# Target-dependent depths are loadable, but are not interchangeable with the
# target-independent inputs accepted by the batch projection/alignment runners.
MOGE_ALIGNED_SCHEMA = 'egoexo_moge3_aligned_exo_depth_v1'
CALIBRATION_FILENAMES = dict(intrinsics='intrinsics.txt', native_intrinsics='native_intrinsics.txt',
                             extrinsics='extrinsics.txt')

read_clip_metadata = compact.read_metadata


def load_calibration(directory, *, view=None, native=True):
    """Read pixel intrinsics and world-to-camera poses from either layout."""
    found = compact.locate(directory, view)
    if found is not None:
        return compact.calibration(*found)
    folder = Path(directory) / view if view is not None else Path(directory)
    meta = read_json(folder / 'metadata.json')
    name = 'native_intrinsics.txt' if native and meta.get('depth_storage', {}).get('format') == 'ffv1' else 'intrinsics.txt'
    return (np.loadtxt(folder / name, ndmin=2).reshape(-1, 3, 3),
            np.loadtxt(folder / 'extrinsics.txt', ndmin=2).reshape(-1, 4, 4))


def load_depth(directory, *, view=None, native=False, ffmpeg='ffmpeg'):
    """Accept a clip directory plus view='exo_cam01', or a camera directory.

    Returns float32 [frames, height, width]. Pair native=True with
    native_intrinsics.txt; otherwise use intrinsics.txt. FFV1 stores bfloat16
    bit patterns, not a colored video. Both grids preserve prepared orientation.
    For aligned MoGe, pass results/TAKE/CLIP/EGO/depth (plus view) or its
    per-camera directory. These depths depend on that ego; zero means invalid.
    """
    directory = Path(directory)
    found = compact.locate(directory, view)
    if found is not None:
        return compact.load_array(*found, ffmpeg=ffmpeg)
    meta = read_json(directory / 'metadata.json')
    if meta.get('schema') not in (*SCHEMAS, MOGE_ALIGNED_SCHEMA) or meta.get('complete') is not True:
        raise ValueError('Require a completed EgoExo depth export')
    if view is not None:
        if Path(view).name != view or view not in meta.get('views', {}):
            raise ValueError(f'Unknown exported exo: {view}')
        return load_depth(directory / view, native=native, ffmpeg=ffmpeg)
    if 'output_view' not in meta:
        raise ValueError('Specify an exo view when loading a clip directory')
    return _load_depth(directory, native=native, ffmpeg=ffmpeg)
