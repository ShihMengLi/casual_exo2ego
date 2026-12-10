"""Lossless, shared camera support: packed bits and deduplicated frames."""

import hashlib
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np


SCHEMA = 'egoexo_camera_support_packbits_v1'


def save_camera_support(folder, camera, source=None):
    """Publish one immutable archive per distinct support sequence and timeline."""
    from .data import supported_rays

    unique, indices, by_lens, by_bits = [], [], {}, {}
    for i in range(camera.n):
        lens = camera.lens_key(i), None if source is None else source.lens_key(i)
        if lens not in by_lens:
            _, support = supported_rays(camera, i, source)
            packed = np.packbits(support.reshape(-1), bitorder='little')
            bits = packed.tobytes()
            if bits not in by_bits:
                by_bits[bits] = len(unique)
                unique.append(packed)
            by_lens[lens] = by_bits[bits]
        indices.append(by_lens[lens])
    values = dict(schema=np.asarray(SCHEMA), bitorder=np.asarray('little'),
                  shape=np.asarray((camera.n, *camera.wh[::-1]), dtype=np.int64),
                  source_frame_numbers=np.asarray(camera.frames, dtype=np.int64),
                  frame_to_mask=np.asarray(indices, dtype=np.uint32),
                  camera_support=np.stack(unique))
    fingerprint = hashlib.sha256()
    for key, value in values.items():
        fingerprint.update(key.encode())
        fingerprint.update(str((value.dtype.str, value.shape)).encode())
        fingerprint.update(value.tobytes())
    folder = Path(folder)
    path = folder/f'{fingerprint.hexdigest()[:24]}.npz'
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as saved:
                if set(saved.files) == set(values) and all(np.array_equal(saved[k], v) for k, v in values.items()):
                    return path
        except (ValueError, OSError, EOFError, BadZipFile):
            pass
    folder.mkdir(parents=True, exist_ok=True)
    # Publish atomically; concurrent writers of identical content are harmless.
    with tempfile.NamedTemporaryFile(dir=folder, suffix='.npz', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        np.savez_compressed(temporary, **values)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def load_camera_support(path):
    """Decode exact boolean [T,H,W] support and its source frame numbers."""
    with np.load(path, allow_pickle=False) as data:
        if data['schema'].item() != SCHEMA or data['bitorder'].item() != 'little':
            raise ValueError('Unsupported camera-support encoding')
        shape = data['shape']
        packed, indices, frames = data['camera_support'], data['frame_to_mask'], data['source_frame_numbers']
        if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape <= 0):
            raise ValueError('Invalid camera-support dimensions')
        n, h, w = map(int, shape)
        if (packed.dtype != np.uint8 or packed.ndim != 2 or packed.shape[0] == 0
                or packed.shape[1] != (h*w+7)//8 or indices.shape != (n,)
                or indices.dtype.kind not in 'iu' or np.any(indices < 0) or np.any(indices >= len(packed))
                or frames.shape != (n,) or frames.dtype.kind not in 'iu' or np.any(np.diff(frames) <= 0)):
            raise ValueError('Invalid packed camera support or timeline')
        unique = np.unpackbits(packed, axis=1, count=h*w, bitorder='little').astype(bool).reshape(-1, h, w)
        return unique[indices], frames
