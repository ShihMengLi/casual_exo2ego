"""Depth-only manifests: one JSON per clip, with referenced camera geometry.

Depth arrays keep their native grid and prepared camera orientation. All paths
inside an output are relative; source references identify the actual inputs.
"""

from pathlib import Path

import ml_dtypes
import numpy as np

from EgoX.datasets.egoexo.depth_estimation import adapter
from EgoX.datasets.egohtr.depth_estimation import depth_io as codec

LAYOUT = 'depth_only_v1'
TIMELINE_KEYS = ('clip', 'take_name', 'take_uid', 'split', 'num_frames', 'fps',
                 'source_frame_numbers', 'frame_range_inclusive', 'length_unit', 'extrinsics')


def local_path(root, name):
    path = Path(name)
    if path.is_absolute() or not path.parts or '..' in path.parts:
        raise ValueError(f'Unsafe depth path: {name}')
    result = root / path
    if not result.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Depth path escapes output: {name}')
    return result


def records(meta):
    return meta['depths'] if meta['stage'] == 'aligned' else meta['views']


def input_path(meta, name):
    if meta['stage'] == 'aligned':
        prefix, relative = name.split('/', 1)
        roots = {'prepared': meta['source_clip'], 'depth': meta['reference_depth_directory']}
        return local_path(Path(roots[prefix]), relative)
    return local_path(Path(meta['source_clip']), name)


def read_metadata(directory):
    """Hydrate timeline fields from the checksummed preparation manifest."""
    directory = Path(directory)
    meta = adapter.read_json(directory / 'metadata.json')
    if meta.get('layout') != LAYOUT:
        return meta
    if meta.get('complete') is not True or meta['stage'] not in ('reference', 'aligned'):
        raise ValueError('Incomplete compact depth manifest')
    source = Path(meta['source_clip']) / 'metadata.json'
    key = 'prepared/metadata.json' if meta['stage'] == 'aligned' else 'metadata.json'
    if adapter.sha256(source) != meta['input_sha256'][key]:
        raise ValueError('Prepared timeline checksum mismatch')
    prepared = adapter.read_json(source)
    if (prepared.get('schema') != adapter.SOURCE_SCHEMA or not prepared.get('complete')
            or prepared['clip'] != meta['clip']):
        raise ValueError('Compact depth references a different prepared clip')
    return {**{k: prepared[k] for k in TIMELINE_KEYS}, **meta}


def locate(directory, view=None):
    """Resolve a clip, camera, or EGO/depth camera directory without sidecars."""
    directory = Path(directory).resolve()
    if view is not None and (Path(view).name != view or not view.startswith('exo_')):
        raise ValueError(f'Invalid exo camera: {view}')
    for root in (directory, *list(directory.parents)[:3]):
        path = root / 'metadata.json'
        if not path.is_file():
            continue
        meta = adapter.read_json(path)
        if meta.get('layout') != LAYOUT:
            return None
        key = directory.relative_to(root).as_posix()
        if key == '.':
            key = ''
        if view is not None:
            key = f'{key}/{view}'.lstrip('/')
        if key not in records(meta):
            raise ValueError('Specify an exo depth entry (clip plus view, or camera directory)')
        return root, read_metadata(root), key
    return None


def write_array(stage, relative, depth, fps, args, *, allow_invalid_zero=False):
    depth = np.asarray(depth, dtype=np.float32)
    if (depth.ndim != 3 or min(depth.shape) < 1 or not np.isfinite(depth).all()
            or np.any(depth < 0) or (not allow_invalid_zero and np.any(depth == 0))):
        raise ValueError('Expected finite positive depth (zero allowed only for invalid aligned pixels)')
    folder = local_path(stage, relative)
    folder.mkdir(parents=True, exist_ok=True)
    if args.output_format == 'ffv1':
        path = folder / 'exo_depth.mkv'
        storage = codec.save_ffv1_depth(path, depth, fps, depth.shape[1:],
            ffmpeg=args.ffmpeg, threads=args.ffmpeg_threads, allow_invalid_zero=allow_invalid_zero)
        # Native grid: an identity reconstruction map would repeat hundreds of integers.
        storage.pop('output_rows')
        storage.pop('output_cols')
    else:
        path = folder / 'exo_depth.npz'
        np.savez_compressed(path, depth=depth)
        with np.load(path, allow_pickle=False) as saved:
            if not np.array_equal(saved['depth'], depth):
                raise RuntimeError('NPZ depth round-trip verification failed')
        storage = dict(format='npz', dtype='float32', shape=list(depth.shape), round_trip_verified=True)
    storage['filename'] = path.relative_to(stage).as_posix()
    return dict(depth_storage=storage, static_support='all_valid', invalid_depth_value=0,
                validity='finite depth > 0')


def required_artifacts(meta):
    entries = records(meta)
    if not entries:
        raise ValueError('No compact depth entries')
    required = set()
    for key, entry in entries.items():
        path = Path(entry['depth_storage']['filename'])
        suffix = 'mkv' if entry['depth_storage']['format'] == 'ffv1' else 'npz'
        if path.as_posix() != f'{key}/exo_depth.{suffix}':
            raise ValueError('Depth filename disagrees with camera entry')
        local_path(Path('.'), path)
        if entry['static_support'] != 'all_valid' or entry['invalid_depth_value'] != 0:
            raise ValueError('Unsupported compact validity convention')
        required.add(path.as_posix())
    if meta['stage'] == 'aligned':
        expected = {f'{ego}/depth/{decision["winner"]}' for ego, decision in meta['ego_selections'].items()}
        if set(entries) != expected:
            raise ValueError('Aligned entries disagree with selected cameras')
        for ego in meta['ego_selections']:
            scale = meta['depth_scales'][ego]['clip_depth_divisor']
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError('Invalid aligned depth divisor')
    return required


def validate(directory, meta, *, verify_inputs=True):
    required = required_artifacts(meta)
    hydrated = read_metadata(directory)
    if meta['depth_definition'] != 'camera-space Z' or meta['length_unit'] != 'meter':
        raise ValueError('Unsupported compact depth convention')
    for key, entry in records(meta).items():
        shape = entry['depth_storage']['shape']
        if (len(shape) != 3 or any(type(v) is not int or v < 1 for v in shape)
                or shape[0] != hydrated['num_frames']):
            raise ValueError('Compact depth shape disagrees with source timeline')
        K, _ = calibration(Path(directory), hydrated, key)
        if meta['stage'] == 'reference':
            source = Path(meta['source_clip']) / key / 'pinhole_crop'
            report = adapter.read_json(source / 'report.json')
            expected = adapter.resize_intrinsics(np.asarray(report['intrinsics']),
                                                report['image_size_wh'][::-1], shape[1:])
            if not np.allclose(K, expected, atol=1e-8, rtol=0):
                raise ValueError('Depth-grid intrinsics disagree with referenced camera')
    if set(meta['output_sha256']) != required:
        raise ValueError('Compact output manifest must describe exactly the depth files')
    for name, checksum in meta['output_sha256'].items():
        if adapter.sha256(local_path(Path(directory), name)) != checksum:
            raise ValueError(f'Depth checksum mismatch: {name}')
    if verify_inputs:
        for name, checksum in meta['input_sha256'].items():
            if adapter.sha256(input_path(meta, name)) != checksum:
                raise ValueError(f'Referenced input checksum mismatch: {name}')


def load_array(root, meta, key, *, ffmpeg='ffmpeg'):
    entry = records(meta)[key]
    storage = entry['depth_storage']
    path = local_path(root, storage['filename'])
    if adapter.sha256(path) != meta['output_sha256'][storage['filename']]:
        raise ValueError('Depth checksum mismatch')
    if storage['format'] == 'ffv1':
        if storage['dtype'] != 'bfloat16' or storage['pixel_format'] != 'gray16le':
            raise ValueError('Unsupported numerical depth encoding')
        words = codec.read_ffv1_words(path, storage['shape'], ffmpeg=ffmpeg)
        if codec.words_sha256(words) != storage['bits_sha256']:
            raise ValueError('Decoded depth checksum mismatch')
        depth = words.view(ml_dtypes.bfloat16).astype(np.float32)
    elif storage['format'] == 'npz':
        with np.load(path, allow_pickle=False) as saved:
            depth = saved['depth'].astype(np.float32)
    else:
        raise ValueError('Unsupported compact depth storage')
    if (list(depth.shape) != storage['shape'] or depth.shape[0] != meta['num_frames']
            or not np.isfinite(depth).all() or np.any(depth < 0)
            or (meta['stage'] == 'reference' and np.any(depth == 0))):
        raise ValueError('Depth values or timeline disagree with manifest')
    return depth


def calibration(root, meta, key):
    """Return per-frame K/E; only one depth-grid K is stored on disk."""
    if meta['stage'] == 'aligned':
        from EgoX.datasets.egoexo.depth_estimation import depth_io
        reference = Path(meta['reference_depth_directory'])
        if adapter.sha256(reference / 'metadata.json') != meta['input_sha256']['depth/metadata.json']:
            raise ValueError('Reference depth manifest checksum mismatch')
        return depth_io.load_calibration(reference, view=key.split('/')[-1])
    entry = meta['views'][key]
    K = np.asarray(entry['intrinsics'], dtype=np.float64)
    if (K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0, 0, 1], atol=1e-10)):
        raise ValueError('Invalid compact depth intrinsics')
    name = f'{key}/pinhole_crop/extrinsics.txt'
    path = local_path(Path(meta['source_clip']), name)
    if adapter.sha256(path) != meta['input_sha256'][name]:
        raise ValueError('Referenced extrinsics checksum mismatch')
    E = np.loadtxt(path, ndmin=2).reshape(-1, 4, 4)
    if E.shape != (meta['num_frames'], 4, 4) or not np.isfinite(E).all():
        raise ValueError('Extrinsics disagree with depth timeline')
    return np.repeat(K[None], meta['num_frames'], axis=0), E
