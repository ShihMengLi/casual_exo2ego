"""Validate synchronized EgoExo depth, prepared RGB, and camera calibration."""

from pathlib import Path

import cv2
import numpy as np

from EgoX.datasets.egoexo.depth_estimation import adapter as depth_adapter, compact, depth_io
from EgoX.datasets.egohtr.fisheye_camera import PARAMETER_ORDER, fisheye_intrinsics
from EgoX.datasets.egohtr.ego_projection.render_projection import validate_fisheye_max_solid_angle

read_json = depth_adapter.read_json
sha256 = depth_adapter.sha256
resize_intrinsics = depth_adapter.resize_intrinsics
SETTINGS = ('fisheye', 'pinhole_full', 'pinhole_crop')
CAMERA_FILES = ('video.mp4', 'report.json', 'intrinsics.txt', 'extrinsics.txt', 'valid_mask.png')
TIMELINE_KEYS = ('clip', 'take_name', 'take_uid', 'split', 'num_frames', 'fps',
                 'source_frame_numbers', 'frame_range_inclusive', 'length_unit', 'extrinsics')


def local_name(name):
    if not isinstance(name, str) or name in ('', '.', '..') or Path(name).name != name:
        raise ValueError(f'Expected a local filename/camera name: {name!r}')
    return name


def source_shape(native_hw, long_edge=None):
    if long_edge is None:
        return tuple(native_hw)
    scale = long_edge / max(native_hw)
    return tuple(max(1, round(value * scale)) for value in native_hw)


def exclusion_reference_hw(source_hw):
    """Preserve a circular source exclusion on a reference with long edge 448."""
    return tuple(value * 448.0 / max(source_hw) for value in source_hw)


def load_matrices(directory, n, intrinsics='intrinsics.txt'):
    K = np.loadtxt(directory / intrinsics, ndmin=2)
    E = np.loadtxt(directory / 'extrinsics.txt', ndmin=2)
    if K.shape != (n, 9) or E.shape != (n, 16):
        raise ValueError(f'Calibration row count disagrees with timeline: {directory}')
    K, E = K.reshape(n, 3, 3), E.reshape(n, 4, 4)
    if (not np.isfinite(K).all() or not np.isfinite(E).all()
            or np.any(K[:, (0, 1), (0, 1)] <= 0)
            or not np.allclose(K[:, 2], [0, 0, 1], atol=1e-8)
            or not np.allclose(K[:, (0, 1), (1, 0)], 0, atol=1e-8)
            or not np.allclose(E[:, 3], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(E[:, :3, :3] @ E[:, :3, :3].transpose(0, 2, 1), np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(E[:, :3, :3]), 1, atol=1e-4)):
        raise ValueError(f'Invalid camera calibration: {directory}')
    return K, E


def load_camera(directory, setting, meta, output_hw=None):
    report = read_json(directory / 'report.json')
    model = report.get('camera_model')
    if (report.get('camera_setting') != setting or report.get('extrinsics') != 'world_to_camera'
            or report.get('num_frames') != meta['num_frames']
            or not np.isclose(report.get('fps', 0), meta['fps'], atol=1e-3, rtol=0)
            or (setting != 'fisheye' and model != 'pinhole')):
        raise ValueError(f'Camera setting/timeline mismatch: {directory}')
    wh = report['image_size_wh']
    if len(wh) != 2 or any(type(v) is not int or v <= 0 for v in wh):
        raise ValueError(f'Invalid image dimensions: {directory}')
    native_hw = tuple(wh[::-1])
    hw = native_hw if output_hw is None else tuple(output_hw)
    K, E = load_matrices(directory, meta['num_frames'])
    if not np.allclose(K, report['intrinsics'], atol=1e-6, rtol=0):
        raise ValueError(f'Camera report disagrees with intrinsics: {directory}')
    mask = cv2.imread(str(directory / 'valid_mask.png'), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != native_hw or not np.isin(mask, [0, 255]).all() or not mask.any():
        raise ValueError(f'Invalid or empty camera support mask: {directory}')
    mask = cv2.resize(mask, hw[::-1], interpolation=cv2.INTER_NEAREST_EXACT) == 255
    depth_adapter.check_video(directory / 'video.mp4', wh, meta['num_frames'], meta['fps'])
    distortion, params, max_solid_angle_rad = None, None, None
    if setting == 'fisheye':
        distortion = read_json(directory / 'distortion.json')
        if distortion.get('model') != model or distortion.get('image_size_wh') != wh:
            raise ValueError(f'Distortion model/dimensions mismatch: {directory}')
        if directory.parent.name.startswith('ego_'):
            max_solid_angle_rad = validate_fisheye_max_solid_angle(distortion.get('max_solid_angle_rad'))
            if report.get('sdk_max_solid_angle_rad') != max_solid_angle_rad:
                raise ValueError(f'Fisheye angular limit disagrees with camera report: {directory}')
            params = np.asarray(distortion.get('projection_params'), dtype=np.float64)
            if (model != 'FISHEYE624' or distortion.get('parameter_order') != PARAMETER_ORDER
                    or params.shape != (15,) or not np.isfinite(params).all() or params[0] <= 0
                    or not np.allclose(K, fisheye_intrinsics(params), atol=1e-6, rtol=0)):
                raise ValueError(f'Invalid ego FISHEYE624 calibration: {directory}')
            sy, sx = np.asarray(hw) / native_hw
            if not np.isclose(sx, sy):
                raise ValueError('Ego fisheye resizing must preserve aspect ratio')
            params = params.copy()
            params[0] *= sx
            params[1:3] = (params[1:3] + .5) * sx - .5
    return dict(directory=directory, setting=setting, model=model, native_hw=native_hw, hw=hw,
                K=resize_intrinsics(K, native_hw, hw), E=E, mask=mask, params=params,
                distortion=distortion, report=report, max_solid_angle_rad=max_solid_angle_rad)


def collect_hashes(paths):
    return {name: sha256(path) for name, path in sorted(paths.items())}


def load_inputs(directory, pinhole_root, size=448, source_size=None):
    directory = Path(directory).resolve()
    depth_meta = depth_io.read_clip_metadata(directory)
    key = f'{directory.parent.name}/{directory.name}'
    prepared = Path(pinhole_root).resolve() / key
    meta = read_json(prepared / 'metadata.json')
    if (depth_meta.get('schema') not in depth_io.SCHEMAS or depth_meta.get('complete') is not True
            or meta.get('schema') != depth_adapter.SOURCE_SCHEMA or meta.get('complete') is not True
            or depth_meta.get('depth_definition') != 'camera-space Z'
            or meta.get('extrinsics') != 'world_to_camera' or meta.get('length_unit') != 'meter'
            or meta.get('clip') != key or Path(depth_meta['source_clip']).resolve() != prepared):
        raise ValueError(f'Expected matching completed metric EgoExo exports: {directory}')
    for field in TIMELINE_KEYS:
        if depth_meta[field] != meta[field]:
            raise ValueError(f'Depth/preparation {field} mismatch: {key}')
    start, end = meta['frame_range_inclusive']
    if (meta['num_frames'] < 1 or not np.isfinite(meta['fps']) or meta['fps'] <= 0
            or meta['source_frame_numbers'] != list(range(start, end + 1))
            or meta['num_frames'] != end - start + 1):
        raise ValueError(f'Invalid source timeline: {key}')
    views = sorted(local_name(v) for v in depth_meta['views'])
    if not views or views != sorted(v for v in meta['views'] if v.startswith('exo_')):
        raise ValueError(f'Depth cameras disagree with prepared cameras: {key}')
    egos = sorted(local_name(v) for v in meta['views'] if v.startswith('ego_'))
    if not egos:
        raise ValueError(f'Missing ego camera: {key}')
    paths = {'prepared/metadata.json': prepared / 'metadata.json',
             'depth/metadata.json': directory / 'metadata.json'}
    cameras = {}
    for view in [*views, *egos]:
        cameras[view] = {}
        settings = SETTINGS if view in egos else ('fisheye', 'pinhole_crop')
        for setting in settings:
            folder = prepared / view / setting
            if meta['views'][view].get(setting) != f'{view}/{setting}/report.json':
                raise ValueError(f'Unexpected prepared camera path: {view}/{setting}')
            files = (*CAMERA_FILES, 'distortion.json') if setting == 'fisheye' else CAMERA_FILES
            paths.update({f'prepared/{view}/{setting}/{name}': folder / name for name in files})
            cameras[view][setting] = load_camera(folder, setting, meta, (size, size) if view in egos else None)
        first = cameras[view]['fisheye']['E']
        if any(not np.allclose(c['E'], first, atol=1e-6, rtol=0) for c in cameras[view].values()):
            raise ValueError(f'Camera settings disagree on prepared axes/poses: {view}')
    sources = {}
    for view in views:
        folder = directory / view
        is_compact = depth_meta.get('layout') == compact.LAYOUT
        cm = depth_meta['views'][view] if is_compact else read_json(folder / 'metadata.json')
        if not is_compact:
            if (cm.get('schema') != depth_meta['schema'] or cm.get('complete') is not True
                    or cm.get('output_view') != view or cm.get('depth_definition') != 'camera-space Z'
                    or cm.get('signature') != depth_meta['signature']):
                raise ValueError(f'Invalid per-camera depth manifest: {folder}')
            for field in TIMELINE_KEYS:
                if cm[field] != meta[field]:
                    raise ValueError(f'Per-camera {field} mismatch: {folder}')
        storage = cm['depth_storage']
        native = storage['format'] == 'ffv1'
        shape = storage['shape'] if native or is_compact else cm['depth_shape']
        if len(shape) != 3 or shape[0] != meta['num_frames'] or min(shape) < 1:
            raise ValueError(f'Invalid stored depth shape: {folder}')
        if is_compact:
            compact.required_artifacts(depth_meta)
            filename = storage['filename']
            paths[f'depth/{filename}'] = compact.local_path(directory, filename)
            K, E = compact.calibration(directory, depth_meta, view)
        else:
            filename = local_name(storage['filename'])
            intrinsics = 'native_intrinsics.txt' if native else 'intrinsics.txt'
            names = ('metadata.json', filename, intrinsics, 'extrinsics.txt', 'valid_mask.png')
            paths.update({f'depth/{view}/{name}': folder / name for name in names})
            K, E = load_matrices(folder, meta['num_frames'], intrinsics)
        source = cameras[view]['pinhole_crop']
        if (not source['mask'].all()
                or not np.allclose(K, resize_intrinsics(source['K'], source['hw'], shape[1:]), atol=1e-4, rtol=1e-6)
                or not np.allclose(E, source['E'], atol=1e-6, rtol=0)):
            raise ValueError(f'Depth calibration disagrees with prepared source: {folder}')
        hw = source_shape(shape[1:], source_size)
        sources[view] = dict(directory=folder, camera=source, native=native, depth_shape=tuple(shape), hw=hw,
                             K=resize_intrinsics(K, shape[1:], hw), E=E, c2w=np.linalg.inv(E))
    hashes = collect_hashes(paths)
    # Reject stale depth generated from different prepared RGB/calibration.
    for name, digest in depth_meta['input_sha256'].items():
        if hashes.get(f'prepared/{name}') != digest:
            raise ValueError(f'Prepared inputs changed since depth export: {name}')
    for name, digest in hashes.items():
        if name.startswith('depth/') and name != 'depth/metadata.json':
            if depth_meta['output_sha256'].get(name[6:]) != digest:
                raise ValueError(f'Depth file checksum mismatch: {name}')
    return dict(key=key, meta=meta, depth_meta=depth_meta, directory=directory, prepared=prepared,
                views=views, egos=egos, cameras=cameras, sources=sources, paths=paths, hashes=hashes)
