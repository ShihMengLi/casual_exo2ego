"""Read the frozen Nymeria selection and its prepared 768-square ego cameras."""

import re

import cv2
import numpy as np

from render_lattice import digest, read_json


INPUT_SCHEMA = 'nymeria_selected_56_rectification_v1'
SCHEMA = 'nymeria_selected_56_lattice_v1'
NORMALIZATION = 'K_normalized = diag(1/width, 1/height, 1) @ K_pixels; integer pixel centers'
PARAMETER_ORDER = ['f', 'cx', 'cy', 'k0', 'k1', 'k2', 'k3', 'k4', 'k5', 'p0', 'p1', 's0', 's1', 's2', 's3']


def discover_clips(root):
    """Never expand beyond the accepted selection or silently skip missing clips."""
    path = root / 'selection.json'
    identity = digest(path)
    selection = read_json(path)
    keys = selection['output_keys']
    if (selection.get('schema') != INPUT_SCHEMA or not keys or len(keys) != len(set(keys))
            or any(not re.fullmatch(r'[A-Za-z0-9_-]+/\d{6}_\d{6}', key) for key in keys)):
        raise ValueError('Expected the frozen accepted 56-frame preparation selection')
    if digest(path) != identity:
        raise ValueError('Frozen selection changed during discovery')
    return {key: root / key for key in sorted(keys)}, identity


def load_cameras(source, variants):
    meta = read_json(source / 'metadata.json')
    key = f'{source.parent.name}/{source.name}'
    if (meta.get('schema') != INPUT_SCHEMA or meta.get('complete') is not True or meta.get('clip') != key
            or meta.get('length_unit') != 'meter' or meta.get('extrinsics') != 'world_to_camera'
            or meta.get('num_frames') != 56 or meta.get('fps') != 15.
            or meta.get('intrinsics_normalization') != NORMALIZATION):
        raise ValueError(f'Expected a complete metric, normalized 56-frame Nymeria export: {source}')
    start, end = meta['frame_range_inclusive']
    times = meta['timestamps_ns']
    if (start < 0 or end - start + 1 != 56 or key.split('/')[1] != f'{start:06d}_{end:06d}'
            or len(times) != 56
            or any(type(t) is not int for t in times) or any(b <= a for a, b in zip(times, times[1:]))):
        raise ValueError('Invalid source frame range or target timestamps')
    spec = meta['views']['ego']
    # Folder ranges index the sampled 15 FPS clip timeline. Recording frame IDs
    # can start elsewhere and skip IDs (e.g. 30 FPS source sampled at 15 FPS).
    if meta['source_frame_numbers'] != spec['source_frame_indices']:
        raise ValueError('Source recording frame IDs disagree with the ego timeline')
    if (spec['calibration'] != 'ego/calibration.json' or spec['image_size_wh'] != [768, 768]
            or spec['camera_pose_valid'] != [True] * 56):
        raise ValueError('Expected all 56 upright ego camera poses at 768 square')
    for field in ('source_frame_indices', 'capture_timecode_timestamps_ns'):
        values = spec[field]
        if (len(values) != 56 or any(type(v) is not int for v in values)
                or any(b <= a for a, b in zip(values, values[1:]))):
            raise ValueError(f'Invalid ego {field}')
    inputs = {source / 'metadata.json'}

    def checked(relative):
        path = source / relative
        if digest(path) != meta['output_files'][relative]['sha256']:
            raise ValueError(f'Prepared checksum mismatch: {relative}')
        inputs.add(path)
        return path

    calibration = read_json(checked('ego/calibration.json'))
    p = np.asarray(calibration['source_projection_params'], dtype=np.float64)
    angle = calibration['max_solid_angle_rad']
    validation = calibration['reuse_validation']
    if (calibration.get('schema') != INPUT_SCHEMA or calibration.get('camera_model') != 'FISHEYE624'
            or calibration.get('num_frames') != 56 or calibration.get('source_image_size_wh') != [768, 768]
            or calibration.get('source_projection_parameter_order') != PARAMETER_ORDER
            or calibration.get('camera_axes') != 'x right, y down, z forward; upright image'
            or calibration.get('intrinsics_normalization') != NORMALIZATION
            or calibration.get('source_calibration_mode') != 'reused_unified'
            or calibration.get('support_policy') != 'sdk-angle'
            or validation.get('valid') is not True or validation.get('num_frames') != 56
            or calibration.get('reference_calibration', {}).get('valid') is not True
            or p.shape != (15,) or not np.isfinite(p).all() or p[0] <= 0
            or not np.isfinite(angle) or not 0 < angle < np.pi / 2):
        raise ValueError('Invalid reused 56-frame FISHEYE624 calibration')
    expected_K = np.array([[p[0], 0, p[1]], [0, p[0], p[2]], [0, 0, 1]])
    normalized = np.asarray(calibration['source_intrinsics_normalized'], dtype=np.float64)
    if (normalized.shape != (3, 3)
            or not np.allclose(np.diag([768, 768, 1]) @ normalized, expected_K, atol=1e-7, rtol=0)):
        raise ValueError('Normalized source intrinsics and fisheye model disagree')
    cameras, reference_E = {}, None
    for variant in variants:
        relative = f'ego/{variant}'
        info = spec['variants'][variant]
        model = 'FISHEYE624' if variant == 'fisheye' else 'pinhole'
        if (info['directory'] != relative or info['camera_model'] != model
                or info['image_size_wh'] != [768, 768] or info.get('geometry_reused') is not True):
            raise ValueError(f'Invalid saved ego variant: {relative}')
        paths = {name: checked(f'{relative}/{name}') for name in (
            'intrinsics_normalized.txt', 'extrinsics.txt', 'valid_mask.png', 'video.mp4')}
        K, E = np.loadtxt(paths['intrinsics_normalized.txt']), np.loadtxt(paths['extrinsics.txt'])
        if K.shape != (56, 9) or E.shape != (56, 16):
            raise ValueError(f'Expected 56 camera matrices: {relative}')
        K, E = K.reshape(56, 3, 3).copy(), E.reshape(56, 4, 4)
        K[:, :2] *= 768  # Width/height normalization; no resize or extra half-pixel shift.
        if (not np.isfinite(K).all() or not np.allclose(K[:, 2], [0, 0, 1], rtol=0, atol=1e-9)
                or np.any(K[:, (0, 1), (0, 1)] <= 0) or np.any(K[:, (0, 1), (1, 0)] != 0)
                or not np.allclose(K, K[0], atol=1e-9, rtol=0)):
            raise ValueError(f'Invalid fixed intrinsics: {relative}')
        if variant == 'fisheye' and not np.allclose(K, expected_K, rtol=0, atol=1e-7):
            raise ValueError('Fisheye target intrinsics and saved model disagree')
        if (not np.isfinite(E).all() or not np.allclose(E[:, 3], [0, 0, 0, 1], atol=1e-7)
                or not np.allclose(E[:, :3, :3] @ E[:, :3, :3].transpose(0, 2, 1), np.eye(3), atol=1e-5)
                or not np.allclose(np.linalg.det(E[:, :3, :3]), 1, atol=1e-5)):
            raise ValueError(f'Invalid rigid camera poses: {relative}')
        if reference_E is None:
            reference_E = E
        elif not np.allclose(E, reference_E, rtol=0, atol=1e-9):
            raise ValueError('All ego variants must share the same upright camera poses')
        c2w = np.linalg.inv(E)
        poses = E[0][None] @ c2w
        error = float(np.max(np.abs(np.linalg.norm(poses[:, :3, 3], axis=1)
                                   - np.linalg.norm(c2w[:, :3, 3] - c2w[0, :3, 3], axis=1))))
        if error > 1e-5 or not np.allclose(poses[0], np.eye(4), atol=1e-8, rtol=0):
            raise ValueError('Rebasing to the first camera changed the metric trajectory')
        mask = cv2.imread(str(paths['valid_mask.png']), cv2.IMREAD_GRAYSCALE)
        if (mask is None or mask.shape != (768, 768) or not np.isin(mask, [0, 255]).all() or not mask.any()
                or (variant == 'pinhole_crop' and not (mask == 255).all())):
            raise ValueError(f'Invalid geometric camera support: {relative}')
        capture = cv2.VideoCapture(str(paths['video.mp4']), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        try:
            if (not capture.isOpened() or round(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != 56
                    or abs(capture.get(cv2.CAP_PROP_FPS) - 15) > 1e-3
                    or (round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))) != (768, 768)):
                raise ValueError(f'Expected a 56-frame, 15 FPS, 768-square prepared video: {relative}')
        finally:
            capture.release()
        camera = dict(directory=source / relative, size=(768, 768), K=K, poses=poses,
                      support=mask == 255, model=model, rebase_error=error)
        if variant == 'fisheye':
            camera.update(projection_params=p, max_solid_angle_rad=angle)
        cameras[relative] = camera
    return meta, cameras, sorted(inputs)
