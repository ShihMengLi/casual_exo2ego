"""Read prepared EgoExo pinhole exos without opening any ego inputs."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from pi3.utils.image_utils import _choose_resize_hw_from_pixel_limit

SOURCE_SCHEMA = 'egoexo_selected_views_v1'
CAMERA_CW90 = np.array([[0., -1., 0., 0.], [1., 0., 0., 0.],
                        [0., 0., 1., 0.], [0., 0., 0., 1.]])


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def discover_clips(root, clips=None, takes=None, max_clips=None):
    root = Path(root).resolve()
    if clips:
        paths = []
        for key in sorted(set(clips)):
            path = root / key
            if (len(Path(key).parts) != 2 or Path(key).is_absolute()
                    or '..' in Path(key).parts or not path.resolve().is_relative_to(root)):
                raise ValueError(f'Expected TAKE/START_END clip key: {key}')
            if not (path / 'metadata.json').is_file():
                raise FileNotFoundError(path / 'metadata.json')
            paths.append(path)
    else:
        paths = sorted(p.parent for p in root.glob('*/*/metadata.json')
                       if not any(part.startswith('.') for part in p.relative_to(root).parts))
    if takes:
        paths = [p for p in paths if p.parent.name in takes]
    return paths if max_clips is None else paths[:max_clips]


def worker_owner(key, num_workers):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big') % num_workers


def resize_intrinsics(K, source_hw, target_hw):
    result = np.array(K, dtype=np.float64, copy=True)
    sx, sy = target_hw[1] / source_hw[1], target_hw[0] / source_hw[0]
    result[..., 0, :] *= sx
    result[..., 1, :] *= sy
    result[..., 0, 2] += (sx - 1) / 2
    result[..., 1, 2] += (sy - 1) / 2
    return result


def landscape_camera(K, E, source_hw):
    """CW image rotation and camera-axis rotation preserve every world ray and Z."""
    h, w = source_hw
    if w >= h:
        return K.copy(), E.copy(), (h, w), False
    pixels = np.array([[0., -1., h - 1.], [1., 0., 0.], [0., 0., 1.]])
    return (pixels @ K @ CAMERA_CW90[:3, :3].T,
            CAMERA_CW90 @ E, (w, h), True)


def baselines(poses):
    if poses.ndim != 4 or poses.shape[1] < 2 or poses.shape[-2:] != (4, 4):
        raise ValueError('Metric scale requires at least two distinct exo cameras')
    i, j = np.triu_indices(poses.shape[1], k=1)
    distances = np.linalg.norm(poses[:, i, :3, 3] - poses[:, j, :3, 3], axis=-1)
    if not np.isfinite(distances).all() or np.any(distances < 1e-4):
        raise ValueError('Invalid or near-zero exo camera-pair baseline')
    return distances


def check_video(path, wh, n, fps):
    capture = cv2.VideoCapture(str(path))
    try:
        actual_wh = [int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        if (not capture.isOpened() or actual_wh != wh
                or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != n
                or not np.isclose(capture.get(cv2.CAP_PROP_FPS), fps, atol=1e-3, rtol=0)):
            raise ValueError(f'Video header disagrees with prepared calibration: {path}')
    finally:
        capture.release()


def input_hashes(directory, views):
    # Deliberately exclude batch_state.json and every ego camera file.
    names = ['metadata.json']
    for view in views:
        names.extend(f'{view}/pinhole_crop/{name}' for name in (
            'report.json', 'video.mp4', 'intrinsics.txt', 'extrinsics.txt', 'valid_mask.png'))
    return {name: sha256(directory / name) for name in names}


def load_clip(directory, pixel_limit):
    directory = Path(directory).resolve()
    meta = read_json(directory / 'metadata.json')
    if meta.get('schema') != SOURCE_SCHEMA or meta.get('complete') is not True:
        raise ValueError('Require a completed EgoExo prepared clip')
    if (meta.get('extrinsics') != 'world_to_camera' or meta.get('length_unit') != 'meter'
            or meta.get('clip') != f'{directory.parent.name}/{directory.name}'):
        raise ValueError('Unexpected prepared clip identity or camera conventions')
    n, fps = meta['num_frames'], meta['fps']
    start, end = meta['frame_range_inclusive']
    if (n < 1 or not np.isfinite(fps) or fps <= 0 or n != end - start + 1
            or meta['source_frame_numbers'] != list(range(start, end + 1))):
        raise ValueError('Invalid prepared frame timeline')
    views = sorted(view for view in meta['views'] if view.startswith('exo_'))
    if len(views) < 2:
        raise ValueError('Metric scale requires at least two distinct exo cameras')
    for view in views:
        if Path(view).name != view or meta['views'][view].get('pinhole_crop') != f'{view}/pinhole_crop/report.json':
            raise ValueError(f'Invalid pinhole exo path: {view}')
    hashes = input_hashes(directory, views)
    cameras = {}
    for view in views:
        source = directory / view / 'pinhole_crop'
        report = read_json(source / 'report.json')
        wh = report['image_size_wh']
        if (report.get('camera_model') != 'pinhole' or report.get('camera_setting') != 'pinhole_crop'
                or report.get('extrinsics') != 'world_to_camera' or report['num_frames'] != n
                or not np.isclose(report['fps'], fps, atol=1e-3, rtol=0)
                or len(wh) != 2 or min(wh) < 14):
            raise ValueError(f'{view}: invalid pinhole report')
        K = np.loadtxt(source / 'intrinsics.txt', ndmin=2)
        E = np.loadtxt(source / 'extrinsics.txt', ndmin=2)
        if K.shape != (n, 9) or E.shape != (n, 16):
            raise ValueError(f'{view}: calibration rows do not match the timeline')
        K, E = K.reshape(n, 3, 3), E.reshape(n, 4, 4)
        if (not np.isfinite(K).all() or not np.isfinite(E).all()
                or np.any(K[:, (0, 1), (0, 1)] <= 0)
                or not np.allclose(K, report['intrinsics'], atol=1e-6, rtol=0)
                or not np.allclose(K[:, 2], [0, 0, 1], atol=1e-8)
                or not np.allclose(K[:, (0, 1), (1, 0)], 0, atol=1e-8)
                or not np.allclose(E[:, 3], [0, 0, 0, 1], atol=1e-8)
                or not np.allclose(E[:, :3, :3] @ E[:, :3, :3].transpose(0, 2, 1), np.eye(3), atol=1e-4)
                or not np.allclose(np.linalg.det(E[:, :3, :3]), 1, atol=1e-4)):
            raise ValueError(f'{view}: invalid intrinsics or rigid world-to-camera extrinsics')
        mask = cv2.imread(str(source / 'valid_mask.png'), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != tuple(wh[::-1]) or not np.all(mask == 255):
            raise ValueError(f'{view}: expected a fully valid pinhole_crop image')
        check_video(source / 'video.mp4', wh, n, fps)
        lK, lE, hw, rotated = landscape_camera(K, E, tuple(wh[::-1]))
        cameras[view] = dict(source=source, source_hw=tuple(wh[::-1]), K=K, E=E,
                             landscape_K=lK, landscape_E=lE, landscape_hw=hw, rotated=rotated)
    sizes = [camera['landscape_hw'] for camera in cameras.values()]
    ratios = [w / h for h, w in sizes]
    if max(ratios) / min(ratios) > 1.01:
        raise ValueError('Exo aspect ratios differ after landscape normalization; cannot use one common grid')
    hw = _choose_resize_hw_from_pixel_limit(min(h for h, _ in sizes), min(w for _, w in sizes), pixel_limit, 14)
    Ks, poses = [], []
    for camera in cameras.values():
        Ks.append(resize_intrinsics(camera['landscape_K'], camera['landscape_hw'], hw))
        poses.append(np.linalg.inv(camera['landscape_E']))
    poses = np.stack(poses, axis=1)
    baselines(poses)
    return dict(directory=directory, metadata=meta, views=views, cameras=cameras,
                inference_hw=hw, input_Ks=np.stack(Ks, axis=1), poses=poses, input_hashes=hashes)


def image_windows(clip, window_frames):
    """Decode synchronized exos sequentially, keeping one RGB window in memory."""
    captures = []
    n, (h, w) = clip['metadata']['num_frames'], clip['inference_hw']
    try:
        for view in clip['views']:
            cap = cv2.VideoCapture(str(clip['cameras'][view]['source'] / 'video.mp4'))
            captures.append(cap)
            if not cap.isOpened():
                raise ValueError(f'Cannot open {view}')
        for start in range(0, n, window_frames):
            stop = min(n, start + window_frames)
            images = np.empty((stop-start, len(captures), h, w, 3), dtype=np.uint8)
            for column, (view, cap) in enumerate(zip(clip['views'], captures)):
                camera = clip['cameras'][view]
                for index in range(stop-start):
                    ok, frame = cap.read()
                    if not ok or frame.shape[:2] != camera['source_hw']:
                        raise ValueError(f'{view}: missing or malformed frame {start+index}')
                    if camera['rotated']:
                        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                    images[index, column] = cv2.cvtColor(
                        cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            yield start, stop, images
            del images
        if any(cap.read()[0] for cap in captures):
            raise ValueError('Extra RGB frames beyond the calibrated timeline')
    finally:
        for cap in captures:
            cap.release()
