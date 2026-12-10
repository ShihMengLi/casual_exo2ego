"""Read the compact retained dataset without depending on old export paths."""

from dataclasses import replace
from pathlib import Path
import hashlib
import json

import cv2
import numpy as np

from .camera import CameraSequence, MODELS, TRANSITION_MODEL, resize_K


PRESETS = ('fisheye', 'pinhole_crop', 'pinhole_full')


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def identity(path):
    path = Path(path)
    stat = path.stat()
    return dict(path=str(path.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def video_info(path, *, n=None, fps=None):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open video: {path}')
        wh = tuple(int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        count, rate = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        if min(wh) < 2 or count < 1 or rate <= 0:
            raise ValueError(f'Invalid video header: {path}')
        if n is not None and n != count or fps is not None and not np.isclose(fps, rate, atol=.01):
            raise ValueError(f'Video timeline mismatch: {path}')
        return wh, count, rate
    finally:
        cap.release()


def rgb_frames(path, camera):
    wh, _, _ = video_info(path, n=camera.n, fps=camera.fps)
    if wh != camera.wh:
        raise ValueError(f'RGB dimensions do not match calibration: {path}')
    cap = cv2.VideoCapture(str(path))
    try:
        for i in range(camera.n):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f'Video ended at frame {i}: {path}')
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if cap.read()[0]:
            raise ValueError(f'Video has extra frames: {path}')
    finally:
        cap.release()


def validate_video(path, camera):
    for _ in rgb_frames(path, camera):
        pass


def mask_file(path, wh):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != wh[::-1] or not np.isin(mask, [0, 255]).all():
        raise ValueError(f'Missing/invalid support mask: {path}')
    return mask != 0


class Clip:
    def __init__(self, root, key, ego='ego_aria01', human_root=None):
        self.root, self.key, self.ego = Path(root), key, ego
        parts = Path(key).parts
        if len(parts) != 2 or any(p.startswith('.') for p in parts) or Path(key).is_absolute():
            raise ValueError('Expected clip TAKE/START_END')
        if Path(ego).name != ego or not ego.startswith('ego_'):
            raise ValueError('Expected a local ego camera name')
        self.prepared = self.root/'pinhole_rectification/results'/key
        self.meta = read_json(self.prepared/'metadata.json')
        if (self.meta.get('schema') != 'egoexo_high_resolution_v1' or not self.meta.get('complete')
                or self.meta.get('extrinsics') != 'world_to_camera' or self.meta.get('length_unit') != 'meter'
                or self.meta.get('clip') != key):
            raise ValueError(f'Expected completed compact camera export: {self.prepared}')
        self.frames = np.asarray(self.meta['source_frame_numbers'], dtype=np.int64)
        if len(self.frames) != self.meta['num_frames'] or self.ego not in self.meta['views']:
            raise ValueError('Invalid clip timeline or missing ego camera')
        self.human_root = Path(human_root) if human_root else None
        self._cameras = {}
        self._depth_inputs = {}
        self.inputs = {self.prepared/'metadata.json'}

    def add(self, *paths):
        self.inputs.update(Path(p) for p in paths)

    def folder(self, stage):
        return self.root/stage/self.key

    def camera(self, view, variant):
        key = view, variant
        if key in self._cameras:
            return self._cameras[key]
        spec = self.meta['views'][view]['variants'][variant]
        folder = self.prepared/view/variant
        wh = tuple(spec['image_size_wh'])
        Kpath, Epath = folder/'intrinsics_normalized.txt', folder/'extrinsics.txt'
        Cpath, Mpath = self.prepared/view/'calibration.json', folder/'valid_mask.png'
        K = np.loadtxt(Kpath, ndmin=2).reshape(-1, 3, 3)
        K = np.diag([*wh, 1])[None] @ K
        E = np.loadtxt(Epath, ndmin=2).reshape(-1, 4, 4)
        c = read_json(Cpath)
        model = spec['camera_model']
        if model == 'FISHEYE624':
            D = np.asarray(c['source_projection_params'][3:], float)
            angle = c['reference_calibration']['max_solid_angle_rad']
        elif model == 'OPENCV_FISHEYE':
            D = np.asarray(c['source_projection_params'], float)
            if D.shape != (4,):
                D = np.asarray(c['reference_calibration']['distortion_coeffs'], float)
            angle = np.deg2rad(89.5)
        else:
            D = np.zeros(0); angle = np.deg2rad(89.5)
        camera = CameraSequence(model, wh, K, np.tile(D, (len(self.frames), 1)), E,
                                self.frames, self.meta['fps'], np.full(len(self.frames), angle),
                                mask_file(Mpath, wh)).validate()
        self.add(Kpath, Epath, Cpath, Mpath)
        self._cameras[key] = camera
        return camera

    def selected_exo(self, explicit=None):
        if explicit:
            if explicit not in self.meta['views'] or not explicit.startswith('exo_'):
                raise ValueError(f'Unknown exo camera: {explicit}')
            return explicit
        path = self.folder('exo_depth_alignment/results')/self.ego/'selection.json'
        if path.is_file():
            self.add(path)
            return self.selected_exo(read_json(path)['winner'])
        path = self.folder('exo_depth_alignment/results')/'metadata.json'
        if path.is_file():
            meta = read_json(path)
            if not meta.get('complete') or meta.get('clip') != self.key:
                raise ValueError('Incomplete or mismatched saved exo selection')
            decision = meta.get('ego_selections', {}).get(self.ego)
            if decision is not None:
                self.add(path)
                return self.selected_exo(decision['winner'])
        folders = sorted((self.folder('body4d/results')/self.ego).glob('from_exo_*'))
        if len(folders) == 1:
            return self.selected_exo(folders[0].name.removeprefix('from_'))
        raise ValueError('No saved exo selection; specify --exo explicitly')

    def body4d_paths(self, exo):
        root = self.folder('body4d/results')/self.ego/f'from_{exo}'
        return root/'inference/human.npz', root/'render/fisheye/extrinsics.txt'

    def body4d_inputs(self, exo):
        human, transforms = self.body4d_paths(exo)
        return human, transforms if transforms.is_file() else human.parent/'camera_inputs.npz'

    def body4d_transforms(self, exo, human):
        """Reuse saved transforms, or recover the original zero-offset left-eye view."""
        from EgoX.datasets.egoexo.body4d.geometry import left_eye_camera, rigid_sequence
        path, transforms = self.body4d_paths(exo)
        if not np.array_equal(human['source_frame_numbers'], self.frames):
            raise ValueError('Body4D timeline mismatch')
        if transforms.is_file():
            E = np.loadtxt(transforms).reshape(-1, 4, 4)
            self.add(transforms)
        else:
            saved_path = path.parent/'camera_inputs.npz'
            self.add(saved_path)
            source = self.camera(exo, 'pinhole_crop')
            target = self.camera(self.ego, 'fisheye')
            with np.load(saved_path, allow_pickle=False) as saved:
                if (not np.array_equal(saved['source_frame_numbers'], self.frames)
                        or not np.isclose(saved['fps'], self.meta['fps'])
                        or saved['exo_w2c'].shape != source.E.shape
                        or saved['ego_w2c'].shape != target.E.shape
                        or not np.allclose(saved['exo_w2c'], source.E, atol=1e-8, rtol=0)
                        or not np.allclose(saved['ego_w2c'], target.E, atol=1e-8, rtol=0)):
                    raise ValueError('Saved Body4D cameras/timeline disagree with prepared cameras')
                _, E = left_eye_camera(human['joints'], saved['exo_w2c'], saved['ego_w2c'])
        if len(E) != len(self.frames):
            raise ValueError('Body4D transform timeline mismatch')
        return rigid_sequence(E)

    def smplh_path(self):
        if self.human_root is not None:
            return self.human_root/self.key.split('/')[0]/'points_triangulated_world_results_merged.npz'
        meta = self.folder('smplx_rendering/results_quad_wireframe')/'metadata.json'
        if meta.is_file():
            self.add(meta)
            return Path(read_json(meta)['body']['source'])
        return None

    def depth_source(self, exo, kind='aligned'):
        if kind == 'aligned':
            folder = self.folder('exo_depth_alignment/results')/self.ego/'depth'/exo
        else:
            folder = self.folder('depth_estimation/results_multi_exo_pi3x')/exo
        clip_root = self.folder('exo_depth_alignment/results' if kind == 'aligned'
                                else 'depth_estimation/results_multi_exo_pi3x')
        clip_meta = clip_root/'metadata.json'
        if clip_meta.is_file() and read_json(clip_meta).get('layout') == 'depth_only_v1':
            from EgoX.datasets.egoexo.depth_estimation import compact
            root, meta, key = compact.locate(folder)
            entry = compact.records(meta)[key]
            if (meta.get('depth_definition') != 'camera-space Z' or meta.get('length_unit') != 'meter'
                    or meta.get('clip') != self.key or key.split('/')[-1] != exo
                    or meta.get('source_frame_numbers') != self.frames.tolist()
                    or not np.isclose(meta['fps'], self.meta['fps'])
                    or entry.get('static_support') != 'all_valid'
                    or entry.get('invalid_depth_value') != 0):
                raise ValueError('Compact depth/camera timeline or convention mismatch')
            shape = entry['depth_storage']['shape']
            if len(shape) != 3 or shape[0] != len(self.frames):
                raise ValueError('Compact depth shape disagrees with timeline')
            wh = tuple(shape[1:][::-1])
            K, E = compact.calibration(root, meta, key)
            base = self.camera(exo, 'pinhole_crop')
            if (not np.allclose(K, resize_K(base.K, base.wh, wh), atol=1e-5, rtol=1e-6)
                    or not np.allclose(E, base.E, atol=1e-8, rtol=0)):
                raise ValueError('Compact depth calibration disagrees with prepared camera')
            reference = Path(meta['reference_depth_directory']) if kind == 'aligned' else root
            reference_meta = compact.read_metadata(reference)
            paths = {clip_meta, Path(meta['source_clip'])/'metadata.json',
                     compact.local_path(root, entry['depth_storage']['filename']),
                     reference/'metadata.json', Path(reference_meta['source_clip'])/'metadata.json',
                     Path(reference_meta['source_clip'])/exo/'pinhole_crop/extrinsics.txt'}
            self._depth_inputs[(exo, kind)] = paths
            self.add(*paths)
            camera = replace(base, wh=wh, K=K, E=E, support=np.ones(wh[::-1], bool)).validate()
            return folder, camera, dict(meta, depth_storage=entry['depth_storage'], output_view=exo)
        meta = read_json(folder/'metadata.json')
        if (not meta.get('complete') or meta.get('depth_definition') != 'camera-space Z'
                or meta.get('length_unit') != 'meter' or meta.get('output_view') != exo
                or meta.get('source_frame_numbers') != self.frames.tolist()
                or not np.isclose(meta['fps'], self.meta['fps'])):
            raise ValueError(f'Depth/camera timeline or convention mismatch: {folder}')
        wh = tuple(meta['depth_storage']['shape'][1:][::-1])
        # The compact export omits the old depth-directory calibration text files.
        # Undo the documented pixel-center resize of the retained pinhole camera.
        base = self.camera(exo, 'pinhole_crop')
        K = resize_K(base.K, base.wh, wh)
        reference = self.folder('depth_estimation/results_multi_exo_pi3x')/exo/'metadata.json'
        original = read_json(reference) if reference.is_file() else meta
        model_K = original.get('preprocessing', {}).get('model_intrinsics')
        if model_K is not None and original.get('preprocessing', {}).get('rotation_for_inference') == 'none':
            expected = np.asarray(model_K, float)
            # Preserve the exact saved grid, rather than high-resolution rounding.
            if not np.allclose(K, expected, atol=1e-5, rtol=1e-6):
                raise ValueError('Retained pinhole calibration disagrees with saved depth-grid intrinsics')
            K = np.repeat(expected[None], base.n, 0)
        if reference.is_file():
            self.add(reference)
        camera = replace(base, wh=wh, K=K, support=mask_file(folder/'valid_mask.png', wh)).validate()
        filename = meta['depth_storage']['filename']
        if Path(filename).name != filename:
            raise ValueError('Depth storage filename must be local')
        self.add(folder/'metadata.json', folder/filename, folder/'valid_mask.png')
        self._depth_inputs[(exo, kind)] = {folder/'metadata.json', folder/filename, folder/'valid_mask.png'}
        if reference.is_file():
            self._depth_inputs[(exo, kind)].add(reference)
        return folder, camera, meta

    def depth_input_paths(self, exo, kind='aligned'):
        if (exo, kind) not in self._depth_inputs:
            self.depth_source(exo, kind)
        return self._depth_inputs[(exo, kind)]


def remap_grid(source, target, index):
    rays, target_valid = target.rays(index)
    return remap_rays(source, rays, target_valid, index)


def remap_rays(source, rays, target_valid, index):
    """Map target rays into recorded RGB, including its calibrated support."""
    uv = source.project(rays, index)
    angle = np.arctan2(np.linalg.norm(rays[..., :2], axis=-1), rays[..., 2])
    w, h = source.wh
    valid = (target_valid & np.isfinite(uv).all(-1) & (angle <= source.max_angle[index])
             & (uv[..., 0] >= 0) & (uv[..., 0] <= w-1)
             & (uv[..., 1] >= 0) & (uv[..., 1] <= h-1))
    mx, my = np.moveaxis(np.where(valid[..., None], uv, -1).astype('f4'), -1, 0)
    if source.support is not None:
        support = cv2.remap(source.support.astype('uint8'), mx, my, cv2.INTER_NEAREST) > 0
        valid &= support
        mx[~valid] = my[~valid] = -1
    return mx, my, valid


def transition_support_source(clip, target):
    """Transitions share RGB's recorded field of view across all modalities."""
    return clip.camera(clip.ego, 'fisheye') if target.model == TRANSITION_MODEL else None


def supported_rays(target, index, source=None, scale=1):
    """Keep target geometry, restricting support to source RGB when requested.

    Use the native source calibration/mask, not a resized endpoint mask: its
    footprint must be warped through the current transition lens at every frame.
    """
    rays, valid = target.rays(index, scale)
    if source is not None:
        _, _, valid = remap_rays(source, rays, valid, index)
    return rays, valid
