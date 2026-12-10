"""Per-frame OpenCV cameras. Pixel centers are integers throughout."""

from dataclasses import dataclass, field, replace
import hashlib
import json

import cv2
import numpy as np

from EgoX.datasets.egohtr.fisheye_camera import project_fisheye624


TRANSITION_MODEL = 'FISHEYE624_PINHOLE'
MODELS = {"pinhole": 0, "FISHEYE624": 12, "OPENCV_FISHEYE": 4, TRANSITION_MODEL: 12}


def resize_K(K, old_wh, new_wh):
    scale = np.asarray(new_wh, float) / old_wh
    result = np.array(K, dtype=np.float64, copy=True)
    result[..., :2, :] *= scale[:, None]
    result[..., :2, 2] += .5 * scale - .5
    return result


def series(value, n, shape=()):
    """Accept a constant, a dense sequence, or linearly interpolated keyframes."""
    if isinstance(value, dict):
        if set(value) != {"keyframes"}:
            raise ValueError("A schedule must contain only 'keyframes'")
        rows = value["keyframes"]
        ids = np.asarray([row[0] for row in rows], dtype=float)
        values = np.asarray([row[1] for row in rows], dtype=float)
        if (len(ids) < 1 or ids[0] != 0 or ids[-1] != n - 1
                or np.any(np.diff(ids) <= 0) or np.any(ids != np.floor(ids))
                or values.shape != (len(ids), *shape)):
            raise ValueError(f"Keyframes must span frame indices 0..{n-1}, in order, values shaped {shape}")
        flat = values.reshape(len(ids), -1)
        result = np.stack([np.interp(np.arange(n), ids, column) for column in flat.T], -1)
        result = result.reshape(n, *shape)
    else:
        result = np.asarray(value, dtype=float)
        if result.shape == shape:
            result = np.broadcast_to(result, (n, *shape)).copy()
        elif result.shape != (n, *shape):
            raise ValueError(f"Expected constant {shape} or sequence {(n, *shape)}, got {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError("Camera values must be finite")
    return result


@dataclass
class CameraSequence:
    model: str
    wh: tuple
    K: np.ndarray
    distortion: np.ndarray
    E: np.ndarray
    frames: np.ndarray
    fps: float
    max_angle: np.ndarray
    # A retained preset mask is part of its calibrated support, not inferred from RGB.
    support: np.ndarray | None = None
    # Transition-only data. Zero is the calibrated fisheye; one is pinhole.
    pinhole_weight: np.ndarray | None = None
    fisheye_support: np.ndarray | None = None
    pinhole_support: np.ndarray | None = None
    # Optional resolved random schedule, persisted for exact replay/inspection.
    animation: dict | None = None
    # Runtime acceleration only; excluded from saved camera data and signatures.
    ray_maps: object = field(default=None, repr=False, compare=False)

    @property
    def n(self):
        return len(self.frames)

    def validate(self):
        if self.model not in MODELS:
            raise ValueError(f"Unsupported lens model: {self.model}")
        if len(self.wh) != 2 or any(int(v) != v or v < 2 or v % 2 for v in self.wh):
            raise ValueError("Video width/height must be positive even integers >= 2")
        if (self.frames.shape != (self.n,) or self.n < 1 or self.frames.dtype.kind not in 'iu'
                or np.any(np.diff(self.frames) <= 0) or self.fps <= 0 or not np.isfinite(self.fps)):
            raise ValueError("Invalid camera timeline")
        if (self.K.shape != (self.n, 3, 3) or not np.isfinite(self.K).all()
                or np.any(self.K[:, (0, 1), (0, 1)] <= 0)
                or not np.allclose(self.K[:, 2], [0, 0, 1])
                or not np.allclose(self.K[:, (0, 1), (1, 0)], 0)):
            raise ValueError("Require finite positive focal lengths and zero-skew intrinsics")
        if (self.E.shape != (self.n, 4, 4) or not np.isfinite(self.E).all()
                or not np.allclose(self.E[:, 3], [0, 0, 0, 1])
                or not np.allclose(self.E[:, :3, :3] @ self.E[:, :3, :3].transpose(0, 2, 1), np.eye(3), atol=1e-5)
                or not np.allclose(np.linalg.det(self.E[:, :3, :3]), 1, atol=1e-5)):
            raise ValueError("Invalid world-to-camera extrinsics")
        if self.distortion.shape != (self.n, MODELS[self.model]) or not np.isfinite(self.distortion).all():
            raise ValueError("Distortion coefficient count does not match lens model")
        if (self.max_angle.shape != (self.n,) or not np.isfinite(self.max_angle).all()
                or np.any(self.max_angle <= 0) or np.any(self.max_angle >= np.pi / 2)):
            raise ValueError("This renderer supports forward-facing rays with 0 < max_angle < pi/2")
        if self.model == "FISHEYE624" and not np.allclose(self.K[:, 0, 0], self.K[:, 1, 1], atol=1e-6):
            raise ValueError("FISHEYE624 has one focal length: fx must equal fy")
        for mask in (self.support, self.fisheye_support, self.pinhole_support):
            if mask is not None and mask.shape != self.wh[::-1]:
                raise ValueError("Static support mask does not match camera size")
        if self.model == TRANSITION_MODEL:
            if (self.pinhole_weight is None or self.pinhole_weight.shape != (self.n,)
                    or not np.isfinite(self.pinhole_weight).all()
                    or np.any((self.pinhole_weight < 0) | (self.pinhole_weight > 1))):
                raise ValueError('Transition weights must be finite values in [0,1]')
        elif any(v is not None for v in (self.pinhole_weight, self.fisheye_support, self.pinhole_support)):
            raise ValueError('Transition data require the transition camera model')
        if self.model != 'pinhole':
            theta = self.max_angle[:, None] * np.linspace(0, 1, 256)
            coeff = self.distortion[:, :4 if self.model == 'OPENCV_FISHEYE' else 6]
            derivative = 1 + sum((2*j+3)*coeff[:, j, None]*theta**(2*j+2) for j in range(coeff.shape[1]))
            if self.model == TRANSITION_MODEL:
                a = self.pinhole_weight[:, None]
                derivative = (1-a)*derivative+a/np.cos(theta)**2
            if np.any(derivative <= 0):
                raise ValueError("Distortion folds within the requested angular support")
        return self

    def resized(self, wh):
        wh = tuple(map(int, wh))
        masks = {key: None if getattr(self, key) is None else cv2.resize(
            getattr(self, key).astype('uint8'), wh, interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
            for key in ('support', 'fisheye_support', 'pinhole_support')}
        return replace(self, wh=wh, K=resize_K(self.K, self.wh, wh), **masks).validate()

    def params(self, i):
        return np.r_[self.K[i, 0, 0], self.K[i, :2, 2], self.distortion[i]]

    def lens_key(self, i):
        return (self.model, self.wh, self.K[i].tobytes(), self.distortion[i].tobytes(), float(self.max_angle[i]),
                None if self.pinhole_weight is None else float(self.pinhole_weight[i]))

    def signature(self):
        h = hashlib.sha256(json.dumps([self.model, self.wh, self.fps]).encode())
        for array in (self.K, self.distortion, self.E, self.frames, self.max_angle, self.support,
                      self.pinhole_weight, self.fisheye_support, self.pinhole_support):
            if array is not None:
                h.update(np.ascontiguousarray(array).tobytes())
        if self.animation is not None:
            h.update(json.dumps(self.animation, sort_keys=True, allow_nan=False).encode())
        return h.hexdigest()

    def save(self, path):
        values = dict(model=self.model, image_size_wh=self.wh, intrinsics=self.K,
                      distortion=self.distortion, world_to_camera=self.E,
                      source_frame_numbers=self.frames, fps=self.fps, max_angle_rad=self.max_angle)
        if self.animation is not None:
            values['animation_json'] = json.dumps(self.animation, sort_keys=True, allow_nan=False)
            values['hfov_deg'] = np.asarray(self.animation['hfov_deg'])
            values['fisheye_strength'] = np.asarray(self.animation['fisheye_strength'])
        if self.support is not None:
            values['static_support'] = self.support
        if self.pinhole_weight is not None:
            values['pinhole_weight'] = self.pinhole_weight
            for key in ('fisheye_support', 'pinhole_support'):
                if getattr(self, key) is not None:
                    values[key] = getattr(self, key)
        np.savez_compressed(path, **values)

    @classmethod
    def load(cls, path):
        """Replay serialized calibration without resampling a random schedule."""
        with np.load(path, allow_pickle=False) as data:
            optional = {key: data[key].copy() for key in
                        ('pinhole_weight', 'fisheye_support', 'pinhole_support') if key in data}
            if 'static_support' in data:
                optional['support'] = data['static_support'].copy()
            if 'animation_json' in data:
                optional['animation'] = json.loads(str(data['animation_json']))
            return cls(str(data['model']), tuple(map(int, data['image_size_wh'])),
                       data['intrinsics'].copy(), data['distortion'].copy(), data['world_to_camera'].copy(),
                       data['source_frame_numbers'].copy(), float(data['fps']),
                       data['max_angle_rad'].copy(), **optional).validate()

    def project(self, rays, i):
        rays = np.asarray(rays, dtype=float)
        if self.model == 'FISHEYE624':
            return project_fisheye624(rays, self.params(i))
        if self.model == TRANSITION_MODEL:
            a, K, coeff = self.pinhole_weight[i], self.K[i], self.distortion[i]
            xy = rays[..., :2]/np.where(rays[..., 2:] > 0, rays[..., 2:], 1)
            radius = np.linalg.norm(xy, axis=-1)
            theta = np.arctan(radius)
            radial = theta*(1+sum(coeff[j]*theta**(2*j+2) for j in range(6)))
            scale = np.divide(radial, radius, out=np.ones_like(radius), where=radius > 1e-12)
            q = xy*((1-a)*scale+a)[..., None]
            p0, p1, s0, s1, s2, s3 = coeff[6:]*(1-a)
            r2 = np.sum(q*q, axis=-1)
            uv = q*(1+2*(q[..., 0]*p0+q[..., 1]*p1))[..., None]+r2[..., None]*[p0, p1]
            uv += np.stack([s0*r2+s1*r2*r2, s2*r2+s3*r2*r2], -1)
            uv = uv*K[(0, 1), (0, 1)]+K[:2, 2]
        elif self.model == 'OPENCV_FISHEYE':
            shape = rays.shape[:-1]
            uv = cv2.fisheye.projectPoints(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                                           self.K[i], self.distortion[i])[0].reshape(*shape, 2)
        else:
            xy = rays @ self.K[i].T
            uv = xy[..., :2] / np.where(rays[..., 2:] > 0, rays[..., 2:], 1)
        return np.where(rays[..., 2:] > 1e-9, uv, np.nan)

    def unproject(self, pixels, i):
        """Invert each pixel independently; unsupported lens regions become invalid."""
        K = self.K[i]
        xy = (np.asarray(pixels, float) - K[:2, 2]) / K[(0, 1), (0, 1)]
        valid = np.isfinite(xy).all(-1)
        blend = self.pinhole_weight[i] if self.model == TRANSITION_MODEL else 0.
        if self.model == 'pinhole' or blend == 1.:
            rays = np.concatenate([xy, np.ones((*xy.shape[:-1], 1))], -1)
        else:
            coeff = self.distortion[i]
            q = xy.copy()
            if self.model in ('FISHEYE624', TRANSITION_MODEL):
                p0, p1, s0, s1, s2, s3 = coeff[6:]*(1-blend)
                with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                    for _ in range(15):
                        x, y = q[..., 0], q[..., 1]
                        r2 = x*x+y*y; dot = x*p0+y*p1
                        a, b = s0+2*s1*r2, s2+2*s3*r2
                        rx = x*(1+2*dot)+r2*p0+s0*r2+s1*r2*r2-xy[..., 0]
                        ry = y*(1+2*dot)+r2*p1+s2*r2+s3*r2*r2-xy[..., 1]
                        j00, j01 = 1+2*dot+4*x*p0+2*x*a, 2*x*p1+2*y*p0+2*y*a
                        j10, j11 = 2*y*p0+2*x*p1+2*x*b, 1+2*dot+4*y*p1+2*y*b
                        det = j00*j11-j01*j10
                        good = np.isfinite(det) & (np.abs(det) > 1e-12)
                        valid &= good
                        det = np.where(good, det, 1)
                        q -= np.stack([(j11*rx-j01*ry)/det, (j00*ry-j10*rx)/det], -1)
                        q = np.where(valid[..., None], q, 0)
                radial = coeff[:6]
            else:
                radial = coeff
            radius = np.linalg.norm(q, axis=-1)
            # Monotonic radial model: bounded bisection is stable even outside support.
            low = np.zeros_like(radius); high = np.full_like(radius, self.max_angle[i])
            for _ in range(36):
                theta = (low+high)*.5
                mapped = theta*(1+sum(k*theta**(2*j+2) for j, k in enumerate(radial)))
                if self.model == TRANSITION_MODEL:
                    mapped = (1-blend)*mapped+blend*np.tan(theta)
                low = np.where(mapped < radius, theta, low)
                high = np.where(mapped >= radius, theta, high)
            theta = (low+high)*.5
            scale = np.divide(np.tan(theta), radius, out=np.ones_like(radius), where=radius > 1e-12)
            rays = np.concatenate([q*scale[..., None], np.ones((*q.shape[:-1], 1))], -1)
        return self._finish_unproject(pixels, rays, valid, i)

    def _finish_unproject(self, pixels, rays, valid, i):
        """Use identical residual/angle checks for NumPy and CUDA inversion."""
        error = np.linalg.norm(self.project(rays, i)-pixels, axis=-1)
        angle = np.arctan2(np.linalg.norm(rays[..., :2], axis=-1), rays[..., 2])
        valid &= np.isfinite(rays).all(-1) & np.isfinite(error) & (error < 1e-4) & (angle <= self.max_angle[i])
        return np.where(valid[..., None], rays, [0., 0., 1.]), valid

    def rays(self, i, scale=1):
        if self.ray_maps is not None:
            return self.ray_maps.rays(self, i, scale)
        return self._rays_numpy(i, scale)

    def _rays_numpy(self, i, scale=1):
        w, h = self.wh
        yy, xx = np.indices((h*scale, w*scale), dtype=float)
        pixels = np.stack([(xx+.5)/scale-.5, (yy+.5)/scale-.5], -1)
        rays, valid = self.unproject(pixels, i)
        return rays, self._apply_support(valid, i, scale)

    def _apply_support(self, valid, i, scale):
        if self.support is not None:
            valid &= np.repeat(np.repeat(self.support, scale, 0), scale, 1)
        if self.model == TRANSITION_MODEL:
            endpoint = (self.fisheye_support if self.pinhole_weight[i] == 0 else
                        self.pinhole_support if self.pinhole_weight[i] == 1 else None)
            if endpoint is not None:
                valid &= np.repeat(np.repeat(endpoint, scale, 0), scale, 1)
        return valid


def custom_camera(base, spec):
    allowed = {'name', 'base', 'image_size', 'model', 'K', 'hfov_deg', 'distortion',
               'distortion_scale', 'max_angle_deg', 'principal_point', 'crop', 'source_frame_numbers'}
    if set(spec)-allowed:
        raise ValueError(f"Unknown camera settings: {sorted(set(spec)-allowed)}")
    n = base.n
    if 'source_frame_numbers' in spec and not np.array_equal(spec['source_frame_numbers'], base.frames):
        raise ValueError('Explicit camera timeline differs from clip source_frame_numbers')
    if 'K' in spec and 'hfov_deg' in spec:
        raise ValueError('Specify K or hfov_deg, not both')
    if 'distortion' in spec and 'distortion_scale' in spec:
        raise ValueError('Specify distortion or distortion_scale, not both')
    wh = tuple(spec.get('image_size', base.wh))
    model = spec.get('model', base.model)
    if model not in MODELS or model == TRANSITION_MODEL:
        raise ValueError(f'Unsupported model: {model}')
    K = resize_K(base.K, base.wh, wh)
    D = base.distortion.copy() if model == base.model else np.zeros((n, MODELS[model]))
    if 'distortion' in spec:
        D = series(spec['distortion'], n, (MODELS[model],))
    if 'distortion_scale' in spec:
        D *= series(spec['distortion_scale'], n)[:, None]
    angle = series(spec.get('max_angle_deg', np.rad2deg(base.max_angle)), n)*np.pi/180
    if 'K' in spec:
        K = series(spec['K'], n, (3, 3))
    if 'hfov_deg' in spec:
        fov = series(spec['hfov_deg'], n)
        if np.any((fov <= 0) | (fov >= 179)):
            raise ValueError('hfov_deg must be between 0 and 179')
        theta = np.deg2rad(fov*.5)
        if model == 'pinhole':
            span = 2*np.tan(theta)
        else:
            unit = replace(base, model=model, wh=wh, K=np.repeat(np.eye(3)[None], n, 0), distortion=D)
            span = np.array([np.diff(unit.project(np.array([[-np.tan(t), 0, 1],
                                                           [np.tan(t), 0, 1]]), i)[:, 0])[0]
                             for i, t in enumerate(theta)])
        K = np.repeat(np.eye(3)[None], n, 0)
        K[:, 0, 0] = K[:, 1, 1] = wh[0]/span
        K[:, :2, 2] = (np.asarray(wh)-1)*.5
    if 'principal_point' in spec:
        K[:, :2, 2] = series(spec['principal_point'], n, (2,))
    if 'crop' in spec:
        crops = series(spec['crop'], n, (4,))
        if np.any(crops[:, 2:] <= 0):
            raise ValueError('Crop width/height must be positive')
        for i, (x, y, w, h) in enumerate(crops):
            K[i, :2, 2] -= [x, y]
            K[i] = resize_K(K[i], (w, h), wh)
    return CameraSequence(model, wh, K, D, base.E.copy(), base.frames.copy(), base.fps, angle).validate()


def transition_camera(start, end, wh):
    """Linearly change the calibrated fisheye lens into pinhole, or the reverse.

    Blend radial projection theta*P(theta) -> tan(theta), fade tangential/prism
    distortion to zero, and interpolate focal lengths/principal points. Merely
    zeroing fisheye coefficients would produce equidistant, not pinhole, rays.
    """
    if {start.model, end.model} != {'FISHEYE624', 'pinhole'}:
        raise ValueError('Transitions require a FISHEYE624 and a pinhole camera')
    if (start.n < 2 or not np.array_equal(start.frames, end.frames)
            or not np.isclose(start.fps, end.fps) or not np.allclose(start.E, end.E, atol=1e-6)):
        raise ValueError('Transition endpoints need matching timelines and recorded poses, with at least two frames')
    start, end = start.resized(wh), end.resized(wh)
    forward = start.model == 'FISHEYE624'
    fish, pin = (start, end) if forward else (end, start)
    weight = np.linspace(0., 1., start.n)
    if not forward:
        weight = weight[::-1].copy()
    a = weight[:, None, None]
    K = (1-a)*fish.K+a*pin.K
    angle = (1-weight)*fish.max_angle+weight*pin.max_angle
    return CameraSequence(TRANSITION_MODEL, tuple(wh), K, fish.distortion.copy(), start.E.copy(),
        start.frames.copy(), start.fps, angle, pinhole_weight=weight,
        fisheye_support=fish.support, pinhole_support=pin.support).validate()
