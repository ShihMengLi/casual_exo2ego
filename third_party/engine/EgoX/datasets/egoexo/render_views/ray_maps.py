"""Double-precision PyTorch lens inversion and a bounded, per-clip ray cache."""

from collections import OrderedDict
import hashlib

import numpy as np

from .camera import TRANSITION_MODEL


def unproject_torch(camera, pixels, i, device):
    """Run the expensive iterative inverse on the selected PyTorch device.

    Preserve the NumPy solver's iteration counts and float64 precision. The
    inexpensive final residual check uses the same CPU projection equations
    as the reference implementation, including OpenCV's fisheye projection.
    """
    import torch

    with torch.inference_mode():
        K = camera.K[i]
        pixel_tensor = torch.as_tensor(pixels, dtype=torch.float64, device=device)
        center = torch.as_tensor(K[:2, 2].copy(), dtype=torch.float64, device=device)
        focal = torch.as_tensor(K[(0, 1), (0, 1)], dtype=torch.float64, device=device)
        xy = (pixel_tensor-center)/focal
        valid = torch.isfinite(xy).all(-1)
        blend = float(camera.pinhole_weight[i]) if camera.model == TRANSITION_MODEL else 0.
        if camera.model == 'pinhole' or blend == 1.:
            q = xy
        else:
            coeff = camera.distortion[i]
            q = xy.clone()
            if camera.model in ('FISHEYE624', TRANSITION_MODEL):
                p0, p1, s0, s1, s2, s3 = map(float, coeff[6:]*(1-blend))
                for _ in range(15):
                    x, y = q[..., 0], q[..., 1]
                    r2 = x*x+y*y; dot = x*p0+y*p1
                    a, b = s0+2*s1*r2, s2+2*s3*r2
                    rx = x*(1+2*dot)+r2*p0+s0*r2+s1*r2*r2-xy[..., 0]
                    ry = y*(1+2*dot)+r2*p1+s2*r2+s3*r2*r2-xy[..., 1]
                    j00, j01 = 1+2*dot+4*x*p0+2*x*a, 2*x*p1+2*y*p0+2*y*a
                    j10, j11 = 2*y*p0+2*x*p1+2*x*b, 1+2*dot+4*y*p1+2*y*b
                    det = j00*j11-j01*j10
                    good = torch.isfinite(det) & (det.abs() > 1e-12)
                    valid &= good
                    det = torch.where(good, det, 1.)
                    q -= torch.stack([(j11*rx-j01*ry)/det, (j00*ry-j10*rx)/det], -1)
                    q = torch.where(valid[..., None], q, 0.)
                radial = coeff[:6]
            else:
                radial = coeff
            radius = torch.linalg.vector_norm(q, dim=-1)
            low = torch.zeros_like(radius)
            high = torch.full_like(radius, float(camera.max_angle[i]))
            for _ in range(36):
                theta = (low+high)*.5
                mapped = theta*(1+sum(float(k)*theta**(2*j+2) for j, k in enumerate(radial)))
                if camera.model == TRANSITION_MODEL:
                    mapped = (1-blend)*mapped+blend*torch.tan(theta)
                low = torch.where(mapped < radius, theta, low)
                high = torch.where(mapped >= radius, theta, high)
            theta = (low+high)*.5
            scale = torch.where(radius > 1e-12, torch.tan(theta)/radius, 1.)
            q = q*scale[..., None]
        rays = torch.cat([q, torch.ones_like(q[..., :1])], -1).cpu().numpy()
        valid = valid.cpu().numpy()
    return camera._finish_unproject(pixels, rays, valid, i)


class RayMapCache:
    """Share lens rays across outputs and reverse animations, independent of pose.

    Host-memory storage is bounded to 1 GiB by default (enough for 56 float64
    640-square maps). Return copies because renderers may normalize rays in place.
    No ray tables are saved to disk or held on the GPU between calls.
    """
    def __init__(self, device, backend='auto', max_bytes=1024**3):
        if backend not in ('auto', 'cpu', 'cuda') or max_bytes < 0:
            raise ValueError('Invalid camera-ray backend or cache size')
        self.device, self.requested_backend = str(device), backend
        self.max_bytes = max_bytes
        self.backend = None
        self.entries = OrderedDict()
        self.nbytes = self.hits = self.misses = 0

    def _resolve_backend(self):
        if self.backend is None:
            self.backend = 'cpu'
            if self.requested_backend != 'cpu':
                if self.device.startswith('cuda'):
                    import torch
                    if torch.cuda.is_available():
                        self.backend = 'cuda'
                if self.requested_backend == 'cuda' and self.backend != 'cuda':
                    self.backend = None
                    raise RuntimeError('CUDA camera rays require an available CUDA --device')
        return self.backend

    def rays(self, camera, i, scale=1):
        mask_hash = hashlib.sha256()
        for mask in (camera.support, camera.fisheye_support, camera.pinhole_support):
            mask_hash.update(b'none' if mask is None else b'mask'+np.ascontiguousarray(mask).tobytes())
        key = (camera.lens_key(i), scale, mask_hash.digest())
        cached = self.entries.get(key)
        if cached is not None:
            self.hits += 1
            self.entries.move_to_end(key)
            return tuple(a.copy() for a in cached)
        self.misses += 1
        if self._resolve_backend() == 'cuda':
            w, h = camera.wh
            yy, xx = np.indices((h*scale, w*scale), dtype=float)
            pixels = np.stack([(xx+.5)/scale-.5, (yy+.5)/scale-.5], -1)
            rays, valid = unproject_torch(camera, pixels, i, self.device)
            result = rays, camera._apply_support(valid, i, scale)
        else:
            result = camera._rays_numpy(i, scale)
        size = sum(a.nbytes for a in result)
        if size <= self.max_bytes:
            while self.nbytes+size > self.max_bytes:
                _, evicted = self.entries.popitem(last=False)
                self.nbytes -= sum(a.nbytes for a in evicted)
            self.entries[key] = result
            self.nbytes += size
            return tuple(a.copy() for a in result)
        return result
