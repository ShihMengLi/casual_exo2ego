"""Torch implementation of the periodic lattice in EgoX/lattice_representation/lattice.frag."""
import math

import torch
from torch.nn.functional import normalize


def _smoothstep(low, high, value):
    t = ((value - low) / (high - low)).clamp(0, 1)
    return t.square() * (3 - 2 * t)


def _pixel_width(values):
    """GLSL fwidth uses the two horizontal and vertical neighbors in each 2x2 quad."""
    height, width = values.shape[:2]
    x = (torch.arange(width, device=values.device) ^ 1).clamp_max(width - 1)
    y = (torch.arange(height, device=values.device) ^ 1).clamp_max(height - 1)
    return (values[:, x] - values).abs() + (values[y] - values).abs()


def _sky(direction, style):
    x, y, z = direction.unbind(-1)
    longitude = torch.atan2(x, z)
    latitude = torch.asin((-y).clamp(-1, 1))
    hue = longitude / (2 * math.pi) + 0.48
    hsv_offsets = direction.new_tensor([0, 2/3, 1/3])
    ramp = ((hue[..., None] + hsv_offsets).remainder(1) * 6 - 3).abs()
    saturation = 0.52 + 0.22 * latitude.cos()
    brightness = 0.84 + 0.12 * latitude.sin()
    base = brightness[..., None] * torch.lerp(torch.ones_like(ramp), (ramp - 1).clamp(0, 1),
                                               saturation[..., None])
    angles = torch.stack((longitude * (style['sphere_warps'] / (2 * math.pi)),
                          latitude / math.radians(style['sphere_weft_deg'])), dim=-1)
    distance = ((angles + 0.5).remainder(1) - 0.5).abs()
    width = _pixel_width(angles).clamp_min(0.0001)
    grid = 1 - _smoothstep(0.35 * width, 1.15 * width, distance)
    great_circles = direction.clamp(-1, 1).asin()
    pixels = great_circles.abs() / _pixel_width(great_circles).clamp_min(0.00001)
    half_width = 0.75 * style['sphere_major_width']
    major = 1 - _smoothstep(half_width - 0.4, half_width + 0.4, pixels)
    guides = torch.maximum(grid.amax(-1), major.amax(-1))
    return base + (0.94 - base) * (0.30 * guides[..., None])


class LatticeRenderer:
    def __init__(self, rays, style, device):
        self.rays = torch.as_tensor(rays, dtype=torch.float32, device=device)
        self.style = style
        self.edge_color = self.rays.new_tensor(style['edge_color']) / 255
        self.joint_color = self.rays.new_tensor(style['joint_color']) / 255
        self.light = normalize(self.rays.new_tensor([-0.4, -0.7, -0.6]), dim=0)

    def _scene(self, points):
        spacing = self.style['spacing']
        q = points.remainder(spacing) - 0.5 * spacing
        x, y, z = q.square().unbind(-1)
        sphere = (x + y + z).sqrt() - self.style['node_radius']
        rod = torch.minimum(x + y, torch.minimum(x + z, y + z)).sqrt() - self.style['rod_radius']
        return torch.minimum(sphere, rod), sphere < rod

    def _trace(self, origin, directions):
        """Record the first hit per ray, dropping completed rays in groups of eight steps."""
        distance = directions.new_full((len(directions),), float('inf'))
        indices = torch.arange(len(directions), device=directions.device)
        travel = directions.new_full((len(directions),), 0.04)
        far = self.style['far']
        for _batch in range(384 // 8):
            for _step in range(8):
                step, _ = self._scene(origin + directions * travel[:, None])
                hit = (step < 0.0003) & (travel <= far)
                advance = (travel <= far) & ~hit
                travel = torch.where(advance, travel + (step * 0.92).clamp_min(0.00012), travel)
            distance[indices[hit]] = travel[hit]
            remaining = (travel <= far) & ~hit
            indices = indices[remaining]
            if not indices.numel():
                break
            travel, directions = travel[remaining], directions[remaining]
        return distance

    @torch.inference_mode()
    def render(self, pose):
        pose = torch.as_tensor(pose, dtype=self.rays.dtype, device=self.rays.device)
        # Explicit products preserve FP32 when reconstruction enables TF32 for matmul.
        x, y, z = self.rays.unbind(-1)
        direction = normalize(x[..., None] * pose[:3, 0] + y[..., None] * pose[:3, 1]
                              + z[..., None] * pose[:3, 2], dim=-1)
        sky = _sky(direction, self.style)
        rays = direction.reshape(-1, 3)
        distances = self._trace(pose[:3, 3], rays)
        hit = distances.isfinite()
        t, rays = distances[hit], rays[hit]
        points = pose[:3, 3] + t[:, None] * rays
        _, joint = self._scene(points)
        offsets = torch.eye(3, device=points.device, dtype=points.dtype) * 0.0006
        normal = normalize(torch.stack([self._scene(points + e)[0] - self._scene(points - e)[0]
                                        for e in offsets], dim=-1), dim=-1)
        cosine = (normal * self.light).sum(-1)
        lighting = cosine.clamp_min(0)
        diffuse = torch.where(joint, 0.42 + 0.58 * lighting, 0.72 + 0.28 * lighting)
        color = torch.where(joint[:, None], self.joint_color, self.edge_color)
        reflection = 2 * cosine[:, None] * normal - self.light
        specular = (reflection * -rays).sum(-1).clamp_min(0).pow(24) * 0.16
        surface = color * diffuse[:, None] + specular[:, None]
        far = self.style['far']
        fog = 0.88 * _smoothstep(0.55 * far, far, t)
        image = sky.reshape(-1, 3)
        image[hit] = torch.lerp(surface, image[hit], fog[:, None])
        return image.reshape_as(sky).clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()
