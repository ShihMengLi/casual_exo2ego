"""Diffuse image-based lighting from a DiffusionLight environment map."""

from pathlib import Path

import numpy as np


def sh_basis(directions):
    """Nine orthonormal real SH polynomials, ordered by degree 0, 1, 2."""
    directions = np.asarray(directions, dtype=np.float64)
    x, y, z = np.moveaxis(directions, -1, 0)
    return np.stack([
        np.full_like(x, 0.28209479177387814),
        0.4886025119029199 * y, 0.4886025119029199 * z, 0.4886025119029199 * x,
        1.0925484305920792 * x * y, 1.0925484305920792 * y * z,
        0.31539156525252005 * (3 * z * z - 1),
        1.0925484305920792 * x * z, 0.5462742152960396 * (x * x - y * y),
    ], axis=-1)


def environment_directions(height, width):
    """Directions in the source image's OpenCV camera coordinates.

    Match DiffusionLight/ball2envmap.py's endpoint-sampled angular grid and
    mirrored ball lookup exactly. Its probe +X samples the ball center, +Y
    samples the left, and +Z samples the top. Thus probe (x,y,z) maps to
    OpenCV (-y,-z,-x). This is a texture convention, not a camera rotation.
    """
    longitude = np.linspace(0, 2 * np.pi, width)
    latitude = np.linspace(0, np.pi, height)
    theta, phi = np.meshgrid(longitude, latitude)
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.stack((-y, -z, -x), axis=-1), phi


def environment_to_lighting(environment, source_rotation):
    """Project HDR radiance onto world-space diffuse SH coefficients.

    Convolution by max(n dot l, 0) has band factors pi, 2pi/3, pi/4.
    Divide by pi for Lambertian reflectance, and by mean luminance to remove
    the unknown absolute exposure of the single-image estimate.
    """
    environment = np.asarray(environment, dtype=np.float64)
    rotation = np.asarray(source_rotation, dtype=np.float64)
    if environment.ndim != 3 or environment.shape[2] != 3 or min(environment.shape[:2]) < 2:
        raise ValueError("Expected RGB environment [H,W,3], at least 2x2.")
    if not np.isfinite(environment).all() or environment.min() < 0:
        raise ValueError("HDR radiance must be finite and nonnegative.")
    if rotation.shape != (3, 3) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4):
        raise ValueError("Expected a world-to-camera rotation matrix.")
    directions, phi = environment_directions(*environment.shape[:2])
    weights = np.sin(phi)
    # The panorama repeats the longitude seam; count each endpoint by half.
    weights[:, [0, -1]] *= 0.5
    weights *= 4 * np.pi / weights.sum()
    mean_rgb = (environment * weights[..., None]).sum((0, 1)) / (4 * np.pi)
    mean_luminance = float(mean_rgb @ [0.2126, 0.7152, 0.0722])
    if not np.isfinite(mean_luminance) or mean_luminance < 1e-8:
        raise ValueError("Estimated environment is black or has invalid exposure.")
    world_directions = directions @ rotation
    basis = sh_basis(world_directions)
    radiance_sh = np.einsum("hwc,hwk,hw->kc", environment, basis, weights)
    kernel_over_pi = np.array([1, 2/3, 2/3, 2/3, 1/4, 1/4, 1/4, 1/4, 1/4])
    diffuse_sh = radiance_sh * kernel_over_pi[:, None] / mean_luminance
    return {
        "schema": "diffusionlight_diffuse_sh_v1",
        "diffuse_sh_world": diffuse_sh.astype(np.float32),
        "radiance_sh_world": radiance_sh.astype(np.float32),
        "source_camera_rotation": rotation.astype(np.float32),
        "environment_mean_rgb": mean_rgb.astype(np.float32),
        "environment_mean_luminance": mean_luminance,
    }


class EnvironmentLighting:
    def __init__(self, path, *, device, exposure=0.0, contrast=1.0, expected_clip=None):
        import torch
        self.path = Path(path).resolve()
        self.exposure = float(exposure)
        if not np.isfinite(self.exposure):
            raise ValueError("Light exposure must be finite.")
        self.contrast = float(contrast)
        if not np.isfinite(self.contrast) or self.contrast < 0:
            raise ValueError("Light contrast must be finite and nonnegative.")
        with np.load(self.path, allow_pickle=False) as data:
            if str(data["schema"]) != "diffusionlight_diffuse_sh_v1":
                raise ValueError("Unsupported lighting format.")
            if expected_clip is not None and str(data["clip_tag"]) != expected_clip:
                raise ValueError("Lighting and mesh must share the same clip's world coordinate system.")
            coefficients = data["diffuse_sh_world"]
        if coefficients.shape != (9, 3) or not np.isfinite(coefficients).all():
            raise ValueError("Expected finite world-space lighting coefficients [9,3].")
        self.coefficients = torch.as_tensor(coefficients, dtype=torch.float32, device=device)

    def shade_vertices(self, normals_camera, camera_rotation, albedo_srgb):
        """Return linear RGB Lambertian radiance for the posed mesh vertices."""
        import torch
        rotation = torch.as_tensor(camera_rotation, dtype=torch.float32, device=normals_camera.device)
        normals = normals_camera @ rotation
        normals = torch.nn.functional.normalize(normals, dim=-1)
        x, y, z = normals.unbind(-1)
        basis = torch.stack([
            torch.full_like(x, 0.28209479177387814),
            0.4886025119029199*y, 0.4886025119029199*z, 0.4886025119029199*x,
            1.0925484305920792*x*y, 1.0925484305920792*y*z,
            0.31539156525252005*(3*z*z-1), 1.0925484305920792*x*z,
            0.5462742152960396*(x*x-y*y),
        ], dim=-1)
        illumination = (basis @ self.coefficients).clamp_min(0)
        if self.contrast != 1:
            # Contrast the diffuse luminance around the environment's mean.
            # Scale RGB together to preserve chromaticity and avoid colored
            # bands from independently clipping amplified SH channels.
            luma_weights = illumination.new_tensor([0.2126, 0.7152, 0.0722])
            luminance = illumination @ luma_weights
            mean_luminance = (0.28209479177387814 * self.coefficients[0] @ luma_weights).clamp_min(1e-8)
            ratio = (luminance / mean_luminance).clamp_min(1e-8)
            illumination = illumination * ratio.pow(self.contrast - 1)[:, None]
        illumination = illumination * (2 ** self.exposure)
        linear_albedo = torch.where(albedo_srgb <= 0.04045, albedo_srgb / 12.92,
                                    ((albedo_srgb + 0.055) / 1.055) ** 2.4)
        return illumination * linear_albedo


def linear_to_srgb(rgb):
    import torch
    rgb = rgb.clamp_min(0)
    return torch.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb.pow(1 / 2.4) - 0.055)
