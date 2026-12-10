"""Rendering backends; inference models are never invoked by this module."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import subprocess
import tempfile

import cv2
import numpy as np

from .data import remap_grid, rgb_frames, validate_video, supported_rays, transition_support_source
from .camera import TRANSITION_MODEL


REPO = Path(__file__).resolve().parents[4]
BODY_STYLE = dict(style='quad-wireframe', wire_color=(30, 30, 30), wire_width=.5,
                  antialias_scale=1, smooth_sigma_px=.5, near=.03, no_hands=True)
LATTICE_STYLE = dict(spacing=1., rod_radius=.012, node_radius=.06, edge_color=(107, 111, 123),
                     joint_color=(203, 76, 57), sphere_warps=72, sphere_weft_deg=5.,
                     sphere_major_width=6., far=3., supersample=1, smooth_sigma_px=.5)
PROJECTION_STYLE = dict(point_radius_source_px=1.5, dist_thresh_px=5., min_large_neighbors=3,
                        no_neighbor_filter=False, ego_exclude_radius_448_px=10.)
DEFAULT_BACKGROUNDS = {
    'rgb': (0, 0, 0),
    'body4d': (255, 255, 255),
    'smplh': (255, 255, 255),
    'lattice': (0, 0, 0),
    'projection': (255, 0, 255),
}


def body_style(args, kind):
    style = dict(BODY_STYLE)
    if kind in ('smplh', 'body4d') and getattr(args, kind + '_hands', False):
        style['no_hands'] = False
    return style


def background_color(args, kind):
    """Per-output override > global override > the output's default RGB color."""
    specific = getattr(args, f'{kind}_background_color', None)
    if specific is not None:
        return tuple(specific)
    requested = getattr(args, 'background_color', None)
    if requested is not None:
        return tuple(requested)
    return DEFAULT_BACKGROUNDS[kind]


def smooth_render(frame, support, background, sigma):
    """Lightly smooth the composited image, keeping unsupported pixels exact."""
    frame[~support] = background
    frame = cv2.GaussianBlur(frame, (3, 3), sigmaX=sigma, sigmaY=sigma,
                             borderType=cv2.BORDER_REPLICATE)
    frame[~support] = background
    return frame


@contextmanager
def video_writer(path, camera, ffmpeg):
    w, h = camera.wh
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen([str(ffmpeg), '-hide_banner', '-loglevel', 'error', '-y',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', str(camera.fps),
            '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-crf', '18', '-preset', 'fast',
            '-pix_fmt', 'yuv420p', '-threads', '2', '-movflags', '+faststart', str(path)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
        try:
            def write(frame):
                if frame.shape != (h, w, 3) or frame.dtype != np.uint8:
                    raise ValueError('Video frame does not match target canvas')
                proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            yield write
            proc.stdin.close()
            if proc.wait():
                errors.seek(0)
                raise RuntimeError(errors.read().decode(errors='replace'))
        finally:
            if not proc.stdin.closed:
                proc.stdin.close()
            if proc.poll() is None:
                proc.kill(); proc.wait()
    validate_video(path, camera)


class Resources:
    """Keep shared body assets resident across outputs and clips, loaded lazily."""
    def __init__(self, device, *, smplh_hands=False, body4d_hands=False):
        self.device = device
        self.smplh_hands = smplh_hands
        self.body4d_hands = body4d_hands
        self.smplh = self.body4d = None

    def body_args(self, kind='body4d'):
        return SimpleNamespace(**body_style(self, kind), device=self.device,
            body_model_root=REPO/'sam_body4d/body_models',
            segmentation=REPO/'sam_body4d/body_models/smplx_vert_segmentation.json')

    def body4d_assets(self):
        if self.body4d is None:
            from EgoX.datasets.egoexo.body4d.render import build_display_assets
            self.body4d = build_display_assets(self.body_args())[1]
        return self.body4d

    def smplh_assets(self):
        if self.smplh is None:
            from EgoX.datasets.egoexo.smplx_rendering.body import BodyAssets
            args = self.body_args('smplh')
            args.smplh_model = REPO/'smplfitter/body_models/smplh16/male/model.npz'
            args.smplx_reference = REPO/'sam_body4d/body_models/smplx/SMPLX_NEUTRAL.npz'
            args.segmentation = REPO/'sam_body4d/body_models/smpl_vert_segmentation.json'
            args.color_segmentation = REPO/'sam_body4d/body_models/smplx_vert_segmentation.json'
            args.color_transfer = REPO/'sam_body4d/body_models/model_transfer/smplx2smplh_deftrafo_setup.pkl'
            self.smplh = BodyAssets(args)
        return self.smplh


def render_rgb(clip, target, folder, args, resources, exo):
    source = clip.camera(clip.ego, 'fisheye')
    path = clip.prepared/clip.ego/'fisheye/video.mp4'
    clip.add(path)
    previous = None
    video = folder/'rgb.mp4'
    with video_writer(video, target, args.ffmpeg) as write:
        for i, frame in enumerate(rgb_frames(path, source)):
            key = source.lens_key(i), target.lens_key(i)
            if key != previous:
                mx, my, valid = remap_grid(source, target, i)
                previous = key
            rgb = cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            rgb[~valid] = background_color(args, 'rgb')
            write(rgb)
    return dict(video=video)


def render_lattice(clip, target, folder, args, resources, exo):
    from EgoX.lattice_representation.render_lattice import Renderer
    style = SimpleNamespace(**LATTICE_STYLE, egl_device_index=int(resources.device.split(':')[-1])
                            if resources.device.startswith('cuda:') else 0)
    renderer = Renderer(target.wh, style)
    support_source = transition_support_source(clip, target)
    poses = target.E[0][None] @ np.linalg.inv(target.E)
    previous = None
    video = folder/'lattice.mp4'
    try:
        with video_writer(video, target, args.ffmpeg) as write:
            for i in range(target.n):
                key = target.lens_key(i)
                if key != previous:
                    rays, support = supported_rays(target, i, support_source)
                    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
                    rgba = np.concatenate([rays, support[..., None]], -1).astype('f4')
                    renderer.set_rays(rgba)
                    previous = key
                frame = smooth_render(renderer.render(poses[i]), support,
                                      background_color(args, 'lattice'), style.smooth_sigma_px)
                write(frame)
    finally:
        renderer.release()
    return dict(video=video)


def body_camera_renderer(target, i, args, valid, rays=None, support_source=None):
    """Use the shared body rasterizer with the requested frame's lens rays."""
    from EgoX.datasets.egoexo.smplx_rendering.cameras import CameraRenderer
    model = target.model
    intermediate = False
    if model == TRANSITION_MODEL:
        weight = target.pinhole_weight[i]
        model = 'FISHEYE624' if weight == 0 else 'pinhole'
        intermediate = 0 < weight < 1
    distortion = None
    if model == 'FISHEYE624':
        distortion = dict(projection_params=target.params(i))
    elif model == 'OPENCV_FISHEYE':
        distortion = dict(distortion_coeffs=target.distortion[i])
    camera = dict(model=model, image_hw=target.wh[::-1], Ks=target.K[i:i+1],
                  mask=valid, distortion=distortion)
    renderer = CameraRenderer(camera, args)
    if intermediate:
        # Cover the transition's rays with a pinhole raster, as in the existing
        # fisheye body renderer, then sample it at the actual target pixels.
        if rays is not None and args.antialias_scale == 1:
            supported = valid
        else:
            rays, supported = supported_rays(target, i, support_source, args.antialias_scale)
        yy, xx = np.nonzero(supported)
        if not len(xx):
            raise ValueError('Transition lens has no supported pixels')
        xy = rays[yy, xx, :2]
        lo, hi = xy.min(0), xy.max(0)
        wh = np.asarray(target.wh)*args.antialias_scale
        focal = np.min((wh-5)/(hi-lo))
        center = (wh-1)/2-focal*(lo+hi)/2
        renderer.K = np.array([[focal, 0, center[0]], [0, focal, center[1]], [0, 0, 1.]])
        uv = xy*focal+center
        mx, my = np.full((2, *wh[::-1]), -1, dtype='f4')
        mx[yy, xx], my[yy, xx] = uv[:, 0], uv[:, 1]
        renderer.mapping = mx, my
    return renderer


def render_body(clip, target, folder, args, resources, exo, kind):
    support_source = transition_support_source(clip, target)
    if kind == 'body4d':
        from EgoX.datasets.egoexo.body4d.human import load_human
        path, _ = clip.body4d_paths(exo)
        clip.add(*clip.body4d_inputs(exo))
        human = load_human(path, resources.body_args().body_model_root, device=args.device)
        if not np.array_equal(human['source_frame_numbers'], target.frames):
            raise ValueError('Body4D timeline mismatch')
        E = clip.body4d_transforms(exo, human)
        observed = human['observed']
        assets = resources.body4d_assets()
        vertices = human['vertices']
    else:
        from EgoX.datasets.egoexo.smplx_rendering.body import load_human
        path = clip.smplh_path(); clip.add(path)
        human = load_human(path, target.frames)
        observed = human['render_valid']
        body = resources.smplh_assets()
        assets = body.by_view['ego']; E = target.E
        # Invalid rows can contain NaNs; only reconstruct the valid rows.
        vertices = np.zeros((target.n, 6890, 3), dtype='f4')
        ids = np.flatnonzero(observed)
        for start in range(0, len(ids), 8):
            batch = ids[start:start+8]
            vertices[batch] = body.reconstruct(human, batch)
    previous = None
    video = folder/f'{kind}.mp4'
    with video_writer(video, target, args.ffmpeg) as write:
        for i in range(target.n):
            key = target.lens_key(i)
            if key != previous:
                rays, valid = supported_rays(target, i, support_source)
                if not valid.any():
                    raise ValueError('Target lens has no supported pixels')
                renderer = body_camera_renderer(target, i, resources.body_args(kind), valid, rays=rays,
                                                support_source=support_source)
                previous = key
            frame = np.full((*target.wh[::-1], 3), background_color(args, kind), np.uint8)
            if observed[i]:
                rgb, cover = renderer.render(vertices[i], E[i], assets)
                alpha = cover[..., None].clip(0, 1)
                frame = np.clip(frame*(1-alpha)+rgb*alpha, 0, 255).astype('uint8')
                frame = smooth_render(frame, valid, background_color(args, kind), BODY_STYLE['smooth_sigma_px'])
            write(frame)
    transforms = folder/f'{kind}_transforms.npz'
    np.savez_compressed(transforms, geometry_to_camera=E, source_frame_numbers=target.frames,
                        coordinate_system=('independent_body4d_model' if kind == 'body4d' else 'world_meters'))
    return dict(video=video, transforms=transforms)


def source_rgb(clip, exo, depth_camera):
    """Use the existing rectified RGB when available; otherwise sample source fisheye rays."""
    rectified = clip.prepared/exo/'pinhole_crop/video.mp4'
    if rectified.is_file():
        camera = clip.camera(exo, 'pinhole_crop'); clip.add(rectified)
        for frame in rgb_frames(rectified, camera):
            yield cv2.resize(frame, depth_camera.wh, interpolation=cv2.INTER_LINEAR)
    else:
        camera = clip.camera(exo, 'fisheye')
        path = clip.prepared/exo/'fisheye/video.mp4'; clip.add(path)
        previous = None
        for i, frame in enumerate(rgb_frames(path, camera)):
            key = camera.lens_key(i), depth_camera.lens_key(i)
            if key != previous:
                mx, my, valid = remap_grid(camera, depth_camera, i); previous = key
            rgb = cv2.remap(frame, mx, my, cv2.INTER_LINEAR)
            rgb[~valid] = 0
            yield rgb


def project_frame(depth, colors, source, target, i, args, support_source=None):
    import torch
    from EgoX.datasets.egohtr.ego_projection import render_projection as shared
    from pytorch3d.structures import Pointclouds
    from pytorch3d.renderer.points import rasterize_points
    from pytorch3d.renderer import AlphaCompositor

    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float32, device=args.device)
    depth = tensor(depth)
    Ks, E, c2w, K = tensor(source.K[i]), tensor(target.E[i]), tensor(np.linalg.inv(source.E[i])), tensor(target.K[i])
    world, valid_depth = shared.depthmap_to_absolute_camera_coordinates(depth, Ks, c2w)
    radius_m = shared.source_pixel_radius_m(depth, Ks, PROJECTION_STYLE['point_radius_source_px'])
    if target.model == 'pinhole':
        uv, z, valid = shared.project_pinhole(world, E, K, target.wh[::-1])
        radii = shared.world_radius_pixels(z, K, radius_m)
    else:
        camera_points = world @ E[:3, :3].T+E[:3, 3]
        if target.model in ('FISHEYE624', TRANSITION_MODEL):
            params = tensor(target.params(i))
            extra = (dict(pinhole_weight=float(target.pinhole_weight[i]), focal_xy=torch.stack([K[0, 0], K[1, 1]]))
                     if target.model == TRANSITION_MODEL else {})
            uv, scale = shared.fisheye_pixels_and_scale(camera_points, params, **extra)
        else:
            # OpenCV's 4 radial terms are the first four FISHEYE624 radial terms.
            params = tensor(np.r_[1., 0., 0., target.distortion[i], np.zeros(8)])
            uv, scale = shared.fisheye_pixels_and_scale(camera_points, params)
            uv = uv*torch.stack([K[0, 0], K[1, 1]])+K[:2, 2]
            scale *= torch.sqrt(K[0, 0]*K[1, 1])
        z = camera_points[..., 2]
        angle = torch.atan2(torch.linalg.vector_norm(camera_points[..., :2], dim=-1), z)
        valid = torch.isfinite(uv).all(-1) & (z > 1e-8) & (angle <= target.max_angle[i])
        radii = scale*radius_m
    _, support = supported_rays(target, i, support_source)
    valid &= valid_depth & torch.isfinite(depth) & (depth > 0)
    valid &= torch.as_tensor(source.support, device=args.device)
    valid &= shared.valid_projected_centers(uv, torch.as_tensor(support, device=args.device))
    valid &= torch.isfinite(radii) & (radii > 0)
    keep = shared.neighbor_mask(uv, valid, PROJECTION_STYLE['dist_thresh_px'],
                                PROJECTION_STYLE['min_large_neighbors'], radii_px=radii)
    reference_hw = np.asarray(source.wh[::-1])*448/max(source.wh)
    keep &= ~shared.ego_camera_exclusion_mask(depth.shape, Ks, c2w, E,
            PROJECTION_STYLE['ego_exclude_radius_448_px'], reference_hw=reference_hw)
    h, w = target.wh[::-1]
    background = background_color(args, 'projection')
    image = np.full((h, w, 3), background, 'uint8'); coverage = np.zeros((h, w), bool)
    if keep.any():
        scale = 2./min(h, w)
        xy = (tensor([w/2, h/2])-(uv[keep]+.5))*scale
        cloud = Pointclouds(points=[torch.cat([xy, z[keep][:, None]], -1)],
                            features=[tensor(colors)[keep]/255.])
        radius = (radii[keep]*scale)[None]
        # Enough capacity for all points avoids silent coarse-bin overflow.
        idx, _, distance = rasterize_points(cloud, image_size=(h, w), radius=radius,
                    points_per_pixel=20, max_points_per_bin=int(keep.sum()))
        idx = idx.long()
        r2 = radius[0][idx.clamp_min(0)].square()
        weights = torch.where(idx >= 0, (1-distance/r2).clamp(0, 1), 0)
        rgb = AlphaCompositor()(
            idx.permute(0, 3, 1, 2), weights.permute(0, 3, 1, 2), cloud.features_packed().T)
        # Composite the color behind splats as well as into completely empty pixels.
        # Coverage/coordinates are geometric and do not depend on this RGB choice.
        transmittance = (1-weights).prod(dim=-1)
        rgb += tensor(background)[None, :, None, None]/255. * transmittance[:, None]
        image = (rgb[0].permute(1, 2, 0).clamp(0, 1)*255).round().to(torch.uint8).cpu().numpy()
        coverage = (idx[0, ..., 0] >= 0).cpu().numpy() & support
        image[~support] = background
    arrays = None
    if args.coordinates:
        arrays = dict(target_uv=uv.cpu().numpy(), target_z=z.cpu().numpy(),
                      in_bounds=valid.cpu().numpy(), kept_for_splatting=keep.cpu().numpy())
    return image, coverage, support, arrays


def render_projection(clip, target, folder, args, resources, exo):
    import torch
    from EgoX.datasets.egohtr.depth_estimation.depth_io import load_depth
    support_source = transition_support_source(clip, target)
    directory, source, meta = clip.depth_source(exo, args.depth)
    if meta.get('layout') == 'depth_only_v1':
        from EgoX.datasets.egoexo.depth_estimation.depth_io import load_depth
    depth = load_depth(directory, native=True, ffmpeg=args.ffmpeg)
    if depth.shape != (target.n, *source.wh[::-1]) or not np.isfinite(depth).all() or np.any(depth < 0):
        raise ValueError('Invalid retained depth array')
    video = folder/f'projected_rgb_from_{exo}.mp4'
    coords = []
    with torch.inference_mode(), video_writer(video, target, args.ffmpeg) as write:
        for i, rgb in enumerate(source_rgb(clip, exo, source)):
            frame, _, _, arrays = project_frame(depth[i], rgb, source, target, i, args,
                                               support_source=support_source)
            write(frame)
            if arrays is not None:
                coords.append(arrays)
    result = dict(video=video)
    if coords:
        path = folder/f'coordinates_from_{exo}.npz'
        np.savez_compressed(path, source_frame_numbers=target.frames, source_image_size_wh=source.wh,
                            **{key: np.stack([row[key] for row in coords]) for key in coords[0]})
        result['coordinates'] = path
    return result


def render(kind, clip, camera, folder, args, resources, exo):
    if kind in ('body4d', 'smplh'):
        return render_body(clip, camera, folder, args, resources, exo, kind)
    return {'rgb': render_rgb, 'lattice': render_lattice, 'projection': render_projection}[kind](
        clip, camera, folder, args, resources, exo)
