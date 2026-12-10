#!/usr/bin/env python3
"""Render a Wonder-inspired lattice with a Nymeria ego video's exact calibration.

This is an independent implementation of the concept in arXiv:2607.26037,
Figure 4, not the authors' unreleased renderer. No scene depth or RGB is used
to construct the lattice. Writes only lattice.mp4 and metadata.json.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = (HERE.parent / 'datasets/nymeria_dataset/ego_projection/results/'
    'ranked_selected_50_exo_faces_pad3_640_magenta/'
    '20231012_s1_johnathan_good_act4_jvtyeo/008830_008879/fisheye')
VERTEX = '''#version 330
void main() {
    vec2 p=vec2((gl_VertexID<<1)&2, gl_VertexID&2);
    gl_Position=vec4(p*2.0-1.0,0.0,1.0);
}'''


def read_json(path):
    return json.loads(path.read_text())


def rgb_color(value):
    try:
        rgb = tuple(int(component.strip()) for component in value.split(','))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Expected R,G,B integers in 0..255') from exc
    if len(rgb) != 3 or any(component < 0 or component > 255 for component in rgb):
        raise argparse.ArgumentTypeError('Expected R,G,B integers in 0..255')
    return rgb


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024*1024), b''):
            h.update(part)
    return h.hexdigest()


def load_camera(source):
    meta = read_json(source / 'metadata.json')
    distortion = read_json(source / 'distortion.json')
    n = meta['num_frames']
    w, h = meta['image_size_wh']
    if (not meta.get('complete') or meta.get('length_unit') != 'meter'
            or meta.get('extrinsics') != 'world_to_camera'
            or meta.get('camera_model') != 'FISHEYE624'
            or distortion.get('model') != 'FISHEYE624'):
        raise ValueError('Require completed meter-based FISHEYE624 ego projection output')
    if distortion['image_size_wh'] != [w,h] or len(distortion['frames']) != n:
        raise ValueError('Distortion dimensions/timeline mismatch')
    if w % 2 or h % 2 or meta['fps'] <= 0:
        raise ValueError('Require positive FPS and even video dimensions')
    E = np.loadtxt(source / 'extrinsics.txt').reshape(n,4,4)
    K = np.loadtxt(source / 'intrinsics.txt').reshape(n,3,3)
    if (not np.isfinite(E).all() or not np.allclose(E[:,3], [0,0,0,1], atol=1e-7)
            or not np.allclose(E[:,:3,:3] @ E[:,:3,:3].transpose(0,2,1), np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(E[:,:3,:3]), 1, atol=1e-5)):
        raise ValueError('Invalid rigid extrinsics')
    mask = cv2.imread(str(source / meta['valid_mask_file']), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != (h,w):
        raise ValueError('Missing or incompatible camera validity mask')
    for row, k in zip(distortion['frames'], K):
        p = np.asarray(row['projection_params'])
        expected = [[p[0],0,p[1]], [0,p[0],p[2]], [0,0,1]]
        if p.shape != (15,) or not np.isfinite(p).all() or not np.allclose(k, expected, atol=1e-6):
            raise ValueError('Intrinsics and FISHEYE624 parameters disagree')
    # Coordinates in the first ego camera, preserving all metric distances.
    c2w = np.linalg.inv(E)
    camera_to_lattice = E[0][None] @ c2w
    original_distances = np.linalg.norm(c2w[:,:3,3]-c2w[0,:3,3], axis=1)
    relative_distances = np.linalg.norm(camera_to_lattice[:,:3,3], axis=1)
    rebase_error = float(np.max(np.abs(original_distances-relative_distances)))
    if rebase_error > 1e-5:
        raise ValueError('Pose rebasing changed translation scale')
    return meta, distortion, E, camera_to_lattice, mask > 0, rebase_error


def pixel_rays(row, size, support, supersample):
    """Aria SDK inverse projection; subpixel samples honor integer pixel centers."""
    from projectaria_tools.core import calibration, sophus
    w,h = size
    p = np.asarray(row['projection_params'], dtype=np.float64)
    camera = calibration.CameraCalibration('ego', calibration.CameraModelType.FISHEYE624,
        p, sophus.SE3(), w,h, None, row['max_solid_angle_rad'], 'lattice')
    yy,xx = np.indices((h*supersample,w*supersample), dtype=np.float64)
    pixels = np.column_stack(((xx.ravel()+.5)/supersample-.5,
                             (yy.ravel()+.5)/supersample-.5))
    rays = np.asarray([camera.unproject_no_checks(xy) for xy in pixels])
    lengths = np.linalg.norm(rays, axis=1)
    finite = np.isfinite(rays).all(axis=1) & (lengths > 0)
    rays = np.divide(rays, lengths[:,None], out=np.zeros_like(rays), where=finite[:,None])
    valid = finite & (np.arctan2(np.linalg.norm(rays[:,:2],axis=1), rays[:,2]) <= row['max_solid_angle_rad'])
    mask = np.repeat(np.repeat(support, supersample, axis=0), supersample, axis=1)
    valid &= mask.ravel()
    indices = np.flatnonzero(valid)[::max(1,int(valid.sum())//1024)]
    back = np.asarray([camera.project_no_checks(rays[i]) for i in indices])
    error = float(np.linalg.norm(back-pixels[indices],axis=1).max())
    if error > 1e-4:
        raise ValueError(f'Projection/unprojection round-trip failed: {error} pixels')
    rgba = np.column_stack((rays,valid)).reshape(h*supersample,w*supersample,4).astype('f4')
    return rgba,error


class Renderer:
    def __init__(self, size, args):
        import moderngl

        self.size = size
        self.ctx = moderngl.create_standalone_context(require=330, backend='egl',
            device_index=getattr(args, 'egl_device_index', 0))
        self.program = self.ctx.program(vertex_shader=VERTEX, fragment_shader=(HERE/'lattice.frag').read_text())
        self.vao = self.ctx.vertex_array(self.program, [])
        self.rays = self.ctx.texture(size,4,dtype='f4')
        self.output = self.ctx.texture(size,4,dtype='f1')
        self.fbo = self.ctx.framebuffer(color_attachments=[self.output])
        self.program['camera_rays'].value = 0
        self.program['edge_color'].value = tuple(component/255.0 for component in args.edge_color)
        self.program['joint_color'].value = tuple(component/255.0 for component in args.joint_color)
        self.program['sphere_warps'].value = args.sphere_warps
        self.program['sphere_weft_degrees'].value = args.sphere_weft_deg
        self.program['sphere_major_width'].value = args.sphere_major_width
        for key,value in [('spacing',args.spacing),('rod_radius',args.rod_radius),
                ('node_radius',args.node_radius),('far_distance',args.far)]:
            self.program[key].value = value

    def set_rays(self, rays):
        self.rays.write(rays.tobytes())

    def render(self, pose, environment_only=False):
        self.fbo.use()
        self.ctx.viewport = (0,0,*self.size)
        self.rays.use(0)
        self.program['camera_to_lattice'].write(np.ascontiguousarray(pose[:3,:3].T,dtype='f4').tobytes())
        self.program['camera_center'].value = tuple(pose[:3,3])
        self.program['environment_only'].value = environment_only
        self.vao.render(mode=self.ctx.TRIANGLES, vertices=3)
        w,h = self.size
        # No vertical flip: shader y follows the source image's top-down row convention.
        return np.frombuffer(self.fbo.read(components=3,alignment=1),np.uint8).reshape(h,w,3).copy()

    def release(self):
        for obj in [self.vao,self.program,self.fbo,self.output,self.rays,self.ctx]:
            obj.release()


class VideoWriter:
    def __init__(self, path, size, fps, ffmpeg):
        self.errors = tempfile.TemporaryFile()
        w,h = size
        self.process = subprocess.Popen([ffmpeg,'-hide_banner','-loglevel','error','-y',
            '-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',str(fps),'-i','pipe:0',
            '-an','-c:v','libx264','-crf','17','-preset','medium','-threads','2','-pix_fmt','yuv420p',
            '-movflags','+faststart',str(path)],stdin=subprocess.PIPE,stderr=self.errors)

    def write(self, rgb):
        self.process.stdin.write(np.ascontiguousarray(rgb).tobytes())

    def close(self):
        self.process.stdin.close()
        status = self.process.wait()
        self.errors.seek(0)
        message = self.errors.read().decode(errors='replace')
        self.errors.close()
        if status:
            raise RuntimeError(f'FFmpeg failed: {message}')

    def abort(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        if not self.process.stdin.closed:
            self.process.stdin.close()
        if not self.errors.closed:
            self.errors.close()


def verify_video(path, size, frames, fps):
    cap = cv2.VideoCapture(str(path))
    count = 0
    measured_fps = cap.get(cv2.CAP_PROP_FPS)
    while True:
        ok,image = cap.read()
        if not ok:
            break
        if tuple(image.shape[1::-1]) != tuple(size):
            raise ValueError(f'Wrong dimensions: {path}')
        count += 1
    cap.release()
    if count != frames or abs(measured_fps-fps) > 1e-3:
        raise ValueError(f'Encoded timeline mismatch: {path}, {count} frames at {measured_fps} FPS')
    return dict(frames=count,fps=measured_fps,size_wh=list(size))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=DEFAULT_INPUT,help='Projection clip fisheye directory')
    parser.add_argument('--output',type=Path,default=HERE/'results/nymeria_pool_50')
    parser.add_argument('--spacing',type=float,default=1.0,help='Fixed grid spacing in meters')
    parser.add_argument('--rod-radius',type=float,default=.012,help='Grid rod radius in meters')
    parser.add_argument('--node-radius',type=float,default=.06,help='Grid node radius in meters')
    parser.add_argument('--edge-color',type=rgb_color,default='107,111,123',help='Edge base color as R,G,B in 0..255')
    parser.add_argument('--joint-color',type=rgb_color,default='203,76,57',help='Joint base color as R,G,B in 0..255')
    parser.add_argument('--sphere-warps',type=int,default=72,help='Number of sphere meridians over 360 degrees (72 gives 5-degree spacing)')
    parser.add_argument('--sphere-weft-deg',type=float,default=5.0,help='Latitude gap between sphere weft lines in degrees')
    parser.add_argument('--sphere-major-width',type=float,default=6.0,help='Line width multiplier for equator and longitude 0/90 great circles')
    parser.add_argument('--far',type=float,default=8.,help='Lattice draw distance in meters')
    parser.add_argument('--supersample',type=int,default=2,help='Subpixel ray samples per image dimension')
    parser.add_argument('--ffmpeg',default=shutil.which('ffmpeg') or 'ffmpeg')
    args = parser.parse_args()
    if not (0 < args.rod_radius < args.node_radius < args.spacing/4 and args.far > args.spacing):
        parser.error('Require 0 < rod radius < node radius < spacing/4 and far > spacing')
    if not 1 <= args.supersample <= 4:
        parser.error('Supersample must be 1..4')
    if args.sphere_warps < 1:
        parser.error('Sphere warps must be a positive integer')
    if not 0 < args.sphere_weft_deg <= 90:
        parser.error('Sphere weft latitude gap must be greater than 0 and at most 90 degrees')
    if not np.isfinite(args.sphere_major_width) or args.sphere_major_width < 1:
        parser.error('Sphere major line width multiplier must be finite and at least 1')
    source,output = args.input.resolve(),args.output.resolve()
    if output.exists():
        parser.error('Output already exists; choose a new --output directory')
    meta,distortion,_,poses,support,rebase_error = load_camera(source)
    w,h = meta['image_size_wh']
    n,fps = meta['num_frames'],meta['fps']
    video = source / meta['ego_video']
    verify_video(video,(w,h),n,fps)
    output.parent.mkdir(parents=True,exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{output.name}.stage-',dir=output.parent))
    renderer,writer = None,None
    started = time.monotonic()
    try:
        renderer = Renderer((w*args.supersample,h*args.supersample),args)
        writer = VideoWriter(stage/'lattice.mp4',(w,h),fps,args.ffmpeg)
        previous_key = None
        ray_errors,checks = [],{}
        centers = poses[:,:3,3]
        angles = np.degrees(np.arccos(np.clip((np.trace(poses[:,:3,:3],axis1=1,axis2=2)-1)/2,-1,1)))
        for i,row in enumerate(distortion['frames']):
            key = (*row['projection_params'],row['max_solid_angle_rad'])
            if key != previous_key:
                print(f'Unprojecting calibrated rays for frame {i}',flush=True)
                rays,error = pixel_rays(row,(w,h),support,args.supersample)
                renderer.set_rays(rays)
                ray_errors.append(error)
                previous_key = key
            if i == 0:
                sky = renderer.render(poses[0],True)
                shifted = poses[0].copy(); shifted[:3,3] += [.23,.11,.17]
                sky_shift = renderer.render(shifted,True)
                checks['environment_translation_max_pixel_difference'] = int(np.abs(sky.astype(int)-sky_shift).max())
                if checks['environment_translation_max_pixel_difference'] != 0:
                    raise ValueError('Environment map incorrectly depends on translation')
                pattern = renderer.render(poses[0])
                moved_pattern = renderer.render(shifted)
                checks['lattice_translation_mean_pixel_difference'] = float(np.abs(pattern.astype(float)-moved_pattern).mean())
                if checks['lattice_translation_mean_pixel_difference'] < .1:
                    raise ValueError('Lattice did not respond to translation')
                rotated = poses[0].copy()
                theta = .2
                rotated[:3,:3] = [[np.cos(theta),0,np.sin(theta)],[0,1,0],[-np.sin(theta),0,np.cos(theta)]]
                checks['environment_rotation_mean_pixel_difference'] = float(np.abs(sky.astype(float)-renderer.render(rotated,True)).mean())
                if checks['environment_rotation_mean_pixel_difference'] < .1:
                    raise ValueError('Environment did not respond to rotation')
            rendered = renderer.render(poses[i])
            lattice = cv2.resize(rendered,(w,h),interpolation=cv2.INTER_AREA)
            lattice[~support] = 0
            writer.write(lattice)
            if i % 10 == 0 or i == n-1:
                print(f'Rendered {i+1}/{n} frames',flush=True)
        writer.close()
        checks['videos'] = {'lattice.mp4': verify_video(stage/'lattice.mp4',(w,h),n,fps)}
        checks.update(max_ray_round_trip_error_px=max(ray_errors),pose_rebase_distance_error_m=rebase_error)
        record = dict(schema='wonder_inspired_lattice_v1',complete=True,source_directory=str(source),
            source_video=str(video),paper='https://arxiv.org/abs/2607.26037',
            implementation='Independent conceptual reproduction; exact authors parameters unavailable',
            camera_model='FISHEYE624',length_unit='meter',num_frames=n,fps=fps,image_size_wh=[w,h],
            timestamps_ns=meta['timestamps_ns'],source_timelines=meta.get('source_timelines'),
            coordinate_frame='first ego camera; x right, y down, z forward; fixed for entire clip',
            pose_formula='camera_to_lattice[t] = source_world_to_camera[0] @ inverse(source_world_to_camera[t])',
            geometry=dict(spacing_m=args.spacing,rod_radius_m=args.rod_radius,node_radius_m=args.node_radius,
                edge_base_color_rgb=list(args.edge_color),
                joint_base_color_rgb=list(args.joint_color),
                node_offset_m=[args.spacing/2]*3,draw_distance_m=args.far,environment='direction-only HSV spherical map at infinity',
                sphere_warps=args.sphere_warps,sphere_longitude_step_deg=360.0/args.sphere_warps,
                sphere_latitude_step_deg=args.sphere_weft_deg,
                sphere_major_width_multiplier=args.sphere_major_width,
                sphere_major_circles=['latitude 0', 'longitude 0/180', 'longitude 90/270'],
                supersample=args.supersample,scene_depth_used=False,scene_rgb_used_for_lattice=False),
            camera_path_length_m=float(np.linalg.norm(np.diff(centers,axis=0),axis=1).sum()),
            max_rotation_from_first_deg=float(angles.max()),gl_renderer=renderer.ctx.info['GL_RENDERER'],
            elapsed_seconds=time.monotonic()-started,checks=checks,
            source_sha256={name:digest(source/name) for name in ['metadata.json','extrinsics.txt','intrinsics.txt','distortion.json','valid_mask.png',meta['ego_video']]},
            code_sha256={name:digest(HERE/name) for name in ['render_lattice.py','lattice.frag']})
        write_json(stage/'metadata.json',record)
        stage.rename(output)
        print(f'Complete: {output}\nChecks: {json.dumps(checks)}',flush=True)
    except BaseException:
        if writer is not None:
            writer.abort()
        shutil.rmtree(stage,ignore_errors=True)
        raise
    finally:
        if renderer is not None:
            renderer.release()


if __name__ == '__main__':
    main()
