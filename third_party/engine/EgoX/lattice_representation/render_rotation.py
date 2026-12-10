#!/usr/bin/env python3
"""Render a stationary lattice camera turning 360 degrees horizontally, then vertically."""

import argparse
from pathlib import Path
import shutil
import tempfile
import time

import cv2
import numpy as np

from render_lattice import (DEFAULT_INPUT, HERE, Renderer, VideoWriter, digest,
                            load_camera, pixel_rays, rgb_color, verify_video, write_json)


def rotation_poses(frames_per_turn):
    """Complete yaw about +Y, then pitch about +X, in OpenCV camera axes."""
    if frames_per_turn < 5:
        raise ValueError('Each turn needs at least 5 frames')
    angles = np.linspace(0.0, 2*np.pi, frames_per_turn)
    c, s = np.cos(angles), np.sin(angles)
    poses = np.tile(np.eye(4), (2*frames_per_turn, 1, 1))
    yaw, pitch = poses[:frames_per_turn], poses[frames_per_turn:]
    yaw[:,0,0] = c; yaw[:,0,2] = s
    yaw[:,2,0] = -s; yaw[:,2,2] = c
    pitch[:,1,1] = c; pitch[:,1,2] = -s
    pitch[:,2,1] = s; pitch[:,2,2] = c
    # Make both completed turns exactly equal to the initial orientation.
    poses[[frames_per_turn-1, 2*frames_per_turn-1]] = np.eye(4)
    return poses, np.tile(np.degrees(angles), 2)


def validate_trajectory(poses, frames_per_turn):
    rotations = poses[:,:3,:3]
    if (not np.allclose(rotations @ rotations.transpose(0,2,1), np.eye(3), atol=1e-12)
            or not np.allclose(np.linalg.det(rotations), 1, atol=1e-12)
            or np.any(poses[:,:3,3] != 0)):
        raise ValueError('Trajectory must contain rigid rotations with zero translation')
    if not np.array_equal(poses[[0,frames_per_turn-1,frames_per_turn,-1]],
                          np.tile(np.eye(4), (4,1,1))):
        raise ValueError('Both turns must start and finish at the identity pose')
    totals = {}
    for name, part in [('horizontal',rotations[:frames_per_turn]),
                       ('vertical',rotations[frames_per_turn:])]:
        relative = part[:-1].transpose(0,2,1) @ part[1:]
        total = float(np.degrees(np.arccos(np.clip(
            (np.trace(relative,axis1=1,axis2=2)-1)/2, -1, 1))).sum())
        if abs(total-360) > 1e-6:
            raise ValueError(f'{name} turn does not cover 360 degrees: {total}')
        totals[name] = total
    return dict(rotation_degrees=totals, max_translation_m=0.0,
                turn_endpoints_are_identity=True)


def label_frame(rgb, turn, angle, seconds):
    h,w = rgb.shape[:2]
    panel = np.full((h+96,w,3), (16,22,34), dtype=np.uint8)
    panel[52:52+h] = rgb
    title = f'{turn.upper()} TURN | {angle:05.1f} / 360 deg'
    cv2.putText(panel,title,(18,34),cv2.FONT_HERSHEY_SIMPLEX,.62,(238,242,249),1,cv2.LINE_AA)
    cv2.putText(panel,f'{seconds:.2f} s | stationary camera | synthetic rotation',
                (18,h+80),cv2.FONT_HERSHEY_SIMPLEX,.50,(177,193,213),1,cv2.LINE_AA)
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=DEFAULT_INPUT,help='Source of first-frame fisheye calibration')
    parser.add_argument('--output',type=Path,default=HERE.parent/'datasets/nymeria_dataset/lattice_representation/rotation_360_horizontal_then_vertical_3m_joints6cm')
    parser.add_argument('--seconds-per-turn',type=float,default=10.0)
    parser.add_argument('--fps',type=float,default=30.0)
    parser.add_argument('--spacing',type=float,default=1.0)
    parser.add_argument('--rod-radius',type=float,default=.012)
    parser.add_argument('--node-radius',type=float,default=.06)
    parser.add_argument('--edge-color',type=rgb_color,default='107,111,123')
    parser.add_argument('--joint-color',type=rgb_color,default='203,76,57')
    parser.add_argument('--sphere-warps',type=int,default=72)
    parser.add_argument('--sphere-weft-deg',type=float,default=5.0)
    parser.add_argument('--sphere-major-width',type=float,default=6.0)
    parser.add_argument('--far',type=float,default=3.0)
    parser.add_argument('--supersample',type=int,default=2)
    parser.add_argument('--ffmpeg',default=shutil.which('ffmpeg') or 'ffmpeg')
    args = parser.parse_args()
    if not (np.isfinite(args.fps) and args.fps > 0 and np.isfinite(args.seconds_per_turn)
            and args.seconds_per_turn > 0):
        parser.error('FPS and seconds per turn must be finite and positive')
    samples = args.fps*args.seconds_per_turn
    if not np.isfinite(samples) or samples < 5 or abs(samples-round(samples)) > 1e-6:
        parser.error('FPS times seconds per turn must be an integer of at least 5')
    if not (0 < args.rod_radius < args.node_radius < args.spacing/4
            and np.isfinite(args.far) and args.far > args.spacing):
        parser.error('Require 0 < rod radius < node radius < spacing/4 and finite far > spacing')
    if not 1 <= args.supersample <= 4 or args.sphere_warps < 1:
        parser.error('Supersample must be 1..4 and sphere warps must be positive')
    if not 0 < args.sphere_weft_deg <= 90:
        parser.error('Sphere weft gap must be greater than 0 and at most 90 degrees')
    if not np.isfinite(args.sphere_major_width) or args.sphere_major_width < 1:
        parser.error('Sphere major width must be finite and at least 1')
    source, output = args.input.resolve(), args.output.resolve()
    if output.exists():
        parser.error('Output already exists; choose a new --output directory')
    meta, distortion, source_poses, _, support, _ = load_camera(source)
    w,h = meta['image_size_wh']
    per_turn = round(samples)
    poses, degrees = rotation_poses(per_turn)
    checks = validate_trajectory(poses,per_turn)
    n = len(poses)
    output.parent.mkdir(parents=True,exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{output.name}.stage-',dir=output.parent))
    renderer, writers = None, []
    started = time.monotonic()
    try:
        renderer = Renderer((w*args.supersample,h*args.supersample),args)
        print('Unprojecting the source first-frame fisheye calibration',flush=True)
        rays, error = pixel_rays(distortion['frames'][0],(w,h),support,args.supersample)
        renderer.set_rays(rays)
        checks['max_ray_round_trip_error_px'] = error
        writers.append(VideoWriter(stage/'lattice.mp4',(w,h),args.fps,args.ffmpeg))
        writers.append(VideoWriter(stage/'rotation_labeled.mp4',(w,h+96),args.fps,args.ffmpeg))
        preview_indices = [round((per_turn-1)*fraction) for fraction in (0,.25,.5,.75)]
        previews = {}
        first = None
        endpoint_differences = {}
        for i,pose in enumerate(poses):
            frame = cv2.resize(renderer.render(pose),(w,h),interpolation=cv2.INTER_AREA)
            frame[~support] = 0
            if i == 0:
                first = frame.copy()
            if i in (per_turn-1,per_turn,n-1):
                difference = int(np.abs(frame.astype(int)-first.astype(int)).max())
                endpoint_differences[str(i)] = difference
                if difference != 0:
                    raise ValueError('Completed rotation did not return to the initial rendered view')
            turn = 'horizontal' if i < per_turn else 'vertical'
            labeled = label_frame(frame,turn,degrees[i],i/args.fps)
            writers[0].write(frame)
            writers[1].write(labeled)
            if i % per_turn in preview_indices:
                previews[i] = cv2.resize(labeled,(320,round((h+96)*320/w)))
                cv2.imwrite(str(stage/f'lattice_{i:04d}.png'),cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
            if i % 30 == 0 or i == n-1:
                print(f'Rendered {i+1}/{n} frames ({turn})',flush=True)
        for writer in writers:
            writer.close()
        checks['endpoint_max_pixel_differences'] = endpoint_differences
        checks['videos'] = {name:verify_video(stage/name,size,n,args.fps) for name,size in
            [('lattice.mp4',(w,h)),('rotation_labeled.mp4',(w,h+96))]}
        preview = np.concatenate([np.concatenate([previews[offset+j] for j in preview_indices],axis=1)
                                  for offset in (0,per_turn)],axis=0)
        cv2.imwrite(str(stage/'preview.jpg'),cv2.cvtColor(preview,cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY,92])
        np.savez_compressed(stage/'camera_to_lattice.npz',camera_to_lattice=poses,
            time_seconds=np.arange(n)/args.fps,turn_angle_degrees=degrees,
            turn_axis=np.array(['y']*per_turn+['x']*per_turn),length_unit=np.array('meter'),
            source_first_world_to_camera=source_poses[0])
        write_json(stage/'calibration.json',dict(camera_model='FISHEYE624',image_size_wh=[w,h],
            source_frame_index=0,calibration=distortion['frames'][0]))
        shutil.copy2(source/'valid_mask.png',stage/'valid_mask.png')
        write_json(stage/'metadata.json',dict(schema='lattice_synthetic_rotation_v1',complete=True,
            source_directory=str(source),source_calibration_frame=0,camera_model='FISHEYE624',
            trajectory='synthetic; stationary camera, horizontal yaw 360 degrees then vertical pitch 360 degrees',
            coordinate_frame='first source ego camera; x right, y down, z forward; fixed lattice and sphere',
            horizontal_axis='+Y (turn right)',vertical_axis='+X (tilt up)',
            rotation_sampling='each turn includes both 0 and 360 degrees; one repeated view at the turn boundary',
            first_vertical_frame=per_turn,num_frames=n,fps=args.fps,duration_seconds=n/args.fps,
            seconds_per_turn=args.seconds_per_turn,image_size_wh=[w,h],length_unit='meter',
            scene_rgb_used=False,source_motion_used=False,
            geometry=dict(spacing_m=args.spacing,rod_radius_m=args.rod_radius,node_radius_m=args.node_radius,
                edge_base_color_rgb=list(args.edge_color),joint_base_color_rgb=list(args.joint_color),
                node_offset_m=[args.spacing/2]*3,draw_distance_m=args.far,
                sphere_warps=args.sphere_warps,sphere_longitude_step_deg=360.0/args.sphere_warps,
                sphere_latitude_step_deg=args.sphere_weft_deg,sphere_major_width_multiplier=args.sphere_major_width,
                sphere_major_circles=['latitude 0','longitude 0/180','longitude 90/270'],
                environment='direction-only HSV spherical map at infinity',supersample=args.supersample),
            checks=checks,gl_renderer=renderer.ctx.info['GL_RENDERER'],elapsed_seconds=time.monotonic()-started,
            source_sha256={name:digest(source/name) for name in
                ['metadata.json','extrinsics.txt','intrinsics.txt','distortion.json','valid_mask.png']},
            code_sha256={name:digest(HERE/name) for name in ['render_rotation.py','render_lattice.py','lattice.frag']}))
        stage.rename(output)
        print(f'Complete: {output}\nChecks: {checks}',flush=True)
    except BaseException:
        for writer in writers:
            writer.abort()
        shutil.rmtree(stage,ignore_errors=True)
        raise
    finally:
        if renderer is not None:
            renderer.release()


if __name__ == '__main__':
    main()
