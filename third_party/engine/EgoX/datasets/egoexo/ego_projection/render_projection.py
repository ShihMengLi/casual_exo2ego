#!/usr/bin/env python3
"""Render all EgoExo fisheye priors, then the best exo's two pinhole priors."""

import argparse
from contextlib import ExitStack, nullcontext
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import traceback

import cv2
import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from EgoX.datasets.egoexo.depth_estimation import adapter as depth_adapter, depth_io
from EgoX.datasets.egoexo.ego_projection import adapter
from EgoX.datasets.egoexo.pinhole_rectification.prepare_selected_clips import install_stage, output_lock, write_json
from EgoX.datasets.egohtr.ego_projection import render_projection as renderer
from EgoX.datasets.egohtr.ego_projection import fisheye_refresh
from EgoX.datasets.egohtr.ego_projection.ego_boundary import OutwardFeather

HERE = Path(__file__).resolve().parent
SCHEMA = 'egoexo_exo_to_ego_v1'
SELECTION_RULE = 'mean_over_all_frames_of_covered_valid_fisheye_pixels_divided_by_valid_fisheye_pixels'


def build_parser(*, diagnostics=True):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--depth-root', type=Path, default=HERE.parent / 'depth_estimation/results_multi_exo_pi3x')
    p.add_argument('--pinhole-root', type=Path, default=HERE.parent / 'pinhole_rectification/results')
    p.add_argument('--output-root', type=Path, default=HERE / 'results_multi_exo_pi3x')
    p.add_argument('--clips', nargs='+', metavar='TAKE/START_END')
    p.add_argument('--takes', nargs='+')
    p.add_argument('--max-clips', type=int)
    p.add_argument('--num_workers', '--num-workers', type=int, default=1)
    p.add_argument('--worker_id', '--worker-id', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--size', type=int, default=448, help='Square ego output side length')
    p.add_argument('--source-size', type=int, help='Exo sampling long edge, preserving aspect ratio; default: native depth')
    p.add_argument('--depth-interpolation', choices=('bilinear', 'nearest'), default='bilinear')
    p.add_argument('--point-radius-source-px', type=float, default=1.5)
    p.add_argument('--dist-thresh-px', type=float, default=5.0)
    p.add_argument('--min-large-neighbors', type=int, default=3)
    p.add_argument('--no-neighbor-filter', action='store_true')
    p.add_argument('--ego-exclude-radius-448-px', type=float, default=10.0,
                   help='Circular source exclusion on an aspect-preserving reference with long edge 448')
    if diagnostics:
        p.add_argument('--ego-outward-feather-px', type=float, default=8.0,
                       help='Display-only feather for actual ego references; copied exo videos retain their encoded pixels')
        comparison = p.add_mutually_exclusive_group()
        comparison.add_argument('--comparison-video', action='store_true', help='Also encode four-panel comparison videos')
        comparison.add_argument('--no-comparison-video', dest='comparison_video', action='store_false')
    p.set_defaults(comparison_video=False, ego_outward_feather_px=8.0 if diagnostics else 0.,
                   point_radius_m=None, point_radius_px=2.0)
    p.add_argument('--ffmpeg', default='ffmpeg')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--missing-only', action='store_true',
                   help='Only process clips without an output path; skip existing outputs without validation')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--fisheye-only', action='store_true',
                   help='Refresh existing ego fisheye outputs only; preserve pinholes and their exo selections')
    p.add_argument('--continue-on-error', action='store_true')
    p.add_argument('--dry-run', action='store_true', help='Validate inputs without depth/RGB decoding, CUDA, or output writes')
    p.add_argument('--no-progress', action='store_true')
    return p


def code_hashes():
    names = [Path(__file__), Path(adapter.__file__), Path(depth_adapter.__file__), Path(depth_io.__file__),
             Path(renderer.__file__), Path(fisheye_refresh.__file__), HERE.parents[1] / 'egohtr/ego_projection/ego_boundary.py',
             HERE.parents[1] / 'egohtr/depth_estimation/depth_io.py',
             HERE.parents[1] / 'egohtr/fisheye_camera.py',
             HERE.parent / 'pinhole_rectification/prepare_selected_clips.py',
             REPO_ROOT / 'pi3/utils/geometry.py']
    return {str(path.relative_to(REPO_ROOT)): adapter.sha256(path) for path in names}


def settings(args):
    return {key: getattr(args, key) for key in (
        'size', 'source_size', 'depth_interpolation', 'point_radius_source_px', 'dist_thresh_px',
        'min_large_neighbors', 'no_neighbor_filter', 'ego_exclude_radius_448_px',
        'ego_outward_feather_px', 'comparison_video', 'ffmpeg', 'threads')}


def signature(inputs, args, code):
    record = dict(schema=SCHEMA, inputs=inputs['hashes'], depth_directory=str(inputs['directory']),
                  prepared_directory=str(inputs['prepared']), settings=settings(args), code=code,
                  torch=torch.__version__, numpy=np.__version__, opencv=cv2.__version__)
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def can_resume(destination, fingerprint):
    try:
        m = adapter.read_json(destination / 'metadata.json')
        if m.get('schema') != SCHEMA or m.get('complete') is not True or m.get('signature') != fingerprint:
            return False
        required = set()
        for view in m['exo_views']:
            adapter.local_name(view)
            for setting in ('fisheye', 'pinhole_crop'):
                required.update(f'exo/{view}/{setting}{suffix}' for suffix in (
                    '.mp4', '_intrinsics.txt', '_extrinsics.txt', '_valid_mask.png', '_report.json'))
            required.add(f'exo/{view}/fisheye_distortion.json')
        for ego, selection in m['ego_selections'].items():
            adapter.local_name(ego)
            required.add(f'{ego}/selection.json')
            if selection['winner'] not in m['exo_views']:
                return False
            for setting in adapter.SETTINGS:
                folder = f'{ego}/{setting}'
                required.update(f'{folder}/{name}' for name in (
                    'metadata.json', 'intrinsics.txt', 'extrinsics.txt', 'valid_mask.png',
                    'ego_fisheye.mp4' if setting == 'fisheye' else 'ego_rectified.mp4'))
                views = m['exo_views'] if setting == 'fisheye' else [selection['winner']]
                for view in views:
                    required.update(f'{folder}/{name}' for name in (
                        f'ego_prior_from_{view}.mp4', f'coverage_from_{view}.npz',
                        f'preview_from_{view}.jpg', f'metadata_from_{view}.json'))
                    if m['settings']['comparison_video']:
                        required.add(f'{folder}/comparison_from_{view}.mp4')
        hashes = m['output_sha256']
        return bool(m['exo_views'] and m['ego_selections']) and required <= hashes.keys() and all(
            not Path(name).is_absolute() and '..' not in Path(name).parts
            and adapter.sha256(destination / name) == digest for name, digest in hashes.items())
    except (OSError, ValueError, KeyError, TypeError):
        return False


def validate_video(path, hw, n, fps):
    """Fully decode newly created/copied videos before publishing a clip."""
    renderer.validate_video(path, hw, n, fps)
    capture = cv2.VideoCapture(str(path))
    try:
        count = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape != (*hw, 3):
                raise ValueError(f'Unexpected decoded dimensions: {path}')
            count += 1
        if count != n:
            raise ValueError(f'Video decoded {count} frames, expected {n}: {path}')
    finally:
        capture.release()


def read_rgb(camera, n, output_hw=None):
    capture = cv2.VideoCapture(str(camera['directory'] / 'video.mp4'))
    hw = camera['hw'] if output_hw is None else output_hw
    try:
        frames = []
        for i in range(n):
            ok, frame = capture.read()
            if not ok or frame.shape[:2] != camera['native_hw']:
                raise ValueError(f'Missing or malformed RGB frame {i}: {camera["directory"]}')
            frame = cv2.resize(frame, hw[::-1], interpolation=cv2.INTER_LINEAR)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if capture.read()[0]:
            raise ValueError(f'RGB has extra frames: {camera["directory"]}')
        return np.stack(frames)
    finally:
        capture.release()


def load_source(source, n, args):
    depth = depth_io.load_depth(source['directory'], native=source['native'], ffmpeg=args.ffmpeg)
    if depth.shape != source['depth_shape'] or not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError(f'Expected finite positive depth on the saved grid: {source["directory"]}')
    rgb = read_rgb(source['camera'], n, source['hw'])
    return depth, rgb


def coverage_fraction(coverage, valid_mask):
    if coverage.shape != valid_mask.shape or not valid_mask.any():
        raise ValueError('Coverage requires a matching nonempty target valid mask')
    return float(np.count_nonzero(coverage & valid_mask) / np.count_nonzero(valid_mask))


def choose_best(scores):
    """One fixed winner per clip/ego; camera ID breaks exact ties, including all-zero clips."""
    if not scores or any(not np.isfinite(v) or not 0 <= v <= 1 for v in scores.values()):
        raise ValueError('Expected finite mean coverage scores in [0, 1]')
    return min(scores, key=lambda view: (-scores[view], view))


def copy_exos(stage, inputs):
    """Copy each prepared exo setting once, byte for byte, with matching calibration."""
    exports = {}
    for view in inputs['views']:
        target = stage / 'exo' / view
        target.mkdir(parents=True)
        exports[view] = {}
        for setting in ('fisheye', 'pinhole_crop'):
            camera = inputs['cameras'][view][setting]
            files = (*adapter.CAMERA_FILES, 'distortion.json') if setting == 'fisheye' else adapter.CAMERA_FILES
            names = {}
            for name in files:
                dest = f'{setting}.mp4' if name == 'video.mp4' else f'{setting}_{name}'
                shutil.copy2(camera['directory'] / name, target / dest)
                names[name] = str((target / dest).relative_to(stage))
            exports[view][setting] = names
            validate_video(target / f'{setting}.mp4', camera['hw'], inputs['meta']['num_frames'], inputs['meta']['fps'])
        source = inputs['sources'][view]
        np.savetxt(target / 'projection_intrinsics.txt', source['K'].reshape(-1, 9), fmt='%.17g')
        np.savetxt(target / 'projection_extrinsics.txt', source['E'].reshape(-1, 16), fmt='%.17g')
        write_json(target / 'projection_source.json', dict(
            source_camera_setting='pinhole_crop', image_size_wh=list(source['hw'][::-1]),
            native_depth_shape=list(source['depth_shape']), depth_directory=str(source['directory']),
            intrinsics='projection_intrinsics.txt', extrinsics='projection_extrinsics.txt',
            extrinsics_convention='world_to_camera', length_unit='meter',
            ego_exclusion_reference_image_size_wh=list(adapter.exclusion_reference_hw(source['hw'])[::-1])))
    return exports


def save_target(stage, ego, camera, meta, args, *, save_reference=True):
    folder = stage / ego / camera['setting']
    folder.mkdir(parents=True)
    np.savetxt(folder / 'intrinsics.txt', camera['K'].reshape(-1, 9), fmt='%.17g')
    np.savetxt(folder / 'extrinsics.txt', camera['E'].reshape(-1, 16), fmt='%.17g')
    if not cv2.imwrite(str(folder / 'valid_mask.png'), camera['mask'].astype(np.uint8) * 255):
        raise OSError('Cannot write target mask')
    if camera['params'] is not None:
        write_json(folder / 'distortion.json', dict(
            model='FISHEYE624', image_size_wh=list(camera['hw'][::-1]),
            parameter_order=adapter.PARAMETER_ORDER, projection_params=camera['params'].tolist(),
            max_solid_angle_rad=camera['max_solid_angle_rad'],
            intrinsics=camera['K'][0].tolist(), valid_mask='valid_mask.png'))
    rgb, video = None, None
    if save_reference:
        rgb = read_rgb(camera, meta['num_frames'])
        feather = OutwardFeather(camera['mask'], args.ego_outward_feather_px)
        video = 'ego_fisheye.mp4' if camera['setting'] == 'fisheye' else 'ego_rectified.mp4'
        with renderer.video_writer(folder / video, camera['hw'], meta['fps'], args.ffmpeg) as write:
            for i in range(len(rgb)):
                rgb[i] = feather(rgb[i])
                write(rgb[i])
        validate_video(folder / video, camera['hw'], meta['num_frames'], meta['fps'])
    write_json(folder / 'metadata.json', dict(
        schema=SCHEMA, target_view=ego, target_setting=camera['setting'], camera_model=camera['model'],
        source_camera_directory=str(camera['directory']), image_size_wh=list(camera['hw'][::-1]),
        num_frames=meta['num_frames'], fps=meta['fps'], source_frame_numbers=meta['source_frame_numbers'],
        length_unit='meter', extrinsics='world_to_camera', camera_axes='x right, y down, z forward',
        ego_reference_video=video, ego_outward_feather_px=args.ego_outward_feather_px,
        ego_outward_feather_scope='actual ego RGB only; geometry and coverage unchanged',
        intrinsics='intrinsics.txt', extrinsics_file='extrinsics.txt', valid_mask='valid_mask.png',
        fisheye_max_solid_angle_rad=camera['max_solid_angle_rad'],
        distortion_file='distortion.json' if camera['params'] is not None else None))
    return rgb


def comparison_frame(source, ego, projection, coverage, label):
    h, w = ego.shape[:2]
    scale = min(h / source.shape[0], w / source.shape[1])
    sh, sw = [max(1, round(x * scale)) for x in source.shape[:2]]
    panel = np.zeros_like(ego)
    y, x = (h - sh) // 2, (w - sw) // 2
    panel[y:y+sh, x:x+sw] = cv2.resize(source, (sw, sh), interpolation=cv2.INTER_AREA)
    overlay = ego.copy()
    overlay[coverage] = (.5 * ego[coverage] + .5 * projection[coverage]).round().astype(np.uint8)
    result = np.concatenate([panel, ego, projection, overlay], axis=1)
    for column, text in enumerate((f'Exo {label}', 'Actual ego', 'Projected exo', 'Overlay')):
        cv2.putText(result, text, (column*w + 8, 22), cv2.FONT_HERSHEY_SIMPLEX, .45,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return result


def render_view(folder, view, source, data, target, ego_rgb, meta, args, *, essential_only=False,
                coverage_only=False):
    depth, colors = data
    device = torch.device(args.device)
    mask = torch.as_tensor(target['mask'], device=device)
    params = None if target['params'] is None else torch.as_tensor(target['params'], dtype=torch.float32, device=device)
    reference_hw = adapter.exclusion_reference_hw(source['hw'])
    n = meta['num_frames']
    preview_ids = set() if essential_only or coverage_only else {0, n // 2, n - 1}
    fractions, coverages, kept, previews = [], [], [], []
    name = f'ego_prior_from_{view}.mp4'
    with ExitStack() as stack, torch.inference_mode():
        write = (None if coverage_only else stack.enter_context(
            renderer.video_writer(folder / name, target['hw'], meta['fps'], args.ffmpeg)))
        compare = None
        if args.comparison_video and not essential_only and not coverage_only:
            compare = stack.enter_context(renderer.video_writer(
                folder / f'comparison_from_{view}.mp4', (target['hw'][0], target['hw'][1]*4), meta['fps'], args.ffmpeg))
        for i in tqdm(range(n), desc=f'{meta["clip"]}/{target["setting"]}/{view}',
                      disable=args.no_progress, leave=False):
            values = renderer.resize_source_depth(torch.as_tensor(depth[i], device=device),
                                                   source['hw'], args.depth_interpolation)
            projection, coverage, count = renderer.render_depth(
                values, torch.as_tensor(colors[i], device=device),
                torch.as_tensor(source['K'][i], dtype=torch.float32, device=device),
                torch.as_tensor(source['c2w'][i], dtype=torch.float32, device=device),
                torch.as_tensor(target['K'][i], dtype=torch.float32, device=device),
                torch.as_tensor(target['E'][i], dtype=torch.float32, device=device), target['hw'], args,
                valid_mask=mask, fisheye_params=params, ego_exclusion_reference_hw=reference_hw,
                fisheye_max_solid_angle_rad=target['max_solid_angle_rad'])
            if write is not None:
                write(projection)
                coverages.append(coverage & target['mask'] if essential_only else coverage)
            fractions.append(coverage_fraction(coverage, target['mask']))
            kept.append(count)
            if compare is not None or i in preview_ids:
                panel = comparison_frame(colors[i], ego_rgb[i], projection, coverage,
                                         f'{view} frame {meta["source_frame_numbers"][i]}')
                if compare is not None:
                    compare(panel)
                if i in preview_ids:
                    previews.append(panel)
    if coverage_only:
        return float(np.mean(fractions))
    if essential_only:
        np.savez_compressed(folder / f'valid_mask_from_{view}.npz', valid_mask=np.stack(coverages),
                            source_frame_numbers=np.asarray(meta['source_frame_numbers']))
    else:
        np.savez_compressed(folder / f'coverage_from_{view}.npz', coverage=np.stack(coverages),
                            valid_mask=target['mask'], source_frame_numbers=np.asarray(meta['source_frame_numbers']),
                            coverage_fraction=np.asarray(fractions))
        if not cv2.imwrite(str(folder / f'preview_from_{view}.jpg'),
                           cv2.cvtColor(np.concatenate(previews), cv2.COLOR_RGB2BGR)):
            raise OSError('Cannot write projection preview')
    validate_video(folder / name, target['hw'], n, meta['fps'])
    if args.comparison_video and not essential_only:
        validate_video(folder / f'comparison_from_{view}.mp4', (target['hw'][0], target['hw'][1]*4), n, meta['fps'])
    mean = float(np.mean(fractions))
    write_json(folder / f'metadata_from_{view}.json', dict(
        schema=SCHEMA, complete=True, source_view=view, target_setting=target['setting'],
        source_camera_setting='pinhole_crop', source_image_size_wh=list(source['hw'][::-1]),
        source_depth_directory=str(source['directory']), depth_definition='camera-space Z', length_unit='meter',
        num_frames=n, fps=meta['fps'], source_frame_numbers=meta['source_frame_numbers'],
        video=name, coverage_file=None if essential_only else f'coverage_from_{view}.npz',
        valid_mask_file=f'valid_mask_from_{view}.npz' if essential_only else None,
        preview=None if essential_only else f'preview_from_{view}.jpg',
        comparison_video=f'comparison_from_{view}.mp4' if args.comparison_video and not essential_only else None,
        mean_valid_coverage=mean, valid_coverage_per_frame=fractions, kept_source_points_per_frame=kept,
        coverage_definition=('rasterized splat occupancy intersected with target valid mask' if essential_only
                             else 'rasterized splat occupancy; scores intersect occupancy with target valid mask'),
        valid_mask_scope='point centers; retained footprints may extend outside the valid mask, as in EgoHTR',
        fisheye_max_solid_angle_rad=target['max_solid_angle_rad'],
        fisheye_angular_validity='camera ray angle checked before neighbor filtering' if params is not None else None,
        source_calibration=f'../../exo/{view}/projection_source.json',
        ego_exclusion_reference_image_size_wh=list(reference_hw[::-1]),
        renderer='EgoHTR PyTorch3D depth-sorted splats, AlphaCompositor, 20 fragments per pixel',
        settings=settings(args)))
    print(f'  {target["setting"]}/{view}: mean valid coverage {mean:.2%}', flush=True)
    return mean


def render_clip(inputs, destination, args, fingerprint):
    if args.fisheye_only:
        return render_fisheye_only(inputs, destination, args, fingerprint)
    if destination.exists():
        old = adapter.read_json(destination / 'metadata.json')
        if (old.get('schema') != SCHEMA or old.get('clip') != inputs['key']
                or old.get('prepared_directory') != str(inputs['prepared'])):
            raise ValueError(f'Refusing to overwrite unrelated output: {destination}')
        if not args.overwrite:
            raise FileExistsError(f'Output differs or is incomplete; use --overwrite: {destination}')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable; select an available device or --device cpu')
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{destination.name}.stage-', dir=destination.parent))
    try:
        exo_exports = copy_exos(stage, inputs)
        selections = {}
        for ego in inputs['egos']:
            cameras = inputs['cameras'][ego]
            target = cameras['fisheye']
            ego_rgb = save_target(stage, ego, target, inputs['meta'], args)
            scores = {}
            for view in inputs['views']:
                source = inputs['sources'][view]
                data = load_source(source, inputs['meta']['num_frames'], args)
                scores[view] = render_view(stage / ego / 'fisheye', view, source, data,
                                           target, ego_rgb, inputs['meta'], args)
                del data
            winner = choose_best(scores)
            selection = dict(winner=winner, scores=scores, rule=SELECTION_RULE,
                             tie_break='lexicographically smallest exo camera ID',
                             all_zero_coverage=not any(scores.values()), selection_frames=inputs['meta']['num_frames'])
            selections[ego] = selection
            write_json(stage / ego / 'selection.json', selection)
            print(f'  {ego}: selected {winner} ({scores[winner]:.2%}) for both pinhole settings', flush=True)
            source = inputs['sources'][winner]
            data = load_source(source, inputs['meta']['num_frames'], args)
            for setting in ('pinhole_full', 'pinhole_crop'):
                target = cameras[setting]
                ego_rgb = save_target(stage, ego, target, inputs['meta'], args)
                render_view(stage / ego / setting, winner, source, data, target, ego_rgb, inputs['meta'], args)
            del data, ego_rgb
        if adapter.collect_hashes(inputs['paths']) != inputs['hashes']:
            raise RuntimeError('Inputs changed while rendering; clip was not installed')
        hashes = {str(p.relative_to(stage)): adapter.sha256(p) for p in stage.rglob('*') if p.is_file()}
        write_json(stage / 'metadata.json', dict(
            schema=SCHEMA, complete=True, signature=fingerprint, **{k: inputs['meta'][k] for k in adapter.TIMELINE_KEYS},
            prepared_directory=str(inputs['prepared']), depth_directory=str(inputs['directory']),
            depth_signature=inputs['depth_meta']['signature'], exo_views=inputs['views'], ego_selections=selections,
            exo_exports=exo_exports, exo_copy_mode='byte-for-byte prepared fisheye and pinhole_crop, native dimensions',
            settings=settings(args), input_sha256=inputs['hashes'], output_sha256=hashes,
            worker_id=args.worker_id, num_workers=args.num_workers, device=args.device,
            worker_partition='sha256(clip key) first 8 bytes, big endian, modulo num_workers'))
        install_stage(stage, destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def existing_fisheye(inputs, destination):
    folders = [f'{ego}/fisheye' for ego in inputs['egos']]
    old = fisheye_refresh.validate_existing(destination, (SCHEMA,),
        dict(prepared_directory=str(inputs['prepared']),
             depth_directory=str(inputs['directory']), depth_signature=inputs['depth_meta']['signature'],
             exo_views=inputs['views'], **{k: inputs['meta'][k] for k in adapter.TIMELINE_KEYS}), folders)
    if set(old['ego_selections']) != set(inputs['egos']):
        raise ValueError('Existing ego cameras differ; use a full render')
    for view in inputs['views']:
        source = adapter.read_json(destination / 'exo' / view / 'projection_source.json')
        if source['image_size_wh'] != list(inputs['sources'][view]['hw'][::-1]):
            raise ValueError('--fisheye-only must retain the saved source grid; keep the original --source-size')
    return old, folders


def render_fisheye_only(inputs, destination, args, fingerprint):
    old, folders = existing_fisheye(inputs, destination)
    if not args.overwrite:
        raise FileExistsError('Use --fisheye-only --overwrite to refresh existing fisheye outputs')
    stage = Path(tempfile.mkdtemp(prefix=f'.{destination.name}.fisheye-', dir=destination.parent))
    try:
        fisheye_refresh.copy_preserved(destination, stage, folders)
        scores = {}
        for ego in inputs['egos']:
            target = inputs['cameras'][ego]['fisheye']
            ego_rgb = save_target(stage, ego, target, inputs['meta'], args)
            scores[ego] = {}
            for view in inputs['views']:
                source = inputs['sources'][view]
                data = load_source(source, inputs['meta']['num_frames'], args)
                scores[ego][view] = render_view(stage / ego / 'fisheye', view, source, data,
                                                target, ego_rgb, inputs['meta'], args)
                del data
        if adapter.collect_hashes(inputs['paths']) != inputs['hashes']:
            raise RuntimeError('Inputs changed while rendering; clip was not installed')
        write_json(stage / 'metadata.json', fisheye_refresh.manifest(
            old, stage, fingerprint, settings(args), scores=scores))
        install_stage(stage, destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.size < 2 or args.size % 2 or args.num_workers < 1 or not 0 <= args.worker_id < args.num_workers
            or args.threads < 1 or (args.source_size is not None and args.source_size < 2)
            or (args.max_clips is not None and args.max_clips < 1)
            or not 1 <= args.min_large_neighbors <= 4):
        parser.error('Invalid output/source size, worker, thread, clip limit, or neighbor count')
    if args.missing_only and args.overwrite:
        parser.error('--missing-only cannot be combined with --overwrite')
    if args.fisheye_only and args.missing_only:
        parser.error('--fisheye-only requires existing outputs; do not combine with --missing-only')
    for name in ('point_radius_source_px', 'dist_thresh_px', 'ego_exclude_radius_448_px', 'ego_outward_feather_px'):
        value = getattr(args, name)
        if not np.isfinite(value) or value < 0 or (name == 'point_radius_source_px' and value == 0):
            parser.error(f'Invalid --{name.replace("_", "-")}')
    for name in ('depth_root', 'pinhole_root', 'output_root'):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    for source in (args.depth_root, args.pinhole_root):
        if args.output_root.is_relative_to(source) or source.is_relative_to(args.output_root):
            parser.error('Projection output must be separate from depth and prepared inputs')
    if not args.dry_run:
        executable = shutil.which(args.ffmpeg)
        if executable is None:
            parser.error(f'FFmpeg not found: {args.ffmpeg}')
        args.ffmpeg = executable
    directories = depth_adapter.discover_clips(args.depth_root, args.clips, args.takes)
    completed = []
    for path in directories:
        m = adapter.read_json(path / 'metadata.json')
        if m.get('schema') in depth_io.SCHEMAS and m.get('complete') is True:
            completed.append(path)
        elif args.clips:
            raise ValueError(f'Not a completed EgoExo depth export: {path}')
    directories = completed if args.max_clips is None else completed[:args.max_clips]
    selected = len(directories)
    if not selected:
        parser.error('No completed EgoExo depth clips match the selection')
    directories = [p for p in directories if depth_adapter.worker_owner(
        str(p.relative_to(args.depth_root)), args.num_workers) == args.worker_id]
    excluded_existing = 0
    if args.missing_only:
        pending = [path for path in directories
                   if not (args.output_root / path.relative_to(args.depth_root)).exists()]
        excluded_existing = len(directories) - len(pending)
        directories = pending
        print(f'Missing-only: excluded {excluded_existing} existing outputs for this worker (not validated)', flush=True)
    cv2.setNumThreads(args.threads)
    torch.set_num_threads(args.threads)
    code = code_hashes()
    summary = dict(selected=selected, assigned=len(directories), excluded_existing=excluded_existing,
                   saved=0, skipped=0, validated=0, failures=[])
    print(f'Worker {args.worker_id}/{args.num_workers}: {len(directories)} of {selected} completed clips', flush=True)
    with ExitStack() as stack:
        if not args.dry_run:
            stack.enter_context(output_lock(args.output_root / '.projection.lock', shared=True))
            stack.enter_context(output_lock(args.output_root / f'.worker_{args.worker_id:03d}_of_{args.num_workers:03d}.lock'))
        for directory in tqdm(directories, desc=f'EgoExo projection worker {args.worker_id}',
                              unit='clip', disable=args.no_progress):
            key = str(directory.relative_to(args.depth_root))
            destination = args.output_root / key
            try:
                lock = nullcontext() if args.dry_run else output_lock(destination.parent / f'.{destination.name}.projection.lock')
                with lock:
                    if args.missing_only and destination.exists():
                        summary['skipped'] += 1
                        print(f'Output appeared after selection; skipping without validation: {key}', flush=True)
                        continue
                    inputs = adapter.load_inputs(directory, args.pinhole_root, args.size, args.source_size)
                    fingerprint = signature(inputs, args, code)
                    if args.fisheye_only:
                        existing_fisheye(inputs, destination)
                    if args.dry_run:
                        summary['validated'] += 1
                        print(f'Validated {key}: {len(inputs["views"])} exos, {inputs["meta"]["num_frames"]} frames', flush=True)
                    elif args.resume and (fisheye_refresh.can_resume(destination, fingerprint)
                                          if args.fisheye_only else can_resume(destination, fingerprint)):
                        summary['skipped'] += 1
                        print(f'Verified existing output: {key}', flush=True)
                    else:
                        render_clip(inputs, destination, args, fingerprint)
                        summary['saved'] += 1
                        print(f'Saved {destination}', flush=True)
            except Exception as error:
                summary['failures'].append(dict(clip=key, error=str(error)))
                traceback.print_exc()
                if not args.continue_on_error:
                    raise
            finally:
                if not args.dry_run:
                    name = ('batch_summary.json' if args.num_workers == 1 else
                            f'batch_summary.worker_{args.worker_id:03d}_of_{args.num_workers:03d}.json')
                    temporary = args.output_root / (name + '.tmp')
                    write_json(temporary, summary)
                    temporary.replace(args.output_root / name)
    print(json.dumps(summary, indent=2), flush=True)
    return int(bool(summary['failures']))


if __name__ == '__main__':
    raise SystemExit(main())
