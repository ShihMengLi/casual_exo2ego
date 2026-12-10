#!/usr/bin/env python3
"""Reuse or render EgoExo derived views from retained RGB, cameras and geometry."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from EgoX.datasets.egoexo.render_views.camera import CameraSequence, custom_camera, transition_camera
from EgoX.datasets.egoexo.render_views.animation import random_camera, motion_options
from EgoX.datasets.egoexo.render_views.data import (
    Clip, PRESETS, read_json, digest, identity, transition_support_source,
)
from EgoX.datasets.egoexo.render_views.cache import legacy_match, legacy_size, dependencies, generated_match, legacy_snapshot
from EgoX.datasets.egoexo.render_views.masks import save_camera_support, SCHEMA as MASK_SCHEMA
from EgoX.datasets.egoexo.render_views.smplh_policy import skipped_smplh, POLICY as SMPLH_POLICY
from EgoX.datasets.egoexo.render_views.ray_maps import RayMapCache
from EgoX.datasets.egoexo.render_views.renderers import (
    Resources, render, LATTICE_STYLE, PROJECTION_STYLE, background_color, body_style,
)


DEFAULT_ROOT = Path('data/egoexo_56frames')
OUTPUTS = ('rgb', 'body4d', 'smplh', 'lattice', 'projection')


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.'+path.name,
                                     suffix='.tmp', delete=False) as stream:
        name = stream.name
        try:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        except BaseException:
            Path(name).unlink(missing_ok=True)
            raise
    os.replace(name, path)


def code_signature():
    paths = set(Path(__file__).parent.glob('*.py'))
    for rel in ['EgoX/datasets/egoexo/body4d', 'EgoX/datasets/egoexo/smplx_rendering',
                'EgoX/datasets/egoexo/depth_estimation',
                'EgoX/datasets/egohtr/smplx_rendering', 'EgoX/datasets/egohtr/ego_projection',
                'EgoX/datasets/egohtr/depth_estimation', 'human_model_colorization',
                'EgoX/exo_mannequin', 'render_utils', 'EgoX/lattice_representation']:
        paths.update((REPO/rel).glob('*.py'))
    paths.add(REPO/'EgoX/lattice_representation/lattice.frag')
    paths.add(REPO/'EgoX/datasets/egohtr/fisheye_camera.py')
    return hashlib.sha256(json.dumps({str(p.relative_to(REPO)): digest(p) for p in sorted(paths)},
                                     sort_keys=True).encode()).hexdigest()


def profiles(args):
    if args.camera_config:
        data = read_json(args.camera_config)
        if not isinstance(data, dict) or set(data) != {'cameras'} or not isinstance(data['cameras'], list):
            raise ValueError('Camera config must be {"cameras": [...]}')
        specs = data['cameras']
    else:
        specs = [dict(name=p, base=p) for p in args.presets]
    names = []
    for spec in specs:
        name = spec.get('name', '')
        if not name or name.startswith('.') or Path(name).name != name or spec.get('base') not in PRESETS:
            raise ValueError('Each camera needs a local name and base fisheye/pinhole_crop/pinhole_full')
        if 'transition_to' in spec:
            if ({spec['base'], spec['transition_to']} != {'fisheye', 'pinhole_crop'}
                    or set(spec)-{'name', 'base', 'transition_to', 'image_size'}):
                raise ValueError('Transitions require fisheye <-> pinhole_crop, with only name/base/transition_to/image_size')
        if 'random_motion' in spec:
            if spec['base'] != 'fisheye' or set(spec)-{'name', 'base', 'image_size', 'random_motion'}:
                raise ValueError('Random motion requires base=fisheye and only name/base/image_size/random_motion')
            motion_options(spec['random_motion'])
        names.append(name)
    if len(set(names)) != len(names) or not specs:
        raise ValueError('Camera names must be unique and nonempty')
    return specs


def requested_camera(clip, spec, kind, exo, args):
    reference_root = getattr(args, 'camera_reference_root', None)
    if reference_root is not None:
        path = Path(reference_root)/clip.key/clip.ego/spec['name']/'manifest.json'
        reference = read_json(path)
        entry = reference['outputs'][kind]
        archive = Path(entry['files']['camera'])
        target = CameraSequence.load(archive)
        if (reference['clip'] != clip.key or reference['camera_request'] != spec
                or target.signature() != entry['camera_signature']
                or not np.array_equal(target.frames, clip.frames)
                or not np.isclose(target.fps, clip.meta['fps'])
                or args.image_size and tuple(args.image_size) != target.wh):
            raise ValueError(f'Reference camera disagrees with request: {path}')
        clip.add(path, archive)
        return target, None
    base = clip.camera(clip.ego, spec['base'])
    preset = spec['base'] if set(spec) == {'name', 'base'} else None
    if args.camera_config:
        # Config files have one concrete canvas for every requested output.
        config = dict(spec)
        if args.image_size:
            config['image_size'] = args.image_size
        size = config.get('image_size', base.wh)
        if 'random_motion' in spec:
            return random_camera(base, size, spec['random_motion'], clip.key), None
        if 'transition_to' in spec:
            end = clip.camera(clip.ego, spec['transition_to'])
            return transition_camera(base, end, size), None
        if set(config) <= {'name', 'base', 'image_size'}:
            # An unchanged preset keeps its original calibrated support too.
            return base.resized(size), spec['base']
        return custom_camera(base, config), None
    size = args.image_size or legacy_size(clip, preset, kind, exo)
    return base.resized(size), preset


def make_recipe(kind, target, paths, args, code, exo):
    inputs = []
    for path in paths:
        value = identity(path)
        if path.suffix in ('.json', '.txt', '.png') or path.name in ('masks.npz', 'camera_inputs.npz'):
            value['sha256'] = digest(path)
        inputs.append(value)
    return dict(schema='egoexo_render_views_recipe_v1', output=kind, camera=target.signature(),
                inputs=inputs, implementation=code,
                exo=exo if kind in ('body4d', 'projection') else None,
                depth=args.depth if kind == 'projection' else None,
                coordinates=args.coordinates if kind == 'projection' else False,
                background_rgb=list(background_color(args, kind)),
                ray_backend=args.ray_backend,
                settings=body_style(args, kind) if kind in ('body4d', 'smplh') else
                    LATTICE_STYLE if kind == 'lattice' else PROJECTION_STYLE if kind == 'projection' else {},
                encoding=dict(codec='libx264', crf=18, preset='fast', pixel_format='yuv420p'))


def generate(kind, clip, camera, destination, recipe, args, resources, exo):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent/f'.{destination.name}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # A concurrent worker may have completed the exact request.
        existing = None if args.no_reuse else generated_match(destination, recipe)
        if existing:
            return existing
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix='.render-') as temporary:
            stage = Path(temporary)
            files = render(kind, clip, camera, stage, args, resources, exo)
            camera_path = stage/'camera.npz'; camera.save(camera_path)
            files['camera'] = camera_path
            record = dict(complete=True, recipe=recipe,
                files={key: dict(name=path.name, sha256=digest(path), size=path.stat().st_size)
                       for key, path in files.items()})
            write_json(stage/'artifact.json', record)
            # Only this tool's content-addressed destination may be replaced.
            # Keep old output intact until all new files have passed validation.
            backup = destination.with_name(destination.name+'.previous')
            if backup.exists():
                raise FileExistsError(f'Unresolved interrupted replacement: {backup}')
            if destination.exists():
                destination.rename(backup)
            try:
                stage.rename(destination)
            except BaseException:
                if backup.exists():
                    backup.rename(destination)
                raise
            if backup.exists():
                shutil.rmtree(backup)
        return dict(status='generated', files={key: str((destination/path.name).resolve()) for key, path in files.items()},
                    validation=['fully decoded video', 'recipe and artifact SHA-256'])


def process_clip(key, args, specs, code, resources):
    clip = Clip(args.dataset_root, key, args.ego, args.human_root)
    ray_maps = RayMapCache(args.device, args.ray_backend)
    exo = clip.selected_exo(args.exo) if {'body4d', 'projection'} & set(args.outputs) else None
    smplh_skip = skipped_smplh(clip) if 'smplh' in args.outputs else None
    results = []
    for spec in specs:
        entries = {}; support_files = {}
        profile_folder = args.output_root/key/args.ego/spec['name']
        for kind in args.outputs:
            target, preset = requested_camera(clip, spec, kind, exo, args)
            target.ray_maps = ray_maps
            if kind == 'smplh' and smplh_skip is not None:
                entry, miss = dict(smplh_skip), None
            else:
                entry, miss = legacy_match(clip, preset, kind, exo, target, args)
            if entry is not None and entry['status'] == 'reused_existing':
                entry, ledger, snapshot = legacy_snapshot(clip, kind, exo, args, entry)
                if entry is None:
                    miss = 'legacy inputs or outputs changed since adoption'
                elif not args.dry_run:
                    write_json(ledger, snapshot)
            if entry is None:
                paths, unavailable = dependencies(clip, kind, exo, args)
                if unavailable:
                    entry = dict(status='unavailable', reason=unavailable)
                    if args.require_all:
                        raise FileNotFoundError(f'{key}/{kind}: {unavailable}')
                else:
                    # JSON canonicalization keeps tuple-valued styles identical after reload.
                    recipe = json.loads(json.dumps(make_recipe(kind, target, paths, args, code, exo), sort_keys=True))
                    fingerprint = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:24]
                    destination = args.output_root/key/args.ego/spec['name']/kind/fingerprint
                    entry = None if args.no_reuse else generated_match(destination, recipe)
                    if entry is None:
                        if args.dry_run:
                            entry = dict(status='would_generate', directory=str(destination), reason=miss)
                        else:
                            print(f'Rendering {key}/{spec["name"]}/{kind} {target.wh}', flush=True)
                            entry = generate(kind, clip, target, destination, recipe, args, resources, exo)
            # Transitions intersect target support with recorded fisheye support,
            # exactly as RGB does. Body/depth observations do not affect this mask.
            support_source = transition_support_source(clip, target)
            if 'files' in entry:
                entry['files'].pop('masks', None)
                if not args.dry_run:
                    signature = target.signature()
                    if signature not in support_files:
                        support_files[signature] = save_camera_support(
                            profile_folder/'camera_support', target, support_source)
                    entry['files']['camera_support'] = str(support_files[signature].resolve())
                entry['mask_encoding'] = MASK_SCHEMA
            entry.update(image_size_wh=list(target.wh), camera_model=target.model,
                         camera_signature=target.signature(), num_frames=target.n, fps=target.fps)
            entry['camera_support_policy'] = ('source_fisheye_intersection_v1' if support_source is not None
                                              else 'target_lens_v1')
            entry['background_rgb'] = list(background_color(args, kind))
            entry['background_policy'] = 'solid'
            if kind in ('smplh', 'body4d') and 'files' in entry:
                entry['hands_rendered'] = bool(getattr(args, kind + '_hands', False))
            if kind == 'body4d':
                entry['pose_convention'] = 'retained independent Body4D geometry-to-virtual-ego transform'
                if 'files' in entry:
                    _, saved_transform = clip.body4d_paths(exo)
                    entry['transform_source'] = ('saved_render_extrinsics' if saved_transform.is_file()
                        else 'reconstructed_left_eye_zero_offset_with_recorded_aria_rotation')
            else:
                entry['pose_convention'] = 'retained recorded world-to-camera'
            entries[kind] = entry
            print(f'{key}/{spec["name"]}/{kind}: {entry["status"]}', flush=True)
        record = dict(schema='egoexo_render_views_manifest_v2', clip=key, ego=clip.ego,
                      camera_request=spec, image_size_override=args.image_size,
                      requested_background_rgb=args.background_color,
                      output_background_overrides={k: getattr(args, f'{k}_background_color')
                          for k in OUTPUTS if getattr(args, f'{k}_background_color') is not None},
                      source_frame_numbers=clip.frames.tolist(), fps=clip.meta['fps'],
                      outputs=entries, selected_exo=exo,
                      smplh_policy=SMPLH_POLICY if 'smplh' in args.outputs else None,
                      complete=all(e['status'] not in ('would_generate', 'unavailable', 'skipped') for e in entries.values()))
        if not args.dry_run:
            path = args.output_root/key/args.ego/spec['name']/'manifest.json'
            if target.animation is not None:
                record['camera_animation'] = target.animation
            write_json(path, record)
            print(f'Manifest: {path}', flush=True)
        results.append(record)
    return results


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--output-root', type=Path)
    select = p.add_mutually_exclusive_group(required=True)
    select.add_argument('--clips', nargs='+', help='TAKE/START_END keys')
    select.add_argument('--all-clips', action='store_true')
    p.add_argument('--max-clips', type=int)
    camera = p.add_mutually_exclusive_group()
    camera.add_argument('--presets', nargs='+', choices=PRESETS, default=list(PRESETS))
    camera.add_argument('--camera-config', type=Path, help='JSON camera sequences; see examples/')
    p.add_argument('--camera-reference-root', type=Path,
                   help='Replay camera archives from matching existing manifests exactly')
    p.add_argument('--image-size', type=int, nargs=2, metavar=('WIDTH', 'HEIGHT'),
                   help='Common output canvas; omitted presets reuse each modality at its native resolution')
    p.add_argument('--outputs', nargs='+', choices=OUTPUTS, default=list(OUTPUTS))
    p.add_argument('--smplh-hands', action='store_true',
                   help='Include hands/fingers in native SMPL-H; default removes/caps hands')
    p.add_argument('--body4d-hands', action='store_true',
                   help='Retain saved Body4D finger poses and hand geometry; keep ego head/neck removed')
    p.add_argument('--background-color', type=int, nargs=3, metavar=('R', 'G', 'B'),
                   help='Override every background with RGB bytes; per-output options take precedence')
    for kind in OUTPUTS:
        p.add_argument(f'--{kind}-background-color', type=int, nargs=3, metavar=('R', 'G', 'B'),
                       help=f'Override {kind} background. Defaults: magenta projection, white bodies, black RGB/lattice')
    p.add_argument('--ego', default='ego_aria01')
    p.add_argument('--exo', help='Default: reuse saved selected exo; no camera ranking or inference')
    p.add_argument('--depth', choices=('aligned', 'reference'), default='aligned')
    p.add_argument('--human-root', type=Path,
                   default=Path('data/egoexo/egoexo4d_hm'))
    p.add_argument('--coordinates', action='store_true', help='Save exo depth-grid pixels projected into the target')
    p.add_argument('--no-reuse', action='store_true', help='Render anew from retained data')
    p.add_argument('--require-all', action='store_true', help='Fail if requested geometry is unavailable')
    p.add_argument('--dry-run', action='store_true', help='Resolve/validate inputs without GPU work or writes')
    p.add_argument('--continue-on-error', action='store_true')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--ray-backend', choices=('auto', 'cpu', 'cuda'), default='auto',
                   help='Camera lens inversion: auto uses CUDA with a CUDA device, otherwise NumPy CPU')
    p.add_argument('--ffmpeg', default='/sw/contrib/forsyth-src/ffmpeg/bin/ffmpeg')
    p.add_argument('--num-workers', type=int, default=1)
    p.add_argument('--worker-id', type=int, default=0)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.dataset_root = args.dataset_root.expanduser().resolve()
    args.output_root = (args.output_root or args.dataset_root/'render_views/results').expanduser().resolve()
    protected = [args.dataset_root/s for s in ('pinhole_rectification', 'depth_estimation',
                  'exo_depth_alignment', 'body4d', 'smplx_rendering', 'lattice_representation')]
    if any(args.output_root == path or path in args.output_root.parents or args.output_root in path.parents
           for path in protected):
        raise ValueError('Output must be separate from all retained input/render directories')
    if args.image_size and any(v < 2 or v % 2 for v in args.image_size):
        raise ValueError('--image-size requires even dimensions >= 2')
    for flag in ['background_color', *(f'{kind}_background_color' for kind in OUTPUTS)]:
        value = getattr(args, flag)
        if value is not None and any(v < 0 or v > 255 for v in value):
            raise ValueError(f'--{flag.replace("_", "-")} requires three RGB integers in 0..255')
    if args.num_workers < 1 or not 0 <= args.worker_id < args.num_workers:
        raise ValueError('Invalid worker partition')
    if args.max_clips is not None and args.max_clips < 1:
        raise ValueError('--max-clips must be positive')
    specs = profiles(args)
    keys = sorted(set(args.clips)) if args.clips else sorted(str(p.parent.relative_to(args.dataset_root/'pinhole_rectification/results'))
        for p in (args.dataset_root/'pinhole_rectification/results').glob('*/*/metadata.json'))
    if not keys:
        raise ValueError('No selected clips')
    if args.max_clips:
        keys = keys[:args.max_clips]
    keys = [key for key in keys if int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')
            % args.num_workers == args.worker_id]
    code, resources = code_signature(), Resources(args.device, smplh_hands=args.smplh_hands,
                                                 body4d_hands=args.body4d_hands)
    results = []; errors = []
    for key in keys:
        try:
            results.extend(process_clip(key, args, specs, code, resources))
        except Exception as exc:
            if not args.continue_on_error:
                raise
            print(f'FAILED {key}: {exc}', file=sys.stderr, flush=True)
            errors.append(dict(clip=key, error=str(exc)))
    summary = dict(counts=dict(Counter(e['status'] for r in results for e in r['outputs'].values())), errors=errors)
    print(json.dumps(summary, indent=2), flush=True)
    return 1 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
