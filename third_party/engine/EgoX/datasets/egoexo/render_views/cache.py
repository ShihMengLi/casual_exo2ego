"""Adopt known legacy presets and validate outputs produced by this renderer."""

from pathlib import Path
import hashlib
import json

import numpy as np

from .data import read_json, video_info, identity, digest
from .renderers import BODY_STYLE, LATTICE_STYLE, PROJECTION_STYLE, REPO, background_color, body_style


def equal_camera(a, b):
    if a.model != b.model or a.wh != b.wh or not np.array_equal(a.frames, b.frames):
        return False
    if not np.isclose(a.fps, b.fps):
        return False
    for x, y in [(a.K, b.K), (a.E, b.E), (a.distortion, b.distortion), (a.max_angle, b.max_angle)]:
        if x.shape != y.shape or not np.allclose(x, y, atol=1e-6, rtol=1e-8):
            return False
    return ((a.support is None and b.support is None) or
            (a.support is not None and b.support is not None and np.array_equal(a.support, b.support)))


def legacy_paths(clip, preset, kind, exo):
    if kind == 'rgb':
        return dict(video=clip.prepared/clip.ego/preset/'video.mp4')
    if kind == 'body4d':
        root = clip.folder('body4d/results')/clip.ego/f'from_{exo}'/'render'
        return dict(video=root/preset/'ego_body.mp4', transforms=root/'fisheye/extrinsics.txt')
    if kind == 'smplh':
        return dict(video=clip.folder('smplx_rendering/results_quad_wireframe')/clip.ego/preset/'body.mp4')
    if kind == 'lattice':
        return dict(video=clip.folder('lattice_representation/results')/clip.ego/preset/'lattice.mp4')
    root = clip.folder('exo_depth_alignment/results')/clip.ego/preset
    return dict(video=root/f'ego_prior_from_{exo}.mp4', masks=root/f'valid_mask_from_{exo}.npz')


def legacy_size(clip, preset, kind, exo):
    path = legacy_paths(clip, preset, kind, exo)['video']
    if path.is_file():
        try:
            return video_info(path, n=len(clip.frames), fps=clip.meta['fps'])[0]
        except ValueError:
            pass
    return (448, 448) if kind in ('body4d', 'smplh', 'projection') else clip.camera(clip.ego, preset).wh


def legacy_match(clip, preset, kind, exo, target, args):
    """Legacy minimal exports have no uniform recipe hash; record the evidence used.

    Only named, unchanged presets are eligible. Body4D's compact export omitted
    render settings; its fixed historical style is an explicit legacy contract.
    New output caches always have complete recipe and artifact checksums.
    """
    if args.no_reuse or preset is None or kind == 'projection' and (
            args.coordinates or args.depth != 'aligned'):
        return None, 'legacy reuse disabled or request needs new data'
    style = body_style(args, kind) if kind in ('body4d', 'smplh') else LATTICE_STYLE if kind == 'lattice' else {}
    if kind == 'body4d' and not style['no_hands']:
        return None, 'historical Body4D exports exclude hands'
    if style.get('smooth_sigma_px', 0):
        return None, 'native-resolution smoothing differs from the historical export'
    legacy_background = (255, 255, 255) if kind in ('body4d', 'smplh') else (0, 0, 0)
    if background_color(args, kind) != legacy_background:
        return None, 'background differs from the historical export'
    if kind == 'rgb' and preset == 'fisheye':
        # The source preserves pixels outside calibrated support. Apply the
        # requested solid background even when it comes from a default.
        return None, 'solid background requires masking the recorded fisheye RGB'
    paths = legacy_paths(clip, preset, kind, exo)
    if not all(path.is_file() for path in paths.values()):
        return None, 'legacy output missing'
    try:
        wh, _, _ = video_info(paths['video'], n=target.n, fps=target.fps)
        expected = clip.camera(clip.ego, preset).resized(wh)
        if not equal_camera(target, expected):
            return None, 'camera or resolution differs'
        evidence = ['video dimensions/frame count/FPS', 'unchanged named lens preset and retained calibration']
        if kind == 'lattice':
            meta = read_json(clip.folder('lattice_representation/results')/'render_metadata.json')
            expected_style = json.loads(json.dumps(LATTICE_STYLE))
            if not meta.get('complete') or any(meta['settings'].get(k) != v for k, v in expected_style.items()):
                return None, 'lattice style differs'
            for rel, checksum in meta['source_sha256'].items():
                # RGB pixels do not define the lattice. Its camera hashes do.
                if rel.endswith('.mp4'):
                    continue
                if digest(clip.prepared/rel) != checksum:
                    return None, 'lattice source camera changed'
            expected_hash = meta['outputs'][f'{clip.ego}/{preset}']['video_sha256']
            if digest(paths['video']) != expected_hash:
                return None, 'lattice video checksum differs'
            evidence.append('saved camera/video SHA-256 and lattice style')
        elif kind == 'smplh':
            meta = read_json(clip.folder('smplx_rendering/results_quad_wireframe')/'metadata.json')
            cam = meta['cameras'][f'{clip.ego}/{preset}']
            if (not meta.get('complete') or meta['source_frame_numbers'] != target.frames.tolist()
                    or clip.smplh_path().resolve() != Path(meta['body']['source']).resolve()
                    or not np.allclose(cam['intrinsics'], target.K, atol=1e-6)
                    or meta['rendering']['style'] != BODY_STYLE['style']
                    or meta['rendering']['wire_width_px'] != BODY_STYLE['wire_width']
                    or meta['rendering']['antialias_scale'] != BODY_STYLE['antialias_scale']
                    or meta['rendering']['wire_color_rgb'] != list(BODY_STYLE['wire_color'])
                    or cam['mesh']['hands_rendered'] != (not style['no_hands'])):
                return None, 'SMPL-H camera/style differs'
            evidence.append('SMPL-H camera matrix, source timeline and render style')
        elif kind == 'body4d':
            human, transforms = clip.body4d_paths(exo)
            with np.load(human, allow_pickle=False) as data:
                if not np.array_equal(data['source_frame_numbers'], target.frames):
                    return None, 'Body4D timeline differs'
            E = np.loadtxt(transforms).reshape(target.n, 4, 4)
            if not np.isfinite(E).all() or not np.allclose(E[:, 3], [0, 0, 0, 1]):
                return None, 'Body4D virtual transforms invalid'
            evidence.append('Body4D timeline/virtual transforms; compact export uses historical fixed body style')
        elif kind == 'projection':
            folder = paths['video'].parent
            meta = read_json(folder/f'metadata_from_{exo}.json')
            cam = read_json(folder/'metadata.json')
            if (not meta.get('complete') or meta.get('condition') != 'aligned_depth'
                    or meta['source_frame_numbers'] != target.frames.tolist()
                    or cam['image_size_wh'] != list(target.wh)
                    or meta.get('source_view') != exo
                    or any(meta['settings'].get(k, v) != v for k, v in PROJECTION_STYLE.items())):
                return None, 'projection camera/style differs'
            _, _, depth_meta = clip.depth_source(exo, 'aligned')
            if not np.isclose(meta['clip_depth_divisor'], depth_meta['clip_depth_divisor']):
                return None, 'aligned depth scale differs'
            with np.load(paths['masks'], allow_pickle=False) as masks:
                if masks['valid_mask'].shape != (target.n, *target.wh[::-1]):
                    return None, 'projection coverage shape differs'
                if 'source_frame_numbers' in masks and not np.array_equal(masks['source_frame_numbers'], target.frames):
                    return None, 'projection coverage timeline differs'
            evidence.append('aligned projection metadata, selected exo and coverage dimensions')
        return dict(status='reused_existing', files={k: str(v.resolve()) for k, v in paths.items()},
                    validation=evidence, legacy_recipe_verified=False), None
    except (ValueError, OSError, KeyError, TypeError) as exc:
        return None, f'legacy validation failed: {exc}'


def legacy_snapshot(clip, kind, exo, args, entry):
    """Record adoption evidence so later input/artifact edits cannot be re-adopted silently."""
    paths, _ = dependencies(clip, kind, exo, args)
    snapshot = {'inputs': [identity(p) for p in paths if p.is_file()],
                'outputs': {k: dict(identity(v), sha256=digest(v)) for k, v in entry['files'].items()}}
    video = entry['files']['video']
    key = hashlib.sha256(video.encode()).hexdigest()
    ledger = args.output_root/'.legacy_adoptions'/f'{key}.json'
    if ledger.is_file() and read_json(ledger) != snapshot:
        return None, ledger, snapshot
    entry['adoption_fingerprint'] = key
    return entry, ledger, snapshot


def dependencies(clip, kind, exo, args):
    """Collect prerequisites without loading CUDA, body assets or depth arrays."""
    paths = set(clip.prepared.rglob('*.json')) | set(clip.prepared.rglob('*.txt')) | set(clip.prepared.rglob('*.png'))
    if kind in ('body4d', 'projection'):
        selection = clip.folder('exo_depth_alignment/results')
        paths.update(p for p in (selection/'metadata.json', selection/clip.ego/'selection.json') if p.is_file())
    if kind == 'rgb':
        paths.add(clip.prepared/clip.ego/'fisheye/video.mp4')
    elif kind == 'body4d':
        paths.update(clip.body4d_inputs(exo))
        paths.update([REPO/'sam_body4d/body_models/smplx/SMPLX_NEUTRAL.npz',
                      REPO/'sam_body4d/body_models/smplx_vert_segmentation.json'])
    elif kind == 'smplh':
        human = clip.smplh_path()
        if human is None:
            return [], 'No native SMPL-H source; supply --human-root'
        paths.update([human, REPO/'smplfitter/body_models/smplh16/male/model.npz',
            REPO/'sam_body4d/body_models/smplx/SMPLX_NEUTRAL.npz',
            REPO/'sam_body4d/body_models/smpl_vert_segmentation.json',
            REPO/'sam_body4d/body_models/smplx_vert_segmentation.json',
            REPO/'sam_body4d/body_models/model_transfer/smplx2smplh_deftrafo_setup.pkl'])
    elif kind == 'projection':
        try:
            folder, _, meta = clip.depth_source(exo, args.depth)
        except FileNotFoundError as exc:
            return [], str(exc)
        # depth_source tracks both legacy sidecars and compact referenced inputs.
        paths.update(clip.depth_input_paths(exo, args.depth))
        rectified = clip.prepared/exo/'pinhole_crop/video.mp4'
        paths.add(rectified if rectified.is_file() else clip.prepared/exo/'fisheye/video.mp4')
        reference = clip.folder('depth_estimation/results_multi_exo_pi3x')/exo/'metadata.json'
        if reference.is_file():
            paths.add(reference)
    missing = [str(p) for p in sorted(paths) if not p.is_file()]
    return sorted(paths), ('Missing retained inputs: '+', '.join(missing)) if missing else None


def generated_match(folder, recipe):
    path = folder/'artifact.json'
    if not path.is_file():
        return None
    try:
        record = read_json(path)
        if record['recipe'] != recipe or not record.get('complete'):
            return None
        for name, entry in record['files'].items():
            p = folder/entry['name']
            if Path(entry['name']).name != entry['name'] or not p.is_file() or digest(p) != entry['sha256']:
                return None
        return dict(status='reused_generated', files={k: str((folder/v['name']).resolve())
                    for k, v in record['files'].items()}, validation=['recipe and artifact SHA-256'])
    except (ValueError, OSError, KeyError):
        return None
