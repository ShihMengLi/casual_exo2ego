"""Render one cached ARCTIC/H2O ego body, optionally retaining articulated hands.

Reuse the recorded geometry, camera and harmonic quad-wireframe style. Head and
neck remain removed. Outputs are separate from the original render cache.
Run from Pi3 with: python -m render_utils.preview_cached_body --help
"""
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

from EgoX.datasets.arctic.smplx_rendering import adapter, body
from EgoX.datasets.egoexo.smplx_rendering.body import build_display_mesh
from EgoX.datasets.egohtr.smplx_rendering import geometry, render as shared
from mamma.h2o_upper_body import hand_conditioning_io as io
from mamma.h2o_upper_body.data import ROOT, sha256

SCHEMA = 'cached_body_preview_v1'
BODY_OUTPUT = Path('smplx_rendering/results_quad_wireframe')
COLOR_MODEL = ROOT / 'sam_body4d/body_models/smplx/SMPLX_NEUTRAL.npz'
SEGMENTATION = ROOT / 'sam_body4d/body_models/smplx_vert_segmentation.json'


class Inputs:
    def __init__(self):
        self.hashes = {}

    def track(self, path, expected=None):
        path = Path(path).resolve()
        checksum = sha256(path)
        io.require(expected is None or checksum == expected, f'Input checksum mismatch: {path}')
        self.hashes[str(path)] = checksum
        return path

    def reference(self, folder, ref):
        return self.track(folder / ref['path'], ref['sha256'])

    def verify(self):
        for path, checksum in self.hashes.items():
            io.require(sha256(Path(path)) == checksum, f'Input changed during rendering: {path}')


class ArcticBody(body.BodyAssets):
    """Same personalized SMPL-X reconstruction and neutral display topology."""
    def __init__(self, model_path, exported, gender, colors, device, include_hands):
        import smplx

        self.torch, self.device = torch, device
        self.model = smplx.create(str(model_path), model_type='smplx', gender=gender, ext='npz',
            v_template=exported['smplx_v_template'], use_pca=False,
            flat_hand_mean=True, use_face_contour=False).eval().to(device)
        faces = np.asarray(self.model.faces)
        io.require(np.array_equal(faces, exported['smplx_faces'])
                   and np.array_equal(faces, colors['faces'])
                   and np.array_equal(self.model.parents.cpu().numpy(), exported['smplx_parents']),
                   'Personalized SMPL-X topology differs from cached assets')
        with np.load(COLOR_MODEL, allow_pickle=False) as reference:
            self.display = build_display_mesh(faces, reference['v_template'], colors['colors'],
                colors['segments'], 'quad-wireframe', view='ego', no_hands=not include_hands)


def arctic_geometry(rgb, camera_meta, recipe, colors, inputs, args):
    annotations = adapter.load_npz(inputs.track(rgb / 'smplx.npz', camera_meta['output_sha256']['smplx.npz']))
    exported = adapter.load_npz(inputs.reference(rgb, camera_meta['models']))
    adapter.validate_body(annotations, exported, camera_meta)
    gender = str(annotations['gender'])
    candidates = [Path(p) for p in recipe['models'] if Path(p).name == f'SMPLX_{gender.upper()}.npz']
    io.require(len(candidates) == 1, 'Expected one recorded gender-specific SMPL-X model')
    model_path = inputs.track(candidates[0], recipe['models'][str(candidates[0])])
    assets = ArcticBody(model_path, exported, gender, colors, args.device, args.include_hands)
    vertices, error = assets.reconstruct(annotations, camera_meta['num_frames'])
    return vertices, assets.display, dict(model_type='smplx', gender=gender,
        personalized_template=True, hand_source='integrated_smplx', joint_reconstruction_max_error_m=error)


def h2o_geometry(source, original, colors, inputs, args):
    from mamma.h2o_upper_body.parameters import load_reconstruction, model_fingerprints
    from mamma.h2o_upper_body.fit import load_models, LEG_JOINTS

    archive = inputs.reference(source, original['reconstruction'])
    validation = io.read(inputs.track(archive.with_name('validation.json')))
    io.require(validation['passed'], 'Source H2O reconstruction did not pass validation')
    inputs.track(archive, validation['artifact_sha256']['reconstruction.npz'])
    for ref in model_fingerprints().values():
        inputs.track(ROOT / ref['path'], ref['sha256'])
    rec = load_reconstruction(archive, args.device)
    io.require(np.array_equal(rec['frame_ids'], original['source_frame_numbers']), 'H2O body timeline differs')
    model, _, _ = load_models(1, 'cpu')
    io.require(np.array_equal(model.faces, colors['faces']), 'Color/body topology differs')
    display = build_display_mesh(rec['upper_faces'], model.v_template.numpy(), colors['colors'],
        colors['segments'], 'quad-wireframe', view='ego', no_hands=not args.include_hands)
    lower_ids = np.flatnonzero(np.isin(model.lbs_weights.numpy().argmax(1), [0] + LEG_JOINTS))
    io.require(not np.isin(display.faces, lower_ids).any(), 'Unestimated lower body survived display cut')
    hand_ids = rec['hand_vertex_ids']
    if args.include_hands:
        io.require(np.isin(hand_ids, np.unique(display.faces)).all(), 'Display cut removed MANO hand vertices')
        native_faces = rec['upper_faces'][np.isin(rec['upper_faces'], hand_ids).all(1)]
        displayed = {tuple(f) for f in display.faces}
        io.require(all(tuple(f) in displayed for f in native_faces), 'Display cut changed native MANO triangles')
    else:
        io.require(not np.isin(display.faces, hand_ids).any(), 'Hand vertices survived display cut')
    np.testing.assert_array_equal(rec['vertices_world'][:, hand_ids], rec['mano_vertices_world'].reshape(len(rec['frame_ids']), -1, 3))
    display.selection.update(legs_rendered=False, pelvis_rendered=False,
        cut_policy='Remove head/neck and unestimated pelvis/legs; '
                   + ('retain original MANO hands; cap remaining cuts' if args.include_hands
                      else 'remove hands/fingers and cap all cuts'))
    return rec['vertices_world'], display, dict(model_type='smplx_locked_head',
        hand_source='original_annotated_mano', legs_rendered=False, pelvis_rendered=False,
        mano_max_vertex_error_m=0.0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--clip', required=True, help='Cached SEQUENCE/START_END identity')
    parser.add_argument('--output-root', type=Path, required=True, help='Separate preview root')
    parser.add_argument('--include-hands', action='store_true')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--ffmpeg', default='/sw/contrib/forsyth-src/ffmpeg/bin/ffmpeg')
    parser.add_argument('--ffprobe', default='/sw/contrib/forsyth-src/ffmpeg/bin/ffprobe')
    args = parser.parse_args(argv)
    args.dataset_root, args.output_root = args.dataset_root.resolve(), args.output_root.resolve()
    clip = Path(args.clip)
    io.require(not clip.is_absolute() and len(clip.parts) == 2 and '..' not in clip.parts, 'Invalid clip identity')
    io.require(not args.output_root.is_relative_to(args.dataset_root), 'Use a preview root outside the dataset cache')
    torch.set_num_threads(2)
    source = args.dataset_root / BODY_OUTPUT / clip
    destination = args.output_root / args.dataset_root.name / clip
    inputs = Inputs()
    original = io.read(inputs.track(source / 'metadata.json'))
    io.require(original.get('complete') and original['clip'] == args.clip, 'Incomplete or mismatched source render')
    is_arctic = original['schema'] == 'arctic_cached_render_v2'
    io.require(is_arctic or original['schema'] == 'h2o_upper_body_quad_wireframe_v1', 'Unsupported dataset')
    camera_path = inputs.reference(source, original['camera_metadata'])
    rgb, camera_meta = camera_path.parent, io.read(camera_path)
    recipe = io.read(inputs.reference(source, original['recipe_reference'])) if is_arctic else original['recipe']
    # Pin the same color assets used by the source render.
    inputs.track(COLOR_MODEL, recipe['models'][str(COLOR_MODEL)] if is_arctic else recipe['color_model']['sha256'])
    inputs.track(SEGMENTATION, recipe['models'][str(SEGMENTATION)] if is_arctic else recipe['segmentation_sha256'])
    style = {k: recipe['style'][k] for k in ('style', 'wire_color', 'wire_width', 'antialias_scale', 'near')}
    io.require(style['style'] == 'quad-wireframe', 'Expected a quad-wireframe source')
    view = camera_meta['ego_view'] if is_arctic else 'ego'
    wh = camera_meta['views'][view]['image_size_wh']
    n, fps = original['num_frames'], original['fps']
    io.require(n == camera_meta['num_frames'] == 100 and fps == camera_meta['fps'] == 30, 'Unexpected timeline')
    camera = rgb / view / 'pinhole_full'
    for name in ('intrinsics_normalized.txt', 'extrinsics.txt', 'valid_mask.png'):
        key = f'{view}/pinhole_full/{name}'
        checksum = camera_meta['output_sha256'][key] if is_arctic else camera_meta['output_files'][key]['sha256']
        inputs.track(camera / name, checksum)
    K = np.loadtxt(camera / 'intrinsics_normalized.txt').reshape(n, 3, 3) * np.array([*wh, 1])[None, :, None]
    E = np.loadtxt(camera / 'extrinsics.txt').reshape(n, 4, 4)
    import cv2
    mask = cv2.imread(str(camera / 'valid_mask.png'), cv2.IMREAD_GRAYSCALE)
    io.require(mask is not None and mask.shape == tuple(wh[::-1]) and np.all(mask == 255), 'Invalid camera mask')
    io.require(np.isfinite(K).all() and np.isfinite(E).all(), 'Nonfinite camera parameters')
    colors = body.load_colors(COLOR_MODEL, SEGMENTATION)
    if is_arctic:
        vertices, display, details = arctic_geometry(rgb, camera_meta, recipe, colors, inputs, args)
        writer = shared.video_writer
    else:
        vertices, display, details = h2o_geometry(source, original, colors, inputs, args)
        from EgoX.datasets.trumans.ego_exo_renderer.mpfb_retarget.hand_segmentation import video_writer
        writer = video_writer
    io.require(len(vertices) == n and np.isfinite(vertices).all(), 'Invalid animated geometry')
    io.require(not display.selection['head_rendered'] and not display.selection['neck_rendered'], 'Head/neck must be excluded')
    io.require(display.selection['hands_rendered'] == args.include_hands, 'Hand display policy mismatch')
    io.require(display.edge_mask is not None and not geometry.mesh_boundary_loops(display.faces), 'Expected closed quad-wireframe mesh')
    details.update(hands_rendered=args.include_hands, head_rendered=False, neck_rendered=False)
    import smplx
    import pytorch3d
    dependencies = [Path(__file__), Path(smplx.__file__).with_name('body_models.py')]
    dependencies += [ROOT / p for p in (
        'EgoX/datasets/arctic/smplx_rendering/body.py', 'EgoX/datasets/arctic/smplx_rendering/adapter.py',
        'EgoX/datasets/egoexo/smplx_rendering/body.py', 'EgoX/datasets/egohtr/smplx_rendering/geometry.py',
        'EgoX/datasets/egohtr/smplx_rendering/render.py', 'EgoX/exo_mannequin/wireframe.py',
        'human_model_colorization/smplx_harmonic_vertex_colors.py', 'mamma/h2o_upper_body/parameters.py',
        'mamma/h2o_upper_body/geometry.py', 'mamma/h2o_upper_body/fit.py',
        'EgoX/datasets/trumans/ego_exo_renderer/mpfb_retarget/hand_segmentation.py')]
    settings = dict(style=style, include_hands=args.include_hands, device=args.device,
        torch=torch.__version__, numpy=np.__version__, pytorch3d=pytorch3d.__version__,
        code={str(p): sha256(p) for p in dependencies}, colorization=colors['provenance'])
    fingerprint = io.digest(dict(settings=settings, inputs=inputs.hashes))
    destination.parent.mkdir(parents=True, exist_ok=True)
    from EgoX.datasets.arctic.square_exo.export_square_exo import file_lock
    with file_lock(destination.parent / f'.{destination.name}.preview.lock'):
        if destination.exists():
            old = io.read(destination / 'metadata.json')
            io.require(old.get('schema') == SCHEMA and old.get('complete') and old.get('signature') == fingerprint,
                       'Preview has different settings; choose another --output-root')
            io.check_inventory(destination, old['output_sha256'])
            print(f'Existing verified preview: {destination}', flush=True)
            return
        with tempfile.TemporaryDirectory(prefix=f'.{destination.name}-preview-', dir=destination.parent) as temp:
            stage = Path(temp) / 'clip'
            folder = stage / 'ego/pinhole_full'
            folder.mkdir(parents=True)
            render_args = SimpleNamespace(**style, device=args.device)
            renderer, previous_K = None, None
            with torch.inference_mode(), writer(folder / 'body.mp4', tuple(wh[::-1]), fps, args.ffmpeg) as write:
                for frame in range(n):
                    if previous_K is None or not np.array_equal(previous_K, K[frame]):
                        renderer = shared.CameraRenderer(dict(params=None, Ks=K[frame:frame+1],
                            image_hw=tuple(wh[::-1]), mask=mask > 0), render_args)
                        previous_K = K[frame].copy()
                    rendered, coverage = renderer.render(vertices[frame], E[frame], display)
                    image = shared.overlay_rgb(np.full_like(rendered, 255), rendered, coverage, 1.)
                    write(image)
                    if frame in (0, n // 2, n - 1):
                        shared.write_rgb(stage / f'frame_{frame:03d}.png', image)
                        print(f'Rendered frame {frame+1}/{n}', flush=True)
            shared.verify_video(folder / 'body.mp4', n, tuple(wh[::-1]), fps, args.ffprobe)
            inputs.verify()
            io.write(stage / 'metadata.json', dict(schema=SCHEMA, complete=True, signature=fingerprint,
                clip=args.clip, dataset=args.dataset_root.name, num_frames=n, fps=fps, image_size_wh=wh,
                source_render=io.reference(destination, source / 'metadata.json'),
                camera_metadata=io.reference(destination, camera_path), body=details, mesh=display.selection,
                settings=settings, input_sha256=inputs.hashes, output_sha256=io.inventory(stage),
                background_color_rgb=[255, 255, 255], scene_occlusion=False))
            stage.rename(destination)
    print(f'Saved verified preview: {destination}', flush=True)


if __name__ == '__main__':
    main()
