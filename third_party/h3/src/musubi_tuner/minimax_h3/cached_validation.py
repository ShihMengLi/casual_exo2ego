"""Read the fixed 640x640, 22-frame Nymeria validation conditioning.

Only conditioning tensors are read: ground-truth target latents never enter inference.
Imported anchors preserve their source-side sampling/noise augmentation.
"""
from dataclasses import replace

from safetensors import safe_open
import torch

from musubi_tuner.minimax_h3.architecture import TEXT_DIM, VIDEO_DIT_PATCH_SIZE
from musubi_tuner.minimax_h3.body_tokens import append_body_lattice_tokens
from musubi_tuner.minimax_h3.inference import H3EncodedReferences
from musubi_tuner.minimax_h3.packing import MiniMaxH3ReferenceGeometry


def _cached_warped_anchor(references):
    if len(references.geometries) < 2:
        raise ValueError("Cached refinement requires the prior followed by other references")
    prior = references.geometries[0]
    if not prior.aligned_to_target or prior.spatially_aligned_to_target or prior.kind != 1:
        raise ValueError("Cached refinement requires the leading warped video anchor")
    expected_video = sum(g.num_video_rows(VIDEO_DIT_PATCH_SIZE) for g in references.geometries)
    expected_audio = sum(g.num_audio_rows for g in references.geometries)
    if references.video_rows.shape[0] != expected_video or references.audio_rows.shape[0] != expected_audio:
        raise ValueError("Cached refinement reference rows do not match their geometry")
    return prior


def without_cached_warped_anchor(references):
    """Remove only the imported leading prior; retain exo/body/lattice rows.

    The cached Qwen presentation contains only the exo visual, so it remains
    valid when the prior's DiT rows are removed. Ordinary references retain
    their source resolution; the packer maps body/lattice spatial positions
    onto the larger target canvas without resizing their latent values.
    """
    prior = _cached_warped_anchor(references)
    return H3EncodedReferences(
        references.geometries[1:],
        references.video_rows[prior.num_video_rows(VIDEO_DIT_PATCH_SIZE):],
        references.audio_rows[prior.num_audio_rows:],
        preaugmented=references.preaugmented,
    )


def with_spatially_scaled_warped_anchor(references):
    """Keep projected-exo tokens and align their patch centers to the new canvas.

    Preserve the prior's latent values, token count, and target-aligned time.
    Spatial placement uses the same mapping as low-resolution body/lattice
    conditioning, allowing the cached 640px prior to guide a 1024px target.
    """
    prior = _cached_warped_anchor(references)
    geometries = (replace(prior, spatially_aligned_to_target=True), *references.geometries[1:])
    return H3EncodedReferences(geometries, references.video_rows, references.audio_rows,
                               preaugmented=references.preaugmented)


def load_cached_validation(request, height, width, text_visual_max_pixels):
    if request.conditioning_cache is None or request.reference_cache is None:
        raise ValueError("Cached validation requires both conditioning_cache and reference_cache")
    if (height, width, request.temporal_shape.frame_count) != (640, 640, 22):
        raise ValueError("Nymeria validation caches require 640x640 and 22 frames")
    if request.mode != 'reference' or request.reference_route != 'dual' or request.condition_images:
        raise ValueError("Nymeria validation caches require dual-route Ref2VA")
    if len(request.guides) != 1 or len(request.references) != 1:
        raise ValueError("Nymeria caches require one prior guide and one exo video")
    guide, exo = request.guides[0], request.references[0]
    if guide.frame_index != 0 or guide.video is None or guide.image or guide.audio or exo.kind.value != 'video':
        raise ValueError("Nymeria caches require a video guide at zero and an exo video")
    # Fingerprints include absolute paths/mtimes, so compare the paired caches
    # rather than recomputing them after a dataset has been copied.
    clip = exo.path.stem.replace('__', '/', 1) + '__frames_000000_000021'
    fingerprint = None

    def check(handle, *, paired_metadata=None):
        nonlocal fingerprint
        metadata = handle.metadata() or {}
        cache_clip = metadata.get('egox_import_clip')
        schema = 'nymeria_aligned_depth_body4d_lattice_v1'
        if (cache_clip is None and paired_metadata is not None
                and metadata.get('egox_aligned_depth_assembly_schema') == schema):
            # Native aligned-depth VAEs were not imported, so they have no
            # egox_import_clip. Bind them to the checked Qwen cache through
            # their assembly provenance and the reference fingerprint below.
            signature = metadata.get('egox_aligned_depth_assembly_signature')
            if (paired_metadata.get('egox_aligned_depth_assembly_schema') != schema
                    or not signature
                    or signature != paired_metadata.get('egox_aligned_depth_assembly_signature')):
                raise ValueError("Qwen and VAE cache aligned-depth assembly identities differ")
            cache_clip = metadata.get('egox_import_body_clip')
            if metadata.get('egox_import_lattice_clip') != clip:
                raise ValueError("Validation lattice cache belongs to another clip")
        elif (cache_clip is None and paired_metadata is not None
                and not any(key.startswith('egox_aligned_depth_assembly_')
                            for item in (metadata, paired_metadata) for key in item)):
            # Natively encoded training VAEs can lack egox_import_clip while
            # retaining imported lattice provenance. Require that clip ID and
            # the checked Qwen cache's reference fingerprint below. Never use
            # this fallback to bypass an aligned-depth assembly identity check.
            cache_clip = metadata.get('egox_import_lattice_clip')
        if cache_clip != clip:
            raise ValueError(f"Validation cache belongs to another clip: expected {clip!r}, found {cache_clip!r}")
        if guide.video.stem != exo.path.stem:
            raise ValueError("Validation guide and exo video belong to different clips")
        current = metadata.get('reference_fingerprint')
        if not current or fingerprint is not None and fingerprint != current:
            raise ValueError("Qwen and VAE cache reference fingerprints differ")
        fingerprint = current
        return metadata

    def tensor(handle, prefix):
        keys = [key for key in handle.keys() if key.startswith(prefix + '_')]
        if len(keys) != 1:
            raise ValueError(f"Expected exactly one cached {prefix}; found {keys}")
        value = handle.get_tensor(keys[0])
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite cache tensor: {prefix}")
        return value

    with safe_open(request.conditioning_cache, framework='pt', device='cpu') as handle:
        conditioning_metadata = check(handle)
        if conditioning_metadata.get('caption1') != request.prompt:
            raise ValueError("Validation prompt differs from cached Qwen prompt; regenerate features first")
        if int(handle.get_tensor('mmh3_text_visual_max_pixels')) != text_visual_max_pixels:
            raise ValueError("Cached Qwen visual resolution differs from validation")
        conditioning = {
            'mmh3_hidden_states': tensor(handle, 'varlen_mmh3_hidden_states'),
            'mmh3_token_tags': tensor(handle, 'varlen_mmh3_token_tags'),
        }
        hidden, tags = conditioning.values()
        if hidden.ndim != 2 or hidden.shape[1] != TEXT_DIM or tags.shape != (hidden.shape[0],) or tags.dtype != torch.int64:
            raise ValueError("Invalid cached Qwen hidden states/token tags")
    suffix = '_vse640_vmp409600'
    with safe_open(request.reference_cache, framework='pt', device='cpu') as handle:
        check(handle, paired_metadata=conditioning_metadata)
        def ref(name):
            return tensor(handle, 'varlen_mmh3_reference_' + name + suffix)
        kinds, shapes, lengths, aligned = (ref(name) for name in (
            'kinds', 'video_shapes', 'audio_lengths', 'aligned_to_target'))
        if (kinds.tolist(), shapes.tolist(), lengths.tolist(), aligned.tolist()) != (
                [1, 1], [[7, 40, 40], [7, 40, 40]], [0, 0], [True, False]):
            raise ValueError("Unexpected cached prior/exo geometry or order")
        video, audio = ref('video_rows'), ref('audio_rows')
        if video.shape != (5600, 96) or audio.shape != (0, 32):
            raise ValueError("Invalid cached reference rows")
        geometries = tuple(MiniMaxH3ReferenceGeometry(
            1, 7, 40, 40, aligned_to_target=value) for value in (True, False))
        body = lattice = None
        if request.body_token_mode != 'none':
            body = tensor(handle, 'varlen_mmh3_body_latents')
            if body.shape != (24, 7, 20, 20):
                raise ValueError("Invalid cached body latents")
        if request.lattice_token_mode != 'none':
            lattice = tensor(handle, 'varlen_mmh3_lattice_latents')
            if lattice.shape != (24, 7, 20, 20):
                raise ValueError("Invalid cached lattice latents")
        geometries, video = append_body_lattice_tokens(
            geometries, video, body, lattice, request.body_token_mode,
            request.lattice_token_mode, request.body_lattice_order,
            projected_ego_mode=request.projected_ego_mode)
    return conditioning, H3EncodedReferences(geometries, video, audio, preaugmented=True)
