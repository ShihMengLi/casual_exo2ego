"""Body/lattice and projected ego placement, shared by training and inference."""

from dataclasses import replace

import torch

from musubi_tuner.minimax_h3.packing import MiniMaxH3ReferenceGeometry, patchify_video_latents

BODY_LATENTS_KEY = "mmh3_body_latents"
BODY_TOKEN_MODES = ("none", "temporal", "aligned", "aligned_preserve")
LATTICE_LATENTS_KEY = "mmh3_lattice_latents"
LATTICE_TOKEN_MODES = ("none", "temporal", "aligned", "aligned_preserve")
BODY_LATTICE_ORDERS = ("body_lattice", "lattice_body")
PROJECTED_EGO_MODES = ("aligned", "temporal")


def validate_projected_ego_mode(mode):
    if mode not in PROJECTED_EGO_MODES:
        raise ValueError(f"invalid H3 projected ego mode: {mode}; expected one of {PROJECTED_EGO_MODES}")


def validate_body_lattice_order(order):
    if order not in BODY_LATTICE_ORDERS:
        raise ValueError(f"invalid H3 body/lattice order: {order}; expected one of {BODY_LATTICE_ORDERS}")


def append_body_lattice_tokens(
    references, video_rows, body, lattice, body_mode, lattice_mode,
    order="body_lattice", patch_size=(1, 2, 2), *, projected_ego_mode="aligned", stream_row_ranges=None,
):
    """Append both conditioning streams in the selected order, before the target.

    Ordering changes temporal placement, without changing either stream's
    latent values, token count, or spatial interpolation onto the target.
    """
    validate_body_lattice_order(order)
    validate_projected_ego_mode(projected_ego_mode)
    projected = projected_rows = None
    if projected_ego_mode == "temporal":
        # Imported Nymeria caches store the projected ego first, aligned to
        # target time. Remove it before adding body/lattice, then append it
        # as its own temporal span. Cached values and Qwen features stay intact.
        if not references or not references[0].aligned_to_target:
            raise ValueError("H3 temporal projected ego requires a leading cached aligned video prior")
        projected = references[0]
        if projected.kind != 1 or projected.num_audio_rows or projected.spatially_aligned_to_target:
            raise ValueError("H3 temporal projected ego requires a visual-only full-resolution prior")
        if any(ref.aligned_to_target for ref in references[1:]):
            raise ValueError("H3 temporal projected ego requires exactly one cached aligned prior")
        if video_rows.shape[0] != sum(ref.num_video_rows(patch_size) for ref in references):
            raise ValueError("H3 projected ego reference rows do not match their geometry")
        count = projected.num_video_rows(patch_size)
        projected_rows, video_rows = video_rows[:count], video_rows[count:]
        references = references[1:]
    streams = {
        "body": (append_body_tokens, body, body_mode),
        "lattice": (append_lattice_tokens, lattice, lattice_mode),
    }
    for name in order.split("_"):
        append, latents, mode = streams[name]
        start = video_rows.shape[0]
        references, video_rows = append(references, video_rows, latents, mode, patch_size)
        if stream_row_ranges is not None and mode != "none":
            stream_row_ranges[name] = (start, video_rows.shape[0])
    if projected is not None:
        # Preserve spatial correspondence while allocating independent time.
        references = (*references, replace(projected, aligned_to_target=False, spatially_aligned_to_target=True))
        video_rows = torch.cat((video_rows, projected_rows))
    return references, video_rows


def append_body_tokens(references, video_rows, latents, mode, patch_size=(1, 2, 2)):
    """Append a visual-only reference; its output rows never enter target loss.

    ``temporal`` uses the next reference time range, just before the target.
    ``aligned`` uses target time without reserving a separate temporal span.
    Both map body centers into target regions.
    ``aligned_preserve`` uses target time while retaining the temporal mode's
    reserved interval, preserving RGB and all other references' positions.
    Latent values and the number of body tokens are unchanged in either mode.
    """
    return _append_spatial_tokens(references, video_rows, latents, mode, patch_size, "body", BODY_TOKEN_MODES)


def append_lattice_tokens(references, video_rows, latents, mode, patch_size=(1, 2, 2)):
    """Append lattice after existing references, before the noisy target.

    Use exactly the body's spatial RoPE interpolation: preserve latent values
    and token count, map patch centers onto the target canvas in the packer.
    ``aligned`` shares RGB time without reserving a separate temporal span.
    ``aligned_preserve`` shares RGB time without moving the RGB origin.
    """
    return _append_spatial_tokens(references, video_rows, latents, mode, patch_size, "lattice", LATTICE_TOKEN_MODES)


def _append_spatial_tokens(references, video_rows, latents, mode, patch_size, label, modes):
    if mode not in modes:
        raise ValueError(f"invalid H3 {label} token mode: {mode}")
    if mode == "none":
        return references, video_rows
    if not isinstance(latents, torch.Tensor) or latents.ndim != 4:
        raise ValueError(f"H3 {label} conditioning requires [24, T, H, W] cached {label}_latents")
    if latents.shape[0] != 24 or min(latents.shape[1:]) < 1 or not latents.is_floating_point():
        raise ValueError(f"invalid H3 {label} latent channels, geometry, or dtype")
    if not bool(torch.isfinite(latents).all()):
        raise ValueError(f"H3 {label} latents contain nonfinite values")
    rows = patchify_video_latents(latents[None], patch_size)[0].to(video_rows)
    geometry = MiniMaxH3ReferenceGeometry(
        kind=1, num_latent_frames=latents.shape[1], latent_height=latents.shape[2],
        latent_width=latents.shape[3], aligned_to_target=mode in ("aligned", "aligned_preserve"),
        spatially_aligned_to_target=True,
        preserve_temporal_span=mode == "aligned_preserve",
        conditioning_stream=label,
    )
    return (*references, geometry), torch.cat((video_rows, rows))
