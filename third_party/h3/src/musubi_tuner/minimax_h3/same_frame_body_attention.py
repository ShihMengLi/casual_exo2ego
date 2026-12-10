"""Directed RGB -> control masking on the shared latent-frame timeline.

Legacy mode restricts body keys to the same frame. A control window restricts
both body and lattice keys by latent-frame index distance. All other edges
retain the supplied mask.
CUDA supports masked SDPA, FlexAttention, grouped FA3 and the pinned SM120 FA4 backend.
"""
from dataclasses import dataclass
from .control_attention_fa3 import FA3ControlMask, make_fa3_control_mask, fa3_control_attention

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, create_mask, flex_attention

from musubi_tuner.minimax_h3.token_lora import validate_token_lora_ranges


@dataclass(frozen=True)
class SameFrameBodyMask:
    block_mask: BlockMask


@dataclass(frozen=True)
class SameFrameBodySDPAMask:
    dense_mask: torch.Tensor
    valid_queries: torch.Tensor


@dataclass(frozen=True)
class SameFrameBodyFA4Mask:
    aux: list[torch.Tensor]
    blocks: list[torch.Tensor]


# Build one mask per model forward, outside the compiled transformer blocks.
# Compiling mask creation fuses the predicate/reductions instead of allocating
# the full token-pair matrix. The closure captures this forward's tensors;
# it must never be replaced by mutable global prompt/null routing state.
_compiled_create_block_mask = torch.compile(create_block_mask, fullgraph=True)
_compiled_flex_attention = torch.compile(flex_attention, fullgraph=True)
_compiled_create_mask = torch.compile(create_mask, fullgraph=True)


def validate_control_window_radius(radius):
    if radius is not None and (type(radius) is not int or radius < 0):
        raise ValueError("RGB control window radius must be a nonnegative integer")


def restore_rgb_attention_from_metadata(transformer, metadata_items, *, backend=None):
    """Restore checkpoint semantics, rejecting incompatible stacked adapters."""
    modes = set()
    for metadata in metadata_items:
        radius = metadata.get("ss_h3_rgb_control_window_radius")
        legacy = metadata.get("ss_h3_rgb_body_same_frame", "False") == "True"
        if radius is not None:
            radius = int(radius)
            validate_control_window_radius(radius)
            if legacy:
                raise ValueError("Checkpoint specifies conflicting RGB attention modes")
            modes.add(("window", radius))
        elif legacy:
            modes.add(("body", 0))
    if len(modes) > 1:
        raise ValueError("LoRA checkpoints specify conflicting RGB attention modes")
    if modes:
        mode, radius = modes.pop()
        if mode == "window":
            transformer.enable_rgb_control_window(radius, **({"backend": backend} if backend is not None else {}))
        else:
            transformer.enable_rgb_body_same_frame(**({"backend": backend} if backend is not None else {}))


def control_frame_metadata(position_ids, target_video_indices, token_ranges, control_window_radius=None):
    """Map controls to target-frame indices without counting text/reference times."""
    validate_control_window_radius(control_window_radius)
    length = position_ids.shape[0]
    validate_token_lora_ranges(token_ranges, length)
    if target_video_indices is None:
        raise ValueError("RGB control attention requires explicit target RGB indices")
    if target_video_indices.ndim != 1 or target_video_indices.dtype != torch.long or not target_video_indices.numel():
        raise ValueError("Target RGB indices must be a nonempty one-dimensional int64 tensor")
    device = position_ids.device
    target_video_indices = target_video_indices.to(device)
    is_rgb = torch.zeros(length, dtype=torch.bool, device=device)
    is_rgb[target_video_indices] = True
    is_control = torch.zeros_like(is_rgb)
    times = position_ids[:, 0].contiguous()
    if not torch.isfinite(times).all().item():
        raise ValueError("Non-finite latent-frame times")
    target_times = times[target_video_indices].unique(sorted=True)
    banks = ((1, "body"),) if control_window_radius is None else ((1, "body"), (2, "lattice"))
    for bank, label in banks:
        rows = torch.zeros_like(is_rgb)
        ranges = [(start, end) for start, end, kind in token_ranges if kind == bank]
        if not ranges:
            raise ValueError(f"RGB control attention requires a packed {label} stream")
        for start, end in ranges:
            rows[start:end] = True
        control_times = times[rows].unique(sorted=True)
        if not torch.isin(target_times, control_times).all().item() or (
            control_window_radius is not None and not torch.equal(target_times, control_times)
        ):
            raise ValueError(f"{label.title()} and target RGB must share aligned latent-frame times")
        is_control |= rows
    if (is_rgb & is_control).any().item():
        raise ValueError("Target RGB and control token ranges must be disjoint")
    if control_window_radius is None:
        # Preserve legacy exact-equality semantics, including any extra body times.
        _, frame_ids = torch.unique(times, return_inverse=True)
    else:
        # RoPE times are unevenly spaced. Only target times define neighbors;
        # unrelated text/exo times interleaved on that axis must not add frames.
        frame_ids = torch.searchsorted(target_times, times)
    return is_rgb, is_control, frame_ids.to(torch.int32)


def make_same_frame_body_mask(position_ids, target_video_indices, token_ranges, attention_mask, batch_size,
                              backend="flex", control_window_radius=None):
    if backend not in ("flex", "sdpa", "fa4", "fa3"):
        raise ValueError(f"Unknown same-frame attention backend: {backend}")
    if backend == "fa3":
        return make_fa3_control_mask(position_ids, target_video_indices, token_ranges, attention_mask,
                                     batch_size, control_window_radius)
    if backend == "fa4":
        if position_ids.device.type != "cuda":
            raise ValueError("FA4 same-frame attention requires CUDA")
        # Optional dependencies stay out of the Flex/SDPA import path.
        from musubi_tuner.minimax_h3.same_frame_body_fa4 import make_mask

        return make_mask(position_ids, target_video_indices, token_ranges, attention_mask, batch_size,
                         control_window_radius=control_window_radius)
    length = position_ids.shape[0]
    is_rgb, is_control, frame_ids = control_frame_metadata(
        position_ids, target_video_indices, token_ranges, control_window_radius)
    radius = 0 if control_window_radius is None else control_window_radius
    device = position_ids.device
    if attention_mask is None:
        base_mask = torch.ones((batch_size, 1, length), dtype=torch.bool, device=device)
    else:
        base_mask = attention_mask.to(device)
        if base_mask.ndim == 2:
            base_mask = base_mask[None]
        if base_mask.dtype != torch.bool or base_mask.shape not in (
            (1, 1, length), (batch_size, 1, length),
            (1, length, length), (batch_size, length, length),
        ):
            raise ValueError("Unsupported existing attention mask for same-frame body attention")
    shared_batch = base_mask.shape[0] == 1
    key_mask = base_mask.shape[1] == 1

    def allowed(batch, head, query, key):
        # BlockMask kernels may probe the padded final block. Clamp lookups and
        # explicitly reject those rows, including non-multiples of 128.
        q = query.clamp(max=length - 1)
        k = key.clamp(max=length - 1)
        # Torch 2.10's vmap indexing requires all indices to be tensors.
        # This is equivalent to the scalar zeros used by the Torch 2.11 source.
        bi = torch.zeros_like(batch) if shared_batch else batch
        qi = torch.zeros_like(q) if key_mask else q
        keep = base_mask[bi, qi, k]
        in_window = (frame_ids[q] - frame_ids[k]).abs() <= radius
        return ((query < length) & (key < length) & keep
                & (~is_rgb[q] | ~is_control[k] | in_window))

    if device.type != "cuda":
        return create_mask(allowed, batch_size, 1, length, length, device=device)[:, 0]
    if backend == "sdpa":
        dense = _compiled_create_mask(
            allowed, batch_size, 1, length, length, device=device,
        )
        valid_queries = dense.any(dim=-1, keepdim=True)
        # cuDNN does not reliably return zero for fully masked query rows.
        # Give those rows a safe softmax input, then discard their outputs;
        # this also keeps their backward pass finite with exactly zero gradients.
        dense[..., 0] |= ~valid_queries[..., 0]
        return SameFrameBodySDPAMask(dense, valid_queries)
    return SameFrameBodyMask(_compiled_create_block_mask(
        allowed, batch_size, 1, length, length, device=device,
    ))


def same_frame_body_attention(query, key, value, mask):
    if isinstance(mask, FA3ControlMask):
        return fa3_control_attention(query, key, value, mask)
    if isinstance(mask, SameFrameBodyFA4Mask):
        from musubi_tuner.minimax_h3.same_frame_body_fa4 import attention

        return attention(query, key, value, mask)
    if isinstance(mask, SameFrameBodySDPAMask):
        with sdpa_kernel(
            [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
            set_priority=True,
        ):
            attended = F.scaled_dot_product_attention(
                query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
                attn_mask=mask.dense_mask,
            )
        attended = torch.where(mask.valid_queries, attended, 0.0)
        return attended.transpose(1, 2).flatten(2, 3)
    attended = _compiled_flex_attention(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
        block_mask=mask.block_mask,
    )
    return attended.transpose(1, 2).flatten(2, 3)
