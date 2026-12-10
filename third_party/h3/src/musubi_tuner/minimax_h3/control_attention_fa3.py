"""Exact directed RGB/control attention using unmodified FA3 kernels.

Partition queries by their complete permitted key set. Each call performs ONE
softmax over that whole set, preserving normalization and gradients. RoPE and
token-specific LoRAs are applied before gathering. Plans are built outside the
compiled transformer blocks. CPU uses SDPA solely as a reference implementation;
CUDA requires FA3 and never silently drops a mask or changes the backend.
"""
from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class FA3ControlMask:
    groups: tuple  # (batch index, query indices, key indices)
    batch_size: int
    sequence_length: int


def make_fa3_control_mask(position_ids, targets, ranges, base_mask, batch_size,
                          control_window_radius=None):
    from .same_frame_body_attention import control_frame_metadata

    # The shared geometry helper is the behavioral authority for both kernels.
    rgb, control, frames = control_frame_metadata(
        position_ids, targets, ranges, control_window_radius)
    device = position_ids.device
    rgb, control, frames = (x.detach().cpu() for x in (rgb, control, frames))
    length = rgb.numel()
    radius = 0 if control_window_radius is None else control_window_radius
    if base_mask is None:
        base = torch.ones(1, 1, length, dtype=torch.bool)
    else:
        base = base_mask.detach().cpu()
        if base.ndim == 2:
            base = base[None]
        if base.dtype != torch.bool or base.shape not in (
            (1, 1, length), (batch_size, 1, length),
            (1, length, length), (batch_size, length, length),
        ):
            raise ValueError("Unsupported existing attention mask for FA3 control attention")
    query_groups = [(torch.where(~rgb)[0], torch.ones(length, dtype=torch.bool))]
    for frame in frames[rgb].unique(sorted=True):
        queries = torch.where(rgb & (frames == frame))[0]
        allowed = ~control | ((frames - frame).abs() <= radius)
        query_groups.append((queries, allowed))
    groups = []
    for batch in range(batch_size):
        item = base[0 if base.shape[0] == 1 else batch]
        for queries, allowed in query_groups:
            if not queries.numel():
                continue
            if item.shape[0] == 1:
                subgroups = [(queries, item[0])]
            else:
                # Preserve arbitrary pairwise exclusions, including the model's
                # isolated padding block. Only caller-provided matrices take
                # this path; key-validity masks keep O(S) planning storage.
                rows, inverse = torch.unique(item.index_select(0, queries), dim=0, return_inverse=True)
                subgroups = [(queries[inverse == i], row) for i, row in enumerate(rows)]
            for selected, row in subgroups:
                keys = torch.where(allowed & row)[0]
                if keys.numel():
                    groups.append((batch, selected.to(device), keys.to(device)))
    return FA3ControlMask(tuple(groups), batch_size, length)


def fa3_control_attention(query, key, value, mask):
    if query.shape[:2] != (mask.batch_size, mask.sequence_length):
        raise ValueError("FA3 control mask does not match the query batch/sequence")
    if key.shape != query.shape or value.shape != query.shape:
        raise ValueError("H3 control attention requires matching Q/K/V shapes")
    if query.is_cuda:
        from musubi_tuner.modules.attention import flash_attn_3_func
        if flash_attn_3_func is None:
            raise RuntimeError("FA3 control attention requires a backward-enabled FlashAttention 3 installation")
    outputs = []
    for batch in range(mask.batch_size):
        # Empty-key rows are exactly zero, with connected zero gradients for
        # Q, K, and V even when every row is masked. Empty reductions avoid
        # overflow from summing large BF16 inputs solely to connect gradients.
        result = (query[batch:batch + 1] * 0
                  + key[batch:batch + 1, :0].sum()
                  + value[batch:batch + 1, :0].sum())
        for owner, queries, keys in mask.groups:
            if owner != batch:
                continue
            q = query[batch:batch + 1].index_select(1, queries)
            k = key[batch:batch + 1].index_select(1, keys)
            v = value[batch:batch + 1].index_select(1, keys)
            if query.is_cuda:
                attended = flash_attn_3_func(q, k, v)
                if isinstance(attended, tuple):
                    attended = attended[0]
            else:
                attended = F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                    dropout_p=0.0, is_causal=False,
                ).transpose(1, 2)
            result = result.index_copy(1, queries, attended)
        outputs.append(result)
    return torch.cat(outputs, dim=0).flatten(2, 3)
