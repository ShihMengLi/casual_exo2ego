"""Exact key-padding attention for the one-sample-per-device training path.

Removing excluded keys and values before softmax is equivalent to assigning
their scores -inf. Keep *all* queries, including excluded-key positions, so
every output and its gradients retain the masked-SDPA semantics. Q/K already
have their original RoPE positions when this helper gathers K/V.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


@dataclass(frozen=True)
class FlashKeyPadding:
    """Valid key indices, prepared outside the compiled transformer blocks."""

    indices: torch.Tensor


def pack_flash_key_padding(attention_mask: torch.Tensor | None) -> torch.Tensor | FlashKeyPadding | None:
    """Compact only a batch-one boolean key mask; preserve other mask types.

    Call once per model/refiner forward, not inside each compiled block:
    nonzero has a data-dependent output size and synchronizes on CUDA.
    Empty key sets retain SDPA's all-masked-row behavior.
    """
    if (
        attention_mask is None
        or attention_mask.dtype != torch.bool
        or attention_mask.ndim != 3
        or attention_mask.shape[:2] != (1, 1)
    ):
        return attention_mask
    indices = attention_mask[0, 0].nonzero(as_tuple=True)[0]
    if indices.numel() == 0:
        return attention_mask
    return FlashKeyPadding(indices)


def flash_key_padding_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    padding: FlashKeyPadding,
) -> torch.Tensor:
    """[1,S,H,D] Q/K/V -> [1,S,H*D], without an explicit attention mask.

    CUDA must use FlashAttention: an unsupported workload fails explicitly
    instead of silently reintroducing the slow masked backend. CPU execution
    supports reference tests; the model only opts into this path on CUDA.
    """
    key = key.index_select(1, padding.indices)
    value = value.index_select(1, padding.indices)
    context = sdpa_kernel(SDPBackend.FLASH_ATTENTION) if query.is_cuda else nullcontext()
    with context:
        attended = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
        )
    return attended.transpose(1, 2).flatten(2, 3)
