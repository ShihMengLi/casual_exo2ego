"""A shared, one-token Qwen null condition with no visual inputs."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

from safetensors import safe_open
import torch

from musubi_tuner.minimax_h3.cache import H3_EMPTY_TEXT_HIDDEN_KEY, H3_EMPTY_TEXT_TOKEN_TAGS_KEY


TEXT_ONLY_NULL_POLICY = "text_only_single_pad_raw_layer50_v1"


@dataclass(frozen=True)
class H3TextOnlyNullConditioning:
    hidden: torch.Tensor
    tags: torch.Tensor
    path: Path
    sha256: str


def load_text_only_null_conditioning(path: str | Path) -> H3TextOnlyNullConditioning:
    """Read the standalone artifact produced by cache_h3_text_only_null.py."""
    path = Path(path).expanduser().resolve()
    expected_metadata = {
        "architecture": "minimax_h3",
        "artifact_type": "h3_shared_text_only_null_v1",
        "null_policy": TEXT_ONLY_NULL_POLICY,
        "qwen_reference_order": "[]",
        "input_token_ids": "[151643]",
        "hidden_states_index": "50",
        "final_normalization_applied": "false",
    }
    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        for key, expected in expected_metadata.items():
            if metadata.get(key) != expected:
                raise ValueError(f"H3 text-only null cache {path}: expected {key}={expected!r}")
        hidden = handle.get_tensor(f"varlen_{H3_EMPTY_TEXT_HIDDEN_KEY}_bfloat16")
        tags = handle.get_tensor(f"varlen_{H3_EMPTY_TEXT_TOKEN_TAGS_KEY}_int64")
    if hidden.dtype != torch.bfloat16 or hidden.shape != (1, 5120):
        raise ValueError("H3 text-only null hidden states must be BF16 with shape [1, 5120]")
    if not torch.isfinite(hidden).all() or not torch.count_nonzero(hidden):
        raise ValueError("H3 text-only null hidden states must be finite and nonzero")
    if tags.dtype != torch.int64 or tags.shape != (1,) or int(tags[0]) != 1:
        raise ValueError("H3 text-only null conditioning must contain exactly one TEXT tag [1]")
    return H3TextOnlyNullConditioning(hidden, tags, path, hashlib.sha256(path.read_bytes()).hexdigest())
