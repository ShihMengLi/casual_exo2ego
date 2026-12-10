"""Exclusive, equal-rank LoRAs for other, body and lattice H3 tokens."""
import copy
import re

import torch

from musubi_tuner.networks.lora import LoRAModule


class H3TokenLoRAModule(LoRAModule):
    token_routed = True

    def __init__(self, lora_name, org_module, *args, **kwargs):
        if not re.fullmatch(r"lora_unet_blocks_\d+_(attn_qkv_proj|attn_out_proj|mlp_fc1|mlp_fc2)", lora_name):
            raise ValueError("H3 separate control LoRA supports transformer attention/MLP projections only")
        super().__init__(lora_name, org_module, *args, **kwargs)
        if (self.split_dims is not None or self.nora != "off"
                or any(value not in (None, 0) for value in (self.dropout, self.rank_dropout, self.module_dropout))):
            raise ValueError("H3 separate control LoRA requires ordinary unsplit LoRA without dropout or NoRA")
        # Distinct Parameters, identical initial mapping. A migrated checkpoint
        # clones its trained matrices and optimizer moments into the same banks.
        self.body_lora_down = copy.deepcopy(self.lora_down)
        self.body_lora_up = copy.deepcopy(self.lora_up)
        self.lattice_lora_down = copy.deepcopy(self.lora_down)
        self.lattice_lora_up = copy.deepcopy(self.lora_up)
        # Optional inference-only absolute strengths: other, body, lattice.
        # None retains the original training and checkpoint behavior.
        self.bank_multipliers = None

    def apply_to(self):
        if getattr(self.org_module, "_h3_token_lora", False):
            raise ValueError("Stacking H3 token-routed LoRAs is not supported")
        if isinstance(getattr(self.org_module.forward, "__self__", None), LoRAModule):
            raise ValueError("Apply H3 separate control LoRA to a base model without live LoRA overlays")
        self.org_module._h3_token_lora = True
        super().apply_to()

    def forward(self, x, token_lora_ranges=None):
        base = self.org_forward(x)
        if not self.enabled:
            return base
        if token_lora_ranges is None:
            raise ValueError("H3 separate control LoRA requires explicit packed token ranges")
        banks = ((self.lora_down, self.lora_up),
                 (self.body_lora_down, self.body_lora_up),
                 (self.lattice_lora_down, self.lattice_lora_up))
        outputs = []
        cursor = 0
        segments = []
        for start, end, bank in token_lora_ranges:
            if start > cursor:
                segments.append((cursor, start, 0))
            segments.append((start, end, bank))
            cursor = end
        if cursor < x.shape[-2]:
            segments.append((cursor, x.shape[-2], 0))
        for start, end, bank in segments:
            down, up = banks[bank]
            delta = up(down(self._lora_input(x[..., start:end, :])))
            org = base[..., start:end, :]
            if self.bank_multipliers is None:
                result = self._fuse_delta(org, delta, self.scale)
            else:
                result = torch.add(org, delta, alpha=self.bank_multipliers[bank] * self.scale)
            outputs.append(self._match_org_dtype(result, org))
        return torch.cat(outputs, dim=-2) if outputs else base


def has_control_lora_weights(weights):
    return any(".body_lora_" in key or ".lattice_lora_" in key for key in weights)
