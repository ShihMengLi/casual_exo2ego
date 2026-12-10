import logging
import torch
from musubi_tuner.networks import lora_minimax_h3
LOG = logging.getLogger(__name__)

def merge_dmd_adapter(transformer, weights, multiplier, device):
    """Merge the shared DMD delta before installing the live token-routed adapter.

    This gives each token W_base + DMD + its own selected control/other LoRA.
    DMD's AdaLN bias corrections and all projection targets are retained.
    The checkpoint files on disk are never modified.
    """
    ordinary = {key: value for key, value in weights.items() if not key.endswith(".bias.diff")}
    converted = lora_minimax_h3.convert_foreign_lora(ordinary, allow_full_targets=True)
    network = lora_minimax_h3.create_arch_network_from_weights(
        multiplier, converted, unet=transformer, for_inference=True)
    expected = {f"{module.lora_name}.{suffix}" for module in network.unet_loras
                for suffix in ("alpha", "lora_down.weight", "lora_up.weight")}
    if set(converted) != expected:
        raise ValueError(f"Unmatched DMD adapter tensors: {sorted(set(converted) ^ expected)}")
    for module in network.unet_loras:
        prefix = module.lora_name
        down, up = converted[prefix + ".lora_down.weight"], converted[prefix + ".lora_up.weight"]
        if down.ndim != 2 or up.ndim != 2 or down.shape[0] != up.shape[1] or (up.shape[0], down.shape[1]) != module.org_module.weight.shape:
            raise ValueError(f"DMD shape mismatch: {prefix}")
        if any(not torch.isfinite(converted[prefix + "." + suffix]).all()
               for suffix in ("alpha", "lora_down.weight", "lora_up.weight")):
            raise ValueError(f"Nonfinite DMD weights: {prefix}")
    bias_count = sum(key.endswith(".bias.diff") for key in weights)
    lora_minimax_h3.apply_inference_bias_diffs(transformer, weights, multiplier)
    # Do not apply runtime DMD wrappers: the separate-token LoRA owns those.
    network.merge_to(None, transformer, converted, device=device)
    LOG.info("Merged DMD at %.3f: %d projections and %d bias corrections", multiplier, len(network.unet_loras), bias_count)
