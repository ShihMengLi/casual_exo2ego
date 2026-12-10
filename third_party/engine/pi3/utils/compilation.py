"""Optional regional compilation for Pi3X inference."""
import torch
import torch._inductor


COMPILE_MODES = ("none", "default", "max-autotune-no-cudagraphs")
COMPILE_SCOPE = "shared_decoder_and_pose_injection_blocks"


def configure_pi3x_compilation(model, mode="none"):
    """Compile repeated blocks once; keep conditioning and head chunk loops eager.

    Compilation is lazy. The first call for each input shape includes compile
    and autotune time. Reuse this model across clips to amortize that cost.
    Module.compile keeps the existing state_dict names and module structure.
    """
    if mode not in COMPILE_MODES:
        raise ValueError(f"Unsupported compile mode: {mode}")
    previous = getattr(model, "_pi3x_compile_mode", "none")
    if previous == mode:
        return model
    if previous != "none":
        raise ValueError("Reload the model before changing its compile mode")
    if mode == "none":
        return model
    if model.training:
        raise ValueError("Call model.eval() before enabling inference compilation")
    if next(model.parameters()).device.type != "cuda":
        raise ValueError("Pi3X inference compilation requires a CUDA model")

    # The eager outer forward knows the patch grid, including register position
    # zero. Preparing RoPE here avoids int(positions.max()) and cache mutations
    # inside each compiled block. The shared RoPE also serves the output decoders.
    if hasattr(model.rope, "prepare_for_compile"):
        head_dims = sorted({module.head_dim for module in model.modules()
                            if getattr(module, "rope", None) is model.rope
                            and hasattr(module, "head_dim")})

        def prepare_rope(module, args, kwargs):
            imgs = kwargs["imgs"] if "imgs" in kwargs else args[0]
            h, w = imgs.shape[-2:]
            device_type = imgs.device.type
            dtype = (torch.get_autocast_dtype(device_type)
                     if torch.is_autocast_enabled(device_type) else imgs.dtype)
            module.rope.prepare_for_compile(
                max(h // module.patch_size, w // module.patch_size) + 1,
                head_dims, imgs.device, dtype,
            )

        model.register_forward_pre_hook(prepare_rope, with_kwargs=True)

    blocks = list(model.decoder)
    if model.use_multimodal:
        blocks.extend(model.pose_inject_blk)
    options = dict(torch._inductor.list_mode_options(mode))
    # Be explicit even if the process has overridden Inductor's global defaults.
    options["triton.cudagraphs"] = False
    for block in blocks:
        block.compile(backend="inductor", options=options, fullgraph=True, dynamic=False)
    model._pi3x_compile_mode = mode
    return model
