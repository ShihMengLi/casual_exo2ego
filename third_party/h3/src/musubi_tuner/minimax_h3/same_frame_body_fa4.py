"""Same-frame attention for the pinned SM120 FA4 PR3109 build.

Imported lazily: FlexAttention and SDPA do not require the optional CuTe stack.
Custom ops keep the CuTe compiler outside torch.compile/checkpoint tracing.
"""
import torch
import cutlass
import cutlass.cute as cute
from flash_attn.cute import utils
from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd

from musubi_tuner.minimax_h3.same_frame_body_attention import (
    SameFrameBodyFA4Mask, _compiled_create_block_mask, control_frame_metadata,
)


@cute.jit
def same_frame_mask(batch, head, m_idx, n_idx, seqlen_info, aux_tensors):
    rgb, control, times, base, window = aux_tensors
    qi = cute.make_rmem_tensor(1, cutlass.Int32)
    ki = cute.make_rmem_tensor(1, cutlass.Int32)
    qi.store(m_idx)
    ki.store(n_idx)
    # Partial final tiles still evaluate the predicate for padded indices.
    q = cutlass.min(qi[0], seqlen_info.seqlen_q - 1)
    k = cutlass.min(ki[0], seqlen_info.seqlen_k - 1)
    b = cute.make_rmem_tensor(1, cutlass.Int32)
    b.store(batch)
    batch_index = cutlass.min(b[0], base.shape[0] - 1)
    query_index = cutlass.min(q, base.shape[1] - 1)
    is_rgb = utils.scalar_to_ssa(rgb[q], cutlass.Int32)
    is_control = utils.scalar_to_ssa(control[k], cutlass.Int32)
    tq = utils.scalar_to_ssa(times[q], cutlass.Int32)
    tk = utils.scalar_to_ssa(times[k], cutlass.Int32)
    keep = utils.scalar_to_ssa(base[batch_index, query_index, k], cutlass.Int32)
    radius = utils.scalar_to_ssa(window[0], cutlass.Int32)
    return ((m_idx < seqlen_info.seqlen_q) & (n_idx < seqlen_info.seqlen_k)
            & (keep != 0) & ((is_rgb == 0) | (is_control == 0)
                             | ((tq - tk <= radius) & (tk - tq <= radius))))


def make_mask(position_ids, targets, ranges, base, batch, control_window_radius=None):
    length = position_ids.shape[0]
    device = position_ids.device
    rgb, control, times = control_frame_metadata(position_ids, targets, ranges, control_window_radius)
    rgb, control = rgb.to(torch.int32), control.to(torch.int32)
    radius = 0 if control_window_radius is None else control_window_radius
    window = torch.tensor([radius], dtype=torch.int32, device=device)
    if base is None:
        base = torch.ones(batch, 1, length, device=device, dtype=torch.bool)
    if base.ndim == 2:
        base = base[None]
    if base.dtype != torch.bool or base.shape not in (
        (1, 1, length), (batch, 1, length), (1, length, length), (batch, length, length),
    ):
        raise ValueError("Unsupported existing attention mask for same-frame body attention")
    base = base.to(device=device, dtype=torch.int32).contiguous()
    shared = base.shape[0] == 1
    key_only = base.shape[1] == 1

    def allowed(b, h, q, k):
        qc, kc = q.clamp(max=length - 1), k.clamp(max=length - 1)
        return ((q < length) & (k < length)
                & (base[0 if shared else b, 0 if key_only else qc, kc] != 0)
                & ((rgb[qc] == 0) | (control[kc] == 0) | ((times[qc] - times[kc]).abs() <= radius)))

    block_mask = _compiled_create_block_mask(
        allowed, batch, 1, length, length, device=device, BLOCK_SIZE=(128, 128),
    )
    # Forward traverses KV blocks; backward traverses Q blocks. Both partial
    # and fully allowed tiles are needed, in the pinned FA4 interface's order.
    blocks = [block_mask.kv_num_blocks, block_mask.kv_indices,
              block_mask.full_kv_num_blocks, block_mask.full_kv_indices,
              block_mask.q_num_blocks, block_mask.q_indices,
              block_mask.full_q_num_blocks, block_mask.full_q_indices]
    return SameFrameBodyFA4Mask([rgb, control, times, base, window], blocks)


@torch.library.custom_op("h3_same_frame_fa4::forward", mutates_args=())
def fa_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
               aux: list[torch.Tensor], blocks: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    sparse = BlockSparseTensorsTorch(*blocks[:4], block_size=(128, 128))
    out, lse, *_ = _flash_attn_fwd(
        q, k, v, softmax_scale=q.shape[-1] ** -.5, causal=False,
        mask_mod=same_frame_mask, aux_tensors=aux, block_sparse_tensors=sparse, return_lse=True,
    )
    return out, lse


@fa_forward.register_fake
def _forward_fake(q, k, v, aux, blocks):
    return (q.new_empty((*q.shape[:-1], v.shape[-1])),
            torch.empty((q.shape[0], q.shape[2], q.shape[1]), device=q.device, dtype=torch.float32))


@torch.library.custom_op("h3_same_frame_fa4::backward", mutates_args=())
def fa_backward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor,
                dout: torch.Tensor, lse: torch.Tensor, aux: list[torch.Tensor],
                blocks: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sparse = BlockSparseTensorsTorch(*blocks[4:], block_size=(128, 128))
    return _flash_attn_bwd(
        q, k, v, out, dout, lse, softmax_scale=q.shape[-1] ** -.5, causal=False,
        mask_mod=same_frame_mask, aux_tensors=aux, block_sparse_tensors=sparse,
    )


@fa_backward.register_fake
def _backward_fake(q, k, v, out, dout, lse, aux, blocks):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _setup_context(ctx, inputs, output):
    q, k, v, aux, blocks = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse, *aux, *blocks)
    ctx.mark_non_differentiable(lse)


def _backward(ctx, dout, dlse):
    q, k, v, out, lse, *meta = ctx.saved_tensors
    dq, dk, dv = fa_backward(q, k, v, out, dout, lse, meta[:5], meta[5:])
    return dq, dk, dv, [None] * 5, [None] * 8


fa_forward.register_autograd(_backward, setup_context=_setup_context)


def attention(q, k, v, mask):
    out, _ = fa_forward(q, k, v, mask.aux, mask.blocks)
    return out.flatten(2, 3)
