"""Public op entry points, all taking a BatchLoRAMeta.

In eager mode they call the implementation directly, which skips the custom-op dispatcher
(roughly 10 us of Python per call, times hundreds of linears per step). Under torch.compile they
emit the registered torch.library ops, which dynamo treats as single opaque nodes.
"""
import torch

from . import custom_op as _c
from .custom_op import HAVE_TRITON  # noqa: F401
from .torch_ref import lora_apply_ref_  # noqa: F401


def _compiling() -> bool:
    return torch.compiler.is_compiling()


def lora_apply_(y, x, A, B, rank, meta):
    """v1, in place: y += scale * (x @ A[slot].T) @ B[slot].T per segment. y, x are 2-D."""
    args = (y, x, A, B, rank, meta.slot_id, meta.scale, meta.seg_start, meta.seg_len, meta.max_seg_len)
    if _compiling():
        torch.ops.loramux.lora_apply_(*args)
    else:
        _c.apply_impl_(*args, z=meta.z_workspace(x.shape[0], A.shape[1], x.device))
    return y


def lora_shrink(x, A, rank, meta):
    """Z fp32 [T, A.shape[1]]. Only rows of LoRA segments and cols < rank[slot] are defined."""
    args = (x, A, rank, meta.slot_id, meta.seg_start, meta.seg_len, meta.max_seg_len)
    if _compiling():
        return torch.ops.loramux.lora_shrink(*args)
    return _c.shrink_impl(*args, z=meta.z_workspace(x.shape[0], A.shape[1], x.device))


def lora_expand_(y, z, B, rank, meta, z_col0=0):
    """In place: y += scale * z[:, z_col0:z_col0+r] @ B[slot, :, :r].T per segment."""
    args = (y, z, B, rank, meta.slot_id, meta.scale, meta.seg_start, meta.seg_len, meta.max_seg_len, z_col0)
    if _compiling():
        torch.ops.loramux.lora_expand_(*args)
    else:
        _c.expand_impl_(*args)
    return y


def linear_lora(x, weight, bias, z, B, rank, meta, z_col0=0):
    """v2: x @ weight.T + bias + per-segment LoRA, one pass on CUDA. Segments must cover all rows."""
    args = (x, weight, bias, z, B, rank, meta.slot_id, meta.scale, meta.seg_start, meta.seg_len,
            meta.max_seg_len, z_col0)
    if _compiling():
        return torch.ops.loramux.linear_lora(*args)
    return _c.linear_lora_impl(*args)


__all__ = ["lora_apply_", "lora_shrink", "lora_expand_", "linear_lora", "lora_apply_ref_", "HAVE_TRITON"]
