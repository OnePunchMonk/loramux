"""torch.library custom ops, so torch.compile sees one opaque node per call and no graph breaks.

Ops (all take the segment metadata of BatchLoRAMeta unpacked; max_seg_len is a host int):
  loramux::lora_apply_   (y!, x, A, B, rank, slot_id, scale, seg_start, seg_len, max_seg_len)        v1: shrink + expand-add
  loramux::lora_shrink   (x, A, rank, slot_id, seg_start, seg_len, max_seg_len) -> Z fp32 [T, R]
  loramux::lora_expand_  (y!, z, B, rank, slot_id, scale, seg_start, seg_len, max_seg_len, z_col0)
  loramux::linear_lora   (x, weight, bias?, z, B, rank, slot_id, scale, seg_start, seg_len, max_seg_len, z_col0) -> y   v2

CUDA tensors use the Triton kernels when Triton imports; everything else uses torch_ref.
No `from __future__ import annotations` here: custom_op reads the real annotations.
"""
from typing import Optional

import torch
from torch import Tensor

from . import torch_ref as ref

try:
    from . import triton_expand_add as _te
    from . import triton_gemm_lora as _tg
    from . import triton_shrink as _ts
    HAVE_TRITON = True
except Exception:  # CPU-only env, or no triton
    HAVE_TRITON = False


def _triton_ok(t: Tensor) -> bool:
    return HAVE_TRITON and t.is_cuda


# Plain implementations. The public wrappers in loramux.ops call these directly in eager mode.

def shrink_impl(x, A, rank, slot_id, seg_start, seg_len, max_seg_len, z=None):
    if _triton_ok(x):
        return _ts.shrink(x, A, rank, slot_id, seg_start, seg_len, max_seg_len, z=z)
    return ref.shrink_ref(x, A, rank, slot_id, seg_start, seg_len, z=z)


def expand_impl_(y, z, B, rank, slot_id, scale, seg_start, seg_len, max_seg_len, z_col0=0):
    if _triton_ok(y):
        _te.expand_add_(y, z, B, rank, slot_id, scale, seg_start, seg_len, max_seg_len, z_col0)
    else:
        ref.expand_ref_(y, z, B, rank, slot_id, scale, seg_start, seg_len, z_col0)


def apply_impl_(y, x, A, B, rank, slot_id, scale, seg_start, seg_len, max_seg_len, z=None):
    z = shrink_impl(x, A, rank, slot_id, seg_start, seg_len, max_seg_len, z=z)
    expand_impl_(y, z, B, rank, slot_id, scale, seg_start, seg_len, max_seg_len, 0)


def linear_lora_impl(x, weight, bias, z, B, rank, slot_id, scale, seg_start, seg_len, max_seg_len, z_col0=0):
    if _triton_ok(x) and x.dtype in (torch.bfloat16, torch.float16):
        return _tg.gemm_lora(x, weight, bias, z, B, rank, slot_id, scale, seg_start, seg_len, max_seg_len, z_col0)
    return ref.linear_lora_ref(x, weight, bias, z, B, rank, slot_id, scale, seg_start, seg_len, z_col0)


# Registered ops.

@torch.library.custom_op("loramux::lora_apply_", mutates_args=("y",))
def _lora_apply_op(y: Tensor, x: Tensor, A: Tensor, B: Tensor, rank: Tensor, slot_id: Tensor, scale: Tensor,
                   seg_start: Tensor, seg_len: Tensor, max_seg_len: int) -> None:
    apply_impl_(y, x, A, B, rank, slot_id, scale, seg_start, seg_len, max_seg_len)


@_lora_apply_op.register_fake
def _(y, x, A, B, rank, slot_id, scale, seg_start, seg_len, max_seg_len):
    return None


@torch.library.custom_op("loramux::lora_shrink", mutates_args=())
def _lora_shrink_op(x: Tensor, A: Tensor, rank: Tensor, slot_id: Tensor, seg_start: Tensor, seg_len: Tensor,
                    max_seg_len: int) -> Tensor:
    return shrink_impl(x, A, rank, slot_id, seg_start, seg_len, max_seg_len)


@_lora_shrink_op.register_fake
def _(x, A, rank, slot_id, seg_start, seg_len, max_seg_len):
    return x.new_empty((x.shape[0], A.shape[1]), dtype=torch.float32)


@torch.library.custom_op("loramux::lora_expand_", mutates_args=("y",))
def _lora_expand_op(y: Tensor, z: Tensor, B: Tensor, rank: Tensor, slot_id: Tensor, scale: Tensor,
                    seg_start: Tensor, seg_len: Tensor, max_seg_len: int, z_col0: int) -> None:
    expand_impl_(y, z, B, rank, slot_id, scale, seg_start, seg_len, max_seg_len, z_col0)


@_lora_expand_op.register_fake
def _(y, z, B, rank, slot_id, scale, seg_start, seg_len, max_seg_len, z_col0):
    return None


@torch.library.custom_op("loramux::linear_lora", mutates_args=())
def _linear_lora_op(x: Tensor, weight: Tensor, bias: Optional[Tensor], z: Tensor, B: Tensor, rank: Tensor,
                    slot_id: Tensor, scale: Tensor, seg_start: Tensor, seg_len: Tensor, max_seg_len: int,
                    z_col0: int) -> Tensor:
    return linear_lora_impl(x, weight, bias, z, B, rank, slot_id, scale, seg_start, seg_len, max_seg_len, z_col0)


@_linear_lora_op.register_fake
def _(x, weight, bias, z, B, rank, slot_id, scale, seg_start, seg_len, max_seg_len, z_col0):
    return x.new_empty((x.shape[0], weight.shape[0]))
