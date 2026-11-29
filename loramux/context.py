from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass, field
import torch


@dataclass
class BatchLoRAMeta:
    """Per-step LoRA metadata for one packed batch.

    Tiling is implicit: kernels launch a (m-tiles per segment, nseg) grid and each tile lies in one
    segment, so the only per-step device data is these four arrays (one H2D copy, see metadata.py).
    """
    seg_start: torch.Tensor   # int32 [nseg], device
    seg_len: torch.Tensor     # int32 [nseg]
    slot_id: torch.Tensor     # int32 [nseg], -1 = base model
    scale: torch.Tensor       # fp32 [nseg], user strength (alpha/r is folded into B)
    max_seg_len: int          # host int, sizes the kernel grid
    any_lora: bool            # host flag, decided when the batch is formed (no sync)
    total_tokens: int = -1    # host int, sum of seg_len (-1 = unknown)
    _z_ws: torch.Tensor | None = field(default=None, repr=False, compare=False)

    def z_workspace(self, t: int, r: int, device, *, dtype=torch.float32) -> torch.Tensor:
        """Reusable shrink buffer for one denoise step (eager only; grows monotonically per meta)."""
        z = self._z_ws
        if z is None or z.device != device or z.dtype != dtype or z.shape[0] < t or z.shape[1] < r:
            z = torch.empty(t, r, dtype=dtype, device=device)
            self._z_ws = z
        return z if z.shape[0] == t and z.shape[1] == r else z[:t, :r]

    @property
    def nseg(self) -> int:
        return self.slot_id.numel()


_current: BatchLoRAMeta | None = None


@contextmanager
def lora_batch(meta: BatchLoRAMeta):
    global _current
    prev, _current = _current, meta
    try:
        yield meta
    finally:
        _current = prev


def current() -> BatchLoRAMeta | None:
    return _current
