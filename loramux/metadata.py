"""Per-step batch metadata.

Built from host lists (known when the batch is formed), packed into one pinned int32 buffer and
moved with a single non_blocking copy, so there is no host sync and one H2D per step. The pinned
buffer comes from torch's caching host allocator, which does not reuse it until the copy is done.
"""
from __future__ import annotations
import numpy as np
import torch

from .context import BatchLoRAMeta


def expand_cfg(slots, scales, layout: str, cfg: bool):
    """Per-request (slot, scale) -> per-row lists after CFG duplication.

    layout 'concat':      [cond_0..cond_n, uncond_0..uncond_n]
    layout 'interleaved': [cond_0, uncond_0, cond_1, uncond_1, ...]
    Both halves of a request use the same adapter.
    """
    if not cfg:
        return list(slots), list(scales)
    if layout == "concat":
        return list(slots) * 2, list(scales) * 2
    if layout == "interleaved":
        return [s for s in slots for _ in (0, 1)], [c for c in scales for _ in (0, 1)]
    raise ValueError(f"unknown CFG layout {layout!r}")


def _rows(slots, scales, tokens_per_row, cfg, layout, seg_len):
    slots, scales = expand_cfg(slots, scales, layout, cfg)
    n = len(slots)
    if len(scales) != n:
        raise ValueError("slots and scales differ in length")
    if seg_len is None:
        lens = np.full(n, int(tokens_per_row), dtype=np.int64)
    else:
        lens = np.asarray(list(seg_len), dtype=np.int64)
        if lens.shape[0] != n:
            raise ValueError(f"seg_len has {lens.shape[0]} entries, expected {n}")
    if (lens < 0).any():
        raise ValueError("negative segment length")
    sl = np.asarray(slots, dtype=np.int64)
    sc = np.asarray(scales, dtype=np.float32)
    sl = np.where(sc == 0, -1, sl)          # strength 0 is the base model, skip the work
    starts = np.zeros(n, dtype=np.int64)
    if n > 1:
        np.cumsum(lens[:-1], out=starts[1:])
    return starts, lens, sl, sc


def _fill(host: torch.Tensor, n: int, starts, lens, slots, scales):
    h = host.numpy()
    h[0:n] = starts
    h[n:2 * n] = lens
    h[2 * n:3 * n] = slots
    h[3 * n:4 * n] = scales.view(np.int32)


def build_meta(slots, scales, tokens_per_row, *, cfg=False, layout="concat",
               seg_len=None, bm=None, device="cpu") -> BatchLoRAMeta:
    """slots[i] = pool slot of request i (-1 = base). One segment per row unless seg_len is given.

    `bm` is accepted for backward compatibility and ignored (tiling is implicit now).
    """
    starts, lens, sl, sc = _rows(slots, scales, tokens_per_row, cfg, layout, seg_len)
    n = len(sl)
    dev = torch.device(device)
    host = torch.empty(4 * n, dtype=torch.int32, pin_memory=dev.type == "cuda")
    _fill(host, n, starts, lens, sl, sc)
    buf = host.to(dev, non_blocking=True) if dev.type != "cpu" else host
    return BatchLoRAMeta(
        seg_start=buf[0:n], seg_len=buf[n:2 * n], slot_id=buf[2 * n:3 * n],
        scale=buf[3 * n:4 * n].view(torch.float32),
        max_seg_len=int(lens.max()) if n else 0,
        any_lora=bool((sl >= 0).any()),
        total_tokens=int(lens.sum()),
    )


def implicit_tiles(seg_len, bm: int):
    """The live tiles the kernels run, as (seg, row0, row_end) host tuples. For tests and debugging."""
    out, acc = [], 0
    for i, n in enumerate(seg_len):
        for t in range(0, n, bm):
            out.append((i, acc + t, acc + min(t + bm, n)))
        acc += n
    return out


class StaticBatchMeta:
    """Fixed-capacity metadata for CUDA graphs (HANDOFF 3.7 / 11.4 item 8).

    Device buffers never move, so a captured graph keeps pointing at them; update() rewrites them
    in place (one async copy) before each replay. Unused rows get slot -1, so padded batch rows
    run the base model only. any_lora is always True, so the LoRA ops are part of the capture.
    """

    def __init__(self, capacity: int, tokens_per_row: int, device="cuda"):
        self.capacity, self.tokens_per_row = int(capacity), int(tokens_per_row)
        self.device = torch.device(device)
        c = self.capacity
        self._buf = torch.zeros(4 * c, dtype=torch.int32, device=self.device)
        self.meta = BatchLoRAMeta(
            seg_start=self._buf[0:c], seg_len=self._buf[c:2 * c], slot_id=self._buf[2 * c:3 * c],
            scale=self._buf[3 * c:4 * c].view(torch.float32),
            max_seg_len=self.tokens_per_row, any_lora=True, total_tokens=c * self.tokens_per_row)
        self.update([], [])

    def update(self, slots, scales, *, cfg=False, layout="concat") -> BatchLoRAMeta:
        slots, scales = expand_cfg(slots, scales, layout, cfg)
        if len(slots) > self.capacity:
            raise ValueError(f"{len(slots)} rows > capacity {self.capacity}")
        pad = self.capacity - len(slots)
        starts, lens, sl, sc = _rows(list(slots) + [-1] * pad, list(scales) + [0.0] * pad,
                                     self.tokens_per_row, False, "concat", None)
        host = torch.empty(4 * self.capacity, dtype=torch.int32, pin_memory=self.device.type == "cuda")
        _fill(host, self.capacity, starts, lens, sl, sc)
        self._buf.copy_(host, non_blocking=self.device.type == "cuda")
        return self.meta
