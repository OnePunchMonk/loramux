"""Mixed-adapter LoRA for diffusers pipelines.

    handle = enable(pipe, pool)                      # patches pipe.transformer linears
    handle.register("ink", canonical)                # canonical from loramux.formats.keymaps.*
    with handle.batch(["ink", None, "fox"], [0.8, 1.0, 1.0]):
        images = pipe(prompt=[...], generator=[...]).images

A DiT forward uses linears whose inputs have different tokens per row (image stream, text stream,
joint streams, and width-1 modulation linears). RowBank keeps one BatchLoRAMeta per (rows,
tokens_per_row); metadata objects are updated in place where possible so torch.compile sees stable
tensor handles.

Rows: the leading dim of each patched linear must match the request rows (or 2x under CFG concat).
"""
from __future__ import annotations

import contextlib
import inspect
import re

import torch
import torch.nn as nn

from ..context import lora_batch
from ..layers import MuxLinear, ShrinkGroup, find_shared_input_groups
from ..metadata import build_meta, expand_cfg


class RowBank:
    """Per-row (slot, scale) for the current forward, with metadata per (rows, tokens_per_row)."""

    def __init__(self, device):
        self.device = device
        self.slots: list[int] = []
        self.scales: list[float] = []
        self.any_lora = False
        self.cfg_auto = True
        self.metas: dict = {}

    def _rows_for(self, nrows: int):
        n = len(self.slots)
        if nrows == n:
            return self.slots, self.scales
        if self.cfg_auto and nrows == 2 * n:
            return expand_cfg(self.slots, self.scales, "concat", True)
        raise RuntimeError(f"patched linear got {nrows} rows but the batch has {n} requests "
                           f"(cfg_auto={self.cfg_auto}); set rows to match the transformer batch")

    def _fill(self, key):
        slots, scales = self._rows_for(key[0])
        new = build_meta(slots, scales, key[1], device=self.device)
        old = self.metas.get(key)
        if old is None:
            self.metas[key] = new
        else:
            keep_z = old._z_ws
            old.__dict__.update(new.__dict__)
            old._z_ws = keep_z

    def update(self, slots, scales=None, cfg_auto: bool = True):
        self.slots = [int(s) for s in slots]
        self.scales = [float(c) for c in (scales if scales is not None else [1.0] * len(self.slots))]
        if len(self.scales) != len(self.slots):
            raise ValueError("slots and scales differ in length")
        self.any_lora = any(s >= 0 for s in self.slots)
        self.cfg_auto = cfg_auto
        n = len(self.slots)
        for key in list(self.metas):
            if key[0] == n or (cfg_auto and key[0] == 2 * n):
                self._fill(key)

    def prepare(self, shapes):
        """Pre-build metadata for (rows, tokens_per_row) pairs, e.g. before torch.compile."""
        for key in shapes:
            self._fill(tuple(key))

    def get(self, x: torch.Tensor):
        nrows = x.shape[0]
        ntok = x.numel() // (nrows * x.shape[-1]) if x.dim() > 2 else 1
        n = len(self.slots)
        if nrows != n and not (self.cfg_auto and nrows == 2 * n):
            self._rows_for(nrows)
        key = (nrows, ntok)
        m = self.metas.get(key)
        if m is None:
            if torch.compiler.is_compiling():
                raise RuntimeError(f"no LoRA metadata for rows={nrows}, tokens={ntok}; run one eager forward "
                                   "(or handle.prepare) with this batch before the compiled one")
            self._fill(key)
            m = self.metas[key]
        return m


class DiTMuxLinear(MuxLinear):
    """MuxLinear with per-linear (rows, N) metadata from RowBank, plus grouped shrink when configured."""

    def __init__(self, base, layer_key, pool, bank: RowBank, **kwargs):
        super().__init__(base, layer_key, pool, **kwargs)
        self.bank = bank

    def forward(self, x):
        if not self.bank.any_lora or not self.active:
            return self.base(x)
        with lora_batch(self.bank.get(x)):
            return super().forward(x)


def _set_child(root: nn.Module, name: str, mod: nn.Module):
    parent, _, child = name.rpartition(".")
    setattr(root.get_submodule(parent) if parent else root, child, mod)


def linear_shapes(model: nn.Module, patterns: list[str] | None = None) -> dict[str, tuple[int, int]]:
    pats = [re.compile(p) for p in (patterns or [r".*"])]
    inside = [n for n, m in model.named_modules() if isinstance(m, MuxLinear)]
    out = {}
    for n, m in model.named_modules():
        if not isinstance(m, nn.Linear) or any(n.startswith(p + ".") for p in inside):
            continue
        if any(p.search(n) for p in pats):
            out[n] = (m.in_features, m.out_features)
    return out


def make_pool(layer_shapes, slots=8, r_max=64, device="cuda", dtype=torch.bfloat16, cpu_capacity_bytes=None,
              *, groups=None):
    """AdapterPool with whatever constructor the installed pool has (HANDOFF 3.8 adds cpu_capacity_bytes)."""
    from ..pool import AdapterPool
    params = inspect.signature(AdapterPool.__init__).parameters
    kw = dict(slots=slots, r_max=r_max, device=device)
    if "dtype" in params:
        kw["dtype"] = dtype
    if "cpu_capacity_bytes" in params:
        kw["cpu_capacity_bytes"] = cpu_capacity_bytes if cpu_capacity_bytes is not None else 64 * 2**30
    if groups is not None and "groups" in params:
        kw["groups"] = groups
    return AdapterPool(layer_shapes, **kw)


class MixedLoRA:
    def __init__(self, model, pool, keys, originals, device, bank):
        self.model, self.pool, self.layer_keys = model, pool, keys
        self._originals = originals
        self.device = device
        self.bank = bank

    def register(self, key: str, canonical: dict):
        self.pool.register(key, canonical)

    def set_rows(self, slots, scales=None, cfg_auto: bool = True):
        self.bank.update(slots, scales, cfg_auto)

    def prepare(self, shapes):
        self.bank.prepare(shapes)

    def clear(self):
        self.bank.update([], [])

    @contextlib.contextmanager
    def rows(self, slots, scales=None, cfg_auto: bool = True):
        """Per-row pool slots (-1 = base) for forwards inside the block."""
        self.set_rows(slots, scales, cfg_auto)
        try:
            yield self.bank
        finally:
            self.clear()

    def acquire_all(self, adapter_keys, wait: bool = True) -> list[int]:
        slots, got = [], []
        try:
            for k in adapter_keys:
                if k is None:
                    slots.append(-1)
                    continue
                self.pool.ensure_resident(k)
                slots.append(self.pool.acquire(k, wait=wait))
                got.append(k)
        except Exception:
            for k in got:
                self.pool.release(k)
            raise
        return slots

    def release_all(self, adapter_keys):
        for k in adapter_keys:
            if k is not None:
                self.pool.release(k)

    @contextlib.contextmanager
    def batch(self, adapter_keys, scales=None, cfg_auto: bool = True):
        """Per-request adapter keys (None = base): make resident, pin slots, set rows."""
        keys = list(adapter_keys)
        slots = self.acquire_all(keys)
        try:
            with self.rows(slots, scales, cfg_auto) as bank:
                yield bank
        finally:
            self.release_all(keys)

    def disable(self):
        """Put the original nn.Linear modules back."""
        for k, base in self._originals.items():
            _set_child(self.model, k, base)
        self._originals = {}


def enable(pipe_or_model, pool=None, *, targets: list[str] | None = None, slots: int = 8, r_max: int = 64,
           device=None, dtype=torch.bfloat16, fused: bool = False, grouped: bool = True) -> MixedLoRA:
    """Patch the transformer's linears for mixed-adapter batches."""
    model = getattr(pipe_or_model, "transformer", pipe_or_model)
    if device is None:
        p = next(model.parameters(), None)
        device = p.device if p is not None else "cpu"
    found = linear_shapes(model, targets)
    groups = find_shared_input_groups(list(found)) if grouped else None
    if pool is None:
        pool = make_pool(found, slots=slots, r_max=r_max, device=device, dtype=dtype, groups=groups)
        keys = list(found)
    else:
        missing = [k for k in pool.layer_shapes if k not in found]
        if missing:
            raise KeyError(f"{len(missing)} pool layers are not linears of the model, e.g. {missing[:5]}")
        keys = [k for k in found if k in pool.layer_shapes]
        bad = [k for k in keys if tuple(pool.layer_shapes[k]) != found[k]]
        if bad:
            raise ValueError(f"pool shapes differ from the model at {bad[:5]}")
    bank = RowBank(device)
    shared: dict[int, ShrinkGroup] = {}
    originals = {}
    for k in keys:
        base = model.get_submodule(k)
        originals[k] = base
        g = pool.group_of(k) if grouped and pool.groups else None
        if g is None:
            mod = DiTMuxLinear(base, k, pool, bank, fused=fused)
        else:
            gid, idx, col0 = g
            if gid not in shared:
                A, rank = pool.group_buffers(gid)
                shared[gid] = ShrinkGroup(gid, A, rank, len(pool.groups[gid]))
            mod = DiTMuxLinear(base, k, pool, bank, group=shared[gid], group_idx=idx, z_col0=col0, fused=fused)
        _set_child(model, k, mod)
    return MixedLoRA(model, pool, keys, originals, device, bank)