"""diffusers integration: patch a pipeline's transformer and set per-step batch metadata with a forward pre-hook.

    pool = AdapterPool({}, slots=8, r_max=64, device="cuda")
    enable(pipe, pool, "attn")                 # registers layer shapes in the pool, wraps the linears
    pool.register_blob("a", "a.lmx"); pool.ensure_resident("a"); pool.wait("a")  # acquire needs it loaded
    with mixed_lora(pipe, [pool.acquire("a"), -1], [1.0, 1.0]):
        pipe(...)                              # request 0 uses adapter "a", request 1 the base model
    disable(pipe)

CFG is detected from the batch dimension of the transformer's `hidden_states` at call time: B == n_req is a plain
call (this also covers pipelines that call the transformer twice, cond then uncond, as Qwen-Image does), and
B == 2 * n_req is a CFG-duplicated batch (diffusers' torch.cat([x] * 2) = layout "concat", or "interleaved").
Anything else raises. A fresh BatchLoRAMeta is built for every transformer call, so its cached segment views
live for exactly one denoise step.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn

from ..layers import patch_keys, select_linears, unpatch_model
from ..metadata import build_meta

_ATTN = r"(^|\.)attn\."
_STATE = "_loramux_state"


def linear_shapes(model: nn.Module, patterns: list[str]) -> dict[str, tuple[int, int]]:
    """{qualified name: (d_in, d_out)} of the nn.Linear modules matching any regex."""
    return select_linears(model, patterns)


def make_pool(shapes: dict[str, tuple[int, int]], *, slots: int, r_max: int, device="cpu",
              dtype: torch.dtype = torch.float32, **kw):
    """An AdapterPool pre-registered with these layer shapes."""
    from ..pool import AdapterPool
    return AdapterPool(shapes, slots=slots, r_max=r_max, device=device, dtype=dtype, **kw)


class Handle(list):
    """What enable() returns: the patched layer keys (it is a list), plus name-keyed adapter helpers.

    register(key, {layer: (A, B)}) loads an in-memory adapter into the pool; batch(keys, scales) is a context
    manager running the model with per-request adapters named by key (None = base model); acquire_all /
    set_rows / release_all drive the metadata directly for compiled graphs. disable() restores the model.
    """

    def __init__(self, model: nn.Module, pool, keys: list[str]):
        super().__init__(keys)
        self.model, self.pool = model, pool
        self._meta = None

    def register(self, key: str, tensors: dict, *, wait: bool = True):
        self.pool.register(key, tensors)
        self.pool.ensure_resident(key)
        if wait:
            self.pool.wait(key)

    def acquire_all(self, keys) -> list[int]:
        return [-1 if k is None else self.pool.acquire(k) for k in keys]

    def release_all(self, keys):
        from .. import context
        for k in keys:
            if k is not None:
                self.pool.release(k)
        if self._meta is not None and context._current is self._meta:
            context._current = None     # do not leak rows set via set_rows into later calls

    def set_rows(self, slots, scales):
        """Set the per-request (slot, scale) rows for the next forward calls (no hooks; for compiled graphs)."""
        from .. import context
        self._meta = build_meta(list(slots), list(scales), device=self.pool.device, r_max=self.pool.r_max,
                                rank_of_slot=self.pool.slot_rank, per_row_2d=True)
        context._current = self._meta
        return self._meta

    @contextmanager
    def batch(self, keys, scales, *, cfg_layout: str = "concat"):
        """Per-request adapters by name for every forward inside the block. Raises RuntimeError when the
        input batch does not match len(keys) (or 2 * len(keys) for CFG)."""
        from .. import context
        keys, scales = list(keys), [float(s) for s in scales]
        if len(keys) != len(scales):
            raise ValueError(f"{len(keys)} keys but {len(scales)} scales")
        slots = self.acquire_all(keys)
        n = len(slots)
        saved: list = []

        @torch.compiler.disable
        def pre(module, args, kwargs):
            hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            b = hs.shape[0]
            if b not in (n, 2 * n):
                raise RuntimeError(f"batch is {b} rows but batch() has {n} requests; expected {n} or {2 * n}")
            meta = build_meta(slots, scales, cfg_layout=cfg_layout, rank_of_slot=self.pool.slot_rank,
                              r_max=self.pool.r_max, device=self.pool.device, per_row_2d=True)
            saved.append(context._current)
            context._current = meta

        @torch.compiler.disable
        def post(module, args, kwargs, output):
            if saved:
                context._current = saved.pop()

        h1 = self.model.register_forward_pre_hook(pre, with_kwargs=True)
        h2 = self.model.register_forward_hook(post, with_kwargs=True, always_call=True)
        try:
            yield self
        finally:
            h1.remove()
            h2.remove()
            while saved:
                context._current = saved.pop()
            self.release_all(keys)

    def disable(self) -> list[str]:
        return disable(self.model)


def _model(pipe) -> nn.Module:
    if isinstance(pipe, nn.Module):
        return pipe
    tr = getattr(pipe, "transformer", None)
    if tr is None:
        raise ValueError("pipeline has no .transformer; pass the transformer module itself")
    return tr


def _patterns(targets) -> list[str]:
    if targets == "attn":
        return [_ATTN]
    if targets == "all":
        return [""]
    if isinstance(targets, str):
        raise TypeError(f"targets must be 'attn', 'all' or a list of regexes, got {targets!r}")
    return list(targets)


def enable(pipe, pool, targets=None) -> Handle:
    """Wrap the targeted nn.Linear modules of pipe.transformer; returns a Handle (a list of the patched keys
    plus name-keyed adapter helpers).

    targets: "attn" (linears under an `.attn.` module), "all" (every nn.Linear, including embedders and
    modulation), a list of regexes searched against the qualified module name, or None (the default) for every
    linear already registered in the pool — build the pool first with make_pool(shapes, ...). The pool's layer
    shapes are registered from the model first, so adapters can be registered right after."""
    model = _model(pipe)
    if getattr(pipe, _STATE, None) is not None or getattr(model, _STATE, None) is not None:
        raise RuntimeError("loramux is already enabled on this pipeline; call disable() first")
    from .. import context
    context._current = None        # a fresh enable must not inherit a stale batch from a previous one
    if targets is None:
        if not pool.layer_shapes:
            raise ValueError("targets=None patches the pool's layers, but the pool has none; "
                             "pass targets or register shapes first")
        keys = patch_keys(model, list(pool.layer_shapes), pool)
    else:
        shapes = select_linears(model, _patterns(targets))
        if not shapes:
            raise ValueError(f"targets {targets!r} match no nn.Linear in the model")
        pool.add_layers(shapes)
        keys = patch_keys(model, shapes, pool)
    setattr(model, _STATE, {"pool": pool, "keys": keys})
    return Handle(model, pool, keys)


def disable(pipe) -> list[str]:
    """Restore the original linears (the same module objects, so outputs are bit-exact)."""
    model = _model(pipe)
    if getattr(model, _STATE, None) is None:
        return []
    keys = unpatch_model(model)
    delattr(model, _STATE)
    return keys


@contextmanager
def mixed_lora(pipe, req_slots, req_scales, *, cfg_layout: str = "concat"):
    """Per-request adapters for every transformer call inside the block.

    req_slots[i]: pool slot of request i (-1 = base model); req_scales[i]: its LoRA strength."""
    from .. import context

    model = _model(pipe)
    state = getattr(model, _STATE, None)
    if state is None:
        raise RuntimeError("call enable(pipe, pool) first")
    if state.get("mixed"):
        raise RuntimeError("mixed_lora contexts cannot be nested on one model")
    pool = state["pool"]
    slots, scales = list(req_slots), [float(s) for s in req_scales]
    n = len(slots)
    saved: list = []

    # The hooks run eagerly even when the transformer is torch.compile'd: they only build host-side metadata,
    # and tracing them would guard on every slot value (a recompile per batch composition).
    @torch.compiler.disable
    def pre(module, args, kwargs):
        hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        b = hs.shape[0]
        if b not in (n, 2 * n):
            raise ValueError(f"transformer batch is {b} rows but mixed_lora has {n} requests; "
                             f"expected {n} or {2 * n} (CFG)")
        meta = build_meta(slots, scales, cfg_layout=cfg_layout, rank_of_slot=pool.slot_rank, r_max=pool.r_max,
                          device=pool.device, per_row_2d=True)
        saved.append(context._current)
        context._current = meta

    @torch.compiler.disable
    def post(module, args, kwargs, output):
        if saved:
            context._current = saved.pop()

    state["mixed"] = True
    h1 = model.register_forward_pre_hook(pre, with_kwargs=True)
    h2 = model.register_forward_hook(post, with_kwargs=True, always_call=True)
    try:
        yield
    finally:
        state["mixed"] = False
        h1.remove()
        h2.remove()
        while saved:                       # a pre-hook that ran but whose forward never completed
            context._current = saved.pop()
