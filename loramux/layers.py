from __future__ import annotations
import re

import torch
import torch.nn as nn

from . import ops
from .context import current


class ShrinkGroup:
    """Grouped shrink (HANDOFF 3.4): linears that read the same input share one shrink.

    The pool stores the members' A side by side, so one shrink computes Z for every member; each
    member's expand reads its own column window. The first member called on an input computes Z,
    the others reuse it when they get the very same input tensor object under the same batch
    metadata. Anything else (other call order, different input) falls back to a fresh grouped
    shrink, which is still correct, just slower. Plain int / identity checks, so dynamo traces it.
    """

    def __init__(self, gid: int, A: torch.Tensor, rank: torch.Tensor, n_members: int):
        self.gid, self.A, self.rank = gid, A, rank
        self.full = (1 << n_members) - 1
        self._x = self._m = self._z = None
        self._pending = 0

    def z_for(self, idx: int, x: torch.Tensor, x2d: torch.Tensor, m):
        bit = 1 << idx
        if self._pending & bit and self._x is x and self._m is m:
            z = self._z
            self._pending = self._pending & ~bit
            if self._pending == 0:
                self._x = self._m = self._z = None
            return z
        z = ops.lora_shrink(x2d, self.A, self.rank, m)
        rest = self.full & ~bit
        if rest:
            self._x, self._m, self._z, self._pending = x, m, z, rest
        else:
            self._x = self._m = self._z = None
            self._pending = 0
        return z

    def reset(self):
        self._x = self._m = self._z = None
        self._pending = 0


class MuxLinear(nn.Module):
    """y = base(x), then add each row's own LoRA correction in place (v1), or one fused pass (v2)."""

    def __init__(self, base: nn.Linear, layer_key: str, pool, *, group: ShrinkGroup | None = None,
                 group_idx: int = 0, z_col0: int = 0, fused: bool = False):
        super().__init__()
        self.base = base
        self.layer_key = layer_key
        self.pool = pool
        self.active = pool.has_layer(layer_key)
        if self.active:
            # Buffers never move (one arena allocated at pool init), so cache the views.
            self._A, self._B, self._rank = pool.buffers(layer_key)
        self._group, self._gidx, self._zc0 = group, group_idx, z_col0
        self.fused = bool(fused) and isinstance(base, nn.Linear)

    # nn.Linear look-alike attributes some attention processors read
    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        m = current()
        if m is None or not m.any_lora or not self.active:
            return self.base(x)
        x2 = x.reshape(-1, x.shape[-1])
        T = x2.shape[0]
        if m.total_tokens > T:
            raise ValueError(f"{self.layer_key}: batch metadata covers {m.total_tokens} tokens, input has {T}")
        if self.fused and x.is_cuda and m.total_tokens == T:
            z = self._z(x, x2, m)
            y2 = ops.linear_lora(x2, self.base.weight, self.base.bias, z, self._B, self._rank, m, self._zc0_eff())
            return y2.view(*x.shape[:-1], y2.shape[-1])
        y = self.base(x)
        y2 = y.view(-1, y.shape[-1])
        if self._group is None:
            ops.lora_apply_(y2, x2, self._A, self._B, self._rank, m)
        else:
            ops.lora_expand_(y2, self._z(x, x2, m), self._B, self._rank, m, self._zc0)
        return y

    def _z(self, x, x2, m):
        if self._group is None:
            return ops.lora_shrink(x2, self._A, self._rank, m)
        return self._group.z_for(self._gidx, x, x2, m)

    def _zc0_eff(self):
        return self._zc0 if self._group is not None else 0

    def extra_repr(self):
        g = f", group={self._group.gid}" if self._group is not None else ""
        return f"key={self.layer_key}, active={self.active}{g}, fused={self.fused}"


def patch_model(model: nn.Module, target_patterns: list[str], pool, *, fused: bool = False,
                grouped: bool = True) -> list[str]:
    """Replace linears whose qualified name matches any regex; return their keys.

    Layers in a pool group share a ShrinkGroup (grouped=False turns that off). fused=True uses the
    v2 GEMM-with-LoRA-epilogue kernel on CUDA.
    """
    pats = [re.compile(p) for p in target_patterns]
    shared: dict[int, ShrinkGroup] = {}
    keys = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, MuxLinear):          # already patched; never wrap .base again
            continue
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            if not (isinstance(child, nn.Linear) and any(p.search(full) for p in pats)):
                continue
            g = pool.group_of(full) if grouped and pool.has_layer(full) else None
            if g is None:
                new = MuxLinear(child, full, pool, fused=fused)
            else:
                gid, idx, col0 = g
                if gid not in shared:
                    A, rank = pool.group_buffers(gid)
                    shared[gid] = ShrinkGroup(gid, A, rank, len(pool.groups[gid]))
                new = MuxLinear(child, full, pool, group=shared[gid], group_idx=idx, z_col0=col0, fused=fused)
            setattr(mod, cname, new)
            keys.append(full)
    return keys


QKV_SIBLINGS = (("to_q", "to_k", "to_v"), ("add_q_proj", "add_k_proj", "add_v_proj"))


def find_shared_input_groups(layer_keys, sibling_sets=QKV_SIBLINGS) -> list[tuple[str, ...]]:
    """Groups of layer keys that read the same input, by sibling names under a common parent.

    sibling_sets entries are paths relative to the parent, e.g. ("attn.to_q", "attn.to_k",
    "attn.to_v", "proj_mlp") for a FLUX single-stream block. Only complete sets are returned.
    Pass the result as AdapterPool(groups=...).
    """
    ks = set(layer_keys)
    out, used = [], set()
    for sib in sibling_sets:
        first = sib[0]
        for k in layer_keys:
            if k == first:
                parent = ""
            elif k.endswith("." + first):
                parent = k[: -len(first) - 1]
            else:
                continue
            g = tuple(f"{parent}.{s}" if parent else s for s in sib)
            if all(m in ks for m in g) and not (used & set(g)):
                out.append(g)
                used.update(g)
    return out
