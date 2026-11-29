"""Shared helpers: synthetic adapters, the perf set, pools, CLI conventions."""
from __future__ import annotations

import argparse
import copy
import itertools

import torch

PERF_RANKS = (8, 16, 32, 64)
N_PERF = 64


def perf_spec(i: int) -> dict:
    """Perf set entry i (HANDOFF Phase 0): ranks cycle {8,16,32,64}; even ids attention-only, odd all-linear."""
    i = int(i) % N_PERF
    return dict(perf_id=i, rank=PERF_RANKS[(i // 2) % len(PERF_RANKS)], target="attn" if i % 2 == 0 else "all")


def perf_ids(target: str, n: int) -> list[int]:
    """First n perf ids with the given target class ('attn', 'all' or 'mixed')."""
    if target == "mixed":
        return list(range(n))
    want = 0 if target == "attn" else 1
    return [i for i in range(N_PERF) if i % 2 == want][:n]


def synth_adapter(shapes: dict, rank: int, seed: int, device=None, dtype=torch.bfloat16) -> dict:
    """A ~ N(0, 1/d_in), B ~ N(0, 1e-2) (variances), per HANDOFF. Returned on CPU."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device=device).manual_seed(seed)
    out = {}
    for k, (di, do) in shapes.items():
        a = torch.randn(rank, di, generator=g, device=device, dtype=torch.float32) * di ** -0.5
        b = torch.randn(do, rank, generator=g, device=device, dtype=torch.float32) * 0.1
        out[k] = (a.to(dtype).cpu(), b.to(dtype).cpu())
    return out


def adapter_bytes(shapes: dict, rank: int, elem: int = 2) -> int:
    """Payload bytes at native rank (HANDOFF 11.1), ignoring header and alignment."""
    return sum(rank * (di + do) * elem for di, do in shapes.values())


def share_copy(model: torch.nn.Module) -> torch.nn.Module:
    """Structural copy that shares parameters and buffers (for A/B module trees)."""
    memo = {id(t): t for t in itertools.chain(model.parameters(), model.buffers())}
    return copy.deepcopy(model, memo)


def load_resident(handle_or_pool, key: str, canonical: dict):
    """Register, copy to GPU and wait. Returns the slot id (not acquired)."""
    pool = getattr(handle_or_pool, "pool", handle_or_pool)
    pool.register(key, canonical)
    ev = pool.ensure_resident(key)
    if ev is not None:
        ev.synchronize()
    return pool.slot_of[key] if hasattr(pool, "slot_of") else None


def base_parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--smoke", action="store_true", help="tiny shapes, few iters; runs on CPU too")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="output CSV path (default under results/)")
    p.add_argument("--device", default=None)
    return p


def pick_device(arg=None) -> str:
    if arg:
        return arg
    return "cuda" if torch.cuda.is_available() else "cpu"


def csv_list(s, typ=str):
    return [typ(v) for v in str(s).split(",") if v != ""]
