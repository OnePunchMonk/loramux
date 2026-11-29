"""Lossy adapter payload compression (HANDOFF 11.2). Everything here is opt-in and off by default.

1. SVD rank truncation per module, via QR so it never forms the d_out x d_in delta.
2. FP8 (e4m3) storage of A and B with a per-row bf16 scale: quantize / dequantize helpers and a
   round-trip simulator for quality gating. The kernels still read bf16; *_fp8w kernel variants are
   not written yet.
3. Module pruning by ||B A||_F / ||W||_F.

Gate for each item: the K1c bar against the exact bf16 path (HANDOFF 11.2). Report numbers either way.
"""
from __future__ import annotations
from collections import Counter

import torch

FP8_MAX = 448.0   # largest finite float8_e4m3fn


# 1. SVD rank truncation

def svd_truncate(A, B, energy: float = 0.995, max_rank: int | None = None, min_rank: int = 0):
    """Lowest-rank (A', B') with B'A' keeping >= `energy` of ||B A||_F^2.

    QR(B) = Q1 R1, QR(A^T) = Q2 R2, SVD(R1 R2^T) = U S V^T (r x r), then
    B' = Q1 U_k S_k^1/2, A' = (Q2 V_k S_k^1/2)^T. Returns fp32 tensors and an info dict.
    """
    A32, B32 = A.double(), B.double()
    r = A.shape[0]
    if r == 0:
        return A.float(), B.float(), dict(r=0, k=0, energy=1.0, rel_err=0.0)
    q1, r1 = torch.linalg.qr(B32)          # [d_out, r], [r, r]
    q2, r2 = torch.linalg.qr(A32.T)        # [d_in, r], [r, r]
    u, s, vh = torch.linalg.svd(r1 @ r2.T)
    e = s.square()
    tot = float(e.sum())
    if tot == 0.0:
        k = 0
    else:
        cum = torch.cumsum(e, 0) / tot
        k = int(torch.searchsorted(cum, torch.tensor(energy, dtype=cum.dtype) - 1e-12).item()) + 1
        k = min(k, r)
    k = max(k, min(min_rank, r))
    if max_rank is not None:
        k = min(k, max_rank)
    sq = s[:k].sqrt()
    Bp = (q1 @ u[:, :k]) * sq
    Ap = ((q2 @ vh[:k].T) * sq).T
    kept = float(e[:k].sum() / tot) if tot else 1.0
    return Ap.float().contiguous(), Bp.float().contiguous(), dict(r=r, k=k, energy=kept,
                                                                    rel_err=max(0.0, 1.0 - kept) ** 0.5)


def svd_truncate_adapter(tensors: dict, energy: float = 0.995, max_rank: int | None = None):
    """Truncate every module. Returns (tensors, report) with an effective-rank histogram.
    Modules whose delta is exactly zero end up with rank 0 and are dropped."""
    out, per = {}, {}
    for k, (a, b) in tensors.items():
        a2, b2, info = svd_truncate(a, b, energy, max_rank)
        per[k] = info
        if info["k"] > 0:
            out[k] = (a2, b2)
    hist = Counter(v["k"] for v in per.values())
    r_in = sum(v["r"] for v in per.values())
    r_out = sum(v["k"] for v in per.values())
    return out, dict(per_module=per, rank_hist=dict(sorted(hist.items())), rank_sum_in=r_in, rank_sum_out=r_out,
                     dropped=[k for k in tensors if k not in out])


# 2. FP8 e4m3 with a per-row bf16 scale

def quantize_fp8_rows(t: torch.Tensor):
    """t [rows, cols] -> (q float8_e4m3fn [rows, cols], scale bf16 [rows]); t ~= q * scale[:, None].
    For A [r, d_in] a row is one rank vector; for B [d_out, r] a row is one output channel."""
    x = t.float()
    amax = x.abs().amax(dim=1)
    scale = torch.where(amax > 0, amax / FP8_MAX, torch.ones_like(amax)).to(torch.bfloat16)
    q = (x / scale.float()[:, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q, scale


def dequantize_fp8_rows(q: torch.Tensor, scale: torch.Tensor, dtype=torch.bfloat16):
    return (q.float() * scale.float()[:, None]).to(dtype)


def fp8_adapter(tensors: dict) -> dict:
    """{key: (A, B)} -> {key: ((qA, sA), (qB, sB))}."""
    return {k: (quantize_fp8_rows(a), quantize_fp8_rows(b)) for k, (a, b) in tensors.items()}


def fp8_roundtrip_adapter(tensors: dict, dtype=torch.bfloat16):
    """Quantize then dequantize, so the quality gate can run on today's bf16 kernels.
    Returns (tensors, report) with bytes and the relative error of each module's delta."""
    out, per = {}, {}
    b16 = b8 = 0
    for k, (a, b) in tensors.items():
        (qa, sa), (qb, sb) = quantize_fp8_rows(a), quantize_fp8_rows(b)
        a2, b2 = dequantize_fp8_rows(qa, sa, dtype), dequantize_fp8_rows(qb, sb, dtype)
        out[k] = (a2, b2)
        per[k] = delta_rel_err(a, b, a2, b2)
        b16 += (a.numel() + b.numel()) * 2
        b8 += qa.numel() + qb.numel() + (sa.numel() + sb.numel()) * 2
    return out, dict(per_module_rel_err=per, bf16_bytes=b16, fp8_bytes=b8,
                     ratio=b8 / b16 if b16 else 1.0)


# 3. Module pruning

def delta_fro(A, B) -> float:
    """||B A||_F without forming B A: trace((B^T B)(A A^T))."""
    a, b = A.double(), B.double()
    return float(((b.T @ b) * (a @ a.T)).sum().clamp_min(0).sqrt())


def delta_rel_err(A, B, A2, B2) -> float:
    """||B A - B2 A2||_F / ||B A||_F, via the stacked factors [B, -B2] [A; A2]."""
    a = torch.cat([A.double(), A2.double()], 0)
    b = torch.cat([B.double(), -B2.double()], 1)
    ref = delta_fro(A, B)
    return delta_fro(a, b) / ref if ref > 0 else 0.0


def prune_modules(tensors: dict, base_norms: dict, threshold: float = 1e-4):
    """Drop modules with ||B A||_F / ||W||_F < threshold. base_norms: {key: ||W||_F (float) or W}."""
    kept, ratios = {}, {}
    for k, (a, b) in tensors.items():
        w = base_norms[k]
        wn = float(w.double().norm()) if torch.is_tensor(w) else float(w)
        ratio = delta_fro(a, b) / wn if wn > 0 else float("inf")
        ratios[k] = ratio
        if ratio >= threshold:
            kept[k] = (a, b)
    return kept, dict(ratios=ratios, pruned=[k for k in tensors if k not in kept], threshold=threshold)


def compress_adapter(tensors: dict, *, svd_energy: float | None = None, svd_max_rank: int | None = None,
                     prune_threshold: float | None = None, base_norms: dict | None = None):
    """Opt-in pipeline: prune, then SVD-truncate. With the defaults it returns the input unchanged."""
    report = {}
    if prune_threshold is not None:
        if base_norms is None:
            raise ValueError("pruning needs base weight norms")
        tensors, report["prune"] = prune_modules(tensors, base_norms, prune_threshold)
    if svd_energy is not None:
        tensors, report["svd"] = svd_truncate_adapter(tensors, svd_energy, svd_max_rank)
    return tensors, report
