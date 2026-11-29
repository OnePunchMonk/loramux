"""Segmented shrink: Z[rows, :r] = X[rows] @ A[slot, :r].T for every segment that has a LoRA.

Grid is (m-tiles per segment, nseg). Program (pid_m, seg) owns rows
[seg_start + pid_m*BM, seg_start + min((pid_m+1)*BM, seg_len)), so every tile lies inside one
segment and reads exactly one adapter. Tiles are implicit: there are no per-step tile arrays,
the only metadata is seg_start / seg_len / slot_id, and BM can be autotuned freely.

Z is fp32 [T, R] (R = A.shape[1]). Only columns < rank[slot] of rows in LoRA segments are written;
everything else is left uninitialized and is never read by the expand.
"""
import torch
import triton
import triton.language as tl

from ._common import INTERPRET, acc_regs_ok, rank_block, tok_bucket


@triton.jit
def _shrink_kernel(X, A, Z, RANK, SLOT, SEG_START, SEG_LEN,
                   d_in, stride_xm, stride_as, stride_ar, stride_zm, tok_key,
                   RB: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    seg = tl.program_id(1)
    slot = tl.load(SLOT + seg)
    if slot < 0:                      # base-model segment
        return
    r = tl.load(RANK + slot)
    if r <= 0:                        # adapter does not touch this layer
        return
    seg_len = tl.load(SEG_LEN + seg)
    m0 = pid_m * BM
    if m0 >= seg_len:                 # segment shorter than the longest one
        return
    start = tl.load(SEG_START + seg)
    offs_m = m0 + tl.arange(0, BM)
    rmask = offs_m < seg_len
    rows = (start + offs_m).to(tl.int64)
    rc = tl.arange(0, RB)
    cmask = rc < r                    # live rank only; padded rows are never loaded
    offs_k = tl.arange(0, BK)
    x_ptrs = X + rows[:, None] * stride_xm + offs_k[None, :]
    a_ptrs = A + slot.to(tl.int64) * stride_as + rc[None, :] * stride_ar + offs_k[:, None]
    acc = tl.zeros((BM, RB), dtype=tl.float32)
    for k in range(0, d_in, BK):
        kmask = (k + offs_k) < d_in
        x = tl.load(x_ptrs, mask=rmask[:, None] & kmask[None, :], other=0.0)
        a = tl.load(a_ptrs, mask=cmask[None, :] & kmask[:, None], other=0.0)
        acc = tl.dot(x, a.to(x.dtype), acc)
        x_ptrs += BK
        a_ptrs += BK
    z_ptrs = Z + rows[:, None] * stride_zm + rc[None, :]
    tl.store(z_ptrs, acc, mask=rmask[:, None] & cmask[None, :])


def _configs():
    # BM=256 halves the L2 re-reads of A at large T (A is reloaded once per M-tile).
    return [triton.Config({"BM": bm, "BK": bk}, num_warps=w, num_stages=s)
            for bm in (64, 128, 256) for bk in (32, 64) for w in (4, 8) for s in (3, 4)
            if not (bm == 256 and w == 4)]


def _prune(configs, nargs, **kw):
    rb = kw.get("RB") or nargs.get("RB") or 64
    keep = [c for c in configs if acc_regs_ok(c.kwargs["BM"], rb, c.num_warps)]
    return keep or [min(configs, key=lambda c: c.kwargs["BM"] * 1000 - c.num_warps)]


_tuned = None


def _get_tuned():
    # Built lazily: some Triton versions touch the GPU driver when an autotuner is created.
    global _tuned
    if _tuned is None:
        _tuned = triton.autotune(configs=_configs(), key=["d_in", "RB", "tok_key"],
                                 prune_configs_by={"early_config_prune": _prune})(_shrink_kernel)
    return _tuned


DEFAULT_CONFIG = {"BM": 64, "BK": 32, "num_warps": 4, "num_stages": 3}


def shrink(x, A, rank, slot_id, seg_start, seg_len, max_seg_len, z=None, *, config=None):
    """x [T, d_in], A [S, R, d_in] (any slot/row stride, unit last stride), rank [S] int32.

    Returns Z fp32 [T, R]. `config` pins one config (skips autotune).
    """
    T, d_in = x.shape
    R = A.shape[1]
    if z is None:
        z = torch.empty(T, R, dtype=torch.float32, device=x.device)
    nseg = slot_id.numel()
    if nseg == 0 or max_seg_len <= 0 or T == 0:
        return z
    assert x.stride(1) == 1 and A.stride(2) == 1 and z.stride(1) == 1
    RB = rank_block(R)
    args = (x, A, z, rank, slot_id, seg_start, seg_len,
            d_in, x.stride(0), A.stride(0), A.stride(1), z.stride(0), tok_bucket(T))
    if config is not None or INTERPRET:
        c = dict(DEFAULT_CONFIG, **(config or {}))
        grid = (triton.cdiv(max_seg_len, c["BM"]), nseg)
        launch = {} if INTERPRET else {"num_warps": c["num_warps"], "num_stages": c["num_stages"]}
        _shrink_kernel[grid](*args, RB=RB, BM=c["BM"], BK=c["BK"], **launch)
    else:
        grid = lambda META: (triton.cdiv(max_seg_len, META["BM"]), nseg)  # noqa: E731
        _get_tuned()[grid](*args, RB=RB)
    return z
