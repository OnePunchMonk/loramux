"""Segmented expand-add, in place: Y[rows, n-tile] += scale[s] * Z[rows, c0:c0+r] @ B[slot, n-tile, :r].T

Grid is (n-tiles, m-tiles per segment, nseg); same implicit tiling as the shrink. The rank loop
runs only over the live rank of the slot (runtime bound), in BK chunks, so a rank-8 adapter in a
rank-64 pool costs one 16-wide chunk. Z stays fp32 and the small MMA runs in tf32: rounding Z to
bf16 first would add a second bf16 rounding on top of the unavoidable one on Y.

`z_col0` lets several layers read their own column window of one grouped Z (grouped shrink).
"""
import torch
import triton
import triton.language as tl

from ._common import INTERPRET, acc_regs_ok, rank_block, tok_bucket


@triton.jit
def _expand_kernel(Y, Z, B, RANK, SLOT, SCALE, SEG_START, SEG_LEN,
                   d_out, stride_ym, stride_zm, z_col0, stride_bs, stride_bn, tok_key, rb_key,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    seg = tl.program_id(2)
    slot = tl.load(SLOT + seg)
    if slot < 0:
        return
    r = tl.load(RANK + slot)
    if r <= 0:
        return
    seg_len = tl.load(SEG_LEN + seg)
    m0 = pid_m * BM
    if m0 >= seg_len:
        return
    start = tl.load(SEG_START + seg)
    scale = tl.load(SCALE + seg)
    offs_m = m0 + tl.arange(0, BM)
    rmask = offs_m < seg_len
    rows = (start + offs_m).to(tl.int64)
    cols = pid_n * BN + tl.arange(0, BN)
    nmask = cols < d_out
    y_ptrs = Y + rows[:, None] * stride_ym + cols[None, :]
    ymask = rmask[:, None] & nmask[None, :]
    y = tl.load(y_ptrs, mask=ymask, other=0.0)      # issued early, overlaps the rank loop
    offs_k = tl.arange(0, BK)
    z_ptrs = Z + rows[:, None] * stride_zm + z_col0 + offs_k[None, :]
    b_ptrs = B + slot.to(tl.int64) * stride_bs + cols[None, :].to(tl.int64) * stride_bn + offs_k[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, r, BK):
        kmask = (k + offs_k) < r
        z = tl.load(z_ptrs, mask=rmask[:, None] & kmask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=nmask[None, :] & kmask[:, None], other=0.0)
        acc = tl.dot(z, b.to(tl.float32), acc, input_precision="tf32")
        z_ptrs += BK
        b_ptrs += BK
    out = y.to(tl.float32) + acc * scale
    tl.store(y_ptrs, out.to(Y.dtype.element_ty), mask=ymask)


def _configs():
    return [triton.Config({"BM": bm, "BN": bn, "BK": bk}, num_warps=w, num_stages=s)
            for bm in (64, 128) for bn in (64, 128, 256) for bk in (16, 32, 64)
            for w in (4, 8) for s in (3, 4)]


def _prune(configs, nargs, **kw):
    rb = nargs.get("rb_key") or kw.get("rb_key") or 64
    keep, seen = [], set()
    for c in configs:
        bm, bn, bk = c.kwargs["BM"], c.kwargs["BN"], c.kwargs["BK"]
        if bk > rb or not acc_regs_ok(bm, bn, c.num_warps):
            continue
        stages = c.num_stages if bk < rb else 3      # one rank chunk: stages do not matter
        sig = (bm, bn, bk, c.num_warps, stages)
        if sig in seen:
            continue
        seen.add(sig)
        keep.append(c)
    return keep or configs[:1]


_tuned = None


def _get_tuned():
    global _tuned
    if _tuned is None:
        # restore_value: autotune runs the kernel many times, and it accumulates into Y.
        _tuned = triton.autotune(configs=_configs(), key=["d_out", "rb_key", "tok_key"],
                                 prune_configs_by={"early_config_prune": _prune},
                                 restore_value=["Y"])(_expand_kernel)
    return _tuned


DEFAULT_CONFIG = {"BM": 64, "BN": 128, "BK": 32, "num_warps": 4, "num_stages": 3}


def expand_add_(y, z, B, rank, slot_id, scale, seg_start, seg_len, max_seg_len, z_col0=0, *, config=None):
    """y [T, d_out] (updated in place), z fp32 [T, *], B [S, d_out, R], rank [S] int32."""
    T, d_out = y.shape
    nseg = slot_id.numel()
    if nseg == 0 or max_seg_len <= 0 or T == 0:
        return y
    assert y.stride(1) == 1 and z.stride(1) == 1 and B.stride(2) == 1
    rb = rank_block(B.shape[2])
    args = (y, z, B, rank, slot_id, scale, seg_start, seg_len,
            d_out, y.stride(0), z.stride(0), int(z_col0), B.stride(0), B.stride(1), tok_bucket(T), rb)
    if config is not None or INTERPRET:
        c = dict(DEFAULT_CONFIG, **(config or {}))
        grid = (triton.cdiv(d_out, c["BN"]), triton.cdiv(max_seg_len, c["BM"]), nseg)
        launch = {} if INTERPRET else {"num_warps": c["num_warps"], "num_stages": c["num_stages"]}
        _expand_kernel[grid](*args, BM=c["BM"], BN=c["BN"], BK=c["BK"], **launch)
    else:
        grid = lambda META: (triton.cdiv(d_out, META["BN"]), triton.cdiv(max_seg_len, META["BM"]), nseg)  # noqa: E731
        _get_tuned()[grid](*args)
    return y
