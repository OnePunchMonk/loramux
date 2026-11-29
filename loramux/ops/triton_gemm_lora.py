"""Kernel v2 (HANDOFF 3.5): base GEMM with the LoRA expand fused into the epilogue.

    Y = X @ W.T (+ bias) + scale_s * Z_s @ B[slot_s].T

One pass, no Y read-modify-write. M-tiles are laid out per segment (each M-tile lies in one
segment, so the epilogue reads one adapter); base-model segments (slot -1) and layers the adapter
does not touch (rank 0) skip the epilogue but still get the base GEMM. Segments must cover all T
rows (the wrapper checks this on the host).

Z comes from the shrink (fp32, optionally a column window of a grouped Z). bf16/fp16 only.
"""
import torch
import triton
import triton.language as tl

from ._common import INTERPRET, rank_block, tok_bucket


@triton.jit
def _gemm_lora_kernel(X, W, BIAS, Y, Z, B, RANK, SLOT, SCALE, SEG_START, SEG_LEN,
                      d_in, d_out, nseg, max_seg_len,
                      stride_xm, stride_wn, stride_ym, stride_zm, z_col0, stride_bs, stride_bn,
                      tok_key, rb_key,
                      HAS_BIAS: tl.constexpr, BKR: tl.constexpr,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    mt_per_seg = tl.cdiv(max_seg_len, BM)
    n_m = mt_per_seg * nseg
    n_n = tl.cdiv(d_out, BN)
    # Grouped ordering: GROUP_M consecutive M-tiles sweep N together, so W tiles stay in L2.
    width = GROUP_M * n_n
    gid = pid // width
    first_m = gid * GROUP_M
    gsize = tl.minimum(n_m - first_m, GROUP_M)
    pid_m = first_m + ((pid % width) % gsize)
    pid_n = (pid % width) // gsize
    seg = pid_m // mt_per_seg
    m0 = (pid_m % mt_per_seg) * BM
    seg_len = tl.load(SEG_LEN + seg)
    if m0 >= seg_len:
        return
    start = tl.load(SEG_START + seg)
    offs_m = m0 + tl.arange(0, BM)
    rmask = offs_m < seg_len
    rows = (start + offs_m).to(tl.int64)
    cols = pid_n * BN + tl.arange(0, BN)
    nmask = cols < d_out
    offs_k = tl.arange(0, BK)
    x_ptrs = X + rows[:, None] * stride_xm + offs_k[None, :]
    w_ptrs = W + cols[None, :].to(tl.int64) * stride_wn + offs_k[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, d_in, BK):
        kmask = (k + offs_k) < d_in
        x = tl.load(x_ptrs, mask=rmask[:, None] & kmask[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=nmask[None, :] & kmask[:, None], other=0.0)
        acc = tl.dot(x, w, acc)
        x_ptrs += BK
        w_ptrs += BK
    # LoRA epilogue: small extra MMAs per live rank chunk, still in registers. They run in the
    # input dtype, the same MMA kind as the K-loop, so the accumulator keeps its layout (a tf32
    # dot here would force a layout conversion of the whole tile on Hopper). Z is split into
    # hi + lo halves, which keeps ~16 mantissa bits of the fp32 Z.
    slot = tl.load(SLOT + seg)
    if slot >= 0:
        r = tl.load(RANK + slot)
        scale = tl.load(SCALE + seg)
        offs_r = tl.arange(0, BKR)
        z_ptrs = Z + rows[:, None] * stride_zm + z_col0 + offs_r[None, :]
        b_ptrs = B + slot.to(tl.int64) * stride_bs + cols[None, :].to(tl.int64) * stride_bn + offs_r[:, None]
        for kr in range(0, r, BKR):
            km = (kr + offs_r) < r
            z = tl.load(z_ptrs, mask=rmask[:, None] & km[None, :], other=0.0) * scale
            b = tl.load(b_ptrs, mask=nmask[None, :] & km[:, None], other=0.0).to(X.dtype.element_ty)
            z_hi = z.to(X.dtype.element_ty)
            z_lo = (z - z_hi.to(tl.float32)).to(X.dtype.element_ty)
            acc = tl.dot(z_hi, b, acc)
            acc = tl.dot(z_lo, b, acc)
            z_ptrs += BKR
            b_ptrs += BKR
    if HAS_BIAS:
        bias = tl.load(BIAS + cols, mask=nmask, other=0.0)
        acc += bias.to(tl.float32)[None, :]
    y_ptrs = Y + rows[:, None] * stride_ym + cols[None, :]
    tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=rmask[:, None] & nmask[None, :])


def _configs():
    cfgs = [(128, 256, 64, 8, 3), (128, 128, 64, 8, 4), (128, 128, 64, 4, 4), (256, 128, 64, 8, 3),
            (64, 256, 64, 4, 4), (128, 64, 64, 4, 4), (64, 128, 64, 4, 4), (128, 128, 32, 4, 4),
            (64, 64, 64, 4, 4)]
    return [triton.Config({"BM": bm, "BN": bn, "BK": bk, "GROUP_M": 8}, num_warps=w, num_stages=s)
            for bm, bn, bk, w, s in cfgs]


_tuned = None


def _get_tuned():
    global _tuned
    if _tuned is None:
        _tuned = triton.autotune(configs=_configs(), key=["d_in", "d_out", "rb_key", "tok_key"])(_gemm_lora_kernel)
    return _tuned


DEFAULT_CONFIG = {"BM": 64, "BN": 64, "BK": 32, "GROUP_M": 4, "num_warps": 4, "num_stages": 3}


def gemm_lora(x, weight, bias, z, B, rank, slot_id, scale, seg_start, seg_len, max_seg_len,
              z_col0=0, out=None, *, config=None):
    """x [T, d_in], weight [d_out, d_in] (nn.Linear layout), bias [d_out] or None. Returns y [T, d_out]."""
    T, d_in = x.shape
    d_out = weight.shape[0]
    y = torch.empty(T, d_out, dtype=x.dtype, device=x.device) if out is None else out
    nseg = slot_id.numel()
    if T == 0:
        return y
    if nseg == 0 or max_seg_len <= 0:
        raise ValueError("gemm_lora needs segments that cover every row")
    assert x.stride(1) == 1 and weight.stride(1) == 1 and y.stride(1) == 1
    assert z.stride(1) == 1 and B.stride(2) == 1
    rb = rank_block(B.shape[2])
    bkr = 16 if rb <= 16 else 32
    has_bias = bias is not None
    args = (x, weight, bias if has_bias else weight, y, z, B, rank, slot_id, scale, seg_start, seg_len,
            d_in, d_out, nseg, max_seg_len,
            x.stride(0), weight.stride(0), y.stride(0), z.stride(0), int(z_col0), B.stride(0), B.stride(1),
            tok_bucket(T), rb)
    if config is not None or INTERPRET:
        c = dict(DEFAULT_CONFIG, **(config or {}))
        grid = (triton.cdiv(max_seg_len, c["BM"]) * nseg * triton.cdiv(d_out, c["BN"]),)
        launch = {} if INTERPRET else {"num_warps": c["num_warps"], "num_stages": c["num_stages"]}
        _gemm_lora_kernel[grid](*args, HAS_BIAS=has_bias, BKR=bkr, BM=c["BM"], BN=c["BN"], BK=c["BK"],
                                GROUP_M=c["GROUP_M"], **launch)
    else:
        grid = lambda META: (triton.cdiv(max_seg_len, META["BM"]) * nseg * triton.cdiv(d_out, META["BN"]),)  # noqa: E731
        _get_tuned()[grid](*args, HAS_BIAS=has_bias, BKR=bkr)
    return y
