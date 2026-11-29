import os
import subprocess
import sys

import pytest
import torch

from loramux import ops
from loramux.metadata import build_meta
from loramux.ops import torch_ref as ref
from loramux.ops.torch_ref import lora_apply_ref_

INTERP = os.environ.get("TRITON_INTERPRET") == "1"

if INTERP:
    # Triton 3.4's interpreter turns scalar args into 1-element arrays, then int() on them, which
    # numpy >= 2 rejects. Test-only patch of that one line.
    import triton.runtime.interpreter as _ti
    _orig_patch_tensor = _ti._patch_lang_tensor

    def _patch_tensor(tensor):
        _orig_patch_tensor(tensor)
        tensor.__index__ = lambda self: int(self.handle.data.reshape(-1)[0])

    _ti._patch_lang_tensor = _patch_tensor


def _setup(dev, dt, S=4, R=64, d_in=96, d_out=200, ranks=(8, 16, 64, 32), seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(S, R, d_in, generator=g).div(d_in ** .5)
    B = torch.randn(S, d_out, R, generator=g) * 1e-1
    rank = torch.tensor(ranks[:S], dtype=torch.int32)
    for s in range(S):
        A[s, rank[s]:] = 0
        B[s, :, rank[s]:] = 0
    return A.to(dev, dt), B.to(dev, dt), rank.to(dev)


def _dense_delta(x, A, B, rank, slots, scales, lens):
    """fp32 delta computed from the dense B @ A of each slot."""
    out = torch.zeros(x.shape[0], B.shape[1], dtype=torch.float32)
    a = 0
    for s, sc, n in zip(slots, scales, lens):
        if s >= 0 and sc != 0:
            r = int(rank[s])
            out[a:a + n] = sc * x[a:a + n].float() @ (B[s, :, :r].float() @ A[s, :r].float()).T
        a += n
    return out


# CPU: reference and fallback paths

def test_ref_matches_dense_delta_cpu():
    A, B, rank = _setup("cpu", torch.float32)
    m = build_meta([2, -1, 0], [0.5, 1., 2.], 0, seg_len=[7, 5, 9])
    x = torch.randn(21, 96)
    y = torch.randn(21, 200)
    exp = y.clone()
    exp[:7] += 0.5 * x[:7] @ (B[2] @ A[2]).T
    exp[12:] += 2.0 * x[12:] @ (B[0] @ A[0]).T
    lora_apply_ref_(y, x, A, B, rank, m.slot_id, m.scale, m.seg_start, m.seg_len)
    torch.testing.assert_close(y, exp, atol=1e-4, rtol=1e-4)


def test_public_ops_cpu_match_dense():
    A, B, rank = _setup("cpu", torch.float32)
    slots, scales, lens = [1, -1, 3, 2], [1.0, 1.0, 0.7, 0.0], [13, 4, 30, 6]
    m = build_meta(slots, scales, 0, seg_len=lens)
    assert m.slot_id.tolist()[3] == -1          # strength 0 becomes base
    x = torch.randn(sum(lens), 96)
    y0 = torch.randn(sum(lens), 200)
    exp = y0 + _dense_delta(x, A, B, rank, slots, scales, lens)
    y = ops.lora_apply_(y0.clone(), x, A, B, rank, m)
    torch.testing.assert_close(y, exp, atol=1e-4, rtol=1e-4)
    z = ops.lora_shrink(x, A, rank, m)
    y2 = ops.lora_expand_(y0.clone(), z, B, rank, m)
    torch.testing.assert_close(y2, exp, atol=1e-4, rtol=1e-4)


def test_expand_reads_column_window_cpu():
    # Grouped shrink layout: two members side by side in one Z.
    A, B, rank = _setup("cpu", torch.float32, R=16, ranks=(8, 16, 4, 0))
    A2, B2, rank2 = _setup("cpu", torch.float32, R=16, d_out=50, ranks=(3, 16, 16, 9), seed=1)
    Ag = torch.cat([A, A2], dim=1)                 # [S, 32, d_in]
    gr = torch.tensor([16 + 3, 32, 16 + 16, 16 + 9], dtype=torch.int32)
    m = build_meta([0, 1, 2, 3], [1., .5, 2., 1.], 0, seg_len=[5, 6, 7, 8])
    x = torch.randn(26, 96)
    z = ops.lora_shrink(x, Ag, gr, m)
    y1 = ops.lora_expand_(torch.zeros(26, 200), z, B, rank, m, z_col0=0)
    y2 = ops.lora_expand_(torch.zeros(26, 50), z, B2, rank2, m, z_col0=16)
    torch.testing.assert_close(y1, ops.lora_apply_(torch.zeros(26, 200), x, A, B, rank, m), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y2, ops.lora_apply_(torch.zeros(26, 50), x, A2, B2, rank2, m), atol=1e-5, rtol=1e-5)


def test_rank_zero_layer_is_untouched_cpu():
    A, B, rank = _setup("cpu", torch.float32, ranks=(0, 0, 0, 0))
    m = build_meta([0, 1], [1., 1.], 10)
    y0 = torch.randn(20, 200)
    y = ops.lora_apply_(y0.clone(), torch.randn(20, 96), A, B, rank, m)
    assert torch.equal(y, y0)


def test_linear_lora_cpu_equals_base_plus_delta():
    A, B, rank = _setup("cpu", torch.float32)
    lin = torch.nn.Linear(96, 200)
    slots, scales, lens = [0, -1, 2], [1., 1., .5], [9, 9, 9]
    m = build_meta(slots, scales, 9)
    x = torch.randn(27, 96)
    z = ops.lora_shrink(x, A, rank, m)
    y = ops.linear_lora(x, lin.weight, lin.bias, z, B, rank, m)
    exp = lin(x) + _dense_delta(x, A, B, rank, slots, scales, lens)
    torch.testing.assert_close(y, exp, atol=1e-4, rtol=1e-4)


def test_custom_ops_registered():
    for name in ("lora_apply_", "lora_shrink", "lora_expand_", "linear_lora"):
        assert hasattr(torch.ops.loramux, name)


# Triton kernels in the interpreter (CPU). The driver test re-runs this file with TRITON_INTERPRET=1.

def test_triton_interpreter_subprocess():
    if INTERP:
        pytest.skip("already in interpreter mode")
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-k", "interp",
                        os.path.abspath(__file__)], env=env, capture_output=True, text=True, timeout=900)
    print(r.stdout[-6000:], r.stderr[-3000:])
    assert r.returncode == 0, r.stdout[-6000:] + r.stderr[-3000:]


interp = pytest.mark.skipif(not INTERP, reason="runs under TRITON_INTERPRET=1 (see the driver test)")
SMALL = [{"BM": 16, "BN": 16, "BK": 16}, {"BM": 32, "BN": 32, "BK": 16}]
_BF16_DOT_OK = None


def _interp_bf16_dot_ok():
    """Does the interpreter itself get a plain bf16 tl.dot right? (Triton 3.4 + numpy 2 may not.)"""
    global _BF16_DOT_OK
    if _BF16_DOT_OK is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _k(A, B, C):
            i = tl.arange(0, 16)
            a = tl.load(A + i[:, None] * 16 + i[None, :])
            b = tl.load(B + i[:, None] * 16 + i[None, :])
            tl.store(C + i[:, None] * 16 + i[None, :], tl.dot(a, b))

        a, b = torch.randn(16, 16).bfloat16(), torch.randn(16, 16).bfloat16()
        c = torch.empty(16, 16)
        _k[(1,)](a, b, c)
        _BF16_DOT_OK = bool(torch.allclose(c, a.float() @ b.float(), atol=1e-2, rtol=1e-2))
    return _BF16_DOT_OK


@interp
def test_interp_bf16_load_store_and_dot_sanity():
    """Reports whether bf16 dot is usable in the interpreter; bf16 kernel cases skip if not."""
    ok = _interp_bf16_dot_ok()
    print("interpreter bf16 tl.dot ok:", ok)


@interp
@pytest.mark.parametrize("dt", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("cfg", SMALL)
def test_interp_shrink_expand(dt, cfg):
    from loramux.ops import triton_expand_add as te, triton_shrink as ts
    if dt == torch.bfloat16 and not _interp_bf16_dot_ok():
        pytest.skip("interpreter's own bf16 tl.dot is wrong here; bf16 is covered by the GPU tests")
    S, d_in, d_out = 5, 40, 37                                  # d_out not divisible by BN
    A, B, rank = _setup("cpu", dt, S=S, R=128, d_in=d_in, d_out=d_out, ranks=(8, 16, 64, 128, 0))
    lens = [33, 7, 1, 20, 16, 5]                                # ragged, not multiples of BM
    slots = [0, -1, 3, 1, 4, 2]                                 # slot -1 and a rank-0 slot
    sc = [1.0, 1.0, 0.5, 2.0, 1.0, -1.0]
    m = build_meta(slots, sc, 0, seg_len=lens)
    T = sum(lens)
    x = torch.randn(T, d_in).to(dt)
    zr = ref.shrink_ref(x, A, rank, m.slot_id, m.seg_start, m.seg_len)
    z = ts.shrink(x, A, rank, m.slot_id, m.seg_start, m.seg_len, m.max_seg_len, config=cfg)
    live = torch.zeros_like(zr, dtype=torch.bool)
    a = 0
    for s, n in zip(slots, lens):
        if s >= 0:
            live[a:a + n, :int(rank[s])] = True
        a += n
    tol = 1e-4 if dt == torch.float32 else 2e-2
    torch.testing.assert_close(z[live], zr[live], atol=tol, rtol=tol)
    y0 = torch.randn(T, d_out).to(dt)
    yr = ref.expand_ref_(y0.clone(), zr, B, rank, m.slot_id, m.scale, m.seg_start, m.seg_len)
    y = te.expand_add_(y0.clone(), zr, B, rank, m.slot_id, m.scale, m.seg_start, m.seg_len, m.max_seg_len,
                       config=cfg)
    torch.testing.assert_close(y.float(), yr.float(), atol=tol, rtol=tol)
    base_rows = torch.cat([torch.arange(33, 40), torch.arange(61, 77)])   # slot -1 and rank-0 rows
    assert torch.equal(y[base_rows], y0[base_rows])


@interp
@pytest.mark.parametrize("dt", [torch.float32, torch.float16])
def test_interp_expand_column_window(dt):
    from loramux.ops import triton_expand_add as te
    A, B, rank = _setup("cpu", dt, S=3, R=16, d_in=24, d_out=20, ranks=(5, 16, 9))
    m = build_meta([0, 1, 2], [1., 1., 1.], 17)
    z = torch.randn(51, 48)
    yr = ref.expand_ref_(torch.zeros(51, 20, dtype=dt), z, B, rank, m.slot_id, m.scale, m.seg_start, m.seg_len, 24)
    y = te.expand_add_(torch.zeros(51, 20, dtype=dt), z, B, rank, m.slot_id, m.scale, m.seg_start, m.seg_len,
                       m.max_seg_len, 24, config=SMALL[0])
    tol = 1e-4 if dt == torch.float32 else 2e-2
    torch.testing.assert_close(y.float(), yr.float(), atol=tol, rtol=tol)


@interp
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("cfg", [{"BM": 16, "BN": 16, "BK": 16, "GROUP_M": 2}, {"BM": 32, "BN": 16, "BK": 32, "GROUP_M": 4}])
def test_interp_gemm_lora(bias, cfg):
    from loramux.ops import triton_gemm_lora as tg
    dt = torch.float16
    S, d_in, d_out = 3, 48, 37
    A, B, rank = _setup("cpu", dt, S=S, R=32, d_in=d_in, d_out=d_out, ranks=(32, 7, 0))
    lens = [21, 16, 3, 9]
    slots = [0, -1, 1, 2]
    m = build_meta(slots, [1., 1., .5, 1.], 0, seg_len=lens)
    T = sum(lens)
    x = torch.randn(T, d_in).to(dt)
    W = (torch.randn(d_out, d_in) / d_in ** .5).to(dt)
    b = torch.randn(d_out).to(dt) if bias else None
    z = ref.shrink_ref(x, A, rank, m.slot_id, m.seg_start, m.seg_len)
    exp = (x.float() @ W.float().T + (b.float() if bias else 0)
           + _dense_delta(x, A, B, rank, slots, [1., 1., .5, 1.], lens))
    y = tg.gemm_lora(x, W, b, z, B, rank, m.slot_id, m.scale, m.seg_start, m.seg_len, m.max_seg_len, config=cfg)
    torch.testing.assert_close(y.float(), exp, atol=2e-2, rtol=2e-2)


@interp
def test_interp_scatter_matches_ref():
    from loramux.ops import triton_scatter as tsc
    import numpy as np
    # two layers + one rank-only group row; arena with garbage so the clear path is visible
    S, layers = 3, [(24, 20, 16), (40, 12, 8)]                 # (d_in, d_out, R)
    lt, off = [], 0
    for d_in, d_out, R in layers:
        ao = off
        off += S * R * d_in
        bo = off
        off += S * d_out * R
        lt.append([ao, R * d_in, bo, d_out * R, d_in, d_out, R, 0])
    lt.append([0] * 8)
    lt = np.array(lt, dtype=np.int64)
    rnew, rclr = [5, 0, 3], [9, 8, 0]
    pay, srcs = [], []
    p = 0
    for (d_in, d_out, _), r in zip(layers, rnew[:2]):
        srcs.append((p, p + r * d_in))
        p += r * d_in + d_out * r
    src = torch.randn(p + 8)
    desc = np.array([[srcs[0][0], srcs[0][1], rnew[0], rclr[0]],
                     [srcs[1][0], srcs[1][1], rnew[1], rclr[1]],
                     [0, 0, rnew[2], 0]], dtype=np.int64)
    arena0 = torch.randn(off)
    a_ref, r_ref = arena0.clone(), torch.zeros(3, S, dtype=torch.int32)
    ref.scatter_ref_(src, desc, lt, a_ref, r_ref, 1, 2)
    a_k, r_k = arena0.clone(), torch.zeros(3, S, dtype=torch.int32)
    tsc.scatter_blob_(src, torch.from_numpy(desc), torch.from_numpy(lt), a_k, r_k, 1, 2, 16, 2)
    assert torch.equal(a_k, a_ref)
    assert torch.equal(r_k, r_ref) and r_k[:, 1].tolist() == rnew


# GPU (Triton compiled, autotuned)

def _k1a_err(y, y_ref):
    """K1a: ||y - y_ref|| / ||y_ref|| against the fp32 reference, plus the bf16 rounding floor."""
    e = ((y.float() - y_ref).norm() / y_ref.norm()).item()
    floor = ((y_ref.to(y.dtype).float() - y_ref).norm() / y_ref.norm()).item()
    return e, floor


@pytest.mark.gpu
@pytest.mark.parametrize("lens", [[130, 64, 5], [200, 200], [1, 63, 65], [4096] * 4])
@pytest.mark.parametrize("R,ranks", [(64, (8, 16, 64, 32)), (128, (128, 8, 16, 64))])
def test_triton_matches_ref(lens, R, ranks):
    dev, dt = "cuda", torch.bfloat16
    A, B, rank = _setup(dev, dt, R=R, d_in=3072 if lens[0] == 4096 else 96, ranks=ranks)
    n = len(lens)
    slots = [(i % 4) if i != 1 else -1 for i in range(n)]
    m = build_meta(slots, [1.0] * n, 0, seg_len=lens, device=dev)
    T = sum(lens)
    x = torch.randn(T, A.shape[2], device=dev, dtype=dt)
    y0 = torch.randn(T, 200, device=dev, dtype=dt)
    y_ref = y0.float().clone()
    lora_apply_ref_(y_ref, x, A, B, rank, m.slot_id, m.scale, m.seg_start, m.seg_len, fp32=True)
    y = ops.lora_apply_(y0.clone(), x, A, B, rank, m)
    e, floor = _k1a_err(y, y_ref)
    assert e <= 2e-3 and e <= floor + 5e-4, (e, floor)
    rows = torch.arange(lens[0], lens[0] + lens[1], device=dev)        # slot -1 segment untouched
    assert torch.equal(y[rows], y0[rows])


@pytest.mark.gpu
def test_triton_grouped_and_fused_match_ref():
    dev, dt = "cuda", torch.bfloat16
    A, B, rank = _setup(dev, dt, R=64, d_in=256, d_out=300)
    m = build_meta([0, 1, -1, 3], [1., .5, 1., 2.], 1024, device=dev)
    x = torch.randn(4096, 256, device=dev, dtype=dt)
    W = (torch.randn(300, 256, device=dev) / 16).to(dt)
    bias = torch.randn(300, device=dev, dtype=dt)
    y_ref = torch.nn.functional.linear(x.float(), W.float(), bias.float())
    lora_apply_ref_(y_ref, x, A, B, rank, m.slot_id, m.scale, m.seg_start, m.seg_len, fp32=True)
    z = ops.lora_shrink(x, A, rank, m)
    y = ops.linear_lora(x, W, bias, z, B, rank, m)
    e, floor = _k1a_err(y, y_ref)
    assert e <= 2e-3 and e <= floor + 5e-4, (e, floor)
    Ag = torch.cat([A, A], dim=1)
    gr = (rank + 64).to(torch.int32)
    zg = ops.lora_shrink(x, Ag, gr, m)
    base = torch.nn.functional.linear(x, W, bias)
    y1 = ops.lora_expand_(base.clone(), zg, B, rank, m, z_col0=64)
    y1_alt = ops.lora_apply_(base.clone(), x, A, B, rank, m)          # ungrouped v1
    torch.testing.assert_close(y1, y1_alt, atol=2e-2, rtol=1e-2)
    # v1 rounds twice (base output, then y + delta), so its K1a error sits above the one-rounding floor
    e1, floor1 = _k1a_err(y1, y_ref)
    print(f"v1 K1a err {e1:.2e} (floor {floor1:.2e}), v2 {e:.2e}")


@pytest.mark.gpu
def test_triton_scatter_matches_ref_gpu():
    import numpy as np
    from loramux.ops import triton_scatter as tsc
    S, d_in, d_out, R = 4, 3072, 3072, 64
    lt = np.array([[0, R * d_in, S * R * d_in, d_out * R, d_in, d_out, R, 0]], dtype=np.int64)
    n = S * R * (d_in + d_out)
    src = torch.randn(32 * (d_in + d_out), device="cuda", dtype=torch.bfloat16)
    desc = np.array([[0, 32 * d_in, 32, 48]], dtype=np.int64)
    a0 = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    a_ref, a_k = a0.clone(), a0.clone()
    r_ref, r_k = (torch.zeros(1, S, dtype=torch.int32, device="cuda") for _ in range(2))
    ref.scatter_ref_(src, desc, lt, a_ref, r_ref, 2, 1)
    tsc.scatter_blob_(src, torch.from_numpy(desc).cuda(), torch.from_numpy(lt).cuda(), a_k, r_k, 2, 1, 64, 8)
    assert torch.equal(a_k, a_ref) and torch.equal(r_k, r_ref)
