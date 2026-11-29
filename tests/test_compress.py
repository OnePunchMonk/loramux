import pytest
import torch

from loramux import compress as C


def _lowrank(d_out=40, d_in=32, r=16, eff=3, seed=0):
    """Rank-r factors whose product has rank `eff`."""
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(eff, d_in, generator=g)
    B = torch.randn(d_out, eff, generator=g)
    mix = torch.randn(r, eff, generator=g)
    # B A = (B pinv(mix)) (mix A); spread over r rows that are linearly dependent
    return mix @ A, B @ torch.linalg.pinv(mix)


def test_svd_finds_effective_rank_and_is_exact():
    A, B = _lowrank()
    a2, b2, info = C.svd_truncate(A, B, energy=0.999999)
    assert info["r"] == 16 and info["k"] == 3
    torch.testing.assert_close(b2 @ a2, B @ A, atol=1e-4, rtol=1e-4)
    assert a2.shape == (3, 32) and b2.shape == (40, 3)


def test_svd_energy_threshold_and_error_bound():
    g = torch.Generator().manual_seed(1)
    A, B = torch.randn(32, 64, generator=g), torch.randn(48, 32, generator=g)
    a2, b2, info = C.svd_truncate(A, B, energy=0.9)
    full = torch.linalg.svdvals((B @ A).double())
    e = full.square()
    cum = torch.cumsum(e, 0) / e.sum()
    assert info["k"] == int((cum < 0.9).sum()) + 1     # smallest k reaching the target
    assert info["energy"] >= 0.9
    err = float((B @ A - b2 @ a2).norm() / (B @ A).norm())
    assert err == pytest.approx(info["rel_err"], rel=1e-3, abs=1e-5)
    _, _, capped = C.svd_truncate(A, B, energy=0.9999, max_rank=5)
    assert capped["k"] == 5


def test_svd_adapter_report_and_zero_module():
    A, B = _lowrank()
    ad = {"m1": (A, B), "zero": (torch.zeros(4, 32), torch.randn(40, 4))}
    out, rep = C.svd_truncate_adapter(ad, energy=0.999999)
    assert set(out) == {"m1"} and rep["dropped"] == ["zero"]
    assert rep["rank_hist"] == {0: 1, 3: 1} and rep["rank_sum_in"] == 20 and rep["rank_sum_out"] == 3


def test_fp8_rows_round_trip():
    g = torch.Generator().manual_seed(2)
    t = torch.randn(16, 64, generator=g) * torch.logspace(-3, 2, 16)[:, None]   # rows of very different scale
    t[3] = 0
    q, s = C.quantize_fp8_rows(t)
    assert q.dtype == torch.float8_e4m3fn and s.dtype == torch.bfloat16 and s.shape == (16,)
    back = C.dequantize_fp8_rows(q, s, torch.float32)
    assert torch.equal(back[3], torch.zeros(64))
    rel = (back - t).norm(dim=1) / t.norm(dim=1).clamp_min(1e-30)
    assert float(rel[torch.arange(16) != 3].max()) < 0.06          # e4m3 has 3 mantissa bits
    assert q.float().abs().max() <= C.FP8_MAX


def test_fp8_adapter_bytes_halved():
    A, B = _lowrank()
    out, rep = C.fp8_roundtrip_adapter({"m": (A, B)})
    assert rep["fp8_bytes"] < 0.6 * rep["bf16_bytes"]
    assert rep["per_module_rel_err"]["m"] < 0.1
    assert out["m"][0].dtype == torch.bfloat16


def test_delta_fro_and_pruning():
    A, B = _lowrank()
    assert C.delta_fro(A, B) == pytest.approx(float((B @ A).norm()), rel=1e-6)
    W = torch.randn(40, 32)
    tiny = (A * 1e-6, B)
    kept, rep = C.prune_modules({"big": (A, B), "tiny": tiny}, {"big": W, "tiny": float(W.norm())}, 1e-4)
    assert set(kept) == {"big"} and rep["pruned"] == ["tiny"]
    assert rep["ratios"]["big"] == pytest.approx(float((B @ A).norm() / W.norm()), rel=1e-6)


def test_compress_defaults_are_off():
    A, B = _lowrank()
    ad = {"m": (A, B)}
    out, rep = C.compress_adapter(ad)
    assert out is ad and rep == {}
    with pytest.raises(ValueError):
        C.compress_adapter(ad, prune_threshold=1e-4)
