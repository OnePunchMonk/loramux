"""Simulator unit tests. Pure CPU, small traces. Exercises the ServeLoop-based replay_sim API:
StepTable interpolation, per-request latency accounting, policy behavior, sweeps and validation."""
import math

import pytest

from bench.sim import replay_sim as rs
from bench.trace.synth_trace import Request, synth
from loramux.latency import TERMS
from loramux.textcache import TextEmbedCache


def _table(lora=0.0, per_k=0.0):
    return rs.StepTable.synthetic(10.0, 2.0, lora, per_k)      # T_base(rows) = 10 + 2*rows ms


def _cfg(**kw):
    """Keyword arguments for rs.simulate (max_bs/slots plus TableCost costs)."""
    base = dict(max_bs=8, slots=8, text_ms=0.0, vae_ms=0.0, encode_ms=0.0, transfer_ms=0.0, swap_ms=0.0,
                adapter_bytes=100e6, h2d_gbps=20.0)
    base.update(kw)
    return base


def test_steptable_interpolation():
    t = rs.StepTable({1: 10.0, 4: 40.0}, {1: 11.0, 4: 44.0}, {(4, 2): 48.0, (4, 4): 52.0})
    assert t.T_base(1) == 10.0 and t.T_base(4) == 40.0
    assert t.T_base(2) == pytest.approx(20.0)
    assert t.T_mixed(4, 0) == 40.0
    assert t.T_mixed(4, 1) == pytest.approx(44.0)
    assert t.T_mixed(4, 3) == pytest.approx(50.0)          # halfway between k=2 and k=4
    assert t.T_mixed(4, 4) == pytest.approx(52.0)
    with pytest.raises(ValueError):
        t.T_mixed(4, 8)                                    # k > bs is rejected, not extrapolated


def test_single_request_exact_breakdown():
    cfg = _cfg(text_ms=10.0, vae_ms=20.0, encode_ms=3.0, transfer_ms=1.0, h2d_gbps=20.0)
    tr = [Request(0, 0.0, ("5",), (1.0,), steps=4)]
    res = rs.simulate(tr, _table(), "P2", **cfg)
    row = res.log.to_rows()[0]
    # H2D 100 MB / 20 GB/s = 5 ms, hidden behind the 10 ms text encode -> adapter_wait 0
    assert row["adapter_wait"] == pytest.approx(0.0, abs=1e-9)
    assert row["text_encode"] == pytest.approx(10.0)
    assert row["denoise"] == pytest.approx(4 * _table().T_mixed(1, 1))
    assert row["vae_decode"] == pytest.approx(20.0)
    assert sum(row[t] for t in TERMS if t != "e2e") == pytest.approx(row["e2e"], abs=1e-6)


@pytest.mark.parametrize("policy", ["P1", "P2", "P3"])
def test_terms_sum_to_e2e(policy):
    cfg = _cfg(text_ms=5.0, vae_ms=8.0, encode_ms=2.0, transfer_ms=1.0, swap_ms=30.0, slots=4)
    tr = synth(300, rate=8.0, seed=1)
    res = rs.simulate(tr, _table(0.1, 0.02), policy, **cfg)
    rows = res.log.to_rows()
    assert len(rows) == len(tr)
    for row in rows:
        assert not math.isnan(row["e2e"])
        assert sum(row[t] for t in TERMS if t != "e2e") == pytest.approx(row["e2e"], abs=1e-6)
        assert row["queue_wait"] >= -1e-6 and row["adapter_wait"] >= -1e-6


def test_all_base_trace_policies_agree():
    cfg = _cfg(text_ms=3.0)
    tr = [Request(i, 0.01 * i) for i in range(40)]
    out = {}
    for p in ("P1", "P2", "P3"):
        res = rs.simulate(tr, _table(0.2), p, **cfg)
        out[p] = [round(r["t_sent"], 6) for r in res.log.to_rows()]
    assert out["P1"] == out["P2"] == out["P3"]


def test_p1_serializes_distinct_adapters():
    cfg = _cfg(swap_ms=25.0, slots=8)
    tr = [Request(i, 0.0, (f"ad{i}",), (1.0,), steps=4) for i in range(8)]
    r1 = rs.simulate(tr, _table(0.1), "P1", **cfg)
    r2 = rs.simulate(tr, _table(0.1), "P2", **cfg)
    assert r1.swaps == 8
    assert sum(s["bs"] for s in r1.step_rows) / len(r1.step_rows) == pytest.approx(1.0)
    assert max(r["t_sent"] for r in r2.log.to_rows()) < max(r["t_sent"] for r in r1.log.to_rows())
    assert sum(s["bs"] for s in r2.step_rows) / len(r2.step_rows) > 2   # P2 batches all eight at once


def test_p3_is_a_bound():
    cfg = _cfg(text_ms=4.0, vae_ms=6.0, swap_ms=40.0, slots=4)
    tr = synth(400, rate=10.0, seed=3)
    res = {p: rs.summarize(rs.simulate(tr, _table(0.15, 0.03), p, **cfg)) for p in ("P1", "P2", "P3")}
    assert res["P3"]["p50_ms"] <= res["P2"]["p50_ms"] + 1e-9     # P3 prices every step at T_base
    assert res["P3"]["p99_ms"] <= res["P1"]["p99_ms"] + 1e-9


def test_slot_pinning_waits_for_release():
    cfg = _cfg(slots=1, h2d_gbps=100.0)
    tr = [Request(0, 0.0, ("a",), (1.0,), steps=3), Request(1, 0.0, ("b",), (1.0,), steps=3)]
    res = rs.simulate(tr, _table(), "P2", **cfg)
    a, b = res.log.to_rows()
    assert b["t_first_step"] >= a["t_last_step"] - 1e-9     # b's adapter could not load until a's slot freed
    assert b["adapter_wait"] > 0


def test_base_capacity_matches_closed_form():
    # rate_for_rho(rho=1) = max_bs / (steps * T_base(max_bs)); T_base(8) = 10 + 2*8 = 26 ms
    assert rs.rate_for_rho(_table(), 1.0, steps=10, max_bs=8) == pytest.approx(8 / (10 * 26 / 1e3), rel=1e-9)


def test_sweep_shapes():
    cfg = _cfg(swap_ms=50.0, slots=8, text_ms=2.0)
    summ, timelines = rs.sweep(_table(0.1, 0.01), policies=("P1", "P2", "P3"), rhos=(0.5, 0.9), n_requests=250,
                               steps=4, seed=0, **cfg)
    assert len(summ) == 6 and len(timelines) == 6 * 250
    for s in summ:
        assert {"policy", "rho", "throughput_rps", "p50_ms", "p90_ms", "p99_ms", "swaps"} <= set(s)


def test_validate_against_own_output(tmp_path):
    cfg = _cfg(text_ms=2.0)
    tr = synth(80, rate=5.0, seed=2, steps=4)
    res = rs.simulate(tr, _table(0.1), "P2", **cfg)
    p = tmp_path / "m.csv"
    res.write(p, tmp_path / "steps.csv", env={"x": "1"})
    out = rs.validate(p, p, tol=0.10, policy="P2")
    assert out["pass"] and out["p50_err"] == pytest.approx(0.0, abs=1e-9)


def test_cli_replay(tmp_path):
    from bench.common import write_csv
    prof = tmp_path / "prof.csv"
    t = _table(0.1, 0.02)
    rows = []
    for bs in (1, 2, 4, 8):
        rows.append(dict(model="toy", resolution=0, bs=bs, rows_per_req=1, kind="base", k=0, targets="base",
                         rank=0, mode="eager", median_ms=t.T_base(bs), p90_ms=t.T_base(bs), mean_ms=t.T_base(bs),
                         n=5, timer="cuda", compile_scope="none", first_call_s=0.0, n_patched=0))
        rows.append(dict(rows[-1], kind="uniform", k=1, targets="all", rank=4,
                         median_ms=t.T_mixed(bs, 1), p90_ms=t.T_mixed(bs, 1), mean_ms=t.T_mixed(bs, 1)))
        for k in range(2, bs + 1):
            rows.append(dict(rows[-1], kind="mixed", k=k, median_ms=t.T_mixed(bs, k), p90_ms=t.T_mixed(bs, k),
                             mean_ms=t.T_mixed(bs, k)))
    write_csv(prof, rows, {"timer": "cuda"})
    out = str(tmp_path / "k3")
    rc = rs.main(["--profile", str(prof), "--model", "toy", "--n-requests", "150", "--rhos", "0.5,0.9",
                  "--policies", "P1,P2,P3", "--steps", "6", "--swap-ms", "30", "--out", out])
    assert rc == 0
    assert (tmp_path / "k3_summary.csv").exists() and (tmp_path / "k3_timelines.csv").exists()


def test_shared_prompt_cache_serves_every_adapter():
    """Zero-cost multi-LoRA port: prompts shared across adapters are text-encoded once."""
    cfg = _cfg(text_ms=5.0, text_per_prompt_ms=25.0)
    tr = synth(200, rate=8.0, seed=1, n_prompts=5, steps=6)  # heavy prompt reuse, adapters mixed in
    plain = rs.summarize(rs.simulate(tr, _table(0.1, 0.02), "P2", **cfg))
    cache = TextEmbedCache(max_entries=64)
    shared = rs.summarize(rs.simulate(tr, _table(0.1, 0.02), "P2", text_cache=cache, **cfg))
    assert cache.stats()["hits"] > 0                        # the same prompt served many adapters
    assert cache.stats()["entries"] <= 5 + 1               # one entry per prompt, not per adapter
    assert shared["p50_ms"] < plain["p50_ms"]               # text encode charged only for cache misses
