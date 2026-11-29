"""Simulator unit tests. Pure CPU, small traces."""
import csv
import math

import pytest

from bench.sim import replay_sim as rs
from bench.trace.synth_trace import Request, synth


def _table(lora=0.0, per_k=0.0):
    return rs.StepTable.synthetic(10.0, 2.0, lora, per_k)      # T_base(rows) = 10 + 2*rows ms


def _cfg(**kw):
    base = dict(steps=4, max_bs=8, max_num_seqs=8, warmup_frac=0.0, default_adapter_mb=100.0)
    base.update(kw)
    return rs.SimConfig(**base)


def test_steptable_interpolation():
    t = rs.StepTable({1: 10.0, 4: 40.0}, {1: 11.0, 4: 44.0}, {4: {2: 48.0, 4: 52.0}})
    assert t.t_base(1) == 10.0 and t.t_base(4) == 40.0
    assert t.t_base(2) == pytest.approx(20.0)
    assert t.t_lora(4, 0) == 40.0
    assert t.t_lora(4, 1) == pytest.approx(44.0)
    assert t.t_lora(4, 3) == pytest.approx(50.0)          # halfway between k=2 and k=4
    assert t.t_lora(4, 8) == pytest.approx(52.0)          # clamps to the largest measured k


def test_single_request_exact_breakdown():
    cfg = _cfg(text_encode_ms=10.0, vae_fixed_ms=20.0, image_encode_ms=3.0, response_ms=1.0,
               h2d_gbps=20.0, disk_gbps=2.0)
    tr = [Request(0, 0.0, (5,), (1.0,))]
    reqs, _ = rs.simulate(tr, _table(), cfg, "P2")
    r = reqs[0]
    # disk 100 MB / 2 GB/s = 50 ms, then H2D 100 MB / 20 GB/s = 5 ms -> resident at 55 ms
    assert r.t_resident == pytest.approx(55.0)
    assert r.adapter_wait_ms == pytest.approx(45.0)
    b = rs.breakdown(r, cfg)
    assert b["steps"] == pytest.approx(4 * 12.0)
    assert b["e2e"] == pytest.approx(55.0 + 48.0 + 20.0 + 3.0 + 1.0)
    assert b["queue_wait"] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("policy", ["P1", "P1g", "P2", "P3"])
def test_terms_sum_to_e2e(policy):
    cfg = _cfg(text_encode_ms=5.0, text_encode_per_req_ms=1.0, vae_fixed_ms=8.0, vae_per_req_ms=2.0,
               image_encode_ms=2.0, swap_ms=30.0, gpu_slots=4)
    tr = synth(300, rate=8.0, seed=1)
    reqs, _ = rs.simulate(tr, _table(0.1, 0.02), cfg, policy)
    assert all(not math.isnan(r.t_done) for r in reqs)
    for r in reqs:
        b = rs.breakdown(r, cfg)
        assert sum(b[t] for t in rs.TERMS) == pytest.approx(b["e2e"], abs=1e-6)
        assert b["queue_wait"] >= -1e-6 and b["run_stall"] >= -1e-6


def test_all_base_trace_policies_agree():
    cfg = _cfg(text_encode_ms=3.0)
    tr = [Request(i, 0.01 * i) for i in range(40)]
    out = {}
    for p in ("P1", "P1g", "P2", "P3"):
        reqs, _ = rs.simulate(tr, _table(0.2), cfg, p)
        out[p] = [round(r.t_done, 6) for r in reqs]
    assert out["P1"] == out["P2"] == out["P3"] == out["P1g"]


def test_p1_serializes_distinct_adapters():
    cfg = _cfg(swap_ms=25.0, cpu_prewarm=True)
    tr = [Request(i, 0.0, (i,), (1.0,)) for i in range(8)]
    r1, s1 = rs.simulate(tr, _table(0.1), cfg, "P1")
    r2, s2 = rs.simulate(tr, _table(0.1), cfg, "P2")
    assert s1["swaps"] == 8 and s1["mean_batch"] == pytest.approx(1.0)
    assert max(r.t_done for r in r2) < max(r.t_done for r in r1)
    assert s2["mean_batch"] > 2          # loads land one by one, requests join at step boundaries


def test_p1_fifo_head_of_line_vs_greedy():
    cfg = _cfg(swap_ms=0.0, cpu_prewarm=True, steps=2)
    # A, B, A arrive together: FIFO admits only the head's key and blocks at B; greedy admits both A
    tr = [Request(0, 0.0, (1,), (1.0,)), Request(1, 0.0, (2,), (1.0,)), Request(2, 0.0, (1,), (1.0,))]
    fifo, _ = rs.simulate(tr, _table(), cfg, "P1")
    greedy, _ = rs.simulate(tr, _table(), cfg, "P1g")
    f = {r.rid: r for r in fifo}
    g = {r.rid: r for r in greedy}
    assert f[2].t_admit > f[0].t_admit          # blocked behind B
    assert g[2].t_admit == g[0].t_admit         # joins the first batch


def test_p3_is_a_bound():
    cfg = _cfg(text_encode_ms=4.0, vae_fixed_ms=6.0, swap_ms=40.0, gpu_slots=4)
    tr = synth(400, rate=10.0, seed=3)
    res = {}
    for p in ("P1", "P2", "P3"):
        reqs, _ = rs.simulate(tr, _table(0.15, 0.03), cfg, p)
        res[p] = rs.summarize(reqs, cfg, {}, policy=p)
    assert res["P3"]["p50_ms"] <= res["P2"]["p50_ms"] + 1e-9
    assert res["P3"]["p99_ms"] <= res["P1"]["p99_ms"] + 1e-9


def test_slot_pinning_waits_for_release():
    cfg = _cfg(gpu_slots=1, cpu_prewarm=True, h2d_gbps=100.0)
    tr = [Request(0, 0.0, (1,), (1.0,)), Request(1, 0.0, (2,), (1.0,))]
    reqs, stats = rs.simulate(tr, _table(), cfg, "P2")
    a, b = reqs
    assert b.t_admit >= a.t_last_step               # second adapter could not load until the slot was free
    assert b.adapter_wait_ms > 0 and stats["tier_evict"] == 1


def test_base_capacity_matches_closed_form():
    cfg = _cfg(steps=10)
    cap = rs.base_capacity_rps(_table(), cfg, n=200)
    assert cap == pytest.approx(8 / (10 * (10 + 2 * 8) / 1e3), rel=1e-9)


def test_sweep_and_verdict_shapes():
    cfg = _cfg(swap_ms=50.0, gpu_slots=8, text_encode_ms=2.0)
    table = _table(0.1, 0.01)
    summ, per_req, cap = rs.run_sweep(lambda rate: synth(250, rate, seed=0), table, cfg, [0.5, 0.9],
                                      ["P1", "P2", "P3"])
    assert len(summ) == 6 and len(per_req) == 6 * 250
    low = {s["policy"]: s for s in summ if s["rho"] == 0.5}
    assert low["P3"]["throughput_rps"] == pytest.approx(0.5 * cap, rel=0.25)
    v = rs.k3_verdict(summ, rhos=(0.9,))
    assert len(v) == 1 and set(v[0]) >= {"throughput_ratio", "p99_ratio", "passed"}


def test_validate_against_own_output(tmp_path):
    cfg = _cfg(text_encode_ms=2.0)
    tr = synth(80, rate=5.0, seed=2)
    reqs, _ = rs.simulate(tr, _table(0.1), cfg, "P2")
    p = tmp_path / "m.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["policy", "e2e"])
        w.writeheader()
        for r in reqs:
            w.writerow(dict(policy="P2", e2e=r.t_done - r.arrival))
    out = rs.validate(p, tr, _table(0.1), cfg, ["P2"])
    assert out[0]["passed"] and out[0]["rel_err"] == pytest.approx(0.0, abs=1e-9)


def test_cli_synthetic_table(tmp_path):
    out = str(tmp_path / "k3")
    summ = rs.main(["--synthetic-table", "20,3,0.1,0.02", "--model", "none", "--n", "150", "--rho", "0.5,0.9",
                    "--policies", "P1,P2,P3", "--steps", "6", "--swap-ms", "30", "--out", out])
    assert len(summ) == 6
    assert (tmp_path / "k3_summary.csv").exists() and (tmp_path / "k3_requests.csv").exists()
