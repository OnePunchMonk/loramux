"""serve_loop on the toy runner (CPU) and the latency breakdown summary."""
import csv

import pytest

torch = pytest.importorskip("torch")

from bench import latency_breakdown as lb  # noqa: E402
from bench import serve_loop  # noqa: E402
from bench.sim.replay_sim import TERMS  # noqa: E402


def test_toy_serve_loop_both_policies(tmp_path):
    out = str(tmp_path / "sl")
    rows = serve_loop.main(["--runner", "toy", "--device", "cpu", "--capacity-rps", "30", "--rho", "0.6",
                            "--minutes", "0.01", "--steps", "3", "--res", "32", "--max-bs", "4", "--slots", "6",
                            "--policy", "P1,P2", "--swap-ms", "2", "--out", out])
    pols = {r["policy"] for r in rows}
    assert pols == {"P1", "P2"}
    n = len([r for r in rows if r["policy"] == "P2"])
    assert n == len([r for r in rows if r["policy"] == "P1"]) and n >= 4
    for r in rows:
        assert r["e2e"] > 0
        assert sum(r[t] for t in TERMS) == pytest.approx(r["e2e"], abs=1e-6)
        assert r["steps"] > 0 and r["text_encode"] >= 0
        if r["is_lora"]:
            assert r["adapter_source"] in ("gpu-hit", "cpu-hit", "inflight")
    with open(out + "_trace.csv") as f:
        assert len(list(csv.DictReader(f))) == n


def test_breakdown_summary(tmp_path):
    p = tmp_path / "r.csv"
    cols = ["policy", "rho", "is_lora", "adapter_source"] + TERMS + ["e2e"]
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i in range(10):
            row = dict(policy="P2", rho=0.7, is_lora=i % 2, adapter_source="cpu-hit" if i % 2 else "base")
            row.update({t: 1.0 for t in TERMS})
            row["e2e"] = float(len(TERMS))
            w.writerow(row)
    summ = lb.summarize(lb.load(str(p), "toy"))
    allrow = next(s for s in summ if s["requests"] == "all")
    assert allrow["n"] == 10 and allrow["e2e_p50"] == pytest.approx(len(TERMS))
    lora = next(s for s in summ if s["requests"] == "lora")
    assert lora["adapter_wait[cpu-hit]_n"] == 5
