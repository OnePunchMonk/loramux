"""CPU smoke runs of the GPU benchmarks on tiny shapes: harness wiring only, no timing claims."""
import csv
import os

import pytest


@pytest.fixture(autouse=True)
def _results(tmp_path, monkeypatch):
    monkeypatch.setenv("LORAMUX_RESULTS", str(tmp_path))
    return tmp_path


def _read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def test_linear_chain_smoke(tmp_path):
    from bench import linear_chain
    rows = linear_chain.main(["--smoke", "--device", "cpu"])
    done = {r["method"] for r in rows if r.get("impl") != "SKIPPED"}
    assert {"B0", "B1", "B2", "B2g", "B3", "B3b", "B4", "B6"} <= done
    for r in rows:
        if r["method"] in ("B2g", "B3", "B3b", "B4", "B6") and r.get("impl") != "SKIPPED":
            assert float(r["delta_rel_err_fp32"]) < 2e-2       # bf16, all methods agree with the fp32 reference
    assert os.path.exists(tmp_path / "k2a_linear_chain_smoke.csv")
    assert (tmp_path / "k2a_linear_chain_smoke.env.json").exists()


def test_linear_chain_issue5053_smoke():
    from bench import linear_chain
    rows = linear_chain.main(["--smoke", "--device", "cpu", "--preset", "issue5053"])
    assert {r["method"] for r in rows} == {"B0", "B1", "B2", "B2old"}


@pytest.mark.parametrize("model", ["qwen", "klein", "sd35"])
def test_step_bench_smoke(model):
    pytest.importorskip("diffusers")
    from bench import step_bench
    methods = "base,mixed,uniform" + (",b2" if model == "sd35" else "")
    rows = step_bench.main(["--smoke", "--device", "cpu", "--models", model, "--modes", "eager", "--sets", "attn",
                            "--methods", methods, "--no-graph-breaks"])
    got = {r["method"] for r in rows}
    assert got == set(methods.split(","))


def test_profile_steps_smoke(tmp_path):
    pytest.importorskip("diffusers")
    from bench import profile_steps
    rows = profile_steps.main(["--smoke", "--device", "cpu", "--models", "klein", "--set", "attn"])
    cfgs = {(r["config"], int(r["bs"])) for r in rows}
    assert ("base", 1) in cfgs and ("uniform", 2) in cfgs and ("mixed", 2) in cfgs
    # the simulator can read it
    from bench.sim.replay_sim import StepTable
    t = StepTable.from_profile(tmp_path / "k3a_step_profile_smoke.csv", "klein", 64)
    assert t.t_lora(2, 2) > 0


def test_payload_sizes():
    from bench import payload_bench
    rows = payload_bench.main(["--part", "sizes"])
    q = next(r for r in rows if r["model"] == "qwen" and r["set"] == "all" and r["rank"] == 64)
    assert 800 < q["mb"] < 1400          # HANDOFF 11.1 estimate ~850 MB (it leaves out the modulation linears)
