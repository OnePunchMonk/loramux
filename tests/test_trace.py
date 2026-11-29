"""Trace generation and GenTD26 parsing. Pure CPU, no network."""
import numpy as np
import pytest

from bench.trace import load_gentd26 as gt
from bench.trace import synth_trace as st


def test_gini_basics():
    assert st.gini([1, 1, 1, 1]) == pytest.approx(0.0)
    assert st.gini([0, 0, 0, 10]) == pytest.approx(0.75)


def test_zipf_fit_hits_target_gini():
    s = st.fit_zipf_exponent(0.749, 874)
    assert st.gini(st.zipf_probs(874, s)) == pytest.approx(0.749, abs=1e-5)
    assert 0.9 < s < 1.2


def test_synth_matches_targets():
    reqs = st.synth(20000, rate=4.0, seed=7)
    rep = st.fit_report(reqs)
    assert rep["lora_frac"] == pytest.approx(0.168, abs=0.01)
    assert rep["multi_frac"] == pytest.approx(0.016, abs=0.004)
    assert rep["mean_rate_rps"] == pytest.approx(4.0, rel=0.05)
    assert all(0 <= a < 874 for r in reqs for a in r.adapters)
    multi = [r for r in reqs if len(r.adapters) > 1]
    assert all(2 <= len(r.adapters) <= 6 and len(set(r.adapters)) == len(r.adapters) for r in multi)
    arr = np.array([r.arrival_s for r in reqs])
    assert np.all(np.diff(arr) > 0)
    # exponential gaps: coefficient of variation close to 1
    gaps = np.diff(arr)
    assert gaps.std() / gaps.mean() == pytest.approx(1.0, abs=0.05)


def test_synth_is_deterministic():
    a = st.synth(500, 2.0, seed=3)
    b = st.synth(500, 2.0, seed=3)
    assert [(r.arrival_s, r.adapters) for r in a] == [(r.arrival_s, r.adapters) for r in b]


def test_key_is_order_independent():
    r1 = st.Request(0, 0.0, (5, 2), (1.0, 0.5))
    r2 = st.Request(1, 0.0, (2, 5), (0.5, 1.0))
    assert r1.key == r2.key and st.Request(2, 0.0).key is None


def test_trace_roundtrip_and_rescale(tmp_path):
    reqs = st.synth(300, 3.0, seed=1)
    p = st.write_trace(tmp_path / "t.csv", reqs, {"x": 1})
    back = st.read_trace(p)
    assert [(r.req_id, r.adapters, r.scales) for r in back] == [(r.req_id, r.adapters, r.scales) for r in reqs]
    assert back[10].arrival_s == pytest.approx(reqs[10].arrival_s, abs=1e-6)
    fast = st.rescale_arrivals(back, 12.0)
    rate = (len(fast) - 1) / (fast[-1].arrival_s - fast[0].arrival_s)
    assert rate == pytest.approx(12.0, rel=1e-6)
    assert [r.req_id for r in fast] == [r.req_id for r in back]
    pois = st.rescale_arrivals(back, 12.0, poisson=True, seed=0)
    assert np.all(np.diff([r.arrival_s for r in pois]) > 0)


def test_parse_lora_args_real_rows():
    assert gt.parse_lora_args("[]") == []
    assert gt.parse_lora_args("") == []
    got = gt.parse_lora_args("[{'modelVersionId': '9232965e399095e0ef458a3325ba5382', 'scale': 0.8}]")
    assert got == [("9232965e399095e0ef458a3325ba5382", 0.8)]
    two = gt.parse_lora_args("[{'modelVersionId': 'a', 'scale': 1.0}, {'modelVersionId': 'b', 'scale': 0.5}]")
    assert two == [("a", 1.0), ("b", 0.5)]


def _fake_files(tmp_path):
    proc = tmp_path / "data_trace_processed.csv"
    rows = ["predict_type,exec_time_seconds,style_type,prompt_length,negative_prompt_length,num_images_per_prompt,"
            "num_inference_steps,checkpoint_model_version_id,lora_args"]
    loras = ["[]", "[]", "[{'modelVersionId': 'X', 'scale': 1.0}]", "[{'modelVersionId': 'X', 'scale': 0.8}]",
             "[{'modelVersionId': 'Y', 'scale': 1.0}]",
             "\"[{'modelVersionId': 'X', 'scale': 1.0}, {'modelVersionId': 'Z', 'scale': 0.5}]\"", "[]", "[]"]
    for i, l in enumerate(loras):
        l = l if l.startswith('"') or l == "[]" else f'"{l}"'
        rows.append(f"t2i,{20 + i}.0,,10.0,,1.0,30.0,M{i % 2},{l}")
    proc.write_text("\n".join(rows) + "\n")
    req = tmp_path / "lora_request_trace.csv"
    rr = ["gmt_create,predict_type,predict_status,exec_time_seconds,groupId,prompt_length,negative_prompt_length,"
          "num_images_per_prompt,num_inference_steps,checkpoint_model_version_id,num_lora"]
    for i, k in enumerate([0, 1, 0, 2, 0, 1, 0, 0, 3, 0]):
        rr.append(f"2024-11-15 16:{10 + i}:00,TXT_2_IMG,SUCCEED,30.0,G0,10.0,,1.0,30.0,M0,{k}")
    req.write_text("\n".join(rr) + "\n")
    return {"processing": proc, "request": req}


def test_gentd26_processing_mode(tmp_path):
    paths = _fake_files(tmp_path)
    ranks = gt.popularity_ranks(gt.load_processing(paths["processing"]))
    assert ranks["X"] == 0                         # used 3 times
    tr = gt.build_trace(paths, mode="processing", rate=2.0, seed=0)
    assert len(tr) == 8
    assert sum(r.is_lora for r in tr) == 4 and sum(len(r.adapters) > 1 for r in tr) == 1
    assert tr[3].scales == (0.8,) and tr[3].adapters == (0,)


def test_gentd26_request_mode(tmp_path):
    paths = _fake_files(tmp_path)
    tr = gt.build_trace(paths, mode="request", rate=5.0, seed=0)
    assert len(tr) == 10
    assert [len(r.adapters) for r in tr] == [0, 1, 0, 2, 0, 1, 0, 0, 2, 0]     # k=3 falls back to the largest seen
    rate = (len(tr) - 1) / (tr[-1].arrival_s - tr[0].arrival_s)
    assert rate == pytest.approx(5.0, rel=1e-6)


def test_gentd26_top1_filter(tmp_path):
    paths = _fake_files(tmp_path)
    tr = gt.build_trace(paths, mode="processing", rate=1.0, model_filter="top1")
    assert len(tr) == 4
