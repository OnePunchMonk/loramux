"""GenTD26 (Alibaba, 24 days) -> trace CSV in the synth_trace schema. Pure CPU.

Data: the anonymized CSVs released with arXiv 2609.23321 at
https://gitee.com/liaobin665/lora-cooccurrence-reproduce (data/). Two files matter:

  data_trace_processed.csv  68,195 records, adapter sets with scales (lora_args), no timestamps
  lora_request_trace.csv    26,823 requests, gmt_create timestamps and num_lora, no adapter ids

The paper states the two files cannot be joined (no key, row order does not
match). So two modes, both labelled in the output:

  processing (default): the processing records in file order as the request
      sequence (real adapter sets, real co-occurrence), Poisson arrivals at the
      requested rate. LoRA share 22.3%, multi 1.6%.
  request: real arrival times from the request trace, rescaled to the target
      mean rate (keeps burstiness); each LoRA request gets an adapter set
      sampled from processing records with the same adapter count. LoRA share 16.8%.

Adapter ids are popularity ranks over the processing trace (0 = most used),
which is how the simulator maps them onto the 64-adapter perf set.
All requests are treated as one base model (the trace has 86): see --model-filter.
"""
from __future__ import annotations

import argparse
import ast
import csv
import datetime as dt
import json
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

from bench.trace.synth_trace import PAPER, Request, fit_report, write_trace

BASE_URL = "https://gitee.com/liaobin665/lora-cooccurrence-reproduce/raw/master/data/"
FILES = {"processing": "data_trace_processed.csv", "request": "lora_request_trace.csv"}


def download(cache_dir="results/gentd26", force=False) -> dict:
    d = Path(cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    paths = {}
    for k, fn in FILES.items():
        p = d / fn
        if force or not p.exists() or p.stat().st_size == 0:
            req = urllib.request.Request(BASE_URL + fn, headers={"User-Agent": "loramux-bench"})
            with urllib.request.urlopen(req, timeout=120) as r, open(p, "wb") as f:   # noqa: S310  fixed https URL
                f.write(r.read())
        paths[k] = p
    return paths


def parse_lora_args(s: str) -> list[tuple[str, float]]:
    """"[{'modelVersionId': 'ab..', 'scale': 0.8}]" -> [('ab..', 0.8)]. literal_eval only (no code runs)."""
    s = (s or "").strip()
    if not s or s == "[]":
        return []
    try:
        v = ast.literal_eval(s)
    except (ValueError, SyntaxError):
        v = json.loads(s)
    out = []
    for e in v:
        out.append((str(e.get("modelVersionId")), float(e.get("scale", 1.0) or 1.0)))
    return out


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_processing(path) -> list[dict]:
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(dict(loras=parse_lora_args(r.get("lora_args", "")), steps=_f(r.get("num_inference_steps")),
                             exec_s=_f(r.get("exec_time_seconds")), base=r.get("checkpoint_model_version_id", ""),
                             kind=r.get("predict_type", "")))
    return rows


def load_requests(path) -> list[dict]:
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            t = dt.datetime.strptime(r["gmt_create"], "%Y-%m-%d %H:%M:%S").timestamp()
            rows.append(dict(t=t, num_lora=int(float(r.get("num_lora") or 0)), steps=_f(r.get("num_inference_steps")),
                             exec_s=_f(r.get("exec_time_seconds")), base=r.get("checkpoint_model_version_id", ""),
                             status=r.get("predict_status", ""), kind=r.get("predict_type", "")))
    rows.sort(key=lambda r: r["t"])
    return rows


def popularity_ranks(proc: list[dict]) -> dict[str, int]:
    c = Counter(a for r in proc for a, _ in r["loras"])
    first = {}
    for i, r in enumerate(proc):
        for a, _ in r["loras"]:
            first.setdefault(a, i)
    order = sorted(c, key=lambda a: (-c[a], first[a]))
    return {a: i for i, a in enumerate(order)}


def _filter_model(rows, how):
    if how == "all":
        return rows
    top = Counter(r["base"] for r in rows).most_common(1)[0][0]
    return [r for r in rows if r["base"] == top]


def build_trace(paths: dict, *, mode="processing", rate: float = 1.0, seed=0, model_filter="all",
                n: int | None = None, keep_steps=False) -> list[Request]:
    rng = np.random.default_rng(seed)
    proc = load_processing(paths["processing"])
    ranks = popularity_ranks(proc)
    proc = _filter_model(proc, model_filter)
    if mode == "processing":
        seq = proc[:n] if n else proc
        t = np.cumsum(rng.exponential(1.0 / rate, size=len(seq)))
        out = []
        for i, r in enumerate(seq):
            ads = tuple(ranks[a] for a, _ in r["loras"])
            sc = tuple(s for _, s in r["loras"])
            out.append(Request(i, float(t[i]), ads, sc, int(r["steps"]) if keep_steps and r["steps"] else None,
                               "gentd26:processing"))
        return out
    if mode == "request":
        reqs = _filter_model(load_requests(paths["request"]), model_filter)
        reqs = [r for r in reqs if r["status"] in ("", "SUCCEED")]
        if n:
            reqs = reqs[:n]
        by_k: dict[int, list] = {}
        for r in proc:
            if r["loras"]:
                by_k.setdefault(len(r["loras"]), []).append(r["loras"])
        kmax = max(by_k)
        t0, span = reqs[0]["t"], max(1.0, reqs[-1]["t"] - reqs[0]["t"])
        scale = ((len(reqs) - 1) / rate) / span
        out = []
        for i, r in enumerate(reqs):
            ads, sc = (), ()
            k = min(r["num_lora"], kmax)
            if k > 0:
                while k not in by_k:
                    k -= 1
                pick = by_k[k][int(rng.integers(len(by_k[k])))]
                ads, sc = tuple(ranks[a] for a, _ in pick), tuple(s for _, s in pick)
            out.append(Request(i, (r["t"] - t0) * scale, ads, sc,
                               int(r["steps"]) if keep_steps and r["steps"] else None, "gentd26:request"))
        return out
    raise ValueError(mode)


def trace_stats(paths: dict) -> dict:
    """Recompute the paper's headline numbers from the raw files (sanity check of the download)."""
    proc = load_processing(paths["processing"])
    reqs = load_requests(paths["request"])
    c = Counter(a for r in proc for a, _ in r["loras"])
    rep = fit_report([Request(0, 0.0, tuple(popularity_ranks(proc)[a] for a, _ in r["loras"])) for r in proc],
                     n_adapters=len(c))
    rep.update(n_processing=len(proc), n_request=len(reqs),
               request_lora_frac=sum(r["num_lora"] > 0 for r in reqs) / max(1, len(reqs)),
               paper=PAPER)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", default="results/gentd26")
    ap.add_argument("--mode", choices=["processing", "request"], default="processing")
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model-filter", choices=["all", "top1"], default="all")
    ap.add_argument("--out", default=None)
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args(argv)
    paths = download(a.cache)
    if a.stats:
        print(json.dumps(trace_stats(paths), indent=1, default=str))
    reqs = build_trace(paths, mode=a.mode, rate=a.rate, seed=a.seed, model_filter=a.model_filter, n=a.n)
    out = a.out or f"results/trace_gentd26_{a.mode}.csv"
    write_trace(out, reqs, dict(generator="gentd26", args=vars(a), fit=fit_report(reqs)))
    print(f"wrote {out} ({len(reqs)} requests)")


if __name__ == "__main__":
    main()
