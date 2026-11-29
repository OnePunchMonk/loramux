"""Synthetic request trace matching GenTD26 (HANDOFF 1, K3b). Pure CPU.

Targets (arXiv 2609.23321, GenTD26): 874 adapters, usage Gini 0.749, 16.8% of
requests carry a LoRA (request-trace scope), 1.6% carry several (processing-
trace scope, as a share of all records; 2-6 adapters with the paper's counts).
Popularity is Zipf with the exponent fitted so the Gini of the expected usage
distribution over 874 adapters is 0.749. The paper notes the real tail is not
a pure power law; fit_report() shows how far top-5% share and median reuse land.

Arrivals are Poisson at `rate` (set rate = rho * measured base capacity; the
simulator does this). Adapter ids are popularity ranks (0 = most used).

Trace CSV schema (shared with load_gentd26.py, replay_sim.py, serve_loop.py):
  req_id, arrival_s, adapters ("3;17", empty = base), scales ("1;0.8"), num_steps, source
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PAPER = dict(n_adapters=874, gini=0.749, p_lora=0.168, p_multi=0.016, top5_share=0.535, median_uses=5,
             total_uses=16709, max_uses=1321)
# multi-adapter record counts by adapter count (paper Table 2)
MULTI_K = {2: 754, 3: 277, 4: 43, 5: 10, 6: 6}


@dataclass
class Request:
    req_id: int
    arrival_s: float
    adapters: tuple = ()
    scales: tuple = ()
    num_steps: int | None = None
    source: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def is_lora(self):
        return len(self.adapters) > 0

    @property
    def key(self):
        """Batch/adapter identity: sorted (id, scale) pairs, None for base."""
        if not self.adapters:
            return None
        return tuple(sorted(zip(self.adapters, self.scales)))


def gini(x) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    i = np.arange(1, n + 1)
    return float(2 * np.sum(i * x) / (n * x.sum()) - (n + 1) / n)


def zipf_probs(n: int, s: float) -> np.ndarray:
    p = np.arange(1, n + 1, dtype=float) ** (-s)
    return p / p.sum()


def fit_zipf_exponent(target_gini: float = PAPER["gini"], n: int = PAPER["n_adapters"], lo=0.0, hi=5.0, tol=1e-7):
    """Bisection: Gini of Zipf(n, s) is increasing in s."""
    if not gini(zipf_probs(n, lo)) <= target_gini <= gini(zipf_probs(n, hi)):
        raise ValueError(f"target Gini {target_gini} out of reach for n={n}")
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if gini(zipf_probs(n, mid)) < target_gini:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def synth(n_requests: int, rate: float, *, seed: int = 0, n_adapters: int = PAPER["n_adapters"],
          target_gini: float = PAPER["gini"], p_lora: float = PAPER["p_lora"], p_multi: float = PAPER["p_multi"],
          num_steps: int | None = None, scale: float = 1.0, start_s: float = 0.0) -> list[Request]:
    if not 0 <= p_multi <= p_lora <= 1:
        raise ValueError("need 0 <= p_multi <= p_lora <= 1")
    rng = np.random.default_rng(seed)
    s = fit_zipf_exponent(target_gini, n_adapters)
    p = zipf_probs(n_adapters, s)
    gaps = rng.exponential(1.0 / rate, size=n_requests)
    arrivals = start_s + np.cumsum(gaps)
    u = rng.random(n_requests)
    ks = np.array(sorted(MULTI_K))
    kp = np.array([MULTI_K[k] for k in ks], dtype=float)
    kp /= kp.sum()
    out = []
    for i in range(n_requests):
        if u[i] < p_multi:
            k = int(rng.choice(ks, p=kp))
            ads = tuple(int(a) for a in rng.choice(n_adapters, size=k, replace=False, p=p))
        elif u[i] < p_lora:
            ads = (int(rng.choice(n_adapters, p=p)),)
        else:
            ads = ()
        out.append(Request(i, float(arrivals[i]), ads, tuple([scale] * len(ads)), num_steps, "synth"))
    return out


def fit_report(reqs: list[Request], n_adapters: int = PAPER["n_adapters"]) -> dict:
    uses = np.zeros(n_adapters, dtype=int)
    for r in reqs:
        for a in r.adapters:
            if a < n_adapters:
                uses[a] += 1
    used = uses[uses > 0]
    top = int(np.ceil(0.05 * len(used))) if len(used) else 0
    srt = np.sort(used)[::-1]
    n = max(1, len(reqs))
    dur = (reqs[-1].arrival_s - reqs[0].arrival_s) if len(reqs) > 1 else 0.0
    return dict(n_requests=len(reqs), lora_frac=sum(r.is_lora for r in reqs) / n,
                multi_frac=sum(len(r.adapters) > 1 for r in reqs) / n, unique_adapters=int(len(used)),
                gini_used=gini(used), top5pct_share=float(srt[:top].sum() / max(1, srt.sum())),
                median_uses=float(np.median(used)) if len(used) else 0.0, max_uses=int(srt[0]) if len(srt) else 0,
                mean_rate_rps=(len(reqs) - 1) / dur if dur > 0 else float("nan"),
                zipf_s=fit_zipf_exponent(PAPER["gini"], n_adapters) if n_adapters == PAPER["n_adapters"] else None)


FIELDS = ["req_id", "arrival_s", "adapters", "scales", "num_steps", "source"]


def write_trace(path, reqs: list[Request], meta: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for r in reqs:
            w.writerow([r.req_id, f"{r.arrival_s:.6f}", ";".join(map(str, r.adapters)),
                        ";".join(f"{s:g}" for s in r.scales), "" if r.num_steps is None else r.num_steps, r.source])
    if meta is not None:
        path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return path


def read_trace(path) -> list[Request]:
    out = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            ads = tuple(int(a) for a in row["adapters"].split(";") if a != "")
            sc = tuple(float(s) for s in row.get("scales", "").split(";") if s != "") or tuple([1.0] * len(ads))
            ns = row.get("num_steps") or None
            out.append(Request(int(row["req_id"]), float(row["arrival_s"]), ads, sc, int(float(ns)) if ns else None,
                               row.get("source", "")))
    return out


def rescale_arrivals(reqs: list[Request], rate: float, *, poisson: bool = False, seed: int = 0) -> list[Request]:
    """Same request sequence at a new mean rate: rescaled gaps (keeps burstiness) or fresh Poisson gaps."""
    if not reqs:
        return []
    if poisson:
        gaps = np.random.default_rng(seed).exponential(1.0 / rate, size=len(reqs))
        t = np.cumsum(gaps)
    else:
        a = np.array([r.arrival_s for r in reqs])
        a = a - a[0]
        span = a[-1] if a[-1] > 0 else 1.0
        t = a * ((len(reqs) - 1) / rate) / span
    return [Request(r.req_id, float(t[i]), r.adapters, r.scales, r.num_steps, r.source) for i, r in enumerate(reqs)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--rate", type=float, required=True, help="mean arrivals per second (rho * base capacity)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", default="results/trace_synth.csv")
    a = ap.parse_args(argv)
    reqs = synth(a.n, a.rate, seed=a.seed, num_steps=a.steps)
    rep = fit_report(reqs)
    write_trace(a.out, reqs, dict(generator="synth", args=vars(a), fit=rep, paper=PAPER))
    print(json.dumps(rep, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
