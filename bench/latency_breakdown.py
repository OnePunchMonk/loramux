"""HANDOFF 11.3 latency breakdown: P50/P90/P99 of every term per policy, regime and rho, plus a stacked bar.

Input: per-request CSVs from bench/serve_loop.py or bench/sim/replay_sim.py
(columns: policy, rho, is_lora, adapter_source, the TERMS and e2e).
The stacked bar shows the median of each term; medians do not add up to the
median E2E, so the E2E P50 and P99 are marked separately.

  python -m bench.latency_breakdown results/k3_sim_requests.csv:klein-1024 results/serve_loop_klein_requests.csv:klein-1024-measured
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

TERMS = ["queue_wait", "adapter_wait", "text_encode", "steps", "run_stall", "vae_decode", "image_encode",
         "response_transfer"]


def load(path: str, regime: str | None = None) -> list[dict]:
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            r["regime"] = regime or r.get("regime") or Path(path).stem
            rows.append(r)
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["policy"], r["regime"], float(r.get("rho") or 0), "all")].append(r)
        groups[(r["policy"], r["regime"], float(r.get("rho") or 0), "lora" if int(r["is_lora"]) else "base")].append(r)
    out = []
    for (pol, reg, rho, cls), rs in sorted(groups.items()):
        row = dict(policy=pol, regime=reg, rho=rho, requests=cls, n=len(rs))
        for t in TERMS + ["e2e"]:
            v = np.array([float(r[t]) for r in rs if r.get(t) not in (None, "")])
            if len(v):
                row[f"{t}_p50"], row[f"{t}_p90"], row[f"{t}_p99"] = (float(np.percentile(v, q)) for q in (50, 90, 99))
        for src in ("gpu-hit", "cpu-hit", "disk-hit", "inflight", "active", "miss"):
            v = np.array([float(r["adapter_wait"]) for r in rs if r.get("adapter_source") == src])
            if len(v):
                row[f"adapter_wait[{src}]_p90"] = float(np.percentile(v, 90))
                row[f"adapter_wait[{src}]_n"] = len(v)
        out.append(row)
    return out


def plot(summary: list[dict], out_png: str, requests="all"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in summary if r["requests"] == requests]
    if not rows:
        return None
    labels = [f"{r['policy']}\n{r['regime']}\nrho={r['rho']:g}" for r in rows]
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(rows)), 4.5))
    bottom = np.zeros(len(rows))
    cmap = plt.get_cmap("tab10")
    for i, t in enumerate(TERMS):
        v = np.array([r.get(f"{t}_p50", 0.0) / 1e3 for r in rows])
        ax.bar(range(len(rows)), v, bottom=bottom, label=t, color=cmap(i))
        bottom += v
    ax.scatter(range(len(rows)), [r.get("e2e_p50", np.nan) / 1e3 for r in rows], marker="_", s=300, c="k", label="E2E P50")
    ax.scatter(range(len(rows)), [r.get("e2e_p99", np.nan) / 1e3 for r in rows], marker="v", c="k", label="E2E P99")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("seconds (median of each term)")
    ax.set_title(f"Latency breakdown ({requests} requests)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_png


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+", help="per-request CSV[:regime label]")
    ap.add_argument("--out", default="results/latency_breakdown")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    rows = []
    for spec in a.inputs:
        path, _, reg = spec.partition(":")
        rows += load(path, reg or None)
    summ = summarize(rows)
    from bench.sim.replay_sim import write_csv
    write_csv(a.out + ".csv", summ)
    if not a.no_plot:
        for cls in ("all", "lora", "base"):
            plot(summ, f"{a.out}_{cls}.png", cls)
    print(f"wrote {a.out}.csv")
    return summ


if __name__ == "__main__":
    main()
