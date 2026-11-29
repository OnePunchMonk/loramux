"""Regenerate every plot from the CSVs under results/. Missing inputs are skipped with a note.

  python -m bench.plots [--results results] [--out results/plots]
"""
from __future__ import annotations

import argparse
import csv
import glob
from collections import defaultdict
from pathlib import Path


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def k2a(res, out):
    made = []
    for path in sorted(glob.glob(f"{res}/k2a_linear_chain*.csv")):
        if path.endswith("_raw.csv"):
            continue
        rows = [r for r in _rows(path) if r.get("overhead_vs_B0") not in (None, "")]
        if not rows:
            continue
        plt = _plt()
        fig, ax = plt.subplots(figsize=(7, 4.2))
        by = defaultdict(list)
        for r in rows:
            by[r["method"]].append((int(r["tokens"]), 100 * float(r["overhead_vs_B0"])))
        for m, pts in sorted(by.items()):
            if m == "B0":
                continue
            pts.sort()
            ax.plot([t for t, _ in pts], [v for _, v in pts], marker="o", label=m)
        roof = [float(r["roofline_v1_pred"]) for r in rows if r.get("roofline_v1_pred") not in (None, "")]
        if roof:
            ax.axhline(100 * roof[0], ls="--", c="gray", lw=1, label="v1 roofline (3.6)")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("tokens")
        ax.set_ylabel("overhead vs B0 (%)")
        ax.set_title(Path(path).stem + f"  dim={rows[0].get('dim')} rank={rows[0].get('rank')}")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        p = f"{out}/{Path(path).stem}.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(p)
    return made


def k2b(res, out):
    made = []
    for path in sorted(glob.glob(f"{res}/k2b_step*.csv")):
        if path.endswith("_raw.csv"):
            continue
        rows = [r for r in _rows(path) if r["method"] != "base"]
        if not rows:
            continue
        plt = _plt()
        labels = [f"{r['model']}\n{r['set']}/{r['mode']}\n{r['method']}" for r in rows]
        vals = [100 * float(r["overhead_vs_base"]) for r in rows]
        fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(rows)), 4.2))
        ax.bar(range(len(rows)), vals, color=["C0" if r["method"] == "mixed" else "C1" for r in rows])
        for i, r in enumerate(rows):
            if r.get("bar"):
                ax.hlines(100 * float(r["bar"]), i - 0.4, i + 0.4, colors="r")
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels(labels, fontsize=6)
        ax.set_ylabel("step overhead vs base (%)")
        ax.set_title(Path(path).stem + " (red: K2b bar)")
        fig.tight_layout()
        p = f"{out}/{Path(path).stem}.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(p)
    return made


def k3a(res, out):
    path = f"{res}/k3a_step_profile.csv"
    if not Path(path).exists():
        return []
    rows = [r for r in _rows(path) if r.get("config") in ("base", "uniform", "mixed")]
    plt = _plt()
    regimes = sorted({(r["model"], r["res"]) for r in rows})
    fig, axes = plt.subplots(1, len(regimes), figsize=(4.2 * len(regimes), 3.8), squeeze=False)
    for ax, (m, rs) in zip(axes[0], regimes):
        by = defaultdict(list)
        for r in rows:
            if (r["model"], r["res"]) == (m, rs):
                by[f"{r['config']}:{r['k']}"].append((int(r["bs"]), float(r["median_ms"])))
        for name, pts in sorted(by.items()):
            pts.sort()
            ax.plot([b for b, _ in pts], [v for _, v in pts], marker="o", label=name)
        ax.set_title(f"{m} {rs}^2")
        ax.set_xlabel("batch rows")
        ax.set_ylabel("step ms")
        ax.legend(fontsize=6)
    fig.tight_layout()
    p = f"{out}/k3a_step_profile.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return [p]


def k3(res, out):
    made = []
    for path in sorted(glob.glob(f"{res}/k3_sim*_summary.csv")):
        rows = _rows(path)
        if not rows:
            continue
        plt = _plt()
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
        by = defaultdict(list)
        for r in rows:
            by[r["policy"]].append((float(r["rho"]), float(r["throughput_rps"]), float(r["p99_ms"]) / 1e3))
        for pol, pts in sorted(by.items()):
            pts.sort()
            a1.plot([x for x, _, _ in pts], [y for _, y, _ in pts], marker="o", label=pol)
            a2.plot([x for x, _, _ in pts], [z for _, _, z in pts], marker="o", label=pol)
        a1.set_xlabel("rho (of base capacity)")
        a1.set_ylabel("throughput (req/s)")
        a2.set_xlabel("rho (of base capacity)")
        a2.set_ylabel("P99 E2E (s)")
        a2.set_yscale("log")
        a1.legend(fontsize=7)
        fig.suptitle(Path(path).stem)
        fig.tight_layout()
        p = f"{out}/{Path(path).stem}.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(p)
    return made


def breakdown(res, out):
    from bench import latency_breakdown as lb
    paths = [p for p in sorted(glob.glob(f"{res}/*_requests.csv"))]
    if not paths:
        return []
    rows = []
    for p in paths:
        rows += lb.load(p, Path(p).stem.replace("_requests", ""))
    summ = lb.summarize(rows)
    made = []
    for cls in ("all", "lora", "base"):
        r = lb.plot(summ, f"{out}/latency_breakdown_{cls}.png", cls)
        if r:
            made.append(r)
    return made


def payload(res, out):
    path = f"{res}/payload.csv"
    if not Path(path).exists():
        return []
    rows = [r for r in _rows(path) if r.get("part") == "p1" and r.get("ratio")]
    if not rows:
        return []
    plt = _plt()
    fig, ax = plt.subplots(figsize=(max(5, 0.8 * len(rows)), 3.8))
    ax.bar(range(len(rows)), [float(r["ratio"]) for r in rows])
    ax.axhline(0.5, ls="--", c="gray", lw=1)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r["adapter"].split(":")[-1][:24] for r in rows], rotation=30, ha="right", fontsize=6)
    ax.set_ylabel("packed / source bytes")
    fig.tight_layout()
    p = f"{out}/payload_p1.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return [p]


ALL = [k2a, k2b, k3a, k3, breakdown, payload]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = a.out or f"{a.results}/plots"
    Path(out).mkdir(parents=True, exist_ok=True)
    made = []
    for fn in ALL:
        try:
            got = fn(a.results, out)
        except Exception as e:  # noqa: BLE001  keep going, report
            print(f"{fn.__name__}: failed: {type(e).__name__}: {e}")
            continue
        print(f"{fn.__name__}: {len(got)} plot(s)" if got else f"{fn.__name__}: no input CSV, skipped")
        made += got
    return made


if __name__ == "__main__":
    main()
