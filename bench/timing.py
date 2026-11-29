"""Timing protocol from HANDOFF section 7, shared by every benchmark.

- CUDA events around each timed call (perf_counter on CPU, smoke runs only).
- 3 warmup + 20 timed iterations by default, median and p90 reported.
- A/B configs interleaved: iteration i runs configs in order, i+1 in reverse.
- Env/version header written next to every CSV as <name>.env.json.
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import os
import platform
import socket
import statistics
import subprocess
import time
from pathlib import Path
from typing import Callable

import torch

WARMUP = 3
ITERS = 20

# Known release tags -> commit, so the header records a hash even for PyPI installs.
KNOWN_COMMITS = {
    ("vllm-omni", "0.32.0"): "5917730a4b02aedb44d374173cdc1b10484ccd52",
    ("vllm", "0.32.0"): "5df63a7203cdb9328d824a27b682e77c7b9928be",
}


def seed_all(seed: int = 0):
    import random
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync(device=None):
    if torch.cuda.is_available() and (device is None or str(device).startswith("cuda")):
        torch.cuda.synchronize()


def percentile(xs, q):
    """Linear-interpolated percentile, q in [0, 100]."""
    s = sorted(xs)
    if not s:
        return float("nan")
    pos = (len(s) - 1) * q / 100.0
    lo, hi = int(pos), min(int(pos) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def summarize(samples: list[float]) -> dict:
    return dict(median_ms=statistics.median(samples), p90_ms=percentile(samples, 90),
                mean_ms=statistics.fmean(samples), min_ms=min(samples), n=len(samples))


def time_once(fn: Callable, use_cuda: bool) -> float:
    """One timed call in ms. The queue is drained first so samples don't overlap."""
    if use_cuda:
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        return s.elapsed_time(e)
    t0 = time.perf_counter()
    fn()
    return (time.perf_counter() - t0) * 1e3


def bench_interleaved(fns: dict[str, Callable], warmup: int = WARMUP, iters: int = ITERS,
                      use_cuda: bool | None = None) -> dict[str, list[float]]:
    """Run every config warmup times, then iters rounds in alternating order."""
    if use_cuda is None:
        use_cuda = torch.cuda.is_available()
    names = list(fns)
    for n in names:
        for _ in range(warmup):
            fns[n]()
    sync()
    out = {n: [] for n in names}
    for it in range(iters):
        order = names if it % 2 == 0 else names[::-1]
        for n in order:
            out[n].append(time_once(fns[n], use_cuda))
    return out


def _pkg_version(name: str):
    try:
        from importlib import metadata
        return metadata.version(name)
    except Exception:
        return None


def _direct_url_commit(name: str):
    try:
        from importlib import metadata
        txt = metadata.distribution(name).read_text("direct_url.json")
        if txt:
            return json.loads(txt).get("vcs_info", {}).get("commit_id")
    except Exception:
        pass
    return None


def env_header(extra: dict | None = None) -> dict:
    h = {
        "date_utc": _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "loramux_git": os.environ.get("LORAMUX_GIT_SHA", "unknown"),
        "modal_gpu_request": os.environ.get("LORAMUX_GPU_REQUEST"),
    }
    for p in ("triton", "diffusers", "transformers", "safetensors", "peft", "vllm", "vllm-omni", "sglang", "numpy"):
        v = _pkg_version(p)
        h[p] = v
        if v:
            c = _direct_url_commit(p) or KNOWN_COMMITS.get((p, v))
            if c:
                h[p + "_commit"] = c
    if torch.cuda.is_available():
        h["gpu_name"] = torch.cuda.get_device_name(0)
        h["gpu_count"] = torch.cuda.device_count()
        h["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,clocks.max.sm,power.limit",
                                "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
            h["nvidia_smi"] = q.stdout.strip()
            h["driver"] = q.stdout.split(",")[1].strip() if q.stdout else None
        except Exception as e:  # noqa: BLE001
            h["nvidia_smi"] = f"unavailable: {e}"
    else:
        h["gpu_name"] = None
    if extra:
        h.update(extra)
    return h


def results_dir(default="results") -> Path:
    p = Path(os.environ.get("LORAMUX_RESULTS", default))
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_rows(path, rows: list[dict], header: dict | None = None):
    """Write rows as CSV (union of keys, first-seen order) plus an env sidecar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    if header is not None:
        with open(path.with_suffix(".env.json"), "w") as f:
            json.dump(header, f, indent=1, default=str)
    return path


def raw_rows(samples: dict[str, list[float]], **tags) -> list[dict]:
    """Per-iteration rows for the raw CSV."""
    return [dict(tags, config=n, iter=i, ms=v) for n, vs in samples.items() for i, v in enumerate(vs)]


def read_rows(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))
