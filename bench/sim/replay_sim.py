"""K3 discrete-event simulator: adapter-keyed vs mixed batching on one GPU. Pure CPU.

Policies
  P1   adapter-keyed step batching (vLLM-Omni semantics): the running batch holds
       one (adapters, scales) key, max_num_seqs rows, FIFO with head-of-line
       blocking (vLLM-Omni continuous-batching doc). Changing the active key
       costs swap_ms on the GPU timeline (+ disk read if not in the CPU cache).
  P1g  P1 with greedy admission (skips incompatible requests): kinder to P1.
  P2   mixed batching: key excludes the adapter; a request joins at a step
       boundary once its text is encoded and its adapter is resident in a GPU
       slot. Loads start at arrival on a side stream: disk read (if not in the
       CPU tier) then one H2D copy over a FIFO copy engine. S slots, LRU among
       unpinned. Step time T_mixed(rows, k distinct adapters).
  P3   P2 with zero LoRA cost: T_base, adapters always resident (bound).

GPU timeline per scheduler tick: text-encode newly arrived requests (batched),
admit, one denoise step, VAE for requests that finished (batched). With
--overlap-extras, text encode and VAE run off the denoise path instead
(HANDOFF 11.4 items 2 and 4). Image encode and response are CPU-side.

Per request (HANDOFF 11.3), terms sum exactly to E2E:
  e2e = queue_wait + adapter_wait + text_encode + steps + run_stall + vae_decode + image_encode + response_transfer
  steps = sum of its own step durations; run_stall = other work on the GPU while it was in the batch.

  python -m bench.sim.replay_sim --profile results/k3a_step_profile.csv --model klein --res 1024
  python -m bench.sim.replay_sim --synthetic-table 40,8 --rho 0.5,0.7,0.9   # no GPU data (tests/demo)
  python -m bench.sim.replay_sim ... --validate results/serve_loop_requests.csv --trace results/serve_trace.csv
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
from collections import OrderedDict, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from bench.trace import synth_trace
from bench.trace.synth_trace import Request

TERMS = ["queue_wait", "adapter_wait", "text_encode", "steps", "run_stall", "vae_decode", "image_encode",
         "response_transfer"]


# ----------------------------------------------------------------------------- step times

class StepTable:
    """Step time (ms) for one DiT forward: base(rows), uniform(rows), mixed(rows, k). Linear interpolation."""

    def __init__(self, base: dict, uniform: dict | None = None, mixed: dict | None = None, source=""):
        self.base = dict(sorted(base.items()))
        self.uniform = dict(sorted((uniform or {}).items()))
        self.mixed = {b: dict(sorted(v.items())) for b, v in sorted((mixed or {}).items())}
        self.source = source

    @staticmethod
    def _interp(table: dict, x: float) -> float:
        xs = list(table)
        if not xs:
            raise ValueError("empty step table")
        if x <= xs[0]:
            return table[xs[0]] * (x / xs[0]) if x < xs[0] else table[xs[0]]
        if x >= xs[-1]:
            if x > xs[-1] * 1.0001:
                # linear extrapolation from the last two points (flagged by max_rows())
                if len(xs) >= 2:
                    x0, x1 = xs[-2], xs[-1]
                    return table[x1] + (table[x1] - table[x0]) * (x - x1) / (x1 - x0)
            return table[xs[-1]]
        i = bisect.bisect_right(xs, x)
        x0, x1 = xs[i - 1], xs[i]
        return table[x0] + (table[x1] - table[x0]) * (x - x0) / (x1 - x0)

    def max_rows(self):
        return max(self.base)

    def t_base(self, rows):
        return self._interp(self.base, rows)

    def _ratio_at(self, b, k):
        """T(b, k) / T_base(b) at a measured b, interpolated over k (k=1 is uniform)."""
        pts = {}
        if b in self.uniform:
            pts[1] = self.uniform[b] / self.base[b]
        for kk, v in self.mixed.get(b, {}).items():
            pts[kk] = v / self.base[b]
        if not pts:
            return None
        ks = sorted(pts)
        if k >= ks[-1]:
            return pts[ks[-1]]
        if k <= ks[0]:
            return pts[ks[0]]
        j = bisect.bisect_right(ks, k)
        k0, k1 = ks[j - 1], ks[j]
        return pts[k0] + (pts[k1] - pts[k0]) * (k - k0) / (k1 - k0)

    def t_lora(self, rows, k):
        """Step with k distinct adapters (k=0 -> base)."""
        if k <= 0:
            return self.t_base(rows)
        bs = [b for b in self.base if self._ratio_at(b, k) is not None]
        if not bs:
            return self.t_base(rows)
        ratios = {b: self._ratio_at(b, k) for b in bs}
        return self.t_base(rows) * self._interp(ratios, rows) if rows >= bs[0] else self.t_base(rows) * ratios[bs[0]]

    @classmethod
    def from_profile(cls, path, model, res, set_=None, mode=None):
        base, uni, mix = {}, {}, defaultdict(dict)
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("model") != model or str(r.get("res")) != str(res):
                    continue
                if set_ and r.get("set") and r["set"] != set_:
                    continue
                if mode and r.get("mode") and r["mode"] != mode:
                    continue
                if r.get("config") not in ("base", "uniform", "mixed"):
                    continue
                bs, ms = int(r["bs"]), float(r["median_ms"])
                if r["config"] == "base":
                    base[bs] = ms
                elif r["config"] == "uniform":
                    uni[bs] = ms
                else:
                    mix[bs][int(r["k"])] = ms
        if not base:
            raise ValueError(f"no base rows for model={model} res={res} in {path}")
        return cls(base, uni, mix, source=f"{path}:{model}:{res}:{set_ or 'any'}:{mode or 'any'}")

    @classmethod
    def synthetic(cls, fixed_ms: float, per_row_ms: float, lora_frac: float = 0.0, per_k_frac: float = 0.0,
                  rows=(1, 2, 4, 8, 16)):
        """T_base = fixed + per_row*rows; LoRA adds lora_frac (+ per_k_frac per extra adapter). For tests/demo."""
        base = {b: fixed_ms + per_row_ms * b for b in rows}
        uni = {b: base[b] * (1 + lora_frac) for b in rows}
        mix = {b: {k: base[b] * (1 + lora_frac + per_k_frac * (k - 1)) for k in rows if 2 <= k <= b} for b in rows}
        return cls(base, uni, mix, source=f"synthetic({fixed_ms},{per_row_ms},{lora_frac},{per_k_frac})")


def extras_from_profile(path, model, res) -> dict:
    """text_encode / vae_decode / jpeg rows written by profile_steps --extras (None if absent)."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("model") != model:
                continue
            if r.get("config") == "text_encode":
                out["text_encode_ms"] = float(r["median_ms"])
            if r.get("config") == "vae_decode" and str(r.get("res")) == str(res):
                out.setdefault("vae", {})[int(r["bs"])] = float(r["median_ms"])
            if r.get("config") == "jpeg_encode_cpu" and str(r.get("res")) == str(res) and r.get("median_ms"):
                out.setdefault("jpeg", {})[int(r["bs"])] = float(r["median_ms"])
    if "vae" in out and len(out["vae"]) >= 2:
        xs = sorted(out["vae"])
        per = (out["vae"][xs[-1]] - out["vae"][xs[0]]) / (xs[-1] - xs[0])
        out["vae_per_req_ms"], out["vae_fixed_ms"] = per, out["vae"][xs[0]] - per * xs[0]
    if "jpeg" in out:
        b = max(out["jpeg"])
        out["image_encode_ms"] = out["jpeg"][b] / b
    return out


def swap_from_csv(path) -> dict:
    """Derived rows written by bench/vllm_omni_swap_cost.py."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("kind") == "derived" and r.get("value_ms") not in (None, ""):
                out[r["name"]] = float(r["value_ms"])
    return out


# ----------------------------------------------------------------------------- config

@dataclass
class SimConfig:
    steps: int = 28
    max_bs: int = 8                    # P2/P3 requests per batch
    max_num_seqs: int = 8              # P1 requests per batch
    cfg_mult: int = 1                  # DiT rows per request (2 if CFG is batched)
    text_encode_ms: float = 0.0        # per text-encode call
    text_encode_per_req_ms: float = 0.0
    vae_fixed_ms: float = 0.0
    vae_per_req_ms: float = 0.0
    image_encode_ms: float = 0.0
    response_ms: float = 0.0
    overlap_extras: bool = False
    gpu_slots: int = 16
    cpu_capacity_gb: float = 64.0
    h2d_gbps: float = 20.0
    disk_gbps: float = 2.0
    cpu_prewarm: bool = False          # every adapter starts in the CPU tier (serve_loop pre-registers)
    swap_ms: float = 0.0               # P1: activate another adapter
    deactivate_ms: float = 0.0         # P1: LoRA -> base
    p1_lora_step: str = "uniform"      # uniform | base | omni
    omni_step_overhead: float = 0.0    # used when p1_lora_step == 'omni'
    warmup_frac: float = 0.05
    adapter_mb: dict = field(default_factory=dict)   # adapter id -> MB at native rank
    default_adapter_mb: float = 100.0
    assumed: list = field(default_factory=list)      # names of parameters not measured

    def bytes_of(self, key) -> float:
        if key is None:
            return 0.0
        return 1e6 * sum(self.adapter_mb.get(a, self.default_adapter_mb) for a, _ in key)


@dataclass
class SimReq:
    rid: int
    arrival: float
    key: tuple | None
    n_adapters: int
    t_text_start: float = math.nan
    t_text_done: float = math.nan
    t_resident: float = math.nan
    t_admit: float = math.nan
    t_last_step: float = math.nan
    t_vae_done: float = math.nan
    t_done: float = math.nan
    steps_done: int = 0
    step_ms: float = 0.0
    adapter_wait_ms: float = 0.0
    source: str = "base"
    pinned: bool = False

    @property
    def is_lora(self):
        return self.key is not None


# ----------------------------------------------------------------------------- adapter tiers

class Tiers:
    """GPU slots (LRU among unpinned) + CPU LRU by bytes + FIFO copy engine. Times in ms."""

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.gpu: OrderedDict = OrderedDict()      # key -> ready time
        self.refs = defaultdict(int)
        self.cpu: OrderedDict = OrderedDict()      # key -> bytes
        self.cpu_bytes = 0.0
        self.copy_free = 0.0
        self.h2d_bytes = 0.0
        self.stats = defaultdict(int)

    def in_cpu(self, key) -> bool:
        return self.cfg.cpu_prewarm or key in self.cpu

    def _cpu_touch(self, key):
        b = self.cfg.bytes_of(key)
        if key in self.cpu:
            self.cpu.move_to_end(key)
            return True
        self.cpu[key] = b
        self.cpu_bytes += b
        while self.cpu_bytes > self.cfg.cpu_capacity_gb * 1e9 and len(self.cpu) > 1:
            _, ob = self.cpu.popitem(last=False)
            self.cpu_bytes -= ob
        return False

    def load_ms(self, key, in_cpu: bool) -> tuple[float, float]:
        b = self.cfg.bytes_of(key)
        disk = 0.0 if in_cpu else b / (self.cfg.disk_gbps * 1e9) * 1e3
        return disk, b / (self.cfg.h2d_gbps * 1e9) * 1e3

    def acquire(self, key, now) -> tuple[float | None, str]:
        """Pin key in a GPU slot; start its load if needed. (ready_ms, source) or (None, '') if no slot."""
        if key in self.gpu:
            self.refs[key] += 1
            self.gpu.move_to_end(key)
            self.stats["gpu_hit"] += 1
            return self.gpu[key], "gpu-hit" if self.gpu[key] <= now else "inflight"
        if len(self.gpu) >= self.cfg.gpu_slots:
            victim = next((k for k in self.gpu if self.refs[k] == 0), None)
            if victim is None:
                return None, ""
            del self.gpu[victim]
            self.stats["evict"] += 1
        in_cpu = self.in_cpu(key)
        self._cpu_touch(key)
        disk, h2d = self.load_ms(key, in_cpu)
        start = max(now + disk, self.copy_free)
        ready = start + h2d
        self.copy_free = ready
        self.h2d_bytes += self.cfg.bytes_of(key)
        self.gpu[key] = ready
        self.refs[key] += 1
        self.stats["cpu_hit" if in_cpu else "disk_hit"] += 1
        return ready, "cpu-hit" if in_cpu else "disk-hit"

    def release(self, key):
        self.refs[key] -= 1
        assert self.refs[key] >= 0


# ----------------------------------------------------------------------------- simulator

def simulate(trace: list[Request], table: StepTable, cfg: SimConfig, policy: str) -> tuple[list[SimReq], dict]:
    assert policy in ("P1", "P1g", "P2", "P3"), policy
    reqs = [SimReq(r.req_id, r.arrival_s * 1e3, r.key, len(r.adapters)) for r in sorted(trace, key=lambda r: r.arrival_s)]
    n = len(reqs)
    tiers = Tiers(cfg)
    now = 0.0
    nxt = 0
    to_encode: list[SimReq] = []
    waiting: list[SimReq] = []
    need_slot: list[SimReq] = []
    running: list[SimReq] = []
    active = None              # P1 active key
    vae_free = 0.0             # side stream for VAE when overlapped
    n_done = 0
    batch_sizes, swaps = [], 0
    mixed = policy in ("P2", "P3")
    cap = cfg.max_bs if mixed else cfg.max_num_seqs
    max_rows = table.max_rows()

    while n_done < n:
        # arrivals up to now
        while nxt < n and reqs[nxt].arrival <= now:
            r = reqs[nxt]
            nxt += 1
            if cfg.overlap_extras:
                r.t_text_start = r.arrival
                r.t_text_done = r.arrival + cfg.text_encode_ms + cfg.text_encode_per_req_ms
            to_encode.append(r)
            if policy == "P2" and r.is_lora:
                need_slot.append(r)
            elif policy == "P3" or not r.is_lora:
                r.t_resident = r.arrival
        # P2: start loads for requests waiting on a slot (FIFO)
        if need_slot:
            still = []
            for r in need_slot:
                ready, src = tiers.acquire(r.key, now)
                if ready is None:
                    still.append(r)
                else:
                    r.t_resident, r.source, r.pinned = ready, src, True
            need_slot = still
        # text encode (serial: one batched call on the GPU timeline)
        if to_encode:
            if not cfg.overlap_extras:
                dur = cfg.text_encode_ms + cfg.text_encode_per_req_ms * len(to_encode)
                for r in to_encode:
                    r.t_text_start, r.t_text_done = now, now + dur
                now += dur
            waiting.extend(to_encode)
            to_encode = []
        # admission
        free = cap - len(running)
        admitted = []
        if free > 0 and waiting:
            if mixed:
                for r in waiting:
                    if len(admitted) >= free:
                        break
                    if r.t_text_done <= now and not math.isnan(r.t_resident) and r.t_resident <= now:
                        admitted.append(r)
            else:
                ready = [r for r in waiting if r.t_text_done <= now]
                if ready and not running and ready[0].key != active:
                    head = ready[0]
                    if head.key is None:
                        cost = cfg.deactivate_ms
                        src = "base"
                    else:
                        in_cpu = tiers.in_cpu(head.key)
                        tiers._cpu_touch(head.key)
                        disk, _ = tiers.load_ms(head.key, in_cpu)
                        cost = cfg.swap_ms + disk
                        src = "cpu-hit" if in_cpu else "disk-hit"
                    now += cost
                    active = head.key
                    swaps += 1
                    for r in ready:
                        if r.key == active:
                            r.adapter_wait_ms, r.source = cost, src
                for r in ready:
                    if len(admitted) >= free:
                        break
                    if r.key == active:
                        admitted.append(r)
                    elif policy == "P1":
                        break        # head-of-line blocking
                for r in admitted:
                    if r.is_lora:
                        r.t_resident = now
                        if r.source == "base":
                            r.source = "active"
            if admitted:
                ids = {id(r) for r in admitted}
                waiting = [r for r in waiting if id(r) not in ids]
                for r in admitted:
                    r.t_admit = now
                    if mixed and r.is_lora and policy == "P2":
                        r.adapter_wait_ms = max(0.0, r.t_resident - r.t_text_done)
                running.extend(admitted)
        if running:
            rows = len(running) * cfg.cfg_mult
            if rows > max_rows:
                raise ValueError(f"batch rows {rows} beyond the profiled max {max_rows}")
            if policy == "P3":
                dur = table.t_base(rows)
            elif mixed:
                k = len({r.key for r in running if r.key is not None})
                dur = table.t_lora(rows, k)
            else:
                if active is None:
                    dur = table.t_base(rows)
                elif cfg.p1_lora_step == "base":
                    dur = table.t_base(rows)
                elif cfg.p1_lora_step == "omni":
                    dur = table.t_base(rows) * (1.0 + cfg.omni_step_overhead)
                else:
                    dur = table.t_lora(rows, 1)
            batch_sizes.append(len(running))
            now += dur
            fin = []
            for r in running:
                r.steps_done += 1
                r.step_ms += dur
                if r.steps_done >= cfg.steps:
                    r.t_last_step = now
                    fin.append(r)
            if fin:
                running = [r for r in running if r.steps_done < cfg.steps]
                vdur = cfg.vae_fixed_ms + cfg.vae_per_req_ms * len(fin)
                if cfg.overlap_extras:
                    vae_free = max(vae_free, now) + vdur
                    t_v = vae_free
                else:
                    now += vdur
                    t_v = now
                for r in fin:
                    r.t_vae_done = t_v
                    r.t_done = t_v + cfg.image_encode_ms + cfg.response_ms
                    if r.pinned:
                        tiers.release(r.key)
                    n_done += 1
            continue
        # idle: jump to the next event
        cands = []
        if nxt < n:
            cands.append(reqs[nxt].arrival)
        for r in waiting:
            if mixed:
                if math.isnan(r.t_resident):
                    continue          # no slot yet; a slot frees when something finishes
                t = max(r.t_text_done, r.t_resident)
            else:
                t = r.t_text_done
            if t > now:
                cands.append(t)
        if not cands:
            if waiting or need_slot:
                raise RuntimeError(f"{policy}: stuck with {len(waiting)} waiting, {len(need_slot)} without a slot")
            break
        now = max(now, min(cands))
    stats = dict(swaps=swaps, mean_batch=float(np.mean(batch_sizes)) if batch_sizes else 0.0,
                 h2d_gb=tiers.h2d_bytes / 1e9, **{f"tier_{k}": v for k, v in tiers.stats.items()})
    return reqs, stats


def breakdown(r: SimReq, cfg: SimConfig) -> dict:
    e2e = r.t_done - r.arrival
    text = r.t_text_done - r.t_text_start
    steps = r.step_ms
    run_stall = max(0.0, (r.t_last_step - r.t_admit) - steps)
    vae = r.t_vae_done - r.t_last_step
    aw = r.adapter_wait_ms
    queue = e2e - (aw + text + steps + run_stall + vae + cfg.image_encode_ms + cfg.response_ms)
    return dict(queue_wait=queue, adapter_wait=aw, text_encode=text, steps=steps, run_stall=run_stall,
                vae_decode=vae, image_encode=cfg.image_encode_ms, response_transfer=cfg.response_ms, e2e=e2e)


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else math.nan


def summarize(reqs: list[SimReq], cfg: SimConfig, stats: dict, **tags) -> dict:
    k0 = int(len(reqs) * cfg.warmup_frac)
    rs = sorted(reqs, key=lambda r: r.arrival)[k0:]
    e2e = np.array([r.t_done - r.arrival for r in rs])
    lo = np.array([r.t_done - r.arrival for r in rs if r.is_lora])
    ba = np.array([r.t_done - r.arrival for r in rs if not r.is_lora])
    span = (max(r.t_done for r in rs) - min(r.arrival for r in rs)) / 1e3 if rs else math.nan
    out = dict(tags, n=len(rs), throughput_rps=len(rs) / span if span > 0 else math.nan,
               p50_ms=pct(e2e, 50), p90_ms=pct(e2e, 90), p99_ms=pct(e2e, 99), mean_ms=float(e2e.mean()) if len(e2e) else math.nan,
               lora_p50_ms=pct(lo, 50), lora_p99_ms=pct(lo, 99), base_p50_ms=pct(ba, 50), base_p99_ms=pct(ba, 99),
               lora_frac=float(np.mean([r.is_lora for r in rs])) if rs else math.nan, **stats)
    aw = [r.adapter_wait_ms for r in rs if r.source == "cpu-hit"]
    out["cpu_hit_adapter_wait_p90_ms"] = pct(np.array(aw), 90) if aw else math.nan
    return out


def base_capacity_rps(table: StepTable, cfg: SimConfig, n: int | None = None) -> float:
    """Saturated all-base throughput with the same extras model: the rho = 1 reference."""
    n = n or max(200, 25 * cfg.max_bs)
    trace = [Request(i, 0.0) for i in range(n)]
    c = SimConfig(**{**asdict(cfg), "warmup_frac": 0.0})
    reqs, _ = simulate(trace, table, c, "P3")
    return n / ((max(r.t_done for r in reqs)) / 1e3)


def adapter_mb_from_model(model: str, n_adapters: int = 2000) -> dict:
    """Trace adapter id -> perf-set adapter (id % 64) -> MB at native rank for the model's target linears."""
    from bench.common import N_PERF, perf_spec
    from loramux.formats.keymaps import get
    km = get(model)
    per_rank = {}
    for kind in ("attn", "all"):
        per_rank[kind] = sum(di + do for di, do in km.shapes_for(kind).values()) * 2 / 1e6   # MB per unit rank, bf16
    out = {}
    for a in range(n_adapters):
        s = perf_spec(a % N_PERF)
        out[a] = s["rank"] * per_rank[s["target"]]
    return out


def run_sweep(trace_fn, table, cfg, rhos, policies, cap_rps=None):
    cap_rps = cap_rps or base_capacity_rps(table, cfg)
    summaries, per_req = [], []
    for rho in rhos:
        rate = rho * cap_rps
        trace = trace_fn(rate)
        for pol in policies:
            reqs, stats = simulate(trace, table, cfg, pol)
            summaries.append(summarize(reqs, cfg, stats, policy=pol, rho=rho, rate_rps=rate, capacity_rps=cap_rps))
            for r in reqs:
                per_req.append(dict(policy=pol, rho=rho, req_id=r.rid, is_lora=int(r.is_lora),
                                    n_adapters=r.n_adapters, adapter_source=r.source, arrival_ms=r.arrival,
                                    **breakdown(r, cfg)))
    return summaries, per_req, cap_rps


def k3_verdict(summaries, rhos=(0.7, 0.9), p1="P1", p2="P2") -> list[dict]:
    by = {(s["policy"], s["rho"]): s for s in summaries}
    out = []
    for rho in rhos:
        a, b = by.get((p1, rho)), by.get((p2, rho))
        if not a or not b:
            continue
        thr = b["throughput_rps"] / a["throughput_rps"]
        p99 = b["p99_ms"] / a["p99_ms"]
        out.append(dict(rho=rho, vs=p1, throughput_ratio=thr, p99_ratio=p99, passed=bool(thr >= 1.5 or p99 <= 0.5)))
    return out


def validate(measured_csv, trace, table, cfg, policies, tol=0.10) -> list[dict]:
    """Predicted vs measured P50 E2E per policy on the same trace slice (HANDOFF K3d)."""
    meas = defaultdict(list)
    with open(measured_csv, newline="") as f:
        for r in csv.DictReader(f):
            meas[r["policy"]].append(float(r["e2e"]))
    out = []
    for pol in policies:
        if pol not in meas:
            continue
        reqs, stats = simulate(trace, table, SimConfig(**{**asdict(cfg), "warmup_frac": 0.0}), pol)
        pred = pct(np.array([r.t_done - r.arrival for r in reqs]), 50)
        m = pct(np.array(meas[pol]), 50)
        out.append(dict(policy=pol, measured_p50_ms=m, predicted_p50_ms=pred, rel_err=abs(pred - m) / m,
                        passed=abs(pred - m) / m <= tol))
    return out


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def build_cfg(a) -> SimConfig:
    cfg = SimConfig(steps=a.steps, max_bs=a.max_bs, max_num_seqs=a.max_num_seqs, cfg_mult=a.cfg_mult,
                    gpu_slots=a.slots, cpu_capacity_gb=a.cpu_gb, h2d_gbps=a.h2d_gbps, disk_gbps=a.disk_gbps,
                    overlap_extras=a.overlap_extras, p1_lora_step=a.p1_lora_step, warmup_frac=a.warmup_frac,
                    cpu_prewarm=a.cpu_prewarm)
    assumed = []
    ext = extras_from_profile(a.profile, a.model, a.res) if a.profile else {}
    for name in ("text_encode_ms", "vae_fixed_ms", "vae_per_req_ms", "image_encode_ms"):
        cli = getattr(a, name)
        if cli is not None:
            setattr(cfg, name, cli)
            assumed.append(f"{name}=cli")
        elif name in ext:
            setattr(cfg, name, ext[name])
        else:
            assumed.append(f"{name}=0 (not measured)")
    sw = swap_from_csv(a.swap_csv) if a.swap_csv else {}
    cfg.swap_ms = a.swap_ms if a.swap_ms is not None else sw.get("switch_ms", 0.0)
    cfg.deactivate_ms = a.deactivate_ms if a.deactivate_ms is not None else sw.get("deactivate_ms", cfg.swap_ms)
    cfg.omni_step_overhead = sw.get("per_step_lora_overhead_frac", 0.0)
    if a.swap_ms is None and "switch_ms" not in sw:
        assumed.append("swap_ms=0 (not measured; favours P1)")
    if a.p1_lora_step == "omni" and "per_step_lora_overhead_frac" not in sw:
        assumed.append("omni_step_overhead=0 (not measured)")
    if a.h2d_gbps_from:
        assumed.append(f"h2d_gbps from {a.h2d_gbps_from}")
    else:
        assumed.append(f"h2d_gbps={a.h2d_gbps} (assumed)")
    assumed.append(f"disk_gbps={a.disk_gbps} (assumed)")
    if a.model in ("qwen", "klein"):
        cfg.adapter_mb = adapter_mb_from_model(a.model)
    else:
        assumed.append(f"adapter size {cfg.default_adapter_mb} MB (assumed)")
    cfg.assumed = assumed
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--profile", default=None, help="CSV from bench/profile_steps.py")
    ap.add_argument("--synthetic-table", default=None, help="fixed_ms,per_row_ms[,lora_frac,per_k_frac] instead of --profile")
    ap.add_argument("--model", default="klein")
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--set", default=None, help="adapter set in the profile (attn|all)")
    ap.add_argument("--mode", default=None, help="eager|compiled rows of the profile")
    ap.add_argument("--trace", default="synth", help="synth | gentd26-processing | gentd26-request | path.csv")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--rho", default="0.5,0.7,0.9")
    ap.add_argument("--policies", default="P1,P1g,P2,P3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--max-bs", type=int, default=8)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--cfg-mult", type=int, default=1)
    ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--cpu-gb", type=float, default=64.0)
    ap.add_argument("--h2d-gbps", type=float, default=20.0)
    ap.add_argument("--h2d-gbps-from", default=None, help="note where the H2D number came from (payload_bench)")
    ap.add_argument("--disk-gbps", type=float, default=2.0)
    ap.add_argument("--cpu-prewarm", action="store_true", help="all adapters start in the CPU tier (serve_loop does this)")
    ap.add_argument("--text-encode-ms", dest="text_encode_ms", type=float, default=None)
    ap.add_argument("--vae-fixed-ms", dest="vae_fixed_ms", type=float, default=None)
    ap.add_argument("--vae-per-req-ms", dest="vae_per_req_ms", type=float, default=None)
    ap.add_argument("--image-encode-ms", dest="image_encode_ms", type=float, default=None)
    ap.add_argument("--overlap-extras", action="store_true")
    ap.add_argument("--swap-csv", default=None, help="CSV from bench/vllm_omni_swap_cost.py")
    ap.add_argument("--swap-ms", type=float, default=None)
    ap.add_argument("--deactivate-ms", type=float, default=None)
    ap.add_argument("--p1-lora-step", choices=["uniform", "base", "omni"], default="uniform")
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--validate", default=None, help="serve_loop per-request CSV to compare P50 against")
    ap.add_argument("--out", default="results/k3_sim")
    a = ap.parse_args(argv)
    if a.synthetic_table:
        v = [float(x) for x in a.synthetic_table.split(",")]
        table = StepTable.synthetic(*v)
    elif a.profile:
        table = StepTable.from_profile(a.profile, a.model, a.res, a.set, a.mode)
    else:
        raise SystemExit("need --profile or --synthetic-table")
    cfg = build_cfg(a)
    policies = [p for p in a.policies.split(",") if p]
    if a.validate:
        trace = synth_trace.read_trace(a.trace)
        res = validate(a.validate, trace, table, cfg, policies)
        write_csv(a.out + "_validation.csv", res)
        print(json.dumps(res, indent=1))
        return res
    gentd = None
    if a.trace.startswith("gentd26"):
        from bench.trace import load_gentd26
        gentd = load_gentd26.download()
        mode = a.trace.split("-", 1)[1] if "-" in a.trace else "processing"
        base_seq = load_gentd26.build_trace(gentd, mode=mode, rate=1.0, seed=a.seed, n=a.n)
    elif a.trace != "synth":
        base_seq = synth_trace.read_trace(a.trace)
    else:
        base_seq = None

    def trace_fn(rate):
        if base_seq is None:
            return synth_trace.synth(a.n, rate, seed=a.seed)
        return synth_trace.rescale_arrivals(base_seq, rate, poisson=a.trace.startswith("gentd26-processing"), seed=a.seed)

    rhos = [float(x) for x in a.rho.split(",")]
    summaries, per_req, cap = run_sweep(trace_fn, table, cfg, rhos, policies)
    verdict = k3_verdict(summaries) + (k3_verdict(summaries, p1="P1g") if "P1g" in policies else [])
    write_csv(a.out + "_summary.csv", summaries)
    write_csv(a.out + "_requests.csv", per_req)
    meta = dict(table=table.source, config=asdict(cfg), capacity_rps=cap, trace=a.trace, n=a.n, verdict=verdict,
                assumed=cfg.assumed)
    Path(a.out + "_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    for s in summaries:
        print(f"{s['policy']:<4} rho={s['rho']:.2f} thr={s['throughput_rps']:.3f}/s p50={s['p50_ms'] / 1e3:.2f}s "
              f"p99={s['p99_ms'] / 1e3:.2f}s batch={s['mean_batch']:.2f} swaps={s['swaps']}")
    for v in verdict:
        print(f"K3 rho={v['rho']}: P2/{v['vs']} throughput x{v['throughput_ratio']:.2f}, P99 x{v['p99_ratio']:.2f} "
              f"-> {'PASS' if v['passed'] else 'FAIL'}")
    if cfg.assumed:
        print("assumed (not measured): " + "; ".join(cfg.assumed))
    print(f"wrote {a.out}_summary.csv, {a.out}_requests.csv")
    return summaries


if __name__ == "__main__":
    main()
