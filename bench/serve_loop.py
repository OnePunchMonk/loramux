"""Minimal step-wise batching server loop on diffusers + loramux (K3d, K3e).

Replays a trace in real time on one GPU and logs the HANDOFF 11.3 breakdown per
request, in the same columns as bench/sim/replay_sim.py so the simulator can
be validated on the same slice (predicted P50 within 10%).

Loop, per tick: take arrivals; (P2) start adapter loads into pinned pool slots;
text-encode new arrivals as one batch; admit; one denoise step for the running
batch (requests at different step indices share it; per-row Euler update);
VAE-decode requests that finished; JPEG-encode on a CPU thread pool.

  P1  adapter-keyed (vLLM-Omni semantics): one key per batch, FIFO head-of-line
      blocking, a key change costs --swap-ms in total (real pool load + sleep).
  P2  mixed: any adapters per batch, admit when text is done and the adapter's
      H2D event has completed (event.query(), no host sync).

Runners: klein (FLUX.2 klein 4B), qwen (Qwen-Image), toy (CPU, for tests).
Eager only: changing batch composition would recompile under torch.compile.

  python -m bench.serve_loop --runner klein --trace synth --rho 0.7 --minutes 10 --policy P2
  python -m bench.serve_loop --runner toy --smoke
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import torch

from bench import timing
from bench.common import N_PERF, perf_spec, synth_adapter
from bench.sim.replay_sim import TERMS, write_csv
from bench.trace import synth_trace
from loramux.formats import compose_multi


@dataclass
class SReq:
    rid: int
    arrival_ms: float
    key: tuple | None
    prompt: str
    seed: int
    t_text_start: float = math.nan
    t_text_done: float = math.nan
    t_resident: float = math.nan
    t_admit: float = math.nan
    t_last_step: float = math.nan
    t_vae_done: float = math.nan
    t_enc_done: float = math.nan
    step_idx: int = 0
    step_ms: float = 0.0
    adapter_wait_ms: float = 0.0
    source: str = "base"
    event: object = None
    pinned: bool = False
    cond: object = None
    latent: torch.Tensor | None = None
    out_bytes: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def is_lora(self):
        return self.key is not None


# ----------------------------------------------------------------------------- runners

class ToyRunner:
    """ToyDiT + fake text encoder / VAE with fixed costs. For CPU tests of the loop."""

    def __init__(self, res, steps, device, dtype, text_ms=2.0, vae_ms=3.0):
        from bench.models import ToyDiT
        self.tr = ToyDiT().to(device, dtype).eval()
        self.device, self.dtype, self.steps = device, dtype, steps
        self.n_img = max(1, (res // 16) ** 2)
        self.text_ms, self.vae_ms = text_ms, vae_ms
        self.sigmas = torch.linspace(1.0, 0.0, steps + 1)

    def encode(self, prompts):
        time.sleep(self.text_ms / 1e3)
        g = torch.Generator().manual_seed(len(prompts))
        return [torch.randn(8, self.tr.d, generator=g).to(self.device, self.dtype) for _ in prompts]

    def init_latent(self, seed):
        g = torch.Generator().manual_seed(seed)
        return torch.randn(1, self.n_img, self.tr.d, generator=g).to(self.device, self.dtype)

    def forward(self, lat, idx, conds):
        t = self.sigmas[idx].to(self.device, self.dtype)
        return self.tr(lat, torch.stack(conds), t)

    def decode(self, lats):
        time.sleep(self.vae_ms / 1e3)
        x = torch.cat(lats).float()
        return (x.sigmoid()[:, None, :8, :8].expand(-1, 3, -1, -1) * 255).to(torch.uint8).cpu()


def _schedule(pipe, image_seq_len, steps, device, kind):
    import numpy as np
    sched = copy.deepcopy(pipe.scheduler)
    sig = np.linspace(1.0, 1 / steps, steps)
    if kind == "klein":
        from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps
        mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=steps)
    else:
        from diffusers.pipelines.qwenimage.pipeline_qwenimage import calculate_shift, retrieve_timesteps
        c = sched.config
        mu = calculate_shift(image_seq_len, c.get("base_image_seq_len", 256), c.get("max_image_seq_len", 4096),
                             c.get("base_shift", 0.5), c.get("max_shift", 1.15))
    ts, _ = retrieve_timesteps(sched, steps, device, sigmas=sig, mu=mu)
    return ts.float(), sched.sigmas.float().to(device)


def _to_uint8(img):
    return ((img.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu()


class KleinRunner:
    def __init__(self, res, steps, device, dtype):
        from diffusers import Flux2KleinPipeline
        from loramux.formats.keymaps import flux2_klein
        self.P = Flux2KleinPipeline
        self.pipe = Flux2KleinPipeline.from_pretrained(flux2_klein.MODEL, torch_dtype=dtype).to(device)
        self.tr = self.pipe.transformer
        self.device, self.dtype, self.res = device, dtype, res
        self.h = self.w = res // 16
        self.n_img = self.h * self.w
        self.timesteps, self.sigmas = _schedule(self.pipe, self.n_img, steps, device, "klein")
        self.img_ids = self.P._prepare_latent_ids(torch.zeros(1, 1, self.h, self.w)).to(device)

    def encode(self, prompts):
        emb, ids = self.pipe.encode_prompt(prompt=list(prompts), device=self.device, max_sequence_length=512)
        return [(emb[i], ids[i]) for i in range(len(prompts))]

    def init_latent(self, seed):
        g = torch.Generator(device="cpu").manual_seed(seed)
        c = self.tr.config.in_channels
        lat = torch.randn(1, c, self.h, self.w, generator=g).to(self.device, self.dtype)
        return self.P._pack_latents(lat)

    def forward(self, lat, idx, conds):
        B = lat.shape[0]
        t = (self.timesteps[idx] / 1000).to(lat.dtype)
        emb = torch.stack([c[0] for c in conds])
        ids = torch.stack([c[1] for c in conds])
        out = self.tr(hidden_states=lat, timestep=t, guidance=None, encoder_hidden_states=emb, txt_ids=ids,
                      img_ids=self.img_ids.expand(B, -1, -1), return_dict=False)[0]
        return out[:, : self.n_img]

    def decode(self, lats):
        vae = self.pipe.vae
        x = torch.cat(lats)
        x = self.P._unpack_latents_with_ids(x, self.img_ids.expand(x.shape[0], -1, -1), self.h, self.w)
        mean = vae.bn.running_mean.view(1, -1, 1, 1).to(x.device, x.dtype)
        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(x.device, x.dtype)
        x = self.P._unpatchify_latents(x * std + mean)
        return _to_uint8(vae.decode(x, return_dict=False)[0])


class QwenRunner:
    """Qwen-Image. With --cfg, true CFG as two forwards per step (same rows), as the diffusers pipeline does."""

    def __init__(self, res, steps, device, dtype, cfg_scale=4.0):
        from diffusers import QwenImagePipeline
        from loramux.formats.keymaps import qwen_image
        self.pipe = QwenImagePipeline.from_pretrained(qwen_image.MODEL, torch_dtype=dtype).to(device)
        self.tr = self.pipe.transformer
        self.device, self.dtype, self.res = device, dtype, res
        self.h = self.w = res // 16
        self.n_img = self.h * self.w
        self.cfg_scale = cfg_scale
        self.timesteps, self.sigmas = _schedule(self.pipe, self.n_img, steps, device, "qwen")

    def encode(self, prompts):
        ps = list(prompts)
        emb, mask = self.pipe.encode_prompt(prompt=ps, device=self.device)
        out = []
        neg = None
        if self.cfg_scale > 1:
            ne, nm = self.pipe.encode_prompt(prompt=[" "] * len(ps), device=self.device)
            neg = [(ne[i], None if nm is None else nm[i]) for i in range(len(ps))]
        for i in range(len(ps)):
            out.append(((emb[i], None if mask is None else mask[i]), None if neg is None else neg[i]))
        return out

    def init_latent(self, seed):
        g = torch.Generator(device="cpu").manual_seed(seed)
        c = self.tr.config.in_channels // 4
        lat = self.pipe.prepare_latents(1, c, self.res, self.res, self.dtype, "cpu", g)
        return lat.to(self.device)

    @staticmethod
    def _pad(items, device):
        L = max(e.shape[0] for e, _ in items)
        emb = torch.zeros(len(items), L, items[0][0].shape[-1], device=device, dtype=items[0][0].dtype)
        mask = torch.zeros(len(items), L, device=device, dtype=torch.long)
        for i, (e, m) in enumerate(items):
            n = e.shape[0] if m is None else int(m.sum())
            emb[i, :n] = e[:n]
            mask[i, :n] = 1
        return emb, (None if bool(mask.all()) else mask)

    def _fwd(self, lat, t, items):
        emb, mask = self._pad(items, self.device)
        return self.tr(hidden_states=lat, timestep=t, encoder_hidden_states=emb, encoder_hidden_states_mask=mask,
                       img_shapes=[[(1, self.h, self.w)]] * lat.shape[0], return_dict=False)[0]

    def forward(self, lat, idx, conds):
        t = (self.timesteps[idx] / 1000).to(lat.dtype)
        v = self._fwd(lat, t, [c[0] for c in conds])
        if self.cfg_scale > 1:
            nv = self._fwd(lat, t, [c[1] for c in conds])
            comb = nv + self.cfg_scale * (v - nv)
            v = comb * (torch.norm(v, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))
        return v

    def decode(self, lats):
        vae = self.pipe.vae
        x = self.pipe._unpack_latents(torch.cat(lats), self.res, self.res, self.pipe.vae_scale_factor).to(vae.dtype)
        mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(x.device, x.dtype)
        std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(x.device, x.dtype)
        return _to_uint8(vae.decode(x / std + mean, return_dict=False)[0][:, :, 0])


RUNNERS = {"toy": ToyRunner, "klein": KleinRunner, "qwen": QwenRunner}
TARGET_MODEL = {"toy": "toy", "klein": "klein", "qwen": "qwen"}


# ----------------------------------------------------------------------------- adapters

class AdapterSource:
    """Trace adapter id -> perf adapter (id % 64) tensors; multi-LoRA keys -> one composite slot."""

    def __init__(self, shapes_by_kind: dict, r_max: int, seed=0):
        self.shapes_by_kind, self.r_max, self.seed = shapes_by_kind, r_max, seed
        self._perf: dict[int, dict] = {}
        self.truncated = 0

    def perf(self, pid):
        if pid not in self._perf:
            s = perf_spec(pid)
            self._perf[pid] = synth_adapter(self.shapes_by_kind[s["target"]], s["rank"], seed=self.seed * 1000 + pid)
        return self._perf[pid]

    def canonical(self, key) -> dict:
        parts, total = [], 0
        for a, sc in key:
            pid = a % N_PERF
            r = perf_spec(pid)["rank"]
            if total + r > self.r_max:
                self.truncated += 1
                break
            parts.append((self.perf(pid), sc))
            total += r
        if len(parts) == 1 and len(key) == 1:
            ad, sc = parts[0]
            return {k: (a, b * sc) if sc != 1.0 else (a, b) for k, (a, b) in ad.items()}
        layers = set().union(*[p.keys() for p, _ in parts])
        out = {}
        for k in layers:
            items = [(p[k][0], p[k][1], sc) for p, sc in parts if k in p]
            out[k] = compose_multi(items)
        return out


def pool_key(key):
    return "+".join(f"{a}@{s:g}" for a, s in key)


# ----------------------------------------------------------------------------- loop

def serve(trace, runner, handle, src: AdapterSource, policy: str, args) -> list[SReq]:
    pool = handle.pool
    use_cuda = str(args.device).startswith("cuda")

    def sync():
        if use_cuda:
            torch.cuda.synchronize()

    reqs = [SReq(r.req_id, r.arrival_s * 1e3 / args.time_scale, r.key, f"prompt {r.req_id % 97}: a fox, ink wash",
                 seed=r.req_id) for r in sorted(trace, key=lambda r: r.arrival_s)]
    # pre-register every key of the slice (CPU tier warm; mirrors replay_sim --cpu-prewarm)
    for k in {r.key for r in reqs if r.key is not None}:
        handle.register(pool_key(k), src.canonical(k))
    n, nxt = len(reqs), 0
    to_encode, waiting, running, need_slot = [], [], [], []
    active, active_pinned, active_slot = None, None, -1
    steps = args.steps
    jpeg = ThreadPoolExecutor(max_workers=2)
    futures = []
    t0 = time.perf_counter()
    now = lambda: (time.perf_counter() - t0) * 1e3  # noqa: E731  wall ms (arrivals are divided by time_scale)
    done = 0

    def pin(r):
        k = pool_key(r.key)
        hits = pool.stats().get("hits", 0)
        try:
            r.event = pool.ensure_resident(k)
        except RuntimeError:
            return False
        r.extra["slot"] = pool.acquire(k)
        r.pinned = True
        r.source = "gpu-hit" if pool.stats().get("hits", 0) > hits else "cpu-hit"
        return True

    while done < n:
        tn = now()
        while nxt < n and reqs[nxt].arrival_ms <= tn:
            r = reqs[nxt]
            nxt += 1
            to_encode.append(r)
            if policy == "P2" and r.is_lora:
                need_slot.append(r)
        need_slot = [r for r in need_slot if not pin(r)]
        if to_encode:
            ts = now()
            conds = runner.encode([r.prompt for r in to_encode])
            for r, c in zip(to_encode, conds):
                r.cond, r.latent = c, runner.init_latent(r.seed)
            sync()
            te = now()
            for r in to_encode:
                r.t_text_start, r.t_text_done = ts, te
            waiting += to_encode
            to_encode = []
        if policy == "P2":
            for r in waiting:
                if r.is_lora and r.pinned and math.isnan(r.t_resident) and (r.event is None or r.event.query()):
                    r.t_resident = now()
        free = args.max_bs - len(running)
        admitted = []
        tn = now()
        if free > 0 and waiting:
            if policy == "P2":
                for r in waiting:
                    if len(admitted) >= free:
                        break
                    if r.t_text_done <= tn and (not r.is_lora or not math.isnan(r.t_resident)):
                        admitted.append(r)
            else:
                ready = [r for r in waiting if r.t_text_done <= tn]
                if ready and not running and ready[0].key != active:
                    ts = now()
                    if active_pinned is not None:
                        pool.release(active_pinned)
                        active_pinned = None
                    head = ready[0]
                    if head.key is not None:
                        k = pool_key(head.key)
                        ev = pool.ensure_resident(k)
                        if ev is not None:
                            ev.synchronize()
                        active_slot = pool.acquire(k)
                        active_pinned = k
                    sync()
                    spent = now() - ts
                    target = args.swap_ms if head.key is not None else args.deactivate_ms
                    if target > spent:
                        time.sleep((target - spent) / 1e3)
                    cost = now() - ts
                    active = head.key
                    for r in ready:
                        if r.key == active:
                            r.adapter_wait_ms, r.source = cost, ("cpu-hit" if r.is_lora else "base")
                for r in ready:
                    if len(admitted) >= free:
                        break
                    if r.key == active:
                        admitted.append(r)
                    else:
                        break      # head-of-line blocking
        if admitted:
            ids = {id(r) for r in admitted}
            waiting = [r for r in waiting if id(r) not in ids]
            ta = now()
            for r in admitted:
                r.t_admit = ta
                if policy == "P2" and r.is_lora:
                    r.adapter_wait_ms = max(0.0, r.t_resident - r.t_text_done)
            running += admitted
        if running:
            if policy == "P2":
                slots = [r.extra["slot"] if r.is_lora else -1 for r in running]
            else:
                slots = [active_slot if active_pinned is not None else -1] * len(running)
            ts = now()
            handle.set_rows(slots, [1.0] * len(running))   # strengths already folded into the composite
            lat = torch.cat([r.latent for r in running])
            idx = torch.tensor([r.step_idx for r in running])
            with torch.inference_mode():
                v = runner.forward(lat, idx, [r.cond for r in running])
                sig = runner.sigmas.to(lat.device)
                dt_ = (sig[idx + 1] - sig[idx]).to(lat.dtype).view(-1, *([1] * (lat.dim() - 1)))
                lat = (lat.float() + dt_.float() * v.float()).to(lat.dtype)
            sync()
            te = now()
            fin = []
            for i, r in enumerate(running):
                r.latent = lat[i:i + 1]
                r.step_idx += 1
                r.step_ms += te - ts
                if r.step_idx >= steps:
                    r.t_last_step = te
                    fin.append(r)
            if fin:
                running = [r for r in running if r.step_idx < steps]
                with torch.inference_mode():
                    imgs = runner.decode([r.latent for r in fin])
                sync()
                tv = now()
                for i, r in enumerate(fin):
                    r.t_vae_done = tv
                    if r.pinned:
                        pool.release(pool_key(r.key))
                    r.latent, r.cond = None, None
                    futures.append(jpeg.submit(_encode_jpeg, r, imgs[i], now))
                    done += 1
            continue
        # idle
        if nxt < n and not waiting and not to_encode:
            gap = (reqs[nxt].arrival_ms - now()) / 1e3
            if gap > 0:
                time.sleep(min(gap, 0.05))
        else:
            time.sleep(0.0005)
    for f in futures:
        f.result()
    jpeg.shutdown()
    if active_pinned is not None:
        pool.release(active_pinned)
    return reqs


def _encode_jpeg(r: SReq, img, now):
    try:
        import torchvision
        data = torchvision.io.encode_jpeg(img, quality=95)
        r.out_bytes = int(data.numel())
    except Exception:  # noqa: BLE001  torchvision missing: raw bytes
        r.out_bytes = int(img.numel())
    r.t_enc_done = now()


def breakdown_rows(reqs, policy, rho, net_gbps=0.0):
    rows = []
    for r in reqs:
        resp = (r.out_bytes / (net_gbps * 1e9) * 1e3) if net_gbps else 0.0
        e2e = r.t_enc_done + resp - r.arrival_ms
        text = r.t_text_done - r.t_text_start
        stall = max(0.0, (r.t_last_step - r.t_admit) - r.step_ms)
        vae = r.t_vae_done - r.t_last_step
        enc = r.t_enc_done - r.t_vae_done
        q = e2e - (r.adapter_wait_ms + text + r.step_ms + stall + vae + enc + resp)
        rows.append(dict(policy=policy, rho=rho, req_id=r.rid, is_lora=int(r.is_lora),
                         n_adapters=len(r.key or ()), adapter_source=r.source if r.is_lora else "base",
                         arrival_ms=r.arrival_ms, queue_wait=q, adapter_wait=r.adapter_wait_ms, text_encode=text,
                         steps=r.step_ms, run_stall=stall, vae_decode=vae, image_encode=enc, response_transfer=resp,
                         e2e=e2e, out_bytes=r.out_bytes))
    assert set(TERMS) <= set(rows[0]) if rows else True
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runner", choices=list(RUNNERS), default="klein")
    ap.add_argument("--policy", default="P2", help="P1, P2 or P1,P2 (run both on the same slice)")
    ap.add_argument("--trace", default="synth", help="synth or a trace CSV")
    ap.add_argument("--rho", type=float, default=0.7)
    ap.add_argument("--capacity-rps", type=float, default=None, help="base capacity; default from --profile via the sim")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--max-bs", type=int, default=8)
    ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--r-max", type=int, default=64)
    ap.add_argument("--set", default="all", choices=["attn", "all"])
    ap.add_argument("--swap-ms", type=float, default=0.0, help="P1 activation cost to emulate (vLLM-Omni measured)")
    ap.add_argument("--deactivate-ms", type=float, default=0.0)
    ap.add_argument("--time-scale", type=float, default=1.0, help=">1 compresses trace time (tests only)")
    ap.add_argument("--net-gbps", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.smoke:
        a.runner = "toy"
        a.minutes, a.steps, a.res, a.max_bs, a.slots = 0.05, 4, 64, 4, 6
        a.capacity_rps = a.capacity_rps or 40.0
        a.time_scale = max(a.time_scale, 1.0)
    a.device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if a.device.startswith("cuda") else torch.float32
    timing.seed_all(a.seed)
    if a.runner == "toy":
        runner = ToyRunner(a.res, a.steps, a.device, dtype)
    else:
        runner = RUNNERS[a.runner](a.res, a.steps, a.device, dtype)
    from bench.models import targets
    from loramux.integrations.diffusers import enable, linear_shapes, make_pool
    model = TARGET_MODEL[a.runner]
    shapes_by_kind = {k: linear_shapes(runner.tr, targets(model, k)) for k in ("attn", "all")}
    union = dict(shapes_by_kind["all"], **shapes_by_kind["attn"])
    pool = make_pool(union, slots=a.slots, r_max=a.r_max, device=a.device, dtype=dtype)
    handle = enable(runner.tr, pool)
    src = AdapterSource(shapes_by_kind, a.r_max, seed=a.seed)
    if a.capacity_rps is None:
        if not a.profile:
            raise SystemExit("need --capacity-rps or --profile to turn rho into an arrival rate")
        from bench.sim import replay_sim as rs
        table = rs.StepTable.from_profile(a.profile, model, a.res, a.set)
        a.capacity_rps = rs.base_capacity_rps(table, rs.SimConfig(steps=a.steps, max_bs=a.max_bs))
    rate = a.rho * a.capacity_rps
    n = max(4, int(rate * a.minutes * 60))
    trace = synth_trace.synth(n, rate, seed=a.seed) if a.trace == "synth" else \
        synth_trace.rescale_arrivals(synth_trace.read_trace(a.trace)[:n], rate)
    tag = a.out or str(timing.results_dir() / (f"serve_loop_{a.runner}" + ("_smoke" if a.smoke else "")))
    synth_trace.write_trace(tag + "_trace.csv", trace, dict(rate=rate, capacity_rps=a.capacity_rps, rho=a.rho))
    rows = []
    for pol in [p for p in a.policy.split(",") if p]:
        reqs = serve(trace, runner, handle, src, pol, a)
        rows += breakdown_rows(reqs, pol, a.rho, a.net_gbps)
        if a.device.startswith("cuda"):
            torch.cuda.synchronize()
    write_csv(tag + "_requests.csv", rows)
    Path(tag + "_requests.env.json").write_text(json.dumps(timing.env_header(dict(
        bench="serve_loop", args=vars(a), rate_rps=rate, multi_truncated=src.truncated)), indent=1, default=str))
    import numpy as np
    for pol in sorted({r["policy"] for r in rows}):
        e = np.array([r["e2e"] for r in rows if r["policy"] == pol])
        print(f"{pol}: n={len(e)} p50={np.percentile(e, 50):.1f} ms p99={np.percentile(e, 99):.1f} ms")
    print(f"wrote {tag}_requests.csv and {tag}_trace.csv")
    return rows


if __name__ == "__main__":
    main()
