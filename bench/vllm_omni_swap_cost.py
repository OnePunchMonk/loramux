"""K3a: real vLLM-Omni adapter switch cost and per-step LoRA overhead (feeds P1 in the simulator).

Runs the vLLM-Omni offline engine (Omni) on one model with synthetic PEFT
adapters written to disk, and times whole generate() calls (wall clock: the
engine runs its worker in another process, so CUDA events are not reachable).
Sequences, each at two step counts so per-step cost separates from fixed cost:

  base      no LoRA every request
  same      adapter A every request (no switch)
  alt       A, B, A, B ... (a full re-bind of slot 0 on every request)
  base_alt  base, A, base, A ... (suspend / re-arm path)
  cold      a new adapter every request with max_cpu_loras=1 (disk load + bind)

Derived (kind=derived rows, read by replay_sim --swap-csv):
  switch_ms = median(alt) - median(same)              at the low step count
  deactivate_ms = median(base_alt) - (median(base) + median(same)) / 2
  cold_extra_ms = median(cold) - median(alt)
  per_step_lora_overhead_frac = per-step(same) / per-step(base) - 1

Adapter module names follow diffusers (transformer_blocks.N.attn.to_q ...).
vLLM-Omni now raises on modules that do not bind, so a wrong name fails loud.

  python -m bench.vllm_omni_swap_cost --model Qwen/Qwen-Image
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import torch

from bench import timing
from bench.common import base_parser, csv_list

DEFAULT_TARGETS = "to_q,to_k,to_v,add_q_proj,add_k_proj,add_v_proj"


def write_peft_adapter(d: Path, shapes: dict, rank: int, seed: int, alpha=None):
    from safetensors.torch import save_file
    d.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for k, (di, do) in shapes.items():
        sd[f"base_model.model.{k}.lora_A.weight"] = (torch.randn(rank, di, generator=g) * di ** -0.5).to(torch.bfloat16)
        sd[f"base_model.model.{k}.lora_B.weight"] = (torch.randn(do, rank, generator=g) * 0.1).to(torch.bfloat16)
    save_file(sd, str(d / "adapter_model.safetensors"))
    mods = sorted({k.rsplit(".", 1)[-1] for k in shapes})
    (d / "adapter_config.json").write_text(json.dumps(dict(
        peft_type="LORA", r=rank, lora_alpha=alpha or rank, target_modules=mods, lora_dropout=0.0, bias="none",
        base_model_name_or_path=None, task_type=None)))
    return d


def _imports():
    from vllm_omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    try:
        from vllm_omni.lora.request import LoRARequest
    except ImportError:
        from vllm.lora.request import LoRARequest
    return Omni, OmniDiffusionSamplingParams, LoRARequest


def _params(cls, **kw):
    import dataclasses
    names = {f.name for f in dataclasses.fields(cls)} if dataclasses.is_dataclass(cls) else set(kw)
    return cls(**{k: v for k, v in kw.items() if k in names})


def make_engine(model, max_cpu_loras, enforce_eager):
    Omni, _, _ = _imports()
    kw = dict(model=model, lora_backend="peft", max_cpu_loras=max_cpu_loras)
    if enforce_eager is not None:
        kw["enforce_eager"] = enforce_eager
    try:
        return Omni(**kw)
    except TypeError:
        kw.pop("max_cpu_loras")
        return Omni(**kw)


def timed_generate(omni, prompt, params):
    t0 = time.perf_counter()
    try:
        omni.generate(prompt, sampling_params_list=[params])
    except TypeError:
        omni.generate(prompt, params)
    return (time.perf_counter() - t0) * 1e3


def run_sequence(omni, seq, steps, res, reqs, P, prompt):
    out = []
    for name in seq:
        kw = dict(height=res, width=res, num_inference_steps=steps, seed=0)
        if name is not None:
            kw.update(lora_request=reqs[name], lora_scale=1.0)
        out.append(timed_generate(omni, prompt, _params(P, **kw)))
    return out


def main(argv=None):
    p = base_parser(__doc__.split("\n")[0])
    p.add_argument("--model", default="Qwen/Qwen-Image")
    p.add_argument("--keymap", default="qwen")
    p.add_argument("--targets", default=DEFAULT_TARGETS)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--steps", default="2,6")
    p.add_argument("--reps", type=int, default=8, help="requests per sequence (after one warm request)")
    p.add_argument("--enforce-eager", default=None, choices=[None, "true", "false"])
    p.add_argument("--workdir", default="/tmp/loramux_peft")
    args = p.parse_args(argv)
    if args.smoke:
        args.reps, args.steps = 2, "1,2"
    from loramux.formats.keymaps import get
    km = get(args.keymap)
    tg = csv_list(args.targets)
    shapes = {k: v for k, v in km.linear_shapes().items() if k.rsplit(".", 1)[-1] in tg and "transformer_blocks" in k}
    if not shapes:
        raise SystemExit(f"no {args.keymap} linears match targets {tg}")
    _, P, LoRARequest = _imports()
    wd = Path(args.workdir)
    names = ["A", "B"] + [f"C{i}" for i in range(args.reps + 1)]
    reqs = {}
    for i, n in enumerate(names):
        d = write_peft_adapter(wd / n, shapes, args.rank, seed=i)
        reqs[n] = LoRARequest(lora_name=n, lora_int_id=i + 1, lora_path=str(d))
    prompt = "a red fox in the snow, ink wash painting"
    rows = []
    ee = None if args.enforce_eager is None else args.enforce_eager == "true"
    summary = {}
    for cache in (2, 1):
        omni = make_engine(args.model, cache, ee)
        for steps in csv_list(args.steps, int):
            r = args.reps
            seqs = {"base": [None] * (r + 1), "same": ["A"] * (r + 1), "alt": (["A", "B"] * r)[: r + 1],
                    "base_alt": ([None, "A"] * r)[: r + 1]} if cache == 2 else \
                {"cold": [f"C{i}" for i in range(r + 1)]}
            for sname, seq in seqs.items():
                ms = run_sequence(omni, seq, steps, args.res, reqs, P, prompt)[1:]   # drop the first (warm) request
                summary[(sname, steps)] = statistics.median(ms)
                rows.append(dict(kind="raw", name=sname, steps=steps, res=args.res, max_cpu_loras=cache,
                                 median_ms=statistics.median(ms), p90_ms=timing.percentile(ms, 90), n=len(ms),
                                 samples=json.dumps([round(x, 2) for x in ms])))
                print(f"cache={cache} steps={steps} {sname:<9} median {statistics.median(ms):.1f} ms")
        del omni
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    s_lo, s_hi = sorted(csv_list(args.steps, int))[:2]
    g = lambda n, s: summary.get((n, s), float("nan"))  # noqa: E731
    der = {
        "switch_ms": g("alt", s_lo) - g("same", s_lo),
        "deactivate_ms": g("base_alt", s_lo) - (g("base", s_lo) + g("same", s_lo)) / 2,
        "cold_extra_ms": g("cold", s_lo) - g("alt", s_lo),
        "per_step_base_ms": (g("base", s_hi) - g("base", s_lo)) / (s_hi - s_lo),
        "per_step_lora_ms": (g("same", s_hi) - g("same", s_lo)) / (s_hi - s_lo),
    }
    der["per_step_lora_overhead_frac"] = der["per_step_lora_ms"] / der["per_step_base_ms"] - 1
    for k, v in der.items():
        rows.append(dict(kind="derived", name=k, value_ms=v, steps=f"{s_lo}/{s_hi}", res=args.res,
                         note="fraction, not ms" if k.endswith("_frac") else ""))
    out = args.out or str(timing.results_dir() / ("vllm_omni_swap_cost" + ("_smoke" if args.smoke else "") + ".csv"))
    timing.write_rows(out, rows, timing.env_header(dict(bench="vllm_omni_swap_cost", args=vars(args),
                                                        n_target_modules=len(shapes))))
    print(json.dumps(der, indent=1))
    print(f"wrote {out}")
    return rows


if __name__ == "__main__":
    main()
