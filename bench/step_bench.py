"""K2b end-to-end denoise step: one DiT forward over bs rows, base vs mixed adapters.

Default: Qwen-Image and FLUX.2 Klein 4B, 1024^2, bs 8 rows with 8 distinct
adapters, attention-only and all-linear sets, eager and compiled. Each config
is its own module tree sharing the same weights (base tree unpatched), all
timed interleaved. Random weights from the real config unless --weights
pretrained (timing does not depend on values).

  methods: base     unpatched diffusers transformer
           mixed    loramux, bs rows with bs distinct adapters
           uniform  loramux, one adapter on all rows
           b2       vLLM-Omni wrapper apply() on every targeted linear (single adapter, as vLLM-Omni runs it)

Bars (compiled, mixed vs base): attention-only <= 5%, all-linear <= 12%.

  python -m bench.step_bench
  python -m bench.step_bench --preset sd35      # K2b-small: SD3.5-Medium, rank 32, compiled, b2 vs mixed
  python -m bench.step_bench --smoke            # tiny configs, CPU ok
"""
from __future__ import annotations

import time

import torch
import torch.nn as nn

from bench import baselines, timing
from bench.common import base_parser, csv_list, perf_ids, perf_spec, pick_device, share_copy, synth_adapter
from bench.models import build_transformer, make_inputs, run, targets
from loramux.integrations.diffusers import enable, linear_shapes, make_pool

BARS = {"attn": 0.05, "all": 0.12}


def load_perf_adapters(pool, shapes, ids, rank=None, seed=0, prefix="perf"):
    """Register + make resident + pin perf adapters. Returns (keys, slots, ranks)."""
    keys, slots, ranks = [], [], []
    for i in ids:
        r = rank or perf_spec(i)["rank"]
        k = f"{prefix}{i}_r{r}"
        pool.register(k, synth_adapter(shapes, r, seed=seed * 1000 + i))
        ev = pool.ensure_resident(k)
        if ev is not None:
            ev.synchronize()
        slots.append(pool.acquire(k))
        keys.append(k)
        ranks.append(r)
    return keys, slots, ranks


def mux_tree(mdl, pool, slots, scales=None, warm_inputs=None):
    """Weight-sharing copy of mdl with loramux linears, rows set, metadata built by one eager call."""
    t = share_copy(mdl)
    h = enable(t, pool)
    h.set_rows(slots, scales)
    if warm_inputs is not None:
        with torch.inference_mode():
            run(t, warm_inputs)
    return t, h


def omni_tree(mdl, pattern_shapes, A_of, B_of):
    """Weight-sharing copy with targeted nn.Linear replaced by the vLLM-Omni wrapper (one adapter)."""
    t = share_copy(mdl)
    for name in pattern_shapes:
        lin = t.get_submodule(name)
        assert isinstance(lin, nn.Linear)
        parent, _, child = name.rpartition(".")
        setattr(t.get_submodule(parent) if parent else t, child, baselines.OmniLinear(lin, A_of(name), B_of(name)))
    return t


def raise_compile_limits(n=256):
    """Several weight-sharing trees of one class compile side by side; keep dynamo from giving up."""
    for attr in ("cache_size_limit", "recompile_limit", "accumulated_cache_size_limit", "accumulated_recompile_limit"):
        if hasattr(torch._dynamo.config, attr):
            setattr(torch._dynamo.config, attr, max(n, getattr(torch._dynamo.config, attr)))


def graph_breaks(mod, inputs):
    try:
        with torch.inference_mode():
            ex = torch._dynamo.explain(mod)(**inputs)
        return ex.graph_break_count, ex.graph_count
    except Exception as e:  # noqa: BLE001
        return f"explain failed: {type(e).__name__}: {str(e)[:120]}", ""
    finally:
        torch._dynamo.reset()


def bench_model(model, args, device, dtype):
    mdl, info = build_transformer(model, weights=args.weights, smoke=args.smoke, device=device, dtype=dtype)
    inputs = make_inputs(model, mdl, args.bs, args.res, device=device, dtype=dtype, smoke=args.smoke)
    rows, raw = [], []
    for kind in csv_list(args.sets):
        shapes = linear_shapes(mdl, targets(model, kind))
        ids = perf_ids(kind, args.adapters)
        ranks = [args.rank or perf_spec(i)["rank"] for i in ids]
        pool = make_pool(shapes, slots=args.adapters, r_max=max(ranks), device=device, dtype=dtype)
        keys, slots, ranks = load_perf_adapters(pool, shapes, ids, rank=args.rank, seed=args.seed)
        mixed_slots = [slots[i % len(slots)] for i in range(args.bs)]
        trees = {"base": mdl}
        methods = csv_list(args.methods)
        if "mixed" in methods:
            trees["mixed"], _ = mux_tree(mdl, pool, mixed_slots, warm_inputs=inputs)
        if "uniform" in methods:
            trees["uniform"], _ = mux_tree(mdl, pool, [slots[0]] * args.bs, warm_inputs=inputs)
        b2_label = ""
        if "b2" in methods:
            # same tensors as perf adapter ids[0] (deterministic seed), alpha/r already folded
            ad0 = synth_adapter(shapes, ranks[0], seed=args.seed * 1000 + ids[0])
            trees["b2"] = omni_tree(mdl, shapes, lambda n: ad0[n][0].to(device), lambda n: ad0[n][1].to(device))
            b2_label = baselines.omni_layer_class()[1]
        for mode in csv_list(args.modes):
            fns, extra = {}, {}
            gbs = {}
            if mode == "compiled" and args.graph_breaks:
                gbs = {name: graph_breaks(t, inputs) for name, t in trees.items()}   # before compiling: explain resets dynamo
            for name, t in trees.items():
                if mode == "compiled":
                    gb = gbs.get(name, ("", ""))
                    c = torch.compile(t)
                    t0 = time.perf_counter()
                    with torch.inference_mode():
                        run(c, inputs)
                    timing.sync()
                    extra[name] = dict(compile_s=time.perf_counter() - t0, graph_breaks=gb[0], graphs=gb[1])
                    fns[name] = (lambda c=c: run(c, inputs))
                else:
                    extra[name] = {}
                    fns[name] = (lambda t=t: run(t, inputs))
            with torch.inference_mode():
                samples = timing.bench_interleaved(fns, warmup=args.warmup, iters=args.iters,
                                                   use_cuda=str(device).startswith("cuda"))
            base = timing.summarize(samples["base"])
            for name, s in samples.items():
                st = timing.summarize(s)
                ov = st["median_ms"] / base["median_ms"] - 1.0
                bar = BARS.get(kind) if (name == "mixed" and mode == "compiled") else None
                rows.append(dict(model=model, set=kind, mode=mode, method=name, bs=args.bs, res=args.res,
                                 adapters=args.adapters, ranks="/".join(map(str, ranks)), n_layers=len(shapes),
                                 weights=args.weights, config_source=info["config_source"], **st,
                                 overhead_vs_base=ov, bar=bar if bar is not None else "",
                                 passed=(ov <= bar) if bar is not None else "",
                                 impl=b2_label if name == "b2" else ("loramux" if name in ("mixed", "uniform") else "diffusers"),
                                 **extra.get(name, {})))
            raw += timing.raw_rows(samples, model=model, set=kind, mode=mode)
            if mode == "compiled":
                torch._dynamo.reset()
        del trees, pool
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows, raw


def main(argv=None):
    p = base_parser(__doc__.split("\n")[0])
    p.add_argument("--preset", choices=["k2b", "sd35"], default="k2b")
    p.add_argument("--models", default=None)
    p.add_argument("--res", type=int, default=1024)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--adapters", type=int, default=8)
    p.add_argument("--sets", default=None)
    p.add_argument("--modes", default="eager,compiled")
    p.add_argument("--methods", default=None)
    p.add_argument("--rank", type=int, default=None, help="fixed rank (default: perf-set ranks 8/16/32/64)")
    p.add_argument("--weights", choices=["random", "pretrained"], default="random")
    p.add_argument("--no-graph-breaks", dest="graph_breaks", action="store_false")
    args = p.parse_args(argv)
    if args.preset == "sd35":
        args.models = args.models or "sd35"
        args.rank = args.rank or 32
        args.sets = args.sets or "attn"
        args.methods = args.methods or "base,mixed,uniform,b2"
    args.models = args.models or "qwen,klein"
    args.sets = args.sets or "attn,all"
    args.methods = args.methods or "base,mixed,uniform"
    if args.smoke:
        args.res, args.bs, args.adapters = 64, 2, 2
        args.warmup, args.iters = 1, 2
    device = pick_device(args.device)
    dtype = torch.bfloat16
    timing.seed_all(args.seed)
    raise_compile_limits()
    rows, raw = [], []
    for model in csv_list(args.models):
        r, rr = bench_model(model, args, device, dtype)
        rows += r
        raw += rr
    name = "k2b_step" + ("_sd35" if args.preset == "sd35" else "") + ("_smoke" if args.smoke else "")
    out = args.out or str(timing.results_dir() / f"{name}.csv")
    timing.write_rows(out, rows, timing.env_header(dict(bench="step_bench", args=vars(args), device=device)))
    timing.write_rows(out.replace(".csv", "_raw.csv"), raw)
    for r in rows:
        flag = "" if r["passed"] == "" else (" PASS" if r["passed"] else " FAIL")
        print(f"{r['model']:<6} {r['set']:<4} {r['mode']:<8} {r['method']:<8} median {r['median_ms']:.2f} ms "
              f"p90 {r['p90_ms']:.2f}  overhead {100 * r['overhead_vs_base']:+.1f}%{flag}"
              f"  breaks={r.get('graph_breaks', '')}")
    print(f"wrote {out}")
    return rows


if __name__ == "__main__":
    main()
