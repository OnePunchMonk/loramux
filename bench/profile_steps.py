"""K3a step-time profile: T_base(bs), T_uniform(bs), T_mixed(bs, k) per model and resolution.

One DiT forward over bs rows (CFG doubling is applied by the simulator via
its rows multiplier). Configs per (model, res, bs) are separate
weight-sharing trees timed interleaved. k distinct adapters are spread
round-robin over the bs rows. Output feeds bench/sim/replay_sim.py.

  python -m bench.profile_steps                          # qwen,klein x 512,1024 x bs 1..16, eager
  python -m bench.profile_steps --mode compiled          # one compile per bs and config: slow
  python -m bench.profile_steps --extras                 # also time text encode + VAE decode (pretrained pipeline)
  python -m bench.profile_steps --smoke
"""
from __future__ import annotations

import time

import torch

from bench import timing
from bench.common import base_parser, csv_list, perf_ids, perf_spec, pick_device
from bench.models import MODELS, build_transformer, make_inputs, run, targets
from bench.step_bench import load_perf_adapters, mux_tree, raise_compile_limits
from loramux.integrations.diffusers import linear_shapes, make_pool


def profile_model(model, args, device, dtype):
    mdl, info = build_transformer(model, weights=args.weights, smoke=args.smoke, device=device, dtype=dtype)
    kind = args.set
    shapes = linear_shapes(mdl, targets(model, kind))
    ks = sorted(set(csv_list(args.k, int)))
    n_ad = max(ks)
    ids = perf_ids(kind, n_ad)
    ranks = [args.rank or perf_spec(i)["rank"] for i in ids]
    pool = make_pool(shapes, slots=n_ad, r_max=max(ranks), device=device, dtype=dtype)
    keys, slots, ranks = load_perf_adapters(pool, shapes, ids, rank=args.rank, seed=args.seed)
    rows, raw = [], []
    for res in csv_list(args.res, int):
        for bs in csv_list(args.bs, int):
            inputs = make_inputs(model, mdl, bs, res, device=device, dtype=dtype, smoke=args.smoke)
            trees = {("base", 0): mdl}
            trees[("uniform", 1)], _ = mux_tree(mdl, pool, [slots[0]] * bs, warm_inputs=inputs)
            for k in ks:
                if 2 <= k <= bs:
                    rs = [slots[i % k] for i in range(bs)]
                    trees[("mixed", k)], _ = mux_tree(mdl, pool, rs, warm_inputs=inputs)
            fns = {}
            for (cfg, k), t in trees.items():
                f = torch.compile(t) if args.mode == "compiled" else t
                fns[f"{cfg}:{k}"] = (lambda f=f: run(f, inputs))
            try:
                with torch.inference_mode():
                    samples = timing.bench_interleaved(fns, warmup=args.warmup, iters=args.iters,
                                                       use_cuda=str(device).startswith("cuda"))
            except torch.cuda.OutOfMemoryError as e:
                rows.append(dict(model=model, res=res, bs=bs, config="OOM", note=str(e)[:200]))
                del trees
                torch.cuda.empty_cache()
                continue
            for name, s in samples.items():
                cfg, k = name.split(":")
                st = timing.summarize(s)
                rows.append(dict(model=model, res=res, bs=bs, config=cfg, k=int(k), set=kind, mode=args.mode,
                                 ranks="/".join(map(str, ranks[: max(1, int(k))])), weights=args.weights,
                                 config_source=info["config_source"], **st))
            raw += timing.raw_rows(samples, model=model, res=res, bs=bs)
            print(f"{model} {res} bs={bs}: " + "  ".join(
                f"{n}={timing.summarize(v)['median_ms']:.1f}ms" for n, v in samples.items()))
            del trees
            if args.mode == "compiled":
                torch._dynamo.reset()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return rows, raw


def profile_extras(model, args, device, dtype):
    """Text encode (batch 1) and VAE decode (per batch size) with the pretrained pipeline."""
    import diffusers
    pipe_cls = {"qwen": "QwenImagePipeline", "klein": "Flux2KleinPipeline"}[model]
    pipe = getattr(diffusers, pipe_cls).from_pretrained(MODELS[model]["repo"], torch_dtype=dtype).to(device)
    rows = []
    prompt = "a red fox in the snow, ink wash painting, highly detailed"
    with torch.inference_mode():
        fn = lambda: pipe.encode_prompt(prompt=[prompt], device=device)  # noqa: E731
        s = timing.bench_interleaved({"text_encode": fn}, warmup=args.warmup, iters=args.iters)["text_encode"]
        rows.append(dict(model=model, res="", bs=1, config="text_encode", k=0, mode="eager", **timing.summarize(s)))
        for res in csv_list(args.res, int):
            for bs in csv_list(args.vae_bs, int):
                if model == "klein":
                    lat = torch.randn(bs, pipe.vae.config.latent_channels, res // 8, res // 8, device=device, dtype=dtype)
                    fn = lambda lat=lat: pipe.vae.decode(lat, return_dict=False)[0]  # noqa: E731
                else:
                    lat = torch.randn(bs, pipe.vae.config.z_dim, 1, res // 8, res // 8, device=device, dtype=dtype)
                    fn = lambda lat=lat: pipe.vae.decode(lat, return_dict=False)[0]  # noqa: E731
                s = timing.bench_interleaved({"vae": fn}, warmup=args.warmup, iters=args.iters)["vae"]
                rows.append(dict(model=model, res=res, bs=bs, config="vae_decode", k=0, mode="eager",
                                 **timing.summarize(s)))
                t0 = time.perf_counter()
                img = (torch.rand(bs, 3, res, res, device=device) * 255).to(torch.uint8)
                try:
                    import torchvision
                    for i in range(bs):
                        torchvision.io.encode_jpeg(img[i].cpu(), quality=95)
                    rows.append(dict(model=model, res=res, bs=bs, config="jpeg_encode_cpu", k=0, mode="eager",
                                     median_ms=(time.perf_counter() - t0) * 1e3, n=1))
                except Exception as e:  # noqa: BLE001
                    rows.append(dict(model=model, res=res, bs=bs, config="jpeg_encode_cpu", note=str(e)[:100]))
    del pipe
    return rows


def main(argv=None):
    p = base_parser(__doc__.split("\n")[0])
    p.add_argument("--models", default="qwen,klein")
    p.add_argument("--res", default="512,1024")
    p.add_argument("--bs", default="1,2,4,8,16")
    p.add_argument("--k", default="1,2,4,8", help="distinct adapters for T_mixed (k<=bs)")
    p.add_argument("--set", default="all", choices=["attn", "all"])
    p.add_argument("--rank", type=int, default=None)
    p.add_argument("--mode", default="eager", choices=["eager", "compiled"])
    p.add_argument("--weights", choices=["random", "pretrained"], default="random")
    p.add_argument("--extras", action="store_true", help="time text encoder and VAE (downloads pipelines)")
    p.add_argument("--vae-bs", default="1,4,8")
    args = p.parse_args(argv)
    if args.smoke:
        args.res, args.bs, args.k = "64", "1,2", "1,2"
        args.warmup, args.iters = 1, 2
    device = pick_device(args.device)
    dtype = torch.bfloat16
    timing.seed_all(args.seed)
    raise_compile_limits()
    rows, raw = [], []
    for model in csv_list(args.models):
        r, rr = profile_model(model, args, device, dtype)
        rows += r
        raw += rr
        if args.extras and not args.smoke:
            rows += profile_extras(model, args, device, dtype)
    out = args.out or str(timing.results_dir() / ("k3a_step_profile" + ("_smoke" if args.smoke else "") + ".csv"))
    timing.write_rows(out, rows, timing.env_header(dict(bench="profile_steps", args=vars(args), device=device)))
    timing.write_rows(out.replace(".csv", "_raw.csv"), raw)
    print(f"wrote {out}")
    return rows


if __name__ == "__main__":
    main()
