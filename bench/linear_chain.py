"""K2a linear-chain microbench (same harness as vllm-omni issue 5053).

40 square linears, bf16, rank 64, 8 adapters across rows (one segment per row),
tokens 1024 / 4096 / 16384. All methods share the same weights and adapters
(the loramux pool buffers) and are timed interleaved in one process.

  B0   no LoRA                              B1   merged W + B.A (adapter 0, lower bound)
  B2   vLLM-Omni wrapper apply(), adapter 0 on all tokens (its native single-adapter mode)
  B2g  vLLM-Omni apply() per adapter group on row views of one base GEMM
  B3   loramux torch_ref (per-segment matmul, materialized delta)
  B3b  per-segment torch.bmm (equal segments), materialized delta
  B4   loramux MuxLinear (Triton shrink + expand-add on CUDA)
  B5   vLLM Triton lora_shrink / lora_expand
  B6   SGLang _add_lora_delta_in_gemm per adapter group
  B2old (issue5053 preset only) pre-fix vLLM-Omni pattern: full-width delta + slice assign

Bar (HANDOFF K2a): B4 overhead vs B0 at 4096 tokens <= 1/2 of B2 overhead.
B2 here is the single-adapter wrapper, the cheaper of B2/B2g, so the stricter reference.

  python -m bench.linear_chain                  # full sweep (GPU)
  python -m bench.linear_chain --preset issue5053
  python -m bench.linear_chain --smoke          # tiny, CPU ok
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench import baselines, timing
from bench.common import base_parser, csv_list, pick_device
from loramux import build_meta, lora_batch, patch_model
from loramux.integrations.diffusers import make_pool
from loramux.ops.torch_ref import lora_apply_ref_

F_OVER_BW = 230.0   # HANDOFF 3.6 achievable bf16 FLOP/s / HBM B/s on H100


def roofline_v1(d_in, d_out, f_over_bw=F_OVER_BW):
    return f_over_bw * (2.0 / d_in) + f_over_bw * (1.0 / d_out)


class Chain(nn.Module):
    def __init__(self, ws, bs):
        super().__init__()
        self.layers = nn.ModuleList()
        for w, b in zip(ws, bs):
            lin = nn.Linear(w.shape[1], w.shape[0], bias=True, device=w.device, dtype=w.dtype)
            with torch.no_grad():
                lin.weight.copy_(w)
                lin.bias.copy_(b)
            self.layers.append(lin)

    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x


def build(dim, layers, rank, n_ad, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g, device=device, dtype=torch.float32)  # noqa: E731
    W = [(rn(dim, dim) * dim ** -0.5).to(dtype) for _ in range(layers)]
    bias = [(rn(dim) * 1e-2).to(dtype) for _ in range(layers)]
    keys = [f"layers.{l}" for l in range(layers)]
    pool = make_pool({k: (dim, dim) for k in keys}, slots=n_ad, r_max=rank, device=device, dtype=dtype)
    for s in range(n_ad):
        ad = {k: ((rn(rank, dim) * dim ** -0.5).to(dtype).cpu(), (rn(dim, rank) * 0.1).to(dtype).cpu()) for k in keys}
        pool.register(f"ad{s}", ad)
        ev = pool.ensure_resident(f"ad{s}")
        if ev is not None:
            ev.synchronize()
        pool.acquire(f"ad{s}")
    slots = [pool.slot_of[f"ad{s}"] for s in range(n_ad)]
    return W, bias, keys, pool, slots


def run_tokens(T, args, device, dtype, W, bias, keys, pool, slots, methods):
    n_ad, L, d, R = len(slots), len(W), args.dim, args.rank
    assert T % n_ad == 0, "tokens must divide evenly into adapter rows"
    n = T // n_ad
    segs = [(i * n, n) for i in range(n_ad)]
    g = torch.Generator(device=device).manual_seed(args.seed + T)
    x0 = torch.randn(T, d, generator=g, device=device, dtype=torch.float32).to(dtype)
    Ast = [pool.buffers(k)[0] for k in keys]
    Bst = [pool.buffers(k)[1] for k in keys]
    rank_t = pool.buffers(keys[0])[2]
    s0 = slots[0]
    fns, labels, skipped = {}, {}, {}

    def lin(l, x):
        return F.linear(x, W[l], bias[l])

    def chain(step):
        def f():
            x = x0
            for l in range(L):
                x = step(l, x)
            return x
        return f

    # single-layer step functions, also used for the correctness check
    steps = {}
    steps["B0"] = lin
    labels["B0"] = "native"
    if "B1" in methods:
        Wm = [(W[l].float() + Bst[l][s0, :, :R].float() @ Ast[l][s0, :R].float()).to(dtype) for l in range(L)]
        steps["B1"] = lambda l, x: F.linear(x, Wm[l], bias[l])
        labels["B1"] = "native (adapter 0 merged)"
    if "B2" in methods or "B2g" in methods:
        _, lab = baselines.omni_layer_class()
        if "B2" in methods:
            om = [baselines.make_omni_layer(W[l], bias[l], Ast[l][s0, :R], Bst[l][s0, :, :R]) for l in range(L)]
            steps["B2"] = lambda l, x: om[l].apply(x)
            labels["B2"] = lab
        if "B2g" in methods:
            omg = [baselines.make_omni_layer(W[l], bias[l], Ast[l][s0, :R], Bst[l][s0, :, :R]) for l in range(L)]
            views = [[(Ast[l][s, :R][None, None], Bst[l][s, :, :R][None, None]) for s in slots] for l in range(L)]

            def b2g(l, x):
                y = lin(l, x)
                return baselines.omni_apply_grouped(omg[l], y, x, segs, views[l])
            steps["B2g"] = b2g
            labels["B2g"] = lab + " [per adapter group]"
    if "B2old" in methods:
        def b2old(l, x):
            y = lin(l, x)
            delta = (x @ Ast[l][s0, :R].t()) @ Bst[l][s0, :, :R].t()
            sel = y[:, 0:d]
            sel[:] = sel + delta
            return y
        steps["B2old"] = b2old
        labels["B2old"] = "REIMPLEMENTATION of pre-fix vllm-omni apply (full-width delta + slice assign)"
    if "B3" in methods:
        cpu = lambda v, dt: torch.tensor(v, dtype=dt)  # noqa: E731  host metadata: no syncs in the loop
        m_slot, m_scale = cpu(slots, torch.int32), cpu([1.0] * n_ad, torch.float32)
        m_start, m_len = cpu([a for a, _ in segs], torch.int32), cpu([k for _, k in segs], torch.int32)
        rank_cpu = rank_t.cpu()

        def b3(l, x):
            y = lin(l, x)
            lora_apply_ref_(y, x, Ast[l], Bst[l], rank_cpu, m_slot, m_scale, m_start, m_len)
            return y
        steps["B3"] = b3
        labels["B3"] = "loramux.ops.torch_ref (per-segment matmul)"
    if "B3b" in methods:
        idx = torch.tensor(slots, device=device)
        Ag = [Ast[l].index_select(0, idx)[:, :R].contiguous() for l in range(L)]
        Bg = [Bst[l].index_select(0, idx)[:, :, :R].contiguous() for l in range(L)]

        def b3b(l, x):
            y = lin(l, x)
            z = torch.bmm(x.view(n_ad, n, d), Ag[l].transpose(1, 2))
            y.view(n_ad, n, d).add_(torch.bmm(z, Bg[l].transpose(1, 2)))
            return y
        steps["B3b"] = b3b
        labels["B3b"] = "torch.bmm per segment (equal lengths), materialized delta"
    meta = None
    if "B4" in methods:
        chain_mod = Chain(W, bias)
        patch_model(chain_mod, [r"^layers\.\d+$"], pool)
        meta = build_meta(slots, [1.0] * n_ad, n, device=device)
        steps["B4"] = lambda l, x: chain_mod.layers[l](x)
        labels["B4"] = "loramux MuxLinear (custom op " + ("triton" if str(device).startswith("cuda") else "torch_ref cpu") + ")"
    if "B5" in methods:
        try:
            shrink, expand, KMeta, lab = baselines.vllm_lora_ops()
            km = KMeta.make(max_loras=n_ad, max_num_tokens=T, device=device)
            mapping = torch.tensor([s for s in slots for _ in range(n)], dtype=torch.int32, device=device)
            km.prepare_tensors(mapping)
            margs = baselines.vllm_meta_args(km, T)
            z = torch.zeros(1, T, R, dtype=torch.float32, device=device)

            def b5(l, x):
                y = lin(l, x)
                shrink(x, [Ast[l]], z, *margs, 1.0)
                expand(z, [Bst[l]], y, *margs, offset_start=0, add_inputs=True)
                return y
            steps["B5"] = b5
            labels["B5"] = lab
        except Exception as e:  # noqa: BLE001
            skipped["B5"] = f"{type(e).__name__}: {e}"[:300]
    if "B6" in methods:
        fn, lab = baselines.sglang_in_gemm()
        views6 = [[(Ast[l][s, :R], Bst[l][s, :, :R]) for s in slots] for l in range(L)]

        def b6(l, x):
            y = lin(l, x)
            for (a, k), (A, B) in zip(segs, views6[l]):
                fn(y[a:a + k], x[a:a + k], A, B, 1.0)
            return y
        steps["B6"] = b6
        labels["B6"] = lab + " [per adapter group]"

    # correctness of one layer vs an fp32 reference of the same semantics
    errs = {}
    with torch.inference_mode():
        y0 = lin(0, x0).float()
        ref_mixed = torch.zeros(T, d, dtype=torch.float32, device=device)
        for (a, k), s in zip(segs, slots):
            ref_mixed[a:a + k] = (x0[a:a + k].float() @ Ast[0][s, :R].float().t()) @ Bst[0][s, :, :R].float().t()
        ref_single = (x0.float() @ Ast[0][s0, :R].float().t()) @ Bst[0][s0, :, :R].float().t()
        for name, st in steps.items():
            if name == "B0":
                continue
            ctx = lora_batch(meta) if name == "B4" else _null()
            with ctx:
                y = st(0, x0).float()
            ref = ref_single if name in ("B1", "B2", "B2old") or n_ad == 1 else ref_mixed
            errs[name] = float(((y - y0) - ref).norm() / ref.norm().clamp_min(1e-12))

    for name in methods:
        if name in steps:
            fns[name] = chain(steps[name])
    if "B4" in fns:
        inner = fns["B4"]

        def b4_chain():
            with lora_batch(meta):
                return inner()
        fns["B4"] = b4_chain
    with torch.inference_mode():
        samples = timing.bench_interleaved(fns, warmup=args.warmup, iters=args.iters,
                                           use_cuda=str(device).startswith("cuda"))
    return samples, labels, errs, skipped


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def main(argv=None):
    p = base_parser(__doc__.split("\n")[0])
    p.add_argument("--preset", choices=["k2a", "issue5053"], default="k2a")
    p.add_argument("--dim", type=int, default=None, help="d_model (default 3072: Qwen-Image and Klein 4B)")
    p.add_argument("--layers", type=int, default=40)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--adapters", type=int, default=None)
    p.add_argument("--tokens", default="1024,4096,16384")
    p.add_argument("--methods", default=None)
    args = p.parse_args(argv)
    if args.preset == "issue5053":
        args.dim = args.dim or 3584
        args.adapters = args.adapters or 1
        args.methods = args.methods or "B0,B1,B2,B2old"
    args.dim = args.dim or 3072
    args.adapters = args.adapters or 8
    args.methods = args.methods or "B0,B1,B2,B2g,B3,B3b,B4,B5,B6"
    if args.smoke:
        args.dim, args.layers, args.tokens = 64, 4, "64,128"
        args.warmup, args.iters = 1, 2
    device = pick_device(args.device)
    dtype = torch.bfloat16
    timing.seed_all(args.seed)
    methods = csv_list(args.methods)
    if "B0" not in methods:
        methods = ["B0"] + methods
    W, bias, keys, pool, slots = build(args.dim, args.layers, args.rank, args.adapters, device, dtype, args.seed)
    rows, raw = [], []
    for T in csv_list(args.tokens, int):
        samples, labels, errs, skipped = run_tokens(T, args, device, dtype, W, bias, keys, pool, slots, methods)
        base = timing.summarize(samples["B0"])
        for name in methods:
            if name in skipped:
                rows.append(dict(preset=args.preset, method=name, tokens=T, impl="SKIPPED", note=skipped[name]))
                continue
            if name not in samples:
                continue
            s = timing.summarize(samples[name])
            rows.append(dict(preset=args.preset, method=name, tokens=T, dim=args.dim, layers=args.layers,
                             rank=args.rank, adapters=args.adapters, impl=labels.get(name, ""), **s,
                             overhead_vs_B0=s["median_ms"] / base["median_ms"] - 1.0,
                             overhead_p90_vs_B0=s["p90_ms"] / base["p90_ms"] - 1.0,
                             delta_rel_err_fp32=errs.get(name, ""),
                             roofline_v1_pred=roofline_v1(args.dim, args.dim) if name == "B4" else ""))
        raw += timing.raw_rows(samples, tokens=T, preset=args.preset)
    out = args.out or str(timing.results_dir() / ("k2a_linear_chain" + ("_issue5053" if args.preset == "issue5053" else "")
                                                   + ("_smoke" if args.smoke else "") + ".csv"))
    hdr = timing.env_header(dict(bench="linear_chain", args=vars(args), device=device))
    timing.write_rows(out, rows, hdr)
    timing.write_rows(out.replace(".csv", "_raw.csv"), raw)
    _report(rows, args)
    print(f"wrote {out}")
    return rows


def _report(rows, args):
    by = {(r["method"], r["tokens"]): r for r in rows if "overhead_vs_B0" in r}
    for r in rows:
        if "overhead_vs_B0" in r:
            print(f"T={r['tokens']:>6} {r['method']:<6} median {r['median_ms']:.3f} ms  p90 {r['p90_ms']:.3f}  "
                  f"overhead {100 * r['overhead_vs_B0']:+.1f}%  err {r['delta_rel_err_fp32']}  [{r['impl'][:60]}]")
        else:
            print(f"T={r['tokens']:>6} {r['method']:<6} SKIPPED: {r.get('note', '')[:120]}")
    T = 4096 if not args.smoke else int(csv_list(args.tokens, int)[-1])
    b4, b2 = by.get(("B4", T)), by.get(("B2", T))
    if b4 and b2:
        ok = b4["overhead_vs_B0"] <= 0.5 * b2["overhead_vs_B0"]
        print(f"K2a bar at T={T}: B4 {100 * b4['overhead_vs_B0']:.1f}% vs 1/2 of B2 {50 * b2['overhead_vs_B0']:.1f}% "
              f"-> {'PASS' if ok else 'FAIL'}" + ("  (smoke shapes: not a verdict)" if args.smoke else ""))
        for other in ("B2g", "B6", "B5"):
            o = by.get((other, T))
            if o:
                print(f"  B4 vs {other}: {100 * b4['overhead_vs_B0']:.1f}% vs {100 * o['overhead_vs_B0']:.1f}%")
        print(f"  roofline v1 predicted {100 * roofline_v1(args.dim, args.dim):.1f}% per linear")


if __name__ == "__main__":
    main()
