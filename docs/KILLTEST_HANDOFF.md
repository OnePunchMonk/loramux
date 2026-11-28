# Staged validation and decision flow

Run from PR #3 (`l0/plumbing`). Use Modal for pytest and benchmarks, not a laptop.
Use a fresh result directory per source commit, model and configuration. Preserve failed
runs rather than overwriting them. Fetch artifacts after every stage and update `SPEND.md`
with actual spend before launching the next GPU stage. Check current platform prices;
stage duration estimates are planning inputs, not enforced runtime budgets.

## Current evidence

GPU correctness, real model performance and real vLLM-Omni serving remain unverified.
The CPU regression attempt on 2026-11-28 was rejected before execution because the
Modal workspace exceeded its spend limit. Local Python compilation and whitespace
checks passed. Added regression tests have not yet executed remotely.

A simulation GO only justifies trying integration. It does not establish production gains.
The evaluator requires CUDA timings and a measured upstream cached-adapter switch cost
matching the simulation header. Missing evidence stays INCOMPLETE. CPU fallback payloads
can provide byte counts, but cannot decide GPU load latency/bandwidth bars. Synthetic
trace runs are exploratory even when every numerical bar passes.

## 1. CPU preflight

```bash
modal run modal_app.py::cpu_tests
```

Stop on failure. This covers formats, metadata, failed-run cleanup, evaluator provenance,
profiler input lifetimes and remote runner failure handling. Interpreter tests exercise
fp32 kernels on CPU; they do not establish compiled bf16 CUDA correctness.

## 2. Small GPU correctness smoke

Once the CPU suite passes and the GPU estimate is logged:

```bash
modal run modal_app.py::gpu_tests
modal run modal_app.py::bench_gpu --script bench.killtest \
  --args "run --results /results/decision/smoke --only k1a,k2a" --est-minutes 10
```

GPU tests cover the pool, bf16 kernels, scale/segment handling and compile paths. Keep
fused kernels and CUDA graphs optional; investigate ordinary unfused correctness first.
The runner stops on the first failed stage and writes each completed stage's run log.
Remote benchmark wrappers preserve partial result files in `finally` and propagate failures.
Hard termination can still interrupt persistence; prefer outputs directly under `/results`.

## 3. One-model batching feasibility

Choose a real base model that fits the GPU and two or more compatible plain LoRAs.
Download weights/adapters on CPU first (`prefetch`); dry-run format/key matching with
`check_adapters`. Do not treat unsupported formats as numerical failures.

Start with one resolution, rank 16, attention adapters and batch sizes 1, 2, 4:

```bash
modal run modal_app.py::bench_gpu --script bench.profile_steps \
  --args "--kind qwen_image --model-id Qwen/Qwen-Image --resolutions 512 --batch-sizes 1,2,4 --k-values 2,4 --adapter-sets attn --modes eager --out /results/decision/profile_small.csv" \
  --est-minutes 15
```

Compare base, same-adapter unmerged and mixed-adapter throughput (`bs / median_ms`),
per-request step latency, and peak allocated GPU memory. Inputs are allocated one batch
size at a time. Profile rows include compile scope, first-call time and patch coverage.
The linear-chain B1 merged baseline is a useful lower bound; the real engine baseline
in stage 5 must independently establish merged/keyed performance for this model.
If batching offers little headroom, stop expanding the implementation. An OOM describes
that configuration, not the validity of the idea. The fixed K2b acceptance workload is
still bs=8, k=8, 1024 squared; a smaller smoke run cannot substitute for it.

## 4. Real-adapter correctness

Run K1b/K1c with at least four real adapters across two supported formats, identical
seeds and sampling settings. Compare mixed output against separate requests and the
Diffusers reference. Check alpha/r, strength, partial target coverage, CFG layouts,
base-only rows and multiple outputs per request. First correct mapping or scale bugs;
a correctness failure is not evidence that mixed batching has no system value.

```bash
modal run modal_app.py::bench_gpu --script bench.killtest \
  --args "run --results /results/decision/full --only k1bc --adapter /hf/<a>.safetensors --adapter /hf/<b>.safetensors --adapter /hf/<c>.safetensors --adapter /hf/<d>.safetensors" \
  --est-minutes 20
```

## 5. Actual upstream baseline and serving comparison

`upstream_swap` uses a separate image pinned to vllm-omni 0.32.0, allowing its resolver
to select compatible vLLM/PyTorch dependencies. Its build and runtime are unverified.

```bash
modal run modal_app.py::upstream_swap \
  --args "--model Qwen/Qwen-Image --adapter /hf/<a>.safetensors --adapter /hf/<b>.safetensors --out /results/decision/full/swap.csv" \
  --est-minutes 15
```

This measures cached switching, not concurrent serving. Warm all adapter paths, repeat
measurements and inspect noise; negative median differences are clamped to zero when
used as simulator penalties. Do not infer a precise activation cost from a noisy delta.

Then validate the actual mixed integration in that pinned engine. Compare adapter-keyed
and mixed serving at identical memory limits, maximum batch sizes, compile/cache settings,
model revision, prompts, steps and adapter residency. Exercise low concurrency, a dominant
hot adapter, diverse adapters, mixed base/LoRA requests, cancellations and load pressure.
Report completed images/s, p50/p95/p99 E2E latency, queue/adapter waits, failures and peak
memory under the same offered load. No automated end-to-end engine comparison currently
exists here; this stage remains required before claiming a serving improvement.

## 6. Expand only after a useful result

Run the original K2b/profile workloads in separate launches, then replay them on CPU.
Run both measured-switch-cost and zero-switch-cost sensitivity simulations. Store zero-cost
results in a separate sensitivity directory so they cannot be mistaken for primary results.
For example (set `MEASURED_MS` from `swap.csv`, and use the selected profile's resolution,
mode and target set):

```bash
modal run modal_app.py::bench_cpu --script bench.sim.replay_sim \
  --args "--profile /results/decision/profile_small.csv --resolution 512 --targets attn --mode eager --max-bs 4 --swap-ms 0 --out /results/decision/sensitivity/zero"
```

The synthetic trace is a workload hypothesis. Preserve real traffic's base-model and
shape compatibility, temporal locality and adapter skew when validating workload fit.
Only then expand resolution, batch size, adapter targets, fused kernels and CUDA graphs.
Do not change the pre-registered numeric bars after seeing results.

Fetch results with `modal volume get loramux-results <remote-path> <local-path>`.
