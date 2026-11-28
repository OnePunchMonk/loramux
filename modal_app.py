"""Run tests and benchmarks on Modal. Never run pytest locally.

  modal run modal_app.py::cpu_tests
  modal run modal_app.py::gpu_tests      # 1x H100, costs money: log in SPEND.md first
  modal run modal_app.py::bench_cpu --script bench.plots --args "overhead /results/k2a.csv /results/k2a"
  modal run modal_app.py::bench_gpu --script bench.linear_chain --args "--out /results/k2a.csv" --est-minutes 10
  modal run modal_app.py::prefetch --repos "Qwen/Qwen-Image,<adapter repo>"   # weights/adapters -> volume loramux-hf

Outputs: bench scripts should write under `/results` (a persistent Modal Volume). Anything a script writes
under the repo's relative `results/` directory is also copied into the volume after the run. Fetch with:

  modal volume get loramux-results <remote-path> ./results
"""
import os
import subprocess

import modal

_SOURCE_COMMIT = os.environ.get("LORAMUX_COMMIT") or subprocess.check_output(
    ["git", "rev-parse", "HEAD"], text=True).strip()

app = modal.App("loramux")
results_vol = modal.Volume.from_name("loramux-results", create_if_missing=True)
RESULTS = "/results"
# Model weights and adapters live in their own volume so they download once (`prefetch`), not once per GPU stage.
hf_vol = modal.Volume.from_name("loramux-hf", create_if_missing=True)
HF = "/hf"

# One dependency list for every image, so test collection never fails on a missing import
# (tests import matplotlib, pandas, scipy and diffusers at module level).
_PY_DEPS = [
    "torch==2.8.0", "numpy<2", "safetensors", "pytest",
    "pandas", "matplotlib", "scipy",
    "diffusers==0.43.0", "transformers==5.23.0", "accelerate==1.16.0", "peft==0.22.0",
]
_src = lambda img: img.env({"PYTHONPATH": "/work", "LORAMUX_COMMIT": _SOURCE_COMMIT}).add_local_dir(
    ".", "/work", ignore=["results", ".git", "docs", "**/__pycache__"])
_cpu = modal.Image.debian_slim(python_version="3.11").pip_install(*_PY_DEPS)
_gpu = _cpu.pip_install("triton", "torchvision==0.23.0", "lpips")   # lpips: K1c's perceptual metric
_hf_env = {"HF_HOME": HF}
base = _src(_cpu.env(_hf_env))
gpu_img = _src(_gpu.env(_hf_env))
_upstream = modal.Image.debian_slim(python_version="3.11").pip_install(
    "vllm-omni==0.32.0", "pytest", "pandas", "matplotlib", "scipy", "safetensors")
upstream_img = _src(_upstream.env(_hf_env))
# Modal H100 SXM5 list rate, $0.001097/s (~$3.95/h), checked 2026-11-20 against third-party price trackers.
# GPU only: CPU and memory are billed on top. Re-check Modal's pricing page before a large run.
H100_USD_PER_HOUR = 3.95


def _require_cuda() -> None:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("GPU validation requires CUDA; CPU fallback is not evidence")
    if os.environ.get("TRITON_INTERPRET", "0") not in ("", "0"):
        raise RuntimeError("GPU validation must run compiled kernels, not the Triton interpreter")


def _run(cmd: list[str]) -> int:
    import subprocess
    subprocess.run(cmd, check=True, cwd="/work")
    return 0


def _persist_results() -> list[str]:
    """Copy files written under /work/results into the volume, then commit it. Returns copied paths."""
    import os
    import shutil
    copied = []
    src = "/work/results"
    if os.path.isdir(src):
        for root, _, files in os.walk(src):
            for f in files:
                rel = os.path.relpath(os.path.join(root, f), src)
                dst = os.path.join(RESULTS, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(os.path.join(root, f), dst)
                copied.append(rel)
    results_vol.commit()
    return copied


@app.function(image=base, timeout=900, cpu=2)
def cpu_tests():
    return _run(["python", "-m", "pytest", "-q", "-m", "not gpu", "/work/tests"])


@app.function(image=gpu_img, gpu="H100!", timeout=1800)
def gpu_tests():
    _require_cuda()
    return _run(["python", "-m", "pytest", "-q", "-m", "gpu", "/work/tests"])


def _run_bench(script: str, args: str) -> dict:
    import shlex
    results_vol.reload()
    try:
        rc = _run(["python", "-m", script, *shlex.split(args)])
    finally:
        copied = _persist_results()
    return {"returncode": rc, "copied_from_work_results": copied}


@app.function(image=base, timeout=3600, cpu=2, volumes={RESULTS: results_vol})
def bench_cpu(script: str, args: str = "") -> dict:
    """Run `python -m <script> <args>`; outputs persist in the `loramux-results` volume."""
    return _run_bench(script, args)


@app.function(image=base, timeout=900, cpu=2, volumes={HF: hf_vol})
def inspect_loras(paths: str) -> int:
    """Print LoRA key patterns for comma-separated files under /hf (CPU, header reads only)."""
    return _run(["python", "-m", "bench.inspect_lora", *[p for p in paths.split(",") if p]])


@app.function(image=base, timeout=1800, cpu=4, memory=16384, volumes={HF: hf_vol})
def census(args: str) -> int:
    """bench.linear_census on CPU (meta device; reads the model config from /hf)."""
    import shlex
    return _run(["python", "-m", "bench.linear_census", *shlex.split(args)])


@app.function(image=base, timeout=1800, cpu=4, memory=16384, volumes={HF: hf_vol})
def check_adapters(args: str) -> int:
    """CPU dry run of the normalizer on adapter files under /hf (args: bench.check_adapters CLI string)."""
    import shlex
    return _run(["python", "-m", "bench.check_adapters", *shlex.split(args)])


@app.function(image=base, timeout=7200, cpu=4, volumes={HF: hf_vol})
def prefetch(repos: str) -> dict:
    """Download Hub repos (comma list; model and adapter repos alike) into the `loramux-hf` volume, CPU only.

    Returns {repo: [local .safetensors files]}: pass those paths (under /hf) as --adapter to bench.killtest.
    """
    import glob

    from huggingface_hub import snapshot_download
    out = {}
    for repo in [r.strip() for r in repos.split(",") if r.strip()]:
        d = snapshot_download(repo)
        out[repo] = sorted(glob.glob(f"{d}/**/*.safetensors", recursive=True))
    hf_vol.commit()
    return out


@app.function(image=gpu_img, gpu="H100!", timeout=10800, volumes={RESULTS: results_vol, HF: hf_vol})
def bench_gpu(script: str, args: str, est_minutes: float) -> dict:
    """Run a bench script on 1x H100 after checking the spend caps against SPEND.md.

    The check reads the copy of SPEND.md inside the container, and the container cannot write back to it.
    After the run, log the actual cost yourself in your local SPEND.md (bench.spend.append_row) before the next run.
    Outputs persist in the `loramux-results` volume (write under /results, or the relative results/ directory).
    """
    import json

    _require_cuda()
    from bench.common import collect_env
    from bench.spend import check_caps, estimate
    print(json.dumps(collect_env(), indent=2))
    est_usd = estimate("H100", est_minutes, H100_USD_PER_HOUR)
    check_caps("/work/SPEND.md", new_est=est_usd)  # raises SpendCapError before the script uses the GPU
    return _run_bench(script, args)


@app.function(image=upstream_img, gpu="H100!", timeout=3600, volumes={RESULTS: results_vol, HF: hf_vol})
def upstream_swap(args: str, est_minutes: float) -> dict:
    """Measure real cached-adapter switching; separate engine dependency stack, same spend guard."""
    _require_cuda()
    from bench.spend import check_caps, estimate
    check_caps("/work/SPEND.md", new_est=estimate("H100", est_minutes, H100_USD_PER_HOUR))
    return _run_bench("bench.vllm_omni_swap_cost", args)
