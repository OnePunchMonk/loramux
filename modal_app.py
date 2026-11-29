"""Run tests and benchmarks on Modal. Never run pytest or benchmarks locally.

CPU (cheap, no confirmation):
  modal run modal_app.py::cpu_tests                           # all non-GPU tests
  modal run modal_app.py::cpu_tests --target tests/test_sim.py
  modal run modal_app.py::sim --args "--synthetic-table 40,8,0.1,0.02 --rho 0.5,0.7,0.9"
  modal run modal_app.py::cpu_bench --module bench.payload_bench --args "--part sizes,p1"
  modal run modal_app.py::download_models --models klein,qwen   # fill the HF cache volume before GPU runs

GPU (1x H100 80GB SXM, "H100!" so it never lands on H200). Each prints a cost estimate
and does nothing unless --confirm is passed:
  modal run modal_app.py::k2a [--confirm] [--smoke] [--extra "..."]
  k2a_issue5053  k2b  k2b_sd35  k3_profile  swap_cost  payload_l4  serve  e2e  smoke_all  gpu_tests

Result CSVs come back into ./results/. Each confirmed GPU run appends a row to SPEND.md.
"""
from __future__ import annotations

import datetime as _dt
import os
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).parent
app = modal.App("loramux")

H100_USD_PER_HR = 3.95      # assumption from Modal's public price list; check modal.com/pricing before trusting it
CPU_USD_PER_CORE_HR = 0.05  # assumption, same caveat
STARTUP_MIN = 3.0           # image pull + container start per GPU run (assumption)

VERSIONS = dict(
    torch_cpu="torch==2.8.0", triton_for_torch28="triton==3.4.0",
    vllm="vllm==0.32.0",                 # pins torch==2.13.0 (and its triton)
    vllm_omni="vllm-omni==0.32.0",       # tag v0.32.0 = commit 5917730a4b02aedb44d374173cdc1b10484ccd52
    diffusers="diffusers==0.40.0",       # the version vllm-omni 0.32.0 pins; has Flux2KleinPipeline
    sglang="sglang==0.5.23",             # installed --no-deps: only for B6 import / source extraction
    peft="peft==0.21.2", lpips="lpips==0.1.4",
)
# results/ CSVs are small and mounted (not baked), so the CPU simulator can read measured profiles
IGNORE = ["results/gentd26", "results/plots", "results/*.png", ".git", "docs", "**/__pycache__", ".pytest_cache",
          "*.egg-info", ".review"]


def _src(img):
    return img.env({"PYTHONPATH": "/work"}).add_local_dir(str(ROOT), "/work", ignore=IGNORE)


_cpu = modal.Image.debian_slim(python_version="3.11").pip_install(
    VERSIONS["torch_cpu"], "numpy", "safetensors", "pytest", VERSIONS["diffusers"], "huggingface_hub", "matplotlib")
base = _src(_cpu)
# Triton builds its launcher with the system C compiler, so GPU images need build-essential
gpu_img = _src(_cpu.apt_install("build-essential").pip_install(VERSIONS["triton_for_torch28"]))
bench_img = _src(
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .pip_install(VERSIONS["vllm"], VERSIONS["vllm_omni"], VERSIONS["diffusers"], VERSIONS["peft"],
                 VERSIONS["lpips"], "safetensors", "numpy", "pytest", "huggingface_hub", "matplotlib")
    .pip_install(VERSIONS["sglang"], extra_options="--no-deps")
    .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"}))

hf_cache = modal.Volume.from_name("loramux-hf-cache", create_if_missing=True)
_secret = os.environ.get("LORAMUX_HF_SECRET")       # name of a Modal secret holding HF_TOKEN (SD3.5 is gated)
SECRETS = [modal.Secret.from_name(_secret)] if _secret else []
VOLS = {"/cache/hf": hf_cache}


def _collect(out_dir: str) -> dict:
    files = {}
    for p in Path(out_dir).rglob("*"):
        if p.is_file() and p.stat().st_size < 200 * 2**20:
            files[str(p.relative_to(out_dir))] = p.read_bytes()
    return files


def _run(cmd: list[str], git_sha: str, gpu_request: str | None) -> dict:
    out_dir = "/tmp/results"
    os.makedirs(out_dir, exist_ok=True)
    env = dict(os.environ, LORAMUX_RESULTS=out_dir, LORAMUX_GIT_SHA=git_sha or "unknown",
               LORAMUX_GPU_REQUEST=gpu_request or "cpu", HF_HOME=os.environ.get("HF_HOME", "/cache/hf"))
    print("running:", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd="/work", env=env)
    return dict(returncode=r.returncode, files=_collect(out_dir))


# ----------------------------------------------------------------------------- CPU functions

@app.function(image=base, timeout=1800, cpu=2)
def cpu_tests(target: str = ""):
    args = ["python", "-m", "pytest", "-q", "-m", "not gpu"] + (target.split() if target else ["/work/tests"])
    r = subprocess.run(args, cwd="/work")
    return r.returncode


@app.function(image=base, timeout=3600, cpu=4, memory=8192, volumes=VOLS, secrets=SECRETS)
def _cpu_bench_remote(module: str, args: list[str], git_sha: str) -> dict:
    os.environ.setdefault("HF_HOME", "/cache/hf")
    out = _run(["python", "-m", module, *args], git_sha, None)
    hf_cache.commit()
    return out


@app.function(image=base, timeout=7200, cpu=4, memory=16384, volumes=VOLS, secrets=SECRETS)
def _download_remote(repos: list[str]) -> list[str]:
    from huggingface_hub import snapshot_download
    os.environ["HF_HOME"] = "/cache/hf"
    done = []
    for r in repos:
        done.append(snapshot_download(r, cache_dir="/cache/hf/hub"))
    hf_cache.commit()
    return done


# ----------------------------------------------------------------------------- GPU functions

@app.function(image=bench_img, gpu="H100!", timeout=4 * 3600, cpu=8, memory=98304, volumes=VOLS, secrets=SECRETS)
def _gpu_bench_remote(cmd: list[str], git_sha: str) -> dict:
    out = _run(cmd, git_sha, "H100!")
    hf_cache.commit()
    return out


@app.function(image=gpu_img, gpu="H100!", timeout=1800)
def _gpu_tests_remote():
    r = subprocess.run(["python", "-m", "pytest", "-q", "-m", "gpu", "/work/tests", "--ignore=/work/tests/test_e2e.py"],
                       cwd="/work")
    return r.returncode


# ----------------------------------------------------------------------------- local helpers

def _git_sha() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def _save(res: dict, sub: str = ""):
    out = ROOT / "results" / sub
    for name, data in res.get("files", {}).items():
        p = out / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        print("saved", p.relative_to(ROOT))
    print("returncode", res.get("returncode"))


def _spend_row(run: str, minutes: float, est_usd: float):
    path = ROOT / "SPEND.md"
    lines = path.read_text().splitlines() if path.exists() else []
    cum = 0.0
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if len(cells) >= 7 and cells[0][:4].isdigit():
            try:
                cum = float(cells[6].lstrip("~"))
            except ValueError:
                pass
    actual = minutes / 60 * H100_USD_PER_HR
    row = (f"| {_dt.date.today().isoformat()} | {run} | H100! | {minutes:.1f} | {est_usd:.2f} | ~{actual:.2f} "
           f"| ~{cum + actual:.2f} |")
    with open(path, "a") as f:
        f.write(row + "\n")
    print("SPEND.md:", row, "(actual = wall minutes x assumed rate; replace with the Modal bill)")


def _gate(run: str, gpu_minutes: float, confirm: bool) -> float:
    total = gpu_minutes + STARTUP_MIN
    usd = total / 60 * H100_USD_PER_HR
    print(f"[cost estimate] {run}: ~{total:.0f} GPU-min on 1x H100 (H100!) at ${H100_USD_PER_HR}/h "
          f"(assumed) = ~${usd:.2f}. Phase 1 cap $25, total cap $200 (see SPEND.md).")
    if not confirm:
        print("dry run: nothing launched. Re-run with --confirm to start the GPU job.")
    return usd


def _launch(run: str, cmd: list[str], gpu_minutes: float, confirm: bool):
    usd = _gate(run, gpu_minutes, confirm)
    if not confirm:
        return
    import time
    t0 = time.time()
    res = _gpu_bench_remote.remote(cmd, _git_sha())
    minutes = (time.time() - t0) / 60
    _save(res)
    _spend_row(run, minutes, usd)


def _bench(module: str, args: str, smoke: bool) -> list[str]:
    a = ["python", "-m", module] + (args.split() if args else [])
    return a + (["--smoke"] if smoke else [])


# ----------------------------------------------------------------------------- CPU entrypoints

@app.local_entrypoint()
def sim(args: str = "--synthetic-table 40,8,0.1,0.02 --model none --rho 0.5,0.7,0.9"):
    """Simulator on Modal CPU. Pass --profile results/... only for files baked into the image (results/ is not)."""
    res = _cpu_bench_remote.remote("bench.sim.replay_sim", args.split() + ["--out", "/tmp/results/k3_sim"], _git_sha())
    _save(res)


@app.local_entrypoint()
def cpu_bench(module: str = "bench.payload_bench", args: str = "--part sizes,p1"):
    res = _cpu_bench_remote.remote(module, args.split(), _git_sha())
    _save(res)


@app.local_entrypoint()
def download_models(models: str = "klein,qwen"):
    repos = {"klein": ["black-forest-labs/FLUX.2-klein-4B"], "qwen": ["Qwen/Qwen-Image"],
             "sd35": ["stabilityai/stable-diffusion-3.5-medium"]}
    want = [r for m in models.split(",") for r in repos.get(m, [m])]
    print(f"[cost estimate] CPU download of {want}: a few CPU-minutes (~$0.05). No GPU.")
    print(_download_remote.remote(want))


# ----------------------------------------------------------------------------- GPU entrypoints (gated)

@app.local_entrypoint()
def k2a(confirm: bool = False, smoke: bool = False, extra: str = ""):
    _launch("K2a linear chain" + (" smoke" if smoke else ""), _bench("bench.linear_chain", extra, smoke),
            2 if smoke else 6, confirm)


@app.local_entrypoint()
def k2a_issue5053(confirm: bool = False, smoke: bool = False, extra: str = ""):
    _launch("K2a issue-5053 rerun", _bench("bench.linear_chain", "--preset issue5053 " + extra, smoke),
            2 if smoke else 4, confirm)


@app.local_entrypoint()
def k2b(confirm: bool = False, smoke: bool = False, extra: str = ""):
    _launch("K2b step (qwen, klein; eager+compiled)", _bench("bench.step_bench", extra, smoke),
            3 if smoke else 40, confirm)


@app.local_entrypoint()
def k2b_sd35(confirm: bool = False, smoke: bool = False, extra: str = ""):
    _launch("K2b-small SD3.5-Medium compiled", _bench("bench.step_bench", "--preset sd35 " + extra, smoke),
            2 if smoke else 12, confirm)


@app.local_entrypoint()
def k3_profile(confirm: bool = False, smoke: bool = False, extra: str = ""):
    _launch("K3a step profile", _bench("bench.profile_steps", extra, smoke), 3 if smoke else 45, confirm)


@app.local_entrypoint()
def swap_cost(confirm: bool = False, smoke: bool = False, extra: str = ""):
    _launch("K3a vLLM-Omni swap cost", _bench("bench.vllm_omni_swap_cost", extra, smoke),
            8 if smoke else 20, confirm)


@app.local_entrypoint()
def payload_l4(confirm: bool = False, smoke: bool = False, extra: str = ""):
    _launch("L4 payload load", _bench("bench.payload_bench", "--part l4 " + extra, smoke), 2 if smoke else 4, confirm)


@app.local_entrypoint()
def serve(confirm: bool = False, smoke: bool = False, extra: str = "--runner klein --policy P1,P2 --minutes 10"):
    mins = 3 if smoke else 30
    _launch("K3d serve_loop slice", _bench("bench.serve_loop", extra, smoke), mins, confirm)


@app.local_entrypoint()
def e2e(confirm: bool = False):
    _launch("K1b/K1c e2e (klein, 4 prompts x 2 adapters)",
            ["python", "-m", "pytest", "-q", "-m", "gpu", "-s", "tests/test_e2e.py"], 15, confirm)


@app.local_entrypoint()
def smoke_all(confirm: bool = False):
    """Every GPU benchmark on tiny shapes in one container: wiring check before the real sweep."""
    cmds = " && ".join([
        "python -m bench.linear_chain --smoke", "python -m bench.linear_chain --smoke --preset issue5053",
        "python -m bench.step_bench --smoke", "python -m bench.step_bench --smoke --preset sd35",
        "python -m bench.profile_steps --smoke", "python -m bench.payload_bench --part sizes,l4 --smoke",
        "python -m bench.serve_loop --smoke --runner toy --policy P1,P2",
    ])
    _launch("smoke (all GPU benches, tiny shapes)", ["bash", "-c", cmds], 10, confirm)


@app.local_entrypoint()
def gpu_tests(confirm: bool = False):
    usd = _gate("pytest -m gpu (kernels; e2e excluded)", 5, confirm)
    if confirm:
        import time
        t0 = time.time()
        rc = _gpu_tests_remote.remote()
        print("returncode", rc)
        _spend_row("pytest -m gpu", (time.time() - t0) / 60, usd)
