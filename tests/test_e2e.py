"""K1b / K1c end to end (GPU), plus CPU checks of the diffusers integration on a toy two-stream DiT.

GPU test (`-m gpu`): 4 prompts x 2 real adapters, same seeds.
  K1b  mixed batch (8 rows, both adapters) vs each request alone through loramux: every image PSNR >= 45 dB
  K1c  loramux vs diffusers with the adapter fused (set_adapters weight = strength), 28 steps:
       mean PSNR >= 35 dB and mean LPIPS <= 0.05
Adapter 2 runs at strength 0.8, which pins the scale convention against diffusers.

Env: LORAMUX_E2E_MODEL (klein|qwen, default klein), LORAMUX_E2E_ADAPTERS ("repo:file,repo:file"),
     LORAMUX_E2E_STEPS (28), LORAMUX_E2E_RES (512). Results go to $LORAMUX_RESULTS/k1_e2e.csv.
"""
import copy
import math
import os

import pytest
import torch

from bench.models import ToyDiT
from loramux.integrations.diffusers import enable, linear_shapes, make_pool

# ----------------------------------------------------------------------------- CPU: integration on a toy DiT

ALL = [r".*blocks\.\d+\..+"]


def _toy_setup(n_ad=3, r=4, seed=0):
    torch.manual_seed(seed)
    m = ToyDiT(d=16, n_blocks=2).eval()
    shapes = linear_shapes(m, ALL)
    pool = make_pool(shapes, slots=n_ad, r_max=8, device="cpu", dtype=torch.float32)
    g = torch.Generator().manual_seed(seed + 1)
    ads = {}
    for i in range(n_ad):
        ads[f"ad{i}"] = {k: (torch.randn(r + i, di, generator=g) / di ** .5, torch.randn(do, r + i, generator=g) * .2)
                         for k, (di, do) in shapes.items()}
    return m, shapes, pool, ads


def _merged(m, ad, scale):
    ref = copy.deepcopy(m)
    with torch.no_grad():
        for k, (a, b) in ad.items():
            lin = ref.get_submodule(k)
            lin.weight += scale * (b @ a)
    return ref


def _inputs(bs, seed=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(bs, 9, 16, generator=g), torch.randn(bs, 5, 16, generator=g), torch.rand(bs, generator=g)


def test_toy_mixed_equals_solo_and_merged():
    m, shapes, pool, ads = _toy_setup()
    base = copy.deepcopy(m)
    h = enable(m, pool)
    for k, ad in ads.items():
        h.register(k, ad)
    img, txt, t = _inputs(4)
    keys, scales = ["ad0", None, "ad2", "ad1"], [1.0, 1.0, 0.7, 1.3]
    with torch.no_grad(), h.batch(keys, scales):
        y = m(img, txt, t)
    for i, (k, s) in enumerate(zip(keys, scales)):
        with torch.no_grad(), h.batch([k], [s]):
            yi = m(img[i:i + 1], txt[i:i + 1], t[i:i + 1])
        torch.testing.assert_close(y[i:i + 1], yi, atol=1e-5, rtol=1e-5)
        ref = base if k is None else _merged(base, ads[k], s)
        with torch.no_grad():
            torch.testing.assert_close(yi, ref(img[i:i + 1], txt[i:i + 1], t[i:i + 1]), atol=1e-4, rtol=1e-4)


def test_toy_cfg_concat_rows():
    m, shapes, pool, ads = _toy_setup()
    h = enable(m, pool)
    for k, ad in ads.items():
        h.register(k, ad)
    img, txt, t = _inputs(2)
    with torch.no_grad(), h.batch(["ad1", "ad2"], [1.0, 0.5]):
        y2 = m(torch.cat([img, img]), torch.cat([txt, txt]), torch.cat([t, t]))    # [uncond..., cond...] layout
        y = m(img, txt, t)
    torch.testing.assert_close(y2[:2], y, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y2[2:], y, atol=1e-5, rtol=1e-5)


def test_toy_row_mismatch_raises_and_disable_restores():
    m, shapes, pool, ads = _toy_setup()
    ref = copy.deepcopy(m)
    h = enable(m, pool)
    h.register("ad0", ads["ad0"])
    img, txt, t = _inputs(3)
    with pytest.raises(RuntimeError), torch.no_grad(), h.batch(["ad0", None], [1.0, 1.0]):
        m(img, txt, t)
    h.disable()
    assert all(isinstance(m.get_submodule(k), torch.nn.Linear) for k in shapes)
    with torch.no_grad():
        torch.testing.assert_close(m(img, txt, t), ref(img, txt, t))


def test_toy_compile_no_graph_breaks():
    m, shapes, pool, ads = _toy_setup()
    h = enable(m, pool)
    for k, ad in ads.items():
        h.register(k, ad)
    img, txt, t = _inputs(2)
    slots = h.acquire_all(["ad0", "ad2"])
    h.set_rows(slots, [1.0, 0.5])
    with torch.no_grad():
        eager = m(img, txt, t)              # builds metadata for every (rows, tokens) shape
        ex = torch._dynamo.explain(m)(img, txt, t)
    assert ex.graph_break_count == 0, ex.break_reasons
    torch._dynamo.reset()
    comp = torch.compile(m, backend="eager")
    with torch.no_grad():
        torch.testing.assert_close(comp(img, txt, t), eager, atol=1e-5, rtol=1e-5)
    h.release_all(["ad0", "ad2"])


# ----------------------------------------------------------------------------- GPU: K1b / K1c

DEFAULT_ADAPTERS = {
    "klein": "Limbicnation/pixel-art-lora:pytorch_lora_weights.safetensors,"
             "Sawata97/flux2_4b_koni_animestyle:Flux_klein_4b_anime_Koni.safetensors",
    "qwen": "alfredplpl/qwen-image-modern-anime-lora:diffusers.safetensors,"
            "flymy-ai/qwen-image-realism-lora:flymy_realism.safetensors",
}
PROMPTS = ["a red fox standing in fresh snow, morning light",
           "a lighthouse on a cliff during a storm, waves crashing",
           "portrait of an old fisherman with a knitted hat",
           "a bowl of ramen on a wooden table, steam rising"]
STRENGTHS = [1.0, 0.8]


def psnr(a, b):
    mse = torch.mean((a.float() - b.float()) ** 2).item()
    return float("inf") if mse == 0 else 10 * math.log10(1.0 / mse)


@pytest.mark.gpu
def test_k1b_k1c_real_adapters():
    import diffusers
    from huggingface_hub import hf_hub_download

    from bench import timing
    from loramux.formats.keymaps import get
    model = os.environ.get("LORAMUX_E2E_MODEL", "klein")
    specs = os.environ.get("LORAMUX_E2E_ADAPTERS", DEFAULT_ADAPTERS[model]).split(",")
    steps = int(os.environ.get("LORAMUX_E2E_STEPS", "28"))
    res = int(os.environ.get("LORAMUX_E2E_RES", "512"))
    km = get(model)
    dev, dt = "cuda", torch.bfloat16
    pipe_cls = {"klein": "Flux2KleinPipeline", "qwen": "QwenImagePipeline"}[model]
    pipe = getattr(diffusers, pipe_cls).from_pretrained(km.MODEL, torch_dtype=dt).to(dev)
    pipe.set_progress_bar_config(disable=True)
    call = dict(num_inference_steps=steps, height=res, width=res, output_type="pt")
    if model == "klein":
        call["guidance_scale"] = 1.0
    seeds = [1000 + i for i in range(len(PROMPTS))]
    gen = lambda s: torch.Generator("cpu").manual_seed(s)  # noqa: E731
    paths = [hf_hub_download(*s.split(":", 1)) for s in specs[:2]]
    canon = {}
    reports = {}
    for j, p in enumerate(paths):
        canon[f"a{j}"], reports[f"a{j}"] = km.load(p)
    union = sorted(set().union(*[c.keys() for c in canon.values()]))
    shapes = linear_shapes(pipe.transformer)
    pool = make_pool({k: shapes[k] for k in union}, slots=4, r_max=max(
        a.shape[0] for c in canon.values() for a, _ in c.values()), device=dev, dtype=dt)
    h = enable(pipe, pool)
    for k, c in canon.items():
        h.register(k, c)
    # loramux solo, then one mixed batch of all 8 (prompt, adapter) rows
    solo = {}
    with torch.inference_mode():
        for j in range(2):
            for i, pr in enumerate(PROMPTS):
                with h.batch([f"a{j}"], [STRENGTHS[j]]):
                    solo[(i, j)] = pipe(prompt=pr, generator=gen(seeds[i]), **call).images[0].float().cpu()
        rows = [(i, j) for j in range(2) for i in range(len(PROMPTS))]
        with h.batch([f"a{j}" for i, j in rows], [STRENGTHS[j] for i, j in rows]):
            out = pipe(prompt=[PROMPTS[i] for i, j in rows], generator=[gen(seeds[i]) for i, j in rows], **call).images
        mixed = {rc: out[n].float().cpu() for n, rc in enumerate(rows)}
    h.disable()
    # diffusers reference: load, set strength, fuse; restore pristine weights after each adapter
    pristine = {k: v.detach().clone().cpu() for k, v in pipe.transformer.state_dict().items()}
    ref = {}
    with torch.inference_mode():
        for j, p in enumerate(paths):
            pipe.load_lora_weights(p, adapter_name=f"a{j}")
            pipe.set_adapters([f"a{j}"], adapter_weights=[STRENGTHS[j]])
            pipe.fuse_lora(components=["transformer"], adapter_names=[f"a{j}"], lora_scale=1.0)
            for i, pr in enumerate(PROMPTS):
                ref[(i, j)] = pipe(prompt=pr, generator=gen(seeds[i]), **call).images[0].float().cpu()
            pipe.unfuse_lora(components=["transformer"])
            pipe.unload_lora_weights()
            pipe.transformer.load_state_dict(pristine)
    import lpips
    lp = lpips.LPIPS(net="alex").to(dev)
    rows_out = []
    for (i, j) in sorted(solo):
        k1b = psnr(mixed[(i, j)], solo[(i, j)])
        k1c = psnr(solo[(i, j)], ref[(i, j)])
        with torch.no_grad():
            l = float(lp(solo[(i, j)][None].to(dev) * 2 - 1, ref[(i, j)][None].to(dev) * 2 - 1).item())
        rows_out.append(dict(model=model, prompt=i, adapter=specs[j], strength=STRENGTHS[j], steps=steps, res=res,
                             k1b_psnr_db=k1b, k1c_psnr_db=k1c, k1c_lpips=l,
                             converted_by=reports[f"a{j}"]["converted_by"], matched=reports[f"a{j}"]["matched"]))
    out_dir = timing.results_dir()
    timing.write_rows(out_dir / "k1_e2e.csv", rows_out, timing.env_header(dict(bench="test_e2e", adapters=specs)))
    k1b_min = min(r["k1b_psnr_db"] for r in rows_out)
    k1c_mean = sum(r["k1c_psnr_db"] for r in rows_out) / len(rows_out)
    lp_mean = sum(r["k1c_lpips"] for r in rows_out) / len(rows_out)
    print(f"K1b min PSNR {k1b_min:.2f} dB | K1c mean PSNR {k1c_mean:.2f} dB, mean LPIPS {lp_mean:.4f}")
    assert k1b_min >= 45.0, f"K1b: min PSNR {k1b_min:.2f} dB < 45"
    assert k1c_mean >= 35.0 and lp_mean <= 0.05, f"K1c: PSNR {k1c_mean:.2f} dB, LPIPS {lp_mean:.4f}"
