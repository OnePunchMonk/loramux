"""Per-model key maps: engine names vs real diffusers modules, every Hub layout seen, alpha semantics, fail loud.

Hub layouts covered (all seen on real adapters, see bench/payload_bench.py DEFAULT_ADAPTERS):
diffusers PEFT ('transformer.' prefix, optional lora_adapter_metadata), bare diffusers names (ComfyUI export),
Kohya underscore (Qwen), '.lora.down/.lora.up' (Qwen), ai-toolkit BFL fused qkv (Klein), Kohya BFL (Klein).
"""
import json

import pytest
import torch

from loramux.formats.keymaps import flux2_klein, qwen_image

diffusers = pytest.importorskip("diffusers")

QWEN_TINY = dict(patch_size=2, in_channels=16, out_channels=4, num_layers=2, attention_head_dim=16,
                 num_attention_heads=2, joint_attention_dim=32, axes_dims_rope=(4, 6, 6))
KLEIN_TINY = dict(patch_size=1, in_channels=16, num_layers=2, num_single_layers=2, attention_head_dim=16,
                  num_attention_heads=2, joint_attention_dim=32, timestep_guidance_channels=32, mlp_ratio=3.0,
                  axes_dims_rope=(4, 4, 4, 4), guidance_embeds=False)


def _real_linears(cls_name, cfg):
    cls = getattr(diffusers, cls_name)
    m = cls.from_config(cfg)
    return {n: (l.in_features, l.out_features) for n, l in m.named_modules() if isinstance(l, torch.nn.Linear)}


def test_qwen_shapes_match_diffusers():
    assert qwen_image.linear_shapes(QWEN_TINY) == _real_linears("QwenImageTransformer2DModel", QWEN_TINY)


def test_klein_shapes_match_diffusers():
    assert flux2_klein.linear_shapes(KLEIN_TINY) == _real_linears("Flux2Transformer2DModel", KLEIN_TINY)


def test_full_config_layer_counts():
    q = qwen_image.linear_shapes()
    assert len([k for k in q if k.startswith("transformer_blocks.")]) == 60 * 14
    k = flux2_klein.linear_shapes()
    assert k["single_transformer_blocks.0.attn.to_qkv_mlp_proj"] == (3072, 27648)
    assert k["transformer_blocks.4.ff.linear_in"] == (3072, 18432)


def _rand(shape, seed):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)


def _peft_sd(shapes, mods, r=4, prefix="transformer."):
    sd, ref = {}, {}
    for i, m in enumerate(mods):
        di, do = shapes[m]
        a, b = _rand((r, di), 2 * i), _rand((do, r), 2 * i + 1)
        sd[f"{prefix}{m}.lora_A.weight"], sd[f"{prefix}{m}.lora_B.weight"] = a, b
        ref[m] = (a, b)
    return sd, ref


QMODS = ["transformer_blocks.0.attn.to_q", "transformer_blocks.1.img_mlp.net.2", "transformer_blocks.0.txt_mod.1",
         "img_in", "norm_out.linear"]


@pytest.mark.parametrize("prefix", ["transformer.", "", "diffusion_model."])
def test_qwen_diffusers_names_any_prefix(prefix):
    shapes = qwen_image.linear_shapes(QWEN_TINY)
    sd, ref = _peft_sd(shapes, QMODS, prefix=prefix)
    canon, rep = qwen_image.load(sd, QWEN_TINY)
    assert set(canon) == set(QMODS) and rep["matched"] == rep["total"] == len(QMODS)
    for m, (a, b) in ref.items():
        assert torch.equal(canon[m][0], a) and torch.equal(canon[m][1], b)


def test_qwen_lora_dot_down_up():
    shapes = qwen_image.linear_shapes(QWEN_TINY)
    sd, ref = _peft_sd(shapes, QMODS[:2])
    sd = {k.replace(".lora_A.weight", ".lora.down.weight").replace(".lora_B.weight", ".lora.up.weight"): v
          for k, v in sd.items()}
    canon, _ = qwen_image.load(sd, QWEN_TINY)
    for m, (a, b) in ref.items():
        assert torch.equal(canon[m][0], a) and torch.equal(canon[m][1], b)


@pytest.mark.parametrize("use_diffusers", ["auto", False])
def test_qwen_kohya_underscore_alpha(use_diffusers):
    shapes = qwen_image.linear_shapes(QWEN_TINY)
    r, alpha = 4, 2.0                         # alpha/r = 0.5: a power of two, so scaling is exact in bf16
    sd, ref = {}, {}
    for i, m in enumerate(QMODS):
        di, do = shapes[m]
        a, b = _rand((r, di), i), _rand((do, r), 100 + i)
        u = "lora_unet_" + m.replace(".", "_")
        sd[u + ".lora_down.weight"], sd[u + ".lora_up.weight"], sd[u + ".alpha"] = a, b, torch.tensor(alpha)
        ref[m] = (b.double() @ a.double()) * (alpha / r)
    canon, rep = qwen_image.load(sd, QWEN_TINY, use_diffusers=use_diffusers)
    assert set(canon) == set(QMODS)
    for m, dw in ref.items():
        A, B = canon[m]
        torch.testing.assert_close(B.double() @ A.double(), dw, atol=0, rtol=0)


def test_peft_metadata_alpha_is_applied(tmp_path):
    from safetensors.torch import save_file
    shapes = qwen_image.linear_shapes(QWEN_TINY)
    sd, ref = _peft_sd(shapes, QMODS[:2], r=4)
    meta = {"transformer.r": 4, "transformer.lora_alpha": 8, "transformer.alpha_pattern": {QMODS[1]: 2}}
    p = tmp_path / "a.safetensors"
    save_file(sd, str(p), metadata={"format": "pt", "lora_adapter_metadata": json.dumps(meta)})
    canon, rep = qwen_image.load(str(p), QWEN_TINY)
    assert rep["has_metadata"]
    torch.testing.assert_close(canon[QMODS[0]][1].float(), ref[QMODS[0]][1].float() * 2.0)   # 8 / 4
    torch.testing.assert_close(canon[QMODS[1]][1].float(), ref[QMODS[1]][1].float() * 0.5)   # 2 / 4


def test_no_metadata_means_scale_one():
    shapes = qwen_image.linear_shapes(QWEN_TINY)
    sd, ref = _peft_sd(shapes, QMODS[:1])
    sd["transformer." + QMODS[0] + ".alpha"] = torch.tensor(1.0)      # diffusers ignores alphas next to lora_A/B
    canon, _ = qwen_image.load(sd, QWEN_TINY)
    assert torch.equal(canon[QMODS[0]][1], ref[QMODS[0]][1])


def test_unmapped_and_bad_shape_fail_loud():
    shapes = qwen_image.linear_shapes(QWEN_TINY)
    sd, _ = _peft_sd(shapes, QMODS[:1])
    bad = dict(sd)
    bad["transformer.transformer_blocks.0.attn.nope.lora_A.weight"] = _rand((4, 32), 9)
    bad["transformer.transformer_blocks.0.attn.nope.lora_B.weight"] = _rand((32, 4), 9)
    with pytest.raises((KeyError, ValueError)):
        qwen_image.load(bad, QWEN_TINY)
    wrong = dict(sd)
    k = "transformer." + QMODS[0] + ".lora_A.weight"
    wrong[k] = _rand((4, shapes[QMODS[0]][0] + 1), 3)
    with pytest.raises(ValueError):
        qwen_image.load(wrong, QWEN_TINY)
    with pytest.raises(ValueError):
        qwen_image.load({"text_encoder.x.lora_A.weight": _rand((2, 2), 0)}, QWEN_TINY)


KMODS = ["transformer_blocks.0.attn.to_q", "transformer_blocks.1.ff_context.linear_out",
         "single_transformer_blocks.0.attn.to_qkv_mlp_proj", "single_transformer_blocks.1.attn.to_out",
         "double_stream_modulation_img.linear", "context_embedder"]


@pytest.mark.parametrize("prefix", ["transformer.", ""])
def test_klein_diffusers_and_bare(prefix):
    shapes = flux2_klein.linear_shapes(KLEIN_TINY)
    sd, ref = _peft_sd(shapes, KMODS, prefix=prefix)
    canon, rep = flux2_klein.load(sd, KLEIN_TINY)
    assert set(canon) == set(KMODS)
    for m, (a, b) in ref.items():
        assert torch.equal(canon[m][0], a) and torch.equal(canon[m][1], b)


def test_klein_ai_toolkit_fused_qkv_split():
    d, r = 32, 4
    a, b = _rand((r, d), 1), _rand((3 * d, r), 2)
    pa, pb = _rand((r, d), 3), _rand((d, r), 4)
    sd = {"diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight": a,
          "diffusion_model.double_blocks.0.img_attn.qkv.lora_B.weight": b,
          "diffusion_model.double_blocks.0.img_attn.proj.lora_A.weight": pa,
          "diffusion_model.double_blocks.0.img_attn.proj.lora_B.weight": pb}
    canon, _ = flux2_klein.load(sd, KLEIN_TINY)
    for i, n in enumerate(("to_q", "to_k", "to_v")):
        A, B = canon[f"transformer_blocks.0.attn.{n}"]
        assert torch.equal(A, a) and torch.equal(B, b[i * d:(i + 1) * d])
    assert torch.equal(canon["transformer_blocks.0.attn.to_out.0"][1], pb)


def test_klein_kohya_bfl_alpha():
    d, r = 32, 4
    a, b = _rand((r, d), 5), _rand((3 * d, r), 6)
    sd = {"lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight": a,
          "lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight": b,
          "lora_unet_double_blocks_0_img_attn_qkv.alpha": torch.tensor(2.0)}
    canon, _ = flux2_klein.load(sd, KLEIN_TINY)
    for i, n in enumerate(("to_q", "to_k", "to_v")):
        A, B = canon[f"transformer_blocks.0.attn.{n}"]
        dw = (b[i * d:(i + 1) * d].double() @ a.double()) * 0.5
        torch.testing.assert_close(B.double() @ A.double(), dw, atol=0, rtol=0)


def test_klein_bfl_without_diffusers_fails_loud():
    sd = {"diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight": _rand((4, 32), 1),
          "diffusion_model.double_blocks.0.img_attn.qkv.lora_B.weight": _rand((96, 4), 2)}
    with pytest.raises(NotImplementedError):
        flux2_klein.load(sd, KLEIN_TINY, use_diffusers=False)
