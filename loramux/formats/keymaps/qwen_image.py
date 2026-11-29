"""Qwen-Image (QwenImageTransformer2DModel, diffusers 0.40.0) key map.

Engine keys are diffusers module names, e.g. transformer_blocks.3.attn.to_q.
Conversion of Kohya (lora_unet_*), ComfyUI (diffusion_model.*) and PEFT files
goes through diffusers' QwenImagePipeline.lora_state_dict when diffusers is
installed. The fallback below only handles diffusers names in any prefix or
underscore form and Kohya alpha folding, and is used for CPU tests.
"""
from __future__ import annotations

from ._common import ModelSpec, load_adapter, select

MODEL = "Qwen/Qwen-Image"
PIPELINE = "QwenImagePipeline"
# transformer/config.json of Qwen/Qwen-Image (checked 2026-11-19)
DEFAULT_CONFIG = dict(patch_size=2, in_channels=64, out_channels=16, num_layers=60, attention_head_dim=128,
                      num_attention_heads=24, joint_attention_dim=3584)

ATTN_PATTERNS = [r"transformer_blocks\.\d+\.attn\.(to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj|to_add_out)$"]
ALL_PATTERNS = [r"transformer_blocks\.\d+\..+"]


def linear_shapes(config: dict | None = None) -> dict[str, tuple[int, int]]:
    c = dict(DEFAULT_CONFIG, **(config or {}))
    d = c["num_attention_heads"] * c["attention_head_dim"]
    out_ch = c.get("out_channels") or c["in_channels"]
    s = {
        "img_in": (c["in_channels"], d),
        "txt_in": (c["joint_attention_dim"], d),
        "time_text_embed.timestep_embedder.linear_1": (256, d),
        "time_text_embed.timestep_embedder.linear_2": (d, d),
        "norm_out.linear": (d, 2 * d),
        "proj_out": (d, c["patch_size"] ** 2 * out_ch),
    }
    for i in range(c["num_layers"]):
        p = f"transformer_blocks.{i}."
        for n in ("to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"):
            s[p + "attn." + n] = (d, d)
        for st in ("img", "txt"):
            s[p + f"{st}_mod.1"] = (d, 6 * d)
            s[p + f"{st}_mlp.net.0.proj"] = (d, 4 * d)
            s[p + f"{st}_mlp.net.2"] = (4 * d, d)
    return s


def targets(kind: str) -> list[str]:
    return {"attn": ATTN_PATTERNS, "all": ALL_PATTERNS}[kind]


def _fallback(sd: dict) -> dict:
    """Kohya alpha fold to lora_A/lora_B without diffusers. Names are resolved by the keymap."""
    out, alphas = {}, {}
    for k, v in sd.items():
        if k.endswith(".alpha"):
            alphas[k[: -len(".alpha")]] = float(v)
    for k, v in sd.items():
        if k.endswith(".lora_down.weight"):
            mod = k[: -len(".lora_down.weight")]
            r = v.shape[0]
            scale = alphas.get(mod, float(r)) / r
            out[mod + ".lora_A.weight"] = v * scale
            out[mod + ".lora_B.weight"] = sd[mod + ".lora_up.weight"]
        elif k.endswith((".lora_up.weight", ".alpha")):
            continue
        else:
            out[k.replace("default.", "")] = v
    return out


def spec(config: dict | None = None) -> ModelSpec:
    return ModelSpec(MODEL, PIPELINE, linear_shapes(config), fallback_convert=_fallback)


def keymap(config: dict | None = None):
    return spec(config).keymap


def load(src, config: dict | None = None, **kw):
    """LoRA file/dict -> (canonical, report). Fails loud on unmapped keys or wrong shapes."""
    return load_adapter(spec(config), src, **kw)


def shapes_for(kind: str, config: dict | None = None):
    return select(linear_shapes(config), targets(kind))
