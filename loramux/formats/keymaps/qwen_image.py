"""Key map for diffusers `QwenImageTransformer2DModel` (diffusers 0.43).

Source: `diffusers.loaders.lora_conversion_utils._convert_non_diffusers_qwen_lora_to_diffusers`. For Qwen-Image
the original / ComfyUI module names ARE the diffusers names (`transformer_blocks.N.attn.to_q`, `img_mlp.net.0.proj`,
`img_mod.1`, `norm_out.linear`, ...), so ComfyUI (`diffusion_model.` prefix) and PEFT keys resolve by exact match.
Kohya (`lora_unet_` + flattened names) is what that function handles with its protected-n-gram heuristic and its
hard-coded `top_level_modules` table (img_in, txt_in, proj_out, norm_out_linear, time_text_embed_timestep_embedder_*);
here the flattened names are resolved against the engine's real module names instead, which covers the same
top-level modules and block modules without a heuristic.

Real names (tiny config, block 0): transformer_blocks.0.attn.{to_q,to_k,to_v,add_q_proj,add_k_proj,add_v_proj,
to_out.0,to_add_out}, transformer_blocks.0.{img_mlp,txt_mlp}.net.0.proj / .net.2, transformer_blocks.0.{img_mod,
txt_mod}.1, img_in, txt_in, proj_out, norm_out.linear, time_text_embed.timestep_embedder.linear_{1,2}.
"""
from __future__ import annotations

from ._common import ModelSpec, load_adapter, select
from .generic import KeyMap, make_keymap

MODEL = "Qwen/Qwen-Image"
PIPELINE = "QwenImagePipeline"
# transformer/config.json of Qwen/Qwen-Image (checked against diffusers 0.37 defaults).
DEFAULT_CONFIG = dict(patch_size=2, in_channels=64, out_channels=16, num_layers=40, attention_head_dim=128,
                      num_attention_heads=24, joint_attention_dim=3584, axes_dims_rope=(16, 56, 56),
                      guidance_embeds=True, mlp_ratio=4.0)

ATTN_PATTERNS = [
    r"^transformer_blocks\.\d+\.attn\.(to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj|to_add_out)$",
]
ALL_PATTERNS = [
    r"^transformer_blocks\.\d+\..+",
    r"^(img_in|txt_in|proj_out|norm_out\.linear|time_text_embed\..+)$",
]


def linear_shapes(config: dict | None = None) -> dict[str, tuple[int, int]]:
    c = dict(DEFAULT_CONFIG, **(config or {}))
    d = c["num_attention_heads"] * c["attention_head_dim"]
    mlp = int(d * c["mlp_ratio"])
    s = {
        "time_text_embed.timestep_embedder.linear_1": (256, d),
        "time_text_embed.timestep_embedder.linear_2": (d, d),
        "img_in": (c["in_channels"], d),
        "txt_in": (c["joint_attention_dim"], d),
        "norm_out.linear": (d, 2 * d),
        "proj_out": (d, c["patch_size"] ** 2 * c["out_channels"]),
    }
    if c.get("guidance_embeds"):
        s["time_text_embed.guidance_embedder.linear_1"] = (256, d)
        s["time_text_embed.guidance_embedder.linear_2"] = (d, d)
    for i in range(c["num_layers"]):
        p = f"transformer_blocks.{i}."
        for n in ("to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"):
            s[p + "attn." + n] = (d, d)
        for m in ("img_mod", "txt_mod"):
            s[p + m + ".1"] = (d, 6 * d)
        for m in ("img_mlp", "txt_mlp"):
            s[p + m + ".net.0.proj"] = (d, mlp)
            s[p + m + ".net.2"] = (mlp, d)
    return s


def targets(kind: str) -> list[str]:
    return {"attn": ATTN_PATTERNS, "all": ALL_PATTERNS}[kind]


def make_qwen_image_keymap(engine_linear_names: list[str]) -> KeyMap:
    return make_keymap(engine_linear_names)


def spec(config: dict | None = None) -> ModelSpec:
    return ModelSpec(MODEL, PIPELINE, linear_shapes(config))


def keymap(config: dict | None = None):
    return spec(config).keymap


def load(src, config: dict | None = None, **kw):
    """LoRA file/dict -> (canonical, report). Fails loud on unmapped keys or wrong shapes."""
    return load_adapter(spec(config), src, **kw)


def shapes_for(kind: str, config: dict | None = None):
    return select(linear_shapes(config), targets(kind))
