"""FLUX.2 [klein] 4B (Flux2Transformer2DModel, diffusers 0.40.0) key map.

Engine keys are diffusers module names. Real Klein LoRAs ship in four layouts
(all seen on the Hub): diffusers PEFT with `transformer.` prefix, bare diffusers
names (ComfyUI export), ai-toolkit BFL names (`diffusion_model.double_blocks.*`,
fused img_attn.qkv) and Kohya BFL names (`lora_unet_double_blocks_*`). The BFL
layouts split a fused qkv LoRA into to_q/to_k/to_v, which only diffusers'
Flux2KleinPipeline.lora_state_dict does here. Without diffusers, only diffusers
names are accepted and anything else fails loud.

Note: diffusers itself drops bare (unprefixed) keys with a warning; we accept
them because they are unambiguous diffusers module names.
"""
from __future__ import annotations

from ._common import ModelSpec, load_adapter, select

MODEL = "black-forest-labs/FLUX.2-klein-4B"
PIPELINE = "Flux2KleinPipeline"
# transformer/config.json of black-forest-labs/FLUX.2-klein-4B (checked 2026-11-19)
DEFAULT_CONFIG = dict(patch_size=1, in_channels=128, out_channels=None, num_layers=5, num_single_layers=20,
                      attention_head_dim=128, num_attention_heads=24, joint_attention_dim=7680,
                      timestep_guidance_channels=256, mlp_ratio=3.0, guidance_embeds=False)

ATTN_PATTERNS = [
    r"^transformer_blocks\.\d+\.attn\.(to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj|to_add_out)$",
    # single-stream blocks fuse qkv with the MLP input; real "attention" LoRAs target both linears
    r"^single_transformer_blocks\.\d+\.attn\.(to_qkv_mlp_proj|to_out)$",
]
ALL_PATTERNS = [
    r"^transformer_blocks\.\d+\..+",
    r"^single_transformer_blocks\.\d+\..+",
    r"^(double_stream_modulation_img|double_stream_modulation_txt|single_stream_modulation)\.linear$",
]


def linear_shapes(config: dict | None = None) -> dict[str, tuple[int, int]]:
    c = dict(DEFAULT_CONFIG, **(config or {}))
    d = c["num_attention_heads"] * c["attention_head_dim"]
    out_ch = c.get("out_channels") or c["in_channels"]
    mlp = int(d * c["mlp_ratio"])
    tg = c["timestep_guidance_channels"]
    s = {
        "x_embedder": (c["in_channels"], d),
        "context_embedder": (c["joint_attention_dim"], d),
        "time_guidance_embed.timestep_embedder.linear_1": (tg, d),
        "time_guidance_embed.timestep_embedder.linear_2": (d, d),
        "double_stream_modulation_img.linear": (d, d * 3 * 2),
        "double_stream_modulation_txt.linear": (d, d * 3 * 2),
        "single_stream_modulation.linear": (d, d * 3),
        "norm_out.linear": (d, 2 * d),
        "proj_out": (d, c["patch_size"] ** 2 * out_ch),
    }
    if c.get("guidance_embeds"):
        s["time_guidance_embed.guidance_embedder.linear_1"] = (tg, d)
        s["time_guidance_embed.guidance_embedder.linear_2"] = (d, d)
    for i in range(c["num_layers"]):
        p = f"transformer_blocks.{i}."
        for n in ("to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"):
            s[p + "attn." + n] = (d, d)
        for ff in ("ff", "ff_context"):
            s[p + f"{ff}.linear_in"] = (d, 2 * mlp)
            s[p + f"{ff}.linear_out"] = (mlp, d)
    for i in range(c["num_single_layers"]):
        p = f"single_transformer_blocks.{i}.attn."
        s[p + "to_qkv_mlp_proj"] = (d, 3 * d + 2 * mlp)
        s[p + "to_out"] = (d + mlp, d)
    return s


def targets(kind: str) -> list[str]:
    return {"attn": ATTN_PATTERNS, "all": ALL_PATTERNS}[kind]


def _fallback(sd: dict) -> dict:
    bfl = [k for k in sd if "double_blocks" in k or "single_blocks" in k]
    if bfl:
        raise NotImplementedError(
            f"BFL-layout Flux2 LoRA keys (e.g. {bfl[0]}) need diffusers==0.40.0 for the fused qkv split")
    if any(".lora_down.weight" in k for k in sd):
        return sd     # Kohya with diffusers names: normalize folds alpha itself
    return sd


def spec(config: dict | None = None) -> ModelSpec:
    return ModelSpec(MODEL, PIPELINE, linear_shapes(config), fallback_convert=_fallback)


def keymap(config: dict | None = None):
    return spec(config).keymap


def load(src, config: dict | None = None, **kw):
    """LoRA file/dict -> (canonical, report). Fails loud on unmapped keys or wrong shapes."""
    return load_adapter(spec(config), src, **kw)


def shapes_for(kind: str, config: dict | None = None):
    return select(linear_shapes(config), targets(kind))
