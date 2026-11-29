"""DiT builders and synthetic per-step inputs for the step benchmarks.

Perf runs default to random weights from the real config: timing does not
depend on weight values and it skips a 41 GB download for Qwen-Image. K1
correctness always uses pretrained weights (tests/test_e2e.py).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from loramux.formats.keymaps import flux2_klein, qwen_image

# Embedded from memory (the HF repo is gated); the hub config is preferred when a token is set.
SD35_MEDIUM = dict(sample_size=128, patch_size=2, in_channels=16, num_layers=24, attention_head_dim=64,
                   num_attention_heads=24, joint_attention_dim=4096, caption_projection_dim=1536,
                   pooled_projection_dim=2048, out_channels=16, pos_embed_max_size=384,
                   dual_attention_layers=tuple(range(13)), qk_norm="rms_norm")

MODELS = {
    "qwen": dict(cls="QwenImageTransformer2DModel", repo=qwen_image.MODEL,
                 config=dict(qwen_image.DEFAULT_CONFIG, axes_dims_rope=(16, 56, 56), guidance_embeds=False),
                 txt_len=128, keymap=qwen_image),
    "klein": dict(cls="Flux2Transformer2DModel", repo=flux2_klein.MODEL,
                  config=dict(flux2_klein.DEFAULT_CONFIG, axes_dims_rope=(32, 32, 32, 32), rope_theta=2000,
                              eps=1e-6),
                  txt_len=512, keymap=flux2_klein),
    "sd35": dict(cls="SD3Transformer2DModel", repo="stabilityai/stable-diffusion-3.5-medium", config=SD35_MEDIUM,
                 txt_len=333, keymap=None),
}

TINY = {
    "qwen": dict(patch_size=2, in_channels=16, out_channels=4, num_layers=2, attention_head_dim=16,
                 num_attention_heads=2, joint_attention_dim=32, axes_dims_rope=(4, 6, 6), guidance_embeds=False),
    "klein": dict(patch_size=1, in_channels=16, num_layers=1, num_single_layers=1, attention_head_dim=16,
                  num_attention_heads=2, joint_attention_dim=32, timestep_guidance_channels=32, mlp_ratio=3.0,
                  axes_dims_rope=(4, 4, 4, 4), guidance_embeds=False),
    "sd35": dict(sample_size=16, patch_size=2, in_channels=4, num_layers=2, attention_head_dim=8,
                 num_attention_heads=2, joint_attention_dim=16, caption_projection_dim=16, pooled_projection_dim=8,
                 out_channels=4, pos_embed_max_size=16, dual_attention_layers=(0,), qk_norm="rms_norm"),
}
TINY_TXT = {"qwen": 8, "klein": 8, "sd35": 8}

# Linear targets for the synthetic perf sets ("attn" and "all").
SD35_TARGETS = {
    "attn": [r"transformer_blocks\.\d+\.attn2?\.(to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj|to_add_out)$"],
    "all": [r"transformer_blocks\.\d+\..+"],
}


def targets(model: str, kind: str) -> list[str]:
    if model == "sd35":
        return SD35_TARGETS[kind]
    if model == "toy":
        return {"attn": [r"attn_(img|txt)$"], "all": [r".*blocks\.\d+\..+"]}[kind]
    return MODELS[model]["keymap"].targets(kind)


def hub_config(model: str):
    """Real transformer config from the Hub, or the embedded one."""
    m = MODELS[model]
    try:
        import diffusers
        cfg = getattr(diffusers, m["cls"]).load_config(m["repo"], subfolder="transformer")
        return {k: v for k, v in cfg.items() if not k.startswith("_")}, "hub"
    except Exception as e:  # noqa: BLE001
        return dict(m["config"]), f"embedded ({type(e).__name__})"


def build_transformer(model: str, *, weights="random", smoke=False, device="cuda", dtype=torch.bfloat16):
    """Returns (module, info)."""
    if model == "toy":
        return ToyDiT().to(device, dtype).eval(), {"config_source": "toy"}
    import diffusers
    cls = getattr(diffusers, MODELS[model]["cls"])
    if weights == "pretrained" and not smoke:
        mdl = cls.from_pretrained(MODELS[model]["repo"], subfolder="transformer", torch_dtype=dtype).to(device)
        return mdl.eval(), {"config_source": "pretrained"}
    if smoke:
        cfg, src = dict(TINY[model]), "tiny"
    else:
        cfg, src = hub_config(model)
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device(device):
            mdl = cls.from_config(cfg)
    finally:
        torch.set_default_dtype(prev)
    return mdl.to(device, dtype).eval(), {"config_source": src}


def tokens_per_row(model: str, res: int, smoke=False) -> dict:
    side = res // 16 if model in ("qwen", "klein") else res // 8 // 2
    txt = TINY_TXT[model] if smoke else MODELS[model]["txt_len"] if model in MODELS else 8
    return {"img": side * side, "txt": txt}


def make_inputs(model: str, mdl, bs: int, res: int, *, device="cuda", dtype=torch.bfloat16, smoke=False,
                txt_len=None, seed=0) -> dict:
    g = torch.Generator(device="cpu").manual_seed(seed)
    cfg = getattr(mdl, "config", None)

    def rnd(*shape):
        return torch.randn(*shape, generator=g).to(device, dtype)

    t = torch.full((bs,), 0.5, device=device, dtype=dtype)
    if model == "toy":
        return dict(img=rnd(bs, (res // 16) ** 2, mdl.d), txt=rnd(bs, 8, mdl.d), t=t)
    L = txt_len or (TINY_TXT[model] if smoke else MODELS[model]["txt_len"])
    if model == "qwen":
        h = w = res // 16
        return dict(hidden_states=rnd(bs, h * w, cfg.in_channels), encoder_hidden_states=rnd(bs, L, cfg.joint_attention_dim),
                    encoder_hidden_states_mask=None, timestep=t, img_shapes=[[(1, h, w)]] * bs, return_dict=False)
    if model == "klein":
        from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline as P
        h = w = res // 16
        img_ids = P._prepare_latent_ids(torch.zeros(bs, 1, h, w)).to(device)
        txt_ids = P._prepare_text_ids(torch.zeros(bs, L, 1)).to(device)
        return dict(hidden_states=rnd(bs, h * w, cfg.in_channels), encoder_hidden_states=rnd(bs, L, cfg.joint_attention_dim),
                    timestep=t, img_ids=img_ids, txt_ids=txt_ids, guidance=None, return_dict=False)
    if model == "sd35":
        s = res // 8
        return dict(hidden_states=rnd(bs, cfg.in_channels, s, s), encoder_hidden_states=rnd(bs, L, cfg.joint_attention_dim),
                    pooled_projections=rnd(bs, cfg.pooled_projection_dim), timestep=t * 1000, return_dict=False)
    raise KeyError(model)


def run(mdl, inputs: dict):
    out = mdl(**inputs)
    return out if "img" in inputs else out[0]   # diffusers models return a tuple with return_dict=False


class ToyBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.mod = nn.Linear(d, 2 * d)
        self.attn_img, self.attn_txt = nn.Linear(d, d), nn.Linear(d, d)
        self.mlp_img = nn.Linear(d, d)

    def forward(self, img, txt, temb):
        sc, sh = self.mod(temb).chunk(2, dim=-1)
        img = img * (1 + sc[:, None]) + sh[:, None]
        q = self.attn_img(img)
        k = self.attn_txt(txt)
        a = torch.softmax(q @ k.transpose(1, 2) / q.shape[-1] ** 0.5, dim=-1) @ k
        return img + self.mlp_img(torch.tanh(a)), txt


class ToyDiT(nn.Module):
    """Two-stream toy with per-row modulation: inputs [B,N_img,d], [B,N_txt,d], [B]. CPU tests and smoke."""

    def __init__(self, d=32, n_blocks=2):
        super().__init__()
        self.d = d
        self.t_embed = nn.Linear(1, d)
        self.blocks = nn.ModuleList([ToyBlock(d) for _ in range(n_blocks)])
        self.proj_out = nn.Linear(d, d)

    def forward(self, img, txt, t):
        temb = torch.sin(self.t_embed(t[:, None].to(img.dtype)))
        for b in self.blocks:
            img, txt = b(img, txt, temb)
        return self.proj_out(img)
