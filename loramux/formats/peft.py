"""PEFT adapter dirs (adapter_config.json + adapter_model.safetensors) -> normalize().

PEFT keeps alpha in the config, not in the tensors, so the plain normalize()
default (alpha = r) would be wrong for alpha != r. This wrapper injects the
per-module alpha from the config (alpha_pattern, rank_pattern, use_rslora).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch

from .normalize import normalize

_A = re.compile(r"^(.+)\.lora_A(?:\.[^.]+)?\.weight$")


def read_peft_dir(path) -> tuple[dict, dict]:
    p = Path(path)
    cfg = json.loads((p / "adapter_config.json").read_text())
    st = p / "adapter_model.safetensors"
    if st.exists():
        from safetensors.torch import load_file
        sd = load_file(str(st))
    else:
        sd = torch.load(p / "adapter_model.bin", map_location="cpu", weights_only=True)
    return sd, cfg


def peft_scale(module: str, r: int, cfg: dict) -> float:
    alpha = cfg.get("lora_alpha", r)
    for key, v in (cfg.get("alpha_pattern") or {}).items():
        if re.fullmatch(rf"(.*\.)?{key}", module):
            alpha = v
            break
    return alpha / (r ** 0.5) if cfg.get("use_rslora") else alpha / r


def with_alphas(sd: dict, cfg: dict) -> dict:
    """Copy of sd with '<module>.alpha' entries so normalize folds the PEFT scale."""
    out = {k: v for k, v in sd.items() if not k.endswith(".alpha")}
    for k, v in sd.items():
        m = _A.match(k)
        if m:
            r = v.shape[0]
            out[m[1] + ".alpha"] = torch.tensor(peft_scale(m[1], r, cfg) * r)
    return out


def load_peft(src, keymap, cfg: dict | None = None, **kw):
    """src: PEFT dir or state dict (then cfg is required for alpha != r)."""
    if isinstance(src, (str, Path)):
        sd, cfg = read_peft_dir(src)
    else:
        sd = src
    if cfg is not None:
        sd = with_alphas(sd, cfg)
    return normalize(sd, keymap, **kw)
