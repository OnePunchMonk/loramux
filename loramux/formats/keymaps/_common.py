"""Shared keymap machinery: diffusers-exact conversion, alpha semantics, fail-loud validation.

Each model keymap supplies its engine linear names and shapes (diffusers module
names, since the Phase 1 engine is diffusers) and the diffusers pipeline class
whose `lora_state_dict` does the format conversion. Conversion goes through
diffusers when it is installed, so key mapping and alpha folding match what
diffusers itself loads (K1c compares against diffusers).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch

from ..normalize import normalize

_STRIP = ("base_model.model.", "diffusion_model.", "transformer.")


@dataclass
class ModelSpec:
    name: str                      # HF repo id of the base model
    pipeline_cls: str              # diffusers pipeline class with a lora_state_dict classmethod
    shapes: dict[str, tuple[int, int]]   # engine linear name -> (d_in, d_out)
    fallback_convert: Callable[[dict], dict] | None = None
    aliases: dict[str, str] = field(default_factory=dict)  # underscore form -> dotted

    def __post_init__(self):
        self.aliases = {k.replace(".", "_"): k for k in self.shapes}

    def keymap(self, mod: str):
        """Module name from a LoRA file -> engine key, or None (normalize then raises)."""
        m = mod
        changed = True
        while changed:
            changed = False
            for p in _STRIP + ("lora_unet_",):
                if m.startswith(p):
                    m, changed = m[len(p):], True
        if m in self.shapes:
            return m
        return self.aliases.get(m)


def read_lora(src) -> tuple[dict, dict | None]:
    """Path (.safetensors file or PEFT dir) or dict -> (state_dict, metadata or None)."""
    if isinstance(src, dict):
        return dict(src), None
    p = Path(src)
    if p.is_dir():
        from ..peft import read_peft_dir
        return read_peft_dir(p)
    from safetensors import safe_open
    from safetensors.torch import load_file
    sd = load_file(str(p))
    with safe_open(str(p), framework="pt") as f:
        meta = f.metadata() or {}
    return sd, meta


def adapter_metadata(meta: dict | None, prefix="transformer") -> dict | None:
    """diffusers stores the PEFT LoraConfig as JSON under 'lora_adapter_metadata'."""
    if not meta:
        return None
    raw = meta.get("lora_adapter_metadata") if isinstance(meta, dict) else None
    if raw is None and isinstance(meta, dict) and ("lora_alpha" in meta or "r" in meta):
        cfg = meta                                    # already a parsed PEFT config (PEFT dir)
    elif raw is None:
        return None
    else:
        cfg = json.loads(raw) if isinstance(raw, str) else raw
    pre = prefix + "."
    if any(k.startswith(pre) for k in cfg):
        cfg = {k[len(pre):]: v for k, v in cfg.items() if k.startswith(pre)}
    return cfg


def _pattern_get(patterns: dict, module: str, default):
    # PEFT semantics: key matches if module == key or module ends with "." + key (regex allowed).
    for key, v in (patterns or {}).items():
        if re.fullmatch(rf"(.*\.)?{key}", module):
            return v
    return default


def module_scale(module: str, r: int, cfg: dict | None) -> float:
    """Effective alpha/r for one module, as diffusers/PEFT would apply it."""
    if not cfg:
        return 1.0      # diffusers 0.40: no metadata, no network alphas -> alpha == rank per module
    alpha = _pattern_get(cfg.get("alpha_pattern"), module, cfg.get("lora_alpha", r))
    if cfg.get("use_rslora"):
        return float(alpha) / (r ** 0.5)
    return float(alpha) / r


def to_peft_names(sd: dict) -> dict:
    """lora.down/lora.up -> lora_A/lora_B (diffusers convert_unet_state_dict_to_peft)."""
    out = {}
    for k, v in sd.items():
        k2 = k.replace(".lora.down.weight", ".lora_A.weight").replace(".lora.up.weight", ".lora_B.weight")
        k2 = k2.replace(".lora_linear_layer.down.weight", ".lora_A.weight").replace(
            ".lora_linear_layer.up.weight", ".lora_B.weight")
        out[k2] = v
    return out


def diffusers_convert(spec: ModelSpec, sd: dict) -> dict:
    import diffusers
    cls = getattr(diffusers, spec.pipeline_cls)
    return cls.lora_state_dict(dict(sd))


def load_adapter(spec: ModelSpec, src, *, use_diffusers: str | bool = "auto", rank_cap: int | None = None,
                 check_shapes: bool = True):
    """Any supported LoRA file -> (canonical {engine_key: (A, B)}, report). Raises on anything unmapped."""
    sd, meta = read_lora(src)
    if any("dora_scale" in k or "lora_magnitude_vector" in k for k in sd):
        raise ValueError("DoRA adapters are not supported in v1")
    if any(k.endswith((".hada_w1_a", ".lokr_w1")) or ".hada_" in k or ".lokr_" in k for k in sd):
        raise ValueError("LoHa/LoKr adapters are not supported in v1")
    te = [k for k in sd if k.startswith(("text_encoder", "lora_te"))]
    if te:
        raise ValueError(f"text-encoder LoRA keys are out of scope for v1, e.g. {te[:3]}")
    converted_by = "none"
    if use_diffusers:
        try:
            sd = diffusers_convert(spec, sd)
            converted_by = "diffusers"
        except ImportError:
            if use_diffusers is True:
                raise
    if converted_by == "none" and spec.fallback_convert is not None:
        sd = spec.fallback_convert(sd)
        converted_by = "fallback"
    sd = to_peft_names(sd)
    cfg = adapter_metadata(meta)
    # Inject per-module alpha so normalize's alpha/r fold equals the diffusers/PEFT scale.
    mods = {}
    for k, v in sd.items():
        m = re.match(r"^(.+)\.lora_A(?:\.[^.]+)?\.weight$", k)
        if m:
            mods[m[1]] = v.shape[0]
    has_kohya = any(".lora_down.weight" in k for k in sd)
    if not has_kohya:
        sd = {k: v for k, v in sd.items() if not k.endswith(".alpha")}   # diffusers ignores these for A/B files
        for mod, r in mods.items():
            short = spec.keymap(mod) or mod
            sd[mod + ".alpha"] = torch.tensor(module_scale(short, r, cfg) * r)
    canon, rep = normalize(sd, spec.keymap, rank_cap=rank_cap)
    if check_shapes:
        bad = []
        for k, (a, b) in canon.items():
            di, do = spec.shapes[k]
            if a.shape[1] != di or b.shape[0] != do or a.shape[0] != b.shape[1]:
                bad.append((k, tuple(a.shape), tuple(b.shape), (di, do)))
        if bad:
            raise ValueError(f"{len(bad)} modules have shapes that do not match {spec.name}, e.g. {bad[:3]}")
    rep.update(model=spec.name, converted_by=converted_by, engine_modules=len(spec.shapes),
               engine_coverage=len(canon) / max(1, len(spec.shapes)), has_metadata=cfg is not None)
    return canon, rep


def select(shapes: dict, patterns: list[str]) -> dict:
    pats = [re.compile(p) for p in patterns]
    return {k: v for k, v in shapes.items() if any(p.search(k) for p in pats)}
