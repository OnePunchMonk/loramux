"""ComfyUI-style files: diffusers or Kohya keys under 'diffusion_model.' (or bare).

normalize() strips the 'diffusion_model.' prefix itself, so this is only a
detector plus a pass-through. Fused BFL names still need the model keymap.
"""
from __future__ import annotations

from .normalize import normalize


def is_comfy(sd: dict) -> bool:
    return any(k.startswith("diffusion_model.") for k in sd)


def load_comfy(sd: dict, keymap, **kw):
    return normalize(sd, keymap, **kw)
