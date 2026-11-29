"""Kohya files (lora_down/lora_up + alpha, lora_unet_* underscore names) -> normalize().

normalize() already folds alpha/r for Kohya. The only extra step is mapping
underscore module names back to dotted engine names, which the per-model
keymaps do (ModelSpec.keymap). Files with fused BFL names need the model
keymap's diffusers conversion instead (see keymaps/flux2_klein.py).
"""
from __future__ import annotations

from .normalize import detect_format, normalize


def is_kohya(sd: dict) -> bool:
    try:
        return detect_format(sd) == "kohya"
    except ValueError:
        return False


def load_kohya(sd: dict, keymap, **kw):
    if not is_kohya(sd):
        raise ValueError("not a Kohya state dict (no .lora_down.weight keys)")
    return normalize(sd, keymap, **kw)
