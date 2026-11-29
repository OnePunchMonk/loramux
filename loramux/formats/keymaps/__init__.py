"""Per-model key maps. Engine keys are diffusers module names (Phase 1 engine)."""
from . import flux2_klein, qwen_image

MODELS = {"qwen": qwen_image, "qwen_image": qwen_image, "klein": flux2_klein, "flux2_klein": flux2_klein}


def get(name: str):
    try:
        return MODELS[name]
    except KeyError:
        raise KeyError(f"no keymap for {name!r}; have {sorted(MODELS)}") from None
