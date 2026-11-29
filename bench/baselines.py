"""Loaders for the external baselines, each labelled with how it was obtained.

B2  vLLM-Omni diffusion LoRA layer apply() (in-place torch.addmm(out=)).
B5  vLLM Triton lora_shrink / lora_expand.
B6  SGLang-Diffusion _add_lora_delta_in_gemm.

Order of preference: real import > the function's source pulled out of the
installed package with ast (no package import, for when imports fail on
dependency drift) > a labelled reimplementation. The label is written to
every result row ('impl' column).
"""
from __future__ import annotations

import ast
import importlib.util
import types
from pathlib import Path

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------- helpers


def _pkg_dir(top: str) -> Path | None:
    spec = importlib.util.find_spec(top)   # top-level only: does not execute the package
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(list(spec.submodule_search_locations)[0])


def _ast_functions(path: Path, names: list[str], cls: str | None = None) -> dict:
    tree = ast.parse(path.read_text())
    body = tree.body
    if cls is not None:
        node = next((n for n in body if isinstance(n, ast.ClassDef) and n.name == cls), None)
        if node is None:
            raise LookupError(f"class {cls} not in {path}")
        body = node.body
    found = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
    if not found:
        raise LookupError(f"{names} not in {path}")
    for f in found:
        f.decorator_list = []
    mod = ast.Module(body=found, type_ignores=[])
    ns = {"torch": torch}
    exec(compile(ast.fix_missing_locations(mod), str(path), "exec"), ns)   # noqa: S102  (our pinned dependency's source)
    return {n: ns[n] for n in names if n in ns}


def _version(dist: str):
    try:
        from importlib import metadata
        return metadata.version(dist)
    except Exception:
        return None


# ---------------------------------------------------------------- B2 vLLM-Omni

class _Quant:
    """Stands in for vLLM's quant_method: unquantized F.linear."""

    def __init__(self, weight, bias):
        self.weight, self.bias = weight, bias

    def apply(self, layer, x, bias=None):
        return F.linear(x, self.weight, self.bias if bias is None else bias)


class _Fixed:
    """quant_method that returns a precomputed output view (per-group use)."""

    def __init__(self, out):
        self.out = out

    def apply(self, layer, x, bias=None):
        return self.out


_OMNI = None


def omni_layer_class():
    """(class, label). The class has apply(x, bias=None) computing base + LoRA delta."""
    global _OMNI
    if _OMNI is not None:
        return _OMNI
    errs = []
    for mod, name in (("vllm_omni.lora.layers.base_linear", "OmniBaseLinearLayerWithLoRA"),
                      ("vllm_omni.diffusion.lora.layers.base_linear", "DiffusionBaseLinearLayerWithLoRA")):
        try:
            m = __import__(mod, fromlist=[name])
            _OMNI = (getattr(m, name), f"import:{mod}.{name}@vllm-omni=={_version('vllm-omni')}")
            return _OMNI
        except Exception as e:  # noqa: BLE001
            errs.append(f"{mod}: {type(e).__name__}: {e}")
    d = _pkg_dir("vllm_omni")
    if d is not None:
        for rel, cls in (("lora/layers/base_linear.py", "OmniBaseLinearLayerWithLoRA"),
                         ("diffusion/lora/layers/base_linear.py", "DiffusionBaseLinearLayerWithLoRA")):
            p = d / rel
            if p.exists():
                try:
                    fns = _ast_functions(p, ["apply", "_add_lora_delta", "_base_output"], cls=cls)
                    C = type("OmniShim", (torch.nn.Module,), fns)
                    _OMNI = (C, f"ast:{rel}@vllm-omni=={_version('vllm-omni')} (import failed: {errs[-1][:120]})")
                    return _OMNI
                except Exception as e:  # noqa: BLE001
                    errs.append(f"ast {rel}: {e}")

    class OmniReimpl(torch.nn.Module):
        def apply(self, x, bias=None):
            out = self.base_layer.quant_method.apply(self.base_layer, x, bias)
            A = self.lora_a_stacked[0][0, 0]
            B = self.lora_b_stacked[0][0, 0]
            y = out.reshape(-1, out.shape[-1])
            buf = x.reshape(-1, x.shape[-1]) @ A.t()
            torch.addmm(y, buf, B.t(), out=y)
            return y.view(out.shape)

    _OMNI = (OmniReimpl, "REIMPLEMENTATION of vllm-omni 0.32 apply() (x@A.T then addmm(out=y)); "
                         f"import failed: {' | '.join(errs)[:300]}")
    return _OMNI


def make_omni_layer(weight, bias, A, B):
    """One vLLM-Omni wrapper layer around F.linear(weight, bias) with adapter (A[r,d_in], B[d_out,r])."""
    C, _ = omni_layer_class()
    layer = C.__new__(C)
    torch.nn.Module.__init__(layer)
    layer.base_layer = types.SimpleNamespace(quant_method=_Quant(weight, bias))
    layer.tp_size = 1
    layer.lora_config = types.SimpleNamespace(fully_sharded_loras=False)
    layer.lora_a_stacked = (A[None, None],)
    layer.lora_b_stacked = (B[None, None],)
    layer.output_slices = (B.shape[0],)
    layer._diffusion_lora_active_slices = (True,)
    layer._diffusion_lora_epilogue_scale = None
    return layer


def omni_apply_grouped(layer, y, x, segs, ab_views):
    """B2 applied per adapter group: their apply() on row views of a precomputed base output.

    segs: [(start, len)], ab_views: [(A[1,1,r,d_in], B[1,1,d_out,r])] per segment.
    """
    for (a, n), (A, B) in zip(segs, ab_views):
        layer.lora_a_stacked = (A,)
        layer.lora_b_stacked = (B,)
        layer.base_layer.quant_method = _Fixed(y[a:a + n])
        layer.apply(x[a:a + n])
    return y


class OmniLinear(torch.nn.Module):
    """nn.Linear replacement that runs the vLLM-Omni wrapper's apply() (single adapter)."""

    def __init__(self, base: torch.nn.Linear, A, B):
        super().__init__()
        self.base = base
        self.layer = make_omni_layer(base.weight, base.bias, A, B)

    def forward(self, x):
        return self.layer.apply(x)


# ---------------------------------------------------------------- B6 SGLang

_SGL = None


def sglang_in_gemm():
    """(fn(out, x, A, B, scale), label) for SGLang-Diffusion's in-GEMM LoRA delta."""
    global _SGL
    if _SGL is not None:
        return _SGL
    err = ""
    try:
        from sglang.multimodal_gen.runtime.layers.lora.linear import _add_lora_delta_in_gemm as fn
        _SGL = (fn, f"import:sglang.multimodal_gen.runtime.layers.lora.linear@sglang=={_version('sglang')}")
        return _SGL
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    d = _pkg_dir("sglang")
    p = d / "multimodal_gen/runtime/layers/lora/linear.py" if d else None
    if p is not None and p.exists():
        try:
            fn = _ast_functions(p, ["_add_lora_delta_in_gemm"])["_add_lora_delta_in_gemm"]
            _SGL = (fn, f"ast:multimodal_gen/runtime/layers/lora/linear.py@sglang=={_version('sglang')} "
                        f"(import failed: {err[:120]})")
            return _SGL
        except Exception as e:  # noqa: BLE001
            err += f" | ast: {e}"

    def fn(out, x, lora_A, lora_B, scale):
        out_2d = out.view(-1, out.shape[-1])
        hidden = x.reshape(-1, x.shape[-1]) @ lora_A.t()
        if scale != 1.0:
            hidden = hidden * scale
        out_2d.addmm_(hidden, lora_B.t())
        return out

    _SGL = (fn, f"REIMPLEMENTATION of sglang _add_lora_delta_in_gemm 2D path; import failed: {err[:300]}")
    return _SGL


# ---------------------------------------------------------------- B5 vLLM Triton ops

def vllm_lora_ops():
    """(shrink, expand, LoRAKernelMeta, label) or raises ImportError with the reason."""
    from vllm.lora.ops.triton_ops import LoRAKernelMeta, lora_expand, lora_shrink
    return lora_shrink, lora_expand, LoRAKernelMeta, f"import:vllm.lora.ops.triton_ops@vllm=={_version('vllm')}"


def vllm_meta_args(meta, n_tokens: int):
    import inspect
    if "specialize_active_lora" in inspect.signature(meta.meta_args).parameters:
        return meta.meta_args(n_tokens, specialize_active_lora=False)
    return meta.meta_args(n_tokens)
