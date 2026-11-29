"""Adapter payload benchmarks (HANDOFF 11.1, bars P1 and L4).

  --part sizes   bytes per adapter per model and target set from the real configs (CPU)
  --part p1      packed blob bytes vs the source .safetensors for real Hub adapters (CPU)
  --part l4      rank-32 attention-only adapter, pinned CPU -> GPU slot time and share of H2D bandwidth (GPU)

Blob size: loramux.blob if it exposes a writer, else the 11.1 layout computed
here (JSON header padded to 256 B, then per layer A[r,d_in] and B[d_out,r] in
bf16 at native rank, each section 256-B aligned). The 'blob_impl' column says which.

  python -m bench.payload_bench --part sizes,p1
  python -m bench.payload_bench --part l4
"""
from __future__ import annotations

import json
import os
import statistics
import tempfile
import time

import torch

from bench import timing
from bench.common import base_parser, csv_list, synth_adapter

ALIGN = 256
DEFAULT_ADAPTERS = {
    "klein": ["Limbicnation/pixel-art-lora:pytorch_lora_weights.safetensors",
              "Limbicnation/pixel-art-lora:pytorch_lora_weights.comfyui.safetensors",
              "Sawata97/flux2_4b_koni_animestyle:Flux_klein_4b_anime_Koni.safetensors",
              "mikkoph/mikkoani-klein4b:klein4b-mikkoani.safetensors"],
    "qwen": ["alfredplpl/qwen-image-modern-anime-lora:diffusers.safetensors",
             "alfredplpl/qwen-image-modern-anime-lora:lora.safetensors",
             "flymy-ai/qwen-image-realism-lora:flymy_realism.safetensors"],
}


def _al(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def packed_size_spec(canonical: dict, base_model="", elem=2) -> int:
    layers, off = [], 0
    for k, (a, b) in canonical.items():
        layers.append(dict(key=k, d_in=a.shape[1], d_out=b.shape[0], r=a.shape[0], offset_A=off,
                           offset_B=off + _al(a.numel() * elem)))
        off += _al(a.numel() * elem) + _al(b.numel() * elem)
    hdr = json.dumps(dict(base_model=base_model, dtype="bf16", r_max_bucket=None, composed=True, layers=layers,
                          sha256="0" * 64)).encode()
    return _al(len(hdr) + 8) + off


def packed_size(canonical: dict, base_model="") -> tuple[int, str]:
    try:
        from loramux import blob
        for name in ("write", "write_blob", "pack"):
            fn = getattr(blob, name, None)
            if fn is None:
                continue
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "a.lmx")
                try:
                    r = fn(p, canonical, base_model=base_model)
                except TypeError:
                    r = fn(p, canonical)
                path = r if isinstance(r, (str, os.PathLike)) and os.path.exists(r) else p
                return os.path.getsize(path), f"loramux.blob.{name}"
    except ImportError:
        pass
    return packed_size_spec(canonical, base_model), "spec-11.1 (computed in payload_bench)"


def part_sizes():
    from loramux.formats.keymaps import flux2_klein, qwen_image
    rows = []
    for name, km in (("qwen", qwen_image), ("klein", flux2_klein)):
        for kind in ("attn", "all"):
            sh = km.shapes_for(kind)
            per_rank = sum(di + do for di, do in sh.values()) * 2
            for r in (16, 32, 64):
                rows.append(dict(part="sizes", model=name, set=kind, rank=r, n_layers=len(sh),
                                 mb=per_rank * r / 1e6, slot_mb_r64=per_rank * 64 / 1e6,
                                 handoff_estimate_mb=(13.3 * r if name == "qwen" and kind == "all" else
                                                      0.44 * 13.3 * r if name == "qwen" else "")))
    return rows


def _hub_file(spec):
    from huggingface_hub import hf_hub_download
    repo, fn = spec.split(":", 1)
    return hf_hub_download(repo, fn)


def part_p1(models, adapters_arg):
    from loramux.formats.keymaps import get
    rows = []
    for m in models:
        km = get(m)
        specs = csv_list(adapters_arg) if adapters_arg else DEFAULT_ADAPTERS.get(m, [])
        for spec in specs:
            row = dict(part="p1", model=m, adapter=spec)
            try:
                path = _hub_file(spec) if ":" in spec and not os.path.exists(spec) else spec
                from safetensors import safe_open
                with safe_open(path, framework="pt") as f:
                    dts = {str(f.get_slice(k).get_dtype()) for k in list(f.keys())[:8]}
                canon, rep = km.load(path)
                size, impl = packed_size(canon, km.MODEL)
                src = os.path.getsize(path)
                row.update(source_bytes=src, source_dtypes="/".join(sorted(dts)), packed_bytes=size,
                           ratio=size / src, blob_impl=impl, matched=rep["matched"], total=rep["total"],
                           converted_by=rep["converted_by"], engine_coverage=rep["engine_coverage"],
                           ranks="/".join(sorted({str(a.shape[0]) for a, _ in canon.values()})))
            except Exception as e:  # noqa: BLE001  report, do not hide
                row.update(error=f"{type(e).__name__}: {str(e)[:300]}")
            rows.append(row)
    return rows


def part_l4(model, iters, rank=32):
    """Pinned CPU -> GPU slot for a rank-32 attention-only adapter. Bar: <= 10 ms and >= 70% of H2D bandwidth."""
    from loramux.formats.keymaps import get
    from loramux.integrations.diffusers import make_pool
    assert torch.cuda.is_available(), "l4 needs a GPU"
    shapes = get(model).shapes_for("attn")
    pool = make_pool(shapes, slots=1, r_max=64, device="cuda", dtype=torch.bfloat16)
    nbytes = sum(rank * (di + do) * 2 for di, do in shapes.values())
    for i in range(2):
        pool.register(f"a{i}", synth_adapter(shapes, rank, seed=i))
    # raw H2D bandwidth for the same byte count, one pinned buffer, one copy
    src = torch.empty(nbytes, dtype=torch.uint8).pin_memory()
    dst = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    bw = []
    for _ in range(iters + 3):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        dst.copy_(src, non_blocking=True)
        e.record()
        e.synchronize()
        bw.append(nbytes / (s.elapsed_time(e) / 1e3) / 1e9)
    bw = bw[3:]
    loads = []
    for it in range(iters + 3):
        key = f"a{it % 2}"           # 1 slot, alternate keys: every call is a miss
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ev = pool.ensure_resident(key)
        if ev is not None:
            ev.synchronize()
        else:
            torch.cuda.synchronize()
        loads.append((time.perf_counter() - t0) * 1e3)
    loads = loads[3:]
    med = statistics.median(loads)
    eff = nbytes / (med / 1e3) / 1e9
    h2d = statistics.median(bw)
    return [dict(part="l4", model=model, rank=rank, set="attn", bytes=nbytes, load_median_ms=med,
                 load_p90_ms=timing.percentile(loads, 90), h2d_gbps=h2d, effective_gbps=eff,
                 bw_share=eff / h2d, bar_ms=10.0, bar_share=0.7, passed=bool(med <= 10.0 and eff / h2d >= 0.7),
                 pool_stats=json.dumps(pool.stats(), default=str))]


def main(argv=None):
    p = base_parser(__doc__.split("\n")[0])
    p.add_argument("--part", default="sizes,p1")
    p.add_argument("--models", default="klein,qwen")
    p.add_argument("--adapters", default=None, help="comma list of repo:file or local paths")
    p.add_argument("--l4-model", default="qwen")
    args = p.parse_args(argv)
    parts = csv_list(args.part)
    rows = []
    if "sizes" in parts:
        rows += part_sizes()
    if "p1" in parts and not args.smoke:
        rows += part_p1(csv_list(args.models), args.adapters)
    if "l4" in parts:
        rows += part_l4(args.l4_model, 3 if args.smoke else args.iters)
    out = args.out or str(timing.results_dir() / ("payload" + ("_smoke" if args.smoke else "") + ".csv"))
    timing.write_rows(out, rows, timing.env_header(dict(bench="payload_bench", args=vars(args))))
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "pool_stats"})
    print(f"wrote {out}")
    return rows


if __name__ == "__main__":
    main()
