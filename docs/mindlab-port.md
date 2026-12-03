# Porting "zero-cost multi-LoRA serving" (Mind Lab) to diffusion models

Source: [Toward Zero-Cost Scaling of Multi-LoRA Serving on Causal Encoder–Decoder Models](https://www.mindlab.im/zh/updates/toward-zero-cost-scaling-of-multi-lora-serving-on-causal-encoder-decoder-models).
Their model is a causal encoder–decoder LLM; loramux serves diffusion transformers (DiTs). The ideas transfer
because the same structural fact holds in both: **the adapter never touches the part of the model whose output
can be cached and shared**.

| Mind Lab (LLM) | Diffusion (loramux) | Status |
|---|---|---|
| LoRA confined to the decoder; encoder + KV-writing projections frozen, so every cached KV byte is adapter-independent | LoRA targets only the DiT's linears; the text encoder (and VAE) carry zero adapter weight, so prompt embeddings are adapter-independent | already true by construction |
| One shared prefix-KV cache across all adapters (cache key drops the adapter namespace) | One shared prompt-embedding cache across all adapters: `TextEmbedCache` keyed by `(encoder_id, prompt, max_len)` only, wired into `bench/serve_loop.py` via `ServeLoop(text_cache=...)` and `loramux.textcache.encode_cached` | **added in this PR** |
| Prefill instances load zero adapter weight; prefill is disaggregated from decode | Text encoding ("prefill") never sees an adapter; with the shared cache, N requests that share a prompt but use different LoRAs encode it once | follows from the row above |
| Adapters that do hit the KV-producing path must not share cache entries | Requests whose adapter targets the text encoder bypass the cache (`textcache.bypass`, `cache_bypass_fn`) | already existed; now reachable from the serve loop |
| FusedMoL: per-token adapter slot, low-rank update computed inside the decode kernel; no per-token weight copy, no padded reduction | loramux's segmented/fused LoRA kernels: per-row slot from `BatchLoRAMeta`, `W·x` once for the batch plus each row's own `B·A` in place | already the core of the repo |
| Pointer-stable adapter planes at fixed addresses; in-place swap on load/unload, name→slot table on the host | `AdapterPool` arena: one stacked buffer per layer over S slots, `triton_scatter` writes a slot in place, LRU + refcounts, async H2D on a side stream | already the core of the repo |
| Batch key excludes the adapter; mixed-adapter decode steps | `mixed` policy in `bench/serve_loop.py`: one denoise step serves rows with any mix of slots | already existed |

What this PR adds concretely:

- `loramux/textcache.py`: `encode_cached(cache, encode_fn, keys, bypass_fn=...)` — encodes only cache misses and
  returns per-prompt results; the key never contains the adapter. `TextEmbedCache.contains` (stat-free peek) and
  `nbytes(None) == 0` so the simulator can use the real cache without tensors.
- `bench/serve_loop.py`: `ServeLoop(..., text_cache=..., text_encoder_id=..., cache_bypass_fn=...)`. Arriving
  requests' prompts go through the shared cache; the text-encode cost charged to the clock is for **misses
  only** (`CostModel.text(n_encoded)`), so a batch mixing 16 LoRAs over 5 distinct prompts pays for 5 encodes.
- `bench/sim/replay_sim.py`: `simulate(..., text_cache=...)` passthrough and a `text_per_prompt_ms` cost knob so
  the replay can price per-prompt encoding (the fixed per-call part is unchanged).
- Tests: `tests/test_sim.py::test_shared_prompt_cache_serves_every_adapter` shows one cache entry serving many
  adapters and a p50 latency win from cache hits; `tests/test_textcache.py` covers sharing and bypass.

Not ported (LLM-specific): disaggregated 1P:ND prefill/decode pools (diffusion has no KV cache; the text encoder
is the only prefill-like stage and it is already adapter-free), speculative-decoding verification loops for the
prompt tail, and expert (MoE) weight-plane locality — DiTs here are dense.
