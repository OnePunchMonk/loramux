# Architecture diagrams

These diagrams describe the proposed mixed-adapter diffusion path and how it maps onto this repository.

| Diagram | Use it for | Key implementation areas |
|---|---|---|
| [HLD](hld.png) · [editable](hld.excalidraw) | System boundary, request path, scheduler/pool/kernel responsibilities, and why mixed-adapter batching matters | `loramux/pool.py`, `loramux/layers.py`, `loramux/formats/`, `loramux/ops/`, `bench/serve_loop.py` |
| [LLD](lld.png) · [editable](lld.excalidraw) | One DiT linear layer: packed rows, per-request metadata, segmented LoRA math, pool tiers, and step-to-step residency | `loramux/context.py`, `loramux/layers.py`, `loramux/ops/`, `loramux/pool.py` |
| [Payload and latency](payload_latency.png) · [editable](payload_latency.excalidraw) | Adapter conversion/loading, overlap opportunities, and the latency fields used by the benchmarks | `loramux/blob.py`, `loramux/formats/`, `loramux/latency.py`, `bench/payload_bench.py` |

## How to read them

1. Start with the HLD to understand the boundary: adapter identity moves out of the batch key and into per-row metadata.
2. Use the LLD to follow one `MuxLinear` call. The base GEMM remains shared; LoRA rows take the segmented shrink and expand-add path, while `slot_id == -1` rows skip it.
3. Use the payload/latency view to reason about admission, asynchronous loading, and what must be measured before claiming a win.

## Design status

The diagrams are architecture and benchmark-plan artifacts. They do not, by themselves, claim that the kill-test bars have passed or that a serving-engine integration is complete. For current scope and acceptance criteria, see [`HANDOFF.md`](../HANDOFF.md), [`BENCH_CHECKLIST.md`](../BENCH_CHECKLIST.md), and [`TASKS.md`](../TASKS.md).

Where a diagram and the implementation differ, treat the code and tests as authoritative and update the diagram when the design settles.
