"""GPU adapter pool: S slots of stacked (A, B) per layer, a CPU tier, a disk tier, LRU eviction, refcounts.

Storage
  One flat arena holds every slot. Per layer: A [S, R, d_in] and B [S, d_out, R] (views).
  Layers that read the same input can be declared as a group; their A rows sit side by side
  ([S, sum R, d_in]) so one grouped shrink serves all of them (HANDOFF 3.4).
  ranks [L + G, S] int32: live rank per layer and slot, then one row per group holding the group's
  live extent. Rows / cols at index >= rank are kept at zero (the scatter clears what the previous
  occupant left), so readers that ignore rank still see zeros.

Load path on CUDA (HANDOFF 3.8, 11.1, 11.4 items 1-2)
  CPU tier: each adapter is one pinned blob [descriptor | payload], payload = the .lmx payload.
  ensure_resident() writes the slot-specific descriptor into the blob head, then on a side stream:
  one non_blocking copy into a GPU staging buffer, one scatter launch into every layer's slot
  rows, one event. Nothing blocks the host. Disk tier: a worker thread mmaps the .lmx and does one
  memcpy into a pinned buffer (promoted into the CPU tier when it fits, else a reusable pinned
  staging ring), then the same H2D + scatter.
  The scatter waits (GPU-side) for the last compute that used the slot: release() records an event.

On a CPU device everything runs synchronously with torch ops, so the CPU tests cover the same
descriptor logic the kernel uses.
"""
from __future__ import annotations
import logging
import threading
import time
from collections import Counter, OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch

from . import blob as lmx
from .ops._common import rank_block
from .ops.torch_ref import scatter_ref_

log = logging.getLogger("loramux.pool")

try:
    from .ops.triton_scatter import scatter_blob_ as _scatter_triton
    _HAVE_TRITON_SCATTER = True
except Exception:
    _HAVE_TRITON_SCATTER = False

_ALIGN_EL = 128          # arena alignment in elements
_DESC_COLS = 4           # src_a, src_b, r_new, r_clear
_LAYER_COLS = 8          # a_off, a_slot_stride, b_off, b_slot_stride, d_in, d_out, R, pad


def _al(n, a=_ALIGN_EL):
    return (n + a - 1) // a * a


class PoolFullError(RuntimeError):
    """No slot can be freed: every resident adapter is in use, pinned, or still loading."""


class HostHandle:
    """Load handle of a CPU pool. Loads there finish synchronously."""

    def __init__(self, key, slot, source):
        self.key, self.slot, self.source = key, slot, source   # source: cpu | disk
        self.error = None
        self.nbytes = 0

    def query(self) -> bool:
        return True

    def synchronize(self):
        pass

    def wait(self, stream=None):
        pass


class LoadHandle(torch.cuda.Event):
    """CUDA load handle, returned by ensure_resident(). It is the CUDA event recorded after the
    scatter, so stream.wait_event(h), h.query() and h.synchronize() work like any torch.cuda.Event.
    query() also stays False until a disk read has been enqueued; it never blocks."""

    def __new__(cls, key, slot, source):
        return super().__new__(cls)

    def __init__(self, key, slot, source):
        self.key, self.slot, self.source = key, slot, source   # source: cpu | disk
        self.timing = None         # 4 timing events: h2d start/end, scatter start/end
        self.error = None
        self.nbytes = 0
        self.t_issue = time.perf_counter()
        self._enqueued = threading.Event()
        self._done = False

    def query(self) -> bool:
        if self._done:
            return True
        if self.error is not None:
            raise self.error
        if not self._enqueued.is_set():
            return False
        self._done = super().query()
        return self._done

    def synchronize(self):
        self._enqueued.wait()
        if self.error is not None:
            raise self.error
        super().synchronize()
        self._done = True

    def wait(self, stream=None):
        """GPU-side wait (what stream.wait_event calls). Blocks the host only while a disk read
        has not been enqueued yet, since waiting on an unrecorded event would be a no-op."""
        if self._done:
            return
        self._enqueued.wait()
        if self.error is not None:
            raise self.error
        super().wait(stream)


@dataclass
class _Entry:
    key: str
    rows_r: np.ndarray          # int64 [L+G]: rank per pool row (layers, then group extents)
    src_a: np.ndarray           # int64 [L]: element offset of A in the payload
    src_b: np.ndarray           # int64 [L]
    payload_bytes: int
    desc_bytes: int
    host: torch.Tensor | None = None   # CPU tier blob, uint8 [desc_bytes + payload_bytes]
    path: str | None = None            # .lmx backing file (disk tier)
    cpu_pinned: bool = False
    gpu_pinned: bool = False
    last_use: int = 0

    @property
    def nbytes(self):
        return self.desc_bytes + self.payload_bytes


class _Lane:
    """A side stream plus its GPU staging buffer."""

    def __init__(self, device):
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.buf = None

    def get(self, nbytes):
        if self.buf is None or self.buf.numel() < nbytes:
            # Allocated on the lane stream, so the caching allocator orders reuse after queued copies.
            with torch.cuda.stream(self.stream):
                self.buf = torch.empty(lmx.align(nbytes, 1 << 20), dtype=torch.uint8, device=self.device)
        return self.buf


class _RingBuf:
    def __init__(self):
        self.lock = threading.Lock()
        self.buf = None
        self.event = None


class AdapterPool:
    """S GPU slots of stacked (A, B) per layer, a CPU tier and a disk tier, LRU eviction, refcounts.

    Canonical adapter: {layer_key: (A[r, d_in], B[d_out, r])}, alpha/r already folded into B.

    layer_shapes: {layer_key: (d_in, d_out)} in engine order.
    r_max: int, or {layer_key: int} (e.g. a fused QKV layer needs 3r).
    cpu_capacity_bytes: CPU tier budget. Only adapters with a .lmx backing file can be dropped from it.
    groups: lists of layer keys that read the same input (same d_in), e.g. (to_q, to_k, to_v).
    lanes: side streams (each with a GPU staging buffer) for concurrent loads.
    ring: pinned staging buffers for disk loads that do not fit the CPU tier.
    disk_workers: threads for disk reads (default 1 on CUDA, 0 = synchronous on CPU).
    window: number of recent requests used for popularity counts.
    """

    def __init__(self, layer_shapes: dict, slots: int, r_max, cpu_capacity_bytes: int | None = None,
                 device="cuda", dtype=torch.bfloat16, *, groups=None, lanes: int = 2, ring: int = 2,
                 disk_workers: int | None = None, window: int = 4096):
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        if self.cuda and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.layer_shapes = {k: (int(a), int(b)) for k, (a, b) in layer_shapes.items()}
        self.keys = list(self.layer_shapes)
        self.S, self.dtype = int(slots), dtype
        self.r_max = r_max
        self._R = {k: int(r_max[k] if isinstance(r_max, dict) else r_max) for k in self.keys}
        self._el = torch.empty((), dtype=dtype).element_size()
        self.cpu_capacity_bytes = cpu_capacity_bytes
        self._build_storage(groups or [])

        # residency state (main thread only)
        self._entries: dict[str, _Entry] = {}
        self.slot_of: dict[str, int] = {}
        self.lru: OrderedDict[str, None] = OrderedDict()      # resident keys, oldest first
        self.refs: dict[str, int] = {}
        self.free = list(range(self.S))
        self._handles: dict[str, LoadHandle] = {}
        self._slot_r = np.zeros((self.S, self.n_rows), dtype=np.int64)   # host copy of ranks
        self._slot_dirty = np.zeros((self.S, self.n_rows), dtype=np.int64)
        self._slot_h = [None] * self.S                                    # last load into each slot
        self._acquired = [False] * self.S
        self._free_ev: dict[int, object] = {}
        self._tick = 0
        self._cpu_bytes = 0

        # stats
        self.hits = self.misses = self.evictions = self.cpu_evictions = 0
        self.h2d_bytes = self.disk_bytes = 0
        self.h2d_ms = self.scatter_ms = self.disk_read_ms = 0.0
        self.loads = Counter()
        self.load_log: deque = deque(maxlen=1024)
        self._timing_pending: list[LoadHandle] = []

        # popularity (HANDOFF 11.4 item 3)
        self._win_cap = int(window)
        self._win: deque = deque()
        self._freq: Counter = Counter()
        self._co: Counter = Counter()

        # copy machinery
        self._lock = threading.Lock()
        self._lanes = [_Lane(self.device) for _ in range(max(1, lanes))] if self.cuda else []
        self._lane_rr = 0
        if disk_workers is None:
            disk_workers = 1 if self.cuda else 0
        self._ring = [_RingBuf() for _ in range(max(int(ring), disk_workers, 1))]
        self._ring_rr = 0
        self._workers = ThreadPoolExecutor(disk_workers, thread_name_prefix="loramux-disk") if disk_workers else None
        self._use_triton = self.cuda and _HAVE_TRITON_SCATTER and dtype in (torch.bfloat16, torch.float16)
        log.info("AdapterPool: %d layers, %d groups, %d slots, %.1f MB per slot, %.1f MB total on %s",
                 len(self.keys), len(self.groups), self.S, self.slot_bytes / 2**20,
                 self.arena.numel() * self._el / 2**20, self.device)

    # storage layout

    def _build_storage(self, groups):
        S, R, shapes = self.S, self._R, self.layer_shapes
        self.groups = [tuple(g) for g in groups]
        seen = set()
        for g in self.groups:
            for m in g:
                if m not in shapes:
                    raise KeyError(f"group member {m} is not a pool layer")
                if m in seen:
                    raise ValueError(f"{m} is in two groups")
                seen.add(m)
            if len({shapes[m][0] for m in g}) != 1:
                raise ValueError(f"group {g}: members must share d_in")
        L, G = len(self.keys), len(self.groups)
        self.n_layers, self.n_rows = L, L + G
        off = 0

        def take(n):
            nonlocal off
            o = _al(off)
            off = o + n
            return o

        a_info, self._group_of, g_info = {}, {}, []
        for gid, g in enumerate(self.groups):
            d_in, rg = shapes[g[0]][0], sum(R[m] for m in g)
            o = take(S * rg * d_in)
            col = 0
            for idx, m in enumerate(g):
                a_info[m] = (o + col * d_in, rg * d_in)
                self._group_of[m] = (gid, idx, col)
                col += R[m]
            g_info.append((o, rg, d_in))
        for k in self.keys:
            if k not in a_info:
                d_in = shapes[k][0]
                a_info[k] = (take(S * R[k] * d_in), R[k] * d_in)
        b_info = {k: (take(S * shapes[k][1] * R[k]), shapes[k][1] * R[k]) for k in self.keys}
        self.arena = torch.zeros(_al(off), dtype=self.dtype, device=self.device)
        self.ranks = torch.zeros(self.n_rows, S, dtype=torch.int32, device=self.device)
        self.A, self.B, self._rank_view = {}, {}, {}
        lt = np.zeros((self.n_rows, _LAYER_COLS), dtype=np.int64)
        for i, k in enumerate(self.keys):
            (d_in, d_out), r = shapes[k], R[k]
            (ao, ass), (bo, bss) = a_info[k], b_info[k]
            self.A[k] = self.arena.as_strided((S, r, d_in), (ass, d_in, 1), ao)
            self.B[k] = self.arena.as_strided((S, d_out, r), (bss, r, 1), bo)
            self._rank_view[k] = self.ranks[i]
            lt[i] = (ao, ass, bo, bss, d_in, d_out, r, 0)
        self._gA = [self.arena.as_strided((S, rg, d_in), (rg * d_in, d_in, 1), o) for o, rg, d_in in g_info]
        self._grank = [self.ranks[L + gid] for gid in range(G)]
        self._row = {k: i for i, k in enumerate(self.keys)}
        self._layer_table_np = lt
        self.layer_table = torch.from_numpy(lt).to(self.device)
        self._bc = rank_block(max(R.values(), default=16))
        self.desc_bytes = lmx.align(self.n_rows * _DESC_COLS * 8)

    @property
    def slot_bytes(self) -> int:
        return sum(self._R[k] * (di + do) * self._el for k, (di, do) in self.layer_shapes.items())

    def memory_report(self) -> dict:
        return dict(slots=self.S, slot_bytes=self.slot_bytes, arena_bytes=self.arena.numel() * self._el,
                    staging_bytes=sum(l.buf.numel() for l in self._lanes if l.buf is not None),
                    cpu_tier_bytes=self._cpu_bytes)

    # views used by MuxLinear

    def has_layer(self, k) -> bool:
        return k in self.A

    def buffers(self, k):
        """(A [S, R, d_in], B [S, d_out, R], rank [S] int32) for one layer."""
        return self.A[k], self.B[k], self._rank_view[k]

    def group_of(self, k):
        """(group id, index in group, first Z column) or None."""
        return self._group_of.get(k)

    def group_buffers(self, gid):
        """(grouped A [S, sum R, d_in], group extent [S] int32)."""
        return self._gA[gid], self._grank[gid]

    # registration

    def _entry_from_layers(self, key, layers) -> _Entry:
        rows_r = np.zeros(self.n_rows, dtype=np.int64)
        src_a = np.zeros(self.n_layers, dtype=np.int64)
        src_b = np.zeros(self.n_layers, dtype=np.int64)
        payload = 0
        for li in layers:
            k = li["key"]
            if k not in self._row:
                raise KeyError(f"adapter {key}: unknown layer {k}")
            d_in, d_out = self.layer_shapes[k]
            if (li["d_in"], li["d_out"]) != (d_in, d_out):
                raise ValueError(f"adapter {key}: {k} is {li['d_in']}->{li['d_out']}, pool has {d_in}->{d_out}")
            if li["r"] > self._R[k]:
                raise ValueError(f"adapter {key}: rank {li['r']} > r_max {self._R[k]} at {k}")
            i = self._row[k]
            rows_r[i], src_a[i], src_b[i] = li["r"], li["offset_A"] // self._el, li["offset_B"] // self._el
            payload = max(payload, li["offset_B"] + li["d_out"] * li["r"] * self._el)
        for gid, g in enumerate(self.groups):
            ext = 0
            for m in g:
                r = rows_r[self._row[m]]
                if r > 0:
                    ext = max(ext, self._group_of[m][2] + r)
            rows_r[self.n_layers + gid] = ext
        return _Entry(key, rows_r, src_a, src_b, lmx.align(payload), self.desc_bytes)

    def _alloc_host(self, nbytes):
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=self.cuda)

    def _check_new(self, key):
        """Re-registering replaces the CPU / disk copy. An unused resident copy is dropped so the
        next use loads the new content; one in use stays until it is evicted."""
        if key in self.slot_of:
            if not self._settled(self._handles[key]):
                raise ValueError(f"{key} is still loading; cannot re-register it")
            if self.refs.get(key, 0) == 0:
                self._drop(key)
                self.evictions += 1
        old = self._entries.pop(key, None)
        if old is not None and old.host is not None:
            self._cpu_bytes -= old.nbytes
        return old

    def register(self, key: str, tensors: dict, *, cpu_pin: bool = False) -> None:
        """Put an adapter in the CPU tier as one (pinned) blob."""
        items = []
        for k, (a, b) in tensors.items():
            if k not in self._row:
                raise KeyError(f"adapter {key}: unknown layer {k}")
            d_in, d_out = self.layer_shapes[k]
            r = a.shape[0]
            if a.dim() != 2 or b.dim() != 2 or a.shape[1] != d_in or tuple(b.shape) != (d_out, r):
                raise ValueError(f"adapter {key}: {k} has A{tuple(a.shape)} B{tuple(b.shape)}, "
                                 f"pool layer is {d_in}->{d_out}")
            if r > self._R[k]:
                raise ValueError(f"adapter {key}: rank {r} > r_max {self._R[k]} at {k}")
            items.append((k, d_in, d_out, r))
        order = {k: i for i, k in enumerate(self.keys)}
        items.sort(key=lambda it: order[it[0]])
        layers, _ = lmx.layout(items, self._el)
        e = self._entry_from_layers(key, layers)
        old = self._check_new(key)
        self._cpu_make_room(e.nbytes)
        e.host = self._alloc_host(e.nbytes)
        lmx.pack_into(e.host[e.desc_bytes:], layers, tensors, self.dtype)
        e.cpu_pinned = cpu_pin or (old is not None and old.cpu_pinned)
        e.gpu_pinned = old is not None and old.gpu_pinned
        self._entries[key] = e
        self._cpu_bytes += e.nbytes

    def register_lmx(self, key: str, path, *, keep_cpu: bool = True) -> None:
        """Register from a .lmx file. keep_cpu=False leaves it on disk until first use."""
        with lmx.LmxFile(path) as f:
            if f.dtype != self.dtype:
                tensors = f.tensors(copy=True)
                self.register(key, tensors)
                self._entries[key].path = str(path)
                return
            e = self._entry_from_layers(key, f.header["layers"])
            if e.payload_bytes > f.payload_bytes:
                raise ValueError(f"{path}: payload shorter than its layer table")
            old = self._check_new(key)
            if old is not None:
                e.cpu_pinned, e.gpu_pinned = old.cpu_pinned, old.gpu_pinned
            e.path = str(path)
            if keep_cpu and self._cpu_make_room(e.nbytes):
                e.host = self._alloc_host(e.nbytes)
                e.host[e.desc_bytes:e.nbytes].copy_(f.payload[:e.payload_bytes])   # one memcpy
                self._cpu_bytes += e.nbytes
            self._entries[key] = e

    def register_composite(self, items) -> str:
        """Multi-LoRA request -> one composite adapter (HANDOFF 3.3), cached under composite_key(items).
        items: [(adapter_key, strength)]. Strengths are folded in; use scale 1.0 at runtime."""
        from .formats.normalize import compose_multi
        ck = composite_key(items)
        if ck in self._entries:
            return ck
        per = {}
        for key, s in items:
            for k, (a, b) in self.host_tensors(key).items():
                per.setdefault(k, []).append((a.float(), b.float(), float(s)))
        self.register(ck, {k: compose_multi(v) for k, v in per.items()})
        return ck

    def host_tensors(self, key) -> dict:
        """{layer: (A[r, d_in], B[d_out, r])} read back from the CPU blob or the .lmx file (copies)."""
        e = self._entries[key]
        if e.host is None:
            return lmx.load(e.path)[0]
        out = {}
        pay = e.host[e.desc_bytes:]
        for k, i in self._row.items():
            r = int(e.rows_r[i])
            if r == 0:
                continue
            d_in, d_out = self.layer_shapes[k]
            a = pay[int(e.src_a[i]) * self._el:].view(self.dtype)[:r * d_in].view(r, d_in)
            b = pay[int(e.src_b[i]) * self._el:].view(self.dtype)[:d_out * r].view(d_out, r)
            out[k] = (a.clone(), b.clone())
        return out

    def registered(self, key) -> bool:
        return key in self._entries

    # CPU tier

    def _cpu_make_room(self, nbytes) -> bool:
        """Free CPU tier space by dropping LRU disk-backed blobs. Returns False if it cannot fit."""
        cap = self.cpu_capacity_bytes
        if cap is None:
            return True
        if self._cpu_bytes + nbytes <= cap:
            return True
        cands = sorted((e for e in self._entries.values()
                        if e.host is not None and e.path is not None and not e.cpu_pinned
                        and self._loaded(e.key)), key=lambda e: e.last_use)
        for e in cands:
            e.host = None
            self._cpu_bytes -= e.nbytes
            self.cpu_evictions += 1
            if self._cpu_bytes + nbytes <= cap:
                return True
        return False

    @staticmethod
    def _settled(h) -> bool:
        """Load finished, successfully or not. Never raises."""
        return h is None or h.error is not None or h.query()

    def _loaded(self, key) -> bool:
        return self._settled(self._handles.get(key))

    def _check(self, key):
        """Raise a failed load's error once, and drop the key so it can be retried."""
        h = self._handles.get(key)
        if h is not None and h.error is not None:
            self._drop(key)
            raise h.error

    def _drop(self, key):
        slot = self.slot_of.pop(key)
        self.lru.pop(key, None)
        self._handles.pop(key, None)
        self.free.append(slot)

    # residency

    def is_ready(self, key) -> bool:
        if key not in self.slot_of:
            return False
        self._check(key)
        return self._handles[key].query()

    def has_free_slot(self) -> bool:
        return bool(self.free) or any(self._evictable(k) for k in self.lru)

    def _evictable(self, key) -> bool:
        return (self.refs.get(key, 0) == 0 and not self._entries[key].gpu_pinned
                and self._settled(self._handles[key]))

    def _take_slot(self) -> int:
        if self.free:
            return self.free.pop()
        for key in self.lru:                 # oldest first
            if self._evictable(key):
                slot = self.slot_of.pop(key)
                del self.lru[key]
                self._handles.pop(key, None)
                self.evictions += 1
                return slot
        raise PoolFullError("no evictable slot: all resident adapters are in use, pinned or loading")

    def _wait_event_for(self, slot):
        """Event the scatter into `slot` must wait for: the last compute that may have read it."""
        if not self.cuda or not self._slot_r[slot].any():
            return None
        ev = self._free_ev.pop(slot, None)
        if ev is None or not self._acquired[slot]:
            # used without acquire(), or never released: wait for everything queued so far
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
        return ev

    def ensure_resident(self, key: str):
        """Start loading if needed; never blocks.

        CUDA: returns the LoadHandle (a torch.cuda.Event); poll .query() or stream.wait_event(h).
        CPU device: loads finish synchronously and it returns None (see handle()).
        Call residency(key) first to classify the wait as a GPU / CPU / disk hit.
        """
        e = self._entries.get(key)
        if e is None:
            raise KeyError(f"{key} is not registered")
        self._tick += 1
        e.last_use = self._tick
        if key in self.slot_of:
            self._check(key)
            self.hits += 1
            self.lru.move_to_end(key)
            return self._handles[key] if self.cuda else None
        slot = self._take_slot()
        self.misses += 1
        wait_ev = self._wait_event_for(slot)
        prev = self._slot_h[slot]
        # rows a failed load may have left dirty: clear up to its r_clear, not just its rank
        r_old = self._slot_r[slot] if prev is None or prev.error is None else self._slot_dirty[slot]
        L = self.n_layers
        desc = np.zeros((self.n_rows, _DESC_COLS), dtype=np.int64)
        desc[:L, 0], desc[:L, 1] = e.src_a, e.src_b
        desc[:, 2] = e.rows_r
        desc[:L, 3] = np.maximum(e.rows_r[:L], r_old[:L])
        self._slot_dirty[slot] = np.maximum(desc[:, 3], desc[:, 2])
        self._slot_r[slot] = e.rows_r
        self._acquired[slot] = False
        h = (LoadHandle if self.cuda else HostHandle)(key, slot, "cpu" if e.host is not None else "disk")
        self._slot_h[slot] = h
        self.slot_of[key] = slot
        self.lru[key] = None
        self._handles[key] = h
        self.loads[h.source] += 1
        if e.host is not None:
            self._load_host(e, e.host, desc, slot, h, wait_ev)
        else:
            promote = self._cpu_make_room(e.nbytes)
            if promote:
                self._cpu_bytes += e.nbytes     # reserved now, filled by the reader
            if self._workers is not None:
                self._workers.submit(self._disk_job, e, desc, slot, h, wait_ev, promote)
            else:
                self._disk_job(e, desc, slot, h, wait_ev, promote)
                self._check(key)
        return h if self.cuda else None

    def handle(self, key):
        """Load handle of a resident adapter (LoadHandle on CUDA, HostHandle on CPU)."""
        return self._handles[key]

    def residency(self, key) -> str:
        """Where the adapter would come from right now: gpu | loading | cpu | disk."""
        if key in self.slot_of:
            self._check(key)
            return "gpu" if self._handles[key].query() else "loading"
        return "cpu" if self._entries[key].host is not None else "disk"

    def _write_desc(self, host, desc):
        host[:desc.nbytes].view(torch.int64).copy_(torch.from_numpy(desc.reshape(-1)))

    def _load_host(self, e, host, desc, slot, h, wait_ev):
        if not self.cuda:
            src = host[e.desc_bytes:e.nbytes].view(self.dtype)
            scatter_ref_(src, desc, self._layer_table_np, self.arena, self.ranks, slot, self.n_layers)
            h.nbytes = e.nbytes
            return
        self._write_desc(host, desc)
        self._enqueue(e, host, desc, slot, h, wait_ev)

    def _enqueue(self, e, host, desc, slot, h, wait_ev):
        nb = e.nbytes
        with self._lock:
            lane = self._lanes[self._lane_rr % len(self._lanes)]
            self._lane_rr += 1
            s = lane.stream
            t = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            with torch.cuda.stream(s):
                buf = lane.get(nb)
                t[0].record(s)
                buf[:nb].copy_(host[:nb], non_blocking=True)          # the one H2D copy
                t[1].record(s)
                if wait_ev is not None:
                    s.wait_event(wait_ev)
                t[2].record(s)
                d = buf[:self.n_rows * _DESC_COLS * 8].view(torch.int64).view(self.n_rows, _DESC_COLS)
                src = buf[e.desc_bytes:nb].view(self.dtype)
                if self._use_triton:
                    _scatter_triton(src, d, self.layer_table, self.arena, self.ranks, slot, self.n_layers,
                                    self._bc, self._programs_per_row())
                else:
                    scatter_ref_(src, desc, self._layer_table_np, self.arena, self.ranks, slot, self.n_layers)
                t[3].record(s)
                h.record(s)                                          # the handle is the done event
            h.timing, h.nbytes = t, nb
            self.h2d_bytes += nb
            self._timing_pending.append(h)
        h._enqueued.set()
        return t[1]

    def _programs_per_row(self):
        from .ops._common import sm_count
        return max(1, min(64, (8 * sm_count(self.device.index)) // max(1, self.n_layers)))

    def _ring_get(self, nbytes):
        with self._lock:
            rb = self._ring[self._ring_rr % len(self._ring)]
            self._ring_rr += 1
        rb.lock.acquire()
        if rb.event is not None:
            rb.event.synchronize()           # worker thread; fine to block here
        if rb.buf is None or rb.buf.numel() < nbytes:
            rb.buf = self._alloc_host(lmx.align(nbytes, 1 << 20))
        return rb

    def _disk_job(self, e, desc, slot, h, wait_ev, promote):
        rb = None
        try:
            t0 = time.perf_counter()
            with lmx.LmxFile(e.path) as f:
                if promote:
                    host = self._alloc_host(e.nbytes)
                else:
                    rb = self._ring_get(e.nbytes)
                    host = rb.buf
                host[e.desc_bytes:e.nbytes].copy_(f.payload[:e.payload_bytes])    # one memcpy
            with self._lock:
                self.disk_read_ms += (time.perf_counter() - t0) * 1e3
                self.disk_bytes += e.payload_bytes
            if not self.cuda:
                self._load_host(e, host, desc, slot, h, wait_ev)
            else:
                self._write_desc(host, desc)
                h2d_done = self._enqueue(e, host, desc, slot, h, wait_ev)
                if rb is not None:
                    rb.event = h2d_done
            if promote:
                e.host = host
        except BaseException as ex:      # surfaced through the handle
            h.error = ex
            if promote:
                with self._lock:
                    self._cpu_bytes -= e.nbytes
            if isinstance(h, LoadHandle):
                h._enqueued.set()
        finally:
            if rb is not None:
                rb.lock.release()

    def acquire(self, key: str, *, wait: bool = False) -> int:
        """Pin the adapter for one request (no eviction until release); returns its slot.

        Pinning a still-loading adapter is fine. Admit it into a batch only once its handle's
        query() is True, or pass wait=True to make the current stream wait for the load on the GPU
        (no host sync, but compute queued after it stalls until the copy lands)."""
        if key not in self.slot_of:
            raise RuntimeError(f"{key} is not resident")
        self._check(key)
        slot = self.slot_of[key]
        h = self._handles[key]
        if wait and self.cuda and not h.query():
            h.wait(torch.cuda.current_stream(self.device))
        self.refs[key] = self.refs.get(key, 0) + 1
        self.lru.move_to_end(key)
        self._acquired[slot] = True
        return slot

    def release(self, key: str) -> None:
        n = self.refs.get(key, 0) - 1
        if n < 0:
            raise RuntimeError(f"release({key}) without acquire")
        self.refs[key] = n
        if n == 0 and self.cuda:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            self._free_ev[self.slot_of[key]] = ev

    def slot_tensors(self, key, layer):
        """Exact (A[r, d_in], B[d_out, r]) device views of a resident adapter, for baselines."""
        s = self.slot_of[key]
        r = int(self._slot_r[s, self._row[layer]])
        return self.A[layer][s, :r], self.B[layer][s, :, :r]

    def warmup(self):
        """Compile the scatter kernel once, outside any timed region."""
        if not self._use_triton:
            return
        with torch.cuda.stream(self._lanes[0].stream):
            d = torch.zeros(self.n_rows, _DESC_COLS, dtype=torch.int64, device=self.device)
            rk = torch.zeros_like(self.ranks)
            src = torch.zeros(_ALIGN_EL, dtype=self.dtype, device=self.device)
            _scatter_triton(src, d, self.layer_table, self.arena, rk, 0, self.n_layers, self._bc,
                            self._programs_per_row())
        self._lanes[0].stream.synchronize()

    # popularity hooks (HANDOFF 11.4 item 3); the scheduler owns priority aging

    def note_use(self, keys) -> None:
        """Record one request's adapter ids at arrival (several for a multi-LoRA request)."""
        ks = tuple(sorted(set(keys)))
        if not ks:
            return
        self._win.append(ks)
        self._freq.update(ks)
        self._co.update(combinations(ks, 2))
        while len(self._win) > self._win_cap:
            old = self._win.popleft()
            self._freq.subtract(old)
            self._co.subtract(combinations(old, 2))
            for k in old:
                if self._freq[k] <= 0:
                    del self._freq[k]
            for p in combinations(old, 2):
                if self._co[p] <= 0:
                    del self._co[p]

    def top_adapters(self, k: int) -> list:
        return [a for a, _ in self._freq.most_common(k)]

    def partners(self, key, n: int = 2) -> list:
        """Adapters that most often appear in the same request as `key` (co-occurrence preloading)."""
        c = Counter()
        for (a, b), v in self._co.items():
            if a == key:
                c[b] += v
            elif b == key:
                c[a] += v
        return [k for k, _ in c.most_common(n)]

    def prefetch(self, keys) -> list:
        """Best-effort ensure_resident for registered keys; skips when the pool is full."""
        out = []
        for k in keys:
            if k in self._entries:
                try:
                    out.append(self.ensure_resident(k))
                except PoolFullError:
                    break
        return out

    def pin_gpu(self, key, on: bool = True):
        self._entries[key].gpu_pinned = on

    def pin_cpu(self, key, on: bool = True):
        self._entries[key].cpu_pinned = on

    def rebalance(self, k_gpu: int, k_cpu: int = 0) -> dict:
        """Pin the top-k_gpu adapters (trailing window) in GPU slots and the top-k_cpu in the CPU tier.
        At most S-1 GPU pins, so one slot always stays loadable."""
        top = [k for k in self.top_adapters(max(k_gpu, k_cpu)) if k in self._entries]
        g = set(top[:min(k_gpu, self.S - 1)])
        c = set(top[:k_cpu])
        for k, e in self._entries.items():
            e.gpu_pinned = k in g
            e.cpu_pinned = k in c
        for k in top[:k_cpu]:
            e = self._entries[k]
            if e.host is None and self._cpu_make_room(e.nbytes):
                with lmx.LmxFile(e.path) as f:
                    host = self._alloc_host(e.nbytes)
                    host[e.desc_bytes:e.nbytes].copy_(f.payload[:e.payload_bytes])
                e.host = host
                self._cpu_bytes += e.nbytes
        loaded = self.prefetch([k for k in top[:min(k_gpu, self.S - 1)]])
        return dict(gpu=sorted(g), cpu=sorted(c), loads=len(loaded))

    # stats

    def _collect_timing(self):
        keep = []
        for h in self._timing_pending:
            if h.error is not None:
                continue
            if h.timing is not None and h.timing[3].query():
                t = h.timing
                h2d, sc = t[0].elapsed_time(t[1]), t[2].elapsed_time(t[3])
                self.h2d_ms += h2d
                self.scatter_ms += sc
                self.load_log.append(dict(key=h.key, source=h.source, bytes=h.nbytes, h2d_ms=h2d, scatter_ms=sc,
                                          gbps=h.nbytes / max(h2d, 1e-6) / 1e6))
            else:
                keep.append(h)
        self._timing_pending = keep

    def stats(self) -> dict:
        with self._lock:
            self._collect_timing()
        return dict(hits=self.hits, misses=self.misses, evictions=self.evictions, cpu_evictions=self.cpu_evictions,
                    loads_cpu=self.loads["cpu"], loads_disk=self.loads["disk"],
                    h2d_bytes=self.h2d_bytes, h2d_ms=self.h2d_ms, scatter_ms=self.scatter_ms,
                    disk_bytes=self.disk_bytes, disk_read_ms=self.disk_read_ms,
                    pending_timing=len(self._timing_pending), resident=len(self.slot_of), slots=self.S,
                    slot_bytes=self.slot_bytes, cpu_tier_bytes=self._cpu_bytes,
                    cpu_tier_entries=sum(e.host is not None for e in self._entries.values()))

    def close(self):
        if self._workers is not None:
            self._workers.shutdown(wait=True)


def composite_key(items):
    """Cache key for a multi-LoRA request: sorted (id, scale) pairs."""
    return "+".join(f"{i}@{s:g}" for i, s in sorted(items))
