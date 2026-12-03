"""LRU cache for prompt embeddings, bounded by entry count and total tensor bytes.

Keys are opaque and hashable; the intended key is (encoder_id, prompt, max_len). The key deliberately does NOT
include the LoRA adapter: loramux only adapts the denoising transformer, never the text encoder, so one prompt's
embeddings are identical for every adapter and one cache entry serves all of them (the diffusion analogue of the
shared prefix-KV cache in "Toward Zero-Cost Scaling of Multi-LoRA Serving" — see docs/mindlab-port.md). Requests
whose adapter does target the text encoder must bypass the cache (see bypass()).
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Callable

import torch


def nbytes(value: Any) -> int:
    """Bytes held by tensors in value: a tensor, or a tuple, list or dict of them (nested). None holds 0 bytes."""
    if value is None:
        return 0
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, (tuple, list)):
        return sum(nbytes(v) for v in value)
    if isinstance(value, dict):
        return sum(nbytes(v) for v in value.values())
    raise TypeError(f"cannot size a value of type {type(value).__name__}")


def bypass(adapter_has_text_encoder: bool) -> bool:
    """True when a request carries a text-encoder LoRA. Such embeddings depend on the adapter, so skip the cache."""
    return bool(adapter_has_text_encoder)


def encode_cached(cache: TextEmbedCache, encode_fn: Callable[[list], list], keys: list,
                  *, bypass_fn: Callable[[Any], bool] | None = None):
    """Encode only the keys missing from `cache`; return (per-key results in input order, n_encoded).

    encode_fn takes the list of missing prompts (keys are (encoder_id, prompt, ...), so the prompt is key[1])
    and returns one result per prompt. Bypassed keys are always re-encoded and never stored. This is the
    adapter-free "prefill" half of the zero-cost multi-LoRA port: the text encoder carries no adapter weight,
    so its output is cached once per prompt and shared by every adapter the batch mixes.
    """
    def _bypassed(k) -> bool:
        return bypass_fn is not None and bypass_fn(k)

    # unique keys that must be encoded (bypassed or not cached), in first-seen order; bypassed positions
    # always count as encoded (their result is never reused from the cache)
    need: dict = {}
    n = 0
    for k in keys:
        b = _bypassed(k)
        if b:
            n += 1
            need.setdefault(k, True)
        elif not cache.contains(k):
            if k not in need:
                need[k] = False
                n += 1
    fresh = {}
    if need:
        cache.misses += len(need)
        encoded = encode_fn([k[1] for k in need])
        if len(encoded) != len(need):
            raise ValueError(f"encode_fn returned {len(encoded)} results for {len(need)} prompts")
        for k, v in zip(need, encoded):
            fresh[k] = v
            if not need[k]:
                cache.put(k, v)
    results = []
    for k in keys:
        if k in fresh:
            results.append(fresh[k])
        elif _bypassed(k):
            results.append(None)      # unreachable: bypassed keys are always in `need`
        else:
            results.append(cache.get(k))
    return results, n


class TextEmbedCache:
    def __init__(self, max_entries: int, max_bytes: int | None = None) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        if max_bytes is not None and max_bytes < 0:
            raise ValueError("max_bytes must be >= 0")
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._items: OrderedDict[Any, tuple[Any, int]] = OrderedDict()
        self._bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def contains(self, key) -> bool:
        """Membership test without touching stats or LRU order (used to price an encode before running it)."""
        return key in self._items

    def get(self, key):
        """Value for key, or None on a miss. A hit becomes the most recently used entry."""
        item = self._items.get(key)
        if item is None:
            self.misses += 1
            return None
        self._items.move_to_end(key)
        self.hits += 1
        return item[0]

    def put(self, key, value) -> None:
        """Insert or replace key, then evict least recently used entries until both limits hold.

        A value larger than max_bytes on its own is not cached. Any old entry for key is still removed.
        """
        self._discard(key)
        size = nbytes(value)
        if self.max_bytes is not None and size > self.max_bytes:
            return
        self._items[key] = (value, size)
        self._bytes += size
        while self._over_limits():
            self._evict_oldest()

    def stats(self) -> dict:
        return {"hits": self.hits, "misses": self.misses, "evictions": self.evictions,
                "entries": len(self._items), "bytes": self._bytes}

    def _over_limits(self) -> bool:
        return len(self._items) > self.max_entries or (self.max_bytes is not None and self._bytes > self.max_bytes)

    def _evict_oldest(self) -> None:
        _, (_, size) = self._items.popitem(last=False)
        self._bytes -= size
        self.evictions += 1

    def _discard(self, key) -> None:
        item = self._items.pop(key, None)
        if item is not None:
            self._bytes -= item[1]
