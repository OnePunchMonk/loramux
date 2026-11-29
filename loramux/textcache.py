"""Prompt-embedding LRU plus batched encoding of the misses (HANDOFF 11.4 item 6).

Key: (text_encoder_id, prompt, max_len). Values are whatever the encoder returns per prompt
(a tensor, or a tuple / dict of tensors). Requests that carry a text-encoder LoRA must bypass the
cache (v1 does not key on it): pass bypass=True.
"""
from __future__ import annotations
import threading
from collections import OrderedDict

import torch


def _nbytes(v) -> int:
    if torch.is_tensor(v):
        return v.numel() * v.element_size()
    if isinstance(v, dict):
        return sum(_nbytes(x) for x in v.values())
    if isinstance(v, (tuple, list)):
        return sum(_nbytes(x) for x in v)
    return 0


def _row(v, i):
    """Row i of a batched encoder output, copied so the cache does not pin the whole batch."""
    if torch.is_tensor(v):
        return v[i:i + 1].clone()
    if isinstance(v, dict):
        return {k: _row(x, i) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return type(v)(_row(x, i) for x in v)
    return v


def stack(values):
    """Inverse of the per-prompt split: concatenate along dim 0."""
    v0 = values[0]
    if torch.is_tensor(v0):
        return torch.cat(values, 0)
    if isinstance(v0, dict):
        return {k: stack([v[k] for v in values]) for k in v0}
    if isinstance(v0, (tuple, list)):
        return type(v0)(stack([v[i] for v in values]) for i in range(len(v0)))
    return v0


class PromptEmbedCache:
    def __init__(self, max_entries: int = 4096, max_bytes: int | None = None):
        self.max_entries, self.max_bytes = int(max_entries), max_bytes
        self._d: OrderedDict = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self.hits = self.misses = self.evictions = self.encode_calls = 0

    def __len__(self):
        return len(self._d)

    def get(self, encoder_id, prompt, max_len):
        k = (encoder_id, prompt, max_len)
        with self._lock:
            v = self._d.get(k)
            if v is None:
                self.misses += 1
                return None
            self._d.move_to_end(k)
            self.hits += 1
            return v[0]

    def put(self, encoder_id, prompt, max_len, value):
        k = (encoder_id, prompt, max_len)
        nb = _nbytes(value)
        with self._lock:
            old = self._d.pop(k, None)
            if old is not None:
                self._bytes -= old[1]
            self._d[k] = (value, nb)
            self._bytes += nb
            while self._d and (len(self._d) > self.max_entries
                               or (self.max_bytes is not None and self._bytes > self.max_bytes)):
                _, (_, b) = self._d.popitem(last=False)
                self._bytes -= b
                self.evictions += 1

    def get_or_encode(self, encoder_id, prompts, max_len, encode_fn, *, bypass: bool = False):
        """Per-prompt values for `prompts`. Misses (deduplicated) go to ONE encode_fn(list) call,
        whose output is batched along dim 0 in the order of the list it was given."""
        if bypass:
            self.encode_calls += 1
            out = encode_fn(list(prompts))
            return [_row(out, i) for i in range(len(prompts))]
        vals = [self.get(encoder_id, p, max_len) for p in prompts]
        todo = list(dict.fromkeys(p for p, v in zip(prompts, vals) if v is None))
        if todo:
            self.encode_calls += 1
            out = encode_fn(todo)
            fresh = {p: _row(out, i) for i, p in enumerate(todo)}
            for p, v in fresh.items():
                self.put(encoder_id, p, max_len, v)
            vals = [fresh[p] if v is None else v for p, v in zip(prompts, vals)]
        return vals

    def stats(self) -> dict:
        return dict(hits=self.hits, misses=self.misses, evictions=self.evictions, entries=len(self._d),
                    bytes=self._bytes, encode_calls=self.encode_calls)

    def clear(self):
        with self._lock:
            self._d.clear()
            self._bytes = 0
