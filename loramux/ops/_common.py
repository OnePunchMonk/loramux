"""Small helpers shared by the Triton launchers."""
from __future__ import annotations
import functools
import os

# Set TRITON_INTERPRET=1 before importing loramux to run the kernels on CPU (tests only).
INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"


def next_pow2(n: int) -> int:
    n = int(n)
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def rank_block(r_max: int) -> int:
    """Rank tile width for a buffer with r_max rank rows: a power of two, at least 16."""
    return max(16, next_pow2(r_max))


def tok_bucket(t: int) -> int:
    """Autotune key for the token count. Power-of-two buckets so we tune a handful of times."""
    return next_pow2(max(int(t), 1))


@functools.lru_cache(None)
def sm_count(device_index: int) -> int:
    import torch
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def acc_regs_ok(bm: int, bn: int, num_warps: int, limit: int = 128) -> bool:
    """fp32 accumulator registers per thread stay under `limit` (avoids spills)."""
    return bm * bn // (32 * num_warps) <= limit
