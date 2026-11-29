"""One launch scatters a packed adapter blob (already in a GPU staging buffer) into the slot rows
of every layer, and writes the per-layer rank table entries for that slot.

Inputs
  SRC     payload, pool dtype elements. Layer l's A[r, d_in] starts at desc[l, 0], B[d_out, r] at desc[l, 1].
  DESC    int64 [n_rows, 4]: src_a, src_b, r_new, r_clear. One row per layer, then one per shrink
          group (group rows only carry a rank value, the group's live extent).
  LAYERS  int64 [n_rows, 8], static per pool: a_off, a_slot_stride, b_off, b_slot_stride, d_in, d_out, R, 0.
          Offsets are element offsets into ARENA.
  ARENA   the pool's flat slot storage.
  RANKS   int32 [n_rows, S].

For each layer: A rows [0, r_new) come from SRC and rows [r_new, r_clear) are zeroed; B cols
[0, r_new) come from SRC and cols [r_new, r_clear) are zeroed. r_clear = max(r_new, rank of the
previous occupant), so padding stays zero without clearing the whole slot.

Grid is (n_rows, P); the P programs of a row stride over its blocks.
"""
import triton
import triton.language as tl

from ._common import INTERPRET


@triton.jit
def _scatter_kernel(SRC, DESC, LAYERS, ARENA, RANKS, slot, n_slots, n_layers, P,
                    BLOCK: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    row = tl.program_id(0)
    p = tl.program_id(1)
    d = DESC + row * 4
    src_a = tl.load(d)
    src_b = tl.load(d + 1)
    r_new = tl.load(d + 2)
    r_clr = tl.load(d + 3)
    if p == 0:
        tl.store(RANKS + row * n_slots + slot, r_new.to(tl.int32))
    if row < n_layers:
        if r_clr > 0:
            lt = LAYERS + row * 8
            a_off = tl.load(lt)
            a_ss = tl.load(lt + 1)
            b_off = tl.load(lt + 2)
            b_ss = tl.load(lt + 3)
            d_in = tl.load(lt + 4)
            d_out = tl.load(lt + 5)
            R = tl.load(lt + 6)
            # A slot rows are contiguous: one flat range of r_clr * d_in elements.
            dst_a = a_off + slot * a_ss
            n_a = r_clr * d_in
            n_src = r_new * d_in
            offs = tl.arange(0, BLOCK)
            nblk = tl.cdiv(n_a, BLOCK).to(tl.int32)
            for blk in range(p, nblk, P):
                e = tl.cast(blk, tl.int64) * BLOCK + offs
                v = tl.load(SRC + src_a + e, mask=e < n_src, other=0.0)
                tl.store(ARENA + dst_a + e, v, mask=e < n_a)
            # B slot is [d_out, R] with row stride R; only cols < r_clr are touched.
            dst_b = b_off + slot * b_ss
            ri = tl.arange(0, BR)
            cj = tl.arange(0, BC)
            nrb = tl.cdiv(d_out, BR).to(tl.int32)
            for rb in range(p, nrb, P):
                i = tl.cast(rb, tl.int64) * BR + ri
                im = i < d_out
                v = tl.load(SRC + src_b + i[:, None] * r_new + cj[None, :],
                            mask=im[:, None] & (cj[None, :] < r_new), other=0.0)
                tl.store(ARENA + dst_b + i[:, None] * R + cj[None, :], v,
                         mask=im[:, None] & (cj[None, :] < r_clr))


BLOCK = 4096


def scatter_blob_(src, desc, layers, arena, ranks, slot, n_layers, bc, programs_per_row):
    """src: payload view (pool dtype). desc: int64 [n_rows, 4] on device. bc: power of two >= max R."""
    n_rows = desc.shape[0]
    if n_rows == 0:
        return
    P = max(1, int(programs_per_row))
    br = max(1, BLOCK // bc)
    launch = {} if INTERPRET else {"num_warps": 4}
    _scatter_kernel[(n_rows, P)](src, desc, layers, arena, ranks, int(slot), ranks.shape[1], int(n_layers), P,
                                 BLOCK=BLOCK, BR=br, BC=bc, **launch)
