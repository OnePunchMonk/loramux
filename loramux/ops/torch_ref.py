"""Plain PyTorch implementations: the correctness oracle, baseline B3, and the CPU / no-Triton path.

All of them loop over segments. Segment metadata is pulled to the host once per call with
.tolist() (one sync per tensor on CUDA, not one per segment).
"""
import torch
import torch.nn.functional as F


def _segments(slot_id, seg_start, seg_len, scale=None):
    slots = slot_id.tolist()
    starts = seg_start.tolist()
    lens = seg_len.tolist()
    scales = scale.tolist() if scale is not None else [1.0] * len(slots)
    return zip(slots, starts, lens, scales)


def lora_apply_ref_(y, x, A, B, rank, slot_id, scale, seg_start, seg_len, fp32=False):
    """y[rows] += scale * (x[rows] @ A[slot,:r].T) @ B[slot,:,:r].T, in place, one rounding into y.

    y: [T, d_out]  x: [T, d_in]  A: [S, R, d_in]  B: [S, d_out, R]
    """
    ranks = rank.tolist()
    dt = torch.float32 if fp32 else x.dtype
    for s, a, n, sc in _segments(slot_id, seg_start, seg_len, scale):
        if s < 0 or n <= 0 or ranks[s] <= 0:
            continue
        r = ranks[s]
        z = x[a:a + n].to(dt) @ A[s, :r].to(dt).T
        d = (z @ B[s, :, :r].to(dt).T).float() * sc
        y[a:a + n] = (y[a:a + n].float() + d).to(y.dtype)
    return y


def shrink_ref(x, A, rank, slot_id, seg_start, seg_len, z=None):
    """Z fp32 [T, R]; rows of base segments and cols >= rank are zero here (the kernel leaves them unset)."""
    T, R = x.shape[0], A.shape[1]
    if z is None:
        z = torch.zeros(T, R, dtype=torch.float32, device=x.device)
    ranks = rank.tolist()
    for s, a, n, _ in _segments(slot_id, seg_start, seg_len):
        if s < 0 or n <= 0 or ranks[s] <= 0:
            continue
        r = ranks[s]
        z[a:a + n, :r] = x[a:a + n].float() @ A[s, :r].float().T
    return z


def expand_ref_(y, z, B, rank, slot_id, scale, seg_start, seg_len, z_col0=0):
    ranks = rank.tolist()
    for s, a, n, sc in _segments(slot_id, seg_start, seg_len, scale):
        if s < 0 or n <= 0 or ranks[s] <= 0:
            continue
        r = ranks[s]
        d = (z[a:a + n, z_col0:z_col0 + r].float() @ B[s, :, :r].float().T) * sc
        y[a:a + n] = (y[a:a + n].float() + d).to(y.dtype)
    return y


def linear_lora_ref(x, weight, bias, z, B, rank, slot_id, scale, seg_start, seg_len, z_col0=0):
    y = F.linear(x, weight, bias)
    return expand_ref_(y, z, B, rank, slot_id, scale, seg_start, seg_len, z_col0)


def scatter_ref_(src, desc, layers, arena, ranks, slot, n_layers):
    """Same semantics as triton_scatter._scatter_kernel. desc / layers are host int arrays (numpy or lists)."""
    for row in range(len(desc)):
        src_a, src_b, r_new, r_clr = (int(v) for v in desc[row])
        ranks[row, slot] = r_new
        if row >= n_layers or r_clr <= 0:
            continue
        a_off, a_ss, b_off, b_ss, d_in, d_out, R = (int(v) for v in layers[row][:7])
        dst_a = a_off + slot * a_ss
        if r_new > 0:
            arena[dst_a:dst_a + r_new * d_in].copy_(src[src_a:src_a + r_new * d_in])
        if r_clr > r_new:
            arena[dst_a + r_new * d_in:dst_a + r_clr * d_in].zero_()
        dst_b = b_off + slot * b_ss
        bv = arena[dst_b:dst_b + d_out * R].view(d_out, R)
        if r_new > 0:
            bv[:, :r_new].copy_(src[src_b:src_b + d_out * r_new].view(d_out, r_new))
        if r_clr > r_new:
            bv[:, r_new:r_clr].zero_()
