import pytest
import torch
import torch.nn as nn

from loramux import AdapterPool, build_meta, find_shared_input_groups, lora_batch, patch_model


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.to_q, self.to_k, self.to_v = nn.Linear(d, d), nn.Linear(d, d // 2), nn.Linear(d, d // 2)
        self.to_out = nn.Linear(d, d)

    def forward(self, x):
        h = self.to_q(x) + torch.cat([self.to_k(x), self.to_v(x)], -1)
        return x + self.to_out(torch.relu(h))


class Toy(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.blocks = nn.ModuleList([Block(d), Block(d)])

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x


def _build(dev, dt, grouped=True, fused=False, seed=0):
    torch.manual_seed(seed)
    m = Toy().to(dev, dt)
    shapes = {f"blocks.{i}.{n}": (64, 64 if n in ("to_q", "to_out") else 32)
              for i in range(2) for n in ("to_q", "to_k", "to_v", "to_out")}
    groups = find_shared_input_groups(list(shapes)) if grouped else None
    pool = AdapterPool(shapes, slots=3, r_max=16, device=dev, dtype=dt, groups=groups)
    g = torch.Generator().manual_seed(0)
    for a in range(3):
        ranks = {k: (8 if a != 1 else 16) for k in shapes}
        if a == 2:
            ranks = {k: r for k, r in ranks.items() if "to_k" not in k}     # partial targeting
        pool.register(f"ad{a}", {k: (torch.randn(r, shapes[k][0], generator=g) / 8,
                                     torch.randn(shapes[k][1], r, generator=g) * .1) for k, r in ranks.items()})
        h = pool.ensure_resident(f"ad{a}")
        if h is not None:                                # CUDA: wait for the side-stream load
            h.synchronize()
    patch_model(m, [r"to_q$", r"to_k$", r"to_v$", r"to_out$"], pool, fused=fused)
    return m, pool


def test_groups_found():
    keys = [f"blocks.{i}.{n}" for i in range(2) for n in ("to_q", "to_k", "to_v", "to_out")]
    assert find_shared_input_groups(keys) == [("blocks.0.to_q", "blocks.0.to_k", "blocks.0.to_v"),
                                              ("blocks.1.to_q", "blocks.1.to_k", "blocks.1.to_v")]
    assert find_shared_input_groups(["a.to_q", "a.to_k"]) == []


def test_mixed_batch_matches_solo_cpu():
    m, pool = _build("cpu", torch.float32)
    x = torch.randn(3, 10, 64)
    slots = [pool.slot_of["ad0"], -1, pool.slot_of["ad2"]]
    sc = [1., 1., .7]
    with lora_batch(build_meta(slots, sc, 10)):
        y = m(x)
    for i in range(3):
        with lora_batch(build_meta([slots[i]], [sc[i]], 10)):
            yi = m(x[i:i + 1])
        torch.testing.assert_close(y[i:i + 1], yi, atol=1e-4, rtol=1e-4)
    y_plain = m(x)                                       # no batch context: base model
    torch.testing.assert_close(y[1], y_plain[1], atol=1e-5, rtol=1e-5)
    with lora_batch(build_meta([-1, -1, -1], [1.] * 3, 10)):
        assert torch.equal(m(x), y_plain)
    assert not torch.allclose(y[0], y_plain[0])


def test_grouped_shrink_equals_ungrouped_cpu():
    mg, pg = _build("cpu", torch.float32, grouped=True)
    mu, pu = _build("cpu", torch.float32, grouped=False)
    assert pg.groups and not pu.groups
    x = torch.randn(3, 10, 64)
    meta = build_meta([pg.slot_of["ad0"], pg.slot_of["ad1"], pg.slot_of["ad2"]], [1., .5, 2.], 10)
    with lora_batch(meta):
        yg, yu = mg(x), mu(x)
    torch.testing.assert_close(yg, yu, atol=1e-5, rtol=1e-5)
    for b in mg.blocks:                                  # group caches are empty after the pass
        assert b.to_q._group._pending == 0 and b.to_q._group._x is None


def test_fused_flag_falls_back_on_cpu():
    mf, _ = _build("cpu", torch.float32, fused=True)
    mu, pool = _build("cpu", torch.float32)
    x = torch.randn(2, 10, 64)
    with lora_batch(build_meta([pool.slot_of["ad0"], pool.slot_of["ad1"]], [1., 1.], 10)):
        torch.testing.assert_close(mf(x), mu(x), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("grouped", [False, True])
def test_compile_no_graph_breaks_cpu(grouped):
    m, pool = _build("cpu", torch.float32, grouped=grouped)
    x = torch.randn(2, 10, 64)
    meta = build_meta([pool.slot_of["ad0"], pool.slot_of["ad1"]], [1., 1.], 10)
    with lora_batch(meta):
        ref = m(x)
        res = torch._dynamo.explain(m)(x)
    assert res.graph_break_count == 0, res.break_reasons
    torch._dynamo.reset()
    comp = torch.compile(m, backend="aot_eager", fullgraph=True)
    with lora_batch(meta):
        torch.testing.assert_close(comp(x), ref, atol=1e-5, rtol=1e-5)


def test_compile_does_not_recompile_per_step_cpu():
    from torch._dynamo.testing import CompileCounter
    m, pool = _build("cpu", torch.float32)
    torch._dynamo.reset()
    cnt = CompileCounter()
    comp = torch.compile(m, backend=cnt, fullgraph=True)
    x = torch.randn(2, 10, 64)
    s = [pool.slot_of[f"ad{i}"] for i in range(3)]
    outs = []
    for step, pair in enumerate([(s[0], s[1]), (s[2], -1), (s[1], s[0])]):
        meta = build_meta(list(pair), [1., .5 + step], 10)       # a new meta object every step
        with lora_batch(meta):
            outs.append((comp(x), m(x)))
    assert cnt.frame_count == 1, cnt.frame_count
    for c, e in outs:
        torch.testing.assert_close(c, e, atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("fused", [False, True])
def test_compile_inductor_gpu(fused):
    m, pool = _build("cuda", torch.bfloat16, fused=fused)
    x = torch.randn(4, 1024, 64, device="cuda", dtype=torch.bfloat16)
    meta = build_meta([pool.slot_of["ad0"], -1, pool.slot_of["ad1"], pool.slot_of["ad2"]], [1.] * 4, 1024,
                      device="cuda")
    with lora_batch(meta):
        ref = m(x)
        res = torch._dynamo.explain(m)(x)
        assert res.graph_break_count == 0
        torch._dynamo.reset()
        comp = torch.compile(m, fullgraph=True)
        torch.testing.assert_close(comp(x), ref, atol=3e-2, rtol=3e-2)
