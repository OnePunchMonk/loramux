import pytest
import torch

from loramux import blob
from loramux.pool import AdapterPool, PoolFullError, composite_key


def _pool(S=2, **kw):
    return AdapterPool({"l": (8, 6)}, slots=S, r_max=4, device="cpu", **kw)


def _ad(r=2, v=1.0):
    return {"l": (torch.full((r, 8), v), torch.full((6, r), v))}


def _rand(shapes, ranks, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: (torch.randn(ranks[k], di, generator=g), torch.randn(do, ranks[k], generator=g))
            for k, (di, do) in shapes.items() if ranks.get(k, 0) > 0}


def test_lru_eviction_order():
    p = _pool()
    for k in "abc":
        p.register(k, _ad())
    p.ensure_resident("a"); p.ensure_resident("b")
    p.ensure_resident("a")            # a is now newest
    p.ensure_resident("c")            # evicts b
    assert "b" not in p.slot_of and {"a", "c"} == set(p.slot_of)
    st = p.stats()
    assert st["hits"] == 1 and st["misses"] == 3 and st["evictions"] == 1


def test_refcount_pins():
    p = _pool()
    for k in "abc":
        p.register(k, _ad())
    p.ensure_resident("a"); p.acquire("a")
    p.ensure_resident("b"); p.acquire("b")
    with pytest.raises(RuntimeError):
        p.ensure_resident("c")
    assert not p.has_free_slot()
    p.release("a")
    p.ensure_resident("c")
    assert "a" not in p.slot_of


def test_no_eviction_mid_request_even_if_oldest():
    p = _pool()
    for k in "abcd":
        p.register(k, _ad())
    p.ensure_resident("a"); s = p.acquire("a")
    p.ensure_resident("b"); p.ensure_resident("c"); p.ensure_resident("d")
    assert p.slot_of["a"] == s
    with pytest.raises(RuntimeError):
        p.release("x")


def test_slot_content_and_padding():
    p = _pool()
    p.register("a", _ad(r=2, v=3.0))
    p.ensure_resident("a")
    s = p.slot_of["a"]
    A, B, rank = p.buffers("l")
    assert int(rank[s]) == 2
    assert A[s, :2].float().eq(3).all() and A[s, 2:].eq(0).all()
    assert B[s, :, :2].float().eq(3).all() and B[s, :, 2:].eq(0).all()


def test_reused_slot_padding_is_cleared():
    p = _pool(S=1)
    p.register("big", _ad(r=4, v=5.0))
    p.register("small", _ad(r=1, v=2.0))
    p.ensure_resident("big")
    p.ensure_resident("small")            # same slot, smaller rank
    A, B, rank = p.buffers("l")
    assert int(rank[0]) == 1
    assert A[0, :1].eq(2).all() and A[0, 1:].eq(0).all()
    assert B[0, :, :1].eq(2).all() and B[0, :, 1:].eq(0).all()


def test_rank_over_rmax_rejected():
    p = _pool()
    with pytest.raises(ValueError):
        p.register("a", _ad(r=5))
    with pytest.raises(KeyError):
        p.register("a", {"nope": (torch.ones(2, 8), torch.ones(6, 2))})
    with pytest.raises(ValueError):
        p.register("a", {"l": (torch.ones(2, 7), torch.ones(6, 2))})


def test_reregister_replaces_content():
    p = _pool(S=2)
    p.register("a", _ad(v=1.0))
    p.ensure_resident("a")
    p.register("a", _ad(v=2.0))           # unused: resident copy dropped, next use reloads
    assert "a" not in p.slot_of
    p.ensure_resident("a")
    s = p.acquire("a")
    assert p.buffers("l")[0][s, :2].eq(2).all()
    p.register("a", _ad(v=3.0))           # in use: GPU copy stays until evicted
    assert p.slot_of["a"] == s and p.buffers("l")[0][s, :2].eq(2).all()
    p.release("a")
    assert p.host_tensors("a")["l"][0].eq(3).all()


def test_composite_key_order_independent():
    assert composite_key([("b", 1.0), ("a", .5)]) == composite_key([("a", .5), ("b", 1.0)])


def test_load_handle_semantics_cpu():
    p = _pool()
    p.register("a", _ad())
    assert p.residency("a") == "cpu"
    assert p.ensure_resident("a") is None          # CPU pool: loaded synchronously
    h = p.handle("a")
    assert h.query() and h.source == "cpu" and p.is_ready("a")
    assert p.residency("a") == "gpu"               # next request is a slot hit
    assert p.ensure_resident("a") is None and p.stats()["hits"] == 1


def test_failed_disk_load_rolls_back(tmp_path):
    shapes = {"a": (32, 16)}
    p = AdapterPool(shapes, slots=1, r_max=8, device="cpu", cpu_capacity_bytes=0)
    path = blob.write(str(tmp_path), _rand(shapes, {"a": 8}))["file"]
    p.register_lmx("x", path)
    import os
    os.remove(path)
    with pytest.raises(FileNotFoundError):
        p.ensure_resident("x")
    assert "x" not in p.slot_of and p.free == [0]
    p.register("y", _rand(shapes, {"a": 2}, seed=1))
    p.ensure_resident("y")
    a, b = p.slot_tensors("y", "a")
    assert a.shape == (2, 32)
    A = p.buffers("a")[0]
    assert A[0, 2:].eq(0).all()


def test_multi_layer_ranks_groups_and_untargeted_layers():
    shapes = {"q": (16, 16), "k": (16, 8), "v": (16, 8), "o": (16, 16)}
    p = AdapterPool(shapes, slots=2, r_max={"q": 8, "k": 4, "v": 4, "o": 8}, device="cpu",
                    dtype=torch.float32, groups=[("q", "k", "v")])
    ad = _rand(shapes, {"q": 3, "v": 4, "o": 8})        # k not targeted
    p.register("x", ad)
    p.ensure_resident("x")
    s = p.slot_of["x"]
    for k, (a, b) in ad.items():
        A, B, rank = p.buffers(k)
        r = a.shape[0]
        assert int(rank[s]) == r
        torch.testing.assert_close(A[s, :r], a)
        torch.testing.assert_close(B[s, :, :r], b)
        assert A[s, r:].eq(0).all() and B[s, :, r:].eq(0).all()
    assert int(p.buffers("k")[2][s]) == 0
    gA, gr = p.group_buffers(0)
    assert gA.shape == (2, 16, 16)
    assert int(gr[s]) == 8 + 4 + 4                      # v starts at col 12, rank 4
    assert p.group_of("v") == (0, 2, 12)
    torch.testing.assert_close(gA[s, 12:16], ad["v"][0])
    a, b = p.slot_tensors("x", "q")
    assert a.shape == (3, 16) and b.shape == (16, 3)


def test_register_lmx_disk_tier_and_cpu_capacity(tmp_path):
    shapes = {"a": (32, 16), "b": (16, 32)}
    p = AdapterPool(shapes, slots=1, r_max=8, device="cpu", cpu_capacity_bytes=1)
    files = {}
    for i in range(2):
        ad = _rand(shapes, {"a": 4 + i, "b": 8}, seed=i)
        files[i] = (blob.write(str(tmp_path), ad, base_model="toy")["file"], ad)
        p.register_lmx(f"ad{i}", files[i][0])          # capacity 1 byte: stays on disk
    assert p.stats()["cpu_tier_entries"] == 0
    for i in (0, 1, 0):
        assert p.residency(f"ad{i}") == "disk"
        p.ensure_resident(f"ad{i}")
        h = p.handle(f"ad{i}")
        assert h.source == "disk" and h.query()
        ad = files[i][1]
        for k, (a, b) in ad.items():
            got_a, got_b = p.slot_tensors(f"ad{i}", k)
            assert torch.equal(got_a, a.to(torch.bfloat16)) and torch.equal(got_b, b.to(torch.bfloat16))
    st = p.stats()
    assert st["loads_disk"] == 3 and st["disk_bytes"] > 0


def test_register_lmx_promotes_into_cpu_tier(tmp_path):
    shapes = {"a": (32, 16)}
    p = AdapterPool(shapes, slots=1, r_max=8, device="cpu")
    ad = _rand(shapes, {"a": 8})
    path = blob.write(str(tmp_path), ad)["file"]
    p.register_lmx("x", path, keep_cpu=False)
    p.ensure_resident("x")
    assert p.handle("x").source == "disk"
    p.register("y", _rand(shapes, {"a": 2}, seed=3))
    p.ensure_resident("y")                              # evicts x
    assert p.residency("x") == "cpu"                    # promoted on the disk load
    p.ensure_resident("x")
    assert p.handle("x").source == "cpu"


def test_cpu_tier_evicts_only_disk_backed(tmp_path):
    shapes = {"a": (64, 64)}
    one = blob.align(64 * 8 * 2) * 2 + AdapterPool(shapes, 1, 8, device="cpu").desc_bytes
    p = AdapterPool(shapes, slots=1, r_max=8, device="cpu", cpu_capacity_bytes=2 * one)
    p.register("mem", _rand(shapes, {"a": 8}))          # no file, never dropped
    for i in range(3):
        p.register_lmx(f"f{i}", blob.write(str(tmp_path), _rand(shapes, {"a": 8}, seed=i + 1))["file"])
    st = p.stats()
    assert st["cpu_tier_entries"] == 2 and st["cpu_evictions"] == 2
    assert p._entries["mem"].host is not None


def test_composite_multi_lora():
    shapes = {"l": (8, 6)}
    p = AdapterPool(shapes, slots=2, r_max=8, device="cpu", dtype=torch.float32)
    a1, a2 = _rand(shapes, {"l": 2}, 1), _rand(shapes, {"l": 3}, 2)
    p.register("a", a1); p.register("b", a2)
    ck = p.register_composite([("b", 2.0), ("a", 0.5)])
    assert ck == composite_key([("a", 0.5), ("b", 2.0)])
    assert p.register_composite([("a", 0.5), ("b", 2.0)]) == ck      # cached
    p.ensure_resident(ck)
    A, B = p.slot_tensors(ck, "l")
    x = torch.randn(4, 8)
    exp = 0.5 * x @ (a1["l"][1] @ a1["l"][0]).T + 2.0 * x @ (a2["l"][1] @ a2["l"][0]).T
    assert A.shape[0] == 5
    torch.testing.assert_close(x @ (B @ A).T, exp, atol=1e-4, rtol=1e-4)


def test_popularity_hooks():
    p = _pool(S=3, window=4)
    for k in "abcd":
        p.register(k, _ad())
    for keys in (["a"], ["a", "b"], ["a", "b"], ["c"], ["a"]):
        p.note_use(keys)
    assert p.top_adapters(1) == ["a"]                   # window keeps the last 4 requests
    assert p.partners("a") == ["b"]
    out = p.rebalance(k_gpu=5, k_cpu=1)
    assert len(out["gpu"]) == 2 and "a" in out["gpu"]   # capped at S-1
    assert p._entries["a"].gpu_pinned and p._entries["a"].cpu_pinned
    p.ensure_resident("d")                              # third slot
    p.register("e", _ad())
    p.ensure_resident("e")                              # evicts d, never a pinned one
    assert "d" not in p.slot_of and all(k in p.slot_of for k in out["gpu"])


def test_slot_bytes_and_report():
    p = AdapterPool({"x": (100, 50), "y": (50, 100)}, slots=3, r_max=16, device="cpu")
    assert p.slot_bytes == 16 * 150 * 2 * 2
    r = p.memory_report()
    assert r["slots"] == 3 and r["arena_bytes"] >= 3 * p.slot_bytes


@pytest.mark.gpu
def test_cuda_bulk_load_matches_cpu_and_is_async():
    shapes = {f"b{i}.{n}": (256, 256) for i in range(8) for n in ("q", "k", "v", "o")}
    groups = [tuple(f"b{i}.{n}" for n in ("q", "k", "v")) for i in range(8)]
    ranks = {k: (8 if k.endswith("o") else 16) for k in shapes}
    ad1, ad2 = _rand(shapes, ranks, 1), _rand(shapes, {k: 4 for k in shapes}, 2)
    gp = AdapterPool(shapes, slots=1, r_max=16, device="cuda", groups=groups)
    cp = AdapterPool(shapes, slots=1, r_max=16, device="cpu", groups=groups)
    gp.warmup()
    for p in (gp, cp):
        p.register("a", ad1); p.register("b", ad2)
        p.ensure_resident("a")
        p.handle("a").synchronize()
        p.acquire("a"); p.release("a")
        p.ensure_resident("b")                          # same slot: waits on the release event
        h = p.handle("b")
        assert h.source == "cpu"
        h.synchronize()
    h = gp.handle("b")
    assert isinstance(h, torch.cuda.Event)              # stream.wait_event(h) works
    torch.cuda.current_stream().wait_event(h)
    torch.cuda.synchronize()
    assert torch.equal(gp.arena.cpu(), cp.arena) and torch.equal(gp.ranks.cpu(), cp.ranks)
    st = gp.stats()
    assert st["h2d_bytes"] > 0 and st["h2d_ms"] > 0 and st["pending_timing"] == 0
    assert len(gp.load_log) == 2


@pytest.mark.gpu
def test_cuda_disk_worker_load(tmp_path):
    shapes = {"a": (512, 512), "b": (512, 2048)}
    ad = _rand(shapes, {"a": 16, "b": 32})
    path = blob.write(str(tmp_path), ad)["file"]
    p = AdapterPool(shapes, slots=2, r_max=32, device="cuda", cpu_capacity_bytes=0)
    p.register_lmx("x", path)
    h = p.ensure_resident("x")
    assert h.source == "disk"
    h.synchronize()
    for k, (a, b) in ad.items():
        ga, gb = p.slot_tensors("x", k)
        assert torch.equal(ga.cpu(), a.to(torch.bfloat16)) and torch.equal(gb.cpu(), b.to(torch.bfloat16))
    p.close()
