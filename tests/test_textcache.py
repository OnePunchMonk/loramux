import pytest
import torch

from loramux.textcache import TextEmbedCache, bypass, nbytes


def _t(numel: int, dtype=torch.float32) -> torch.Tensor:
    return torch.zeros(numel, dtype=dtype)  # float32: 4 bytes per element


def test_lru_order_on_entry_limit():
    c = TextEmbedCache(max_entries=2)
    c.put("a", _t(1))
    c.put("b", _t(1))
    assert c.get("a") is not None          # a becomes most recent
    c.put("c", _t(1))                      # evicts b, the least recent
    assert c.get("b") is None
    assert c.get("a") is not None and c.get("c") is not None
    assert c.stats()["evictions"] == 1


def test_byte_limit_evicts_until_it_holds():
    c = TextEmbedCache(max_entries=10, max_bytes=100)
    c.put("k1", _t(10))   # 40 bytes
    c.put("k2", _t(10))   # 80 bytes
    c.put("k3", _t(10))   # 120 > 100, evict k1
    assert c.get("k1") is None
    s = c.stats()
    assert s["bytes"] == 80 and s["entries"] == 2 and s["evictions"] == 1


def test_oversize_item_is_not_cached_and_drops_old_entry():
    c = TextEmbedCache(max_entries=10, max_bytes=50)
    c.put("k", _t(10))            # 40 bytes, cached
    c.put("k", _t(100))           # 400 bytes alone: not cached
    assert c.get("k") is None
    assert c.stats()["entries"] == 0 and c.stats()["bytes"] == 0


def test_reput_updates_size_and_recency():
    c = TextEmbedCache(max_entries=2, max_bytes=100)
    c.put("a", _t(10))                     # 40 bytes
    c.put("b", _t(10))                     # 80 bytes, b is most recent
    c.put("a", _t(5))                      # replaces a: 20 bytes, a is most recent
    assert c.stats()["bytes"] == 60 and c.stats()["entries"] == 2
    c.put("c", _t(1))                      # evicts b, the least recent
    assert c.get("b") is None
    assert c.get("a").numel() == 5
    assert c.stats()["evictions"] == 1


def test_nested_value_sizes():
    value = (_t(10), {"x": _t(8, torch.bfloat16)}, [_t(2, torch.int64)])
    assert nbytes(value) == 40 + 16 + 16
    c = TextEmbedCache(max_entries=4)
    c.put(("enc", "p", 77), value)
    assert c.stats()["bytes"] == 72
    assert c.get(("enc", "p", 77)) is value


def test_nbytes_rejects_unknown_type():
    with pytest.raises(TypeError):
        nbytes("not a tensor")


def test_stats_counts_hits_and_misses():
    c = TextEmbedCache(max_entries=4)
    c.put("a", _t(1))
    c.get("a")
    c.get("a")
    c.get("zzz")
    s = c.stats()
    assert s == {"hits": 2, "misses": 1, "evictions": 0, "entries": 1, "bytes": 4}


def test_bypass_for_text_encoder_lora():
    assert bypass(True) is True
    assert bypass(False) is False


def test_constructor_validates_limits():
    with pytest.raises(ValueError):
        TextEmbedCache(max_entries=0)


def test_encode_cached_shares_one_entry_across_adapters():
    from loramux.textcache import encode_cached
    c = TextEmbedCache(max_entries=8)
    calls = []

    def enc(prompts):
        calls.append(list(prompts))
        return [torch.full((2, 4), float(len(calls))) for _ in prompts]

    # the same prompt under two different adapters: one encode, one shared entry
    keys = [("enc", "shared prompt"), ("enc", "shared prompt"), ("enc", "other")]
    res, n = encode_cached(c, enc, keys)
    assert n == 2 and calls == [["shared prompt", "other"]]
    assert res[0] is res[1]
    assert c.stats()["entries"] == 2 and c.stats()["misses"] == 2
    res2, n2 = encode_cached(c, enc, keys)
    assert n2 == 0 and calls[-1] == ["shared prompt", "other"]     # all hits, encode not called again
    assert c.stats()["hits"] == 3


def test_encode_cached_bypass_reencodes_and_never_stores():
    from loramux.textcache import encode_cached
    c = TextEmbedCache(max_entries=8)
    enc = lambda prompts: [torch.zeros(2, 2) for _ in prompts]
    keys = [("enc", "secret"), ("enc", "secret")]
    res, n = encode_cached(c, enc, keys, bypass_fn=lambda k: k[1] == "secret")
    assert n == 2                                  # bypassed keys always re-encode (text-encoder LoRA)
    assert c.stats()["entries"] == 0               # and are never cached


def test_nbytes_none_is_zero():
    assert nbytes(None) == 0
