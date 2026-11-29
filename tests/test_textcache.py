import torch

from loramux.textcache import PromptEmbedCache, stack


def _encoder(calls):
    def enc(prompts):
        calls.append(list(prompts))
        n = len(prompts)
        emb = torch.stack([torch.full((4, 3), float(len(p))) for p in prompts])
        return emb, torch.arange(n, dtype=torch.float32)[:, None] + 100 * torch.tensor([[len(p)] for p in prompts])
    return enc


def test_batched_encode_only_misses_and_dedups():
    calls = []
    c = PromptEmbedCache()
    enc = _encoder(calls)
    v = c.get_or_encode("t5", ["ab", "abc", "ab"], 77, enc)
    assert calls == [["ab", "abc"]]                     # one batched call, duplicates removed
    assert v[0][0].shape == (1, 4, 3) and torch.equal(v[0][0], v[2][0])
    v2 = c.get_or_encode("t5", ["abc", "abcd"], 77, enc)
    assert calls[-1] == ["abcd"] and len(calls) == 2
    assert torch.equal(v2[0][0], v[1][0])
    emb, _ = stack(v2)
    assert emb.shape == (2, 4, 3) and emb[1, 0, 0] == 4.0


def test_key_includes_encoder_and_max_len():
    calls = []
    c = PromptEmbedCache()
    enc = _encoder(calls)
    c.get_or_encode("t5", ["x"], 77, enc)
    c.get_or_encode("t5", ["x"], 128, enc)
    c.get_or_encode("clip", ["x"], 77, enc)
    assert len(calls) == 3 and len(c) == 3


def test_lru_eviction_by_entries_and_bytes():
    c = PromptEmbedCache(max_entries=2)
    for p in "abc":
        c.put("e", p, 1, torch.zeros(4))
    assert c.get("e", "a", 1) is None and c.get("e", "c", 1) is not None
    c = PromptEmbedCache(max_entries=100, max_bytes=40)
    c.put("e", "a", 1, torch.zeros(4))                  # 16 B
    c.put("e", "b", 1, torch.zeros(4))
    c.get("e", "a", 1)                                  # a is now newest
    c.put("e", "c", 1, torch.zeros(4))                  # 48 B > 40: evicts b
    assert c.get("e", "b", 1) is None and c.get("e", "a", 1) is not None
    assert c.stats()["bytes"] <= 40 and c.stats()["evictions"] == 1


def test_bypass_for_text_encoder_lora():
    calls = []
    c = PromptEmbedCache()
    enc = _encoder(calls)
    c.get_or_encode("t5", ["x"], 77, enc, bypass=True)
    c.get_or_encode("t5", ["x"], 77, enc, bypass=True)
    assert len(calls) == 2 and len(c) == 0


def test_cached_rows_do_not_pin_the_batch():
    c = PromptEmbedCache()
    big = torch.zeros(64, 10)
    v = c.get_or_encode("e", [str(i) for i in range(64)], 1, lambda ps: big)
    assert v[0].untyped_storage().nbytes() == 10 * 4
