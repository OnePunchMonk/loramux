import json
import os
import struct

import pytest
import torch

from loramux import blob


def _ad(seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return {"blocks.0.attn.to_q": (torch.randn(4, 24, generator=g).to(dtype), torch.randn(16, 4, generator=g).to(dtype)),
            "blocks.0.ff.up": (torch.randn(8, 24, generator=g).to(dtype), torch.randn(40, 8, generator=g).to(dtype)),
            "blocks.1.attn.to_q": (torch.randn(2, 16, generator=g).to(dtype), torch.randn(16, 2, generator=g).to(dtype))}


def test_round_trip_bf16_exact(tmp_path):
    ad = _ad()
    h = blob.write(str(tmp_path), ad, base_model="toy/model", meta={"source": "unit"})
    assert os.path.basename(h["file"]) == f"{h['sha256']}.lmx"
    out, hdr = blob.load(h["file"])
    assert list(out) == list(ad)                            # engine order kept
    for k, (a, b) in ad.items():
        assert out[k][0].dtype == torch.bfloat16
        assert torch.equal(out[k][0], a.to(torch.bfloat16)) and torch.equal(out[k][1], b.to(torch.bfloat16))
    assert hdr["base_model"] == "toy/model" and hdr["dtype"] == "bf16" and hdr["composed"] is False
    assert hdr["r_max_bucket"] == 16 and hdr["meta"] == {"source": "unit"}
    assert [li["r"] for li in hdr["layers"]] == [4, 8, 2]   # native rank, not padded


def test_layout_is_256_aligned_and_native_rank(tmp_path):
    h = blob.write(str(tmp_path / "a.lmx"), _ad())
    hdr, poff = blob.read_header(h["file"])
    assert poff % 256 == 0
    for li in hdr["layers"]:
        assert li["offset_A"] % 256 == 0 and li["offset_B"] % 256 == 0
        assert li["offset_B"] >= li["offset_A"] + li["r"] * li["d_in"] * 2
    assert hdr["payload_bytes"] % 256 == 0
    size = os.path.getsize(h["file"])
    assert size == poff + hdr["payload_bytes"]
    with open(h["file"], "rb") as f:
        pre = f.read(16)
    assert pre[:4] == b"LMX1" and struct.unpack("<IQ", pre[4:])[1] == poff
    raw = sum(r * (di + do) * 2 for (r, di, do) in [(4, 24, 16), (8, 24, 40), (2, 16, 16)])
    assert raw <= hdr["payload_bytes"] < raw + 6 * 256


def test_fp32_source_halves_bytes(tmp_path):
    ad = _ad(dtype=torch.float32)
    src = sum((a.numel() + b.numel()) * 4 for a, b in ad.values())
    h = blob.write(str(tmp_path), ad)
    raw = sum((a.numel() + b.numel()) * 2 for a, b in ad.values())
    assert raw * 2 == src and h["payload_bytes"] < src


def test_mmap_views_and_verify(tmp_path):
    h = blob.write(str(tmp_path), _ad(1))
    with blob.LmxFile(h["file"]) as f:
        a, b = f.layer("blocks.0.ff.up")
        assert a.shape == (8, 24) and b.shape == (40, 8)
        assert f.verify()
        assert f.payload.numel() == f.payload_bytes
        del a, b


def test_corruption_detected(tmp_path):
    h = blob.write(str(tmp_path / "x.lmx"), _ad(2))
    hdr, poff = blob.read_header(h["file"])
    with open(h["file"], "r+b") as f:
        f.seek(poff + 3)
        c = f.read(1)[0]
        f.seek(poff + 3)
        f.write(bytes([c ^ 0xFF]))
    with blob.LmxFile(h["file"]) as f:
        assert not f.verify()
    with open(h["file"], "r+b") as f:
        f.write(b"XXXX")
    with pytest.raises(ValueError):
        blob.read_header(h["file"])


def test_fuse_composes_block_diagonal_at_write_time(tmp_path):
    g = torch.Generator().manual_seed(3)
    q = (torch.randn(2, 12, generator=g), torch.randn(8, 2, generator=g))
    v = (torch.randn(3, 12, generator=g), torch.randn(4, 3, generator=g))
    h = blob.write(str(tmp_path), {"attn.to_q": q, "attn.to_v": v},
                   fuse={"attn.qkv": ["attn.to_q", ("attn.to_k", 4), "attn.to_v"]})
    out, hdr = blob.load(h["file"])
    assert hdr["composed"] is True and list(out) == ["attn.qkv"]
    A, B = out["attn.qkv"]
    assert A.shape == (5, 12) and B.shape == (16, 5)
    x = torch.randn(3, 12)
    bf = lambda t: t.to(torch.bfloat16).float()   # noqa: E731
    exp = torch.cat([x @ bf(q[0]).T @ bf(q[1]).T, torch.zeros(3, 4), x @ bf(v[0]).T @ bf(v[1]).T], 1)
    torch.testing.assert_close(x @ A.float().T @ B.float().T, exp, atol=1e-4, rtol=1e-4)


def test_manifest(tmp_path):
    d = str(tmp_path)
    h1 = blob.write(d, _ad(4))
    h2 = blob.write(d, _ad(5))
    blob.update_manifest(d, "ink", h1)
    m = blob.update_manifest(d, "fox", h2, source="hub:me/fox")
    assert set(m) == {"ink", "fox"} and m["fox"]["source"] == "hub:me/fox"
    assert m["ink"]["ranks"] == {"4": 1, "8": 1, "2": 1}
    assert blob.resolve(d, "fox") == h2["file"]
    with open(os.path.join(d, blob.MANIFEST)) as f:
        assert json.load(f) == m


def test_payload_estimate():
    shapes = {"a": (3072, 3072), "b": (3072, 12288)}
    assert blob.payload_bytes_for(shapes, 16) == 16 * (3072 + 3072) * 2 + 16 * (3072 + 12288) * 2
