"""Packed adapter blob, the .lmx file (HANDOFF 11.1).

Normalize once at registration, write one file per adapter, never touch safetensors on the
request path.

File layout (little-endian)
  [0:4)    magic b"LMX1"
  [4:8)    uint32 header length (bytes of UTF-8 JSON)
  [8:16)   uint64 payload offset (multiple of 256)
  [16:..)  header JSON, padded with spaces up to the payload offset
  payload  for each layer in engine order: A[r, d_in] then B[d_out, r], bf16, native rank (not
           padded to R_max). Every tensor starts on a 256-byte boundary.

Header keys (HANDOFF 11.1): base_model, dtype, r_max_bucket, composed, sha256,
  layers: [{key, d_in, d_out, r, offset_A, offset_B}]   offsets are bytes from the payload start
plus: format, version, alignment, payload_bytes, meta.
sha256 is the hash of the payload bytes; write() names files <sha256>.lmx.

A directory of .lmx files can carry a manifest.json: {adapter_id: {file, sha256, ...}}.
"""
from __future__ import annotations
import hashlib
import json
import mmap
import os
import struct
import tempfile

import numpy as np
import torch

MAGIC = b"LMX1"
VERSION = 1
ALIGN = 256
PREAMBLE = 16
MANIFEST = "manifest.json"
RANK_BUCKETS = (16, 32, 64, 128, 256, 512)
_DTYPES = {"bf16": torch.bfloat16}


def align(n: int, a: int = ALIGN) -> int:
    return (int(n) + a - 1) // a * a


def r_bucket(r: int) -> int:
    for b in RANK_BUCKETS:
        if r <= b:
            return b
    return align(r, 128)


def layout(items, elem_size: int = 2):
    """items: [(key, d_in, d_out, r)] in engine order -> (layers with byte offsets, payload_bytes)."""
    layers, off = [], 0
    for key, d_in, d_out, r in items:
        oa = align(off)
        ob = align(oa + r * d_in * elem_size)
        off = ob + d_out * r * elem_size
        layers.append(dict(key=key, d_in=int(d_in), d_out=int(d_out), r=int(r), offset_A=oa, offset_B=ob))
    return layers, align(off)


def u8_view(buf: torch.Tensor, byte_off: int, shape, dtype) -> torch.Tensor:
    """Typed view into a uint8 buffer."""
    n = int(np.prod(shape)) * torch.empty((), dtype=dtype).element_size()
    return buf[byte_off:byte_off + n].view(dtype).view(*shape)


def pack_into(buf: torch.Tensor, layers, tensors, dtype=torch.bfloat16):
    """Write each layer's A and B into a uint8 buffer at the layout offsets (converts to dtype)."""
    for li in layers:
        a, b = tensors[li["key"]]
        r, d_in, d_out = li["r"], li["d_in"], li["d_out"]
        if r == 0:
            continue
        u8_view(buf, li["offset_A"], (r, d_in), dtype).copy_(a)
        u8_view(buf, li["offset_B"], (d_out, r), dtype).copy_(b)


def _items(tensors, order):
    keys = list(order) if order is not None else list(tensors)
    missing = [k for k in tensors if k not in set(keys)]
    if missing:
        raise KeyError(f"layers not in order: {missing[:5]}")
    items = []
    for k in keys:
        if k not in tensors:
            continue
        a, b = tensors[k]
        if a.dim() != 2 or b.dim() != 2 or b.shape[1] != a.shape[0]:
            raise ValueError(f"{k}: bad shapes A{tuple(a.shape)} B{tuple(b.shape)}")
        items.append((k, a.shape[1], b.shape[0], a.shape[0]))
    return items


def _fuse(tensors, fuse):
    """Compose fused projections at write time (HANDOFF 3.3).

    fuse: {fused_key: [member, ...]} in output order; a member is a key or (key, d_out). A member the
    adapter does not target becomes a zero block (needs its d_out).
    """
    from .formats.normalize import compose_fused
    out = dict(tensors)
    for fk, members in fuse.items():
        parts, d_in, any_hit = [], None, False
        for m in members:
            key, d = (m, None) if isinstance(m, str) else (m[0], int(m[1]))
            if key in out:
                a, b = out.pop(key)
                parts.append((a.float(), b.float()))
                d_in, any_hit = a.shape[1], True
            else:
                if d is None:
                    raise ValueError(f"{fk}: member {key} missing and its d_out is unknown")
                parts.append((None, d))
        if not any_hit:
            continue
        parts = [(torch.zeros(0, d_in), torch.zeros(p[1], 0)) if p[0] is None else p for p in parts]
        out[fk] = compose_fused(parts)
    return out


def write(path, tensors, *, base_model: str = "", order=None, composed: bool = False, fuse=None,
          meta=None, dtype: str = "bf16") -> dict:
    """Write a canonical adapter {key: (A[r, d_in], B[d_out, r])} (alpha/r folded) as .lmx.

    path: file path, or a directory (the file becomes <dir>/<sha256>.lmx). Inputs of any float dtype
    are converted to bf16. Returns the header, with "file" set to the written path.
    """
    if dtype not in _DTYPES:
        raise ValueError(f"unsupported dtype {dtype}")
    tdt = _DTYPES[dtype]
    if fuse:
        tensors = _fuse(tensors, fuse)
        composed = True
    items = _items(tensors, order)
    layers, nbytes = layout(items, torch.empty((), dtype=tdt).element_size())
    payload = torch.zeros(nbytes, dtype=torch.uint8)
    pack_into(payload, layers, tensors, tdt)
    pnp = payload.numpy()
    sha = hashlib.sha256(pnp.data).hexdigest()
    header = dict(format="lmx", version=VERSION, base_model=base_model, dtype=dtype,
                  r_max_bucket=r_bucket(max((li["r"] for li in layers), default=0)), composed=bool(composed),
                  alignment=ALIGN, payload_bytes=nbytes, sha256=sha, layers=layers, meta=meta or {})
    hj = json.dumps(header, separators=(",", ":")).encode()
    poff = align(PREAMBLE + len(hj))
    if os.path.isdir(path):
        path = os.path.join(path, f"{sha}.lmx")
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(MAGIC + struct.pack("<IQ", len(hj), poff))
        f.write(hj)
        f.write(b" " * (poff - PREAMBLE - len(hj)))
        f.write(pnp.data)
    os.replace(tmp, path)
    header["file"] = str(path)
    return header


def read_header(path):
    """-> (header dict, payload byte offset)."""
    with open(path, "rb") as f:
        pre = f.read(PREAMBLE)
        if len(pre) < PREAMBLE or pre[:4] != MAGIC:
            raise ValueError(f"{path}: not an .lmx file")
        hlen, poff = struct.unpack("<IQ", pre[4:])
        header = json.loads(f.read(hlen))
    if header.get("version") != VERSION:
        raise ValueError(f"{path}: unsupported .lmx version {header.get('version')}")
    if poff % ALIGN or poff < PREAMBLE + hlen:
        raise ValueError(f"{path}: bad payload offset {poff}")
    return header, poff


class LmxFile:
    """mmap-backed reader. Tensors it returns are zero-copy views into the mapping."""

    def __init__(self, path):
        self.path = str(path)
        self.header, self.payload_offset = read_header(path)
        self.dtype = _DTYPES[self.header["dtype"]]
        self.payload_bytes = int(self.header["payload_bytes"])
        self._f = open(path, "rb")
        size = os.fstat(self._f.fileno()).st_size
        if size < self.payload_offset + self.payload_bytes:
            self._f.close()
            raise ValueError(f"{path}: truncated ({size} bytes)")
        # ACCESS_COPY gives a writable (private) mapping, so torch.frombuffer does not warn.
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_COPY)
        self.payload = torch.frombuffer(self._mm, dtype=torch.uint8, count=self.payload_bytes,
                                        offset=self.payload_offset)
        self.layers = {li["key"]: li for li in self.header["layers"]}

    def layer(self, key):
        li = self.layers[key]
        r, d_in, d_out = li["r"], li["d_in"], li["d_out"]
        return (u8_view(self.payload, li["offset_A"], (r, d_in), self.dtype),
                u8_view(self.payload, li["offset_B"], (d_out, r), self.dtype))

    def tensors(self, copy: bool = False):
        out = {k: self.layer(k) for k in self.layers}
        if copy:
            out = {k: (a.clone(), b.clone()) for k, (a, b) in out.items()}
        return out

    def verify(self) -> bool:
        return hashlib.sha256(self.payload.numpy().data).hexdigest() == self.header["sha256"]

    def close(self):
        self.payload = None
        try:
            self._mm.close()
        except BufferError:      # caller still holds views; the mapping goes away with them
            pass
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def load(path):
    """-> (tensors copied out of the file, header)."""
    with LmxFile(path) as f:
        return f.tensors(copy=True), f.header


def payload_bytes_for(layer_shapes, r: int, elem_size: int = 2) -> int:
    """Payload size of an adapter with rank r on every listed layer: {key: (d_in, d_out)}."""
    return layout([(k, di, do, r) for k, (di, do) in layer_shapes.items()], elem_size)[1]


# Manifest

def load_manifest(dirpath) -> dict:
    p = os.path.join(dirpath, MANIFEST)
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return json.load(f)


def update_manifest(dirpath, adapter_id: str, header: dict, **extra) -> dict:
    """Add or replace one entry; atomic rewrite. Returns the manifest."""
    m = load_manifest(dirpath)
    ranks: dict = {}
    for li in header["layers"]:
        ranks[str(li["r"])] = ranks.get(str(li["r"]), 0) + 1
    m[adapter_id] = dict(file=os.path.basename(header.get("file", f"{header['sha256']}.lmx")),
                         sha256=header["sha256"], payload_bytes=header["payload_bytes"],
                         base_model=header.get("base_model", ""), n_layers=len(header["layers"]),
                         ranks=ranks, composed=header.get("composed", False), **extra)
    fd, tmp = tempfile.mkstemp(dir=dirpath, suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(m, f, indent=1, sort_keys=True)
    os.replace(tmp, os.path.join(dirpath, MANIFEST))
    return m


def resolve(dirpath, adapter_id: str) -> str:
    return os.path.join(dirpath, load_manifest(dirpath)[adapter_id]["file"])
