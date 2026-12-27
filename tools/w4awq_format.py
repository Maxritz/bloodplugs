"""Experimental W4A16+AWQ export format (.w4awq v1) reader/writer.

Binary layout (little-endian):
  64-byte header: magic "W4AWQ1\\0\\0", u32 version=1, u32 header_bytes=64,
    u32 n_tensors, u32 reserved=0, u64 directory_offset=64,
    u64 directory_bytes, u64 data_offset (16-byte aligned), u64 total_bytes,
    u64 flags=0.
  directory: UTF-8 JSON describing tensors and payload offsets relative to
    data_offset with per-payload byte sizes and SHA-256 digests.
  data: 16-byte aligned payloads:
    packed weights  uint8 [n, k/2] (canonical pair-interleaved)
    scales          float16 [k/32, n] transposed kernel layout
    zeros           float16 [k/32, n] transposed kernel layout (mode 0 only; null for modes 1/2)
    inv_scale       float16 [k] per-input-channel AWQ activation scales

The format preserves the existing asymmetric/symmetric W4A16 weight contract
and adds the small AWQ activation-scale metadata; it does not create or imply
full-precision weight copies. Production W4A16/INT4 blobs are untouched.
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np

MAGIC = b"W4AWQ1\x00\x00"
VERSION = 1
HEADER = struct.Struct("<8sIIIIQQQQQ")
HEADER_BYTES = HEADER.size
assert HEADER_BYTES == 64


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _pad16(n: int) -> int:
    return (n + 15) & ~15


def write_w4awq(path: str | Path, tensors: list[dict], *, model_sha256: str,
                candidate: str, extra: dict | None = None) -> dict:
    """Write tensors to a .w4awq v1 file. Returns the directory metadata."""
    path = Path(path)
    chunks: list[bytes] = []
    entries = []
    rel = 0
    for t in tensors:
        name = t["name"]
        n, k = int(t["n"]), int(t["k"])
        mode = int(t.get("mode", 0))
        packed = np.ascontiguousarray(t["packed"], dtype=np.uint8)
        scales = np.ascontiguousarray(t["scales_t"], dtype=np.float16)
        zeros = t.get("zeros_t")
        inv = np.ascontiguousarray(t["inv_scale"], dtype=np.float16)
        if packed.shape != (n, k // 2):
            raise ValueError(f"{name}: packed shape {packed.shape} != {(n, k // 2)}")
        if scales.shape != (k // 32, n):
            raise ValueError(f"{name}: scales_t shape {scales.shape} != {(k // 32, n)}")
        if zeros is None:
            if mode == 0:
                raise ValueError(f"{name}: mode 0 requires zeros_t")
            zeros_b = None
        else:
            zeros = np.ascontiguousarray(zeros, dtype=np.float16)
            if zeros.shape != (k // 32, n):
                raise ValueError(f"{name}: zeros_t shape {zeros.shape} != {(k // 32, n)}")
            zeros_b = zeros.tobytes(order="C")
        if inv.shape != (k,):
            raise ValueError(f"{name}: inv_scale shape {inv.shape} != {(k,)}")
        payloads = [
            ("packed", packed.tobytes(order="C")),
            ("scales", scales.tobytes(order="C")),
        ]
        if zeros_b is not None:
            payloads.append(("zeros", zeros_b))
        payloads.append(("inv_scale", inv.tobytes(order="C")))
        e = {"name": name, "n": n, "k": k, "mode": mode,
             "meta_layout": "transposed_k32_n", "flags": mode}
        for key, b in payloads:
            pad = _pad16(rel) - rel
            if pad:
                chunks.append(b"\x00" * pad)
                rel += pad
            e[key] = {"offset": rel, "bytes": len(b), "sha256": _sha(b)}
            chunks.append(b)
            rel += len(b)
        entries.append(e)
    data = b"".join(chunks)
    for key in ("packed", "scales", "inv_scale"):
        for e in entries:
            if key not in e:
                raise ValueError(f"{e['name']}: missing {key}")
    directory = {
        "format": "bloodplugs.w4awq", "version": VERSION,
        "model_sha256": model_sha256, "candidate": candidate,
        "weight_contract": "canonical pair-interleaved 4-bit; fp16 metadata [K/32,N]; mode 0 unsigned/zeros, 1 symmetric z=8, 2 signed two's complement",
        "tensors": entries,
        **(extra or {}),
    }
    dir_b = json.dumps(directory, separators=(",", ":"), sort_keys=True).encode("utf-8")
    data_offset = _pad16(HEADER_BYTES + len(dir_b))
    pad_dir = data_offset - (HEADER_BYTES + len(dir_b))
    total_bytes = data_offset + len(data)
    header = HEADER.pack(MAGIC, VERSION, HEADER_BYTES, len(entries), 0,
                         HEADER_BYTES, len(dir_b), data_offset, total_bytes, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(header)
        f.write(dir_b)
        f.write(b"\x00" * pad_dir)
        f.write(data)
    return {"path": str(path), "bytes": total_bytes,
            "file_sha256": _sha(path.read_bytes()),
            "n_tensors": len(entries), "directory": directory}


def read_w4awq_header(path: str | Path) -> tuple[dict, dict]:
    path = Path(path)
    with path.open("rb") as f:
        raw = f.read(HEADER_BYTES)
        if len(raw) != HEADER_BYTES:
            raise ValueError("w4awq: truncated header")
        magic, version, header_bytes, n_tensors, reserved, dir_off, dir_bytes, data_off, total_bytes, flags = HEADER.unpack(raw)
        if magic != MAGIC:
            raise ValueError("w4awq: bad magic")
        if version != VERSION or header_bytes != HEADER_BYTES:
            raise ValueError(f"w4awq: unsupported version/header {version}/{header_bytes}")
        if dir_off != HEADER_BYTES or total_bytes != path.stat().st_size:
            raise ValueError("w4awq: inconsistent offsets/size")
        if data_off < dir_off + dir_bytes or data_off > total_bytes:
            raise ValueError("w4awq: bad data offset")
        f.seek(dir_off)
        dir_b = f.read(dir_bytes)
        if len(dir_b) != dir_bytes:
            raise ValueError("w4awq: truncated directory")
        directory = json.loads(dir_b.decode("utf-8"))
        if directory.get("format") != "bloodplugs.w4awq" or directory.get("version") != VERSION:
            raise ValueError("w4awq: bad directory format/version")
        if len(directory.get("tensors", [])) != n_tensors:
            raise ValueError("w4awq: tensor count mismatch")
        hdr = {"version": version, "n_tensors": n_tensors, "directory_offset": dir_off,
               "directory_bytes": dir_bytes, "data_offset": data_off,
               "total_bytes": total_bytes, "flags": flags}
    return hdr, directory


def load_w4awq(path: str | Path, verify_hashes: bool = True) -> dict:
    """Load and validate a .w4awq v1 file into numpy arrays (experimental loader)."""
    path = Path(path)
    hdr, directory = read_w4awq_header(path)
    data_off = hdr["data_offset"]
    total = hdr["total_bytes"]
    tensors = {}
    with path.open("rb") as f:
        for e in directory["tensors"]:
            name = e["name"]
            n, k, mode = int(e["n"]), int(e["k"]), int(e["mode"])
            out = {"n": n, "k": k, "mode": mode, "meta_layout": e.get("meta_layout"),
                   "flags": e.get("flags", mode)}
            for key, out_key, dtype, shape in (
                ("packed", "packed", np.uint8, (n, k // 2)),
                ("scales", "scales_t", np.float16, (k // 32, n)),
                ("inv_scale", "inv_scale", np.float16, (k,)),
            ):
                p = e[key]
                off = data_off + int(p["offset"])
                nb = int(p["bytes"])
                if off < data_off or off + nb > total:
                    raise ValueError(f"w4awq: {name}.{key} out of bounds")
                f.seek(off)
                b = f.read(nb)
                if len(b) != nb:
                    raise ValueError(f"w4awq: {name}.{key} truncated")
                if verify_hashes and _sha(b) != p["sha256"]:
                    raise ValueError(f"w4awq: {name}.{key} sha256 mismatch")
                arr = np.frombuffer(b, dtype=dtype).reshape(shape).copy()
                out[out_key] = arr
            z = e.get("zeros")
            if z is not None:
                off = data_off + int(z["offset"]); nb = int(z["bytes"])
                if off < data_off or off + nb > total:
                    raise ValueError(f"w4awq: {name}.zeros out of bounds")
                f.seek(off); b = f.read(nb)
                if len(b) != nb:
                    raise ValueError(f"w4awq: {name}.zeros truncated")
                if verify_hashes and _sha(b) != z["sha256"]:
                    raise ValueError(f"w4awq: {name}.zeros sha256 mismatch")
                out["zeros_t"] = np.frombuffer(b, dtype=np.float16).reshape(k // 32, n).copy()
            else:
                out["zeros_t"] = None
            tensors[name] = out
    return {"header": hdr, "directory": directory, "tensors": tensors}
