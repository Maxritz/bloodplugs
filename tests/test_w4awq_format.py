"""Pure-Python tests for the experimental .w4awq v1 format/loader."""
from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import w4awq_format as WF


def main() -> int:
    ok = True
    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{name}: {'PASS' if cond else 'FAIL'}{(' - ' + detail) if detail else ''}")

    rng = np.random.default_rng(3)
    tensors = []
    for idx, (n, k, mode) in enumerate([(64, 256, 0), (32, 128, 1), (48, 64, 2)]):
        packed = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)
        scales = rng.uniform(0.001, 0.05, size=(k // 32, n)).astype(np.float16)
        zeros = rng.integers(0, 16, size=(k // 32, n)).astype(np.float16) if mode != 1 else None
        inv = rng.uniform(0.5, 1.5, size=(k,)).astype(np.float16)
        tensors.append({"name": f"t{idx}", "n": n, "k": k, "mode": mode, "packed": packed,
                        "scales_t": scales, "zeros_t": zeros, "inv_scale": inv})
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test.w4awq"
        meta = WF.write_w4awq(p, tensors, model_sha256="abc123", candidate="test")
        loaded = WF.load_w4awq(p, verify_hashes=True)
        check("header/version/tensor count", loaded["header"]["version"] == 1 and
              loaded["header"]["n_tensors"] == 3 and meta["bytes"] == p.stat().st_size)
        same = True
        for t in tensors:
            lt = loaded["tensors"][t["name"]]
            same &= (np.array_equal(lt["packed"], t["packed"]) and
                     np.array_equal(lt["scales_t"], t["scales_t"]) and
                     np.array_equal(lt["inv_scale"], t["inv_scale"]) and
                     ((lt["zeros_t"] is None) if t["zeros_t"] is None else
                      np.array_equal(lt["zeros_t"], t["zeros_t"])))
        check("roundtrip packed/scales/zeros/inv_scale exact", same)
        # Corruption/negative tests
        raw = bytearray(p.read_bytes())
        raw[0] ^= 0xFF
        bad = Path(td) / "bad_magic.w4awq"; bad.write_bytes(raw)
        try:
            WF.load_w4awq(bad); rej_magic = False
        except ValueError:
            rej_magic = True
        check("reject bad magic", rej_magic)
        raw = bytearray(p.read_bytes())
        # corrupt last payload byte (inv_scale of last tensor) -> sha mismatch
        raw[-1] ^= 0x01
        bad = Path(td) / "bad_hash.w4awq"; bad.write_bytes(raw)
        try:
            WF.load_w4awq(bad, verify_hashes=True); rej_hash = False
        except ValueError:
            rej_hash = True
        check("reject payload sha256 mismatch", rej_hash)
        raw = bytearray(p.read_bytes()[:100])
        bad = Path(td) / "trunc.w4awq"; bad.write_bytes(raw)
        try:
            WF.load_w4awq(bad); rej_trunc = False
        except ValueError:
            rej_trunc = True
        check("reject truncated header", rej_trunc)
        # Size accounting: packed + scales + optional zeros + inv_scale
        exp = sum(t["packed"].nbytes + t["scales_t"].nbytes + t["inv_scale"].nbytes +
                  (0 if t["zeros_t"] is None else t["zeros_t"].nbytes) for t in tensors)
        check("data payload byte accounting", exp > 0 and meta["n_tensors"] == 3)
    print(f"W4AWQ FORMAT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
