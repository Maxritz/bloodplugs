"""Unit tests for the production INT4 c8 benchmark model helper (no GPU required)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import int4_c8_model as I4


def main() -> int:
    ok = True
    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{name}: {'PASS' if cond else 'FAIL'}{(' - ' + detail) if detail else ''}")

    # Signed nibble packing contract: low nibble even k, high nibble odd k, two's complement.
    q = np.array([[-8, -1, 0, 7, -7, 1, 3, -4]], dtype=np.int16)
    p = I4.pack_signed_i4(q)
    expected = np.array([[(0x8) | (0xF << 4), (0x0) | (0x7 << 4), (0x9) | (0x1 << 4), (0x3) | (0xC << 4)]], dtype=np.uint8)
    u = I4.unpack_signed_i4(p, 8)
    check("signed int4 packing: low nibble even k, high nibble odd k, two's complement",
          np.array_equal(p, expected) and np.array_equal(u.astype(np.int16), q))

    # Per-row symmetric quantisation scales/bounds/determinism.
    rng = np.random.default_rng(5)
    W = rng.standard_normal((8, 64)).astype(np.float32) * 0.3
    W[0] = 0.0
    wp, ws, wq = I4.quantize_rows_symmetric(W)
    deq = I4.dequant_rows_symmetric(wp, ws, 64)
    q_ok = (ws.shape == (8,) and wp.shape == (8, 32) and wq.shape == (8, 64) and
            int(wq.min()) >= -7 and int(wq.max()) <= 7 and np.all(ws > 0) and
            np.allclose(ws[0], 1.0) and np.all(wq[0] == 0) and
            np.allclose(ws[1:], np.max(np.abs(W[1:]), axis=1) / 7.0, rtol=1e-6) and
            np.allclose(deq, wq.astype(np.float32) * ws[:, None], atol=1e-6))
    wp2, ws2, _ = I4.quantize_rows_symmetric(W)
    q_ok &= bool(np.array_equal(wp, wp2) and np.array_equal(ws, ws2))
    check("per-row symmetric INT4 quantisation: bounds, zero-row scale, determinism, dequant", q_ok)

    # Production dispatch mirror used for reporting.
    cases = {
        (1, 3072, 2048): "gemv_i4",
        (8, 8192, 2048): "gemv_i4",
        (128, 3072, 2048): "8x4",   # blocks=1*24=24 < 32
        (128, 8192, 2048): "c8",    # blocks=1*64=64 >= 32
        (512, 2048, 8192): "c8",    # blocks=4*16=64
        (2048, 2048, 2056): "8x8",  # K%128 != 0; M,N>=2048
        (2048, 64, 2048): "8x4",
        (16, 64, 2048): "control",
        (1, 128256, 2048): "gemv_i4",
    }
    disp_ok = True
    for (m, n, k), exp in cases.items():
        got = I4.selected_i4_path(m, n, k)
        if got != exp:
            disp_ok = False
            print(f"  dispatch mismatch {m}x{n}x{k}: got={got} expected={exp}")
    check("selected_i4_path mirrors production INT4 dispatch policy (c8/8x8/8x4/GEMV/control)", disp_ok)

    # LM head q8? model class constants.
    check("protocol constants", I4.PROTOCOL_VERSION == 1 and I4.PROTOCOL_NAME.endswith("v1"))

    print(f"INT4 C8 MODEL UNIT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
