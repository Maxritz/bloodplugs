"""High-repeat small/medium INT4 dispatch boundary probe using the embedded kernels.

Compares control 4x8, 8x4, 8x8, and c8 from build/gemm_gfx1031.hsaco on shapes
with K % 128 == 0. Event-timed bursts of `inner` launches, 11 interleaved rounds.
Run: python tests/i4_small_dispatch_probe.py
"""
import ctypes
import os
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i4_v2_experiments as H

hip = H.hip
ROOT = H.ROOT


def main():
    mod = H.Mod(os.path.join(ROOT, "build", "gemm_gfx1031.hsaco"))
    rng = np.random.default_rng(71)
    ev0 = ctypes.c_void_p(); ev1 = ctypes.c_void_p()
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev0)))
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev1)))

    # (label, kernel, tm, tn, block)
    cands = [
        ("ctrl", "gemm_nt_i4_kernel", 64, 64, 128),
        ("8x4", "gemm_nt_i4_8x4_kernel", 64, 64, 128),
        ("8x8", "gemm_nt_i4_8x8_kernel", 64, 128, 128),
        ("c8", "gemm_nt_i4_c8_kernel", 128, 128, 256),
    ]
    shapes = [
        (128, 128, 128), (256, 256, 256), (384, 384, 384), (512, 512, 512),
        (640, 640, 640), (768, 768, 768), (1024, 1024, 1024),
        (128, 512, 512), (256, 512, 512), (128, 1024, 1024), (256, 1024, 1024),
        (128, 2048, 2048), (256, 2048, 2048), (512, 2048, 2048),
    ]
    for (m, n, k) in shapes:
        ar = rng.integers(-8, 8, size=(m, k), dtype=np.int16)
        br = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
        a, b = H.pack_i4(ar), H.pack_i4(br)
        c = np.zeros((m, n), dtype=np.int32)
        da = ctypes.c_void_p(); db = ctypes.c_void_p(); dc = ctypes.c_void_p()
        H.ck("malloc", hip.hipMalloc(ctypes.byref(da), a.nbytes))
        H.ck("malloc", hip.hipMalloc(ctypes.byref(db), b.nbytes))
        H.ck("malloc", hip.hipMalloc(ctypes.byref(dc), c.nbytes))
        H.ck("h2d", hip.hipMemcpy(da, a.ctypes.data_as(ctypes.c_void_p), a.nbytes, 1))
        H.ck("h2d", hip.hipMemcpy(db, b.ctypes.data_as(ctypes.c_void_p), b.nbytes, 1))
        ops = 2.0 * m * n * k
        inner = 64 if m <= 384 else (32 if m <= 768 else (16 if m <= 1024 else 12))
        samples = {lab: [] for lab, *_ in cands}
        grids = {}
        for lab, name, tm, tn, blk in cands:
            gx, gy = (n + tn - 1) // tn, (m + tm - 1) // tm
            grids[lab] = gx * gy
            for _ in range(2 * inner):
                mod.launch(name, gx, gy, m, n, k, 4, da.value, db.value, dc.value, blk)
        H.ck("sync", hip.hipDeviceSynchronize())
        for _r in range(11):
            for lab, name, tm, tn, blk in cands:
                gx, gy = (n + tn - 1) // tn, (m + tm - 1) // tm
                H.ck("record", hip.hipEventRecord(ev0, None))
                for _ in range(inner):
                    mod.launch(name, gx, gy, m, n, k, 4, da.value, db.value, dc.value, blk)
                H.ck("record", hip.hipEventRecord(ev1, None))
                H.ck("eventSync", hip.hipEventSynchronize(ev1))
                ms = ctypes.c_float()
                H.ck("elapsed", hip.hipEventElapsedTime(ctypes.byref(ms), ev0, ev1))
                samples[lab].append(max(ms.value, 0.0) / inner)
                H.ck("sync", hip.hipDeviceSynchronize())
        tiles_c8 = grids["c8"]
        print(f"-- {m}x{n}x{k}  (c8 blocks={tiles_c8}, 8x4 blocks={grids['8x4']}) --")
        for lab, *_ in cands:
            s = samples[lab]; med = statistics.median(s)
            tops = ops / med / 1e9 if med > 0 else 0.0
            varp = (max(s) - min(s)) / med * 100.0 if med > 0 else float("inf")
            print(f"  {lab:5s} {med:9.5f} ms  {tops:7.3f} TOPS  var {varp:5.1f}%")
        H.ck("free", hip.hipFree(da)); H.ck("free", hip.hipFree(db)); H.ck("free", hip.hipFree(dc))
    H.ck("eventDestroy", hip.hipEventDestroy(ev0))
    H.ck("eventDestroy", hip.hipEventDestroy(ev1))


if __name__ == "__main__":
    main()
