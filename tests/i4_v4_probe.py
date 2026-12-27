"""SCMU v4 probe: 8x16 lane tile (128 acc) vs frozen c8 (8x8, 64 acc).

Exactness first (strict shapes M,N,K % 128 == 0), then round-robin HIP-event
bursts. Run: python tests/i4_v4_probe.py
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
    gemm = H.Mod(os.path.join(ROOT, "build", "gemm_gfx1031.hsaco"))
    v4 = H.Mod(os.path.join(ROOT, "build", "i4_v4_gfx1031.hsaco"))
    rng = np.random.default_rng(83)
    ev0 = ctypes.c_void_p(); ev1 = ctypes.c_void_p()
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev0)))
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev1)))

    v4names = ["i4v4_8x16_s128_u1_kernel", "i4v4_8x16_s128_u2_kernel", "i4v4_8x16_s128_u4_kernel",
               "i4v4_8x16_s132_u1_kernel", "i4v4_8x16_s132_u2_kernel", "i4v4_8x16_s132_u4_kernel"]
    print("== exactness ==")
    ok_all = True
    for name in v4names:
        ok = True
        for (m, n, k) in [(128, 128, 128), (256, 256, 256), (512, 512, 512), (256, 512, 256), (512, 256, 512)]:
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
            gx, gy = n // 128, m // 128
            v4.launch(name, gx, gy, m, n, k, 4, da.value, db.value, dc.value, 128)
            H.ck("sync", hip.hipDeviceSynchronize())
            H.ck("d2h", hip.hipMemcpy(c.ctypes.data_as(ctypes.c_void_p), dc, c.nbytes, 2))
            ref = ar.astype(np.int64) @ br.astype(np.int64).T
            if not (c.astype(np.int64) == ref).all():
                ok = False
            H.ck("free", hip.hipFree(da)); H.ck("free", hip.hipFree(db)); H.ck("free", hip.hipFree(dc))
        ok_all &= ok
        print(f"  {name:30s}: {'PASS' if ok else 'FAIL'}")

    shapes = [(512, 512, 512), (768, 768, 768), (1024, 1024, 1024), (2048, 2048, 2048),
              (3072, 3072, 3072), (4096, 4096, 4096), (128, 4096, 4096), (512, 4096, 4096)]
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
        inner = 8 if m >= 1024 else 12
        cands = [("c8", gemm, "gemm_nt_i4_c8_kernel", 128, 128, 256)] + \
                [(nm.replace("i4v4_8x16_", "").replace("_kernel", ""), v4, nm, 128, 128, 128) for nm in v4names]
        samples = {lab: [] for lab, *_ in cands}
        for lab, mod, name, tm, tn, blk in cands:
            gx, gy = (n + tn - 1) // tn, (m + tm - 1) // tm
            for _ in range(2 * inner):
                mod.launch(name, gx, gy, m, n, k, 4, da.value, db.value, dc.value, blk)
        H.ck("sync", hip.hipDeviceSynchronize())
        for _r in range(9):
            for lab, mod, name, tm, tn, blk in cands:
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
        print(f"-- shape {m}x{n}x{k} (round-robin 9 bursts x {inner}, gm=4) --")
        base_med = statistics.median(samples["c8"]) or 1.0
        for lab, *_ in cands:
            s = samples[lab]; med = statistics.median(s)
            tops = ops / med / 1e9 if med > 0 else 0.0
            varp = (max(s) - min(s)) / med * 100.0 if med > 0 else float("inf")
            print(f"  {lab:12s} {med:8.4f} ms  {tops:6.2f} TOPS  {100*tops/(H.PEAK_I4/1e12):5.1f}%  var {varp:4.1f}%  vs c8 {base_med/med:4.2f}x")
        H.ck("free", hip.hipFree(da)); H.ck("free", hip.hipFree(db)); H.ck("free", hip.hipFree(dc))
    H.ck("eventDestroy", hip.hipEventDestroy(ev0))
    H.ck("eventDestroy", hip.hipEventDestroy(ev1))
    print("RESULT:", "PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
