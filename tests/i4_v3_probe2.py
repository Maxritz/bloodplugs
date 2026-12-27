"""SCMU v3 probe 2: fastc8 variants, skip-cache-invalidations flag, swizzle sweep.

Run: python tests/i4_v3_probe2.py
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


def run_kernel(mod, name, tm, tn, nt, m, n, k, gm, da, db, dc):
    gx, gy = (n + tn - 1) // tn, (m + tm - 1) // tm
    mod.launch(name, gx, gy, m, n, k, gm, da.value, db.value, dc.value, nt)


def bench_round_robin(cands, m, n, k, a, b, c):
    da = ctypes.c_void_p(); db = ctypes.c_void_p(); dc = ctypes.c_void_p()
    H.ck("malloc", hip.hipMalloc(ctypes.byref(da), a.nbytes))
    H.ck("malloc", hip.hipMalloc(ctypes.byref(db), b.nbytes))
    H.ck("malloc", hip.hipMalloc(ctypes.byref(dc), c.nbytes))
    H.ck("h2d", hip.hipMemcpy(da, a.ctypes.data_as(ctypes.c_void_p), a.nbytes, 1))
    H.ck("h2d", hip.hipMemcpy(db, b.ctypes.data_as(ctypes.c_void_p), b.nbytes, 1))
    ops = 2.0 * m * n * k
    inner = 8 if m >= 1024 else 12
    samples = {lab: [] for lab, *_ in cands}
    for lab, mod, name, tm, tn, nt, g in cands:
        for _ in range(2 * inner):
            run_kernel(mod, name, tm, tn, nt, m, n, k, g, da, db, dc)
    H.ck("sync", hip.hipDeviceSynchronize())
    for _round in range(9):
        for lab, mod, name, tm, tn, nt, g in cands:
            H.ck("record", hip.hipEventRecord(H_EV0, None))
            for _ in range(inner):
                run_kernel(mod, name, tm, tn, nt, m, n, k, g, da, db, dc)
            H.ck("record", hip.hipEventRecord(H_EV1, None))
            H.ck("eventSync", hip.hipEventSynchronize(H_EV1))
            ms = ctypes.c_float()
            H.ck("elapsed", hip.hipEventElapsedTime(ctypes.byref(ms), H_EV0, H_EV1))
            samples[lab].append(max(ms.value, 0.0) / inner)
            H.ck("sync", hip.hipDeviceSynchronize())
    H.ck("free", hip.hipFree(da)); H.ck("free", hip.hipFree(db)); H.ck("free", hip.hipFree(dc))
    return samples, ops


H_EV0 = ctypes.c_void_p()
H_EV1 = ctypes.c_void_p()


def main():
    global H_EV0, H_EV1
    v3 = H.Mod(os.path.join(ROOT, "build", "i4_v3_gfx1031.hsaco"))
    v3s = H.Mod(os.path.join(ROOT, "build", "i4_v3_sc_gfx1031.hsaco"))
    v2 = H.Mod(os.path.join(ROOT, "build", "i4_v2_gfx1031.hsaco"))
    var = H.Mod(os.path.join(ROOT, "build", "i4_variants_gfx1031.hsaco"))
    rng = np.random.default_rng(53)
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(H_EV0)))
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(H_EV1)))

    print("== exactness (o2/u8 fastc8 variants) ==")
    ok_all = True
    for name in ("i4v3_fastc8_o2_kernel", "i4v3_fastc8_o2_u8_kernel", "i4v3_fastc8_u8_kernel"):
        ok = True
        for (m, n, k) in [(128, 128, 128), (128, 256, 256), (192, 128, 384), (130, 70, 384), (65, 33, 256)]:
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
            run_kernel(v3, name, 128, 128, 256, m, n, k, 2, da, db, dc)
            H.ck("sync", hip.hipDeviceSynchronize())
            H.ck("d2h", hip.hipMemcpy(c.ctypes.data_as(ctypes.c_void_p), dc, c.nbytes, 2))
            ref = ar.astype(np.int64) @ br.astype(np.int64).T
            if not (c.astype(np.int64) == ref).all():
                ok = False
            H.ck("free", hip.hipFree(da)); H.ck("free", hip.hipFree(db)); H.ck("free", hip.hipFree(dc))
        ok_all &= ok
        print(f"  {name:32s}: {'PASS' if ok else 'FAIL'}")

    print("== variants + skip-cache-invalidations (round-robin 9 bursts, HIP events) ==")
    shapes = [(1024, 1024, 1024, 2), (2048, 2048, 2048, 2), (3072, 3072, 3072, 2),
              (4096, 4096, 4096, 4), (128, 4096, 4096, 2), (512, 4096, 4096, 2)]
    for (m, n, k, gm) in shapes:
        ar = rng.integers(-8, 8, size=(m, k), dtype=np.int16)
        br = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
        a, b = H.pack_i4(ar), H.pack_i4(br)
        c = np.zeros((m, n), dtype=np.int32)
        cands = [
            ("v2 base", v2, "i4v2_base_kernel", 64, 128, 128, gm),
            ("v2 8x4", var, "i4v_8x4_kernel", 64, 64, 128, gm),
            ("c8 u4", v3, "i4v3_fastc8_kernel", 128, 128, 256, gm),
            ("c8 u4 sc", v3s, "i4v3_fastc8_kernel", 128, 128, 256, gm),
            ("c8 o2", v3, "i4v3_fastc8_o2_kernel", 128, 128, 256, gm),
            ("c8 o2 sc", v3s, "i4v3_fastc8_o2_kernel", 128, 128, 256, gm),
            ("c8 u8", v3, "i4v3_fastc8_u8_kernel", 128, 128, 256, gm),
            ("f16o2 lb5", v3, "i4v3_fast16_o2_lb5_kernel", 64, 128, 128, gm),
            ("f16o2 lb5 sc", v3s, "i4v3_fast16_o2_lb5_kernel", 64, 128, 128, gm),
        ]
        samples, ops = bench_round_robin(cands, m, n, k, a, b, c)
        print(f"-- shape {m}x{n}x{k} gm={gm} --")
        base = statistics.median(samples["v2 base"]) or 1.0
        for lab, *_ in cands:
            s = samples[lab]; med = statistics.median(s)
            tops = ops / med / 1e9 if med > 0 else 0.0
            varp = (max(s) - min(s)) / med * 100.0 if med > 0 else float("inf")
            print(f"  {lab:14s} {med:8.4f} ms  {tops:6.2f} TOPS  {100*tops/(H.PEAK_I4/1e12):5.1f}%  var {varp:4.1f}%  vs base {base/med:4.2f}x")

    print("== fastc8 sc swizzle sweep (gm in 0,1,2,4,8; round-robin 9 bursts) ==")
    for (m, n, k, _) in shapes:
        ar = rng.integers(-8, 8, size=(m, k), dtype=np.int16)
        br = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
        a, b = H.pack_i4(ar), H.pack_i4(br)
        c = np.zeros((m, n), dtype=np.int32)
        cands = [(f"gm={gm}", v3s, "i4v3_fastc8_kernel", 128, 128, 256, gm) for gm in (0, 1, 2, 4, 8)]
        samples, ops = bench_round_robin(cands, m, n, k, a, b, c)
        print(f"-- swizzle {m}x{n}x{k} --")
        for lab, *_ in cands:
            s = samples[lab]; med = statistics.median(s)
            tops = ops / med / 1e9 if med > 0 else 0.0
            varp = (max(s) - min(s)) / med * 100.0 if med > 0 else float("inf")
            print(f"  {lab:6s} {med:8.4f} ms  {tops:6.2f} TOPS  {100*tops/(H.PEAK_I4/1e12):5.1f}%  var {varp:4.1f}%")

    H.ck("eventDestroy", hip.hipEventDestroy(H_EV0))
    H.ck("eventDestroy", hip.hipEventDestroy(H_EV1))
    print("RESULT:", "PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
