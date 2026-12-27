"""Dispatch threshold probe: base 8x8 vs 8x4 vs fastc8(o2) on small/medium shapes.

All shapes here have K % 128 == 0. Round-robin HIP event bursts.
Run: python tests/i4_dispatch_probe.py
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
    v2 = H.Mod(os.path.join(ROOT, "build", "i4_v2_gfx1031.hsaco"))
    var = H.Mod(os.path.join(ROOT, "build", "i4_variants_gfx1031.hsaco"))
    v3 = H.Mod(os.path.join(ROOT, "build", "i4_v3_gfx1031.hsaco"))
    rng = np.random.default_rng(61)
    ev0 = ctypes.c_void_p(); ev1 = ctypes.c_void_p()
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev0)))
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev1)))

    cands = [
        ("base 8x8", v2, "i4v2_base_kernel", 64, 128, 128, 4),
        ("8x4", var, "i4v_8x4_kernel", 64, 64, 128, 4),
        ("c8 o2", v3, "i4v3_fastc8_o2_kernel", 128, 128, 256, 4),
    ]
    shapes = [
        (64, 64, 128), (128, 128, 128), (256, 256, 256), (512, 512, 512),
        (16, 4096, 4096), (32, 4096, 4096), (64, 4096, 4096), (128, 4096, 4096),
        (256, 4096, 4096), (512, 4096, 4096), (128, 4096, 5120), (128, 4096, 11008),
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
        inner = 8 if m >= 128 else 12
        samples = {lab: [] for lab, *_ in cands}
        for lab, mod, name, tm, tn, nt, gm in cands:
            gx, gy = (n + tn - 1) // tn, (m + tm - 1) // tm
            for _ in range(2 * inner):
                mod.launch(name, gx, gy, m, n, k, gm, da.value, db.value, dc.value, nt)
        H.ck("sync", hip.hipDeviceSynchronize())
        for _r in range(9):
            for lab, mod, name, tm, tn, nt, gm in cands:
                gx, gy = (n + tn - 1) // tn, (m + tm - 1) // tm
                H.ck("record", hip.hipEventRecord(ev0, None))
                for _ in range(inner):
                    mod.launch(name, gx, gy, m, n, k, gm, da.value, db.value, dc.value, nt)
                H.ck("record", hip.hipEventRecord(ev1, None))
                H.ck("eventSync", hip.hipEventSynchronize(ev1))
                ms = ctypes.c_float()
                H.ck("elapsed", hip.hipEventElapsedTime(ctypes.byref(ms), ev0, ev1))
                samples[lab].append(max(ms.value, 0.0) / inner)
                H.ck("sync", hip.hipDeviceSynchronize())
        print(f"-- {m}x{n}x{k} --")
        for lab, *_ in cands:
            s = samples[lab]; med = statistics.median(s)
            tops = ops / med / 1e9 if med > 0 else 0.0
            varp = (max(s) - min(s)) / med * 100.0 if med > 0 else float("inf")
            print(f"  {lab:10s} {med:8.4f} ms  {tops:6.2f} TOPS  {100*tops/(H.PEAK_I4/1e12):5.1f}%  var {varp:4.1f}%")
        H.ck("free", hip.hipFree(da)); H.ck("free", hip.hipFree(db)); H.ck("free", hip.hipFree(dc))
    H.ck("eventDestroy", hip.hipEventDestroy(ev0))
    H.ck("eventDestroy", hip.hipEventDestroy(ev1))


if __name__ == "__main__":
    main()
