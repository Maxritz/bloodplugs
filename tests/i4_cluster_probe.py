"""Interleaved probe: 8x8 base swizzle (group_m) vs 8-wave 128x128 cluster.

Round-robins candidates across bursts so thermal/clock drift does not favour
whichever kernel ran first. All kernels already verified exact in
tests/i4_v2_experiments.py. Run: python tests/i4_cluster_probe.py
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
    v2_mod = H.Mod(os.path.join(ROOT, "build", "i4_v2_gfx1031.hsaco"))
    ev_start = ctypes.c_void_p(); ev_stop = ctypes.c_void_p()
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev_start)))
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev_stop)))
    rng = np.random.default_rng(23)

    candidates = [
        ("base gm=0", "i4v2_base_kernel", 64, 128, 128, 0),
        ("base gm=2", "i4v2_base_kernel", 64, 128, 128, 2),
        ("base gm=4", "i4v2_base_kernel", 64, 128, 128, 4),
        ("base gm=8", "i4v2_base_kernel", 64, 128, 128, 8),
        ("cluster8 gm=0", "i4v2_cluster8_kernel", 128, 128, 256, 0),
        ("cluster8 gm=2", "i4v2_cluster8_kernel", 128, 128, 256, 2),
        ("cluster8 gm=4", "i4v2_cluster8_kernel", 128, 128, 256, 4),
    ]
    shapes = [(1024, 1024, 1024), (2048, 2048, 2048), (3072, 3072, 3072),
              (4096, 4096, 4096), (128, 4096, 4096)]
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
        samples = {name: [] for name, *_ in candidates}
        for name, kname, tm, tn, nt, gm in candidates:
            gx, gy = (n + tn - 1) // tn, (m + tm - 1) // tm
            for _ in range(2 * inner):
                v2_mod.launch(kname, gx, gy, m, n, k, gm, da.value, db.value, dc.value, nt)
        H.ck("sync", hip.hipDeviceSynchronize())
        for _round in range(9):
            for name, kname, tm, tn, nt, gm in candidates:
                gx, gy = (n + tn - 1) // tn, (m + tm - 1) // tm
                H.ck("record", hip.hipEventRecord(ev_start, None))
                for _ in range(inner):
                    v2_mod.launch(kname, gx, gy, m, n, k, gm, da.value, db.value, dc.value, nt)
                H.ck("record", hip.hipEventRecord(ev_stop, None))
                H.ck("eventSync", hip.hipEventSynchronize(ev_stop))
                ms = ctypes.c_float()
                H.ck("elapsed", hip.hipEventElapsedTime(ctypes.byref(ms), ev_start, ev_stop))
                samples[name].append(max(ms.value, 0.0) / inner)
                H.ck("sync", hip.hipDeviceSynchronize())
        print(f"-- shape {m}x{n}x{k} (round-robin 9 bursts x {inner} launches, HIP events) --")
        for name, *_ in candidates:
            s = samples[name]
            med = statistics.median(s)
            tops = ops / med / 1e9
            var = (max(s) - min(s)) / med * 100.0
            print(f"  {name:16s} med {med:8.4f} ms  min {min(s):8.4f}  max {max(s):8.4f}  "
                  f"{tops:6.2f} TOPS  {100*tops/(H.PEAK_I4/1e12):5.1f}%  var {var:4.1f}%")
        H.ck("free", hip.hipFree(da)); H.ck("free", hip.hipFree(db)); H.ck("free", hip.hipFree(dc))
    H.ck("eventDestroy", hip.hipEventDestroy(ev_start))
    H.ck("eventDestroy", hip.hipEventDestroy(ev_stop))


if __name__ == "__main__":
    main()
