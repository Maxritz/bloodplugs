"""Focused probe: kp-plane permutation (pk) staging fix vs frozen 8x8 base.

Round-robin bursts (HIP events) so clock/thermal drift is shared across
candidates. Exactness is checked first on square + tail shapes.
Run: python tests/i4_pk_probe.py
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


def main():
    v2_mod = H.Mod(os.path.join(ROOT, "build", "i4_v2_gfx1031.hsaco"))
    rng = np.random.default_rng(31)
    exact = [
        ("i4v2_pk_kernel", 64, 128, 128),
        ("i4v2_pk_splitA_kernel", 64, 128, 128),
        ("i4v2_cluster8_pk_kernel", 128, 128, 256),
    ]
    print("== exactness ==")
    ok_all = True
    for name, tm, tn, nt in exact:
        ok = True
        for (m, n, k) in [(64, 64, 64), (65, 33, 40), (130, 70, 384), (128, 64, 128), (256, 256, 256)]:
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
            run_kernel(v2_mod, name, tm, tn, nt, m, n, k, 2, da, db, dc)
            H.ck("sync", hip.hipDeviceSynchronize())
            H.ck("d2h", hip.hipMemcpy(c.ctypes.data_as(ctypes.c_void_p), dc, c.nbytes, 2))
            ref = ar.astype(np.int64) @ br.astype(np.int64).T
            if not (c.astype(np.int64) == ref).all():
                ok = False
            H.ck("free", hip.hipFree(da)); H.ck("free", hip.hipFree(db)); H.ck("free", hip.hipFree(dc))
        ok_all &= ok
        print(f"  {name:28s}: {'PASS' if ok else 'FAIL'}")

    ev_start = ctypes.c_void_p(); ev_stop = ctypes.c_void_p()
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev_start)))
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev_stop)))

    # (label, kernel, tm, tn, nt, gm)
    def candidates(gm):
        return [
            ("base gm=%d" % gm, "i4v2_base_kernel", 64, 128, 128, gm),
            ("pk gm=%d" % gm, "i4v2_pk_kernel", 64, 128, 128, gm),
            ("pk_splitA gm=%d" % gm, "i4v2_pk_splitA_kernel", 64, 128, 128, gm),
            ("cluster8 gm=%d" % gm, "i4v2_cluster8_kernel", 128, 128, 256, gm),
            ("cluster8_pk gm=%d" % gm, "i4v2_cluster8_pk_kernel", 128, 128, 256, gm),
        ]

    shapes = [(1024, 1024, 1024, 2), (2048, 2048, 2048, 2), (3072, 3072, 3072, 2),
              (3072, 3072, 3072, 4), (4096, 4096, 4096, 4), (128, 4096, 4096, 2)]
    for (m, n, k, gm) in shapes:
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
        cands = candidates(gm)
        samples = {lab: [] for lab, *_ in cands}
        for lab, name, tm, tn, nt, g in cands:
            for _ in range(2 * inner):
                run_kernel(v2_mod, name, tm, tn, nt, m, n, k, g, da, db, dc)
        H.ck("sync", hip.hipDeviceSynchronize())
        for _round in range(9):
            for lab, name, tm, tn, nt, g in cands:
                H.ck("record", hip.hipEventRecord(ev_start, None))
                for _ in range(inner):
                    run_kernel(v2_mod, name, tm, tn, nt, m, n, k, g, da, db, dc)
                H.ck("record", hip.hipEventRecord(ev_stop, None))
                H.ck("eventSync", hip.hipEventSynchronize(ev_stop))
                ms = ctypes.c_float()
                H.ck("elapsed", hip.hipEventElapsedTime(ctypes.byref(ms), ev_start, ev_stop))
                samples[lab].append(max(ms.value, 0.0) / inner)
                H.ck("sync", hip.hipDeviceSynchronize())
        print(f"-- shape {m}x{n}x{k} gm={gm} (round-robin 9 bursts x {inner}, HIP events) --")
        base_med = None
        for lab, *_ in cands:
            s = samples[lab]
            med = statistics.median(s)
            if lab.startswith("base "):
                base_med = med
        for lab, *_ in cands:
            s = samples[lab]
            med = statistics.median(s)
            tops = ops / med / 1e9
            var = (max(s) - min(s)) / med * 100.0
            print(f"  {lab:20s} med {med:8.4f} ms  {tops:6.2f} TOPS  {100*tops/(H.PEAK_I4/1e12):5.1f}%  var {var:4.1f}%  vs base {base_med/med:4.2f}x")
        H.ck("free", hip.hipFree(da)); H.ck("free", hip.hipFree(db)); H.ck("free", hip.hipFree(dc))
    H.ck("eventDestroy", hip.hipEventDestroy(ev_start))
    H.ck("eventDestroy", hip.hipEventDestroy(ev_stop))
    print("RESULT:", "PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
