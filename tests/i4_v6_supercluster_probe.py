"""SCMU v6 probe: hierarchical supercluster tile scheduling vs frozen c8.

On RDNA2 no cross-WGP LDS/barrier exists, so a supercluster is a scheduling
group of consecutive c8 workgroups assigned adjacent output tiles (sharing A or
B through L1/L2/Infinity Cache). Tests:
  A  frozen c8 (2-D grid, group_m=4) and sc(1x1,gm4) (same tile order)
  B  sc(1x2) N-pair (shares A), sc(2x1) M-pair (shares B)
  C  sc(2x2) 4-pod, sc(1x4), sc(2x4), sc(4x2) 8-pod clusters
Exactness first (including ragged M/N with dummy cluster slots), then
round-robin HIP-event bursts.

Run: python tests/i4_v6_supercluster_probe.py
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


def launch1d(mod, name, gx, bx, u64vals):
    holders = [ctypes.c_uint64(v) for v in u64vals]
    arr = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders])
    H.ck("launch " + name, hip.hipModuleLaunchKernel(mod.fn(name), gx, 1, 1, bx, 1, 1, 0,
                                                     None, ctypes.cast(arr, ctypes.c_void_p), None))


def sc_grid(m, n, cm, cn):
    tm = (m + 127) // 128
    tn = (n + 127) // 128
    ncm = (tm + cm - 1) // cm
    ncn = (tn + cn - 1) // cn
    return ncm * ncn * cm * cn


def launch_sc(mod, m, n, k, gm, cm, cn, da, db, dc):
    gx = sc_grid(m, n, cm, cn)
    launch1d(mod, "gemm_nt_i4_sc_kernel", gx, 256, [da, db, dc, m, n, k, gm, cm, cn])


def launch_c8(mod, m, n, k, gm, da, db, dc):
    gx, gy = (n + 127) // 128, (m + 127) // 128
    holders = [ctypes.c_uint64(v) for v in [da, db, dc, m, n, k, gm]]
    arr = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders])
    H.ck("launch c8", hip.hipModuleLaunchKernel(mod.fn("gemm_nt_i4_c8_kernel"), gx, gy, 1, 256, 1, 1, 0,
                                                None, ctypes.cast(arr, ctypes.c_void_p), None))


def main():
    gemm = H.Mod(os.path.join(ROOT, "build", "gemm_gfx1031.hsaco"))
    v6 = H.Mod(os.path.join(ROOT, "build", "i4_v6_gfx1031.hsaco"))
    rng = np.random.default_rng(113)
    ev0 = ctypes.c_void_p(); ev1 = ctypes.c_void_p()
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev0)))
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev1)))

    modes = [(1, 1, 4), (1, 2, 4), (2, 1, 4), (2, 2, 4), (1, 4, 4), (2, 4, 4), (4, 2, 4)]
    print("== exactness ==")
    ok_all = True
    checks = [(512, 512, 512, modes), (128, 1024, 256, [(1, 2, 4), (1, 4, 4), (2, 1, 4)]),
              (130, 2065, 384, [(1, 1, 4), (1, 2, 4), (2, 2, 4), (2, 4, 4)]),
              (131, 2051, 256, [(2, 2, 4), (4, 2, 4)])]
    for (m, n, k, ms) in checks:
        ar = rng.integers(-8, 8, size=(m, k), dtype=np.int16)
        br = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
        a, b = H.pack_i4(ar), H.pack_i4(br)
        ref = ar.astype(np.int64) @ br.astype(np.int64).T
        for (cm, cn, gm) in ms:
            c = np.zeros((m, n), dtype=np.int32)
            da = ctypes.c_void_p(); db = ctypes.c_void_p(); dc = ctypes.c_void_p()
            H.ck("malloc", hip.hipMalloc(ctypes.byref(da), a.nbytes))
            H.ck("malloc", hip.hipMalloc(ctypes.byref(db), b.nbytes))
            H.ck("malloc", hip.hipMalloc(ctypes.byref(dc), c.nbytes))
            H.ck("h2d", hip.hipMemcpy(da, a.ctypes.data_as(ctypes.c_void_p), a.nbytes, 1))
            H.ck("h2d", hip.hipMemcpy(db, b.ctypes.data_as(ctypes.c_void_p), b.nbytes, 1))
            launch_sc(v6, m, n, k, gm, cm, cn, da.value, db.value, dc.value)
            H.ck("sync", hip.hipDeviceSynchronize())
            H.ck("d2h", hip.hipMemcpy(c.ctypes.data_as(ctypes.c_void_p), dc, c.nbytes, 2))
            ok = bool((c.astype(np.int64) == ref).all())
            ok_all &= ok
            print(f"  sc {m}x{n}x{k} C{cm}x{cn} gm{gm} grid={sc_grid(m,n,cm,cn)}: {'PASS' if ok else 'FAIL'}")
            H.ck("free", hip.hipFree(da)); H.ck("free", hip.hipFree(db)); H.ck("free", hip.hipFree(dc))

    cands = [
        ("c8 frozen", lambda m, n, k, da, db, dc: launch_c8(gemm, m, n, k, 4, da, db, dc)),
        ("sc 1x1 A", lambda m, n, k, da, db, dc: launch_sc(v6, m, n, k, 4, 1, 1, da, db, dc)),
        ("sc 1x2 N", lambda m, n, k, da, db, dc: launch_sc(v6, m, n, k, 4, 1, 2, da, db, dc)),
        ("sc 2x1 M", lambda m, n, k, da, db, dc: launch_sc(v6, m, n, k, 4, 2, 1, da, db, dc)),
        ("sc 2x2 C4", lambda m, n, k, da, db, dc: launch_sc(v6, m, n, k, 4, 2, 2, da, db, dc)),
        ("sc 1x4 N", lambda m, n, k, da, db, dc: launch_sc(v6, m, n, k, 4, 1, 4, da, db, dc)),
        ("sc 2x4 C8", lambda m, n, k, da, db, dc: launch_sc(v6, m, n, k, 4, 2, 4, da, db, dc)),
        ("sc 4x2 C8", lambda m, n, k, da, db, dc: launch_sc(v6, m, n, k, 4, 4, 2, da, db, dc)),
    ]
    shapes = [(1024, 1024, 1024), (2048, 2048, 2048), (3072, 3072, 3072), (4096, 4096, 4096),
              (128, 4096, 4096), (256, 4096, 4096), (512, 4096, 4096)]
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
        inner = 8 if m >= 256 else 12
        samples = {lab: [] for lab, _ in cands}
        for lab, fn in cands:
            for _ in range(2 * inner):
                fn(m, n, k, da.value, db.value, dc.value)
        H.ck("sync", hip.hipDeviceSynchronize())
        for _r in range(9):
            for lab, fn in cands:
                H.ck("record", hip.hipEventRecord(ev0, None))
                for _ in range(inner):
                    fn(m, n, k, da.value, db.value, dc.value)
                H.ck("record", hip.hipEventRecord(ev1, None))
                H.ck("eventSync", hip.hipEventSynchronize(ev1))
                ms = ctypes.c_float()
                H.ck("elapsed", hip.hipEventElapsedTime(ctypes.byref(ms), ev0, ev1))
                samples[lab].append(max(ms.value, 0.0) / inner)
                H.ck("sync", hip.hipDeviceSynchronize())
        print(f"-- shape {m}x{n}x{k} (round-robin 9 bursts x {inner}, HIP events) --")
        base = statistics.median(samples["c8 frozen"]) or 1.0
        for lab, _ in cands:
            s = samples[lab]; med = statistics.median(s)
            tops = ops / med / 1e9 if med > 0 else 0.0
            varp = (max(s) - min(s)) / med * 100.0 if med > 0 else float("inf")
            print(f"  {lab:10s} {med:8.4f} ms  {tops:6.2f} TOPS  {100*tops/(H.PEAK_I4/1e12):5.1f}%  var {varp:4.1f}%  vs c8 {base/med:4.2f}x")
        H.ck("free", hip.hipFree(da)); H.ck("free", hip.hipFree(db)); H.ck("free", hip.hipFree(dc))
    H.ck("eventDestroy", hip.hipEventDestroy(ev0))
    H.ck("eventDestroy", hip.hipEventDestroy(ev1))
    print("RESULT:", "PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
