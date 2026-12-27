"""SCMU v5 split-K probe: K-slice c8 + combine vs frozen c8 on M=128-512 shapes.

Uses build/i4_v5_ssa_gfx1031.hsaco (splitk kernel 140 VGPR, 33,792 B LDS,
3 blocks/WGP -> 6 waves/SIMD) and build/gemm_gfx1031.hsaco (frozen c8).
Exactness on strict + ragged shapes, then round-robin HIP-event timing.

Run: python tests/i4_v5_splitk_probe.py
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


def launch(mod, name, gx, gy, gz, bx, u64vals):
    holders = [ctypes.c_uint64(v) for v in u64vals]
    arr = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders])
    H.ck("launch " + name, hip.hipModuleLaunchKernel(mod.fn(name), gx, gy, gz, bx, 1, 1, 0,
                                                     None, ctypes.cast(arr, ctypes.c_void_p), None))


def launch_c8(mod, m, n, k, gm, da, db, dc):
    gx, gy = (n + 127) // 128, (m + 127) // 128
    launch(mod, "gemm_nt_i4_c8_kernel", gx, gy, 1, 256, [da, db, dc, m, n, k, gm])


def launch_splitk(mod, m, n, k, gm, splits, da, db, dp, dc):
    if k <= 0 or (k % 128) != 0:
        raise ValueError(f"K must be a positive multiple of 128, got {k}")
    stages = k // 128
    if splits < 1 or splits > stages:
        raise ValueError(f"splits must satisfy 1 <= splits <= K/128 ({stages}), got {splits}")
    gx, gy = (n + 127) // 128, (m + 127) // 128
    launch(mod, "i4v5_c8_splitk_kernel", gx, gy, splits, 256, [da, db, dp, m, n, k, gm, splits])
    total = m * n
    units = (total // 4) if (total % 4 == 0) else total
    blocks = min((units + 255) // 256, 4096)
    launch(mod, "i4v5_combine_kernel", max(1, blocks), 1, 1, 256, [dp, dc, total, splits])


def main():
    gemm = H.Mod(os.path.join(ROOT, "build", "gemm_gfx1031.hsaco"))
    v5 = H.Mod(os.path.join(ROOT, "build", "i4_v5_ssa_gfx1031.hsaco"))
    rng = np.random.default_rng(97)
    ev0 = ctypes.c_void_p(); ev1 = ctypes.c_void_p()
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev0)))
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev1)))

    print("== exactness ==")
    ok_all = True
    for (m, n, k, splits) in [(128, 128, 640, 2), (128, 128, 640, 3), (128, 128, 640, 5),
                              (128, 256, 1280, 3), (256, 384, 1024, 5),
                              (130, 257, 384, 3), (512, 256, 1536, 5)]:
        ar = rng.integers(-8, 8, size=(m, k), dtype=np.int16)
        br = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
        a, b = H.pack_i4(ar), H.pack_i4(br)
        c = np.zeros((m, n), dtype=np.int32)
        da = ctypes.c_void_p(); db = ctypes.c_void_p(); dc = ctypes.c_void_p(); dp = ctypes.c_void_p()
        H.ck("malloc", hip.hipMalloc(ctypes.byref(da), a.nbytes))
        H.ck("malloc", hip.hipMalloc(ctypes.byref(db), b.nbytes))
        H.ck("malloc", hip.hipMalloc(ctypes.byref(dc), c.nbytes))
        H.ck("malloc", hip.hipMalloc(ctypes.byref(dp), splits * c.nbytes))
        H.ck("h2d", hip.hipMemcpy(da, a.ctypes.data_as(ctypes.c_void_p), a.nbytes, 1))
        H.ck("h2d", hip.hipMemcpy(db, b.ctypes.data_as(ctypes.c_void_p), b.nbytes, 1))
        launch_splitk(v5, m, n, k, 4, splits, da.value, db.value, dp.value, dc.value)
        H.ck("sync", hip.hipDeviceSynchronize())
        H.ck("d2h", hip.hipMemcpy(c.ctypes.data_as(ctypes.c_void_p), dc, c.nbytes, 2))
        ref = ar.astype(np.int64) @ br.astype(np.int64).T
        ok = bool((c.astype(np.int64) == ref).all())
        ok_all &= ok
        print(f"  {m}x{n}x{k} split={splits}: {'PASS' if ok else 'FAIL'}")
        H.ck("free", hip.hipFree(da)); H.ck("free", hip.hipFree(db)); H.ck("free", hip.hipFree(dc)); H.ck("free", hip.hipFree(dp))

    # Invalid split counts must be rejected by the host before launching:
    # splits > K/128 would leave partials unwritten.
    rejected = True
    for bad in (0, 4, 8):
        try:
            launch_splitk(v5, 128, 128, 384, 4, bad, 0, 0, 0, 0)
            rejected = False
        except ValueError:
            pass
    print(f"  invalid split counts (0, >K/128) rejected: {'PASS' if rejected else 'FAIL'}")
    ok_all &= rejected

    shapes = [
        (128, 4096, 4096), (128, 4096, 11008), (128, 11008, 4096),
        (256, 4096, 4096), (512, 4096, 4096), (256, 4096, 11008),
    ]
    for (m, n, k) in shapes:
        ar = rng.integers(-8, 8, size=(m, k), dtype=np.int16)
        br = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
        a, b = H.pack_i4(ar), H.pack_i4(br)
        c = np.zeros((m, n), dtype=np.int32)
        da = ctypes.c_void_p(); db = ctypes.c_void_p(); dc = ctypes.c_void_p(); dp = ctypes.c_void_p()
        H.ck("malloc", hip.hipMalloc(ctypes.byref(da), a.nbytes))
        H.ck("malloc", hip.hipMalloc(ctypes.byref(db), b.nbytes))
        H.ck("malloc", hip.hipMalloc(ctypes.byref(dc), c.nbytes))
        H.ck("malloc", hip.hipMalloc(ctypes.byref(dp), 5 * c.nbytes))
        H.ck("h2d", hip.hipMemcpy(da, a.ctypes.data_as(ctypes.c_void_p), a.nbytes, 1))
        H.ck("h2d", hip.hipMemcpy(db, b.ctypes.data_as(ctypes.c_void_p), b.nbytes, 1))
        ops = 2.0 * m * n * k
        inner = 8 if m >= 256 else 12
        cands = [
            ("c8", lambda: launch_c8(gemm, m, n, k, 4, da.value, db.value, dc.value)),
            ("split-2", lambda: launch_splitk(v5, m, n, k, 4, 2, da.value, db.value, dp.value, dc.value)),
            ("split-3", lambda: launch_splitk(v5, m, n, k, 4, 3, da.value, db.value, dp.value, dc.value)),
            ("split-5", lambda: launch_splitk(v5, m, n, k, 4, 5, da.value, db.value, dp.value, dc.value)),
        ]
        samples = {lab: [] for lab, _ in cands}
        for lab, fn in cands:
            for _ in range(2 * inner):
                fn()
        H.ck("sync", hip.hipDeviceSynchronize())
        for _r in range(9):
            for lab, fn in cands:
                H.ck("record", hip.hipEventRecord(ev0, None))
                for _ in range(inner):
                    fn()
                H.ck("record", hip.hipEventRecord(ev1, None))
                H.ck("eventSync", hip.hipEventSynchronize(ev1))
                ms = ctypes.c_float()
                H.ck("elapsed", hip.hipEventElapsedTime(ctypes.byref(ms), ev0, ev1))
                samples[lab].append(max(ms.value, 0.0) / inner)
                H.ck("sync", hip.hipDeviceSynchronize())
        print(f"-- shape {m}x{n}x{k} (c8 blocks={(m+127)//128*((n+127)//128)}, K stages={k//128}) --")
        base = statistics.median(samples["c8"]) or 1.0
        for lab, _ in cands:
            s = samples[lab]; med = statistics.median(s)
            tops = ops / med / 1e9 if med > 0 else 0.0
            varp = (max(s) - min(s)) / med * 100.0 if med > 0 else float("inf")
            print(f"  {lab:8s} {med:8.4f} ms  {tops:6.2f} TOPS  {100*tops/(H.PEAK_I4/1e12):5.1f}%  var {varp:4.1f}%  vs c8 {base/med:4.2f}x")
        # split-5 breakdown: kernel only vs combine only
        if (m, n, k) == (128, 4096, 4096):
            gx, gy = (n + 127) // 128, (m + 127) // 128
            total = m * n
            units = total // 4
            blocks = min((units + 255) // 256, 4096)
            for label, fn in (
                ("split5 kernel only", lambda: launch(v5, "i4v5_c8_splitk_kernel", gx, gy, 5, 256, [da.value, db.value, dp.value, m, n, k, 4, 5])),
                ("combine only", lambda: launch(v5, "i4v5_combine_kernel", blocks, 1, 1, 256, [dp.value, dc.value, total, 5])),
            ):
                for _ in range(2 * inner):
                    fn()
                H.ck("sync", hip.hipDeviceSynchronize())
                ss = []
                for _r in range(9):
                    H.ck("record", hip.hipEventRecord(ev0, None))
                    for _ in range(inner):
                        fn()
                    H.ck("record", hip.hipEventRecord(ev1, None))
                    H.ck("eventSync", hip.hipEventSynchronize(ev1))
                    ms = ctypes.c_float()
                    H.ck("elapsed", hip.hipEventElapsedTime(ctypes.byref(ms), ev0, ev1))
                    ss.append(max(ms.value, 0.0) / inner)
                    H.ck("sync", hip.hipDeviceSynchronize())
                med = statistics.median(ss)
                print(f"    {label:20s} {med*1e3:7.2f} us  (median)")
        H.ck("free", hip.hipFree(da)); H.ck("free", hip.hipFree(db)); H.ck("free", hip.hipFree(dc)); H.ck("free", hip.hipFree(dp))
    H.ck("eventDestroy", hip.hipEventDestroy(ev0))
    H.ck("eventDestroy", hip.hipEventDestroy(ev1))
    print("RESULT:", "PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
