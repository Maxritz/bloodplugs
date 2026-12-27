"""SCMU v7 probe: persistent Stream-K (60 workers) vs frozen c8 and split-3.

v7 kernels (build/i4_v7_gfx1031.hsaco, SSA scheduler):
  i4v7_streamk_kernel(A, B, P, M, N, K, group_m, max_slots)
      grid.x = W persistent workgroups (default 60 = 20 WGPs x 3 blocks);
      divides U = T*S tile-stages evenly, deterministic partial slots.
  i4v7_combine_kernel(P, C, M, N, K, max_slots, W)

Exactness first (strict + ragged + small W), then round-robin HIP-event
timing (k8 frozen, split-3 reference, Stream-K total) with a Stream-K
kernel/combine breakdown on one shape.

Run: python tests/i4_v7_streamk_probe.py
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


def launch_raw(mod, name, gx, gy, gz, bx, u64vals):
    holders = [ctypes.c_uint64(v) for v in u64vals]
    arr = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders])
    H.ck("launch " + name, hip.hipModuleLaunchKernel(mod.fn(name), gx, gy, gz, bx, 1, 1, 0,
                                                     None, ctypes.cast(arr, ctypes.c_void_p), None))


def launch_c8(mod, m, n, k, gm, da, db, dc):
    gx, gy = (n + 127) // 128, (m + 127) // 128
    launch_raw(mod, "gemm_nt_i4_c8_kernel", gx, gy, 1, 256, [da, db, dc, m, n, k, gm])


def max_slots_for(m, n, k, W):
    tm, tn = (m + 127) // 128, (n + 127) // 128
    T = tm * tn
    S = k // 128
    U = T * S
    W = min(W, U)  # kernel requires W <= U (no empty workers)
    mx = 0
    for t in range(T):
        t0 = t * S
        first = ((t0 + 1) * W - 1) // U
        last = ((t0 + S) * W - 1) // U
        mx = max(mx, last - first + 1)
    return max(1, mx)


def launch_streamk(v7, m, n, k, gm, W, da, db, dp, dc):
    tm, tn = (m + 127) // 128, (n + 127) // 128
    U = tm * tn * (k // 128)
    W = min(W, U)
    ms = max_slots_for(m, n, k, W)
    launch_raw(v7, "i4v7_streamk_kernel", W, 1, 1, 256, [da, db, dp, m, n, k, gm, ms])
    units = (m * (n // 4)) if (n % 4 == 0) else (m * n)
    blocks = min(max(1, (units + 255) // 256), 4096)
    launch_raw(v7, "i4v7_combine_kernel", max(1, blocks), 1, 1, 256, [dp, dc, m, n, k, ms, W, gm])
    return ms


def launch_splitk(v5, m, n, k, gm, splits, da, db, dp, dc):
    gx, gy = (n + 127) // 128, (m + 127) // 128
    launch_raw(v5, "i4v5_c8_splitk_kernel", gx, gy, splits, 256, [da, db, dp, m, n, k, gm, splits])
    total = m * n
    units = (total // 4) if (total % 4 == 0) else total
    blocks = min(max(1, (units + 255) // 256), 4096)
    launch_raw(v5, "i4v5_combine_kernel", blocks, 1, 1, 256, [dp, dc, total, splits])


def main():
    gemm = H.Mod(os.path.join(ROOT, "build", "gemm_gfx1031.hsaco"))
    v7 = H.Mod(os.path.join(ROOT, "build", "i4_v7_gfx1031.hsaco"))
    v5 = H.Mod(os.path.join(ROOT, "build", "i4_v5_ssa_gfx1031.hsaco"))
    rng = np.random.default_rng(131)
    ev0 = ctypes.c_void_p(); ev1 = ctypes.c_void_p()
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev0)))
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev1)))

    print("== exactness ==")
    ok_all = True
    strict = [(128, 128, 640, 60), (128, 256, 1280, 60), (256, 384, 1024, 60),
              (130, 257, 384, 60), (512, 256, 1536, 60), (128, 384, 640, 7)]
    for (m, n, k, W) in strict:
        ar = rng.integers(-8, 8, size=(m, k), dtype=np.int16)
        br = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
        a, b = H.pack_i4(ar), H.pack_i4(br)
        c = np.zeros((m, n), dtype=np.int32)
        tm, tn = (m + 127) // 128, (n + 127) // 128
        W_eff = min(W, tm * tn * (k // 128))
        ms = max_slots_for(m, n, k, W_eff)
        da = ctypes.c_void_p(); db = ctypes.c_void_p(); dc = ctypes.c_void_p(); dp = ctypes.c_void_p()
        H.ck("malloc", hip.hipMalloc(ctypes.byref(da), a.nbytes))
        H.ck("malloc", hip.hipMalloc(ctypes.byref(db), b.nbytes))
        H.ck("malloc", hip.hipMalloc(ctypes.byref(dc), c.nbytes))
        H.ck("malloc", hip.hipMalloc(ctypes.byref(dp), tm * tn * ms * 16384 * 4))
        H.ck("h2d", hip.hipMemcpy(da, a.ctypes.data_as(ctypes.c_void_p), a.nbytes, 1))
        H.ck("h2d", hip.hipMemcpy(db, b.ctypes.data_as(ctypes.c_void_p), b.nbytes, 1))
        launch_streamk(v7, m, n, k, 4, W, da.value, db.value, dp.value, dc.value)
        H.ck("sync", hip.hipDeviceSynchronize())
        H.ck("d2h", hip.hipMemcpy(c.ctypes.data_as(ctypes.c_void_p), dc, c.nbytes, 2))
        ref = ar.astype(np.int64) @ br.astype(np.int64).T
        ok = bool((c.astype(np.int64) == ref).all())
        ok_all &= ok
        print(f"  {m}x{n}x{k} W={W_eff} max_slots={ms}: {'PASS' if ok else 'FAIL'}")
        H.ck("free", hip.hipFree(da)); H.ck("free", hip.hipFree(db)); H.ck("free", hip.hipFree(dc)); H.ck("free", hip.hipFree(dp))

    shapes = [(128, 4096, 4096), (128, 4096, 11008), (128, 11008, 4096),
              (256, 4096, 4096), (512, 4096, 4096), (256, 4096, 11008)]
    for (m, n, k) in shapes:
        ar = rng.integers(-8, 8, size=(m, k), dtype=np.int16)
        br = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
        a, b = H.pack_i4(ar), H.pack_i4(br)
        c = np.zeros((m, n), dtype=np.int32)
        tm, tn = (m + 127) // 128, (n + 127) // 128
        U = tm * tn * (k // 128)
        W = min(60, U)
        ms = max_slots_for(m, n, k, W)
        pbytes = tm * tn * max(ms, 3) * 16384 * 4
        da = ctypes.c_void_p(); db = ctypes.c_void_p(); dc = ctypes.c_void_p(); dp = ctypes.c_void_p()
        H.ck("malloc", hip.hipMalloc(ctypes.byref(da), a.nbytes))
        H.ck("malloc", hip.hipMalloc(ctypes.byref(db), b.nbytes))
        H.ck("malloc", hip.hipMalloc(ctypes.byref(dc), c.nbytes))
        H.ck("malloc", hip.hipMalloc(ctypes.byref(dp), pbytes))
        H.ck("h2d", hip.hipMemcpy(da, a.ctypes.data_as(ctypes.c_void_p), a.nbytes, 1))
        H.ck("h2d", hip.hipMemcpy(db, b.ctypes.data_as(ctypes.c_void_p), b.nbytes, 1))
        ops = 2.0 * m * n * k
        inner = 8 if m >= 256 else 12
        cands = [
            ("c8", lambda: launch_c8(gemm, m, n, k, 4, da.value, db.value, dc.value)),
            ("split-3", lambda: launch_splitk(v5, m, n, k, 4, 3, da.value, db.value, dp.value, dc.value)),
            ("v7 streamk", lambda: launch_streamk(v7, m, n, k, 4, W, da.value, db.value, dp.value, dc.value)),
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
                msf = ctypes.c_float()
                H.ck("elapsed", hip.hipEventElapsedTime(ctypes.byref(msf), ev0, ev1))
                samples[lab].append(max(msf.value, 0.0) / inner)
                H.ck("sync", hip.hipDeviceSynchronize())
        print(f"-- shape {m}x{n}x{k} (c8 blocks={tm*tn}, K stages={k//128}, W={W}, max_slots={ms}) --")
        base = statistics.median(samples["c8"]) or 1.0
        for lab, _ in cands:
            s = samples[lab]; med = statistics.median(s)
            tops = ops / med / 1e9 if med > 0 else 0.0
            varp = (max(s) - min(s)) / med * 100.0 if med > 0 else float("inf")
            print(f"  {lab:12s} {med:8.4f} ms  {tops:6.2f} TOPS  {100*tops/(H.PEAK_I4/1e12):5.1f}%  var {varp:4.1f}%  vs c8 {base/med:4.2f}x")
        if (m, n, k) == (128, 4096, 4096):
            # breakdown: v7 streamk kernel only vs combine only
            units = m * (n // 4)
            blocks = min((units + 255) // 256, 4096)
            for label, fn in (
                ("v7 kernel only", lambda: launch_raw(v7, "i4v7_streamk_kernel", W, 1, 1, 256, [da.value, db.value, dp.value, m, n, k, 4, ms])),
                ("v7 combine only", lambda: launch_raw(v7, "i4v7_combine_kernel", blocks, 1, 1, 256, [dp.value, dc.value, m, n, k, ms, W, 4])),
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
                    msf = ctypes.c_float()
                    H.ck("elapsed", hip.hipEventElapsedTime(ctypes.byref(msf), ev0, ev1))
                    ss.append(max(msf.value, 0.0) / inner)
                    H.ck("sync", hip.hipDeviceSynchronize())
                print(f"    {label:18s} {statistics.median(ss)*1e3:7.2f} us (median)")
        H.ck("free", hip.hipFree(da)); H.ck("free", hip.hipFree(db)); H.ck("free", hip.hipFree(dc)); H.ck("free", hip.hipFree(dp))
    H.ck("eventDestroy", hip.hipEventDestroy(ev0))
    H.ck("eventDestroy", hip.hipEventDestroy(ev1))
    print("RESULT:", "PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
