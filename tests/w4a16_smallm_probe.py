"""W4A16 small-M GEMM experiment probe (16x64, 32x64 vs 64x64 control).

Kernels: build/w4a16_smallm_gfx1031.hsaco (isolated, not embedded):
  gemm_nt_w4a16_16x64_kernel (32 threads = 1 wave, LDS 11,264 B)
  gemm_nt_w4a16_32x64_kernel (64 threads = 2 waves, LDS 13,312 B)
Control: build/w4a16_gfx1031.hsaco -> gemm_nt_w4a16_kernel (64x64, 128 threads)

Exactness first: 3 modes x layouts (small-M both, control transposed) x shapes
incl. ragged M/N and K=32/96/512; determinism. Then resources/occupancy and
round-robin timing (9 bursts x 15 launches, HIP events, mode 1 symmetric for
M sweep + layout comparison; modes 0/1/2 comparison at M=16/32).

Run: python tests/w4a16_smallm_probe.py
"""
import ctypes
import os
import re
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i4_v2_experiments as H
import w4a16_ref as R
import w4a16_gemv_probe as GP

hip = H.hip
ROOT = H.ROOT


def launch_gemm(mod, kname, tm, block, m, n, k, gm, flags, dx, dw, dsc, dz, dc):
    gx = (n + 63) // 64
    gy = (m + tm - 1) // tm
    vals = [GP.ptr_arg(dx), GP.ptr_arg(dw), GP.ptr_arg(dsc), GP.ptr_arg(dz),
            GP.ptr_arg(dc), m, n, k, gm, flags]
    holders = [ctypes.c_uint64(v) if isinstance(v, int) else v for v in vals]
    arr = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders])
    H.ck("launch " + kname, hip.hipModuleLaunchKernel(
        mod.fn(kname), gx, gy, 1, block, 1, 1, 0, None,
        ctypes.cast(arr, ctypes.c_void_p), None))


def kernels(small_mod, w4_mod):
    return [
        ("16x64", small_mod, "gemm_nt_w4a16_16x64_kernel", 16, 32, True),
        ("32x64", small_mod, "gemm_nt_w4a16_32x64_kernel", 32, 64, True),
        ("64x64", w4_mod, "gemm_nt_w4a16_kernel", 64, 128, False),
    ]


def exactness(small_mod, w4_mod, rng):
    print("== exactness (modes 0/1/2; small-M both layouts, 64x64 transposed) ==")
    shapes = [(8, 65, 96), (5, 33, 512), (17, 65, 128), (31, 129, 256),
              (64, 64, 32), (33, 130, 96)]
    ok_all = True
    for (tag, mod, kname, tm, block, both_layouts) in kernels(small_mod, w4_mod):
        for mode in (0, 1, 2):
            layouts = (False, True) if both_layouts else (False,)
            for meta_row in layouts:
                worst = 0.0
                ok_combo = True
                det_ok = True
                for (m, n, k) in shapes:
                    x = rng.normal(0.0, 1.0, size=(m, k)).astype(np.float16)
                    w16, wpack, sc_row, zr_row, sc_t, zr_t = GP.make_weights(n, k, mode, rng)
                    sc = sc_row if meta_row else sc_t
                    zr = zr_row if meta_row else zr_t
                    flags = mode | (4 if meta_row else 0)
                    y = np.zeros((m, n), dtype=np.float32)
                    dx = GP.alloc_copy(x); dw = GP.alloc_copy(wpack)
                    dsc = GP.alloc_copy(sc)
                    dz = GP.alloc_copy(zr) if mode != 1 else ctypes.c_void_p(0)
                    dy = GP.alloc_copy(y)
                    launch_gemm(mod, kname, tm, block, m, n, k, 4, flags,
                                dx.value, dw.value, dsc.value,
                                dz.value if dz else 0, dy.value)
                    H.ck("sync", hip.hipDeviceSynchronize())
                    H.ck("d2h", hip.hipMemcpy(y.ctypes.data_as(ctypes.c_void_p), dy, y.nbytes, 2))
                    ref = x.astype(np.float64) @ w16.astype(np.float64).T
                    err = np.abs(y.astype(np.float64) - ref)
                    max_ref = float(np.max(np.abs(ref)))
                    max_err = float(np.max(err))
                    tol = max(1e-5 * (1.0 + max_ref), 5e-5 * max_ref)
                    rms = float(np.sqrt(np.mean(err ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-30))
                    this_ok = bool(np.all(err <= tol)) and rms <= 2e-4
                    if not this_ok:
                        print(f"  FAIL {tag} mode={mode} row={meta_row} {m}x{n}x{k} "
                              f"max_err={max_err:.3e} tol={tol:.3e} rms={rms:.2e}")
                    ok_combo &= this_ok
                    worst = max(worst, max_err)
                    if (m, n, k) == shapes[0]:
                        y2 = np.zeros_like(y); dy2 = GP.alloc_copy(y2)
                        launch_gemm(mod, kname, tm, block, m, n, k, 4, flags,
                                    dx.value, dw.value, dsc.value,
                                    dz.value if dz else 0, dy2.value)
                        H.ck("sync", hip.hipDeviceSynchronize())
                        H.ck("d2h", hip.hipMemcpy(y2.ctypes.data_as(ctypes.c_void_p), dy2, y2.nbytes, 2))
                        det_ok = bool(np.array_equal(y, y2))
                        GP.free(dy2)
                    for p in (dx, dw, dsc, dy):
                        GP.free(p)
                    if mode != 1:
                        GP.free(dz)
                ok_combo &= det_ok
                ok_all &= ok_combo
                print(f"  {tag} mode={mode} meta={'row' if meta_row else 'trans'}: "
                      f"{'PASS' if ok_combo else 'FAIL'} worst_max_err={worst:.3e} det={det_ok}")
    return ok_all


def resource_report(small_mod, w4_mod):
    print("\n== resources (static asm; occupancy = waves/SIMD theoretical) ==")
    files = {
        "small": os.path.join(ROOT, "build", "w4a16_smallm_gfx1031.s"),
        "w4": os.path.join(ROOT, "build", "w4a16_gfx1031.s"),
    }
    print(f"  {'kernel':24s} {'threads':>7s} {'VGPR':>5s} {'LDS B':>6s} {'spills':>6s} "
          f"{'occ waves/SIMD':>14s} {'waves at 4096^2 M=8':>20s}")
    for (tag, mod, kname, tm, block, _both) in [
            ("16x64", None, "gemm_nt_w4a16_16x64_kernel", 16, 32, True),
            ("32x64", None, "gemm_nt_w4a16_32x64_kernel", 32, 64, True),
            ("64x64", None, "gemm_nt_w4a16_kernel", 64, 128, False)]:
        path = files["small"] if tag != "64x64" else files["w4"]
        s = open(path, encoding="utf-8", errors="replace").read()
        m = re.search(r"\.set\s+\.L" + kname + r"\.num_vgpr,\s*(\d+)", s)
        l = re.search(r"(?s)\.amdhsa_kernel\s+" + kname + r".*?\.amdhsa_group_segment_fixed_size\s+(\d+)", s)
        start = s.find(kname + ":")
        end = s.find(".size\t" + kname, start + 1)
        region = s[start:end if end > 0 else len(s)]
        spill = len(re.findall(r"scratch_(?:load|store)", region))
        vgpr = int(m.group(1)) if m else -1
        lds = int(l.group(1)) if l else -1
        # SHERLOCK occupancy formula (waves per SIMD32 across a 4-SIMD WGP):
        # VGPR (1024/SIMD), LDS (128 KiB/WGP -> blocks * waves/4), threads
        # (2048/WGP -> blocks * waves/4). Using blocks alone overcounts
        # small-wave blocks (1-wave 16x64 and 2-wave 32x64).
        waves_block = block // 32
        reg_occ = min(16, 1024 // vgpr) if vgpr > 0 else -1
        lds_blocks = (131072 // lds) if lds > 0 else 16
        lds_occ = min(16, (lds_blocks * waves_block) // 4)
        thr_occ = min(16, ((2048 // block) * waves_block) // 4) if block > 0 else -1
        occ = min(reg_occ, lds_occ, thr_occ) if vgpr > 0 and lds > 0 else -1
        blocks = ((4096 + 63) // 64) * ((8 + tm - 1) // tm)  # N=4096, M=8
        waves_total = blocks * waves_block
        print(f"  {tag:24s} {block:7d} {vgpr:5d} {lds:6d} {spill:6d} {occ:14d} "
              f"{waves_total:12d} ({waves_total/80.0:.1f}/SIMD) [reg {reg_occ}, lds {lds_occ}, thr {thr_occ}]")


def bench(small_mod, w4_mod, rng):
    ev0 = ctypes.c_void_p(); ev1 = ctypes.c_void_p()
    H.ck("ev0", hip.hipEventCreate(ctypes.byref(ev0)))
    H.ck("ev1", hip.hipEventCreate(ctypes.byref(ev1)))
    kspecs = kernels(small_mod, w4_mod)
    inner = 15
    n = 4096
    k = 4096

    def time_fn(fn):
        for _ in range(2 * inner):
            fn()
        H.ck("sync", hip.hipDeviceSynchronize())
        samples = []
        for _r in range(9):
            H.ck("rec0", hip.hipEventRecord(ev0, None))
            for _ in range(inner):
                fn()
            H.ck("rec1", hip.hipEventRecord(ev1, None))
            H.ck("evsync", hip.hipEventSynchronize(ev1))
            msf = ctypes.c_float()
            H.ck("elapsed", hip.hipEventElapsedTime(ctypes.byref(msf), ev0, ev1))
            samples.append(max(msf.value, 0.0) / inner)
            H.ck("sync", hip.hipDeviceSynchronize())
        med = statistics.median(samples)
        var = (max(samples) - min(samples)) / med * 100.0 if med > 0 else 0.0
        return med, var

    # Clock warm-up (500 x 1024^3 W4A16 GEMM ~95 ms).
    wm = rng.normal(0.0, 1.0, size=(1024, 1024)).astype(np.float16)
    _w16, _wp, _sr, _zr, _st, _zt = GP.make_weights(1024, 1024, 1, rng)
    wdx = GP.alloc_copy(wm); wdw = GP.alloc_copy(_wp); wds = GP.alloc_copy(_st)
    wdc = GP.alloc_copy(np.zeros((1024, 1024), dtype=np.float32))
    for _ in range(500):
        launch_gemm(w4_mod, "gemm_nt_w4a16_kernel", 64, 128, 1024, 1024, 1024, 4, 1,
                    wdx.value, wdw.value, wds.value, 0, wdc.value)
    H.ck("sync", hip.hipDeviceSynchronize())
    for p in (wdx, wdw, wds, wdc):
        GP.free(p)

    print("\n== M sweep: mode 1 symmetric, N=K=4096, 9 bursts x 15 launches ==")
    print(f"  {'M':>3s} {'kernel':>8s} {'layout':>6s} {'ms':>8s} {'var%':>5s} {'TFLOPS':>7s} {'vs64x64':>8s}")
    for m in (8, 16, 32, 64):
        x = rng.normal(0.0, 1.0, size=(m, k)).astype(np.float16)
        _w16, wpack, sc_row, zr_row, sc_t, zr_t = GP.make_weights(n, k, 1, rng)
        y = np.zeros((m, n), dtype=np.float32)
        dx = GP.alloc_copy(x); dw = GP.alloc_copy(wpack)
        dscR = GP.alloc_copy(sc_row); dscT = GP.alloc_copy(sc_t)
        dc = GP.alloc_copy(y)
        ops = 2.0 * m * n * k
        results = {}
        for (tag, mod, kname, tm, block, both) in kspecs:
            layouts = [("trans", dscT, False)] + ([("row", dscR, True)] if both else [])
            for (lname, scp, row) in layouts:
                flags = 1 | (4 if row else 0)
                fn = (lambda md=mod, kn=kname, t=tm, b=block, fl=flags, ds=scp:
                      launch_gemm(md, kn, t, b, m, n, k, 4, fl,
                                  dx.value, dw.value, ds.value, 0, dc.value))
                med, var = time_fn(fn)
                results[(tag, lname)] = (med, var)
        base = results[("64x64", "trans")][0]
        for key in sorted(results.keys()):
            med, var = results[key]
            tf = ops / med / 1e9 if med > 0 else 0.0
            print(f"  {m:3d} {key[0]:>8s} {key[1]:>6s} {med:8.4f} {var:5.1f} {tf:7.2f} {base/med:8.2f}")
        for p in (dx, dw, dscR, dscT, dc):
            GP.free(p)

    print("\n== mode comparison (transposed metadata, N=K=4096, 9 bursts x 15 launches) ==")
    print(f"  {'M':>3s} {'kernel':>8s} {'mode':>4s} {'ms':>8s} {'var%':>5s} {'TFLOPS':>7s}")
    for m in (16, 32):
        x = rng.normal(0.0, 1.0, size=(m, k)).astype(np.float16)
        w16, wpack, sc_row, zr_row, sc_t, zr_t = GP.make_weights(n, k, 1, rng)
        y = np.zeros((m, n), dtype=np.float32)
        dx = GP.alloc_copy(x); dw = GP.alloc_copy(wpack)
        dscT = GP.alloc_copy(sc_t); dzT = GP.alloc_copy(zr_t)
        dc = GP.alloc_copy(y)
        ops = 2.0 * m * n * k
        for mode in (0, 1, 2):
            for (tag, mod, kname, tm, block, _both) in kspecs:
                dz_arg = 0 if mode == 1 else dzT.value
                fn = (lambda md=mod, kn=kname, t=tm, b=block, mo=mode:
                      launch_gemm(md, kn, t, b, m, n, k, 4, mo,
                                  dx.value, dw.value, dscT.value, dz_arg, dc.value))
                med, var = time_fn(fn)
                tf = ops / med / 1e9 if med > 0 else 0.0
                print(f"  {m:3d} {tag:>8s} {mode:4d} {med:8.4f} {var:5.1f} {tf:7.2f}")
        for p in (dx, dw, dscT, dzT, dc):
            GP.free(p)
    H.ck("evd0", hip.hipEventDestroy(ev0))
    H.ck("evd1", hip.hipEventDestroy(ev1))


def main():
    small_mod = H.Mod(os.path.join(ROOT, "build", "w4a16_smallm_gfx1031.hsaco"))
    w4_mod = H.Mod(os.path.join(ROOT, "build", "w4a16_gfx1031.hsaco"))
    rng = np.random.default_rng(606)
    resource_report(small_mod, w4_mod)
    if not exactness(small_mod, w4_mod, rng):
        print("RESULT: FAIL (exactness)")
        sys.exit(1)
    bench(small_mod, w4_mod, rng)
    print("RESULT: PASS")


if __name__ == "__main__":
    main()
