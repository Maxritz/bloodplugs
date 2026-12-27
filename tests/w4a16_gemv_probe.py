"""SCMU W4A16 decode GEMV / batched GEMV probe (Phase 3 baseline).

Kernels:
  build/w4a16_gfx1031.hsaco -> gemv_nt_w4a16_kernel (M=1,2,4,8 padded MT),
                              gemm_nt_w4a16_kernel (M>=16 reference path)
Baselines (same run, production build/gemm_gfx1031.hsaco):
  gemv_nt_f16_kernel   (wave-per-row FP16 GEMV)
  gemm_nt_f16_kernel   (64x64 FP16 GEMM with pre-dequantised FP16 weights)

Exactness first for all 3 modes (incl. ragged shapes, M padding, K=11008
tail swizzle, determinism), then round-robin HIP-event timing over the
requested experiment matrix.

Run: python tests/w4a16_gemv_probe.py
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

hip = H.hip
ROOT = H.ROOT
PEAK_F16 = 80 * 32 * 2 * 2 * 2.424e9


def alloc_copy(arr):
    p = ctypes.c_void_p()
    H.ck("hipMalloc", hip.hipMalloc(ctypes.byref(p), arr.nbytes))
    H.ck("h2d", hip.hipMemcpy(p, arr.ctypes.data_as(ctypes.c_void_p), arr.nbytes, 1))
    return p


def free(p):
    if p is not None and getattr(p, "value", 0):
        H.ck("hipFree", hip.hipFree(p))


def launch_args(fn, gx, block, lds, vals):
    holders = [ctypes.c_uint64(v) if isinstance(v, int) else v for v in vals]
    arr = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders])
    H.ck("launch", hip.hipModuleLaunchKernel(fn, gx, 1, 1, block, 1, 1, lds,
                                            None, ctypes.cast(arr, ctypes.c_void_p), None))


def ptr_arg(p):
    # Kernel pointer parameters are 8-byte values; c_void_p works as an argument slot.
    return ctypes.c_void_p(p)


def gemv_mt(m):
    return 1 if m <= 1 else (2 if m <= 2 else (4 if m <= 4 else 8))


def gemv_padded_kd(k):
    kd = k // 2
    nblk = (kd + 511) // 512
    return nblk * 512


def launch_w4_gemv(mod, m, n, k, flags, x, w, sc, zr, y, meta_row=False):
    mt = gemv_mt(m)
    lds = mt * gemv_padded_kd(k) * 4
    assert lds <= 65536, f"LDS {lds} > 65536"
    gx = min((n + 3) // 4, 256)
    fl = flags | (4 if meta_row else 0)
    vals = [ptr_arg(x), ptr_arg(w), ptr_arg(sc), ptr_arg(zr), ptr_arg(y),
            m, n, k, fl]
    launch_args(mod.fn("gemv_nt_w4a16_kernel"), gx, 128, lds, vals)


def launch_f16_gemv(mod, m, n, k, x, w, y):
    mt = gemv_mt(m)
    kd = (k + 1) // 2
    lds = mt * kd * 4
    assert lds <= 65536, f"f16 GEMV LDS {lds} > 65536"
    gx = min((n + 3) // 4, 256)
    vals = [ptr_arg(x), ptr_arg(w), ptr_arg(y), m, n, k]
    launch_args(mod.fn("gemv_nt_f16_kernel"), gx, 128, lds, vals)


def launch_w4_gemm(mod, m, n, k, gm, flags, a, w, sc, zr, c):
    # 2-D grid (N tiles x M tiles); launch_args() is 1-D only (gy=1), which is
    # fine for GEMV but silently covered only the first 64 rows of the 64x64
    # GEMM for M > 64. Existing M=8 chunk probes had gy=1, so their numbers are
    # unaffected.
    gx, gy = (n + 63) // 64, (m + 63) // 64
    vals = [ptr_arg(a), ptr_arg(w), ptr_arg(sc), ptr_arg(zr), ptr_arg(c),
            m, n, k, gm, flags]
    holders = [ctypes.c_uint64(v) if isinstance(v, int) else v for v in vals]
    arr = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders])
    H.ck("launch gemm_nt_w4a16_kernel", hip.hipModuleLaunchKernel(
        mod.fn("gemm_nt_w4a16_kernel"), gx, gy, 1, 128, 1, 1, 0, None,
        ctypes.cast(arr, ctypes.c_void_p), None))


def launch_f16_gemm(mod, m, n, k, gm, a, w, c):
    gx, gy = (n + 63) // 64, (m + 63) // 64
    vals = [ptr_arg(a), ptr_arg(w), ptr_arg(c), m, n, k, gm]
    launch_args(mod.fn("gemm_nt_f16_kernel"), gx, 128, 0, vals)


def make_weights(n, k, mode, rng):
    if mode == 2:
        q = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
        scales, zeros = R.make_meta(n, k, asymmetric=False, rng=rng)
        w16 = R.dequant_fp16(q, scales, zeros, 2)
        wpack = R.pack_for_kernel(q, 2)
    else:
        u = rng.integers(0, 16, size=(n, k), dtype=np.int16)
        scales, zeros = R.make_meta(n, k, asymmetric=(mode == 0), rng=rng)
        if mode == 1:
            zeros = np.full_like(zeros, 8)
        w16 = R.dequant_fp16(u, scales, zeros, mode)
        wpack = R.pack_for_kernel(u, mode)
    return (w16, wpack, scales, zeros,
            R.transposed_meta(scales), R.transposed_meta(zeros))


def check_close(c, ref, label):
    err = np.abs(c.astype(np.float64) - ref)
    max_ref = float(np.max(np.abs(ref))) if ref.size else 0.0
    max_err = float(np.max(err)) if err.size else 0.0
    tol = max(1e-5 * (1.0 + max_ref), 5e-5 * max_ref)
    rms = float(np.sqrt(np.mean(err ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-30)) if err.size else 0.0
    ok = bool(np.all(err <= tol)) and rms <= 2e-4
    print(f"  {label}: {'PASS' if ok else 'FAIL'} max_err={max_err:.3e} tol={tol:.3e} rms_rel={rms:.2e}")
    return ok


def exactness(w4, rng):
    print("== exactness (GEMV) ==")
    ok_all = True
    shapes = [(1, 64, 32), (1, 130, 96), (2, 65, 64), (4, 33, 128),
              (8, 128, 256), (5, 65, 96), (1, 8, 11008)]
    for mode in (0, 1, 2):
        for (m, n, k) in shapes:
            for meta_row in (False, True):
                x = rng.normal(0.0, 1.0, size=(m, k)).astype(np.float16)
                w16, wpack, sc_row, z_row, sc_t, z_t = make_weights(n, k, mode, rng)
                y = np.zeros((m, n), dtype=np.float32)
                sc_use = sc_row if meta_row else sc_t
                zr_use = z_row if meta_row else z_t
                dx = alloc_copy(x); dw = alloc_copy(wpack); dsc = alloc_copy(sc_use)
                dz = alloc_copy(zr_use) if mode != 1 else ctypes.c_void_p(0)
                dy = alloc_copy(y)
                launch_w4_gemv(w4, m, n, k, mode, dx.value, dw.value, dsc.value,
                               dz.value if dz else 0, dy.value, meta_row)
                H.ck("sync", hip.hipDeviceSynchronize())
                H.ck("d2h", hip.hipMemcpy(y.ctypes.data_as(ctypes.c_void_p), dy, y.nbytes, 2))
                ref = x.astype(np.float64) @ w16.astype(np.float64).T
                tag = f"mode {mode} {'row' if meta_row else 'trans'} {m}x{n}x{k}"
                ok = check_close(y, ref, tag)
                # determinism
                y2 = np.zeros_like(y)
                dy2 = alloc_copy(y2)
                launch_w4_gemv(w4, m, n, k, mode, dx.value, dw.value, dsc.value,
                               dz.value if dz else 0, dy2.value, meta_row)
                H.ck("sync", hip.hipDeviceSynchronize())
                H.ck("d2h", hip.hipMemcpy(y2.ctypes.data_as(ctypes.c_void_p), dy2, y2.nbytes, 2))
                det = bool(np.array_equal(y, y2))
                ok = ok and det
                ok_all &= ok
                print(f"    det={det}")
                for p in (dx, dw, dsc, dy, dy2):
                    free(p)
                if mode != 1:
                    free(dz)
    return ok_all


def resources():
    path = os.path.join(ROOT, "build", "w4a16_gfx1031.s")
    s = open(path, encoding="utf-8", errors="replace").read()
    out = []
    for name in ("gemm_nt_w4a16_kernel", "gemv_nt_w4a16_kernel"):
        m = re.search(r"\.set\s+\.L" + name + r"\.num_vgpr,\s*(\d+)", s)
        l = re.search(r"(?s)\.amdhsa_kernel\s+" + name + r".*?\.amdhsa_group_segment_fixed_size\s+(\d+)", s)
        start = s.find(name + ":")
        end = s.find(".size\t" + name, start + 1)
        region = s[start:end if end > 0 else len(s)]
        spill = len(re.findall(r"scratch_(?:load|store)", region))
        out.append(f"{name}: VGPR={m.group(1) if m else '?'} static_LDS={l.group(1) if l else '?'} spills={spill} "
                   f"static_fdot2={len(re.findall(r'v_dot2c?_f32_f16', region))} "
                   f"static_pk_add={len(re.findall(r'v_pk_add_f16', region))}")
    return "; ".join(out)


def main():
    w4 = H.Mod(os.path.join(ROOT, "build", "w4a16_gfx1031.hsaco"))
    gemm = H.Mod(os.path.join(ROOT, "build", "gemm_gfx1031.hsaco"))
    rng = np.random.default_rng(3031)
    print("w4a16 resources:", resources())
    if not exactness(w4, rng):
        print("RESULT: FAIL (exactness)")
        sys.exit(1)

    ev0 = ctypes.c_void_p(); ev1 = ctypes.c_void_p()
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev0)))
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev1)))

    shapes = [(1, 4096, 4096), (1, 11008, 4096), (1, 4096, 11008),
              (2, 4096, 4096), (4, 4096, 4096), (8, 4096, 4096),
              (16, 4096, 4096), (32, 4096, 4096), (64, 4096, 4096)]
    # Clock warm-up: 500 x 1024^3 W4A16 GEMM (~95 ms) so the first timed shape
    # is not affected by idle-to-boost clock ramp.
    wm = rng.normal(0.0, 1.0, size=(1024, 1024)).astype(np.float16)
    _w16, _wp, _sr, _zr, _st, _zt = make_weights(1024, 1024, 1, rng)
    wdx = alloc_copy(wm); wdw = alloc_copy(_wp); wds = alloc_copy(_st)
    wdc = alloc_copy(np.zeros((1024, 1024), dtype=np.float32))
    for _ in range(500):
        launch_w4_gemm(w4, 1024, 1024, 1024, 4, 1, wdx.value, wdw.value, wds.value, 0, wdc.value)
    H.ck("sync", hip.hipDeviceSynchronize())
    for p in (wdx, wdw, wds, wdc):
        free(p)

    print("\n== experiment matrix (9 bursts x 20 launches, HIP events, mode 1 symmetric) ==")
    print("  decode M<=8 (ms; var% = (max-min)/median*100; packed GB/s = (weights+scales)/time):")
    print(f"  {'shape':>15s} {'w4G-T':>7s} {'w4G-R':>7s} {'var%':>5s} {'us/tok':>7s} {'GB/s':>6s} {'tok/s':>8s} "
          f"{'w4GEMM':>7s} {'f16GEMV':>7s} {'var%':>5s} {'f16GB/s':>7s} {'w4R/f16gv':>9s} {'best/f16gv':>10s}")
    for (m, n, k) in shapes:
        if m > 8:
            continue
        x = rng.normal(0.0, 1.0, size=(m, k)).astype(np.float16)
        w16, wpack, sc_row, _zrow, sc_t, _zt = make_weights(n, k, 1, rng)
        y = np.zeros((m, n), dtype=np.float32)
        dx = alloc_copy(x); dw4 = alloc_copy(wpack)
        dscT = alloc_copy(sc_t); dscR = alloc_copy(sc_row)
        dw16 = alloc_copy(w16); dy = alloc_copy(y); dc = alloc_copy(y)
        def fn_w4T():
            launch_w4_gemv(w4, m, n, k, 1, dx.value, dw4.value, dscT.value, 0, dy.value, False)
        def fn_w4R():
            launch_w4_gemv(w4, m, n, k, 1, dx.value, dw4.value, dscR.value, 0, dy.value, True)
        def fn_w4gm():
            launch_w4_gemm(w4, m, n, k, 4, 1, dx.value, dw4.value, dscT.value, 0, dc.value)
        def fn_f16gv():
            launch_f16_gemv(gemm, m, n, k, dx.value, dw16.value, dy.value)
        cands = [("w4T", fn_w4T), ("w4R", fn_w4R), ("w4gm", fn_w4gm), ("f16gv", fn_f16gv)]
        samples = {lab: [] for lab, _ in cands}
        inner = 20
        for _ in range(2 * inner):
            for _lab, fn in cands:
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
        med = {lab: statistics.median(v) for lab, v in samples.items()}
        vp = lambda lab: (max(samples[lab]) - min(samples[lab])) / med[lab] * 100.0
        w4bytes = n * k / 2 + n * (k // 32) * 2
        f16bytes = n * k * 2
        bestw4 = min(med["w4R"], med["w4gm"])
        bestname = "gemv" if med["w4R"] <= med["w4gm"] else "gemm"
        print(f"  {f'{m}x{n}x{k}':>15s} {med['w4T']:7.4f} {med['w4R']:7.4f} {vp('w4R'):5.1f} "
              f"{med['w4R']*1000.0/m:7.1f} {w4bytes/(med['w4R']*1e-3)/1e9:6.1f} "
              f"{m*1000.0/med['w4R']:8.0f} {med['w4gm']:7.4f} {med['f16gv']:7.4f} {vp('f16gv'):5.1f} "
              f"{f16bytes/(med['f16gv']*1e-3)/1e9:7.1f} {med['f16gv']/med['w4R']:9.2f} "
              f"{med['f16gv']/bestw4:7.2f} ({bestname})")
        for p in (dx, dw4, dscT, dscR, dw16, dy, dc):
            free(p)
    print("  prefill/large M (ms, TFLOPS, var%):")
    print(f"  {'shape':>15s} {'w4GEMM':>8s} {'TFLOPS':>7s} {'var%':>5s} {'f16GEMM':>8s} {'TFLOPS':>7s} {'var%':>5s} {'w4/f16':>7s}")
    for (m, n, k) in shapes:
        if m <= 8:
            continue
        x = rng.normal(0.0, 1.0, size=(m, k)).astype(np.float16)
        w16, wpack, sc_row, _zrow, sc_t, _zt = make_weights(n, k, 1, rng)
        y = np.zeros((m, n), dtype=np.float32)
        dx = alloc_copy(x); dw4 = alloc_copy(wpack); dscT = alloc_copy(sc_t)
        dw16 = alloc_copy(w16); dc = alloc_copy(y)
        def fn_w4gm():
            launch_w4_gemm(w4, m, n, k, 4, 1, dx.value, dw4.value, dscT.value, 0, dc.value)
        def fn_f16gm():
            launch_f16_gemm(gemm, m, n, k, 4, dx.value, dw16.value, dc.value)
        cands = [("w4gm", fn_w4gm), ("f16gm", fn_f16gm)]
        samples = {lab: [] for lab, _ in cands}
        inner = 20
        for _ in range(2 * inner):
            for _lab, fn in cands:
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
        med = {lab: statistics.median(v) for lab, v in samples.items()}
        vp = lambda lab: (max(samples[lab]) - min(samples[lab])) / med[lab] * 100.0
        ops = 2.0 * m * n * k
        w4tf = ops / med["w4gm"] / 1e9; f16tf = ops / med["f16gm"] / 1e9
        print(f"  {f'{m}x{n}x{k}':>15s} {med['w4gm']:8.4f} {w4tf:7.2f} {vp('w4gm'):5.1f} "
              f"{med['f16gm']:8.4f} {f16tf:7.2f} {vp('f16gm'):5.1f} {med['f16gm']/med['w4gm']:7.2f}")
        for p in (dx, dw4, dscT, dw16, dc):
            free(p)
    H.ck("eventDestroy", hip.hipEventDestroy(ev0))
    H.ck("eventDestroy", hip.hipEventDestroy(ev1))
    print("RESULT: PASS")


if __name__ == "__main__":
    main()
