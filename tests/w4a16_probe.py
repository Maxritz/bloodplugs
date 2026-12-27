"""SCMU W4A16 Phase 1 probe: baseline 64x64 G=32 GEMM exactness + benchmark.

Kernel: build/w4a16_gfx1031.hsaco -> gemm_nt_w4a16_kernel (docs/W4A16-SPEC.md)
Baseline: production build/gemm_gfx1031.hsaco -> gemm_nt_f16_kernel with
pre-dequantised fp16 weights (same shapes, round-robin same run).

Exactness first (all modes, ragged M/N, determinism), then round-robin HIP
event timing (9 bursts x inner launches, median + range), kernel-only.
Run: python tests/w4a16_probe.py
"""
import ctypes
import math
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
PEAK_F16 = 80 * 32 * 2 * 2 * 2.424e9   # 24.82 TFLOPS (2 ops per MAC)


def launch_w4(mod, m, n, k, gm, flags, da, dw, dsc, dz, dc):
    gx, gy = (n + 63) // 64, (m + 63) // 64
    holders = [ctypes.c_void_p(da), ctypes.c_void_p(dw), ctypes.c_void_p(dsc),
               ctypes.c_void_p(dz), ctypes.c_void_p(dc),
               ctypes.c_uint64(m), ctypes.c_uint64(n), ctypes.c_uint64(k),
               ctypes.c_uint64(gm), ctypes.c_uint64(flags)]
    arr = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders])
    H.ck("launch gemm_nt_w4a16_kernel",
         hip.hipModuleLaunchKernel(mod.fn("gemm_nt_w4a16_kernel"), gx, gy, 1, 128, 1, 1, 0,
                                   None, ctypes.cast(arr, ctypes.c_void_p), None))


def launch_f16(mod, m, n, k, gm, da, db, dc):
    gx, gy = (n + 63) // 64, (m + 63) // 64
    holders = [ctypes.c_void_p(da), ctypes.c_void_p(db), ctypes.c_void_p(dc),
               ctypes.c_uint64(m), ctypes.c_uint64(n), ctypes.c_uint64(k), ctypes.c_uint64(gm)]
    arr = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders])
    H.ck("launch gemm_nt_f16_kernel",
         hip.hipModuleLaunchKernel(mod.fn("gemm_nt_f16_kernel"), gx, gy, 1, 128, 1, 1, 0,
                                   None, ctypes.cast(arr, ctypes.c_void_p), None))


def alloc_copy(arr):
    p = ctypes.c_void_p()
    H.ck("hipMalloc", hip.hipMalloc(ctypes.byref(p), arr.nbytes))
    H.ck("h2d", hip.hipMemcpy(p, arr.ctypes.data_as(ctypes.c_void_p), arr.nbytes, 1))
    return p


def free(p):
    if p and p.value:
        H.ck("hipFree", hip.hipFree(p))


def make_case(n, k, mode, rng):
    """Return logical u/q array, packed weights, metadata (transposed), dequant fp16."""
    if mode == 2:
        q = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
        scales, zeros = R.make_meta(n, k, asymmetric=False, rng=rng)
        # symmetric signed: zero point z_ob = 8; q -> u_ob = q + 8
        w16 = R.dequant_fp16(q, scales, zeros, 2)
        wpack = R.pack_for_kernel(q, 2)
        zeros_out = zeros
    else:
        u = rng.integers(0, 16, size=(n, k), dtype=np.int16)
        asymmetric = True
        scales, zeros = R.make_meta(n, k, asymmetric=asymmetric, rng=rng)
        if mode == 1:
            zeros = np.full_like(zeros, 8)
        w16 = R.dequant_fp16(u, scales, zeros, mode)
        wpack = R.pack_for_kernel(u, mode)
        zeros_out = zeros
    return w16, wpack, scales, zeros_out


def exactness(mod, rng):
    print("== exactness ==")
    ok_all = True
    shapes = [(64, 64, 32), (64, 64, 64), (65, 33, 32), (130, 257, 96),
              (128, 128, 256), (256, 384, 512), (33, 65, 32)]
    for mode in (0, 1, 2):
        for (m, n, k) in shapes:
            a = rng.normal(0.0, 1.0, size=(m, k)).astype(np.float16)
            w16, wpack, scales, zeros = make_case(n, k, mode, rng)
            sc_t = R.transposed_meta(scales)
            z_t = R.transposed_meta(zeros)
            c = np.zeros((m, n), dtype=np.float32)
            da = alloc_copy(a); dw = alloc_copy(wpack); dsc = alloc_copy(sc_t)
            dz = alloc_copy(z_t) if mode != 1 else ctypes.c_void_p(0)
            dc = alloc_copy(c)
            launch_w4(mod, m, n, k, 4, mode, da.value, dw.value,
                      dsc.value, dz.value if dz else 0, dc.value)
            H.ck("sync", hip.hipDeviceSynchronize())
            H.ck("d2h", hip.hipMemcpy(c.ctypes.data_as(ctypes.c_void_p), dc, c.nbytes, 2))
            ref = a.astype(np.float64) @ w16.astype(np.float64).T
            err = np.abs(c.astype(np.float64) - ref)
            max_ref = float(np.max(np.abs(ref))) if ref.size else 0.0
            tol = max(1e-5 * (1.0 + max_ref), 5e-5 * max_ref)
            max_err = float(np.max(err)) if err.size else 0.0
            rms_rel = float(np.sqrt(np.mean(err ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-30)) if err.size else 0.0
            ok = bool(np.all(err <= tol)) and rms_rel <= 2e-4
            # determinism: launch again into fresh C
            c2 = np.zeros((m, n), dtype=np.float32)
            dc2 = alloc_copy(c2)
            launch_w4(mod, m, n, k, 4, mode, da.value, dw.value,
                      dsc.value, dz.value if dz else 0, dc2.value)
            H.ck("sync", hip.hipDeviceSynchronize())
            H.ck("d2h", hip.hipMemcpy(c2.ctypes.data_as(ctypes.c_void_p), dc2, c2.nbytes, 2))
            det = bool(np.array_equal(c, c2))
            ok = ok and det
            ok_all &= ok
            print(f"  mode {mode} {m}x{n}x{k}: {'PASS' if ok else 'FAIL'} "
                  f"max_err={max_err:.3e} tol={tol:.3e} rms_rel={rms_rel:.2e} det={det}")
            for p in (da, dw, dsc, dc, dc2):
                free(p)
            if mode != 1:
                free(dz)
    # Exactness with power-of-two scale and integer weights: W16 exact.
    for mode in (0, 2):
        m, n, k = 65, 130, 128
        a = rng.normal(0.0, 0.5, size=(m, k)).astype(np.float16)
        uq = rng.integers(0, 16, size=(n, k), dtype=np.int16) if mode == 0 else \
             rng.integers(-8, 8, size=(n, k), dtype=np.int16)
        scales = np.full((n, k // 32), 0.5, dtype=np.float16)
        zeros = np.full((n, k // 32), 8.0, dtype=np.float16)
        w16 = R.dequant_fp16(uq, scales, zeros, mode)
        wpack = R.pack_for_kernel(uq, mode)
        sc_t = R.transposed_meta(scales); z_t = R.transposed_meta(zeros)
        c = np.zeros((m, n), dtype=np.float32)
        da = alloc_copy(a); dw = alloc_copy(wpack); dsc = alloc_copy(sc_t)
        dz = alloc_copy(z_t); dc = alloc_copy(c)
        launch_w4(mod, m, n, k, 4, mode, da.value, dw.value, dsc.value, dz.value, dc.value)
        H.ck("sync", hip.hipDeviceSynchronize())
        H.ck("d2h", hip.hipMemcpy(c.ctypes.data_as(ctypes.c_void_p), dc, c.nbytes, 2))
        ref = a.astype(np.float64) @ w16.astype(np.float64).T
        max_err = float(np.max(np.abs(c.astype(np.float64) - ref)))
        max_ref = float(np.max(np.abs(ref)))
        ok = max_err <= max(1e-5, 5e-5 * max_ref)
        ok_all &= ok
        print(f"  exact-scale mode {mode} {m}x{n}x{k}: {'PASS' if ok else 'FAIL'} "
              f"max_err={max_err:.3e} (ref max {max_ref:.3f})")
        for p in (da, dw, dsc, dz, dc):
            free(p)
    return ok_all


def asm_resources():
    path = os.path.join(ROOT, "build", "w4a16_gfx1031.s")
    if not os.path.exists(path):
        return "resource report unavailable"
    s = open(path, encoding="utf-8", errors="replace").read()
    name = "gemm_nt_w4a16_kernel"
    m = re.search(r"\.set\s+\.L" + name + r"\.num_vgpr,\s*(\d+)", s)
    l = re.search(r"(?s)\.amdhsa_kernel\s+" + name + r".*?\.amdhsa_group_segment_fixed_size\s+(\d+)", s)
    start = s.find(name + ":")
    region = s[start:]
    spill = len(re.findall(r"scratch_(?:load|store)", region))
    ops = {k: len(re.findall(k, region)) for k in
           ("v_dot2c?_f32_f16", "v_pk_add_f16", "v_pk_mul_f16", "v_and_or_b32", "v_lshrrev_b32")}
    return (f"VGPR={m.group(1) if m else '?'} LDS={l.group(1) if l else '?'} spills={spill} "
            f"static ops={ops} (3 mode bodies)")


def main():
    w4 = H.Mod(os.path.join(ROOT, "build", "w4a16_gfx1031.hsaco"))
    f16 = H.Mod(os.path.join(ROOT, "build", "gemm_gfx1031.hsaco"))
    rng = np.random.default_rng(2026)
    print("w4a16 baseline resources:", asm_resources())

    ok = exactness(w4, rng)
    if not ok:
        print("RESULT: FAIL (exactness)")
        sys.exit(1)

    ev0 = ctypes.c_void_p(); ev1 = ctypes.c_void_p()
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev0)))
    H.ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev1)))

    shapes = [(1024, 1024, 1024), (2048, 2048, 2048), (3072, 3072, 3072),
              (4096, 4096, 4096), (128, 4096, 4096), (512, 4096, 4096),
              (128, 11008, 4096), (512, 11008, 4096), (128, 4096, 11008),
              (512, 4096, 11008)]
    print("\n== round-robin benchmark (W4A16 mode 1 symmetric vs frozen f16 with pre-dequantized fp16 weights) ==")
    print(f"  {'shape':>18s}  {'w4 ms':>9s} {'TFLOPS':>7s} {'%peak':>6s} {'var%':>5s}  "
          f"{'f16 ms':>9s} {'TFLOPS':>7s} {'%peak':>6s} {'var%':>5s}  {'w4/f16':>6s}")
    for (m, n, k) in shapes:
        a = rng.normal(0.0, 1.0, size=(m, k)).astype(np.float16)
        u = rng.integers(0, 16, size=(n, k), dtype=np.int16)
        scales, _ = R.make_meta(n, k, asymmetric=False, rng=rng)
        z8 = np.full_like(scales, 8)
        w16 = R.dequant_fp16(u, scales, z8, 1)
        wpack = R.pack_for_kernel(u, 1)
        sc_t = R.transposed_meta(scales)
        c = np.zeros((m, n), dtype=np.float32)
        da = alloc_copy(a); dw = alloc_copy(wpack); dsc = alloc_copy(sc_t)
        dbf = alloc_copy(w16); dc = alloc_copy(c)
        launch_w4(w4, m, n, k, 4, 1, da.value, dw.value, dsc.value, 0, dc.value)
        launch_f16(f16, m, n, k, 4, da.value, dbf.value, dc.value)
        H.ck("sync", hip.hipDeviceSynchronize())
        ops = 2.0 * m * n * k
        inner = 10 if ops < 3e10 else (6 if ops < 8e10 else 3)
        samples = {"w4": [], "f16": []}
        fns = {"w4": lambda: launch_w4(w4, m, n, k, 4, 1, da.value, dw.value, dsc.value, 0, dc.value),
               "f16": lambda: launch_f16(f16, m, n, k, 4, da.value, dbf.value, dc.value)}
        for _ in range(2 * inner):
            fns["w4"](); fns["f16"]()
        H.ck("sync", hip.hipDeviceSynchronize())
        for lab in ("w4", "f16"):
            pass
        for _r in range(9):
            for lab in ("w4", "f16"):
                H.ck("record", hip.hipEventRecord(ev0, None))
                for _ in range(inner):
                    fns[lab]()
                H.ck("record", hip.hipEventRecord(ev1, None))
                H.ck("eventSync", hip.hipEventSynchronize(ev1))
                msf = ctypes.c_float()
                H.ck("elapsed", hip.hipEventElapsedTime(ctypes.byref(msf), ev0, ev1))
                samples[lab].append(max(msf.value, 0.0) / inner)
                H.ck("sync", hip.hipDeviceSynchronize())
        w4_med = statistics.median(samples["w4"])
        f16_med = statistics.median(samples["f16"])
        w4_tf = ops / w4_med / 1e9 if w4_med > 0 else 0.0
        f16_tf = ops / f16_med / 1e9 if f16_med > 0 else 0.0
        def varp(s, med):
            return (max(s) - min(s)) / med * 100.0 if med > 0 else 0.0
        print(f"  {f'{m}x{n}x{k}':>18s}  {w4_med:9.4f} {w4_tf:7.2f} {100*w4_tf/(PEAK_F16/1e12):5.1f}% "
              f"{varp(samples['w4'], w4_med):5.1f}  {f16_med:9.4f} {f16_tf:7.2f} "
              f"{100*f16_tf/(PEAK_F16/1e12):5.1f}% {varp(samples['f16'], f16_med):5.1f}  "
              f"{(f16_med / w4_med) if w4_med > 0 else 0:6.2f}")
        for p in (da, dw, dsc, dbf, dc):
            free(p)
    H.ck("eventDestroy", hip.hipEventDestroy(ev0))
    H.ck("eventDestroy", hip.hipEventDestroy(ev1))
    print("RESULT: PASS")


if __name__ == "__main__":
    main()
