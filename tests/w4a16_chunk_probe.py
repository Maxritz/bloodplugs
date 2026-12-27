"""W4A16 M=8 K-chunked activation-staging experiment probe.

Kernels: build/w4a16_chunk_gfx1031.hsaco (isolated, not embedded):
  gemv_nt_w4a16_chunk{256,512,1024,2048}_kernel
Baselines same run:
  W4A16 existing GEMV (row-major) / existing GEMM (transposed) from w4a16 module
  FP16 production GEMV and GEMM from build/gemm_gfx1031.hsaco

Exactness first: 4 chunks x 3 modes x 2 metadata layouts x 4 shapes (ragged
M/N, M padding, K tails incl. K=11008) + determinism.
Then resource/occupancy report and round-robin timing (9 bursts x 15 launches)
on (8,4096,4096), (8,11008,4096), (8,4096,11008).

Run: python tests/w4a16_chunk_probe.py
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
PEAK_F16 = GP.PEAK_F16

CHUNKS = [
    ("gemv_nt_w4a16_chunk256_kernel", 256),
    ("gemv_nt_w4a16_chunk512_kernel", 512),
    ("gemv_nt_w4a16_chunk1024_kernel", 1024),
    ("gemv_nt_w4a16_chunk2048_kernel", 2048),
]


def chunk_lds(kchunk):
    return 8 * (kchunk // 2) * 4  # CH_MT * D * 4


def launch_chunk(mod, kname, m, n, k, flags, x, w, sc, zr, y):
    lds = chunk_lds(int(re.search(r"chunk(\d+)", kname).group(1)))
    assert lds <= 65536, f"LDS {lds} > 65536"
    gx = (n + 15) // 16  # CH_WAVES*CH_RB = 16 rows per block
    vals = [GP.ptr_arg(x), GP.ptr_arg(w), GP.ptr_arg(sc), GP.ptr_arg(zr),
            GP.ptr_arg(y), m, n, k, flags]
    GP.launch_args(mod.fn(kname), gx, 128, lds, vals)


def check_close(c, ref, label):
    err = np.abs(c.astype(np.float64) - ref)
    max_ref = float(np.max(np.abs(ref))) if ref.size else 0.0
    max_err = float(np.max(err)) if err.size else 0.0
    tol = max(1e-5 * (1.0 + max_ref), 5e-5 * max_ref)
    rms = float(np.sqrt(np.mean(err ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-30)) if err.size else 0.0
    ok = bool(np.all(err <= tol)) and rms <= 2e-4
    if not ok:
        print(f"  {label}: FAIL max_err={max_err:.3e} tol={tol:.3e} rms={rms:.2e}")
    return ok, max_err


def exactness(chunk_mod, rng):
    print("== exactness (chunked M=8, MT=8 padded) ==")
    shapes = [(8, 65, 96), (5, 33, 512), (8, 64, 1024), (8, 17, 11008)]
    ok_all = True
    for (kname, kc) in CHUNKS:
        for mode in (0, 1, 2):
            for meta_row in (False, True):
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
                    launch_chunk(chunk_mod, kname, m, n, k, flags,
                                 dx.value, dw.value, dsc.value,
                                 dz.value if dz else 0, dy.value)
                    H.ck("sync", hip.hipDeviceSynchronize())
                    H.ck("d2h", hip.hipMemcpy(y.ctypes.data_as(ctypes.c_void_p), dy, y.nbytes, 2))
                    ref = x.astype(np.float64) @ w16.astype(np.float64).T
                    ok, err = check_close(y, ref, f"{kname} mode={mode} row={meta_row} {m}x{n}x{k}")
                    ok_combo &= ok
                    worst = max(worst, err)
                    if (m, n, k) == shapes[0]:
                        y2 = np.zeros_like(y); dy2 = GP.alloc_copy(y2)
                        launch_chunk(chunk_mod, kname, m, n, k, flags,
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
                tag = f"{kname.replace('gemv_nt_w4a16_', '')} mode={mode} meta={'row' if meta_row else 'trans'}"
                print(f"  {tag:42s}: {'PASS' if ok_combo else 'FAIL'} worst_max_err={worst:.3e} det={det_ok}")
    return ok_all


def resource_report():
    print("\n== resources (static asm; dynamic LDS = 16*KCHUNK bytes at MT=8) ==")
    path = os.path.join(ROOT, "build", "w4a16_chunk_gfx1031.s")
    s = open(path, encoding="utf-8", errors="replace").read()
    print(f"  {'kernel':26s} {'VGPR':>5s} {'LDS KiB':>8s} {'spills':>6s} {'occ waves/SIMD':>14s} {'barriers K=4096':>15s}")
    for (kname, kc) in CHUNKS:
        m = re.search(r"\.set\s+\.L" + kname + r"\.num_vgpr,\s*(\d+)", s)
        start = s.find(kname + ":")
        end = s.find(".size\t" + kname, start + 1)
        region = s[start:end if end > 0 else len(s)]
        spill = len(re.findall(r"scratch_(?:load|store)", region))
        vgpr = int(m.group(1)) if m else -1
        lds = chunk_lds(kc)
        # 16-reg granule allocation for wave32; occupancy waves/SIMD formula.
        vgpr_alloc = ((vgpr + 15) // 16) * 16
        occ = min(16, 1024 // vgpr_alloc if vgpr_alloc else 16, 131072 // lds if lds else 16)
        nch = (4096 + kc - 1) // kc
        bars = 2 * nch - 1
        print(f"  {kname.replace('gemv_nt_w4a16_', ''):26s} {vgpr:5d} {lds/1024:8.1f} {spill:6d} "
              f"{occ:14d} {bars:15d}")


def bench(chunk_mod, w4_mod, gemm_mod, rng):
    shapes = [(8, 4096, 4096), (8, 11008, 4096), (8, 4096, 11008)]
    ev0 = ctypes.c_void_p(); ev1 = ctypes.c_void_p()
    H.ck("ev0", hip.hipEventCreate(ctypes.byref(ev0)))
    H.ck("ev1", hip.hipEventCreate(ctypes.byref(ev1)))
    # GPT-like clock warm-up before timing (500 x 1024^3 W4A16 GEMM ~95 ms).
    wm = rng.normal(0.0, 1.0, size=(1024, 1024)).astype(np.float16)
    _w16, _wp, _sr, _zr, _st, _zt = GP.make_weights(1024, 1024, 1, rng)
    wdx = GP.alloc_copy(wm); wdw = GP.alloc_copy(_wp); wds = GP.alloc_copy(_st)
    wdc = GP.alloc_copy(np.zeros((1024, 1024), dtype=np.float32))
    for _ in range(500):
        GP.launch_w4_gemm(w4_mod, 1024, 1024, 1024, 4, 1,
                          wdx.value, wdw.value, wds.value, 0, wdc.value)
    H.ck("sync", hip.hipDeviceSynchronize())
    for p in (wdx, wdw, wds, wdc):
        GP.free(p)

    print("\n== round-robin benchmark (9 bursts x 15 launches, HIP events, mode 1 symmetric) ==")
    print(f"  {'shape':>14s} {'candidate':>16s} {'ms':>8s} {'var%':>5s} {'GB/s':>7s} {'TFLOPS':>7s} "
          f"{'vsW4GEMM':>9s} {'vsF16GV':>8s} {'vsF16GM':>8s}")
    for (m, n, k) in shapes:
        x = rng.normal(0.0, 1.0, size=(m, k)).astype(np.float16)
        w16, wpack, sc_row, zr_row, sc_t, zr_t = GP.make_weights(n, k, 1, rng)
        y = np.zeros((m, n), dtype=np.float32)
        dx = GP.alloc_copy(x); dw4 = GP.alloc_copy(wpack)
        dscR = GP.alloc_copy(sc_row); dscT = GP.alloc_copy(sc_t)
        dw16 = GP.alloc_copy(w16); dy = GP.alloc_copy(y); dc = GP.alloc_copy(y)
        ops = 2.0 * m * n * k
        w4_bytes = n * k / 2 + n * (k // 32) * 2
        f16_bytes = n * k * 2
        f16_gemv_ok = (8 * ((k + 1) // 2) * 4 <= 65536)
        w4_gemv_ok = (8 * GP.gemv_padded_kd(k) * 4 <= 65536)
        cands = []
        if w4_gemv_ok:
            cands.append(("w4_gemv_row", lambda: GP.launch_w4_gemv(
                w4_mod, m, n, k, 1, dx.value, dw4.value, dscR.value, 0, dy.value, True), w4_bytes))
        cands.append(("w4_gemm", lambda: GP.launch_w4_gemm(
            w4_mod, m, n, k, 4, 1, dx.value, dw4.value, dscT.value, 0, dc.value), w4_bytes))
        if f16_gemv_ok:
            cands.append(("f16_gemv", lambda: GP.launch_f16_gemv(
                gemm_mod, m, n, k, dx.value, dw16.value, dy.value), f16_bytes))
        cands.append(("f16_gemm", lambda: GP.launch_f16_gemm(
            gemm_mod, m, n, k, 4, dx.value, dw16.value, dc.value), f16_bytes))
        for (kname, kc) in CHUNKS:
            cands.append((f"chunk{kc}", (lambda kn=kname: launch_chunk(
                chunk_mod, kn, m, n, k, 5, dx.value, dw4.value, dscR.value, 0, dy.value)), w4_bytes))
        cands.append(("chunk1024_trans", lambda: launch_chunk(
            chunk_mod, "gemv_nt_w4a16_chunk1024_kernel", m, n, k, 1,
            dx.value, dw4.value, dscT.value, 0, dy.value), w4_bytes))
        inner = 15
        for _lab, fn, _b in cands:
            for _ in range(2 * inner):
                fn()
        H.ck("sync", hip.hipDeviceSynchronize())
        samples = {lab: [] for lab, _, _ in cands}
        for _r in range(9):
            for lab, fn, _b in cands:
                H.ck("rec0", hip.hipEventRecord(ev0, None))
                for _ in range(inner):
                    fn()
                H.ck("rec1", hip.hipEventRecord(ev1, None))
                H.ck("evsync", hip.hipEventSynchronize(ev1))
                msf = ctypes.c_float()
                H.ck("elapsed", hip.hipEventElapsedTime(ctypes.byref(msf), ev0, ev1))
                samples[lab].append(max(msf.value, 0.0) / inner)
                H.ck("sync", hip.hipDeviceSynchronize())
        med = {lab: statistics.median(v) for lab, v in samples.items()}
        base_gemm = med["w4_gemm"]
        f16gv = med.get("f16_gemv", float("nan"))
        f16gm = med["f16_gemm"]
        for lab, _fn, bts in cands:
            ms = med[lab]
            var = (max(samples[lab]) - min(samples[lab])) / ms * 100.0 if ms > 0 else 0.0
            bw = bts / (ms * 1e-3) / 1e9 if ms > 0 else 0.0
            tf = ops / ms / 1e9 if ms > 0 else 0.0
            print(f"  {f'{m}x{n}x{k}':>14s} {lab:>16s} {ms:8.4f} {var:5.1f} {bw:7.1f} {tf:7.2f} "
                  f"{base_gemm / ms:9.2f} {(f16gv / ms if f16_gemv_ok else float('nan')):8.2f} {f16gm / ms:8.2f}")
        # (w4_gemv_row omitted for shapes where its LDS exceeds 64 KiB)
        best_chunk = min(med[f"chunk{kc}"] for _n, kc in CHUNKS)
        print(f"    => best chunk {best_chunk:.4f} ms vs W4A16 GEMM {base_gemm:.4f} ms "
              f"({base_gemm / best_chunk:.2f}x)")
        for p in (dx, dw4, dscR, dscT, dw16, dy, dc):
            GP.free(p)
    H.ck("evd0", hip.hipEventDestroy(ev0))
    H.ck("evd1", hip.hipEventDestroy(ev1))


def main():
    chunk_mod = H.Mod(os.path.join(ROOT, "build", "w4a16_chunk_gfx1031.hsaco"))
    w4_mod = H.Mod(os.path.join(ROOT, "build", "w4a16_gfx1031.hsaco"))
    gemm_mod = H.Mod(os.path.join(ROOT, "build", "gemm_gfx1031.hsaco"))
    rng = np.random.default_rng(505)
    resource_report()
    if not exactness(chunk_mod, rng):
        print("RESULT: FAIL (exactness)")
        sys.exit(1)
    bench(chunk_mod, w4_mod, gemm_mod, rng)
    print("RESULT: PASS")


if __name__ == "__main__":
    main()
