"""End-to-end test + benchmark harness for build/bloodplugs.dll (Blood cdylib).

Calls the exported C ABI through ctypes against numpy references on the real
RX 6700 XT (gfx1031), and reports kernel time (HIP events from the plugin),
achieved TFLOPS/TOPS and % of the gfx1031 dot-instruction ceiling.
"""
import ctypes
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DLL = os.path.join(ROOT, "build", "bloodplugs.dll")

lib = ctypes.CDLL(DLL)
P = ctypes.c_void_p
SZ = ctypes.c_size_t
U64 = ctypes.c_uint64
I32 = ctypes.c_int32
F64 = ctypes.c_double

lib.bloodplugs_gemm_f16.argtypes = [P, SZ, P, SZ, P, SZ, U64, U64, U64]
lib.bloodplugs_gemm_f16.restype = I32
lib.bloodplugs_gemm_f16_ex.argtypes = [P, SZ, P, SZ, P, SZ, U64, U64, U64, U64]
lib.bloodplugs_gemm_f16_ex.restype = I32
lib.bloodplugs_gemm_i8.argtypes = [P, SZ, P, SZ, P, SZ, U64, U64, U64]
lib.bloodplugs_gemm_i8.restype = I32
lib.bloodplugs_gemm_i8_ex.argtypes = [P, SZ, P, SZ, P, SZ, U64, U64, U64, U64]
lib.bloodplugs_gemm_i8_ex.restype = I32
lib.bloodplugs_gemm_i4.argtypes = [P, SZ, P, SZ, P, SZ, U64, U64, U64]
lib.bloodplugs_gemm_i4.restype = I32
lib.bloodplugs_gemm_i4_ex.argtypes = [P, SZ, P, SZ, P, SZ, U64, U64, U64, U64]
lib.bloodplugs_gemm_i4_ex.restype = I32
lib.bloodplugs_gemm_i16.argtypes = [P, SZ, P, SZ, P, SZ, U64, U64, U64]
lib.bloodplugs_gemm_i16.restype = I32
lib.bloodplugs_gemm_i16_ex.argtypes = [P, SZ, P, SZ, P, SZ, U64, U64, U64, U64]
lib.bloodplugs_gemm_i16_ex.restype = I32
lib.bloodplugs_dev_alloc.argtypes = [U64]
lib.bloodplugs_dev_alloc.restype = U64
lib.bloodplugs_dev_free.argtypes = [U64]
lib.bloodplugs_dev_free.restype = I32
lib.bloodplugs_dev_write.argtypes = [U64, P, SZ]
lib.bloodplugs_dev_write.restype = I32
lib.bloodplugs_dev_read.argtypes = [P, SZ, U64]
lib.bloodplugs_dev_read.restype = I32
lib.bloodplugs_dev_gemm_f16.argtypes = [U64, U64, U64, U64, U64, U64]
lib.bloodplugs_dev_gemm_f16.restype = I32
lib.bloodplugs_dev_gemm_f16_ex.argtypes = [U64, U64, U64, U64, U64, U64, U64]
lib.bloodplugs_dev_gemm_f16_ex.restype = I32
lib.bloodplugs_dev_gemm_i8.argtypes = [U64, U64, U64, U64, U64, U64]
lib.bloodplugs_dev_gemm_i8.restype = I32
lib.bloodplugs_dev_gemm_i8_ex.argtypes = [U64, U64, U64, U64, U64, U64, U64]
lib.bloodplugs_dev_gemm_i8_ex.restype = I32
lib.bloodplugs_dev_gemm_i4.argtypes = [U64, U64, U64, U64, U64, U64]
lib.bloodplugs_dev_gemm_i4.restype = I32
lib.bloodplugs_dev_gemm_i16.argtypes = [U64, U64, U64, U64, U64, U64]
lib.bloodplugs_dev_gemm_i16.restype = I32
lib.bloodplugs_sync.restype = I32
lib.bloodplugs_last_kernel_ms.restype = F64
lib.bloodplugs_device_count.restype = I32
lib.bloodplugs_init.restype = I32
lib.bloodplugs_last_error.argtypes = [P, SZ]
lib.bloodplugs_last_error.restype = U64
lib.bloodplugs_set_swizzle.argtypes = [U64]
lib.bloodplugs_set_swizzle.restype = U64

# gfx1031 RX 6700 XT: 40 CUs = 80 SIMD32, hipInfo clock 2424 MHz.
CLK = 2.424e9
SIMD32 = 80
PEAK_F16 = SIMD32 * 32 * 4 * CLK        # v_dot2_f32_f16: 4 flops / lane / instr
PEAK_I8 = SIMD32 * 32 * 8 * CLK         # v_dot4_i32_i8:  8 ops  / lane / instr
PEAK_I4 = SIMD32 * 32 * 16 * CLK        # v_dot8_i32_i4: 16 ops  / lane / instr


def err_msg():
    buf = ctypes.create_string_buffer(512)
    n = lib.bloodplugs_last_error(buf, 512)
    return buf.value.decode(errors="replace")


def gemm_f16(a, b, c, m, n, k, group_m=None):
    if group_m is None:
        rc = lib.bloodplugs_gemm_f16(a.ctypes.data, a.size, b.ctypes.data, b.size,
                                     c.ctypes.data, c.size, m, n, k)
    else:
        rc = lib.bloodplugs_gemm_f16_ex(a.ctypes.data, a.size, b.ctypes.data, b.size,
                                        c.ctypes.data, c.size, m, n, k, group_m)
    if rc != 0:
        raise RuntimeError(f"gemm_f16 rc={rc}: {err_msg()}")
    return rc


def gemm_i8(a, b, c, m, n, k, group_m=None):
    if group_m is None:
        rc = lib.bloodplugs_gemm_i8(a.ctypes.data, a.size, b.ctypes.data, b.size,
                                    c.ctypes.data, c.size, m, n, k)
    else:
        rc = lib.bloodplugs_gemm_i8_ex(a.ctypes.data, a.size, b.ctypes.data, b.size,
                                       c.ctypes.data, c.size, m, n, k, group_m)
    if rc != 0:
        raise RuntimeError(f"gemm_i8 rc={rc}: {err_msg()}")
    return rc


def check_f16(m, n, k, group_m=None):
    rng = np.random.default_rng(0)
    a = (rng.standard_normal((m, k)) * 0.5).astype(np.float16)
    b = (rng.standard_normal((n, k)) * 0.5).astype(np.float16)
    c = np.zeros((m, n), dtype=np.float32)
    gemm_f16(a, b, c, m, n, k, group_m)
    ref = a.astype(np.float32) @ b.astype(np.float32).T
    rel = float(np.abs(c - ref).max() / (np.abs(ref).max() + 1e-9))
    ok = rel < 2e-2
    print(f"  f16 {m}x{n}x{k}: {'OK' if ok else 'FAIL'} rel={rel:.3g}")
    return ok


def check_i8(m, n, k, group_m=None):
    rng = np.random.default_rng(1)
    a = rng.integers(-128, 128, size=(m, k), dtype=np.int8)
    b = rng.integers(-128, 128, size=(n, k), dtype=np.int8)
    c = np.zeros((m, n), dtype=np.int32)
    gemm_i8(a, b, c, m, n, k, group_m)
    ref = a.astype(np.int64) @ b.astype(np.int64).T
    ok = bool((c.astype(np.int64) == ref).all())
    print(f"  i8  {m}x{n}x{k}: {'OK' if ok else 'FAIL'} exact={ok}")
    return ok


def pack_i4(x):
    """Pack signed int4 values [-8,7] into bytes: low nibble = even k, high = odd k."""
    u = (x.astype(np.int16) & 0xF).astype(np.uint8)
    return (u[:, 0::2] | (u[:, 1::2] << 4)).astype(np.uint8)


def check_i4(m, n, k, group_m=None):
    rng = np.random.default_rng(4)
    a = rng.integers(-8, 8, size=(m, k), dtype=np.int16)
    b = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
    ap = np.ascontiguousarray(pack_i4(a))
    bp = np.ascontiguousarray(pack_i4(b))
    c = np.zeros((m, n), dtype=np.int32)
    rc = lib.bloodplugs_gemm_i4(ap.ctypes.data, ap.size, bp.ctypes.data, bp.size,
                                c.ctypes.data, c.size, m, n, k)
    if rc != 0:
        raise RuntimeError(f"gemm_i4 rc={rc}: {err_msg()}")
    ref = a.astype(np.int64) @ b.astype(np.int64).T
    ok = bool((c.astype(np.int64) == ref).all())
    print(f"  i4  {m}x{n}x{k}: {'OK' if ok else 'FAIL'} exact={ok}")
    return ok


def check_i16(m, n, k, group_m=None):
    rng = np.random.default_rng(6)
    a = rng.integers(-200, 200, size=(m, k), dtype=np.int16)
    b = rng.integers(-200, 200, size=(n, k), dtype=np.int16)
    c = np.zeros((m, n), dtype=np.int32)
    rc = lib.bloodplugs_gemm_i16(a.ctypes.data, a.size, b.ctypes.data, b.size,
                                 c.ctypes.data, c.size, m, n, k)
    if rc != 0:
        raise RuntimeError(f"gemm_i16 rc={rc}: {err_msg()}")
    ref = a.astype(np.int64) @ b.astype(np.int64).T
    ok = bool((c.astype(np.int64) == ref).all())
    print(f"  i16 {m}x{n}x{k}: {'OK' if ok else 'FAIL'} exact={ok}")
    return ok


def bench_dev(kind, m, n, k, iters=15):
    """Time the device-resident API (no H2D/D2H in the loop)."""
    rng = np.random.default_rng(2)
    if kind == "f16":
        a_in = (rng.standard_normal((m, k)) * 0.5).astype(np.float16)
        b_in = (rng.standard_normal((n, k)) * 0.5).astype(np.float16)
        c = np.zeros((m, n), dtype=np.float32)
        ref = a_in.astype(np.float32) @ b_in.astype(np.float32).T
    elif kind == "i16":
        a_in = rng.integers(-200, 200, size=(m, k), dtype=np.int16)
        b_in = rng.integers(-200, 200, size=(n, k), dtype=np.int16)
        c = np.zeros((m, n), dtype=np.int32)
        ref = a_in.astype(np.int64) @ b_in.astype(np.int64).T
    elif kind == "i8":
        a_in = rng.integers(-128, 128, size=(m, k), dtype=np.int8)
        b_in = rng.integers(-128, 128, size=(n, k), dtype=np.int8)
        c = np.zeros((m, n), dtype=np.int32)
        ref = a_in.astype(np.int64) @ b_in.astype(np.int64).T
    else:  # i4
        a_ref = rng.integers(-8, 8, size=(m, k), dtype=np.int16)
        b_ref = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
        a_in = np.ascontiguousarray(pack_i4(a_ref))
        b_in = np.ascontiguousarray(pack_i4(b_ref))
        c = np.zeros((m, n), dtype=np.int32)
        ref = a_ref.astype(np.int64) @ b_ref.astype(np.int64).T

    da = lib.bloodplugs_dev_alloc(a_in.nbytes)
    db = lib.bloodplugs_dev_alloc(b_in.nbytes)
    dc = lib.bloodplugs_dev_alloc(c.nbytes)
    if not (da and db and dc):
        raise RuntimeError("dev_alloc failed: " + err_msg())
    assert lib.bloodplugs_dev_write(da, a_in.ctypes.data, a_in.nbytes) == 0
    assert lib.bloodplugs_dev_write(db, b_in.ctypes.data, b_in.nbytes) == 0

    def run():
        if kind == "f16":
            rc = lib.bloodplugs_dev_gemm_f16(da, db, dc, m, n, k)
        elif kind == "i16":
            rc = lib.bloodplugs_dev_gemm_i16(da, db, dc, m, n, k)
        elif kind == "i8":
            rc = lib.bloodplugs_dev_gemm_i8(da, db, dc, m, n, k)
        else:
            rc = lib.bloodplugs_dev_gemm_i4(da, db, dc, m, n, k)
        if rc != 0:
            raise RuntimeError(f"dev_gemm {kind} rc={rc}: {err_msg()}")

    run()
    lib.bloodplugs_sync()
    lib.bloodplugs_dev_read(c.ctypes.data, c.nbytes, dc)

    if kind == "f16":
        rel = float(np.abs(c - ref).max() / (np.abs(ref).max() + 1e-9))
        ok = rel < 2e-2
    else:
        ok = bool((c.astype(np.int64) == ref).all())

    best_ms = 1e9
    wall_ms = 1e9
    for _ in range(5):
        run(); lib.bloodplugs_sync()
    for _ in range(iters):
        t0 = time.perf_counter()
        run()
        lib.bloodplugs_sync()
        wall = (time.perf_counter() - t0) * 1e3
        ms = lib.bloodplugs_last_kernel_ms()
        best_ms = min(best_ms, ms)
        wall_ms = min(wall_ms, wall)

    flops = 2.0 * m * n * k
    peak = {"f16": PEAK_F16, "i16": PEAK_F16, "i8": PEAK_I8, "i4": PEAK_I4}[kind]
    tflops = flops / best_ms / 1e9
    pct = 100.0 * tflops / (peak / 1e12)
    unit = "TFLOPS" if kind in ("f16", "i16") else "TOPS"
    print(f"  {kind:3s} {m}x{n}x{k}: {'OK' if ok else 'FAIL'} kernel={best_ms:.4f} ms "
          f"({tflops:.2f} {unit}, {pct:.1f}% of {peak/1e12:.1f} peak) "
          f"wall={wall_ms:.4f} ms ws={(a_in.nbytes + b_in.nbytes + c.nbytes)/1048576:.1f} MiB")
    lib.bloodplugs_dev_free(da)
    lib.bloodplugs_dev_free(db)
    lib.bloodplugs_dev_free(dc)
    return ok, best_ms


def main():
    print("init:", lib.bloodplugs_init(), "devices:", lib.bloodplugs_device_count(), "err:", err_msg())
    assert lib.bloodplugs_init() == 0

    print("== validation ==")
    a = np.zeros((2, 2), dtype=np.float16)
    b = np.zeros((2, 2), dtype=np.float16)
    c = np.zeros((2, 2), dtype=np.float32)
    rc = lib.bloodplugs_gemm_f16(a.ctypes.data, 3, b.ctypes.data, b.size, c.ctypes.data, c.size, 2, 2, 2)
    assert rc == -2, rc
    c[:] = 7.0
    rc = lib.bloodplugs_gemm_f16(a.ctypes.data, 0, b.ctypes.data, 0, c.ctypes.data, c.size, 2, 2, 0)
    assert rc == 0, rc
    assert (c == 0).all()
    rc = lib.bloodplugs_gemm_f16(a.ctypes.data, 0, b.ctypes.data, b.size, c.ctypes.data, 0, 0, 2, 2)
    assert rc == 0
    print("  OK")

    print("== correctness ==")
    ok = True
    for (m, n, k) in [(2, 2, 2), (64, 64, 32), (65, 33, 17), (256, 256, 256), (1024, 1024, 1024)]:
        ok &= check_f16(m, n, k)
    for (m, n, k) in [(2, 2, 2), (64, 64, 32), (65, 33, 17), (1024, 1024, 1024)]:
        ok &= check_i8(m, n, k)
    for (m, n, k) in [(64, 64, 64), (65, 33, 40), (256, 256, 256), (1024, 1024, 1024),
                      # ragged fallback shapes (below the 32-tile c8 threshold)
                      (130, 130, 384), (129, 257, 512), (131, 129, 256),
                      # ragged shapes that do select the embedded c8 cluster (>=32 c8 tiles)
                      (130, 2048, 384), (129, 2065, 512), (131, 2051, 256)]:
        ok &= check_i4(m, n, k)
    for (m, n, k) in [(2, 2, 2), (64, 64, 32), (65, 33, 17), (1024, 1024, 1024)]:
        ok &= check_i16(m, n, k)

    print("== device API + benchmark (f16, dot2.f16) ==")
    for shape in [(1024, 1024, 1024), (2048, 2048, 2048), (3072, 3072, 3072), (4096, 4096, 4096), (128, 4096, 4096)]:
        o, _ = bench_dev("f16", *shape)
        ok &= o
    print("== device API + benchmark (i16, dot2.i16) ==")
    for shape in [(1024, 1024, 1024), (2048, 2048, 2048), (4096, 4096, 4096), (128, 4096, 4096)]:
        o, _ = bench_dev("i16", *shape)
        ok &= o
    print("== device API + benchmark (i8, dot4) ==")
    for shape in [(1024, 1024, 1024), (2048, 2048, 2048), (3072, 3072, 3072), (4096, 4096, 4096), (128, 4096, 4096)]:
        o, _ = bench_dev("i8", *shape)
        ok &= o
    print("== device API + benchmark (i4, dot8) ==")
    for shape in [(1024, 1024, 1024), (2048, 2048, 2048), (3072, 3072, 3072), (4096, 4096, 4096), (128, 4096, 4096)]:
        o, _ = bench_dev("i4", *shape)
        ok &= o

    print("== swizzle / Infinity Cache sweep (f16 2048^3 [32 MiB ws] and 4096^3 [128 MiB ws]) ==")
    for (m, n, k) in [(2048, 2048, 2048), (4096, 4096, 4096)]:
        for gm in [0, 2, 4, 8, 16]:
            lib.bloodplugs_set_swizzle(gm)
            rng = np.random.default_rng(3)
            aa = (rng.standard_normal((m, k)) * 0.5).astype(np.float16)
            bb = (rng.standard_normal((n, k)) * 0.5).astype(np.float16)
            cc = np.zeros((m, n), dtype=np.float32)
            da = lib.bloodplugs_dev_alloc(aa.nbytes); db = lib.bloodplugs_dev_alloc(bb.nbytes); dc = lib.bloodplugs_dev_alloc(cc.nbytes)
            lib.bloodplugs_dev_write(da, aa.ctypes.data, aa.nbytes)
            lib.bloodplugs_dev_write(db, bb.ctypes.data, bb.nbytes)
            best = 1e9
            for _ in range(8):
                lib.bloodplugs_dev_gemm_f16(da, db, dc, m, n, k)
                lib.bloodplugs_sync()
                best = min(best, lib.bloodplugs_last_kernel_ms())
            tflops = 2.0 * m * n * k / best / 1e9
            print(f"  gm={gm:2d} {m}^3: {best:.4f} ms  {tflops:.2f} TFLOPS ({100*tflops/(PEAK_F16/1e12):.1f}%)")
            lib.bloodplugs_dev_free(da); lib.bloodplugs_dev_free(db); lib.bloodplugs_dev_free(dc)
        lib.bloodplugs_set_swizzle(0)

    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
