"""Plugin-level W4A16 C ABI tests through build/bloodplugs.dll.

Covers the opt-in feature flag, validation, host-buffer and device-resident
APIs, both metadata layouts (row-major -> GEMV M<=8, transposed -> GEMM),
all three quantisation modes, ragged M/N, exactness against the FP16-dequant
FP64 reference, and last_kernel_ms.

Run: python tests/test_w4a16_dll.py
"""
import ctypes
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w4a16_ref as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
lib = ctypes.CDLL(os.path.join(ROOT, "build", "bloodplugs.dll"))
P = ctypes.c_void_p
SZ = ctypes.c_size_t
U64 = ctypes.c_uint64
I32 = ctypes.c_int32
F64 = ctypes.c_double

lib.bloodplugs_init.restype = I32
lib.bloodplugs_device_count.restype = I32
lib.bloodplugs_set_w4a16_enabled.argtypes = [U64]
lib.bloodplugs_set_w4a16_enabled.restype = U64
lib.bloodplugs_gemm_w4a16.argtypes = [P, SZ, P, SZ, P, SZ, P, SZ, P, SZ, U64, U64, U64, U64, U64]
lib.bloodplugs_gemm_w4a16.restype = I32
lib.bloodplugs_gemm_w4a16_ex.argtypes = [P, SZ, P, SZ, P, SZ, P, SZ, P, SZ, U64, U64, U64, U64, U64, U64]
lib.bloodplugs_gemm_w4a16_ex.restype = I32
lib.bloodplugs_dev_alloc.argtypes = [U64]
lib.bloodplugs_dev_alloc.restype = U64
lib.bloodplugs_dev_free.argtypes = [U64]
lib.bloodplugs_dev_free.restype = I32
lib.bloodplugs_dev_write.argtypes = [U64, P, SZ]
lib.bloodplugs_dev_write.restype = I32
lib.bloodplugs_dev_read.argtypes = [P, SZ, U64]
lib.bloodplugs_dev_read.restype = I32
lib.bloodplugs_dev_gemm_w4a16.argtypes = [U64] * 10
lib.bloodplugs_dev_gemm_w4a16.restype = I32
lib.bloodplugs_dev_gemm_w4a16_ex.argtypes = [U64] * 11
lib.bloodplugs_dev_gemm_w4a16_ex.restype = I32
lib.bloodplugs_last_kernel_ms.restype = F64
lib.bloodplugs_sync.restype = I32
lib.bloodplugs_w4a16_select_kernel.argtypes = [U64] * 5
lib.bloodplugs_w4a16_select_kernel.restype = I32
W4_PATH_GEMM = 12
W4_PATH_GEMV = 13


def make_case(n, k, mode, rng):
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
    return w16, wpack, scales, zeros


def check_close(c, ref, label):
    err = np.abs(c.astype(np.float64) - ref)
    max_ref = float(np.max(np.abs(ref)))
    max_err = float(np.max(err))
    tol = max(1e-5 * (1.0 + max_ref), 5e-5 * max_ref)
    rms = float(np.sqrt(np.mean(err ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-30))
    ok = bool(np.all(err <= tol)) and rms <= 2e-4
    print(f"  {label}: {'PASS' if ok else 'FAIL'} max_err={max_err:.3e} rms={rms:.2e}")
    return ok


def call_host(a, wpack, scales, zeros, c, m, n, k, flags, group_m=None):
    args = [a.ctypes.data, a.size, wpack.ctypes.data, wpack.size,
            scales.ctypes.data, scales.size, zeros.ctypes.data, zeros.size,
            c.ctypes.data, c.size, m, n, k, 32, flags]
    if group_m is None:
        return lib.bloodplugs_gemm_w4a16(*args)
    return lib.bloodplugs_gemm_w4a16_ex(*args, group_m)


def host_tests(rng):
    print("== host API ==")
    ok_all = True
    cases = [
        # m, n, k, mode, meta_row, group_m
        (1, 65, 96, 1, True, None),
        (4, 33, 128, 0, True, None),
        (2, 64, 64, 2, True, None),
        (4, 32, 64, 1, False, 2),      # transposed metadata, M=4 still GEMV
        (8, 32, 64, 1, False, 2),      # M=8 -> GEMM (transposed metadata)
        (16, 65, 96, 1, False, None),
        (33, 130, 32, 0, False, 2),
        (16, 65, 96, 2, False, None),
    ]
    for (m, n, k, mode, meta_row, gm) in cases:
        a = rng.normal(0.0, 1.0, size=(m, k)).astype(np.float16)
        w16, wpack, sc, zr = make_case(n, k, mode, rng)
        meta = (sc, zr) if meta_row else (R.transposed_meta(sc), R.transposed_meta(zr))
        flags = mode | (4 if meta_row else 0)
        c = np.zeros((m, n), dtype=np.float32)
        rc = call_host(a, wpack, meta[0], meta[1], c, m, n, k, flags, gm)
        if rc != 0:
            print(f"  {m}x{n}x{k} mode={mode} meta_row={meta_row}: FAIL rc={rc}")
            ok_all = False
            continue
        ref = a.astype(np.float64) @ w16.astype(np.float64).T
        tag = f"{m}x{n}x{k} mode={mode} {'gemv' if meta_row else 'gemm'}"
        ok_all &= check_close(c, ref, tag)
        # M>=5 must reject row-major metadata rather than run slower GEMV.
        if m >= 5 and meta_row:
            ok_all &= False
    # Explicit M=8 boundary: row-major metadata rejected; transposed -> GEMM.
    a8 = rng.normal(0.0, 1.0, size=(8, 32)).astype(np.float16)
    _w16, w8, sc8, zr8 = make_case(4, 32, 1, rng)
    c8 = np.zeros((8, 4), dtype=np.float32)
    rc_rej = call_host(a8, w8, sc8, zr8, c8, 8, 4, 32, 5)
    print(f"  host M=8 row-major rejected: {rc_rej == -1} (rc={rc_rej})")
    ok_all &= (rc_rej == -1)
    return ok_all


def validation_tests(rng):
    print("== validation / feature flag ==")
    ok = True
    sel = lib.bloodplugs_w4a16_select_kernel
    # (m, n, k, group, flags, expected path) — measured dispatch boundary.
    checks = [
        (1, 4096, 4096, 32, 5, W4_PATH_GEMV),
        (2, 4096, 4096, 32, 5, W4_PATH_GEMV),
        (4, 4096, 4096, 32, 5, W4_PATH_GEMV),
        (4, 4096, 4096, 32, 1, W4_PATH_GEMV),   # transposed layout, M=4 -> GEMV
        (5, 4096, 4096, 32, 1, W4_PATH_GEMM),
        (8, 4096, 4096, 32, 1, W4_PATH_GEMM),   # measured M=8 boundary -> GEMM
        (8, 4096, 4096, 32, 5, -1),             # row-major M=8 rejected
        (16, 4096, 4096, 32, 1, W4_PATH_GEMM),
        (64, 4096, 4096, 32, 1, W4_PATH_GEMM),
        (4, 4096, 11008, 32, 5, -1),            # GEMV LDS >64 KiB, row-major cannot GEMM
        (4, 4096, 11008, 32, 1, W4_PATH_GEMM),
        (1, 4096, 11008, 32, 5, W4_PATH_GEMV),
    ]
    for (m, n, k, gs, fl, exp) in checks:
        got = sel(m, n, k, gs, fl)
        good = got == exp
        print(f"  select M={m} K={k} flags={fl}: {got} {'OK' if good else 'FAIL(expected %d)' % exp}")
        ok &= good
    a = rng.normal(0.0, 1.0, size=(1, 32)).astype(np.float16)
    w16, wpack, sc, zr = make_case(4, 32, 1, rng)
    c = np.zeros((1, 4), dtype=np.float32)
    # Disabled by default (force off regardless of prior state).
    lib.bloodplugs_set_w4a16_enabled(0)
    rc = call_host(a, wpack, sc, zr, c, 1, 4, 32, 1)
    print("  disabled returns ERR_ARGS:", rc == -1)
    ok &= (rc == -1)
    lib.bloodplugs_set_w4a16_enabled(1)
    # bad group size / k / flags / GEMV M limit
    a9 = rng.normal(0.0, 1.0, size=(9, 32)).astype(np.float16)
    c9 = np.zeros((9, 4), dtype=np.float32)
    rc_m = call_host(a9, wpack, sc, zr, c9, 9, 4, 32, 5)
    rc_g = lib.bloodplugs_gemm_w4a16(a.ctypes.data, a.size, wpack.ctypes.data,
        wpack.size, sc.ctypes.data, sc.size, zr.ctypes.data, zr.size,
        c.ctypes.data, c.size, 1, 4, 32, 16, 1)
    rc_k = lib.bloodplugs_gemm_w4a16(a.ctypes.data, a.size, wpack.ctypes.data,
        wpack.size, sc.ctypes.data, sc.size, zr.ctypes.data, zr.size,
        c.ctypes.data, c.size, 1, 4, 48, 32, 1)
    rc_f = lib.bloodplugs_gemm_w4a16(a.ctypes.data, a.size, wpack.ctypes.data,
        wpack.size, sc.ctypes.data, sc.size, zr.ctypes.data, zr.size,
        c.ctypes.data, c.size, 1, 4, 32, 32, 8)
    for name, rc in (("group16", rc_g), ("k48", rc_k), ("flags8", rc_f),
                     ("gemv_m9", rc_m)):
        good = rc == -1
        print(f"  reject {name}: {good} (rc={rc})")
        ok &= good
    return ok


def dev_alloc_copy(arr):
    p = lib.bloodplugs_dev_alloc(arr.nbytes)
    assert p != 0
    assert lib.bloodplugs_dev_write(p, arr.ctypes.data_as(P), arr.nbytes) == 0
    return p


def device_tests(rng):
    print("== device API ==")
    ok_all = True
    for (m, n, k, mode, meta_row) in [(1, 65, 96, 1, True),
                                      (8, 65, 96, 1, False),
                                      (16, 65, 96, 0, False)]:
        a = rng.normal(0.0, 1.0, size=(m, k)).astype(np.float16)
        w16, wpack, sc, zr = make_case(n, k, mode, rng)
        if not meta_row:
            sc, zr = R.transposed_meta(sc), R.transposed_meta(zr)
        flags = mode | (4 if meta_row else 0)
        c = np.zeros((m, n), dtype=np.float32)
        da = dev_alloc_copy(a); dw = dev_alloc_copy(wpack)
        dsc = dev_alloc_copy(sc); dz = dev_alloc_copy(zr); dc = dev_alloc_copy(c)
        rc = lib.bloodplugs_dev_gemm_w4a16_ex(da, dw, dsc, dz, dc, m, n, k, 32, flags, 2)
        assert rc == 0, rc
        assert lib.bloodplugs_sync() == 0
        assert lib.bloodplugs_dev_read(c.ctypes.data_as(P), c.nbytes, dc) == 0
        ref = a.astype(np.float64) @ w16.astype(np.float64).T
        tag = f"dev {m}x{n}x{k} mode={mode} {'gemv' if meta_row else 'gemm'}"
        ok_all &= check_close(c, ref, tag)
        assert lib.bloodplugs_last_kernel_ms() > 0.0
        # misaligned pointer rejected before launch
        rc_al = lib.bloodplugs_dev_gemm_w4a16(da + 1, dw, dsc, dz, dc, m, n, k, 32, flags)
        print(f"  {tag} misaligned rejected: {rc_al == -1}")
        ok_all &= (rc_al == -1)
        for p in (da, dw, dsc, dz, dc):
            assert lib.bloodplugs_dev_free(p) == 0
    # Device API M=8 row-major must be rejected too.
    a8 = rng.normal(0.0, 1.0, size=(8, 32)).astype(np.float16)
    _w16, w8, sc8, zr8 = make_case(4, 32, 1, rng)
    c8 = np.zeros((8, 4), dtype=np.float32)
    ptrs = [dev_alloc_copy(x) for x in (a8, w8, sc8, zr8, c8)]
    rc = lib.bloodplugs_dev_gemm_w4a16(*ptrs, 8, 4, 32, 32, 5)
    print(f"  dev M=8 row-major rejected: {rc == -1} (rc={rc})")
    ok_all &= (rc == -1)
    for p in ptrs:
        assert lib.bloodplugs_dev_free(p) == 0
    return ok_all


def main():
    assert lib.bloodplugs_init() == 0
    rng = np.random.default_rng(404)
    ok = validation_tests(rng)
    ok &= host_tests(rng)
    ok &= device_tests(rng)
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
