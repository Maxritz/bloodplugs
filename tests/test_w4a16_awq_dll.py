"""Plugin-level tests for the experimental W4A16+AWQ C ABI and module.

Validates opt-in flag, query selector, host/device APIs, inv_scale length and
alignment checks, all three quantisation modes, both metadata layouts and
fused activation scaling exactness vs FP64 reference. Also verifies the
existing production W4A16 selector/APIs are unchanged and remain the fallback.

Run: python tests\\test_w4a16_awq_dll.py
"""
import ctypes
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w4a16_ref as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
lib = ctypes.CDLL(os.path.join(ROOT, "build", "bloodplugs.dll"))
P, SZ, U64, I32, F64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_int32, ctypes.c_double
for name, args, res in [
    ("bloodplugs_init", [], I32),
    ("bloodplugs_set_w4a16_enabled", [U64], U64),
    ("bloodplugs_set_w4a16_awq_enabled", [U64], U64),
    ("bloodplugs_w4a16_select_kernel", [U64] * 5, I32),
    ("bloodplugs_w4a16_awq_select_kernel", [U64] * 5, I32),
    ("bloodplugs_gemm_w4a16", [P, SZ, P, SZ, P, SZ, P, SZ, P, SZ, U64, U64, U64, U64, U64], I32),
    ("bloodplugs_gemm_w4a16_awq", [P, SZ, P, SZ, P, SZ, P, SZ, P, SZ, P, SZ, U64, U64, U64, U64, U64], I32),
    ("bloodplugs_gemm_w4a16_awq_ex", [P, SZ, P, SZ, P, SZ, P, SZ, P, SZ, P, SZ, U64, U64, U64, U64, U64, U64], I32),
    ("bloodplugs_dev_alloc", [U64], U64),
    ("bloodplugs_dev_free", [U64], I32),
    ("bloodplugs_dev_write", [U64, P, SZ], I32),
    ("bloodplugs_dev_read", [P, SZ, U64], I32),
    ("bloodplugs_dev_gemm_w4a16", [U64] * 10, I32),
    ("bloodplugs_dev_gemm_w4a16_awq", [U64] * 11, I32),
    ("bloodplugs_dev_gemm_w4a16_awq_ex", [U64] * 12, I32),
    ("bloodplugs_sync", [], I32),
]:
    fn = getattr(lib, name)
    fn.argtypes = args
    fn.restype = res

W4_PATH_GEMM, W4_PATH_GEMV = 12, 13
AWQ_PATH_GEMM, AWQ_PATH_GEMV = 14, 15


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


def call_host_awq(a, wpack, sc, zr, inv, c, m, n, k, flags, group_m=None, inv_len=None):
    ilen = inv.size if inv_len is None else inv_len
    args = [a.ctypes.data, a.size, wpack.ctypes.data, wpack.size,
            sc.ctypes.data, sc.size, zr.ctypes.data, zr.size,
            inv.ctypes.data, ilen, c.ctypes.data, c.size, m, n, k, 32, flags]
    if group_m is None:
        return lib.bloodplugs_gemm_w4a16_awq(*args)
    return lib.bloodplugs_gemm_w4a16_awq_ex(*args, group_m)


def main():
    ok = True
    rng = np.random.default_rng(123)
    assert int(lib.bloodplugs_init()) == 0
    print("== flag / selector / fallback ==")
    awq_disabled_rc = call_host_awq(
        np.zeros((1, 32), dtype=np.float16), np.zeros((4, 16), dtype=np.uint8),
        np.ones((1, 4), dtype=np.float16), np.ones((1, 4), dtype=np.float16),
        np.ones(32, dtype=np.float16), np.zeros((1, 4), dtype=np.float32), 1, 4, 32, 0)
    was = int(lib.bloodplugs_set_w4a16_awq_enabled(1))
    old = int(lib.bloodplugs_set_w4a16_enabled(1))
    ok &= (awq_disabled_rc == -1 and was == 0 and old == 0)
    print(f"  default disabled (AWQ rc={awq_disabled_rc}), old flag default={old}: {awq_disabled_rc == -1 and was == 0 and old == 0}")
    # Production selector unchanged; AWQ selector maps same policy to 14/15.
    sel_cases = [(1, 64, 4096, 32, 5, W4_PATH_GEMV, AWQ_PATH_GEMV),
                 (4, 64, 4096, 32, 1, W4_PATH_GEMV, AWQ_PATH_GEMV),
                 (8, 64, 4096, 32, 1, W4_PATH_GEMM, AWQ_PATH_GEMM),
                 (8, 64, 4096, 32, 5, -1, -1),
                 (16, 64, 4096, 32, 1, W4_PATH_GEMM, AWQ_PATH_GEMM)]
    for m, n, k, g, fl, exp_old, exp_awq in sel_cases:
        a_old = int(lib.bloodplugs_w4a16_select_kernel(m, n, k, g, fl))
        a_awq = int(lib.bloodplugs_w4a16_awq_select_kernel(m, n, k, g, fl))
        good = a_old == exp_old and a_awq == exp_awq
        ok &= good
        print(f"  select m={m} n={n} k={k} flags={fl}: old={a_old}(exp {exp_old}) awq={a_awq}(exp {exp_awq}) {'OK' if good else 'FAIL'}")
    print("== host API ==")
    cases = [(1, 65, 96, 1, True, None), (4, 33, 128, 0, True, None),
             (2, 64, 64, 2, True, None), (4, 32, 64, 1, False, 2),
             (8, 32, 64, 1, False, 2), (16, 65, 96, 1, False, None),
             (33, 130, 32, 0, False, 2), (16, 65, 96, 2, False, None)]
    for m, n, k, mode, meta_row, gm in cases:
        a = rng.normal(0.0, 1.0, size=(m, k)).astype(np.float16)
        inv = rng.uniform(0.5, 1.5, size=(k,)).astype(np.float16)
        w16, wpack, sc, zr = make_case(n, k, mode, rng)
        meta = (sc, zr) if meta_row else (R.transposed_meta(sc), R.transposed_meta(zr))
        flags = mode | (4 if meta_row else 0)
        c = np.zeros((m, n), dtype=np.float32)
        rc = call_host_awq(a, wpack, meta[0], meta[1], inv, c, m, n, k, flags, gm)
        a_scaled = (a * inv[None, :]).astype(np.float16)
        ref = a_scaled.astype(np.float64) @ w16.astype(np.float64).T
        tag = f"{m}x{n}x{k} mode={mode} {'gemv' if meta_row else 'gemm'} AWQ"
        if rc != 0:
            print(f"  {tag}: FAIL rc={rc}")
            ok = False
        else:
            ok &= check_close(c, ref, tag)
    # validation negatives
    a = rng.normal(0, 1, (8, 64)).astype(np.float16)
    inv = np.ones(64, dtype=np.float16)
    w16, wpack, sc, zr = make_case(4, 64, 1, rng)
    c = np.zeros((8, 4), dtype=np.float32)
    rc_len = call_host_awq(a, wpack, sc, zr, inv, c, 8, 4, 64, 1, inv_len=32)
    rc_row8 = call_host_awq(a, wpack, sc, zr, inv, c, 8, 4, 64, 5)
    ok &= (rc_len == -2 and rc_row8 == -1)
    print(f"  reject wrong inv_scale length (rc={rc_len}), M=8 row-major (rc={rc_row8}): {rc_len == -2 and rc_row8 == -1}")
    print("== device API ==")
    for (m, n, k, mode, meta_row, gm) in [(1, 65, 96, 1, True, None), (8, 32, 64, 1, False, 2),
                                          (16, 65, 96, 0, False, None), (2, 64, 64, 2, True, None)]:
        a = rng.normal(0.0, 1.0, size=(m, k)).astype(np.float16)
        inv = rng.uniform(0.5, 1.5, size=(k,)).astype(np.float16)
        w16, wpack, sc, zr = make_case(n, k, mode, rng)
        meta = (sc, zr) if meta_row else (R.transposed_meta(sc), R.transposed_meta(zr))
        flags = mode | (4 if meta_row else 0)
        c = np.zeros((m, n), dtype=np.float32)
        ptrs = []
        for arr in (a, wpack, meta[0], meta[1], inv, c):
            p = int(lib.bloodplugs_dev_alloc(arr.nbytes))
            assert p != 0
            assert int(lib.bloodplugs_dev_write(p, arr.ctypes.data_as(P), arr.nbytes)) == 0
            ptrs.append(p)
        da, dw, dsc, dz, ds, dc = ptrs
        args = [da, dw, dsc, dz, ds, dc, m, n, k, 32, flags]
        rc = int(lib.bloodplugs_dev_gemm_w4a16_awq_ex(*args, 0 if gm is None else gm))
        assert int(lib.bloodplugs_sync()) == 0
        if rc == 0:
            assert int(lib.bloodplugs_dev_read(c.ctypes.data_as(P), c.nbytes, dc)) == 0
        for p in ptrs:
            lib.bloodplugs_dev_free(p)
        a_scaled = (a * inv[None, :]).astype(np.float16)
        ref = a_scaled.astype(np.float64) @ w16.astype(np.float64).T
        tag = f"dev {m}x{n}x{k} mode={mode} {'gemv' if meta_row else 'gemm'} AWQ"
        if rc != 0:
            print(f"  {tag}: FAIL rc={rc}"); ok = False
        else:
            ok &= check_close(c, ref, tag)
    # misaligned inv_scale pointer rejected
    pa = int(lib.bloodplugs_dev_alloc(a.nbytes)); pds = int(lib.bloodplugs_dev_alloc(inv.nbytes + 16))
    pw = int(lib.bloodplugs_dev_alloc(wpack.nbytes)); ps = int(lib.bloodplugs_dev_alloc(sc.nbytes))
    pz = int(lib.bloodplugs_dev_alloc(zr.nbytes)); pc = int(lib.bloodplugs_dev_alloc(c.nbytes))
    rc_align = int(lib.bloodplugs_dev_gemm_w4a16_awq_ex(pa, pw, ps, pz, pds + 2, pc, 8, 4, 64, 32, 1, 0))
    for p in (pa, pds, pw, ps, pz, pc):
        lib.bloodplugs_dev_free(p)
    ok &= (rc_align == -1)
    print(f"  reject misaligned inv_scale device pointer: {rc_align == -1}")
    # Existing W4A16 API still works after AWQ module load (fallback unchanged)
    a2 = rng.normal(0, 1, (4, 64)).astype(np.float16)
    w16, wpack, sc, zr = make_case(4, 64, 0, rng)
    sct, zrt = R.transposed_meta(sc), R.transposed_meta(zr)
    c2 = np.zeros((4, 4), dtype=np.float32)
    rc_old = int(lib.bloodplugs_gemm_w4a16(a2.ctypes.data, a2.size, wpack.ctypes.data, wpack.size,
                                           sct.ctypes.data, sct.size, zrt.ctypes.data, zrt.size,
                                           c2.ctypes.data, c2.size, 4, 4, 64, 32, 0))
    ref_old = a2.astype(np.float64) @ w16.astype(np.float64).T
    ok &= (rc_old == 0 and check_close(c2, ref_old, "existing W4A16 host API fallback after AWQ enabled"))
    print(f"RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
