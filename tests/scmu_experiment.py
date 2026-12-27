"""SCMU (Software Cooperative Matrix Unit) API validation + first experiment.

1. Exercises bloodplugs_matrix_unit_* across I4/I8/I16/F16 modes against numpy.
2. First experiment: INT4 cooperative SDOT8 engine, same 64x64 tile:
     baseline  : 4 accumulator groups per lane (4x8 = 32 acc, 4 waves/block, 128 threads)
     coop1     : 1 accumulator group per lane  (1x8 =  8 acc, 16 waves/block, 512 threads)
   Measures effective INT4 TOPS, kernel latency, static SDOT8/LDS instruction mix,
   VGPR/LDS usage and occupancy on gfx1031 (RX 6700 XT, 40 CUs, 2424 MHz).
"""
import ctypes
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DLL = os.path.join(ROOT, "build", "bloodplugs.dll")
ASM = os.path.join(ROOT, "build", "gemm_gfx1031.s")

lib = ctypes.CDLL(DLL)
P, SZ, U64, I32, F64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_int32, ctypes.c_double

class MatrixUnit(ctypes.Structure):
    _fields_ = [("mode", ctypes.c_uint32), ("flags", ctypes.c_uint32),
                ("m", U64), ("n", U64), ("k", U64),
                ("a_ptr", U64), ("b_ptr", U64), ("c_ptr", U64), ("group_m", U64)]

lib.bloodplugs_init.restype = I32
lib.bloodplugs_last_error.argtypes = [P, SZ]; lib.bloodplugs_last_error.restype = U64
lib.bloodplugs_last_kernel_ms.restype = F64
lib.bloodplugs_sync.restype = I32
lib.bloodplugs_dev_alloc.argtypes = [U64]; lib.bloodplugs_dev_alloc.restype = U64
lib.bloodplugs_dev_free.argtypes = [U64]; lib.bloodplugs_dev_free.restype = I32
lib.bloodplugs_dev_write.argtypes = [U64, P, SZ]; lib.bloodplugs_dev_write.restype = I32
lib.bloodplugs_dev_read.argtypes = [P, SZ, U64]; lib.bloodplugs_dev_read.restype = I32
lib.bloodplugs_dev_gemm_i4.argtypes = [U64, U64, U64, U64, U64, U64]; lib.bloodplugs_dev_gemm_i4.restype = I32
lib.bloodplugs_dev_gemm_i4_coop1.argtypes = [U64, U64, U64, U64, U64, U64]; lib.bloodplugs_dev_gemm_i4_coop1.restype = I32
for fn in ("init", "load_a", "load_b", "multiply_accumulate", "commit", "destroy"):
    pass
lib.bloodplugs_matrix_unit_init.argtypes = [ctypes.POINTER(MatrixUnit), ctypes.c_uint32, U64, U64, U64]
lib.bloodplugs_matrix_unit_init.restype = I32
lib.bloodplugs_matrix_unit_load_a.argtypes = [ctypes.POINTER(MatrixUnit), P, SZ]
lib.bloodplugs_matrix_unit_load_a.restype = I32
lib.bloodplugs_matrix_unit_load_b.argtypes = [ctypes.POINTER(MatrixUnit), P, SZ]
lib.bloodplugs_matrix_unit_load_b.restype = I32
lib.bloodplugs_matrix_unit_multiply_accumulate.argtypes = [ctypes.POINTER(MatrixUnit)]
lib.bloodplugs_matrix_unit_multiply_accumulate.restype = I32
lib.bloodplugs_matrix_unit_commit.argtypes = [ctypes.POINTER(MatrixUnit), P, SZ]
lib.bloodplugs_matrix_unit_commit.restype = I32
lib.bloodplugs_matrix_unit_destroy.argtypes = [ctypes.POINTER(MatrixUnit)]
lib.bloodplugs_matrix_unit_destroy.restype = I32
lib.bloodplugs_matrix_unit_set_swizzle.argtypes = [ctypes.POINTER(MatrixUnit), U64]
lib.bloodplugs_matrix_unit_set_swizzle.restype = None

MODE_I4, MODE_I8, MODE_I16, MODE_F16 = 0, 1, 2, 3
PEAK_I4 = 80 * 32 * 16 * 2.424e9  # 99.3 TOPS


def err():
    b = ctypes.create_string_buffer(512)
    lib.bloodplugs_last_error(b, 512)
    return b.value.decode(errors="replace")


def pack_i4(x):
    u = (x.astype(np.int16) & 0xF).astype(np.uint8)
    return np.ascontiguousarray(u[:, 0::2] | (u[:, 1::2] << 4))


def scmu_case(mode, m, n, k):
    rng = np.random.default_rng(11)
    if mode == MODE_I4:
        ar = rng.integers(-8, 8, size=(m, k), dtype=np.int16)
        br = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
        a, b = pack_i4(ar), pack_i4(br)
        ref = ar.astype(np.int64) @ br.astype(np.int64).T
        out_dtype = np.int32
    elif mode == MODE_I8:
        a = rng.integers(-128, 128, size=(m, k), dtype=np.int8)
        b = rng.integers(-128, 128, size=(n, k), dtype=np.int8)
        ref = a.astype(np.int64) @ b.astype(np.int64).T
        out_dtype = np.int32
    elif mode == MODE_I16:
        a = rng.integers(-200, 200, size=(m, k), dtype=np.int16)
        b = rng.integers(-200, 200, size=(n, k), dtype=np.int16)
        ref = a.astype(np.int64) @ b.astype(np.int64).T
        out_dtype = np.int32
    else:
        a = (rng.standard_normal((m, k)) * 0.5).astype(np.float16)
        b = (rng.standard_normal((n, k)) * 0.5).astype(np.float16)
        ref = a.astype(np.float32) @ b.astype(np.float32).T
        out_dtype = np.float32

    u = MatrixUnit()
    rc = lib.bloodplugs_matrix_unit_init(ctypes.byref(u), mode, m, n, k)
    assert rc == 0, f"init rc={rc} {err()}"
    assert (u.mode, u.m, u.n, u.k) == (mode, m, n, k) and u.a_ptr and u.b_ptr and u.c_ptr
    rc = lib.bloodplugs_matrix_unit_load_a(ctypes.byref(u), a.ctypes.data, a.nbytes)
    assert rc == 0, f"load_a rc={rc} {err()}"
    rc = lib.bloodplugs_matrix_unit_load_b(ctypes.byref(u), b.ctypes.data, b.nbytes)
    assert rc == 0, f"load_b rc={rc} {err()}"
    rc = lib.bloodplugs_matrix_unit_multiply_accumulate(ctypes.byref(u))
    assert rc == 0, f"mulacc rc={rc} {err()}"
    c = np.zeros((m, n), dtype=out_dtype)
    rc = lib.bloodplugs_matrix_unit_commit(ctypes.byref(u), c.ctypes.data, c.nbytes)
    assert rc == 0, f"commit rc={rc} {err()}"
    if mode == MODE_F16:
        rel = float(np.abs(c - ref).max() / (np.abs(ref).max() + 1e-9))
        ok = rel < 2e-2
        detail = f"rel={rel:.3g}"
    else:
        ok = bool((c.astype(np.int64) == ref).all())
        detail = "exact"
    ms = lib.bloodplugs_last_kernel_ms()
    rc = lib.bloodplugs_matrix_unit_destroy(ctypes.byref(u))
    assert rc == 0, f"destroy rc={rc} {err()}"
    assert u.a_ptr == 0 and u.b_ptr == 0 and u.c_ptr == 0
    print(f"  SCMU mode={['I4','I8','I16','F16'][mode]} {m}x{n}x{k}: {'OK' if ok else 'FAIL'} {detail} kernel={ms:.4f} ms")
    return ok


def parse_resources():
    src = open(ASM, encoding="utf-8", errors="replace").read()
    out = {}
    for blk in re.split(r"\n(?=\s*\.amdhsa_kernel\s)", src):
        m = re.match(r"\s*\.amdhsa_kernel\s+(\w+)", blk)
        if not m:
            continue
        name = m.group(1)
        vgpr = int(re.search(r"\.set\s+\.L" + name + r"\.num_vgpr,\s*(\d+)", blk).group(1))
        lds = int(re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", blk).group(1))
        start = src.find(name + ":")
        end = src.find(".size\t" + name)
        region = src[start:end]
        out[name] = dict(vgpr=vgpr, lds=lds,
                         sdot8=len(re.findall(r"v_dot8c?_i32_i4", region)),
                         ds_read=len(re.findall(r"\bds_read\w*", region)))
    return out


def occupancy(vgpr, lds, threads):
    waves_per_block = threads // 32
    by_vgpr = 1024 // vgpr
    by_lds = (131072 // lds) * waves_per_block // 4
    by_threads = (2048 // threads) * waves_per_block // 4
    return min(16, by_vgpr, by_lds, by_threads)


def time_kernel(launch, iters=12):
    best = 1e9
    for _ in range(5):
        launch(); lib.bloodplugs_sync()
    for _ in range(iters):
        launch(); lib.bloodplugs_sync()
        best = min(best, lib.bloodplugs_last_kernel_ms())
    return best


def experiment():
    print("== First experiment: cooperative SDOT8, one vs multiple accumulator groups ==")
    res = parse_resources()
    rows = [("gemm_nt_i4_kernel", 128, 32, 4, "4 groups/lane (4x8 = 32 acc)"),
            ("gemm_nt_i4_coop1_kernel", 512, 8, 16, "1 group/lane (1x8 = 8 acc)")]
    print("static resources (from build/gemm_gfx1031.s):")
    print(f"  {'kernel':28s} {'thr':>4s} {'VGPR':>5s} {'LDS B':>7s} {'waves/blk':>9s} {'occ waves/SIMD':>15s} {'%':>5s} {'SDOT8(static)':>13s} {'ds_read(static)':>15s}  layout")
    for kname, threads, acc, wb, layout in rows:
        r = res[kname]
        occ = occupancy(r["vgpr"], r["lds"], threads)
        print(f"  {kname:28s} {threads:4d} {r['vgpr']:5d} {r['lds']:7d} {wb:9d} {occ:15d} {100*occ/16:5.1f} {r['sdot8']:13d} {r['ds_read']:15d}  {layout}")
    print("  note: baseline reads 3 ds_read_b128 per 32 dots (0.094 LDS instr/dot); coop1 reads 1 ds_read_b32 + 2 ds_read_b128 per 8 dots (0.375, 4x)")

    rng = np.random.default_rng(21)
    shapes = [(512, 512, 512), (1024, 1024, 1024), (2048, 2048, 2048), (3072, 3072, 3072), (4096, 4096, 4096)]
    ok = True
    print(f"  {'shape':>14s} | {'baseline ms':>11s} {'TOPS':>6s} {'%peak':>6s} | {'coop1 ms':>9s} {'TOPS':>6s} {'%peak':>6s} | {'baseline/coop1':>14s}")
    for (m, n, k) in shapes:
        ar = rng.integers(-8, 8, size=(m, k), dtype=np.int16)
        br = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
        a, b = pack_i4(ar), pack_i4(br)
        ref = ar.astype(np.int64) @ br.astype(np.int64).T
        da, db, dc = lib.bloodplugs_dev_alloc(a.nbytes), lib.bloodplugs_dev_alloc(b.nbytes), lib.bloodplugs_dev_alloc(m * n * 4)
        lib.bloodplugs_dev_write(da, a.ctypes.data, a.nbytes)
        lib.bloodplugs_dev_write(db, b.ctypes.data, b.nbytes)
        c = np.zeros((m, n), dtype=np.int32)
        r = {}
        for name, fn in (("base", lib.bloodplugs_dev_gemm_i4), ("coop1", lib.bloodplugs_dev_gemm_i4_coop1)):
            fn(da, db, dc, m, n, k); lib.bloodplugs_sync()
            lib.bloodplugs_dev_read(c.ctypes.data, c.nbytes, dc)
            good = bool((c.astype(np.int64) == ref).all())
            ok &= good
            ms = time_kernel(lambda fn=fn: fn(da, db, dc, m, n, k))
            r[name] = ms
        ops = 2.0 * m * n * k
        bt = r["base"]; ct = r["coop1"]
        print(f"  {f'{m}x{n}x{k}':>14s} | {bt:11.4f} {ops/bt/1e9:6.2f} {100*(ops/bt/1e9)/(PEAK_I4/1e12):5.1f}% | "
              f"{ct:9.4f} {ops/ct/1e9:6.2f} {100*(ops/ct/1e9)/(PEAK_I4/1e12):5.1f}% | {bt/ct:12.2f}x")
        lib.bloodplugs_dev_free(da); lib.bloodplugs_dev_free(db); lib.bloodplugs_dev_free(dc)
    return ok


def main():
    print("init:", lib.bloodplugs_init(), "err:", err())
    assert lib.bloodplugs_init() == 0
    print("== SCMU API (load_a -> load_b -> multiply_accumulate -> commit) ==")
    ok = True
    for mode in (MODE_I4, MODE_I8, MODE_I16, MODE_F16):
        ok &= scmu_case(mode, 130, 70, 64)
        ok &= scmu_case(mode, 256, 256, 256)
    ok &= experiment()
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
