"""Canonical INT4 benchmark through bloodplugs.dll (device-resident API).

5 repeats x 15 launches per shape; each repeat reports the min HIP-event kernel
time, and the canonical value is the median of the 5 repeat minima (plus range).
This is a best-case measurement, not sustained throughput. Any INT4 mismatch
raises AssertionError, so the benchmark doubles as a correctness gate.
Writes docs/i4-canonical-bench-output.txt via the caller.

Run: python tests/i4_canonical_bench.py
"""
import ctypes
import os
import statistics
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
lib = ctypes.CDLL(os.path.join(ROOT, "build", "bloodplugs.dll"))
P = ctypes.c_void_p; SZ = ctypes.c_size_t; U64 = ctypes.c_uint64
I32 = ctypes.c_int32; F64 = ctypes.c_double
lib.bloodplugs_init.restype = I32
lib.bloodplugs_dev_alloc.argtypes = [SZ]; lib.bloodplugs_dev_alloc.restype = U64
lib.bloodplugs_dev_free.argtypes = [U64]; lib.bloodplugs_dev_free.restype = I32
lib.bloodplugs_dev_write.argtypes = [U64, P, SZ]; lib.bloodplugs_dev_write.restype = I32
lib.bloodplugs_dev_read.argtypes = [P, SZ, U64]; lib.bloodplugs_dev_read.restype = I32
lib.bloodplugs_dev_gemm_i4.argtypes = [U64, U64, U64, U64, U64, U64]; lib.bloodplugs_dev_gemm_i4.restype = I32
lib.bloodplugs_sync.restype = I32
lib.bloodplugs_last_kernel_ms.restype = F64
PEAK = 80 * 32 * 16 * 2.424e9


def pack_i4(x):
    u = (x.astype(np.int16) & 0xF).astype(np.uint8)
    return np.ascontiguousarray(u[:, 0::2] | (u[:, 1::2] << 4))


def main():
    assert lib.bloodplugs_init() == 0
    rng = np.random.default_rng(2026)
    shapes = [(1024, 1024, 1024), (2048, 2048, 2048), (3072, 3072, 3072),
              (4096, 4096, 4096), (128, 4096, 4096)]
    print("canonical INT4 benchmark (bloodplugs.dll dev API, 5 repeats x 15 launches)")
    print(f"  {'shape':>18s}  {'median min ms':>13s}  {'TOPS':>7s}  {'%peak':>6s}  {'range ms':>17s}  {'exact':>5s}")
    for (m, n, k) in shapes:
        ar = rng.integers(-8, 8, size=(m, k), dtype=np.int16)
        br = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
        a, b = pack_i4(ar), pack_i4(br)
        c = np.zeros((m, n), dtype=np.int32)
        da = lib.bloodplugs_dev_alloc(a.nbytes)
        db = lib.bloodplugs_dev_alloc(b.nbytes)
        dc = lib.bloodplugs_dev_alloc(c.nbytes)
        assert da and db and dc
        assert lib.bloodplugs_dev_write(da, a.ctypes.data, a.nbytes) == 0
        assert lib.bloodplugs_dev_write(db, b.ctypes.data, b.nbytes) == 0
        rc = lib.bloodplugs_dev_gemm_i4(da, db, dc, m, n, k)
        assert rc == 0, rc
        lib.bloodplugs_sync()
        lib.bloodplugs_dev_read(c.ctypes.data, c.nbytes, dc)
        ref = ar.astype(np.int64) @ br.astype(np.int64).T
        exact = bool((c.astype(np.int64) == ref).all())
        if not exact:
            raise AssertionError(f"INT4 mismatch: {m}x{n}x{k}")
        for _ in range(5):
            assert lib.bloodplugs_dev_gemm_i4(da, db, dc, m, n, k) == 0
            lib.bloodplugs_sync()
        repeat_mins = []
        for _rep in range(5):
            best = 1e9
            for _ in range(15):
                rc = lib.bloodplugs_dev_gemm_i4(da, db, dc, m, n, k)
                assert rc == 0, rc
                lib.bloodplugs_sync()
                ms = lib.bloodplugs_last_kernel_ms()
                if ms < best:
                    best = ms
            repeat_mins.append(best)
        med = statistics.median(repeat_mins)
        tops = 2.0 * m * n * k / med / 1e9
        print(f"  {f'{m}x{n}x{k}':>18s}  {med:13.4f}  {tops:7.2f}  {100*tops/(PEAK/1e12):5.1f}%  "
              f"{min(repeat_mins):7.4f}-{max(repeat_mins):7.4f}  {'yes' if exact else 'NO':>5s}")
        lib.bloodplugs_dev_free(da); lib.bloodplugs_dev_free(db); lib.bloodplugs_dev_free(dc)


if __name__ == "__main__":
    main()
