"""Standalone HIP-kernel harness used while developing the gfx1031 GEMM kernels.

Loads build/gemm_gfx1031.hsaco through amdhip64_7.dll and checks correctness +
throughput of gemm_nt_f16_kernel (C = A @ B^T, fp16 in, fp32 out) and
gemm_nt_i8_kernel (C = A @ B^T, int8 in, int32 out) against numpy.
"""
import ctypes
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HSACO = os.path.join(ROOT, "build", "gemm_gfx1031.hsaco")

hip = ctypes.WinDLL(r"C:\Rocm10\bin\amdhip64_7.dll")


def ck(name, rc):
    if rc != 0:
        s = ctypes.c_char_p()
        hip.hipGetErrorString.argtypes = [ctypes.c_int]
        hip.hipGetErrorString.restype = ctypes.c_char_p
        raise RuntimeError(f"{name} failed rc={rc}: {hip.hipGetErrorString(rc)}")
    return rc


hip.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
hip.hipMalloc.restype = ctypes.c_int
hip.hipFree.argtypes = [ctypes.c_void_p]
hip.hipFree.restype = ctypes.c_int
hip.hipMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
hip.hipMemcpy.restype = ctypes.c_int
hip.hipModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
hip.hipModuleLoadData.restype = ctypes.c_int
hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
hip.hipModuleGetFunction.restype = ctypes.c_int
hip.hipModuleLaunchKernel.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                      ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                      ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
hip.hipModuleLaunchKernel.restype = ctypes.c_int
hip.hipDeviceSynchronize.restype = ctypes.c_int
hip.hipEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
hip.hipEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
hip.hipEventSynchronize.argtypes = [ctypes.c_void_p]
hip.hipEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]


class Gpu:
    def __init__(self):
        ck("hipInit", hip.hipInit(0))
        n = ctypes.c_int(0)
        ck("hipGetDeviceCount", hip.hipGetDeviceCount(ctypes.byref(n)))
        self.count = n.value
        ck("hipSetDevice", hip.hipSetDevice(0))
        self.blob = open(HSACO, "rb").read()
        self.buf = ctypes.create_string_buffer(self.blob, len(self.blob))
        self.mod = ctypes.c_void_p()
        ck("hipModuleLoadData", hip.hipModuleLoadData(ctypes.byref(self.mod), ctypes.cast(self.buf, ctypes.c_void_p)))
        self.fns = {}

    def fn(self, name):
        if name not in self.fns:
            f = ctypes.c_void_p()
            ck("hipModuleGetFunction " + name, hip.hipModuleGetFunction(ctypes.byref(f), self.mod, name.encode()))
            self.fns[name] = f
        return self.fns[name]

    def alloc(self, nbytes):
        p = ctypes.c_void_p()
        ck("hipMalloc", hip.hipMalloc(ctypes.byref(p), nbytes))
        return p

    def free(self, p):
        ck("hipFree", hip.hipFree(p))

    def h2d(self, dst, arr):
        arr = np.ascontiguousarray(arr)
        ck("hipMemcpy H2D", hip.hipMemcpy(dst, arr.ctypes.data_as(ctypes.c_void_p), arr.nbytes, 1))

    def d2h(self, dst_np, src):
        ck("hipMemcpy D2H", hip.hipMemcpy(dst_np.ctypes.data_as(ctypes.c_void_p), src, dst_np.nbytes, 2))

    def launch(self, name, gx, gy, gz, bx, by, bz, shared, args):
        # args: list of (kind, value) where kind 'ptr' or 'u64'
        holders = []
        for kind, val in args:
            if kind == "ptr":
                holders.append(ctypes.c_void_p(val))
            else:
                holders.append(ctypes.c_uint64(val))
        arr = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders])
        ck("launch", hip.hipModuleLaunchKernel(self.fn(name), gx, gy, gz, bx, by, bz, shared, None,
                                               ctypes.cast(arr, ctypes.c_void_p), None))

    def time_ms(self, fn, warmup=5, iters=20):
        ev0 = ctypes.c_void_p(); ev1 = ctypes.c_void_p()
        hip.hipEventCreate(ctypes.byref(ev0)); hip.hipEventCreate(ctypes.byref(ev1))
        for _ in range(warmup):
            fn()
        ck("sync", hip.hipDeviceSynchronize())
        best = 1e9
        for _ in range(iters):
            hip.hipEventRecord(ev0, None)
            fn()
            hip.hipEventRecord(ev1, None)
            hip.hipEventSynchronize(ev1)
            ms = ctypes.c_float(0.0)
            hip.hipEventElapsedTime(ctypes.byref(ms), ev0, ev1)
            best = min(best, ms.value)
        return best


def gemm_f16(gpu, M, N, K, group_m=8, iters=20, check=True):
    rng = np.random.default_rng(0)
    A = (rng.standard_normal((M, K)) * 0.5).astype(np.float16)
    B = (rng.standard_normal((N, K)) * 0.5).astype(np.float16)
    C = np.zeros((M, N), dtype=np.float32)
    da = gpu.alloc(A.nbytes); db = gpu.alloc(B.nbytes); dc = gpu.alloc(C.nbytes)
    gpu.h2d(da, A); gpu.h2d(db, B); gpu.h2d(dc, C)

    def run():
        gpu.launch("gemm_nt_f16_kernel", (N + 63) // 64, (M + 63) // 64, 1, 128, 1, 1, 0,
                   [("ptr", da.value), ("ptr", db.value), ("ptr", dc.value),
                    ("u64", M), ("u64", N), ("u64", K), ("u64", group_m)])

    ok = True
    rel = 0.0
    if check:
        run(); ck("sync", hip.hipDeviceSynchronize()); gpu.d2h(C, dc)
        ref = (A.astype(np.float32) @ B.astype(np.float32).T)
        err = np.abs(C - ref)
        rel = err.max() / (np.abs(ref).max() + 1e-9)
        ok = rel < 2e-2
    ms = gpu.time_ms(run, warmup=5, iters=iters)
    flops = 2.0 * M * N * K
    if check:
        print(f"f16 M={M} N={N} K={K} gm={group_m}: {'OK' if ok else 'FAIL'} rel={rel:.4g} "
              f"min_ms={ms:.4f} TFLOPS={flops/ms/1e9:.2f} blocks={(M+63)//64*((N+63)//64)}")
    gpu.free(da); gpu.free(db); gpu.free(dc)
    return ok, ms


def gemm_i8(gpu, M, N, K, group_m=8, iters=20):
    rng = np.random.default_rng(1)
    A = rng.integers(-128, 128, size=(M, K), dtype=np.int8)
    B = rng.integers(-128, 128, size=(N, K), dtype=np.int8)
    C = np.zeros((M, N), dtype=np.int32)
    da = gpu.alloc(A.nbytes); db = gpu.alloc(B.nbytes); dc = gpu.alloc(C.nbytes)
    gpu.h2d(da, A); gpu.h2d(db, B); gpu.h2d(dc, C)

    def run():
        gpu.launch("gemm_nt_i8_kernel", (N + 63) // 64, (M + 63) // 64, 1, 128, 1, 1, 0,
                   [("ptr", da.value), ("ptr", db.value), ("ptr", dc.value),
                    ("u64", M), ("u64", N), ("u64", K), ("u64", group_m)])

    run(); ck("sync", hip.hipDeviceSynchronize()); gpu.d2h(C, dc)
    ref = (A.astype(np.int32) @ B.astype(np.int32).T)
    ok = bool((C == ref).all())
    ms = gpu.time_ms(run, warmup=5, iters=iters)
    ops = 2.0 * M * N * K
    print(f"i8  M={M} N={N} K={K} gm={group_m}: {'OK' if ok else 'FAIL'} exact={ok} "
          f"min_ms={ms:.4f} TOPS={ops/ms/1e9:.2f}")
    gpu.free(da); gpu.free(db); gpu.free(dc)
    return ok, ms


if __name__ == "__main__":
    gpu = Gpu()
    print("devices:", gpu.count)
    all_ok = True
    shapes = [(64, 64, 32), (65, 33, 17), (256, 256, 256), (1024, 1024, 1024),
              (2048, 2048, 2048), (4096, 4096, 4096), (128, 4096, 4096)]
    for (m, n, k) in shapes:
        ok, _ = gemm_f16(gpu, m, n, k)
        all_ok &= ok
    print("--- group_m swizzle sweep, f16 ---")
    for shape in [(2048, 2048, 2048), (4096, 4096, 4096)]:
        for gm in [0, 2, 4, 8, 16]:
            gemm_f16(gpu, *shape, group_m=gm, check=(gm in (0, 8)), iters=10)
    for (m, n, k) in [(64, 64, 32), (65, 33, 17), (1024, 1024, 1024), (2048, 2048, 2048)]:
        ok, _ = gemm_i8(gpu, m, n, k)
        all_ok &= ok
    sys.exit(0 if all_ok else 1)
