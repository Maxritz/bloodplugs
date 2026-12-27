"""Isolated INT4 SDOT8 GEMM variant experiments on gfx1031 (RX 6700 XT).

Control: the shipping kernel `gemm_nt_i4_kernel` (main gemm.hip, BK=128).
Variants (build/i4_variants_gfx1031.hsaco):
  i4v_ctrl_kernel, i4v_stride64_kernel, i4v_8x4_kernel, i4v_4x1_kernel,
  i4v_1x4_kernel, i4v_8x8_kernel
Wave64 variant (build/i4_w64_gfx1031.hsaco):
  gemm_nt_i4_w64_kernel

All kernels are exact INT32 (SDOT8). Reports: exact correctness, TOPS over
repeated bursts (median + variability), VGPR/LDS/occupancy from the generated
assembly, static SDOT8 / ds_read instruction counts.

Run: python tests/i4_experiments.py
"""
import ctypes
import os
import re
import statistics
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HIP_DLL = None
for cand in (os.path.join(os.environ.get("HIP_PATH", ""), "bin", "amdhip64_7.dll"),
             r"C:\Rocm10\bin\amdhip64_7.dll"):
    if os.path.exists(cand):
        HIP_DLL = cand
        break
hip = ctypes.WinDLL(HIP_DLL)


def ck(name, rc):
    if rc != 0:
        hip.hipGetErrorString.argtypes = [ctypes.c_int]
        hip.hipGetErrorString.restype = ctypes.c_char_p
        raise RuntimeError(f"{name} failed rc={rc}: {hip.hipGetErrorString(rc)}")
    return rc


hip.hipInit(0)
hip.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]; hip.hipMalloc.restype = ctypes.c_int
hip.hipFree.argtypes = [ctypes.c_void_p]; hip.hipFree.restype = ctypes.c_int
hip.hipMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]; hip.hipMemcpy.restype = ctypes.c_int
hip.hipModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]; hip.hipModuleLoadData.restype = ctypes.c_int
hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]; hip.hipModuleGetFunction.restype = ctypes.c_int
hip.hipModuleLaunchKernel.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                      ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                      ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
hip.hipModuleLaunchKernel.restype = ctypes.c_int
hip.hipDeviceSynchronize.restype = ctypes.c_int

PEAK_I4 = 80 * 32 * 16 * 2.424e9  # 99.29 TOPS


class Mod:
    def __init__(self, path):
        self.blob = open(path, "rb").read()
        self.buf = ctypes.create_string_buffer(self.blob, len(self.blob))
        self.mod = ctypes.c_void_p()
        ck("hipModuleLoadData " + os.path.basename(path),
           hip.hipModuleLoadData(ctypes.byref(self.mod), ctypes.cast(self.buf, ctypes.c_void_p)))
        self.fns = {}

    def fn(self, name):
        if name not in self.fns:
            f = ctypes.c_void_p()
            ck("hipModuleGetFunction " + name, hip.hipModuleGetFunction(ctypes.byref(f), self.mod, name.encode()))
            self.fns[name] = f
        return self.fns[name]

    def launch(self, name, gx, gy, m, n, k, gm, da, db, dc, tile_m, tile_n):
        holders = [ctypes.c_void_p(da), ctypes.c_void_p(db), ctypes.c_void_p(dc),
                   ctypes.c_uint64(m), ctypes.c_uint64(n), ctypes.c_uint64(k), ctypes.c_uint64(gm)]
        arr = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders])
        ck("launch " + name, hip.hipModuleLaunchKernel(self.fn(name), gx, gy, 1, 128, 1, 1, 0,
                                                      None, ctypes.cast(arr, ctypes.c_void_p), None))


def pack_i4(x):
    u = (x.astype(np.int16) & 0xF).astype(np.uint8)
    return np.ascontiguousarray(u[:, 0::2] | (u[:, 1::2] << 4))


def parse_asm(path):
    src = open(path, encoding="utf-8", errors="replace").read()
    out = {}
    for blk in re.split(r"\n(?=\s*\.amdhsa_kernel\s)", src):
        m = re.match(r"\s*\.amdhsa_kernel\s+(\w+)", blk)
        if not m:
            continue
        name = m.group(1)
        vm = re.search(r"\.set\s+\.L" + name + r"\.num_vgpr,\s*(\d+)", blk)
        lm = re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", blk)
        start = src.find(name + ":")
        end = src.find(".size\t" + name)
        region = src[start:end] if start >= 0 and end >= 0 else ""
        out[name] = dict(vgpr=int(vm.group(1)) if vm else -1,
                         lds=int(lm.group(1)) if lm else -1,
                         sdot8=len(re.findall(r"v_dot8c?_i32_i4", region)),
                         ds_read=len(re.findall(r"\bds_read\w*", region)))
    return out


def occupancy(vgpr, lds):
    # 128 threads = 4 waves/block; 1024 VGPR/lane per SIMD; 128 KiB LDS/WGP; 2048 threads/WGP
    by_vgpr = 1024 // vgpr if vgpr > 0 else 16
    by_lds = (131072 // lds) if lds > 0 else 16
    return min(16, by_vgpr, by_lds)


def main():
    main_mod = Mod(os.path.join(ROOT, "build", "gemm_gfx1031.hsaco"))
    var_mod = Mod(os.path.join(ROOT, "build", "i4_variants_gfx1031.hsaco"))
    w64_mod = Mod(os.path.join(ROOT, "build", "i4_w64_gfx1031.hsaco"))

    # name, module, tile_m, tile_n, description
    kernels = [
        ("gemm_nt_i4_kernel", main_mod, 64, 64, "CONTROL: 4x8 lane, 2x2 waves, stride68, BK128"),
        ("i4v_ctrl_kernel", var_mod, 64, 64, "generic re-expression of control"),
        ("i4v_stride64_kernel", var_mod, 64, 64, "A: stride 64 (no pad) -> 16 KiB LDS, 8 waves/SIMD"),
        ("i4v_8x4_kernel", var_mod, 64, 64, "B: 8x4 lane layout (2 b128 A + 1 b128 B)"),
        ("i4v_4x1_kernel", var_mod, 128, 32, "C: 4x1 waves, tile 128x32"),
        ("i4v_1x4_kernel", var_mod, 32, 128, "C: 1x4 waves, tile 32x128"),
        ("i4v_8x8_kernel", var_mod, 64, 128, "new: 8x8 lane (64 acc), tile 64x128"),
        ("gemm_nt_i4_w64_kernel", w64_mod, 64, 64, "E: wave64, 2 waves x 64 lanes, tile 64x64"),
    ]
    res = {}
    res.update(parse_asm(os.path.join(ROOT, "build", "gemm_gfx1031.s")))
    res.update(parse_asm(os.path.join(ROOT, "build", "i4_variants_gfx1031.s")))
    res.update(parse_asm(os.path.join(ROOT, "build", "i4_w64_gfx1031.s")))

    print("== resources (from generated .s) ==")
    print(f"  {'kernel':24s} {'VGPR':>5s} {'LDS B':>6s} {'waves/SIMD':>10s} {'%occ':>5s} {'SDOT8(static)':>13s} {'ds_read(static)':>15s}  variant")
    for name, mod, tm, tn, desc in kernels:
        r = res[name]
        occ = occupancy(r["vgpr"], r["lds"])
        print(f"  {name:24s} {r['vgpr']:5d} {r['lds']:6d} {occ:10d} {100*occ/16:5.1f} {r['sdot8']:13d} {r['ds_read']:15d}  {desc}")

    print("== exact correctness (int64 reference) ==")
    rng = np.random.default_rng(7)
    ok_all = True
    shapes_chk = [(64, 64, 64), (65, 33, 40), (130, 70, 64), (33, 65, 40), (128, 64, 128), (256, 256, 256)]
    for name, mod, tm, tn, _ in kernels:
        ok = True
        for (m, n, k) in shapes_chk:
            ar = rng.integers(-8, 8, size=(m, k), dtype=np.int16)
            br = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
            a, b = pack_i4(ar), pack_i4(br)
            c = np.zeros((m, n), dtype=np.int32)
            da = ctypes.c_void_p(); db = ctypes.c_void_p(); dc = ctypes.c_void_p()
            ck("malloc", hip.hipMalloc(ctypes.byref(da), a.nbytes))
            ck("malloc", hip.hipMalloc(ctypes.byref(db), b.nbytes))
            ck("malloc", hip.hipMalloc(ctypes.byref(dc), c.nbytes))
            ck("h2d", hip.hipMemcpy(da, a.ctypes.data_as(ctypes.c_void_p), a.nbytes, 1))
            ck("h2d", hip.hipMemcpy(db, b.ctypes.data_as(ctypes.c_void_p), b.nbytes, 1))
            gx, gy = (n + tn - 1) // tn, (m + tm - 1) // tm
            mod.launch(name, gx, gy, m, n, k, 4, da.value, db.value, dc.value, tm, tn)
            ck("sync", hip.hipDeviceSynchronize())
            ck("d2h", hip.hipMemcpy(c.ctypes.data_as(ctypes.c_void_p), dc, c.nbytes, 2))
            ref = ar.astype(np.int64) @ br.astype(np.int64).T
            if not (c.astype(np.int64) == ref).all():
                ok = False
            ck("free", hip.hipFree(da)); ck("free", hip.hipFree(db)); ck("free", hip.hipFree(dc))
        ok_all &= ok
        print(f"  {name:24s}: {'PASS' if ok else 'FAIL'}")

    print("== benchmark: median of repeated bursts (7 rounds x 8 launches), TOPS and variability ==")
    shapes = [(1024, 1024, 1024), (2048, 2048, 2048), (3072, 3072, 3072), (4096, 4096, 4096), (128, 4096, 4096)]
    for (m, n, k) in shapes:
        ar = rng.integers(-8, 8, size=(m, k), dtype=np.int16)
        br = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
        a, b = pack_i4(ar), pack_i4(br)
        c = np.zeros((m, n), dtype=np.int32)
        da = ctypes.c_void_p(); db = ctypes.c_void_p(); dc = ctypes.c_void_p()
        ck("malloc", hip.hipMalloc(ctypes.byref(da), a.nbytes))
        ck("malloc", hip.hipMalloc(ctypes.byref(db), b.nbytes))
        ck("malloc", hip.hipMalloc(ctypes.byref(dc), c.nbytes))
        ck("h2d", hip.hipMemcpy(da, a.ctypes.data_as(ctypes.c_void_p), a.nbytes, 1))
        ck("h2d", hip.hipMemcpy(db, b.ctypes.data_as(ctypes.c_void_p), b.nbytes, 1))
        ops = 2.0 * m * n * k
        print(f"-- shape {m}x{n}x{k} --")
        ctrl_ms = None
        for name, mod, tm, tn, desc in kernels:
            gx, gy = (n + tn - 1) // tn, (m + tm - 1) // tm

            def run():
                mod.launch(name, gx, gy, m, n, k, 4, da.value, db.value, dc.value, tm, tn)
            for _ in range(2):
                for _ in range(4):
                    run()
                ck("sync", hip.hipDeviceSynchronize())
            samples = []
            inner = 8 if m >= 1024 else 12
            for _ in range(7):
                t0 = time.perf_counter()
                for _ in range(inner):
                    run()
                ck("sync", hip.hipDeviceSynchronize())
                samples.append((time.perf_counter() - t0) * 1e3 / inner)
            med = statistics.median(samples)
            var = (max(samples) - min(samples)) / med * 100.0
            tops = ops / med / 1e9
            if name == "gemm_nt_i4_kernel":
                ctrl_ms = med
            rel = (ctrl_ms / med) if ctrl_ms else float("nan")
            print(f"  {name:24s} {med:8.4f} ms  {tops:6.2f} TOPS  {100*tops/(PEAK_I4/1e12):5.1f}%  var {var:4.1f}%  vs ctrl {rel:4.2f}x")
        ck("free", hip.hipFree(da)); ck("free", hip.hipFree(db)); ck("free", hip.hipFree(dc))
    print("RESULT:", "PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
