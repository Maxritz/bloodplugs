"""SCMU v2 INT4 8x8 follow-up experiments on gfx1031 (RX 6700 XT).

Control: shipping gemm_nt_i4_kernel (BK=128, 4x8 lane, 7 waves/SIMD).
Also compares the small-shape winners (8x4, 4x1), nine 8x8 variants:
base, stride sweeps (72/132, 68/136, 72/136), 2x2 waves, split-A scheduling,
unroll 1/2, BK=256, plus the two 64-accumulator shape alternatives requested
by review: 4x16 and 16x4. All exact INT32 (SDOT8).

Timing: HIP events around bursts of `inner` launches (kernel-only GPU time;
median of 7 bursts, variability = (max-min)/median), plus wall time for
reference. Static resource counts are parsed from generated .s; note that
static SDOT8 counts for partially unrolled loops (u1/u2) reflect the loop
body only, not dynamic instruction counts.

Run: python tests/i4_v2_experiments.py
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
hip.hipEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]; hip.hipEventCreate.restype = ctypes.c_int
hip.hipEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]; hip.hipEventRecord.restype = ctypes.c_int
hip.hipEventSynchronize.argtypes = [ctypes.c_void_p]; hip.hipEventSynchronize.restype = ctypes.c_int
hip.hipEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
hip.hipEventElapsedTime.restype = ctypes.c_int
hip.hipEventDestroy.argtypes = [ctypes.c_void_p]; hip.hipEventDestroy.restype = ctypes.c_int
PEAK_I4 = 80 * 32 * 16 * 2.424e9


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

    def launch(self, name, gx, gy, m, n, k, gm, da, db, dc, block=128):
        holders = [ctypes.c_void_p(da), ctypes.c_void_p(db), ctypes.c_void_p(dc),
                   ctypes.c_uint64(m), ctypes.c_uint64(n), ctypes.c_uint64(k), ctypes.c_uint64(gm)]
        arr = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders])
        ck("launch " + name, hip.hipModuleLaunchKernel(self.fn(name), gx, gy, 1, block, 1, 1, 0,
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
    by_vgpr = 1024 // vgpr if vgpr > 0 else 16
    by_lds = (131072 // lds) if lds > 0 else 16
    return min(16, by_vgpr, by_lds)


def main():
    main_mod = Mod(os.path.join(ROOT, "build", "gemm_gfx1031.hsaco"))
    var_mod = Mod(os.path.join(ROOT, "build", "i4_variants_gfx1031.hsaco"))
    v2_mod = Mod(os.path.join(ROOT, "build", "i4_v2_gfx1031.hsaco"))
    kernels = [
        ("gemm_nt_i4_kernel", main_mod, 64, 64, 128, "CONTROL 4x8, 2x2 waves, 68/68, BK128"),
        ("i4v_8x4_kernel", var_mod, 64, 64, 128, "8x4 lane (small-shape winner)"),
        ("i4v_4x1_kernel", var_mod, 128, 32, 128, "4x1 waves (wide-N winner)"),
        ("i4v2_base_kernel", v2_mod, 64, 128, 128, "8x8 base: 1x4, 68/132, BK128, unroll4"),
        ("i4v2_s72_132_kernel", v2_mod, 64, 128, 128, "8x8 A stride 72"),
        ("i4v2_s68_136_kernel", v2_mod, 64, 128, 128, "8x8 B stride 136"),
        ("i4v2_s72_136_kernel", v2_mod, 64, 128, 128, "8x8 A72/B136 (26.6 KiB -> 4 blocks)"),
        ("i4v2_2x2_kernel", v2_mod, 64, 128, 128, "8x8 2x2 waves"),
        ("i4v2_splitA_kernel", v2_mod, 64, 128, 128, "8x8 split-A schedule (shorter av life)"),
        ("i4v2_u2_kernel", v2_mod, 64, 128, 128, "8x8 unroll 2 (static count = body only)"),
        ("i4v2_u1_kernel", v2_mod, 64, 128, 128, "8x8 unroll 1 (static count = body only)"),
        ("i4v2_bk256_kernel", v2_mod, 64, 128, 128, "8x8 BK=256 (32 kp, 2 waves/SIMD)"),
        ("i4v2_4x16_kernel", v2_mod, 64, 128, 128, "8x8-tile alt: 4x16 lane (1 A + 4 B frags)"),
        ("i4v2_16x4_kernel", v2_mod, 64, 128, 128, "8x8-tile alt: 16x4 lane (4 A + 1 B frag)"),
        ("i4v2_cluster8_kernel", v2_mod, 128, 128, 256, "8-wave WG cluster 128x128, BK128 (33.8 KiB LDS)"),
        ("i4v2_cluster8_bk64_kernel", v2_mod, 128, 128, 256, "8-wave WG cluster 128x128, BK64 (16.9 KiB LDS)"),
    ]
    res = {}
    for f in ("gemm_gfx1031.s", "i4_variants_gfx1031.s", "i4_v2_gfx1031.s"):
        res.update(parse_asm(os.path.join(ROOT, "build", f)))

    print("== resources ==")
    print(f"  {'kernel':24s} {'VGPR':>5s} {'LDS B':>6s} {'waves/SIMD':>10s} {'%occ':>5s} {'SDOT8(static)':>13s} {'ds_read(static)':>15s}  variant")
    for name, mod, tm, tn, nt, desc in kernels:
        r = res[name]
        occ = occupancy(r["vgpr"], r["lds"])
        print(f"  {name:24s} {r['vgpr']:5d} {r['lds']:6d} {occ:10d} {100*occ/16:5.1f} {r['sdot8']:13d} {r['ds_read']:15d}  {desc}")

    print("== exact correctness ==")
    rng = np.random.default_rng(17)
    ok_all = True
    shapes_chk = [(64, 64, 64), (65, 33, 40), (130, 70, 384), (65, 129, 256), (128, 64, 128), (256, 256, 256)]
    for name, mod, tm, tn, nt, _ in kernels:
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
            mod.launch(name, gx, gy, m, n, k, 4, da.value, db.value, dc.value, nt)
            ck("sync", hip.hipDeviceSynchronize())
            ck("d2h", hip.hipMemcpy(c.ctypes.data_as(ctypes.c_void_p), dc, c.nbytes, 2))
            ref = ar.astype(np.int64) @ br.astype(np.int64).T
            if not (c.astype(np.int64) == ref).all():
                ok = False
            ck("free", hip.hipFree(da)); ck("free", hip.hipFree(db)); ck("free", hip.hipFree(dc))
        ok_all &= ok
        print(f"  {name:24s}: {'PASS' if ok else 'FAIL'}")

    ev_start = ctypes.c_void_p(); ev_stop = ctypes.c_void_p()
    ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev_start)))
    ck("eventCreate", hip.hipEventCreate(ctypes.byref(ev_stop)))

    print("== benchmark (HIP events: kernel-only median of 7 bursts x `inner` launches; wall for reference) ==")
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
        inner = 8 if m >= 1024 else 12
        rows = []
        for name, mod, tm, tn, nt, desc in kernels:
            gx, gy = (n + tn - 1) // tn, (m + tm - 1) // tm

            def run():
                mod.launch(name, gx, gy, m, n, k, 4, da.value, db.value, dc.value, nt)
            for _ in range(2 * inner):
                run()
            ck("sync", hip.hipDeviceSynchronize())
            ev_samples = []
            wall_samples = []
            for _ in range(7):
                t0 = time.perf_counter()
                ck("record", hip.hipEventRecord(ev_start, None))
                for _ in range(inner):
                    run()
                ck("record", hip.hipEventRecord(ev_stop, None))
                ck("eventSync", hip.hipEventSynchronize(ev_stop))
                t1 = time.perf_counter()
                ms = ctypes.c_float()
                ck("elapsed", hip.hipEventElapsedTime(ctypes.byref(ms), ev_start, ev_stop))
                if ms.value < 0:
                    ms.value = 0.0
                ev_samples.append(ms.value / inner)
                ck("sync", hip.hipDeviceSynchronize())
                wall_samples.append((t1 - t0) * 1e3 / inner)
            rows.append((name, statistics.median(ev_samples), statistics.median(wall_samples), ev_samples))
        base = next(r for r in rows if r[0] == "i4v2_base_kernel")
        base_ms = base[1]
        print(f"-- shape {m}x{n}x{k} --")
        for (name, med, wall, samples) in rows:
            var = (max(samples) - min(samples)) / med * 100.0 if med > 0 else float("inf")
            tops = ops / med / 1e9 if med > 0 else 0.0
            rel = base_ms / med if med > 0 else float("nan")
            print(f"  {name:24s} {med:8.4f} ms  {tops:6.2f} TOPS  {100*tops/(PEAK_I4/1e12):5.1f}%  var {var:4.1f}%  vs base {rel:4.2f}x  wall {wall:8.4f} ms")
        ck("free", hip.hipFree(da)); ck("free", hip.hipFree(db)); ck("free", hip.hipFree(dc))
    print("== 8x8 base swizzle sweep (group_m in M-tiles of 64 rows; event median of 7 bursts x inner) ==")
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
        gx, gy = (n + 127) // 128, (m + 63) // 64
        inner = 8 if m >= 1024 else 12
        ops = 2.0 * m * n * k
        print(f"-- swizzle {m}x{n}x{k} (grid {gx}x{gy}) --")
        for gm in (0, 1, 2, 4, 8, 16, 32):
            def run_gm(gm=gm):
                v2_mod.launch("i4v2_base_kernel", gx, gy, m, n, k, gm, da.value, db.value, dc.value, 128)
            for _ in range(2 * inner):
                run_gm()
            ck("sync", hip.hipDeviceSynchronize())
            samples = []
            for _ in range(7):
                ck("record", hip.hipEventRecord(ev_start, None))
                for _ in range(inner):
                    run_gm()
                ck("record", hip.hipEventRecord(ev_stop, None))
                ck("eventSync", hip.hipEventSynchronize(ev_stop))
                ms = ctypes.c_float()
                ck("elapsed", hip.hipEventElapsedTime(ctypes.byref(ms), ev_start, ev_stop))
                samples.append(max(ms.value, 0.0) / inner)
                ck("sync", hip.hipDeviceSynchronize())
            med = statistics.median(samples)
            var = (max(samples) - min(samples)) / med * 100.0 if med > 0 else float("inf")
            tops = ops / med / 1e9 if med > 0 else 0.0
            print(f"  gm={gm:2d}: {med:8.4f} ms  {tops:6.2f} TOPS  {100*tops/(PEAK_I4/1e12):5.1f}%  var {var:4.1f}%")
        ck("free", hip.hipFree(da)); ck("free", hip.hipFree(db)); ck("free", hip.hipFree(dc))
    ck("eventDestroy", hip.hipEventDestroy(ev_start))
    ck("eventDestroy", hip.hipEventDestroy(ev_stop))
    print("RESULT:", "PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
