"""GDS (Global Data Share) hardware probes on gfx1031.

Stages:
  roundtrip : single kernel per-thread GDS write/read (1 block, then 4 blocks)
  persist   : write GDS in one launch, read in a second launch
  cross     : cross-WG token + GDS atomic counter + slots (2 blocks, then 60)
  bench     : GDS atomic add contention (60 blocks x iters)

Run: python tests/gds_probe.py [roundtrip|persist|cross|bench]
"""
import ctypes
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HIP_DLL = r"C:\Rocm10\bin\amdhip64_7.dll"
hip = ctypes.WinDLL(HIP_DLL)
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
hip.hipGetErrorString.argtypes = [ctypes.c_int]; hip.hipGetErrorString.restype = ctypes.c_char_p


def ck(name, rc):
    if rc != 0:
        raise RuntimeError(f"{name} rc={rc}: {hip.hipGetErrorString(rc)}")
    return rc


class Mod:
    def __init__(self, path):
        self.blob = open(path, "rb").read()
        self.buf = ctypes.create_string_buffer(self.blob, len(self.blob))
        self.mod = ctypes.c_void_p()
        ck("load", hip.hipModuleLoadData(ctypes.byref(self.mod), ctypes.cast(self.buf, ctypes.c_void_p)))
        self.fns = {}

    def fn(self, name):
        if name not in self.fns:
            f = ctypes.c_void_p()
            ck("get " + name, hip.hipModuleGetFunction(ctypes.byref(f), self.mod, name.encode()))
            self.fns[name] = f
        return self.fns[name]

    def launch(self, name, gx, bx, u64vals):
        holders = [ctypes.c_uint64(v) for v in u64vals]
        arr = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders])
        ck("launch " + name, hip.hipModuleLaunchKernel(self.fn(name), gx, 1, 1, bx, 1, 1, 0,
                                                       None, ctypes.cast(arr, ctypes.c_void_p), None))


def run_roundtrip(mod):
    out = np.zeros(256, dtype=np.uint32)
    d_out = ctypes.c_void_p()
    ck("malloc", hip.hipMalloc(ctypes.byref(d_out), out.nbytes))
    for (grid, block, n) in ((1, 16, 16), (4, 64, 256)):
        pattern = 0xA5A5A5A5
        mod.launch("gds_roundtrip_kernel", grid, block, [d_out.value, pattern])
        ck("sync", hip.hipDeviceSynchronize())
        ck("d2h", hip.hipMemcpy(out.ctypes.data_as(ctypes.c_void_p), d_out, n * 4, 2))
        tid = np.arange(n, dtype=np.uint32)
        exp = np.uint32(pattern) ^ (tid * np.uint32(0x9e3779b9))
        ok = bool((out[:n] == exp).all())
        print(f"  roundtrip grid={grid} block={block}: {'PASS' if ok else 'FAIL'} "
              f"(first={out[0]:#x} exp={exp[0]:#x})")
        if not ok:
            print("   got:", ' '.join(f"{x:08x}" for x in out[:8]))
            print("   exp:", ' '.join(f"{x:08x}" for x in exp[:8]))
    ck("free", hip.hipFree(d_out))


def run_persist(mod):
    out = np.zeros(256, dtype=np.uint32)
    d_out = ctypes.c_void_p()
    ck("malloc", hip.hipMalloc(ctypes.byref(d_out), out.nbytes))
    pattern = 0x5A5A5A5A
    mod.launch("gds_roundtrip_kernel", 1, 64, [d_out.value, pattern])
    ck("sync", hip.hipDeviceSynchronize())
    ck("d2h", hip.hipMemcpy(out.ctypes.data_as(ctypes.c_void_p), d_out, 64 * 4, 2))
    before = out[:64].copy()
    mod.launch("gds_persist_read_kernel", 1, 64, [d_out.value])
    ck("sync", hip.hipDeviceSynchronize())
    ck("d2h", hip.hipMemcpy(out.ctypes.data_as(ctypes.c_void_p), d_out, 64 * 4, 2))
    after = out[:64].copy()
    same = bool((before == after).all())
    zeros = bool((after == 0).all())
    print(f"  persistence across launches: {'PASS (GDS retained)' if same else 'DIFFERENT'}"
          f" (all-zero={zeros}); before[0]={before[0]:#x} after[0]={after[0]:#x}")
    ck("free", hip.hipFree(d_out))


def run_cross(mod):
    for nblocks in (2, 60):
        out = np.zeros(nblocks * nblocks, dtype=np.uint32)
        d_out = ctypes.c_void_p()
        ck("malloc", hip.hipMalloc(ctypes.byref(d_out), out.nbytes))
        token = 0x12340000 + nblocks
        mod.launch("gds_cross_wg_kernel", nblocks, 256, [d_out.value, token, nblocks])
        rc = hip.hipDeviceSynchronize()
        if rc != 0:
            print(f"  cross-wg grid={nblocks}: SYNC FAIL rc={rc}: {hip.hipGetErrorString(rc)}")
            ck("free", hip.hipFree(d_out))
            continue
        ck("d2h", hip.hipMemcpy(out.ctypes.data_as(ctypes.c_void_p), d_out, out.nbytes, 2))
        exp = (0x100 + np.arange(nblocks, dtype=np.uint32))
        ok = True
        for b in range(nblocks):
            if not (out[b * nblocks:(b + 1) * nblocks] == exp).all():
                ok = False
                break
        print(f"  cross-wg grid={nblocks} (token+counter+slots): {'PASS' if ok else 'FAIL'} "
              f"(block0 sees {out[:min(4,nblocks)].tolist()})")
        ck("free", hip.hipFree(d_out))


def run_bench(mod):
    out = np.zeros(1, dtype=np.uint32)
    d_out = ctypes.c_void_p()
    ck("malloc", hip.hipMalloc(ctypes.byref(d_out), 4))
    grid, iters = 60, 2000
    token = 0x77770001
    mod.launch("gds_atomic_bench_kernel", grid, 256, [d_out.value, token, iters])
    t0 = time.perf_counter()
    ck("sync", hip.hipDeviceSynchronize())
    t1 = time.perf_counter()
    ck("d2h", hip.hipMemcpy(out.ctypes.data_as(ctypes.c_void_p), d_out, 4, 2))
    exp = grid * iters
    ok = int(out[0]) == exp
    print(f"  gds atomic bench: counter={int(out[0])} exp={exp} {'PASS' if ok else 'FAIL'} "
          f"wall={(t1-t0)*1e3:.2f} ms for {exp} atomics ({exp/(t1-t0)/1e6:.2f} M atomic/s)")
    ck("free", hip.hipFree(d_out))




def run_m0(mod, m0val):
    out = np.zeros(16, dtype=np.uint32)
    d_out = ctypes.c_void_p()
    ck("malloc", hip.hipMalloc(ctypes.byref(d_out), out.nbytes))
    pattern = 0xA5A5A5A5
    mod.launch("gds_roundtrip_m0_kernel", 1, 16, [d_out.value, pattern, m0val])
    rc = hip.hipDeviceSynchronize()
    if rc != 0:
        print(f"  m0={m0val:#010x}: SYNC FAIL rc={rc}: {hip.hipGetErrorString(rc)}")
        return False
    ck("d2h", hip.hipMemcpy(out.ctypes.data_as(ctypes.c_void_p), d_out, 64, 2))
    tid = np.arange(16, dtype=np.uint32)
    exp = np.uint32(pattern) ^ (tid * np.uint32(0x9e3779b9))
    ok = bool((out == exp).all())
    print(f"  m0={m0val:#010x}: {'PASS' if ok else 'FAIL'} first={out[0]:#x} exp={exp[0]:#x}")
    ck("free", hip.hipFree(d_out))
    return ok


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "roundtrip"
    mod = Mod(os.path.join(ROOT, "build", "gds_probe_gfx1031.hsaco"))
    print(f"== GDS probe: {stage} ==")
    if stage == "roundtrip":
        run_roundtrip(mod)
    elif stage == "persist":
        run_persist(mod)
    elif stage == "cross":
        run_cross(mod)
    elif stage == "bench":
        run_bench(mod)
    elif stage == "m0":
        run_m0(mod, int(sys.argv[2], 0))
    else:
        raise SystemExit("unknown stage " + stage)


if __name__ == "__main__":
    main()
