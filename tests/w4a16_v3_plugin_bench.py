"""W4A16 v3 stage 4: experimental plugin integration validation and benchmark.

Loads the exported frozen combined-kl-g32 .w4awq archive through the experimental
format loader, checks all 80 projection tensors with the new AWQ host/device
C ABI against the unchanged production W4A16 API applied to pre-scaled
activations, and benchmarks complete projection workloads (5 projections x
layer-0 real shapes) for decode/prefill M in {1,8,128,512}: old W4 kernel +
separate activation-scale kernel vs new fused AWQ kernel.

Production INT4 c8 blob, W4A16 blob/selector and default flags remain unchanged.

Run: python tests\\w4a16_v3_plugin_bench.py
"""
from __future__ import annotations

import ctypes
import datetime
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))
import i4_v2_experiments as H
import w4awq_format as WF
import w4a16_gemv_probe as GP
import w4a16_v3_validate as V3

DLL = ROOT / "build" / "bloodplugs.dll"
ARCHIVE = ROOT / "build" / "w4a16_v3_frozen" / "combined-kl-g32.w4awq"
OPS_HSACO = ROOT / "build" / "w4a16_eval_ops_gfx1031.hsaco"
DEFAULT_REPORT = ROOT / "docs" / "w4a16-v3-plugin-integration.json"
DEFAULT_LOG = ROOT / "docs" / "w4a16-v3-plugin-integration-output.txt"

lib = ctypes.CDLL(str(DLL))
P, SZ, U64, I32 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_int32
for name, args, res in [
    ("bloodplugs_init", [], I32),
    ("bloodplugs_set_w4a16_enabled", [U64], U64),
    ("bloodplugs_set_w4a16_awq_enabled", [U64], U64),
    ("bloodplugs_dev_alloc", [U64], U64),
    ("bloodplugs_dev_free", [U64], I32),
    ("bloodplugs_dev_write", [U64, P, SZ], I32),
    ("bloodplugs_dev_read", [P, SZ, U64], I32),
    ("bloodplugs_dev_gemm_w4a16_ex", [U64] * 11, I32),
    ("bloodplugs_dev_gemm_w4a16_awq_ex", [U64] * 12, I32),
    ("bloodplugs_sync", [], I32),
]:
    fn = getattr(lib, name)
    fn.argtypes = args
    fn.restype = res

PROJS = [("qkv", 3072, 2048), ("o", 2048, 2048), ("gate", 8192, 2048),
         ("up", 8192, 2048), ("down", 2048, 8192)]


def dalloc(arr: np.ndarray) -> int:
    a = np.ascontiguousarray(arr)
    p = int(lib.bloodplugs_dev_alloc(a.nbytes))
    assert p != 0
    assert int(lib.bloodplugs_dev_write(p, a.ctypes.data_as(P), a.nbytes)) == 0
    return p


def dread(ptr: int, shape, dtype) -> np.ndarray:
    a = np.empty(int(np.prod(shape)), dtype=dtype)
    assert int(lib.bloodplugs_dev_read(a.ctypes.data_as(P), a.nbytes, ptr)) == 0
    return a.reshape(shape)


def bench_fn(fn, ev0, ev1, warmup=2, bursts=9, inner=10) -> dict:
    for _ in range(warmup):
        fn()
    assert int(lib.bloodplugs_sync()) == 0
    samples = []
    for _ in range(bursts):
        H.ck("r0", H.hip.hipEventRecord(ev0, None))
        for _ in range(inner):
            fn()
        H.ck("r1", H.hip.hipEventRecord(ev1, None))
        assert int(lib.bloodplugs_sync()) == 0
        H.ck("es", H.hip.hipEventSynchronize(ev1))
        ms = ctypes.c_float()
        H.ck("el", H.hip.hipEventElapsedTime(ctypes.byref(ms), ev0, ev1))
        samples.append(float(ms.value) / inner)
    med = statistics.median(samples)
    return {"median_ms": med, "samples_ms": samples,
            "variance_pct": (max(samples) - min(samples)) / med * 100.0 if med > 0 else 0.0}


def main() -> int:
    report_path = Path(DEFAULT_REPORT)
    log = V3.QN.Log(DEFAULT_LOG)
    t_start = time.time()
    try:
        log.line("W4A16 v3 experimental plugin integration validation and projection benchmark")
        log.line(f"started {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
        if not ARCHIVE.exists():
            raise RuntimeError(f"missing {ARCHIVE}; run tools/export_w4a16_awq.py first")
        loaded = WF.load_w4awq(ARCHIVE, verify_hashes=True)
        tensors = loaded["tensors"]
        if len(tensors) != 80:
            raise RuntimeError(f"expected 80 tensors, got {len(tensors)}")
        log.line(f"loaded {ARCHIVE.name}: {len(tensors)} tensors, {ARCHIVE.stat().st_size} bytes, "
                 f"sha256 {V3.sha_file(ARCHIVE)[:16]}… (payload SHA-256 verified)")
        assert int(lib.bloodplugs_init()) == 0
        old_w4_awq = int(lib.bloodplugs_set_w4a16_enabled(1))
        old_awq = int(lib.bloodplugs_set_w4a16_awq_enabled(1))
        assert old_w4_awq == 0 and old_awq == 0
        rng = np.random.default_rng(42)
        # ---- correctness on all 80 real frozen tensors (M=8 GEMM path) + layer0 GEMV ----
        t0 = time.time()
        ok_all = True
        max_diff_all = 0.0
        n_checked = 0
        for name, t in sorted(tensors.items()):
            n, k = t["n"], t["k"]
            m = 8
            a = rng.normal(0.0, 0.5, (m, k)).astype(np.float16)
            inv = t["inv_scale"].astype(np.float16)
            a_scaled = (a * inv[None, :]).astype(np.float16)
            pa, pas = dalloc(a), dalloc(a_scaled)
            pw, ps = dalloc(t["packed"]), dalloc(t["scales_t"])
            pz = dalloc(t["zeros_t"]) if t["zeros_t"] is not None else 0
            pi = dalloc(inv)
            pc1, pc2 = int(lib.bloodplugs_dev_alloc(m * n * 4)), int(lib.bloodplugs_dev_alloc(m * n * 4))
            mode, flags = int(t["mode"]), int(t["flags"])
            rc1 = int(lib.bloodplugs_dev_gemm_w4a16_awq_ex(pa, pw, ps, pz, pi, pc1, m, n, k, 32, flags, 4))
            rc2 = int(lib.bloodplugs_dev_gemm_w4a16_ex(pas, pw, ps, pz, pc2, m, n, k, 32, flags, 4))
            assert int(lib.bloodplugs_sync()) == 0
            c1 = dread(pc1, (m, n), np.float32)
            c2 = dread(pc2, (m, n), np.float32)
            d = float(np.max(np.abs(c1 - c2)))
            max_diff_all = max(max_diff_all, d)
            if rc1 != 0 or rc2 != 0 or not np.isfinite(c1).all() or d > 1e-5:
                ok_all = False
                log.line(f"  MISMATCH {name}: rc {rc1}/{rc2} maxdiff={d}")
            for p in (pa, pas, pw, ps, pz, pi, pc1, pc2):
                if p:
                    lib.bloodplugs_dev_free(p)
            n_checked += 1
        # layer-0 GEMV path M=1 for every projection (4-byte inv_scale path)
        for proj, n, k in PROJS:
            t = tensors[f"blk.0.{proj}"]
            m = 1
            a = rng.normal(0.0, 0.5, (m, k)).astype(np.float16)
            inv = t["inv_scale"].astype(np.float16)
            a_scaled = (a * inv[None, :]).astype(np.float16)
            pa, pas = dalloc(a), dalloc(a_scaled)
            pw, ps = dalloc(t["packed"]), dalloc(t["scales_t"])
            pz = dalloc(t["zeros_t"]) if t["zeros_t"] is not None else 0
            pi = dalloc(inv)
            pc1, pc2 = int(lib.bloodplugs_dev_alloc(m * n * 4)), int(lib.bloodplugs_dev_alloc(m * n * 4))
            rc1 = int(lib.bloodplugs_dev_gemm_w4a16_awq_ex(pa, pw, ps, pz, pi, pc1, m, n, k, 32, int(t["flags"]), 4))
            rc2 = int(lib.bloodplugs_dev_gemm_w4a16_ex(pas, pw, ps, pz, pc2, m, n, k, 32, int(t["flags"]), 4))
            assert int(lib.bloodplugs_sync()) == 0
            c1 = dread(pc1, (m, n), np.float32); c2 = dread(pc2, (m, n), np.float32)
            d = float(np.max(np.abs(c1 - c2)))
            if rc1 != 0 or rc2 != 0 or not np.isfinite(c1).all() or d > 1e-5:
                ok_all = False
                log.line(f"  GEMV MISMATCH blk.0.{proj}: rc {rc1}/{rc2} diff={d}")
            for p in (pa, pas, pw, ps, pz, pi, pc1, pc2):
                if p:
                    lib.bloodplugs_dev_free(p)
        log.line(f"frozen archive numerical verification: 80 GEMM tensors + 5 layer0 GEMV projections, "
                 f"max |AWQ - oldW4(pre-scaled)| = {max_diff_all:.3g}, all_pass={ok_all} ({time.time()-t0:.1f}s)")
        # ---- benchmark projection workloads: layer0 real tensors, sum of 5 projections per layer ----
        ops = H.Mod(str(OPS_HSACO))
        ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p()
        H.ck("e0", H.hip.hipEventCreate(ctypes.byref(ev0)))
        H.ck("e1", H.hip.hipEventCreate(ctypes.byref(ev1)))
        perf = {}
        # persistent device buffers per projection for benchmark
        dev = {}
        for proj, n, k in PROJS:
            t = tensors[f"blk.0.{proj}"]
            dev[proj] = {
                "n": n, "k": k, "t": t,
                "pw": dalloc(t["packed"]), "ps": dalloc(t["scales_t"]),
                "pz": dalloc(t["zeros_t"]) if t["zeros_t"] is not None else 0,
                "pi": dalloc(t["inv_scale"]),
            }
        try:
            for m in (1, 8, 128, 512):
                row = {"m": m, "projections": {}, "totals_ms": {}}
                old_sum = awq_sum = scale_sum = separate_sum = 0.0
                maxk = max(k for _, _, k in PROJS)
                a = rng.normal(0.0, 0.5, (m, maxk)).astype(np.float16)
                for proj, n, k in PROJS:
                    d = dev[proj]; t = d["t"]
                    inv = t["inv_scale"].astype(np.float16)
                    a_mk = np.ascontiguousarray(a[:, :k])
                    a_scaled = (a_mk * inv[None, :]).astype(np.float16)
                    pa = dalloc(a_mk); pas = dalloc(a_scaled)
                    pd = int(lib.bloodplugs_dev_alloc(m * k * 2))
                    pc = int(lib.bloodplugs_dev_alloc(m * n * 4))
                    flags = int(t["flags"])
                    inner = 20 if m <= 8 else (5 if m <= 128 else 2)
                    bursts = 9
                    old_r = bench_fn(lambda: lib.bloodplugs_dev_gemm_w4a16_ex(
                        pas, d["pw"], d["ps"], d["pz"], pc, m, n, k, 32, flags, 4), ev0, ev1, bursts=bursts, inner=inner)
                    awq_r = bench_fn(lambda: lib.bloodplugs_dev_gemm_w4a16_awq_ex(
                        pa, d["pw"], d["ps"], d["pz"], d["pi"], pc, m, n, k, 32, flags, 4), ev0, ev1, bursts=bursts, inner=inner)
                    gx = min((m * k + 255) // 256, 65535)
                    def scale_launch(pa=pa, pi=d["pi"], pd=pd, m=m, k=k, gx=gx):
                        GP.launch_args(ops.fn("eval_channel_scale_copy_kernel"), gx, 256, 0,
                                       [GP.ptr_arg(pa), GP.ptr_arg(pi), GP.ptr_arg(pd),
                                        ctypes.c_uint64(m), ctypes.c_uint64(k)])
                    sc_r = bench_fn(scale_launch, ev0, ev1, bursts=bursts, inner=inner)
                    def separate_pipeline(pa=pa, pi=d["pi"], pd=pd, pw=d["pw"], ps=d["ps"], pz=d["pz"],
                                          pc=pc, m=m, n=n, k=k, flags=flags, gx=gx):
                        GP.launch_args(ops.fn("eval_channel_scale_copy_kernel"), gx, 256, 0,
                                       [GP.ptr_arg(pa), GP.ptr_arg(pi), GP.ptr_arg(pd),
                                        ctypes.c_uint64(m), ctypes.c_uint64(k)])
                        lib.bloodplugs_dev_gemm_w4a16_ex(pd, pw, ps, pz, pc, m, n, k, 32, flags, 4)
                    sep_r = bench_fn(separate_pipeline, ev0, ev1, bursts=bursts, inner=inner)
                    row["projections"][proj] = {"old_w4_ms": old_r["median_ms"], "awq_fused_ms": awq_r["median_ms"],
                                                "separate_scale_ms": sc_r["median_ms"],
                                                "separate_scale_plus_old_w4_ms": sep_r["median_ms"],
                                                "old_var_pct": old_r["variance_pct"], "awq_var_pct": awq_r["variance_pct"],
                                                "sep_var_pct": sep_r["variance_pct"]}
                    old_sum += old_r["median_ms"]; awq_sum += awq_r["median_ms"]; scale_sum += sc_r["median_ms"]
                    separate_sum += sep_r["median_ms"]
                    for p in (pa, pas, pd, pc):
                        if p:
                            lib.bloodplugs_dev_free(p)
                row["totals_ms"] = {
                    "old_w4_prescaled_layer5": old_sum,
                    "separate_scale_plus_old_w4_layer5": separate_sum,
                    "awq_fused_layer5": awq_sum,
                    "separate_scale_only_layer5": scale_sum,
                    "awq_fused_vs_old_prescaled_ratio": awq_sum / old_sum if old_sum else 0.0,
                    "awq_fused_vs_separate_ratio": awq_sum / separate_sum if separate_sum else 0.0,
                    "old_w4_prescaled_16layers": old_sum * 16,
                    "separate_scale_plus_old_w4_16layers": separate_sum * 16,
                    "awq_fused_16layers": awq_sum * 16,
                }
                perf[str(m)] = row
                tm = row["totals_ms"]
                log.line(f"M={m}: layer5 oldW4(pre)={old_sum:.4f} ms +separateScale={scale_sum:.4f} -> total={separate_sum:.4f} ms | "
                         f"AWQ fused={awq_sum:.4f} ms | fused vs separate {tm['awq_fused_vs_separate_ratio']:.3f}x, "
                         f"vs old pre-scaled {tm['awq_fused_vs_old_prescaled_ratio']:.3f}x")
        finally:
            for d in dev.values():
                for key in ("pw", "ps", "pz", "pi"):
                    if d[key]:
                        lib.bloodplugs_dev_free(d[key])
            H.ck("d0", H.hip.hipEventDestroy(ev0))
            H.ck("d1", H.hip.hipEventDestroy(ev1))
        report = {
            "format": "bloodplugs.w4a16-plugin-integration-report",
            "schema_version": 1,
            "phase": "W4A16 Quality Optimisation v3 stage 4: experimental AWQ format/loader/APIs",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "candidate": loaded["directory"]["candidate"],
            "archive": {"path": str(ARCHIVE.relative_to(ROOT)).replace("\\", "/"),
                        "bytes": ARCHIVE.stat().st_size, "sha256": V3.sha_file(ARCHIVE),
                        "n_tensors": len(tensors), "loader_sha256_verified": True},
            "numerical_verification": {"gemm_tensors_checked": 80, "gemv_tensors_checked": 5,
                                       "max_abs_diff_awq_vs_old_w4_prescaled": max_diff_all,
                                       "passed": ok_all,
                                       "method": "new fused AWQ kernel vs unchanged W4A16 kernel on fp16 pre-scaled activations, all 80 frozen tensors M=8 GEMM + layer0 M=1 GEMV"},
            "experimental_api": {
                "module": "kernels/w4a16_awq.hip -> build/w4a16_awq_gfx1031.hsaco -> src/w4a16_awq_blob.blood (separate from production w4a16_blob.blood)",
                "feature_flag": "bloodplugs_set_w4a16_awq_enabled (default 0; separate from production W4A16 flag)",
                "selector": "bloodplugs_w4a16_awq_select_kernel returns 14 (GEMM)/15 (GEMV); production bloodplugs_w4a16_select_kernel unchanged (12/13)",
                "host_api": ["bloodplugs_gemm_w4a16_awq", "bloodplugs_gemm_w4a16_awq_ex"],
                "device_api": ["bloodplugs_dev_gemm_w4a16_awq", "bloodplugs_dev_gemm_w4a16_awq_ex"],
                "format": "experimental .w4awq v1 archive: packed 4-bit + transposed fp16 scales/zeros + fp16 inv_scale per input channel; loader tools/w4awq_format.py; exporter tools/export_w4a16_awq.py",
                "fused_scaling": "kernel multiplies activation pairs by inv_scale during A staging (GEMM) / X staging (GEMV); no separate activation-scale kernel; fp16 rounding matches separate path",
            },
            "projection_benchmark": perf,
            "production_unchanged": {"int4_c8_blob": True, "w4a16_blob": True, "w4a16_selector": True,
                                     "old_w4a16_api_default_flag": 0, "new_awq_default_flag": 0,
                                     "fallback": "existing W4A16 selector/APIs remain fallback; no W4A8/W4A4; no full-precision weight copies"},
            "provenance": {"gpu": "AMD Radeon RX 6700 XT gfx1031",
                           "toolchain": "ROCm 10, AMD clang 24.0.0git; bloodplugs.dll; build/w4a16_awq_gfx1031.hsaco; kernels/w4a16.hip (production untouched); tests/w4a16_v3_plugin_bench.py",
                           "harness": "tests/w4a16_v3_plugin_bench.py", "git_commit": V3.V2R.git_head()},
        }
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        log.line(f"wrote report {report_path}; done in {time.time()-t_start:.1f}s")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
