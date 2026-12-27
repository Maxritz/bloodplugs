"""Production INT4 c8 end-to-end model validation and performance benchmark.

Protocol v1 (frozen before run; see docs/PRODUCTION-INT4-C8-BENCHMARK.md):
  * Reference: validated Q8_0 GGUF native evaluator path (FP16 projections).
  * Candidate: unchanged production INT4 engine via bloodplugs_dev_gemm_i4
    (production dispatch: c8/8x8/8x4/GEMV/control selected by existing lib)
    with symmetric signed INT4 per-output-row weights and per-token dynamic
    activations, evaluator-only quantise/dequant helpers in
    kernels/int4_eval_ops.hip. No production blob/kernel/format/selector changes.
  * Quality: WikiText-2 test (16 x 2048 windows = 32,752 predicted rows) and
    D1 TinyStoriesV2 (8 x 2048 windows = 16,376 rows; diagnostic/regression
    corpus, not blind confirmation). D2 remains sealed and is not opened.
  * Performance: full-forward evaluator timing M=1,8,128,512,2048 for Q8 and
    INT4 paths (2 warmups + 5 samples, raw samples retained); production INT4
    kernel-only timing on real Llama-3.2-1B projection shapes and LM head;
    VRAM/system memory and logical weight bytes.

Run: python tests\\int4_c8_bench.py
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import i4_v2_experiments as H
import int4_c8_model as I4
import w4a16_gemv_probe as GP
import w4a16_quality_native as QN
import w4a16_quant_opt_v2 as V2R

REPORT = ROOT / "docs" / "production-int4-c8-report.json"
LOG = ROOT / "docs" / "production-int4-c8-output.txt"
DEFAULT_MODEL = QN.DEFAULT_MODEL
WIKITEXT_TOKENS = ROOT / "data" / "wikitext-2" / "test.llama32.tokens.json"
D1_MANIFEST = ROOT / "data" / "error-propagation" / "d1-tinystories-v2-valid.manifest.json"
D1_INPUT = ROOT / "data" / "error-propagation" / "d1-tinystories-v2-valid.tokens.json"
CONTEXT = 2048
WIKITEXT_WINDOWS = 16
D1_WINDOWS = 8
PERF_M = (1, 8, 128, 512, 2048)
PERF_WARMUP = 2
PERF_SAMPLES = 5
KERNEL_BURSTS = 5
KERNEL_INNER = 5
QUANT_PROBE_TOL_REL = 1e-5
QUANT_PROBE_TOL_ABS = 1e-4
Q8_REFERENCE_PPL_WIKITEXT2_TEST = 12.760355433095368  # validated native Q8_ref WikiText-2 test PPL
Q8_REFERENCE_PPL_D1 = 4.8684438037070725  # D1 diagnostic Q8_ref PPL

# Real layer-0 projection shapes and LM head.
PROJ_SHAPES = (("qkv", 3072, 2048), ("o", 2048, 2048), ("gate", 8192, 2048),
               ("up", 8192, 2048), ("down", 2048, 8192), ("lm_head", 128256, 2048))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def git_head() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def gpu_mem_info():
    try:
        fn = getattr(H.hip, "hipMemGetInfo")
        fn.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        fn.restype = ctypes.c_int
        free = ctypes.c_size_t(); total = ctypes.c_size_t()
        if fn(ctypes.byref(free), ctypes.byref(total)) == 0:
            return float(free.value), float(total.value)
    except Exception:
        pass
    return None, None


def env_info() -> dict:
    info = {"gpu_identity": "AMD Radeon RX 6700 XT (gfx1031)", "driver_version": "unknown",
            "runtime_versions": {}, "host_platform": platform.platform(), "python": sys.version.split()[0]}
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "(Get-CimInstance Win32_VideoController | Where-Object {$_.Name -like '*Radeon*'} | Select-Object -First 1).DriverVersion"],
                           capture_output=True, text=True, timeout=20)
        if r.returncode == 0 and r.stdout.strip():
            info["driver_version"] = r.stdout.strip()
    except Exception:
        pass
    try:
        r = subprocess.run([r"C:\Rocm10\bin\hipconfig.bat", "--version"], capture_output=True, text=True, timeout=20)
        out = (r.stdout + r.stderr).strip().splitlines()
        info["runtime_versions"]["hipconfig"] = out[-1].strip() if out else "unknown"
    except Exception:
        info["runtime_versions"]["hipconfig"] = "unknown"
    try:
        r = subprocess.run([r"C:\Rocm10\lib\llvm\bin\clang.exe", "--version"], capture_output=True, text=True, timeout=20)
        out = (r.stdout + r.stderr).strip().splitlines()
        info["runtime_versions"]["compiler"] = out[0].strip() if out else "unknown"
    except Exception:
        info["runtime_versions"]["compiler"] = "unknown"
    info["runtime_versions"]["rocm_root"] = r"C:\Rocm10"
    for label, rel in (("bloodplugs_dll", "build/bloodplugs.dll"),
                       ("production_blob", "src/kernel_blob.blood"),
                       ("production_kernel_source", "kernels/gemm.hip"),
                       ("gemm_hsaco", "build/gemm_gfx1031.hsaco"),
                       ("eval_helper_source", "kernels/int4_eval_ops.hip"),
                       ("eval_helper_hsaco", "build/int4_eval_ops_gfx1031.hsaco")):
        p = ROOT / rel
        info["runtime_versions"][label] = {"path": rel, "sha256": sha256_file(p) if p.exists() else None,
                                          "bytes": p.stat().st_size if p.exists() else None}
    return info


def stats_ms(samples: list[float]) -> dict:
    a = np.asarray(samples, dtype=np.float64)
    return {"samples_ms": [float(x) for x in samples], "median_ms": float(np.median(a)),
            "mean_ms": float(np.mean(a)), "min_ms": float(np.min(a)), "max_ms": float(np.max(a)),
            "std_ms": float(np.std(a)), "spread_pct": float((np.max(a) - np.min(a)) / max(np.median(a), 1e-30) * 100.0)}


def bench_full_forward(model: I4.Int4C8NativeModel, variant: str, ids: list[int]) -> dict:
    ptr = model.logits_q8 if variant == "q8" else model.logits_w4
    for _ in range(PERF_WARMUP):
        model.forward(variant, ids, ptr)
    assert int(QN.lib.bloodplugs_sync()) == 0
    samples = []
    for _ in range(PERF_SAMPLES):
        assert int(QN.lib.bloodplugs_sync()) == 0
        t0 = time.perf_counter()
        model.forward(variant, ids, ptr)
        assert int(QN.lib.bloodplugs_sync()) == 0
        samples.append((time.perf_counter() - t0) * 1000.0)
    out = stats_ms(samples)
    out.update({"variant": variant, "tokens": len(ids),
                "tokens_per_second_median": float(len(ids) / (out["median_ms"] / 1000.0)),
                "warmup": PERF_WARMUP, "samples": PERF_SAMPLES})
    return out


def bench_kernel_i4(model: I4.Int4C8NativeModel, name: str, m: int, n: int, k: int) -> dict:
    wp, ws, wn, wk = model.i4_lm_head if name == "lm_head" else model.i4_w[0][name]
    assert wn == n and wk == k
    dc = model.i4_logits_i32 if name == "lm_head" else model.i4_c_i32
    da = model.i4_a_packed
    ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p()
    H.ck("i4e0", H.hip.hipEventCreate(ctypes.byref(ev0)))
    H.ck("i4e1", H.hip.hipEventCreate(ctypes.byref(ev1)))
    samples = []
    try:
        for _ in range(2):
            rc = int(QN.lib.bloodplugs_dev_gemm_i4(da, wp, dc, m, n, k)); assert rc == 0
        assert int(QN.lib.bloodplugs_sync()) == 0
        for _ in range(KERNEL_BURSTS):
            H.ck("i4r0", H.hip.hipEventRecord(ev0, None))
            for _ in range(KERNEL_INNER):
                rc = int(QN.lib.bloodplugs_dev_gemm_i4(da, wp, dc, m, n, k)); assert rc == 0
            H.ck("i4r1", H.hip.hipEventRecord(ev1, None))
            assert int(QN.lib.bloodplugs_sync()) == 0
            H.ck("i4s", H.hip.hipEventSynchronize(ev1))
            ms = ctypes.c_float(); H.ck("i4el", H.hip.hipEventElapsedTime(ctypes.byref(ms), ev0, ev1))
            samples.append(float(ms.value) / KERNEL_INNER)
    finally:
        H.ck("i4d0", H.hip.hipEventDestroy(ev0)); H.ck("i4d1", H.hip.hipEventDestroy(ev1))
    out = stats_ms(samples)
    ops = 2.0 * m * n * k
    out.update({"name": name, "m": m, "n": n, "k": k,
                "selected_path": I4.selected_i4_path(m, n, k),
                "tops_median": float(ops / (out["median_ms"] * 1e-3) / 1e12),
                "bursts": KERNEL_BURSTS, "inner": KERNEL_INNER})
    return out


def kernel_exactness_checks(log: QN.Log) -> dict:
    rng = np.random.default_rng(20261228)
    checks = []
    shape_list = [(name, 1, n, k) for (name, n, k) in PROJ_SHAPES if name != "lm_head"]
    shape_list += [(name, 128, n, k) for (name, n, k) in PROJ_SHAPES if name != "lm_head"]
    shape_list += [("lm_head", 1, 128256, 2048), ("lm_head", 8, 128256, 2048)]
    all_ok = True
    for name, m, n, k in shape_list:
        a = rng.integers(-8, 8, size=(m, k), dtype=np.int16)
        b = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
        ap = I4.pack_signed_i4(a)
        bp = I4.pack_signed_i4(b)
        da = QN.dalloc(ap.nbytes); QN.dwrite(da, ap)
        db = QN.dalloc(bp.nbytes); QN.dwrite(db, bp)
        dc = QN.dalloc(m * n * 4)
        rc = int(QN.lib.bloodplugs_dev_gemm_i4(da, db, dc, m, n, k))
        assert rc == 0, f"production INT4 gemm rc={rc}"
        assert int(QN.lib.bloodplugs_sync()) == 0
        c = QN.dread(dc, (m, n), np.int32)
        ref = a.astype(np.float64) @ b.astype(np.float64).T
        ref_i = np.rint(ref).astype(np.int64)
        exact = bool(np.array_equal(c.astype(np.int64), ref_i) and np.all(ref == ref_i))
        all_ok &= exact
        rec = {"name": name, "m": m, "n": n, "k": k,
               "selected_path": I4.selected_i4_path(m, n, k),
               "exact": exact, "max_abs_diff_vs_reference": float(np.max(np.abs(c.astype(np.int64) - ref_i))),
               "tolerance": "bit-exact integer equality"}
        checks.append(rec)
        log.line(f"kernel exactness {name} M={m} N={n} K={k}: path={rec['selected_path']} exact={exact}")
        for p in (da, db, dc):
            QN.lib.bloodplugs_dev_free(p)
    return {"checks": checks, "all_exact": bool(all_ok), "count": len(checks)}


def evaluator_probe(model: I4.Int4C8NativeModel, log: QN.Log) -> dict:
    rng = np.random.default_rng(17)
    T, K, N = 16, 2048, 2048
    X = (rng.standard_normal((T, K)) * 0.5).astype(np.float16)
    W = model.deq("blk.0.attn_output.weight")
    wpack, wsc, wq = I4.quantize_rows_symmetric(W)
    axp = QN.dalloc(X.nbytes); QN.dwrite(axp, X)
    cptr = QN.dalloc(T * N * 4)
    model.proj("i4", 0, "o", axp, cptr, T, N, K)
    assert int(QN.lib.bloodplugs_sync()) == 0
    Y_gpu = QN.dread(cptr, (T, N), np.float32)
    act_packed = QN.dread(model.i4_a_packed, (T, K // 2), np.uint8)
    act_sx = QN.dread(model.i4_sx, (T,), np.float32)
    # Host reference for the same protocol.
    Xf = X.astype(np.float32)
    sx = np.where(np.max(np.abs(Xf), axis=1) > 0, np.max(np.abs(Xf), axis=1) / 7.0, 1.0).astype(np.float32)
    qx = np.clip(np.rint(Xf / sx[:, None]), -7, 7).astype(np.int8)
    xpack = I4.pack_signed_i4(qx)
    C_ref = qx.astype(np.float64) @ wq.astype(np.float64).T
    Y_ref = (C_ref * sx[:, None].astype(np.float64) * wsc[None, :].astype(np.float64)).astype(np.float32)
    d = Y_gpu.astype(np.float64) - Y_ref.astype(np.float64)
    max_abs = float(np.max(np.abs(d)))
    rel = float(np.linalg.norm(d) / max(np.linalg.norm(Y_ref.astype(np.float64)), 1e-30))
    passed = max_abs <= QUANT_PROBE_TOL_ABS or rel <= QUANT_PROBE_TOL_REL
    out = {
        "shape": [T, N, K], "layer": 0, "projection": "o",
        "quantize_activation_packed_exact": bool(np.array_equal(act_packed, xpack)),
        "quantize_activation_scale_max_abs_diff": float(np.max(np.abs(act_sx - sx))),
        "output_max_abs_diff": max_abs, "output_rel_rms_diff": rel,
        "tolerances": {"rel_rms": QUANT_PROBE_TOL_REL, "abs": QUANT_PROBE_TOL_ABS},
        "passed": bool(passed),
    }
    log.line(f"evaluator probe layer0/o: packed_exact={out['quantize_activation_packed_exact']} "
             f"max_abs={max_abs:.3g} rel_rms={rel:.3g} passed={passed}")
    for p in (axp, cptr):
        QN.lib.bloodplugs_dev_free(p)
    return out


def quality_check(model: I4.Int4C8NativeModel, ids: list[int], n_windows: int, label: str, log: QN.Log) -> dict:
    t0 = time.time()
    res = V2R.evaluate_quality_v2(model, ids, n_windows, CONTEXT, do_layerwise=False, include_windows=True)
    p = res["perplexity_and_distribution"]; t = res["tail_and_logit"]
    log.line(f"quality {label}: Q8 PPL={p['q8_ppl']:.4f} NLL={p['q8_nll']:.4f}; "
             f"INT4 PPL={p['w4_ppl']:.4f} NLL={p['w4_nll']:.4f}; delta={p['ppl_delta_pct']:+.2f}% "
             f"KL={p['kl_mean']:.5f} top1={p['top1_agreement']*100:.2f}% top5set={p['top5_set_equal']*100:.2f}% "
             f"tailKL={t['tail_kl_mean']:.5f} ({time.time()-t0:.1f}s)")
    return {"label": label, "windows": n_windows, "context": CONTEXT,
            "rows": n_windows * (CONTEXT - 1), "quality": res,
            "eval_seconds": float(time.time() - t0)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--log", default=str(LOG))
    args = ap.parse_args()
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    log = QN.Log(Path(args.log))
    t0 = time.time()
    try:
        log.line("Production INT4 c8 end-to-end model validation and performance benchmark (protocol v1)")
        log.line(f"started {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
        log.line(f"git commit {git_head()}")
        model_path = Path(args.model)
        model_sha = sha256_file(model_path)
        model_bytes = model_path.stat().st_size
        log.line(f"model={model_path} sha256={model_sha} bytes={model_bytes}")
        env = env_info()
        proc = psutil.Process()
        free0, total_gpu = gpu_mem_info()
        rss_before = proc.memory_info().rss / 1e6
        log.line(f"GPU before init: free/total={None if free0 is None else round(free0/1e6,1)}/"
                 f"{None if total_gpu is None else round(total_gpu/1e6,1)} MB")

        t_init = time.time()
        model = I4.Int4C8NativeModel(args.model, log, max_t=CONTEXT)
        init_s = time.time() - t_init
        free_after_model, _ = gpu_mem_info()
        rss_after_model = proc.memory_info().rss / 1e6
        log.line(f"model + INT4 quant/upload ready in {init_s:.1f}s; GPU free={None if free_after_model is None else round(free_after_model/1e6,1)} MB")

        # Numerical correctness.
        kx = kernel_exactness_checks(log)
        probe = evaluator_probe(model, log)
        # Determinism check on 128-token prefix (i4 logits).
        w_ids = json.loads(WIKITEXT_TOKENS.read_text(encoding="utf-8"))["ids"]
        det_ids = [int(x) for x in w_ids[:128]]
        model.forward("i4", det_ids, model.logits_w4)
        d1 = QN.dread(model.logits_w4, (128, QN.VOCAB), np.float32).copy()
        model.forward("i4", det_ids, model.logits_w4)
        d2 = QN.dread(model.logits_w4, (128, QN.VOCAB), np.float32).copy()
        det = {"tokens": 128, "shape": [128, QN.VOCAB], "finite": bool(np.all(np.isfinite(d1))),
               "bit_exact_across_two_runs": bool(np.array_equal(d1, d2)),
               "max_abs_diff": float(np.max(np.abs(d1 - d2)))}
        log.line(f"determinism 128-token i4 forward: finite={det['finite']} bit_exact={det['bit_exact_across_two_runs']}")

        # Quality on WikiText-2 test and D1 regression corpus.
        wt_ids = [int(x) for x in w_ids[:WIKITEXT_WINDOWS * CONTEXT]]
        q_wt = quality_check(model, wt_ids, WIKITEXT_WINDOWS, "wikitext2-test", log)
        d1m = json.loads(D1_MANIFEST.read_text(encoding="utf-8"))
        if sha256_file(D1_INPUT) != d1m["input_file_sha256"]:
            raise RuntimeError("D1 input hash mismatch")
        d1_ids = [int(x) for x in json.loads(D1_INPUT.read_text(encoding="utf-8"))["ids"][:D1_WINDOWS * CONTEXT]]
        q_d1 = quality_check(model, d1_ids, D1_WINDOWS, "d1-tinystories-v2-valid", log)
        d1_q8_expected = Q8_REFERENCE_PPL_D1
        q8_checks = {
            "wikitext2_test_expected_ppl": Q8_REFERENCE_PPL_WIKITEXT2_TEST,
            "wikitext2_test_measured_q8_ppl": q_wt["quality"]["perplexity_and_distribution"]["q8_ppl"],
            "wikitext2_test_rel_diff": abs(q_wt["quality"]["perplexity_and_distribution"]["q8_ppl"] - Q8_REFERENCE_PPL_WIKITEXT2_TEST) / Q8_REFERENCE_PPL_WIKITEXT2_TEST,
            "d1_expected_ppl": d1_q8_expected,
            "d1_measured_q8_ppl": q_d1["quality"]["perplexity_and_distribution"]["q8_ppl"],
            "d1_rel_diff": abs(q_d1["quality"]["perplexity_and_distribution"]["q8_ppl"] - d1_q8_expected) / d1_q8_expected,
        }
        q8_checks["passed"] = bool(q8_checks["wikitext2_test_rel_diff"] <= 0.005 and q8_checks["d1_rel_diff"] <= 0.005)
        log.line(f"Q8 reference consistency: WT2 PPL={q8_checks['wikitext2_test_measured_q8_ppl']:.4f} (expected {Q8_REFERENCE_PPL_WIKITEXT2_TEST}) "
                 f"D1 PPL={q8_checks['d1_measured_q8_ppl']:.4f} (expected {d1_q8_expected:.4f}) passed={q8_checks['passed']}")

        # Performance: full-forward evaluator timing, fixed order per M (Q8 then INT4).
        full_perf = []
        for m in PERF_M:
            ids = [int(x) for x in w_ids[:m]]
            r_q8 = bench_full_forward(model, "q8", ids)
            r_i4 = bench_full_forward(model, "i4", ids)
            full_perf.append({"m": m, "q8": r_q8, "int4_c8": r_i4})
            log.line(f"full-forward M={m}: Q8 median={r_q8['median_ms']:.3f} ms ({r_q8['tokens_per_second_median']:.1f} tok/s) "
                     f"INT4 median={r_i4['median_ms']:.3f} ms ({r_i4['tokens_per_second_median']:.1f} tok/s)")

        # Production INT4 kernel-only timing on real layer-0 projection shapes and LM head.
        kernel_perf = []
        for m in PERF_M:
            rows = []
            for name, n, k in PROJ_SHAPES:
                r = bench_kernel_i4(model, name, m, n, k)
                rows.append(r)
                log.line(f"kernel INT4 {name} M={m} N={n} K={k}: path={r['selected_path']} "
                         f"median={r['median_ms']:.4f} ms ({r['tops_median']:.2f} TOPS)")
            proj_sum = float(sum(r["median_ms"] for r in rows if r["name"] != "lm_head"))
            lm = [r for r in rows if r["name"] == "lm_head"][0]
            kernel_perf.append({"m": m, "rows": rows, "layer0_five_projection_sum_ms": proj_sum,
                                "layers16_projection_stack_ms": proj_sum * 16.0,
                                "lm_head_median_ms": lm["median_ms"]})

        free_end, _ = gpu_mem_info()
        mi = proc.memory_info()
        rss_peak = getattr(mi, "peak_wset", mi.rss) / 1e6
        wt_q = q_wt["quality"]["perplexity_and_distribution"]
        d1_q = q_d1["quality"]["perplexity_and_distribution"]
        q8_logical_bytes = 973_078_528 * 2 + 128_256 * 2048 * 2  # projection fp16 + embedding fp16
        memory = {
            "gpu_total_mb": None if total_gpu is None else total_gpu / 1e6,
            "gpu_free_before_init_mb": None if free0 is None else free0 / 1e6,
            "gpu_free_after_model_mb": None if free_after_model is None else free_after_model / 1e6,
            "gpu_used_after_model_mb": None if (free0 is None or free_after_model is None) else (free0 - free_after_model) / 1e6,
            "gpu_free_after_benchmark_mb": None if free_end is None else free_end / 1e6,
            "system_rss_before_init_mb": rss_before,
            "system_rss_after_model_mb": rss_after_model,
            "system_peak_working_set_mb": rss_peak,
            "logical_int4_candidate_weight_bytes": model.i4_bytes,
            "logical_q8_reference_weight_bytes": q8_logical_bytes,
            "embedding_lookup_note": "Token embedding lookup table remains the Q8_0-dequantised FP16 reference table (also used by the reference path); tied LM head is separately quantised to packed INT4 + fp32 row scales.",
            "harness_note": "Measured GPU/system memory includes the Q8 reference weights and logits buffers coexisting with the INT4 weights because this evaluator computes reference-vs-candidate metrics in one process; it is not a minimal production inference footprint. INT4 candidate logical weights are reported separately.",
        }
        report = {
            "format": "bloodplugs.production-int4-c8-benchmark-report",
            "schema_version": 1,
            "protocol": I4.PROTOCOL_NAME,
            "protocol_version": I4.PROTOCOL_VERSION,
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "phase": "Production INT4 c8: End-to-End Model Validation and Performance Qualification (protocol v1 baseline)",
            "model": {"name": "Llama 3.2 1B Instruct Q8_0", "path": str(model_path), "sha256": model_sha,
                      "bytes": model_bytes, "weight_quant": "Q8_0", "architecture": "16 layers, hidden 2048, FFN 8192, 32 heads / 8 KV, head_dim 64, vocab 128256"},
            "protocol_definition": {
                "reference_path": "Q8_0-dequantised FP16 projections and LM head via validated native evaluator (bloodplugs_dev_gemm_f16); same attention/norm/RoPE/softmax/residual/LM-head stack.",
                "candidate_path": "Unchanged production INT4 engine via bloodplugs_dev_gemm_i4 (production dispatch: c8/8x8/8x4/GEMV/control selected by existing library policy) for all 16 layers QKV/O/Gate/Up/Down and LM head; evaluator-only quantise/dequant helpers in kernels/int4_eval_ops.hip.",
                "quantisation": "Symmetric signed INT4, per-output-row weight scale sw[n]=max_k|W[n,k]|/7, dynamic per-token activation scale sx[t]=max_k|X[t,k]|/7, round-to-nearest-even clip [-7,7], packed signed two's-complement nibbles low=even k high=odd k; C_i32=qx@qw^T exact production INT4 engine; Y_f32=C_i32*sx[t]*sw[n].",
                "quantisation_calibration": "None (data-free weight scales, dynamic per-token activation scales computed each projection/forward; protocol v1 baseline).",
                "boundary": "Projections (QKV/O/Gate/Up/Down) and LM head use INT4 c8 path; token embedding lookup remains Q8_0-dequantised FP16; attention QK/PV, RMSNorm, RoPE, causal softmax, SiLU*mul, residual add and logit stats are the same FP16/FP32 evaluator operations as the Q8 reference.",
                "corpora": {"primary": "WikiText-2 test: 16 x 2048 windows = 32,752 predicted rows", "regression": "D1 TinyStoriesV2-GPT4-valid: 8 x 2048 windows = 16,376 predicted rows; diagnostic/regression corpus, inspected and not blind confirmation"},
                "performance_protocol": f"Full-forward evaluator wall-clock timing: {PERF_WARMUP} warmups + {PERF_SAMPLES} sequential samples per M, raw samples retained, sync before/after; fixed order Q8 then INT4 per M. Kernel-only production INT4 timing: {KERNEL_BURSTS} bursts x {KERNEL_INNER} launches, median; hipEventElapsedTime. Single GPU, no competing workloads.",
                "d2_policy": "D2 (Databricks Dolly 15k) remains sealed and unevaluated; not opened or used by this benchmark.",
            },
            "production_unchanged": {
                "int4_c8_blob": True, "kernel_blob_sha256": env["runtime_versions"]["production_blob"]["sha256"],
                "kernel_source_sha256": env["runtime_versions"]["production_kernel_source"]["sha256"],
                "w4a16_blob": True, "w4a16_selector": True, "planner_defaults": True, "format": True,
                "note": "No production kernels, blobs, selectors, formats, planner defaults or quantisation parameters modified; evaluator helper kernels are isolated in kernels/int4_eval_ops.hip and not embedded in the production blob.",
            },
            "numerical_correctness": {
                "production_kernel_exactness": kx,
                "evaluator_quant_dequant_probe": probe,
                "logit_determinism": det,
                "q8_reference_consistency": q8_checks,
                "all_passed": bool(kx["all_exact"] and probe["passed"] and det["bit_exact_across_two_runs"] and q8_checks["passed"]),
            },
            "quality": {"wikitext2-test": q_wt, "d1-tinystories-v2-valid": q_d1},
            "performance": {
                "full_forward": full_perf,
                "kernel_projection_shapes": kernel_perf,
                "protocol": {"warmup": PERF_WARMUP, "samples": PERF_SAMPLES, "kernel_bursts": KERNEL_BURSTS,
                             "kernel_inner": KERNEL_INNER, "timing_note": "Host wall-clock full-forward in the evaluator includes Python orchestration and all helper kernels; kernel-only rows isolate the unchanged production INT4 GEMM/GEMV call."},
            },
            "memory": memory,
            "environment": env,
            "provenance": {
                "script": "tests/int4_c8_bench.py", "evaluator_model": "tests/int4_c8_model.py",
                "helper_kernels": "kernels/int4_eval_ops.hip", "git_commit": git_head(),
                "protocol_frozen_before_run": True,
            },
        }
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        log.line(f"wrote report {args.report}; total wall {time.time()-t0:.1f}s")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
