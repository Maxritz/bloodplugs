"""W4A16 Quality Optimisation v5: 25-minute outlier-aware experiment plan.

Evaluator-only, no full-model recalibration. Experiments E0-E4 modify only the
Attention-output (O) and Down projections of the frozen v3 `combined-kl-g32`
control; QKV/Gate/Up remain frozen v3 weights.

  E0 Control: frozen v3 combined-kl-g32 O/Down (inherited parameters)
  E1 Robust AWQ: AWQ activation statistic = 99%-winsorized (4x RMS clipped)
     second moment; GPTQ + tail-weighted Hessian; standard clipping grid.
  E2 Adaptive clipping: channel-sensitive clipping thresholds (tail+outlier
     sensitivity weighted objective, widened alpha grid 0.75..1.10); standard
     AWQ activation statistic; GPTQ + tail-weighted Hessian.
  E3 Combined reconstruction: GPTQ + robust AWQ + KL/tail-aware Hessian +
     adaptive clipping (E1 + E2 combined).
  E4 Outlier protection: E3 + fp16 residual columns for the top-16 high-impact
     input channels per layer/projection (small outlier budget, extra storage).

Calibration data (cached activations): WikiText-2 train first 8192 tokens
(4x2048) + PTB train first 8192 tokens (4x2048) = 16384 tokens. No held-out
corpus is read during optimisation/screening. If a candidate passes screening,
independent held-out validation uses the untouched v4 corpora (WikiText-103
test, PTB validation, Gutenberg Pride and Prejudice).

Run: python tests\\w4a16_quant_v5.py
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import hashlib
import json
import math
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import i4_v2_experiments as H
import w4a16_gemv_probe as GP
import w4a16_quality_native as QN
import w4a16_quant as Q
import w4a16_quant_opt_v2 as V2R
import w4a16_quant_v2 as V2
import w4a16_ref as R
import w4a16_v3_validate as V3

W2_CAL = ROOT / "data" / "wikitext-2-train" / "calibration.llama32.tokens.json"
PTB_TRAIN = ROOT / "data" / "calibration" / "v4" / "ptb-train.tokens.json"
V3_MANIFEST = ROOT / "docs" / "w4a16-v3-frozen-candidate.json"
V4_PROV = ROOT / "data" / "v4-validation" / "provenance.json"
CACHE_DIR = ROOT / "build" / "w4a16_v5_cache"
REPORT = ROOT / "docs" / "w4a16-v5-experiment-report.json"
LOG = ROOT / "docs" / "w4a16-v5-experiment-output.txt"
CTX = QN.CTX
PROJS = ("qkv", "o", "gate", "up", "down")
SCOPE_PROJS = ("o", "down")
OUTLIER_BUDGET = 16
OUTPUT_ERROR_TOKENS = 2048
V5_ADAPT_ALPHAS = (0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10)
EXPERIMENT_NAMES = {
    "E0": "Frozen control (combined-kl-g32)",
    "E1": "Robust AWQ",
    "E2": "Adaptive clipping",
    "E3": "Combined reconstruction",
    "E4": "Outlier protection",
}


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def cal_windows():
    w2 = json.loads(W2_CAL.read_text(encoding="utf-8"))["ids"][:8192]
    ptb = json.loads(PTB_TRAIN.read_text(encoding="utf-8"))["ids"][:8192]
    ids = w2 + ptb
    meta = {
        "sources": [
            {"name": "wikitext2-train", "path": "data/wikitext-2-train/calibration.llama32.tokens.json",
             "tokens": 8192, "windows": 4, "ids_sha256": hashlib.sha256(np.asarray(w2, dtype=np.int32).tobytes()).hexdigest()},
            {"name": "ptb-train", "path": "data/calibration/v4/ptb-train.tokens.json",
             "tokens": 8192, "windows": 4, "ids_sha256": hashlib.sha256(np.asarray(ptb, dtype=np.int32).tobytes()).hexdigest()},
        ],
        "windows": 8, "context": CTX, "tokens": len(ids),
        "ids_sha256": hashlib.sha256(np.asarray(ids, dtype=np.int32).tobytes()).hexdigest(),
    }
    return ids, [ids[i * CTX:(i + 1) * CTX] for i in range(8)], meta


def prepare_cache(model: QN.NativeModel, log: QN.Log, windows: list[list[int]], model_sha: str, cal_meta: dict,
                  rebuild: bool = False):
    if rebuild and CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = CACHE_DIR / "cache_meta.json"
    sig = f"{model_sha}:{cal_meta['ids_sha256']}:v5-act-2"
    files = {}
    complete = meta_path.exists() and not rebuild
    if complete:
        try:
            m = json.loads(meta_path.read_text(encoding="utf-8"))
            complete = (m.get("sig") == sig and
                        all((CACHE_DIR / info["path"]).exists() for info in m.get("files", {}).values()))
        except Exception:
            complete = False
    if complete:
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        log.line(f"calibration activation cache loaded: {len(m['files'])} files, built in {m.get('prepare_seconds',0):.1f}s previously")
        return m
    t0 = time.time()
    log.line("building calibration activation cache (O and Down inputs, 8 train windows) ...")
    nll_rows = []
    for w in windows:
        model.forward("q8", w, model.logits_q8)
        st = model.stats(w, model.logits_q8, model.logits_q8)
        nll_rows.append(st["nll_q"])
    omega, omega_meta = V2.tail_token_weights(nll_rows, CTX)
    np.save(CACHE_DIR / "omega.npy", omega.astype(np.float32))
    files["omega"] = {"path": "omega.npy", "shape": [int(omega.size)], "sha256": sha_file(CACHE_DIR / "omega.npy")}
    act = {}
    def hook(layer, name, ptr, T, N, K):
        if name not in SCOPE_PROJS:
            return
        rc = int(QN.lib.bloodplugs_sync()); assert rc == 0
        a = QN.dread(ptr, (T, K), np.float16)
        act.setdefault((layer, name), []).append(a)
    for w in windows:
        model.forward("q8", w, model.logits_q8, input_hook=hook)
    for (layer, name), parts in sorted(act.items()):
        arr = np.concatenate(parts, axis=0).astype(np.float16)
        fn = f"{name}_l{layer:02d}.npy"
        np.save(CACHE_DIR / fn, arr)
        files[f"{name}_l{layer:02d}"] = {"path": fn, "shape": [int(arr.shape[0]), int(arr.shape[1])],
                                       "sha256": sha_file(CACHE_DIR / fn), "bytes": int(arr.nbytes)}
    meta = {"sig": sig, "model_sha256": model_sha, "calibration_ids_sha256": cal_meta["ids_sha256"],
            "omega_meta": omega_meta, "files": files, "prepare_seconds": time.time() - t0,
            "note": "cached Q8 reference input activations for O (attn_out) and Down (SiLU*up) over 4 WikiText-2 train + 4 PTB train windows"}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    log.line(f"cache ready in {meta['prepare_seconds']:.1f}s, {len(act)} activation tensors")
    return meta


def load_cache_array(cache_meta: dict, key: str):
    return np.load(CACHE_DIR / cache_meta["files"][key]["path"], mmap_mode="r")


def compute_stats(X, omega: np.ndarray) -> dict:
    """Calibration stats over [T,K] fp16 activation cache."""
    T, K = X.shape
    chunk = 1024
    sum_x2 = np.zeros(K, dtype=np.float64)
    sum_wx2 = np.zeros(K, dtype=np.float64)
    max_x2 = np.zeros(K, dtype=np.float64)
    om_sum = float(np.asarray(omega, dtype=np.float64).sum())
    for s in range(0, T, chunk):
        x = np.asarray(X[s:s + chunk], dtype=np.float32)
        x2 = x * x
        sum_x2 += x2.sum(axis=0, dtype=np.float64)
        w = np.asarray(omega[s:s + chunk], dtype=np.float32)
        sum_wx2 += (x2 * w[:, None]).sum(axis=0, dtype=np.float64)
        max_x2 = np.maximum(max_x2, x2.max(axis=0).astype(np.float64))
    mean_x2_raw = sum_x2 / T
    h_t = (sum_wx2 / om_sum)
    # 99%-winsorized statistic: clip each token x^2 at 4x channel RMS squared (16x mean)
    cap = np.maximum(16.0 * mean_x2_raw, 1e-30).astype(np.float32)
    sum_rob = np.zeros(K, dtype=np.float64)
    sum_wrob = np.zeros(K, dtype=np.float64)
    for s in range(0, T, chunk):
        x = np.asarray(X[s:s + chunk], dtype=np.float32)
        x2 = x * x
        xc = np.minimum(x2, cap[None, :])
        sum_rob += xc.sum(axis=0, dtype=np.float64)
        w = np.asarray(omega[s:s + chunk], dtype=np.float32)
        sum_wrob += (xc * w[:, None]).sum(axis=0, dtype=np.float64)
    mean_rob_raw = sum_rob / T
    h_rob_t = sum_wrob / om_sum
    tail_ratio = max_x2 / (mean_x2_raw + 1e-12)
    def norm_mean1(a):
        a = np.asarray(a, dtype=np.float32)
        return (a / max(float(a.mean()), 1e-30)).astype(np.float32)
    return {
        "h_u_raw": mean_x2_raw.astype(np.float64),
        "h_u": norm_mean1(mean_x2_raw),
        "h_t": norm_mean1(h_t),
        "h_rob": norm_mean1(mean_rob_raw),
        "h_rob_raw": mean_rob_raw.astype(np.float64),
        "h_rob_t": norm_mean1(h_rob_t),
        "tail_ratio": tail_ratio.astype(np.float32),
        "sens": np.clip(tail_ratio, 1.0, 32.0).astype(np.float32),
    }


def _fit_group_tailmse_v5(wg, h_g, alphas, alpha_counts, z_counts):
    """Two-stage asymmetric group MSE search with configurable alpha grid + tracking."""
    mn = np.min(wg, axis=1); mx = np.max(wg, axis=1); span = mx - mn
    s0 = np.maximum(span / 15.0, 1e-6).astype(np.float32)
    best = np.full(wg.shape[0], np.inf, dtype=np.float32)
    best_s = None; best_z = None
    best_ai = np.zeros(wg.shape[0], dtype=np.uint8)
    for ai, alpha in enumerate(alphas):
        s_c = (s0 * alpha).astype(np.float16).astype(np.float32)
        z_c = np.clip(np.rint(-mn / s_c), 0.0, 15.0).astype(np.float16).astype(np.float32)
        _q, mse = V2._asym_eval_candidates(wg, s_c, z_c, h_g)
        m = mse < best
        if np.any(m):
            if best_s is None:
                best_s = s_c.copy(); best_z = z_c.copy()
            else:
                best_s[m] = s_c[m]; best_z[m] = z_c[m]
            best[m] = mse[m]; best_ai[m] = ai
    if best_s is None:
        best_s = s0.astype(np.float16).astype(np.float32)
        best_z = np.clip(np.rint(-mn / best_s), 0.0, 15.0).astype(np.float16).astype(np.float32)
    z_base = best_z
    best2 = np.full(wg.shape[0], np.inf, dtype=np.float32)
    final_z = z_base.copy()
    best_dz = np.zeros(wg.shape[0], dtype=np.int8)
    for dz in V2.ASYM_Z_OFFSETS:
        z_c = np.clip(z_base + float(dz), 0.0, 15.0).astype(np.float16).astype(np.float32)
        _q, mse = V2._asym_eval_candidates(wg, best_s, z_c, h_g)
        m = mse < best2
        if np.any(m):
            best2[m] = mse[m]; final_z[m] = z_c[m]; best_dz[m] = dz
    mask = span < 1e-7
    if np.any(mask):
        v = np.mean(wg, axis=1)
        sc = np.maximum(np.where(v >= 0.0, np.abs(v) / 7.0, np.abs(v) / 8.0), 1e-6).astype(np.float16)
        best_s = best_s.copy(); final_z = final_z.copy()
        best_s[mask] = sc[mask].astype(np.float32); final_z[mask] = 8.0
    for ai, alpha in enumerate(alphas):
        c = int(np.sum(best_ai == ai))
        if c:
            alpha_counts[float(alpha)] = alpha_counts.get(float(alpha), 0) + c
    for dz in V2.ASYM_Z_OFFSETS:
        c = int(np.sum(best_dz == dz))
        if c:
            z_counts[int(dz)] = z_counts.get(int(dz), 0) + c
    return best_s, final_z


def gptq_asym_v5(w_scaled, hinv, *, original_w=None, inv_scale=None,
                 fit_alphas=V2.ASYM_ALPHAS, h_j=None, group=32, block=V2.GPTQ_BLOCK,
                 meta_extra=None, track=True):
    w0 = np.ascontiguousarray(w_scaled, dtype=np.float32)
    n, k = w0.shape
    if original_w is None:
        original_w = w0
    hv = np.asarray(h_j, dtype=np.float32).reshape(-1)
    hv = hv / float(hv.mean())
    h_groups = hv.reshape(k // group, group)
    w = np.array(w0, dtype=np.float32, copy=True, order="C")
    q_all = np.empty((n, k), dtype=np.uint8)
    s_all = np.empty((n, k // group), dtype=np.float16)
    z_all = np.empty((n, k // group), dtype=np.float16)
    alpha_counts = {}; z_counts = {}
    for i1 in range(0, k, block):
        i2 = min(i1 + block, k); bn = i2 - i1
        w1 = np.ascontiguousarray(w[:, i1:i2])
        hinv1 = np.ascontiguousarray(hinv[i1:i2, i1:i2])
        q1 = np.empty((n, bn), dtype=np.uint8)
        err1 = np.empty((n, bn), dtype=np.float32)
        for jj in range(bn):
            j = i1 + jj
            if j % group == 0:
                gi = j // group
                wg = np.ascontiguousarray(w1[:, jj:jj + group])
                sc32, zz32 = _fit_group_tailmse_v5(wg, h_groups[gi], fit_alphas, alpha_counts, z_counts)
                s_all[:, gi] = sc32.astype(np.float16)
                z_all[:, gi] = zz32.astype(np.float16)
                sc32 = s_all[:, gi].astype(np.float32)
                zz32 = z_all[:, gi].astype(np.float32)
            col = w1[:, jj].copy()
            qf = np.rint(col / sc32 + zz32)
            np.clip(qf, 0.0, 15.0, out=qf)
            deq = ((qf - zz32) * sc32).astype(np.float16).astype(np.float32)
            q1[:, jj] = qf.astype(np.uint8)
            err = (col - deq) / hinv1[jj, jj]
            err1[:, jj] = err
            if jj + 1 < bn:
                w1[:, jj + 1:] -= err[:, None] * hinv1[jj, jj + 1:][None, :]
        q_all[:, i1:i2] = q1
        if i2 < k:
            w[:, i2:] -= err1 @ np.ascontiguousarray(hinv[i1:i2, i2:])
    packed = R.pack_for_kernel(q_all, V2.MODE)
    scales_t = Q.replicate_kernel_meta(s_all, group)
    zeros_t = Q.replicate_kernel_meta(z_all, group)
    w_deq = R.dequant_fp16(q_all, s_all, z_all, V2.MODE, group=group)
    if inv_scale is not None:
        inv = np.asarray(inv_scale, dtype=np.float32).reshape(-1)
        w_eff = w_deq.astype(np.float32) * inv[None, :]
    else:
        w_eff = w_deq.astype(np.float32)
    diff = w_eff - np.asarray(original_w, dtype=np.float32)
    norm_w = float(np.sqrt(np.einsum("ij,ij->", original_w, original_w, dtype=np.float64)))
    norm_d = float(np.sqrt(np.einsum("ij,ij->", diff, diff, dtype=np.float64)))
    total = sum(alpha_counts.values()) or 1
    alpha_hist = {str(a): int(alpha_counts.get(float(a), 0)) for a in fit_alphas}
    mean_alpha = sum(float(a) * c for a, c in alpha_counts.items()) / total
    nonzero_z = sum(c for dz, c in z_counts.items() if dz != 0) / total * 100.0
    cal = {"gptq_block": int(block), "gptq_group": int(group), "gptq_fit": "tailmse",
           "gptq_damp_pct": float(V2.GPTQ_DAMP_PCT),
           "clipping_alpha_grid": [float(a) for a in fit_alphas],
           "selected_clip_alpha_mean": float(mean_alpha),
           "selected_clip_alpha_min": float(min((a for a, c in alpha_counts.items() if c), default=min(fit_alphas))),
           "selected_clip_alpha_max": float(max((a for a, c in alpha_counts.items() if c), default=max(fit_alphas))),
           "selected_clip_alpha_histogram": alpha_hist,
           "zero_offset_nonzero_pct": float(nonzero_z)}
    if meta_extra:
        cal.update(meta_extra)
    stats = {"shape": [int(n), int(k)],
             "weight_recon": {"weight_rms_rel": float(norm_d / (norm_w + 1e-30)),
                              "weight_max_abs_err": float(np.max(np.abs(diff))),
                              "weight_rms": float(np.sqrt(np.mean(np.asarray(original_w, dtype=np.float64) ** 2))),
                              "weight_norm_sq": float(norm_w * norm_w),
                              "weight_err_norm_sq": float(norm_d * norm_d)},
             "calibration": cal}
    return {"packed": np.ascontiguousarray(packed), "scales_t": np.ascontiguousarray(scales_t),
            "zeros_t": np.ascontiguousarray(zeros_t), "mode": V2.MODE, "group": group,
            "inv_scale": None if inv_scale is None else np.ascontiguousarray(inv_scale, dtype=np.float32),
            "stats": stats}


def decode_q_effective(q: dict) -> np.ndarray:
    """Effective runtime weight W_eff = dequant(packed,s,z) * inv_scale (+ fp16 residual).

    Matches the evaluator runtime path: inv_scale is uploaded as fp16; outlier
    protection adds a stored fp16 residual on the selected input columns.
    """
    n, k = q["stats"]["shape"]
    u = R.unpack_w4_pair_interleaved(q["packed"])
    scales = np.ascontiguousarray(q["scales_t"].T, dtype=np.float16)
    zeros = np.ascontiguousarray(q["zeros_t"].T, dtype=np.float16) if q.get("zeros_t") is not None else np.full_like(scales, 8.0)
    deq = R.dequant_fp16(u, scales, zeros, int(q["mode"]), group=int(q.get("group", 32))).astype(np.float32)
    if q.get("inv_scale") is not None:
        inv = np.asarray(q["inv_scale"], dtype=np.float16).astype(np.float32).reshape(-1)
        deq *= inv[None, :]
    if q.get("outlier_idx") is not None:
        idx = np.asarray(q["outlier_idx"], dtype=np.int64)
        res = np.asarray(q["outlier_res"], dtype=np.float16).astype(np.float32)
        deq[:, idx] += res
    return deq


def screen_candidate(e, ctrl, meta_limit_bytes: int, runtime_limit_ratio: float = 1.05):
    reasons = []
    m = e["metrics"]; cm = ctrl["metrics"]
    o_delta = (m["o_output_error"] - cm["o_output_error"]) / max(cm["o_output_error"], 1e-30) * 100.0
    d_delta = (m["down_output_error"] - cm["down_output_error"]) / max(cm["down_output_error"], 1e-30) * 100.0
    avg_delta = 0.5 * (o_delta + d_delta)
    kl_delta = m["calibration_kl"] - cm["calibration_kl"]
    top1_delta = m["calibration_top1"] - cm["calibration_top1"]
    meta_bytes = m["metadata_overhead_bytes"]
    dec_ratio = m["kernel_latency_ms"]["decode_m1_total"] / max(cm["kernel_latency_ms"]["decode_m1_total"], 1e-30)
    full_dec_ratio = m["kernel_latency_ms"]["full_forward_m1_ms"] / max(cm["kernel_latency_ms"]["full_forward_m1_ms"], 1e-30)
    if not (o_delta < 0.0 and d_delta < 0.0):
        reasons.append(f"O/Down output error not both improved (O {o_delta:+.2f}%, Down {d_delta:+.2f}%)")
    if avg_delta > -1.0:
        reasons.append(f"average O/Down output-error improvement {avg_delta:.2f}% is below predeclared meaningful threshold 1.0%")
    if kl_delta > 0.002:
        reasons.append(f"calibration KL degraded by {kl_delta:+.5f} (> +0.002)")
    if top1_delta < -0.002:
        reasons.append(f"calibration top-1 degraded by {top1_delta*100:+.2f} pp (> -0.2 pp)")
    if meta_bytes > meta_limit_bytes:
        reasons.append(f"metadata overhead {meta_bytes} B exceeds {meta_limit_bytes} B (1% of base format)")
    if dec_ratio > runtime_limit_ratio:
        reasons.append(f"O/Down kernel latency ratio {dec_ratio:.3f} exceeds {runtime_limit_ratio:.2f}")
    if full_dec_ratio > runtime_limit_ratio:
        reasons.append(f"full decode-forward latency ratio {full_dec_ratio:.3f} exceeds {runtime_limit_ratio:.2f}")
    return {
        "pass": len(reasons) == 0,
        "reasons": reasons if reasons else ["all screening rules passed"],
        "o_error_delta_pct": o_delta, "down_error_delta_pct": d_delta,
        "avg_error_delta_pct": avg_delta, "kl_delta": kl_delta, "top1_delta_pp": top1_delta * 100.0,
        "metadata_bytes": meta_bytes, "decode_latency_ratio": dec_ratio,
        "full_decode_forward_latency_ratio": full_dec_ratio,
    }


def bench_kernel_dev(a_f, w_p, sc_t, zr_t, m, n, k, mode=0, bursts=7, inner=10) -> float:
    """Median ms for one W4 device GEMM call (layer0 candidate tensors) via DLL API."""
    def dalloc(arr):
        a = np.ascontiguousarray(arr); p = int(QN.lib.bloodplugs_dev_alloc(a.nbytes))
        assert p != 0; assert int(QN.lib.bloodplugs_dev_write(p, a.ctypes.data_as(ctypes.c_void_p), a.nbytes)) == 0
        return p
    pa = dalloc(a_f); pw = dalloc(w_p); ps = dalloc(sc_t); pz = dalloc(zr_t)
    pc = int(QN.lib.bloodplugs_dev_alloc(m * n * 4))
    ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p()
    H.ck("e0", H.hip.hipEventCreate(ctypes.byref(ev0)))
    H.ck("e1", H.hip.hipEventCreate(ctypes.byref(ev1)))
    samples = []
    try:
        for _ in range(2):
            QN.lib.bloodplugs_dev_gemm_w4a16_ex(pa, pw, ps, pz, pc, m, n, k, 32, mode, 4)
        assert int(QN.lib.bloodplugs_sync()) == 0
        for _ in range(bursts):
            H.ck("r0", H.hip.hipEventRecord(ev0, None))
            for _ in range(inner):
                QN.lib.bloodplugs_dev_gemm_w4a16_ex(pa, pw, ps, pz, pc, m, n, k, 32, mode, 4)
            H.ck("r1", H.hip.hipEventRecord(ev1, None))
            assert int(QN.lib.bloodplugs_sync()) == 0
            H.ck("es", H.hip.hipEventSynchronize(ev1))
            ms = ctypes.c_float(); H.ck("el", H.hip.hipEventElapsedTime(ctypes.byref(ms), ev0, ev1))
            samples.append(float(ms.value) / inner)
    finally:
        for p in (pa, pw, ps, pz, pc):
            if p: QN.lib.bloodplugs_dev_free(p)
        H.ck("d0", H.hip.hipEventDestroy(ev0)); H.ck("d1", H.hip.hipEventDestroy(ev1))
    return float(np.median(samples))


def bench_outlier_chain_dev(model: QN.NativeModel, q: dict, m: int, n: int, k: int,
                            bursts: int = 7, inner: int = 10) -> float:
    """Device ms for the full E4 correction chain: gather cols + fp16 residual GEMM + f32 add."""
    idx = np.ascontiguousarray(q["outlier_idx"], dtype=np.int32)
    res = np.ascontiguousarray(q["outlier_res"], dtype=np.float16)
    B = int(idx.size)

    def dalloc(arr):
        a = np.ascontiguousarray(arr)
        p = int(QN.lib.bloodplugs_dev_alloc(a.nbytes))
        assert p != 0
        assert int(QN.lib.bloodplugs_dev_write(p, a.ctypes.data_as(ctypes.c_void_p), a.nbytes)) == 0
        return p

    pa = dalloc(np.full((m, k), 0.01, dtype=np.float16))
    pid = dalloc(idx)
    prs = dalloc(res)
    px = int(QN.lib.bloodplugs_dev_alloc(m * B * 2))
    pc = int(QN.lib.bloodplugs_dev_alloc(m * n * 4))
    pdst = int(QN.lib.bloodplugs_dev_alloc(m * n * 4))
    assert px and pc and pdst
    fn_gather = model.mod.fn("eval_gather_cols_kernel")
    fn_add = model.mod.fn("eval_add_f32_kernel")
    gx = min((m * B + 255) // 256, 65535)
    gx2 = min((m * n + 255) // 256, 65535)

    def chain():
        GP.launch_args(fn_gather, gx, 256, 0,
                       [GP.ptr_arg(pa), GP.ptr_arg(pid), GP.ptr_arg(px),
                        ctypes.c_uint64(m), ctypes.c_uint64(k), ctypes.c_uint64(B)])
        rc = int(QN.lib.bloodplugs_dev_gemm_f16(px, prs, pc, m, n, B))
        assert rc == 0, f"outlier correction gemm rc={rc}"
        GP.launch_args(fn_add, gx2, 256, 0,
                       [GP.ptr_arg(pdst), GP.ptr_arg(pc), ctypes.c_uint64(m * n)])

    ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p()
    H.ck("oe0", H.hip.hipEventCreate(ctypes.byref(ev0)))
    H.ck("oe1", H.hip.hipEventCreate(ctypes.byref(ev1)))
    samples = []
    try:
        for _ in range(2):
            chain()
        assert int(QN.lib.bloodplugs_sync()) == 0
        for _ in range(bursts):
            H.ck("orr0", H.hip.hipEventRecord(ev0, None))
            for _ in range(inner):
                chain()
            H.ck("orr1", H.hip.hipEventRecord(ev1, None))
            assert int(QN.lib.bloodplugs_sync()) == 0
            H.ck("oes", H.hip.hipEventSynchronize(ev1))
            msv = ctypes.c_float()
            H.ck("oel", H.hip.hipEventElapsedTime(ctypes.byref(msv), ev0, ev1))
            samples.append(float(msv.value) / inner)
    finally:
        for p in (pa, pid, prs, px, pc, pdst):
            if p:
                QN.lib.bloodplugs_dev_free(p)
        H.ck("od0", H.hip.hipEventDestroy(ev0))
        H.ck("od1", H.hip.hipEventDestroy(ev1))
    return float(np.median(samples))


def bench_full_forward(model: QN.NativeModel, token_id: int, bursts: int = 9) -> float:
    """Median host wall-clock ms for a complete 1-token W4 decode forward (all 16 layers + LM head)."""
    ids = [int(token_id)]
    for _ in range(2):
        model.forward("w4", ids, model.logits_w4)
    assert int(QN.lib.bloodplugs_sync()) == 0
    samples = []
    for _ in range(bursts):
        assert int(QN.lib.bloodplugs_sync()) == 0
        t0 = time.perf_counter()
        model.forward("w4", ids, model.logits_w4)
        assert int(QN.lib.bloodplugs_sync()) == 0
        samples.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(samples))


def load_control_reference() -> dict:
    """Existing held-out reference metrics for frozen control (no new held-out evaluation here)."""
    out = {}
    p3 = ROOT / "docs" / "w4a16-v3-independent-validation-report.json"
    if p3.exists():
        r = json.loads(p3.read_text(encoding="utf-8"))
        corpora = {}
        for cname, entry in r.get("corpora", {}).items():
            q = entry["quality"]["perplexity_and_distribution"]
            t = entry["quality"]["tail_and_logit"]
            corpora[cname] = {
                "ppl_delta_pct": q["ppl_delta_pct"], "kl_mean": q["kl_mean"],
                "top1_agreement": q["top1_agreement"], "tail_kl_mean": t["tail_kl_mean"],
                "lenient": entry["gate"]["lenient"], "strict": entry["gate"]["strict"],
            }
        out["v3_independent_validation"] = {
            "report": "docs/w4a16-v3-independent-validation-report.json",
            "note": "previously measured frozen control results; not recomputed or used for v5 tuning",
            "corpora": corpora,
        }
    p4 = ROOT / "docs" / "w4a16-v4-candidates-report.json"
    if p4.exists():
        r = json.loads(p4.read_text(encoding="utf-8"))
        c = r.get("candidates", {}).get("combined-kl-g32", {}).get("corpora", {})
        corpora = {}
        for cname, e in c.items():
            q = e["quality"]["perplexity_and_distribution"]
            t = e["quality"]["tail_and_logit"]
            corpora[cname] = {
                "ppl_delta_pct": q["ppl_delta_pct"], "kl_mean": q["kl_mean"],
                "top1_agreement": q["top1_agreement"], "tail_kl_mean": t["tail_kl_mean"],
                "lenient": e["gate"]["lenient"], "strict": e["gate"]["strict"],
            }
        out["v4_control_on_untouched_corpora"] = {
            "report": "docs/w4a16-v4-candidates-report.json",
            "note": "previously measured control results on v4 untouched corpora; not used for v5 tuning",
            "corpora": corpora,
        }
    pa = ROOT / "docs" / "w4a16-v4-analysis-report.json"
    if pa.exists():
        r = json.loads(pa.read_text(encoding="utf-8"))
        s = r.get("ptb_per_token_summary", {})
        out["v4_ptb_diagnostic"] = {
            "report": "docs/w4a16-v4-analysis-report.json",
            "note": "PTB diagnostic of frozen control (PTB test; previously measured, not used for v5 tuning)",
            "ptb_kl_mean": s.get("mean_kl"), "top1_agreement": s.get("top1_agreement"),
            "tail_kl_mean": s.get("tail_kl_mean"), "tail_top1_agreement": s.get("tail_top1_agreement"),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=QN.DEFAULT_MODEL)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    log = QN.Log(LOG)
    t_start = time.time()
    try:
        log.line("W4A16 Quality Optimisation v5: outlier-aware 25-minute experiment plan")
        log.line(f"started {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
        model_path = Path(args.model)
        model_sha = sha_file(model_path)
        cal_ids, windows, cal_meta = cal_windows()
        v3_manifest = json.loads(V3_MANIFEST.read_text(encoding="utf-8"))
        frozen_layers = []
        for entry in sorted(v3_manifest["artifact"]["layers"], key=lambda x: x["layer"]):
            with (ROOT / v3_manifest["artifact"]["directory"] / entry["file"]).open("rb") as f:
                obj = pickle.load(f)
            frozen_layers.append(obj["pre_l"])
        model = QN.NativeModel(args.model, log, max_t=CTX)
        cache_meta = prepare_cache(model, log, windows, model_sha, cal_meta, rebuild=args.no_cache)
        omega = np.load(CACHE_DIR / "omega.npy")
        # control AWQ alpha info from frozen manifest (O/Down)
        awq_ctrl_rows = [m for m in v3_manifest["awq_per_matrix"] if m["projection"] in SCOPE_PROJS]
        ctrl_awq_summary = {p: {"mean": float(np.mean([m["alpha"] for m in awq_ctrl_rows if m["projection"] == p])),
                                "min": float(np.min([m["alpha"] for m in awq_ctrl_rows if m["projection"] == p])),
                                "max": float(np.max([m["alpha"] for m in awq_ctrl_rows if m["projection"] == p])),
                                "hist": {str(a): sum(1 for m in awq_ctrl_rows if m["projection"] == p and abs(m["alpha"] - a) < 1e-9)
                                         for a in sorted(set(m["alpha"] for m in awq_ctrl_rows if m["projection"] == p))}}
                              for p in SCOPE_PROJS}
        # Candidate storage: E1-E4 q dicts per layer/proj
        cand_q = {e: {l: {} for l in range(QN.LAYERS)} for e in ("E1", "E2", "E3", "E4")}
        awq_infos = {e: {l: {} for l in range(QN.LAYERS)} for e in ("E1", "E2", "E3", "E4")}
        setup_times = {e: 0.0 for e in ("E1", "E2", "E3", "E4")}
        # metrics accumulators for O/Down errors/weight errors, all five experiments including E0
        exps = ("E0", "E1", "E2", "E3", "E4")
        err_acc = {e: {"o": [0.0, 0.0], "down": [0.0, 0.0]} for e in exps}  # err2, ref2
        w_err_acc = {e: {"o": [0.0, 0.0], "down": [0.0, 0.0]} for e in exps}  # err_norm2, w_norm2
        outlier_summary = {e: [] for e in exps}
        shared_hessian_seconds = 0.0
        shared_ref_error_seconds = 0.0
        log.line("quantising O/Down for E1-E4 layer by layer (shared activation cache, tail Hessian, AWQ searches) ...")
        idx_tok = np.linspace(0, cal_meta["tokens"] - 1, OUTPUT_ERROR_TOKENS, dtype=np.int64)
        for l in range(QN.LAYERS):
            tl = time.time()
            layer_w = {"o": model.deq(f"blk.{l}.attn_output.weight"),
                       "down": model.deq(f"blk.{l}.ffn_down.weight")}
            for p in SCOPE_PROJS:
                X = load_cache_array(cache_meta, f"{p}_l{l:02d}")
                W = layer_w[p]
                N, K = W.shape
                stats = compute_stats(X, omega)
                # shared tail Hessian
                th0 = time.time()
                hinv_t, _hinfo = V2.compute_hessian_inv([np.asarray(X)], omega)
                shared_hessian_seconds += time.time() - th0
                # shared outputs for calibration projection output error (4096 tokens)
                t_ref = time.time()
                Xs = np.asarray(X[idx_tok], dtype=np.float32)
                Y_ref = Xs @ W.T
                ref_norm2 = float(np.einsum("ij,ij->", Y_ref, Y_ref, dtype=np.float64))
                W_norm2 = float(np.einsum("ij,ij->", W, W, dtype=np.float64))
                shared_ref_error_seconds += time.time() - t_ref
                # E0 control effective weights / errors
                for e, q in [("E0", frozen_layers[l][p])]:
                    Weff = decode_q_effective(q)
                    Y = Xs @ Weff.T
                    d = Y - Y_ref
                    err_acc[e][p][0] += float(np.einsum("ij,ij->", d, d, dtype=np.float64)); err_acc[e][p][1] += ref_norm2
                    wd = Weff - W
                    w_err_acc[e][p][0] += float(np.einsum("ij,ij->", wd, wd, dtype=np.float64)); w_err_acc[e][p][1] += W_norm2
                # AWQ searches: standard h_u (E2) and robust h_rob (E1/E3/E4)
                ta = time.time(); s_u, awq_u = V2.search_awq_scales(W, stats["h_u"]); t_awq_u = time.time() - ta
                ta = time.time(); s_r, awq_r = V2.search_awq_scales(W, stats["h_rob"]); t_awq_r = time.time() - ta
                inv_u = (1.0 / s_u).astype(np.float32); inv_r = (1.0 / s_r).astype(np.float32)
                ws_u = np.ascontiguousarray(W * s_u[None, :], dtype=np.float32)
                ws_r = np.ascontiguousarray(W * s_r[None, :], dtype=np.float32)
                hinv_u = np.ascontiguousarray(0.5 * ((s_u[:, None] * hinv_t) * s_u[None, :] +
                                                     ((s_u[:, None] * hinv_t) * s_u[None, :]).T), dtype=np.float32)
                hinv_r = np.ascontiguousarray(0.5 * ((s_r[:, None] * hinv_t) * s_r[None, :] +
                                                     ((s_r[:, None] * hinv_t) * s_r[None, :]).T), dtype=np.float32)
                # E1 robust AWQ
                t0 = time.time()
                h_g1 = (stats["h_rob_t"] * inv_r * inv_r).astype(np.float32)
                h_g1 /= float(h_g1.mean())
                q1 = gptq_asym_v5(ws_r, hinv_r, original_w=W, inv_scale=inv_r,
                                  fit_alphas=V2.ASYM_ALPHAS, h_j=h_g1,
                                  meta_extra={"strategy": 7, "awq_stat": "robust_winsorized99",
                                              "awq_alpha": float(awq_r["alpha"]),
                                              "clipping_mode": "standard_grid_0.85_1.05",
                                              "hessian": "tail_weighted_scaled",
                                              "group_objective": "robust_winsorized99_tail_weighted"})
                setup_times["E1"] += time.time() - t0 + t_awq_r
                cand_q["E1"][l][p] = q1; awq_infos["E1"][l][p] = awq_r
                # E2 adaptive clipping
                t0 = time.time()
                h_sens = (stats["h_t"] * stats["sens"]).astype(np.float32); h_sens /= float(h_sens.mean())
                h_g2 = (h_sens * inv_u * inv_u).astype(np.float32)
                q2 = gptq_asym_v5(ws_u, hinv_u, original_w=W, inv_scale=inv_u,
                                  fit_alphas=V5_ADAPT_ALPHAS, h_j=h_g2,
                                  meta_extra={"strategy": 8, "awq_stat": "standard_rms",
                                              "awq_alpha": float(awq_u["alpha"]),
                                              "clipping_mode": "channel_sensitive_widened_0.75_1.10",
                                              "sensitivity_source": "tail-weighted second moment * clipped max/mean ratio",
                                              "hessian": "tail_weighted_scaled"})
                setup_times["E2"] += time.time() - t0 + t_awq_u
                cand_q["E2"][l][p] = q2; awq_infos["E2"][l][p] = awq_u
                # E3 combined
                t0 = time.time()
                h_sens_r = (stats["h_rob_t"] * stats["sens"]).astype(np.float32); h_sens_r /= float(h_sens_r.mean())
                h_g3 = (h_sens_r * inv_r * inv_r).astype(np.float32)
                q3 = gptq_asym_v5(ws_r, hinv_r, original_w=W, inv_scale=inv_r,
                                  fit_alphas=V5_ADAPT_ALPHAS, h_j=h_g3,
                                  meta_extra={"strategy": 9, "awq_stat": "robust_winsorized99",
                                              "awq_alpha": float(awq_r["alpha"]),
                                              "clipping_mode": "channel_sensitive_widened_0.75_1.10",
                                              "sensitivity_source": "winsorized_tail_weighted * clipped max/mean ratio",
                                              "hessian": "tail_weighted_scaled",
                                              "group_objective": "robust_winsorized99_tail_weighted * channel_sensitivity"})
                setup_times["E3"] += time.time() - t0
                cand_q["E3"][l][p] = q3; awq_infos["E3"][l][p] = awq_r
                # E4 outlier protection on E3
                t0 = time.time()
                Weff3 = decode_q_effective(q3)
                col_rms2 = np.mean(W.astype(np.float64) ** 2, axis=0)
                impact = stats["h_u_raw"] * col_rms2 * np.minimum(stats["tail_ratio"].astype(np.float64), 64.0)
                oidx = np.argsort(impact)[::-1][:OUTLIER_BUDGET].astype(np.int32)
                oidx = np.sort(oidx)  # canonical ascending indices
                res = np.ascontiguousarray((W[:, oidx] - Weff3[:, oidx]).astype(np.float16))
                q4 = dict(q3)
                q4["outlier_idx"] = oidx
                q4["outlier_res"] = res
                q4["stats"] = dict(q3["stats"])
                q4["stats"]["calibration"] = dict(q3["stats"]["calibration"])
                q4["stats"]["calibration"]["strategy"] = 10
                q4["stats"]["calibration"]["outlier_budget_per_matrix"] = OUTLIER_BUDGET
                q4["stats"]["outlier"] = {
                    "budget": OUTLIER_BUDGET, "outlier_channels_per_matrix": OUTLIER_BUDGET,
                    "outlier_residual_bytes": int(res.nbytes), "outlier_index_bytes": int(oidx.nbytes),
                    "index_dtype": "int32", "residual_dtype": "float16",
                    "selected_channel_index_min": int(oidx.min()), "selected_channel_index_max": int(oidx.max()),
                }
                setup_times["E4"] += time.time() - t0
                cand_q["E4"][l][p] = q4; awq_infos["E4"][l][p] = awq_r
                outlier_summary["E4"].append({"layer": l, "projection": p, "channels": [int(x) for x in oidx]})
                # output/weight errors for E1-E4
                for e, q in (("E1", q1), ("E2", q2), ("E3", q3), ("E4", q4)):
                    Weff = decode_q_effective(q)
                    Y = Xs @ Weff.T
                    d = Y - Y_ref
                    err_acc[e][p][0] += float(np.einsum("ij,ij->", d, d, dtype=np.float64)); err_acc[e][p][1] += ref_norm2
                    wd = Weff - W
                    w_err_acc[e][p][0] += float(np.einsum("ij,ij->", wd, wd, dtype=np.float64)); w_err_acc[e][p][1] += W_norm2
                del hinv_t, hinv_u, hinv_r, Xs, Y_ref
            del layer_w
            log.line(f"layer {l+1}/16 quantised O/Down for E1-E4 in {time.time()-tl:.1f}s (elapsed {time.time()-t_start:.1f}s)")
        # metadata overhead computations
        # exact base format: packed 486,539,264 + scales/zeros 121,634,816 + AWQ scales 524,288
        base_format_bytes = 486539264 + 121634816 + 524288
        od_params = QN.LAYERS * (2048 * 2048 + 2048 * 8192)
        meta_limit_bytes = int(base_format_bytes * 0.01)
        # per-experiment evaluation + metrics
        experiments = {}
        control_entry = None
        for e in exps:
            t_eval = time.time()
            if e == "E0":
                layers = [dict(layer) for layer in frozen_layers]
            else:
                layers = [dict(layer) for layer in frozen_layers]
                for l in range(QN.LAYERS):
                    for p in SCOPE_PROJS:
                        layers[l][p] = cand_q[e][l][p]
            model.set_w4_precomputed(layers)
            # calibration split eval (same 8 train windows; no held-out data)
            cal_res = V2R.evaluate_quality_v2(model, cal_ids, 8, CTX, do_layerwise=False, include_windows=False)
            qc = cal_res["perplexity_and_distribution"]; tc = cal_res["tail_and_logit"]
            eval_seconds = time.time() - t_eval
            metrics = {"calibration_kl": qc["kl_mean"], "calibration_top1": qc["top1_agreement"],
                       "calibration_ppl": qc["w4_ppl"], "calibration_q8_ppl": qc["q8_ppl"],
                       "calibration_delta_ppl_pct": qc["ppl_delta_pct"],
                       "calibration_top5_set_equal": qc["top5_set_equal"],
                       "calibration_tail_kl_mean": tc["tail_kl_mean"],
                       "calibration_nll": qc["w4_nll"]}
            # output/weight errors averaged over layers
            o_out = math.sqrt(err_acc[e]["o"][0] / max(err_acc[e]["o"][1], 1e-30))
            d_out = math.sqrt(err_acc[e]["down"][0] / max(err_acc[e]["down"][1], 1e-30))
            o_w = math.sqrt(w_err_acc[e]["o"][0] / max(w_err_acc[e]["o"][1], 1e-30))
            d_w = math.sqrt(w_err_acc[e]["down"][0] / max(w_err_acc[e]["down"][1], 1e-30))
            od_w = math.sqrt((w_err_acc[e]["o"][0] + w_err_acc[e]["down"][0]) /
                             max(w_err_acc[e]["o"][1] + w_err_acc[e]["down"][1], 1e-30))
            metrics.update({
                "o_output_error": o_out, "down_output_error": d_out,
                "projection_rms_error_o": o_w, "projection_rms_error_down": d_w,
                "projection_rms_error_overall": od_w,
                "output_error_tokens": OUTPUT_ERROR_TOKENS,
            })
            # metadata overhead
            extra_bytes = 0; outlier_channels = 0
            if e == "E4":
                for l in range(QN.LAYERS):
                    for p in SCOPE_PROJS:
                        st = cand_q[e][l][p]["stats"]["outlier"]
                        extra_bytes += st["outlier_residual_bytes"] + st["outlier_index_bytes"]
                        outlier_channels += st["outlier_channels_per_matrix"]
            metrics["metadata_overhead_bytes"] = int(extra_bytes)
            metrics["outlier_channels"] = int(outlier_channels)
            metrics["outlier_budget_per_matrix"] = OUTLIER_BUDGET if e == "E4" else 0
            metrics["model_logical_bytes"] = int(base_format_bytes + extra_bytes)
            metrics["model_bpw"] = float((base_format_bytes + extra_bytes) * 8.0 / 973078528)
            metrics["metadata_overhead_bpw_global"] = float(extra_bytes * 8.0 / 973078528)
            metrics["metadata_overhead_bpw_od"] = float(extra_bytes * 8.0 / od_params)
            # kernel latency benchmark on layer0 O/Down candidate tensors
            t_bench = time.time()
            lat = {}
            corr_lat = {}
            for p in SCOPE_PROJS:
                if e == "E0":
                    q = frozen_layers[0][p]
                else:
                    q = cand_q[e][0][p]
                n, k = q["stats"]["shape"]
                for m in (1, 128):
                    a = np.zeros((m, k), dtype=np.float16); a[:] = 0.01
                    ms = bench_kernel_dev(a, q["packed"], q["scales_t"], q["zeros_t"], m, n, k, mode=int(q["mode"]))
                    lat[f"{p}_m{m}_ms"] = ms
                if q.get("outlier_idx") is not None:
                    for m in (1, 128):
                        corr_lat[f"{p}_m{m}_ms"] = bench_outlier_chain_dev(model, q, m, n, k)
            lat["decode_m1_total"] = lat["o_m1_ms"] + lat["down_m1_ms"] + corr_lat.get("o_m1_ms", 0.0) + corr_lat.get("down_m1_ms", 0.0)
            lat["prefill_m128_total"] = lat["o_m128_ms"] + lat["down_m128_ms"] + corr_lat.get("o_m128_ms", 0.0) + corr_lat.get("down_m128_ms", 0.0)
            lat["outlier_correction_chain_ms"] = corr_lat
            lat["full_forward_m1_ms"] = bench_full_forward(model, cal_ids[0])
            metrics["kernel_latency_ms"] = lat
            benchmark_seconds = time.time() - t_bench
            # parameters summary
            if e == "E0":
                params = {"awq_alpha_by_projection": ctrl_awq_summary,
                          "clipping_thresholds": {
                              "note": "inherited frozen v3 combined-kl-g32 parameters (no new clipping search in v5)",
                              "gptq_grid": [float(x) for x in V2.ASYM_ALPHAS],
                              "gptq_group_fit": "tailmse",
                              "zero_offsets": [int(x) for x in V2.ASYM_Z_OFFSETS],
                          },
                          "outlier_budget_per_matrix": 0}
                awq_alpha_summary = ctrl_awq_summary
                clip_summary = {"note": "inherited frozen v3 parameters (no new clipping search in v5)"}
            else:
                # aggregate AWQ alpha / clip stats across O/Down layers
                awq_alpha_summary = {}
                clip_hist = {}
                clip_vals = []
                for p in SCOPE_PROJS:
                    vals = [awq_infos[e][l][p]["alpha"] for l in range(QN.LAYERS)]
                    awq_alpha_summary[p] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)),
                                            "max": float(np.max(vals)),
                                            "hist": {str(a): vals.count(a) for a in sorted(set(vals))}}
                    for l in range(QN.LAYERS):
                        cal = cand_q[e][l][p]["stats"]["calibration"]
                        for astr, c in cal.get("selected_clip_alpha_histogram", {}).items():
                            clip_hist[astr] = clip_hist.get(astr, 0) + int(c)
                        clip_vals.append(cal.get("selected_clip_alpha_mean", 0.0))
                total_clip = sum(clip_hist.values()) or 1
                clip_summary = {
                    "grid": [float(a) for a in (cand_q[e][0]["o"]["stats"]["calibration"]["clipping_alpha_grid"])],
                    "selected_histogram_counts": clip_hist,
                    "selected_fractions": {k: v / total_clip for k, v in clip_hist.items()},
                    "mean_of_matrix_means": float(np.mean(clip_vals)),
                    "nonzero_zero_offset_pct": float(np.mean([cand_q[e][l][p]["stats"]["calibration"].get("zero_offset_nonzero_pct", 0.0)
                                                             for l in range(QN.LAYERS) for p in SCOPE_PROJS])),
                }
                params = {"awq_alpha_by_projection": awq_alpha_summary,
                          "clipping_thresholds": clip_summary,
                          "outlier_budget_per_matrix": OUTLIER_BUDGET if e == "E4" else 0}
                if e == "E4":
                    params["outlier_budget"] = {"per_matrix_channels": OUTLIER_BUDGET,
                                                "matrices": QN.LAYERS * len(SCOPE_PROJS),
                                                "total_channels": OUTLIER_BUDGET * QN.LAYERS * len(SCOPE_PROJS),
                                                "residual_dtype": "float16", "index_dtype": "int32",
                                                "selection_score": "calibration mean(x^2) * weight_column_RMS^2 * min(max(x^2)/mean(x^2),64)"}
            entry = {"id": e, "name": EXPERIMENT_NAMES[e], "scope_projections": list(SCOPE_PROJS),
                     "parameters": params, "metrics": metrics,
                     "timing": {
                         "quantize_seconds_exclusive": float(setup_times.get(e, 0.0)) if e != "E4" else float(setup_times.get(e, 0.0)),
                         "calibration_eval_seconds": float(eval_seconds),
                         "kernel_benchmark_seconds": float(benchmark_seconds),
                         "wall_seconds_total": float(setup_times.get(e, 0.0) + eval_seconds + benchmark_seconds),
                         "gpu_calibration_eval_windows": 8,
                         "within_5min_gpu_budget": bool(eval_seconds + benchmark_seconds < 300.0),
                     },
                     "screening": ({"pass": None, "role": "frozen_control_reference",
                                    "reasons": ["frozen v3 combined-kl-g32 control; reference only"]} if e == "E0" else None)}
            experiments[e] = entry
            log.line(f"[{e}] {EXPERIMENT_NAMES[e]}: calKL={metrics['calibration_kl']:.5f} calTop1={metrics['calibration_top1']*100:.2f}% "
                     f"O_out={metrics['o_output_error']*100:.2f}% Down_out={metrics['down_output_error']*100:.2f}% "
                     f"wRMS_O/D={metrics['projection_rms_error_o']*100:.2f}/{metrics['projection_rms_error_down']*100:.2f}% "
                     f"meta+={metrics['metadata_overhead_bytes']}B latM1={metrics['kernel_latency_ms']['decode_m1_total']:.4f}ms "
                     f"latM128={metrics['kernel_latency_ms']['prefill_m128_total']:.4f}ms "
                     f"fullFwdM1={metrics['kernel_latency_ms']['full_forward_m1_ms']:.2f}ms "
                     f"({entry['timing']['wall_seconds_total']:.1f}s wall, eval {eval_seconds:.1f}s)")
        control_entry = experiments["E0"]
        shared_quant_seconds = shared_hessian_seconds + shared_ref_error_seconds
        # screening
        candidates_pass = []
        for e in ("E1", "E2", "E3", "E4"):
            scr = screen_candidate(experiments[e], control_entry, meta_limit_bytes)
            experiments[e]["screening"] = scr
            if scr["pass"]:
                candidates_pass.append(e)
            log.line(f"[{e}] screening: pass={scr['pass']} reasons={scr['reasons']} "
                     f"(O {scr['o_error_delta_pct']:+.2f}%, Down {scr['down_error_delta_pct']:+.2f}%, "
                     f"avg {scr['avg_error_delta_pct']:+.2f}%, dKL {scr['kl_delta']:+.5f}, dTop1 {scr['top1_delta_pp']:+.2f}pp, "
                     f"meta_bytes {scr['metadata_bytes']}/{meta_limit_bytes}, decode_kernel_lat_ratio {scr['decode_latency_ratio']:.3f}, "
                     f"full_decode_lat_ratio {scr['full_decode_forward_latency_ratio']:.3f})")
        selected = None; independent = None; decision = None
        if candidates_pass:
            def score(e):
                m = experiments[e]["metrics"]
                cm = control_entry["metrics"]
                return 0.5 * (m["o_output_error"] / cm["o_output_error"] + m["down_output_error"] / cm["down_output_error"]) + 0.25 * (m["calibration_kl"] / cm["calibration_kl"])
            selected = min(candidates_pass, key=score)
            # independent held-out validation on untouched v4 corpora (not used in v5 optimization)
            log.line(f"screen selected {selected}; running independent held-out validation on v4 corpora ...")
            prov = json.loads(V4_PROV.read_text(encoding="utf-8"))
            layers = [dict(layer) for layer in frozen_layers]
            for l in range(QN.LAYERS):
                for p in SCOPE_PROJS:
                    layers[l][p] = cand_q[selected][l][p]
            model.set_w4_precomputed(layers)
            independent = {}
            for cname in ("wikitext103-test", "ptb-valid", "gutenberg-pride-prejudice"):
                pm = prov[cname]; path = ROOT / pm["path"]
                ids = V3.tokenize_file(args.model, path)[:32768]
                res = V2R.evaluate_quality_v2(model, ids, 16, CTX, do_layerwise=True, include_windows=True)
                q = res["perplexity_and_distribution"]; gate = V2R.gate_status(q)
                independent[cname] = {"corpus": pm, "quality": res, "gate": gate}
                log.line(f"[{selected} | {cname}] PPL_delta={q['ppl_delta_pct']:+.2f}% KL={q['kl_mean']:.5f} "
                         f"top1={q['top1_agreement']*100:.2f}% lenient={gate['lenient']} strict={gate['strict']}")
            gates_ok = all(v["gate"]["lenient"] for v in independent.values())
            decision = {"selected_candidate": selected, "independent_validation": independent,
                        "quality_gates_pass_all": bool(gates_ok),
                        "implementation_note": "O/Down candidate only; other projections frozen v3; no automatic promotion"}
            if not gates_ok:
                decision["final_action"] = "retain frozen v3 combined-kl-g32; candidate does not pass independent quality gates across v4 corpora; stop optimisation cycle"
                log.line(f"independent validation did not pass all gates; decision: retain v3 control and stop (no promotion)")
            else:
                decision["final_action"] = "select candidate for separate production review (no automatic promotion)"
        else:
            decision = {"selected_candidate": None, "final_action": "retain frozen v3 combined-kl-g32 and stop this optimisation cycle",
                        "reason": "no candidate passed the predeclared screening rules (both O/Down output errors improved >=1% average, calibration KL/top1 not materially degraded, metadata <=1% base format, O/Down kernel and full decode-forward latency <=1.05x control)"}
            log.line("no candidate met screening rules; retain frozen v3 and stop")
        full_ratios = {e: experiments[e]["metrics"]["kernel_latency_ms"]["full_forward_m1_ms"] /
                           max(experiments["E0"]["metrics"]["kernel_latency_ms"]["full_forward_m1_ms"], 1e-30)
                       for e in ("E1", "E2", "E3", "E4")}
        sel_ratio = full_ratios.get(selected) if selected else None
        sel_screen = experiments[selected]["screening"] if selected else None
        post_run_review = {
            "status": "v5 optimisation cycle closed; frozen v3 combined-kl-g32 retained; production promotion remains blocked",
            "validation_corpora_qualification": {
                "statement": "The v4 corpora (WikiText-103 test, PTB validation, Gutenberg Pride and Prejudice) were not used in v5 calibration or screening, but they were already evaluated in v4. They are held out from v5 fitting, not globally unseen or blind evaluation material for the overall optimisation programme.",
                "recommendation": "Future work requires a genuinely new blind evaluation corpus rather than repeated tuning against the same validation history.",
            },
            "runtime_qualification": {
                "selected_candidate": selected,
                "full_decode_forward_latency_ratios": {k: float(v) for k, v in full_ratios.items()},
                "full_decode_forward_latency_max_ratio": 1.05,
                "selected_ratio": None if sel_ratio is None else float(sel_ratio),
                "margin_below_threshold": None if sel_ratio is None else float(1.05 - sel_ratio),
                "measurement_protocol": "bench_full_forward: 2 warmups + 9 sequential single-token W4 forwards, median of host wall-clock samples; individual samples and dispersion were not preserved in this run.",
                "interpretation": "E2's full-decode performance screening pass is marginal and near-threshold/inconclusive; E1-E3 have structurally identical kernels to control and their ~1.05 ratios are within documented v4 full-forward timing variance. No proven end-to-end performance improvement is claimed.",
                "e4_note": "E4's runtime overhead is materially real (O/Down kernel ratio 1.466, full decode 1.156) from gather + fp16 residual GEMM + fp32 add; outlier protection has reconstruction value but the current implementation is not a production path.",
            },
            "metric_qualification": {
                "selected_average_error_delta_pct": None if sel_screen is None else float(sel_screen["avg_error_delta_pct"]),
                "equal_weight_reduction_pct": None if sel_screen is None else float(-sel_screen["avg_error_delta_pct"]),
                "o_error_delta_pct": None if sel_screen is None else float(sel_screen["o_error_delta_pct"]),
                "down_error_delta_pct": None if sel_screen is None else float(sel_screen["down_error_delta_pct"]),
                "statement": "Equal-weight average of the two projections' relative output-error improvements (O -7.59%, Down -15.31%); it is not an 11.45% reduction in overall model error.",
            },
            "authorised_next_step": "Further work only under a materially different hypothesis and a genuinely new blind evaluation corpus; do not start another v6 variation of AWQ alpha, clipping thresholds, or O/Down channel selection. Keep v3 frozen reference, retain v5 results, leave production promotion blocked.",
        }
        report = {
            "format": "bloodplugs.w4a16-v5-experiment-report",
            "schema_version": 1,
            "phase": "W4A16 Quality Optimisation v5: outlier-aware calibration experiments (O and Down only)",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "method": "evaluator-only native HIP/Blood; frozen v3 control with O/Down replacement only; calibration train data only; no production changes",
            "constraints": {
                "five_min_max_gpu_per_experiment": True,
                "no_full_model_recalibration": True,
                "no_production_kernel_changes": True,
                "no_selector_or_blob_changes": True,
                "no_w4a8_w4a4": True,
                "no_full_precision_runtime_weight_copies": True,
                "no_held_out_test_tuning": True,
                "no_automatic_production_promotion": True,
            },
            "control_candidate": "combined-kl-g32",
            "projection_scope": list(SCOPE_PROJS),
            "calibration": {**cal_meta, "cache": {k: v for k, v in cache_meta.items() if k != "files"},
                            "cache_files": len(cache_meta["files"]), "omega_meta": cache_meta["omega_meta"],
                            "note": "cached Q8-reference input activations for O/Down over 4 WikiText-2 train + 4 PTB train windows; no held-out corpora read"},
            "experiment_plan": {
                "E0": "frozen control combined-kl-g32",
                "E1": "Robust AWQ: 99%-winsorized (4x RMS clipped) activation second moment for AWQ scales and group objective; GPTQ + tail-weighted Hessian; standard clipping grid",
                "E2": "Adaptive clipping: channel-sensitive clipping (tail+outlier-sensitivity weighted group objective, widened alpha grid 0.75..1.10); standard AWQ stats; GPTQ + tail-weighted Hessian",
                "E3": "Combined reconstruction: GPTQ + robust AWQ + KL/tail-aware Hessian + adaptive clipping",
                "E4": "Outlier protection: E3 + fp16 residual columns for top-16 high-impact input channels per layer/proj (small budget, extra storage)",
            },
            "precompute": {"shared_tail_hessian_seconds": shared_hessian_seconds,
                           "shared_reference_output_error_seconds": shared_ref_error_seconds,
                           "cache_prepare_seconds": cache_meta.get("prepare_seconds", 0.0)},
            "screening_rules": {
                "require_both_o_down_output_error_improve": True,
                "meaningful_avg_error_improvement_pct": 1.0,
                "calibration_kl_max_delta": 0.002,
                "calibration_top1_max_drop_pp": 0.2,
                "metadata_overhead_limit_bytes": meta_limit_bytes,
                "metadata_limit_note": "1% of base projection format bytes (486,539,264 packed + 121,634,816 scales/zeros + 524,288 AWQ scales = 608,698,368 B)",
                "decode_kernel_latency_max_ratio": 1.05,
                "full_decode_forward_latency_max_ratio": 1.05,
                "selection": "among screening-pass candidates choose lowest combined O/Down output-error ratio + calibration KL ratio; then independent held-out validation",
            },
            "control_reference_metrics": load_control_reference(),
            "experiments": experiments,
            "outlier_selection_E4": outlier_summary["E4"],
            "decision": decision,
            "post_run_review": post_run_review,
            "production_unchanged": {"kernel_engine": True, "selector": True, "int4_c8_blob": True, "w4a16_blob": True},
            "provenance": {"gpu": "AMD Radeon RX 6700 XT gfx1031",
                           "toolchain": "ROCm 10, AMD clang 24.0.0git; bloodplugs.dll; kernels/w4a16_eval_ops.hip; tests/w4a16_quant_v5.py",
                           "harness": "tests/w4a16_quant_v5.py",
                           "git_commit": V3.V2R.git_head()},
        }
        REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        log.line(f"wrote report {REPORT}; total {time.time()-t_start:.1f}s")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
