"""W4A16 Quality Optimisation v2: GPTQ-style, AWQ-style and KL/tail-aware
evaluator-only experiments.

Six-config control matrix on the existing asymmetric mode-0 G=32 format:
  v1-asym-g32-actgmse  (control = v1 best)
  gptq-g32             (Hessian-aware error-compensated reconstruction)
  awq-g32              (per-input-channel activation-aware rescaling)
  gptq-awq-g32         (combined GPTQ + AWQ)
  gptq-kl-g32          (GPTQ with tail/KL-aware calibration objective)
  combined-kl-g32      (AWQ + GPTQ + tail/KL-aware calibration)

Calibration: WikiText-2 train slice (8 x 2048 = 16,384 tokens).  Held-out:
WikiText-2 test split (16 x 2048 = 32,752 predicted tokens).  No test tokens
are used for scales, Hessians, token weights, or model selection.

Production kernel engine/selector/blobs are unchanged.  AWQ activation scaling
is implemented only in the evaluator helper kernel; the runtime weight format
stays packed 4-bit + fp16 scales + fp16 zeros (no full-precision weight copy).

Run: python tests\\w4a16_quant_opt_v2.py
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import gc
import json
import math
import pickle
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import i4_v2_experiments as H
import w4a16_gemv_probe as GP
import w4a16_quant as Q
import w4a16_quant_v2 as V2
import w4a16_quality_native as QN

CALIBRATION_FILE = ROOT / "data" / "wikitext-2-train" / "calibration.llama32.tokens.json"
DEFAULT_REPORT = ROOT / "docs" / "w4a16-quant-opt-v2-report.json"
DEFAULT_LOG = ROOT / "docs" / "w4a16-quant-opt-v2-output.txt"
W4_MODULE = ROOT / "build" / "w4a16_gfx1031.hsaco"

CONFIGS = [
    {"name": "v1-asym-g32-actgmse", "gptq": False, "awq": False, "kl_aware": False,
     "description": "v1 control: asymmetric G32 activation-weighted per-group MSE"},
    {"name": "gptq-g32", "gptq": True, "awq": False, "kl_aware": False,
     "description": "GPTQ-style error-compensated asymmetric G32 (unweighted Hessian, absmax group fit)"},
    {"name": "awq-g32", "gptq": False, "awq": True, "kl_aware": False,
     "description": "AWQ-style per-input-channel rescaling + v1 asym-g32-actgmse on scaled weights"},
    {"name": "gptq-awq-g32", "gptq": True, "awq": True, "kl_aware": False,
     "description": "AWQ rescaling + GPTQ on scaled weights/scaled Hessian (absmax group fit)"},
    {"name": "gptq-kl-g32", "gptq": True, "awq": False, "kl_aware": True,
     "description": "GPTQ with tail/KL-aware token-weighted Hessian and tail-weighted group MSE"},
    {"name": "combined-kl-g32", "gptq": True, "awq": True, "kl_aware": True,
     "description": "AWQ + GPTQ with tail/KL-aware token-weighted scaled Hessian and tail-weighted group MSE"},
]
CONFIG_BY_NAME = {c["name"]: c for c in CONFIGS}
CONFIG_NAMES = [c["name"] for c in CONFIGS]
PROJS = ("qkv", "o", "gate", "up", "down")


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def load_calibration() -> tuple[list[int], dict]:
    d = json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
    return d["ids"], {k: v for k, v in d.items() if k != "ids"}


def summarize_quality_arrays(nq, nw, kl, t1, ov, seq, em, ex, e1, e5,
                             n_windows: int, context: int, include_windows: bool,
                             per_window_raw: list[dict] | None = None) -> dict:
    n_pred = nq.size
    nll_q = float(nq.mean())
    nll_w = float(nw.mean())
    ppl = {
        "evaluated_tokens": int(n_pred),
        "windows": int(n_windows), "context": int(context),
        "q8_nll": nll_q, "w4_nll": nll_w, "delta_nll": nll_w - nll_q,
        "q8_ppl": math.exp(nll_q), "w4_ppl": math.exp(nll_w),
        "ppl_ratio": math.exp(nll_w - nll_q),
        "ppl_delta_pct": (math.exp(nll_w - nll_q) - 1.0) * 100.0,
        "kl_mean": float(kl.mean()), "kl_median": float(np.median(kl)),
        "kl_p95": float(np.percentile(kl, 95)), "kl_max": float(kl.max()),
        "top1_agreement": float(t1.mean()),
        "top5_overlap_mean": float(ov.mean()),
        "top5_set_equal": float(seq.mean()),
    }
    if include_windows and per_window_raw is not None:
        ppl["per_window"] = per_window_raw
    # Tail set: hardest 10% tokens under the Q8 reference (fixed reference quantile).
    thr = float(np.percentile(nq, 90.0))
    tail = nq >= thr
    tail_any = bool(np.any(tail))
    def mean_tail(arr, mask=tail):
        return float(arr[mask].mean()) if tail_any else 0.0
    tail_logit = {
        "definition": {
            "tail_token_set": "held-out/calibration prediction rows whose Q8_ref NLL is >= the 90th percentile of Q8_ref NLL over the same evaluated windows",
            "tail_kl": "mean KL(Q8||W4) over tail rows",
            "tail_logit_error_top5": "mean absolute logit difference at the Q8_ref top-5 token ids over tail rows (then averaged across rows)",
            "tail_logit_error_top1": "mean absolute logit difference at the Q8_ref top-1 token id over tail rows",
            "tail_logit_error_mean_abs": "mean absolute logit difference over all 128,256 vocab logits, averaged over tail rows",
            "tail_logit_error_max_abs": "mean over tail rows of the maximum absolute vocab logit difference",
            "overall_logit_error_*": "same logit-error statistics over all rows",
        },
        "tail_threshold_q8_nll": thr,
        "tail_rows": int(np.sum(tail)),
        "tail_fraction": float(np.mean(tail)),
        "tail_kl_mean": mean_tail(kl),
        "tail_nll_q8": mean_tail(nq),
        "tail_nll_w4": mean_tail(nw),
        "tail_delta_nll": mean_tail(nw) - mean_tail(nq),
        "tail_top1_agreement": mean_tail(t1),
        "tail_top5_overlap_mean": mean_tail(ov),
        "tail_top5_set_equal": mean_tail(seq),
        "tail_logit_error_top5": mean_tail(e5),
        "tail_logit_error_top1": mean_tail(e1),
        "tail_logit_error_mean_abs": mean_tail(em),
        "tail_logit_error_max_abs": mean_tail(ex),
        "overall_logit_error_top5_mean": float(e5.mean()),
        "overall_logit_error_top1_mean": float(e1.mean()),
        "overall_logit_error_mean_abs": float(em.mean()),
        "overall_logit_error_max_abs_mean": float(ex.mean()),
        "overall_logit_error_max_abs_p95": float(np.percentile(ex, 95)),
        "overall_logit_error_max_abs_max": float(ex.max()),
    }
    return {"perplexity_and_distribution": ppl, "tail_and_logit": tail_logit}


def evaluate_quality_v2(model: QN.NativeModel, ids_all: list[int], n_windows: int,
                        context: int, do_layerwise: bool, include_windows: bool = True) -> dict:
    nq_all, nw_all, kl_all = [], [], []
    t1_all, ov_all, seq_all = [], [], []
    em_all, ex_all, e1_all, e5_all = [], [], [], []
    per_window = []
    t0 = time.time()
    for wi in range(n_windows):
        w = ids_all[wi * context:(wi + 1) * context]
        model.forward("q8", w, model.logits_q8)
        model.forward("w4", w, model.logits_w4)
        st = model.stats(w, model.logits_q8, model.logits_w4)
        rows = context - 1
        em, ex, e1, e5 = model.logit_errors(model.logits_q8, model.logits_w4, rows)
        nq, nw, kl = st["nll_q"], st["nll_w"], st["kl"]
        tq, tw = st["top_q"], st["top_w"]
        t1 = (tq[:, 0] == tw[:, 0]).astype(np.float64)
        ov = np.array([len(set(tq[i].tolist()) & set(tw[i].tolist())) / 5.0 for i in range(rows)])
        seq = np.array([1.0 if set(tq[i].tolist()) == set(tw[i].tolist()) else 0.0 for i in range(rows)])
        nq_all.append(nq); nw_all.append(nw); kl_all.append(kl)
        t1_all.append(t1); ov_all.append(ov); seq_all.append(seq)
        em_all.append(em); ex_all.append(ex); e1_all.append(e1); e5_all.append(e5)
        if include_windows:
            per_window.append({
                "window": wi, "nll_q8": float(nq.mean()), "nll_w4": float(nw.mean()),
                "kl_mean": float(kl.mean()), "top1": float(t1.mean()),
                "top5_overlap": float(ov.mean()), "top5_set_equal": float(seq.mean()),
                "logit_error_top5_mean": float(e5.mean()),
                "logit_error_mean_abs": float(em.mean()),
            })
    def cat(lst):
        return np.concatenate(lst) if lst else np.zeros((0,), dtype=np.float64)
    out = summarize_quality_arrays(cat(nq_all), cat(nw_all), cat(kl_all), cat(t1_all),
                                   cat(ov_all), cat(seq_all), cat(em_all), cat(ex_all),
                                   cat(e1_all), cat(e5_all), n_windows, context,
                                   include_windows, per_window)
    out["eval_seconds"] = time.time() - t0
    layerwise = None
    if do_layerwise:
        w0 = ids_all[:context]
        rq = model.forward("q8", w0, model.logits_q8, save_layers=True, capture_proj=True)
        rw = model.forward("w4", w0, model.logits_w4, save_layers=True)
        hidden = []
        for l in range(QN.LAYERS):
            a = rw["saved_layers"][l].astype(np.float64)
            b = rq["saved_layers"][l].astype(np.float64)
            d = a - b
            den = float(np.linalg.norm(b))
            hidden.append({
                "layer": l,
                "rms_rel": float(np.linalg.norm(d) / (den + 1e-30)),
                "cosine": float(np.sum(a * b) / (np.linalg.norm(a) * den + 1e-30)),
            })
        proj_summary = {}
        proj_err = rq["proj_errors"]
        for p in PROJS:
            rows = [e for e in proj_err if e["projection"] == p]
            proj_summary[p] = {
                "rms_rel_mean": float(np.mean([e["rms_rel"] for e in rows])),
                "rms_rel_max": float(np.max([e["rms_rel"] for e in rows])),
                "cosine_mean": float(np.mean([e["cosine"] for e in rows])),
                "cosine_min": float(np.min([e["cosine"] for e in rows])),
                "max_abs_err_max": float(np.max([e["max_abs_err"] for e in rows])),
            }
        layerwise = {"window": 0, "hidden_state_error": hidden,
                     "hidden_final_rms_rel": hidden[-1]["rms_rel"],
                     "hidden_final_cosine": hidden[-1]["cosine"],
                     "projection_error_by_projection": proj_summary,
                     "projection_error_per_layer": proj_err}
    out["layerwise"] = layerwise
    return out


def aggregate_weight_stats(w4_stats: list[dict]) -> dict:
    per_proj = {}
    for p in PROJS:
        rows = [w4_stats[l][p] for l in range(QN.LAYERS)]
        rms = [r["weight_recon"]["weight_rms_rel"] for r in rows]
        maxabs = [r["weight_recon"]["weight_max_abs_err"] for r in rows]
        ns = sum(r["weight_recon"]["weight_norm_sq"] for r in rows)
        es = sum(r["weight_recon"]["weight_err_norm_sq"] for r in rows)
        keys = set().union(*(r.get("calibration", {}).keys() for r in rows))
        cal = {}
        for k in sorted(keys):
            vals = [r["calibration"][k] for r in rows
                    if k in r.get("calibration", {}) and isinstance(r["calibration"][k], (int, float))
                    and not isinstance(r["calibration"][k], bool)]
            if vals:
                cal[k] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)),
                          "max": float(np.max(vals))}
        per_proj[p] = {
            "weight_rms_rel_mean": float(np.mean(rms)),
            "weight_rms_rel_max": float(np.max(rms)),
            "weight_rms_rel_aggregate": float(math.sqrt(es / (ns + 1e-30))),
            "weight_max_abs_err_max": float(np.max(maxabs)),
            "calibration": cal,
        }
    all_rows = [w4_stats[l][p] for l in range(QN.LAYERS) for p in PROJS]
    ns = sum(r["weight_recon"]["weight_norm_sq"] for r in all_rows)
    es = sum(r["weight_recon"]["weight_err_norm_sq"] for r in all_rows)
    keys = set().union(*(r.get("calibration", {}).keys() for r in all_rows))
    cal = {}
    for k in sorted(keys):
        vals = [r["calibration"][k] for r in all_rows
                if k in r.get("calibration", {}) and isinstance(r["calibration"][k], (int, float))
                and not isinstance(r["calibration"][k], bool)]
        if vals:
            cal[k] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)),
                      "max": float(np.max(vals))}
    return {"overall_weight_rms_rel": float(math.sqrt(es / (ns + 1e-30))),
            "by_projection": per_proj, "calibration_summary": cal}


def summarize_awq(awq_info: dict[tuple[int, str], dict]) -> dict:
    per_matrix = []
    for (l, p), info in sorted(awq_info.items()):
        per_matrix.append({
            "layer": int(l), "projection": p, "alpha": info["alpha"],
            "objective": info["objective"], "scale_min": info["scale_min"],
            "scale_max": info["scale_max"], "scale_gmean": info["scale_gmean"],
        })
    by_proj = {}
    for p in PROJS:
        entries = [info for (l, q), info in awq_info.items() if q == p]
        alphas = [e["alpha"] for e in entries]
        hist = {str(a): int(sum(1 for x in alphas if abs(x - a) < 1e-9)) for a in V2.AWQ_ALPHAS}
        grid_vals = list(zip(*[[g["objective"] for g in e["grid"]] for e in entries]))
        rel_grid = list(zip(*[[g["objective"] / max(e["objective"], 1e-30) for g in e["grid"]] for e in entries]))
        by_proj[p] = {
            "matrices": len(entries),
            "alpha_histogram": hist,
            "alpha_mean": float(np.mean(alphas)),
            "alpha_min": float(np.min(alphas)), "alpha_max": float(np.max(alphas)),
            "scale_min": float(min(e["scale_min"] for e in entries)),
            "scale_max": float(max(e["scale_max"] for e in entries)),
            "mean_objective_by_alpha": {str(a): float(np.mean(v)) for a, v in zip(V2.AWQ_ALPHAS, grid_vals)},
            "mean_relative_objective_by_alpha": {str(a): float(np.mean(v)) for a, v in zip(V2.AWQ_ALPHAS, rel_grid)},
        }
    all_entries = list(awq_info.values())
    alphas = [e["alpha"] for e in all_entries]
    grid_vals = list(zip(*[[g["objective"] for g in e["grid"]] for e in all_entries]))
    rel_grid = list(zip(*[[g["objective"] / max(e["objective"], 1e-30) for g in e["grid"]] for e in all_entries]))
    return {
        "method": "s_j = a_j^alpha / w_j^(1-alpha), geometric-mean normalised and clipped to [0.1,10]; alpha grid 0.0..1.0 step 0.1 selected per layer/projection on WikiText-2 train calibration diagonal-activation output-error proxy; runtime applies inv_scale=1/s to activations",
        "alpha_grid": list(V2.AWQ_ALPHAS),
        "alpha_histogram": {str(a): int(sum(1 for x in alphas if abs(x - a) < 1e-9)) for a in V2.AWQ_ALPHAS},
        "alpha_mean": float(np.mean(alphas)), "alpha_min": float(np.min(alphas)),
        "alpha_max": float(np.max(alphas)),
        "scale_min": float(min(e["scale_min"] for e in all_entries)),
        "scale_max": float(max(e["scale_max"] for e in all_entries)),
        "mean_objective_by_alpha": {str(a): float(np.mean(v)) for a, v in zip(V2.AWQ_ALPHAS, grid_vals)},
        "mean_relative_objective_by_alpha": {str(a): float(np.mean(v)) for a, v in zip(V2.AWQ_ALPHAS, rel_grid)},
        "by_projection": by_proj,
        "per_matrix": per_matrix,
    }


def bench_launch(fn, ev0, ev1, warmup=3, bursts=7, inner=10) -> dict:
    for _ in range(warmup):
        fn()
    H.ck("sync", H.hip.hipDeviceSynchronize())
    samples = []
    for _ in range(bursts):
        H.ck("rec0", H.hip.hipEventRecord(ev0, None))
        for _ in range(inner):
            fn()
        H.ck("rec1", H.hip.hipEventRecord(ev1, None))
        H.ck("sync1", H.hip.hipEventSynchronize(ev1))
        ms = ctypes.c_float()
        H.ck("elapsed", H.hip.hipEventElapsedTime(ctypes.byref(ms), ev0, ev1))
        samples.append(float(ms.value) / inner)
    med = statistics.median(samples)
    return {"median_ms": med, "samples_ms": samples,
            "variance_pct": (max(samples) - min(samples)) / med * 100.0 if med > 0 else 0.0}


def bench_representative_v2(model: QN.NativeModel, has_awq: bool, w4_mod) -> dict:
    layer, name = 0, "gate"
    n, k = Q.PROJ_SHAPES[name]
    wp, sp, pz, mode = model.w4[layer][name]
    zp = pz if mode == 0 else model.zero_dummy
    xptr = model.x
    yptr = QN.dalloc(512 * n * 4)
    ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p()
    H.ck("ev0", H.hip.hipEventCreate(ctypes.byref(ev0)))
    H.ck("ev1", H.hip.hipEventCreate(ctypes.byref(ev1)))
    out = {"shape": {"N": n, "K": k, "layer": layer, "projection": name},
           "timing": "HIP events, 7 bursts x 10 launches, median burst mean"}
    try:
        for m in (1, 8):
            out[f"decode_m{m}"] = bench_launch(
                lambda m=m: GP.launch_w4_gemv(w4_mod, m, n, k, mode, xptr, wp, sp, zp, yptr), ev0, ev1)
        for m in (128, 512):
            out[f"prefill_m{m}"] = bench_launch(
                lambda m=m: GP.launch_w4_gemm(w4_mod, m, n, k, 4, mode, xptr, wp, sp, zp, yptr), ev0, ev1)
        if has_awq:
            inv_ptr = model.w4_inv_scale[layer][name]
            scale_out = {}
            for m in (1, 8, 128, 512):
                gx = min((m * k + 255) // 256, 65535)
                def sfn(m=m, gx=gx):
                    model.klaunch("eval_channel_scale_copy_kernel", gx, 256,
                                  [GP.ptr_arg(xptr), GP.ptr_arg(inv_ptr), GP.ptr_arg(model.scale_buf),
                                   ctypes.c_uint64(m), ctypes.c_uint64(k)])
                scale_out[f"m{m}"] = bench_launch(sfn, ev0, ev1)
            out["awq_activation_scale"] = scale_out
    finally:
        H.ck("evd0", H.hip.hipEventDestroy(ev0))
        H.ck("evd1", H.hip.hipEventDestroy(ev1))
        QN.lib.bloodplugs_dev_free(yptr)
    return out


def gate_status(ppl: dict) -> dict:
    strict = (ppl["ppl_delta_pct"] <= 5.0 and ppl["kl_mean"] <= 0.05 and
              ppl["top1_agreement"] >= 0.95)
    lenient = (ppl["ppl_delta_pct"] <= 10.0 and ppl["kl_mean"] <= 0.05 and
               ppl["top1_agreement"] >= 0.90)
    return {"strict": bool(strict), "lenient": bool(lenient),
            "criteria": {"strict": "PPL delta <= 5%, mean KL <= 0.05, top-1 >= 95%",
                         "lenient": "PPL delta <= 10%, mean KL <= 0.05, top-1 >= 90%"},
            "note_lenient": "lenient is not automatic production approval"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=QN.DEFAULT_MODEL)
    ap.add_argument("--configs", default="all")
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--context", type=int, default=QN.CTX)
    ap.add_argument("--report", default=str(DEFAULT_REPORT))
    ap.add_argument("--log", default=str(DEFAULT_LOG))
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--skip-perf", action="store_true")
    ap.add_argument("--skip-layerwise", action="store_true")
    ap.add_argument("--skip-calib-eval", action="store_true")
    ap.add_argument("--cache-dir", default=str(ROOT / "build" / "w4a16_quant_v2_cache"))
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    assert args.context == QN.CTX and args.tokens % args.context == 0
    names = CONFIG_NAMES if args.configs == "all" else [s.strip() for s in args.configs.split(",") if s.strip()]
    for n in names:
        if n not in CONFIG_BY_NAME:
            raise SystemExit(f"unknown config {n}")
    report_path = Path(args.report)
    if not report_path.is_absolute():
        report_path = ROOT / report_path
    log_path = Path(args.log)
    if not log_path.is_absolute():
        log_path = ROOT / log_path
    log = QN.Log(log_path, append=args.append and log_path.exists())
    t_start = time.time()
    try:
        log.line("W4A16 Quality Optimisation v2 (native HIP/Blood, no torch)")
        log.line(f"started {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
        model_path = Path(args.model)
        model_sha = QN.sha256_file(model_path)
        log.line(f"model={model_path} sha256={model_sha}")
        cal_ids, cal_meta = load_calibration()
        n_cal_windows = len(cal_ids) // args.context
        assert n_cal_windows * args.context == len(cal_ids)
        log.line(f"calibration={cal_meta['source']} text_sha256={cal_meta['text_sha256']} "
                 f"tokens={len(cal_ids)} ({n_cal_windows} x {args.context})")
        test_ids, test_meta = QN.tokenize_wikitext(args.model, log)
        n_windows = args.tokens // args.context
        eval_tokens = n_windows * (args.context - 1)
        log.line(f"held-out eval: {n_windows} windows x {args.context} = {eval_tokens} predicted tokens")
        if args.append and report_path.exists():
            prev = json.loads(report_path.read_text(encoding="utf-8"))
            existing = {r["name"]: r for r in prev.get("configs", [])}
        else:
            existing = {}
        model = QN.NativeModel(args.model, log, max_t=args.context)
        # ---- calibration per-token NLL weights (calibration split only) ----
        nll_rows = []
        t0 = time.time()
        for wi in range(n_cal_windows):
            w = cal_ids[wi * args.context:(wi + 1) * args.context]
            model.forward("q8", w, model.logits_q8)
            st = model.stats(w, model.logits_q8, model.logits_q8)
            nll_rows.append(st["nll_q"])
        omega, omega_meta = V2.tail_token_weights(nll_rows, args.context)
        log.line(f"calibration token weights: {omega_meta['tail_tokens']}/{omega_meta['total_scored_tokens']} "
                 f"tail tokens ({omega_meta['tail_token_fraction']*100:.2f}%, NLL >= {omega_meta['nll_threshold']:.4f}) "
                 f"weight {omega_meta['tail_weight']}; computed in {time.time()-t0:.1f}s")
        # ---- calibration activations (store per layer/projection for Hessians and AWQ) ----
        act_x: dict[tuple[int, str], list[np.ndarray]] = {}
        win_idx = [0]
        def hook(layer, name, ptr, T, N, K):
            rc = int(QN.lib.bloodplugs_sync()); assert rc == 0
            a = QN.dread(ptr, (T, K), np.float16)
            act_x.setdefault((layer, name), []).append(a)
        t0 = time.time()
        for wi in range(n_cal_windows):
            w = cal_ids[wi * args.context:(wi + 1) * args.context]
            win_idx[0] = wi
            model.forward("q8", w, model.logits_q8, input_hook=hook)
        log.line(f"collected calibration activation tensors for {len(act_x)} layer/projection inputs in {time.time()-t0:.1f}s")
        h_stats = {}
        for key, xs in act_x.items():
            h_u = V2.second_moments(xs)
            h_u = h_u / float(h_u.mean())
            h_t = V2.second_moments(xs, omega, args.context)
            h_stats[key] = (h_u, h_t)
        # ---- precompute AWQ scales + quantised weights for all configs, layer by layer ----
        cache_dir = None if args.no_cache else Path(args.cache_dir)
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
        cache_sig = f"v2-1:{model_sha}:{cal_meta['calibration_ids_sha256']}"
        precomputed = {name: [] for name in CONFIG_NAMES}
        awq_info = {}
        t_pre = time.time()
        n_cached = 0
        for l in range(QN.LAYERS):
            tl = time.time()
            cfile = cache_dir / f"layer_{l:02d}.pkl" if cache_dir is not None else None
            cached = None
            if cfile is not None and cfile.exists():
                try:
                    with cfile.open("rb") as f:
                        obj = pickle.load(f)
                    if obj.get("sig") == cache_sig:
                        cached = obj
                except Exception:
                    cached = None
            if cached is not None:
                pre_l = cached["pre_l"]
                for name, awq_i in cached["awq_info"].items():
                    awq_info[(l, name)] = awq_i
                for p in PROJS:
                    act_x[(l, p)] = []
                for cname in CONFIG_NAMES:
                    precomputed[cname].append(pre_l[cname])
                n_cached += 1
                log.line(f"prebuilt quantised weights layer {l+1}/{QN.LAYERS} loaded from cache "
                         f"({time.time()-tl:.1f}s, elapsed {time.time()-t_pre:.1f}s)")
                continue
            mats = model.load_layer_mats(l)
            pre_l = {name: {} for name in CONFIG_NAMES}
            awq_info_layer = {}
            for name in PROJS:
                w = mats[name]
                key = (l, name)
                xs = act_x[key]
                h_u, h_t = h_stats[key]
                # AWQ scales from unweighted calibration activation RMS (calibration only)
                s_awq, awq_i = V2.search_awq_scales(w, h_u)
                awq_info[key] = awq_i
                awq_info_layer[name] = awq_i
                inv_s = (1.0 / s_awq).astype(np.float32)
                # v1 control
                ctl = Q.quantize_matrix(w, Q.QuantSpec("v1-control", 0, 32, "group_mse", True), h_u)
                ctl = {**ctl, "stats": {**ctl["stats"], "calibration": {
                    **ctl["stats"].get("calibration", {}),
                    "strategy": 0, "awq_alpha": -1.0, "gptq_block": 0, "gptq_damp_pct": 0.0,
                }}}
                pre_l["v1-asym-g32-actgmse"][name] = {**ctl, "inv_scale": None}
                # AWQ-only via v1 asym-g32-actgmse on scaled weights, h' = h_u / s^2
                w_s = np.ascontiguousarray(w * s_awq[None, :], dtype=np.float32)
                h_awq_u = (h_u * (inv_s * inv_s)).astype(np.float32)
                awq_q = Q.quantize_matrix(w_s, Q.QuantSpec("awq", 0, 32, "group_mse", True), h_awq_u)
                awq_q = V2.effective_stats_from_v1(awq_q, w, inv_s,
                                                  {"strategy": 2, "awq_alpha": float(awq_i["alpha"]),
                                                   "gptq_block": 0, "gptq_damp_pct": 0.0})
                awq_q["inv_scale"] = inv_s
                pre_l["awq-g32"][name] = awq_q
                # Hessians (pair share one X pass)
                hinv_u, hinv_t, hinfo = V2.compute_hessian_inv_pair(xs, omega)
                hinfo["awq_alpha"] = float(awq_i["alpha"])
                # scaled inverses: (D H D)^-1 = diag(s) H^-1 diag(s), D=diag(1/s)
                hinv_us = (s_awq[:, None] * hinv_u) * s_awq[None, :]
                hinv_ts = (s_awq[:, None] * hinv_t) * s_awq[None, :]
                hinv_us = np.ascontiguousarray(0.5 * (hinv_us + hinv_us.T), dtype=np.float32)
                hinv_ts = np.ascontiguousarray(0.5 * (hinv_ts + hinv_ts.T), dtype=np.float32)
                g = V2.gptq_blocked_asym(w, hinv_u, original_w=w, inv_scale=None,
                                         fit="absmax", meta_extra={
                                             "strategy": 1, "hessian": "unweighted_unscaled",
                                             "awq_alpha": -1.0, "hessian_damp": hinfo["unweighted"]["damp"]})
                pre_l["gptq-g32"][name] = g
                gk = V2.gptq_blocked_asym(w, hinv_t, original_w=w, inv_scale=None,
                                          fit="tailmse", h_j=h_t, meta_extra={
                                              "strategy": 3, "hessian": "tail_weighted_unscaled",
                                              "awq_alpha": -1.0, "hessian_damp": hinfo["tail_weighted"]["damp"]})
                pre_l["gptq-kl-g32"][name] = gk
                ga = V2.gptq_blocked_asym(w_s, hinv_us, original_w=w, inv_scale=inv_s,
                                          fit="absmax", meta_extra={
                                              "strategy": 4, "hessian": "unweighted_scaled",
                                              "awq_alpha": float(awq_i["alpha"]),
                                              "hessian_damp": hinfo["unweighted"]["damp"]})
                pre_l["gptq-awq-g32"][name] = ga
                h_awq_t = (h_t * (inv_s * inv_s)).astype(np.float32)
                gc_q = V2.gptq_blocked_asym(w_s, hinv_ts, original_w=w, inv_scale=inv_s,
                                            fit="tailmse", h_j=h_awq_t, meta_extra={
                                                "strategy": 5, "hessian": "tail_weighted_scaled",
                                                "awq_alpha": float(awq_i["alpha"]),
                                                "hessian_damp": hinfo["tail_weighted"]["damp"]})
                pre_l["combined-kl-g32"][name] = gc_q
                del hinv_u, hinv_t, hinv_us, hinv_ts
                act_x[key] = []  # release calibration activations for this input once used
            for cname in CONFIG_NAMES:
                precomputed[cname].append(pre_l[cname])
            del mats
            if cfile is not None:
                tmp = cfile.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    pickle.dump({"sig": cache_sig, "pre_l": pre_l, "awq_info": awq_info_layer},
                                f, protocol=pickle.HIGHEST_PROTOCOL)
                tmp.replace(cfile)
            log.line(f"prebuilt quantised weights layer {l+1}/{QN.LAYERS} in {time.time()-tl:.1f}s "
                     f"(elapsed {time.time()-t_pre:.1f}s)")
            gc.collect()
        act_x.clear()
        gc.collect()
        awq_summary = summarize_awq(awq_info)
        log.line(f"AWQ calibration: selected alpha mean={awq_summary['alpha_mean']:.2f} "
                 f"range=[{awq_summary['alpha_min']:.2f},{awq_summary['alpha_max']:.2f}], "
                 f"scale range=[{awq_summary['scale_min']:.3f},{awq_summary['scale_max']:.3f}] "
                 f"(grid {awq_summary['alpha_grid']})")
        w4_mod = H.Mod(str(W4_MODULE))
        results = {}
        for cname in names:
            cfg = CONFIG_BY_NAME[cname]
            t_conf = time.time()
            log.line(f"[{cname}] {cfg['description']}")
            model.set_w4_precomputed(precomputed[cname])
            base_storage = Q.expected_storage_stats(Q.QuantSpec(cname, 0, 32, "group_mse", True))
            extra_bytes = 0
            if cfg["awq"]:
                extra_bytes = QN.LAYERS * (4 * 2048 + 8192) * 2  # fp16 per-input-channel activation scales
            storage = {
                **base_storage,
                "channel_scale_bytes": int(extra_bytes),
                "total_logical_bytes_incl_channel_scales": int(base_storage["total_logical_bytes"] + extra_bytes),
                "logical_bpw_incl_channel_scales": float((base_storage["total_logical_bytes"] + extra_bytes) * 8.0 / base_storage["projection_params"]),
            }
            weight_stats = aggregate_weight_stats(model.w4_stats)
            quality = evaluate_quality_v2(model, test_ids, n_windows, args.context,
                                          do_layerwise=not args.skip_layerwise, include_windows=True)
            cal_quality = None
            if not args.skip_calib_eval:
                cal_quality = evaluate_quality_v2(model, cal_ids, n_cal_windows, args.context,
                                                  do_layerwise=False, include_windows=False)
            timing = None if args.skip_perf else bench_representative_v2(model, cfg["awq"], w4_mod)
            q = quality["perplexity_and_distribution"]
            tail = quality["tail_and_logit"]
            lw = quality["layerwise"]
            r = {
                "name": cname,
                "spec": {
                    "mode": 0, "group": 32, "gptq": cfg["gptq"], "awq": cfg["awq"],
                    "kl_aware": cfg["kl_aware"], "description": cfg["description"],
                    "runtime_format": "asymmetric mode 0 G32: 4-bit packed + fp16 scales + fp16 zeros" +
                                      (" + per-input-channel fp16 activation scales (AWQ evaluator path)" if cfg["awq"] else ""),
                },
                "storage": storage,
                "weight_reconstruction": weight_stats,
                "quality": quality,
                "calibration_split": cal_quality["perplexity_and_distribution"] if cal_quality else None,
                "calibration_split_tail_and_logit": cal_quality["tail_and_logit"] if cal_quality else None,
                "layerwise": lw,
                "performance": timing,
                "timing": {"config_seconds": time.time() - t_conf},
                "gate": gate_status(q),
            }
            results[cname] = r
            cal_msg = ""
            if cal_quality:
                cq = cal_quality["perplexity_and_distribution"]
                cal_msg = f" calKL={cq['kl_mean']:.5f} calNLLw4={cq['w4_nll']:.4f}"
            log.line(f"[{cname}] HELD-OUT PPL={q['w4_ppl']:.4f} (Q8 {q['q8_ppl']:.4f}, delta {q['ppl_delta_pct']:+.2f}%) "
                     f"KL={q['kl_mean']:.5f} top1={q['top1_agreement']*100:.2f}% top5set={q['top5_set_equal']*100:.2f}% "
                     f"tailKL={tail['tail_kl_mean']:.5f} tailTop1={tail['tail_top1_agreement']*100:.2f}% "
                     f"logitErrTop5={tail['overall_logit_error_top5_mean']:.4f} tailLogitErrTop5={tail['tail_logit_error_top5']:.4f} "
                     f"hiddenL15={lw['hidden_final_rms_rel']*100:.2f}% wRMS={weight_stats['overall_weight_rms_rel']*100:.2f}% "
                     f"bpw={storage['logical_bpw_incl_channel_scales']:.3f} gate strict={r['gate']['strict']} lenient={r['gate']['lenient']}"
                     f"{cal_msg} ({r['timing']['config_seconds']:.1f}s)")
            if timing is not None:
                sc = timing.get("awq_activation_scale")
                scmsg = ""
                if sc:
                    scmsg = (f" AWQscale M1={sc['m1']['median_ms']:.5f} M8={sc['m8']['median_ms']:.5f} "
                             f"M128={sc['m128']['median_ms']:.5f} M512={sc['m512']['median_ms']:.5f} ms")
                log.line(f"[{cname}] perf gate 8192x2048: decode M1={timing['decode_m1']['median_ms']:.4f} ms "
                         f"M8={timing['decode_m8']['median_ms']:.4f} ms; prefill M128={timing['prefill_m128']['median_ms']:.4f} ms "
                         f"M512={timing['prefill_m512']['median_ms']:.4f} ms{scmsg}")
            merged = dict(existing)
            merged.update(results)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report = build_report_v2(args, model_path, model_sha, cal_meta, omega_meta, test_meta,
                                     n_windows, eval_tokens, n_cal_windows, awq_summary, merged)
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        log.line(f"wrote report {report_path}")
        log.line(f"done in {time.time()-t_start:.1f}s")
        return 0
    finally:
        log.close()


def build_report_v2(args, model_path: Path, model_sha: str, cal_meta: dict, omega_meta: dict,
                    test_meta: dict, n_windows: int, eval_tokens: int, n_cal_windows: int,
                    awq_summary: dict, merged: dict) -> dict:
    ordered = [merged[n] for n in CONFIG_NAMES if n in merged]
    return {
        "format": "bloodplugs.w4a16-quant-opt-report",
        "schema_version": 2,
        "phase": "W4A16 Quality Optimisation v2",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "method": "native HIP/Blood evaluator (no torch); evaluator-only GPTQ/AWQ/tail-weighted calibration; calibration WikiText-2 train, held-out test only for evaluation",
        "model": {"name": "Llama 3.2 1B Instruct", "file": str(model_path), "sha256": model_sha,
                  "file_size": model_path.stat().st_size, "weight_quant": "Q8_0",
                  "layers": QN.LAYERS, "hidden": QN.HIDDEN, "ffn": QN.FFN,
                  "heads": QN.NH, "kv_heads": QN.NKV, "head_dim": QN.HD, "vocab": QN.VOCAB},
        "calibration": {
            **cal_meta,
            "windows": n_cal_windows, "context": args.context, "tokens": int(cal_meta["calibration_token_count"]),
            "token_tail_weighting": omega_meta,
            "protocol": "Q8_0 forward over 8 x 2048 WikiText-2 train windows; unweighted and tail-token-weighted activation second moments h_j; tail weights from calibration-only Q8_0 NLL top decile (3x), normalized to mean 1; no test tokens used for scales/Hessians/weights",
            "gptq": {"block": V2.GPTQ_BLOCK, "group": 32, "damp_pct": V2.GPTQ_DAMP_PCT,
                     "group_fit_baseline": "asymmetric absmax fp16 metadata", "group_fit_kl_aware": "two-stage asymmetric tail-weighted MSE search (5 alphas x 2 stages)"},
            "kw_definition": "KL-aware = tail-token-weighted Hessian (top-decile Q8 calibration NLL tokens 3x) and tail-weighted asymmetric group-MSE scale/zero selection; tracked against both held-out and calibration-split KL/tail metrics",
        },
        "evaluation": {
            "tokens_budget": args.tokens, "context": args.context, "windows": n_windows,
            "predicted_tokens": eval_tokens,
            "corpus": {k: v for k, v in test_meta.items() if k != "ids"},
            "window_scheme": "non-overlapping 2048-token windows from the BOS-tokenized WikiText-2 test split; each window predicts positions 1..2047",
        },
        "awq_calibration": awq_summary,
        "production_unchanged": {
            "kernel_engine": "unchanged; experiments use existing dev_gemm_w4a16_ex (mode 0) with G=32 metadata; AWQ activation scaling uses isolated evaluator helper kernel only",
            "production_selector": "unchanged", "production_int4_c8_blob": "unchanged",
            "w4a16_production_blob": "unchanged",
            "no_bloat": "runtime weights remain packed 4-bit + fp16 scales/zeros; AWQ adds only per-input-channel fp16 activation scales (0.52 MB model-wide, 0.0043 bpw) applied on the evaluator activation path, no full-precision weight copies",
            "bit_width": "no bit-width increase (W4A16 only; no W4A8/W4A4)",
        },
        "config_order": [n for n in CONFIG_NAMES if n in merged],
        "configs": ordered,
        "provenance": {
            "gpu": "AMD Radeon RX 6700 XT gfx1031",
            "toolchain": "ROCm 10, AMD clang 24.0.0git; bloodplugs.dll; build/w4a16_gfx1031.hsaco; kernels/w4a16_eval_ops.hip (v2 helpers); tests/w4a16_quant_v2.py",
            "harness": "tests/w4a16_quant_opt_v2.py",
            "git_commit": git_head(),
        },
    }


if __name__ == "__main__":
    sys.exit(main())
