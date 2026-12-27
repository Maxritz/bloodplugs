"""W4A16 Quality Optimisation v1: controlled quantisation experiments.

Calibration data: WikiText-2 train split (first 16,384 tokens = 8 x 2048
windows).  Held-out evaluation: WikiText-2 test split (first 32,768 tokens =
16 x 2048 windows, 32,752 predicted tokens).  No test tokens are used to fit
scales, zero points, clipping factors or activation statistics.

The production kernel contract and production dispatch are unchanged.  New
formats are evaluated in isolation through the existing W4A16 device API
(current kernel metadata is G=32; logical G=64/128 is represented by
replicating each group's metadata across G/32 K-blocks).

Run:
  python tests\\w4a16_quant_opt.py --configs all
  python tests\\w4a16_quant_opt.py --configs sym-g32-absmax,asym-g32-absmax
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import hashlib
import json
import math
import os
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
import w4a16_quality_native as QN

CALIBRATION_FILE = ROOT / "data" / "wikitext-2-train" / "calibration.llama32.tokens.json"
DEFAULT_REPORT = ROOT / "docs" / "w4a16-quant-opt-v1-report.json"
DEFAULT_LOG = ROOT / "docs" / "w4a16-quant-opt-v1-output.txt"
W4_MODULE = ROOT / "build" / "w4a16_gfx1031.hsaco"

# Core experiment matrix.  All rules are calibration-time only: the runtime
# representation is still 4-bit packed weights + per-32-block fp16 scales
# (+ fp16 zero points for mode 0).
CONFIGS = [
    # mode / group / scale-rule comparisons at fixed absmax calibration
    Q.QuantSpec("sym-g32-absmax", 1, 32, "absmax"),
    Q.QuantSpec("asym-g32-absmax", 0, 32, "absmax"),
    Q.QuantSpec("sym-g64-absmax", 1, 64, "absmax"),
    Q.QuantSpec("sym-g128-absmax", 1, 128, "absmax"),
    Q.QuantSpec("asym-g64-absmax", 0, 64, "absmax"),
    Q.QuantSpec("asym-g128-absmax", 0, 128, "absmax"),
    # per-output-channel clipping calibration (weight-only and activation-aware)
    Q.QuantSpec("sym-g32-rowalpha", 1, 32, "row_alpha"),
    Q.QuantSpec("sym-g32-actrowalpha", 1, 32, "row_alpha", True),
    # per-group MSE scale calibration (weight-only and activation-weighted)
    Q.QuantSpec("sym-g32-gmse", 1, 32, "group_mse"),
    Q.QuantSpec("sym-g32-actgmse", 1, 32, "group_mse", True),
    Q.QuantSpec("asym-g32-gmse", 0, 32, "group_mse"),
    Q.QuantSpec("asym-g32-actgmse", 0, 32, "group_mse", True),
    # group-size x best asymmetric calibration (G64 reaches 4.5 bpw, G128 4.25 bpw)
    Q.QuantSpec("asym-g64-actgmse", 0, 64, "group_mse", True),
    Q.QuantSpec("asym-g128-actgmse", 0, 128, "group_mse", True),
]
CONFIG_BY_NAME = {c.name: c for c in CONFIGS}


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def load_calibration() -> tuple[list[int], dict]:
    d = json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
    ids = d["ids"]
    meta = {k: v for k, v in d.items() if k != "ids"}
    return ids, meta


def collect_activation_stats(model: QN.NativeModel, cal_ids: list[int], context: int,
                             log: QN.Log) -> tuple[dict[tuple[int, str], np.ndarray], dict]:
    """Run Q8 forward on calibration windows and accumulate input second moments."""
    n_windows = len(cal_ids) // context
    assert n_windows * context == len(cal_ids)
    sums: dict[tuple[int, str], np.ndarray] = {}
    counts: dict[tuple[int, str], int] = {}

    def hook(layer: int, name: str, ptr: int, T: int, N: int, K: int):
        rc = int(QN.lib.bloodplugs_sync())
        assert rc == 0
        x = QN.dread(ptr, (T, K), np.float16).astype(np.float64)
        ss = np.einsum("ij,ij->j", x, x)
        key = (layer, name)
        if key not in sums:
            sums[key] = np.zeros(K, dtype=np.float64)
            counts[key] = 0
        sums[key] += ss
        counts[key] += T

    t0 = time.time()
    for wi in range(n_windows):
        w = cal_ids[wi * context:(wi + 1) * context]
        model.forward("q8", w, model.logits_q8, input_hook=hook)
    stats = {}
    for key, ss in sums.items():
        h = ss / counts[key]
        h = h / float(h.mean())
        stats[key] = np.ascontiguousarray(h.astype(np.float32))
    log.line(f"calibration activation stats: {len(stats)} layer/projection inputs from "
             f"{n_windows} x {context} = {len(cal_ids)} train-split tokens in {time.time()-t0:.1f}s")
    return stats, {"windows": n_windows, "context": context, "tokens": len(cal_ids),
                   "keys": len(stats)}


def make_quant_fn(spec: Q.QuantSpec, act_stats: dict[tuple[int, str], np.ndarray]):
    def fn(w32: np.ndarray, name: str, layer: int) -> dict:
        h = act_stats[(layer, name)] if spec.activation_weighted else None
        return Q.quantize_matrix(w32, spec, h)
    return fn


def aggregate_weight_stats(w4_stats: list[dict], spec: Q.QuantSpec) -> dict:
    per_proj = {}
    for pname in Q.PROJ_SHAPES:
        rows = [w4_stats[l][pname] for l in range(Q.LAYERS)]
        rms = [r["weight_recon"]["weight_rms_rel"] for r in rows]
        maxabs = [r["weight_recon"]["weight_max_abs_err"] for r in rows]
        ns = sum(r["weight_recon"]["weight_norm_sq"] for r in rows)
        es = sum(r["weight_recon"]["weight_err_norm_sq"] for r in rows)
        meta_keys = set().union(*(r["calibration"].keys() for r in rows))
        meta = {}
        for k in sorted(meta_keys):
            vals = [r["calibration"][k] for r in rows if k in r["calibration"]]
            if vals:
                meta[k] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)),
                           "max": float(np.max(vals))}
        per_proj[pname] = {
            "weight_rms_rel_mean": float(np.mean(rms)),
            "weight_rms_rel_max": float(np.max(rms)),
            "weight_rms_rel_aggregate": float(math.sqrt(es / (ns + 1e-30))),
            "weight_max_abs_err_max": float(np.max(maxabs)),
            "calibration": meta,
        }
    all_rows = [w4_stats[l][p] for l in range(Q.LAYERS) for p in Q.PROJ_SHAPES]
    ns = sum(r["weight_recon"]["weight_norm_sq"] for r in all_rows)
    es = sum(r["weight_recon"]["weight_err_norm_sq"] for r in all_rows)
    meta_keys = set().union(*(r["calibration"].keys() for r in all_rows))
    meta = {}
    for k in sorted(meta_keys):
        vals = [r["calibration"][k] for r in all_rows if k in r["calibration"]]
        if vals:
            meta[k] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)),
                       "max": float(np.max(vals))}
    return {
        "overall_weight_rms_rel": float(math.sqrt(es / (ns + 1e-30))),
        "by_projection": per_proj,
        "calibration_summary": meta,
    }


def evaluate_quality(model: QN.NativeModel, ids_all: list[int], n_windows: int, context: int,
                     do_layerwise: bool = True) -> dict:
    per_window = []
    all_kl, all_nq, all_nw = [], [], []
    top1s, ovs, seteqs = [], [], []
    sum_nq = sum_nw = 0.0
    n_pred = n_windows * (context - 1)
    for wi in range(n_windows):
        w = ids_all[wi * context:(wi + 1) * context]
        model.forward("q8", w, model.logits_q8)
        model.forward("w4", w, model.logits_w4)
        st = model.stats(w, model.logits_q8, model.logits_w4)
        nq, nw, kl = st["nll_q"], st["nll_w"], st["kl"]
        all_nq.append(nq); all_nw.append(nw); all_kl.append(kl)
        sum_nq += float(nq.sum()); sum_nw += float(nw.sum())
        top1s.append(st["top1"]); ovs.append(st["top5_overlap"]); seteqs.append(st["top5_set_equal"])
        per_window.append({"window": wi, "nll_q8": float(nq.mean()), "nll_w4": float(nw.mean()),
                           "kl_mean": float(kl.mean()), "top1": st["top1"],
                           "top5_overlap": st["top5_overlap"],
                           "top5_set_equal": st["top5_set_equal"]})
    nll_q = sum_nq / n_pred
    nll_w = sum_nw / n_pred
    kl_all = np.concatenate(all_kl)
    ppl = {
        "evaluated_tokens": n_pred, "windows": n_windows, "context": context,
        "q8_nll": nll_q, "w4_nll": nll_w, "delta_nll": nll_w - nll_q,
        "q8_ppl": math.exp(nll_q), "w4_ppl": math.exp(nll_w),
        "ppl_ratio": math.exp(nll_w - nll_q),
        "ppl_delta_pct": (math.exp(nll_w - nll_q) - 1.0) * 100.0,
        "kl_mean": float(kl_all.mean()), "kl_median": float(np.median(kl_all)),
        "kl_p95": float(np.percentile(kl_all, 95)), "kl_max": float(kl_all.max()),
        "top1_agreement": float(np.mean(top1s)),
        "top5_overlap_mean": float(np.mean(ovs)),
        "top5_set_equal": float(np.mean(seteqs)),
        "per_window": per_window,
    }
    layerwise = None
    proj_summary = None
    if do_layerwise:
        w0 = ids_all[:context]
        rq = model.forward("q8", w0, model.logits_q8, save_layers=True, capture_proj=True)
        rw = model.forward("w4", w0, model.logits_w4, save_layers=True)
        layer_hidden = []
        for l in range(QN.LAYERS):
            a = rw["saved_layers"][l].astype(np.float64)
            b = rq["saved_layers"][l].astype(np.float64)
            d = a - b
            den = float(np.linalg.norm(b))
            layer_hidden.append({
                "layer": l,
                "rms_rel": float(np.linalg.norm(d) / (den + 1e-30)),
                "cosine": float(np.sum(a * b) / (np.linalg.norm(a) * den + 1e-30)),
            })
        proj_err = rq["proj_errors"]
        proj_summary = {}
        for p in ("qkv", "o", "gate", "up", "down"):
            rows = [e for e in proj_err if e["projection"] == p]
            proj_summary[p] = {
                "rms_rel_mean": float(np.mean([e["rms_rel"] for e in rows])),
                "rms_rel_max": float(np.max([e["rms_rel"] for e in rows])),
                "cosine_mean": float(np.mean([e["cosine"] for e in rows])),
                "cosine_min": float(np.min([e["cosine"] for e in rows])),
                "max_abs_err_max": float(np.max([e["max_abs_err"] for e in rows])),
            }
        layerwise = {"window": 0, "hidden_state_error": layer_hidden,
                     "projection_error_by_projection": proj_summary,
                     "projection_error_per_layer": proj_err}
    return {"perplexity_and_distribution": ppl, "layerwise": layerwise}


def bench_representative(model: QN.NativeModel, spec: Q.QuantSpec, w4_mod, log: QN.Log) -> dict:
    """Kernel-only HIP-event timing on layer-0 gate W4 buffers (N=8192, K=2048)."""
    layer = 0
    name = "gate"
    n, k = Q.PROJ_SHAPES[name]
    wp, sp, pz, mode = model.w4[layer][name]
    zp = pz if mode == 0 else model.zero_dummy
    # Reuse model buffers where sizes fit: x holds [max_t,HIDDEN] fp16; y needs [512,8192] fp32.
    xptr = model.x
    yptr = QN.dalloc(512 * n * 4)
    ev0 = ctypes.c_void_p(); ev1 = ctypes.c_void_p()
    H.ck("ev0", H.hip.hipEventCreate(ctypes.byref(ev0)))
    H.ck("ev1", H.hip.hipEventCreate(ctypes.byref(ev1)))

    def measure(launch_fn) -> dict:
        for _ in range(3):
            launch_fn()
        H.ck("sync", H.hip.hipDeviceSynchronize())
        samples = []
        for _ in range(7):
            H.ck("rec0", H.hip.hipEventRecord(ev0, None))
            for _ in range(10):
                launch_fn()
            H.ck("rec1", H.hip.hipEventRecord(ev1, None))
            H.ck("sync1", H.hip.hipEventSynchronize(ev1))
            ms = ctypes.c_float()
            H.ck("elapsed", H.hip.hipEventElapsedTime(ctypes.byref(ms), ev0, ev1))
            samples.append(float(ms.value) / 10.0)
        med = statistics.median(samples)
        return {"median_ms": med, "samples_ms": samples,
                "variance_pct": (max(samples) - min(samples)) / med * 100.0 if med > 0 else 0.0}

    out = {"shape": {"N": n, "K": k, "layer": layer, "projection": name},
           "timing": "HIP events, 7 bursts x 10 launches, median burst mean"}
    try:
        for m in (1, 8):
            def fn(m=m):
                GP.launch_w4_gemv(w4_mod, m, n, k, mode, xptr, wp, sp, zp, yptr)
            out[f"decode_m{m}"] = measure(fn)
        for m in (128, 512):
            def fn(m=m):
                GP.launch_w4_gemm(w4_mod, m, n, k, 4, mode, xptr, wp, sp, zp, yptr)
            out[f"prefill_m{m}"] = measure(fn)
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
                         "lenient": "PPL delta <= 10%, mean KL <= 0.05, top-1 >= 90%"}}


def summarize_result(spec: Q.QuantSpec, storage: dict, weight_stats: dict,
                     quality: dict, timing: dict) -> dict:
    ppl = quality["perplexity_and_distribution"]
    lw = quality["layerwise"]
    hidden = lw["hidden_state_error"]
    return {
        "name": spec.name,
        "spec": {"mode": spec.mode, "group": spec.group, "scale_rule": spec.rule,
                 "activation_weighted": spec.activation_weighted,
                 "format": "4-bit packed + fp16 group scales" +
                           (" + fp16 integer zeros" if spec.mode == 0 else " (fixed z=8)")},
        "storage": storage,
        "weight_reconstruction": weight_stats,
        "quality": ppl,
        "layerwise": {
            "hidden_state_error": hidden,
            "hidden_final_rms_rel": hidden[-1]["rms_rel"],
            "hidden_final_cosine": hidden[-1]["cosine"],
            "projection_error_by_projection": lw["projection_error_by_projection"],
            "projection_error_per_layer": lw["projection_error_per_layer"],
        },
        "performance": timing,
        "gate": gate_status(ppl),
    }


def build_report(args, model_path: Path, model_sha: str, cal_meta: dict, cal_stats_meta: dict,
                 test_meta: dict, n_windows: int, eval_tokens: int, merged: dict) -> dict:
    ordered = [merged[n] for n in CONFIG_BY_NAME if n in merged]
    return {
        "format": "bloodplugs.w4a16-quant-opt-report",
        "schema_version": 1,
        "phase": "W4A16 Quality Optimisation v1",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "method": "native HIP/Blood evaluator (no torch); calibration on WikiText-2 train, held-out test only for evaluation",
        "model": {"name": "Llama 3.2 1B Instruct", "file": str(model_path), "sha256": model_sha,
                  "file_size": model_path.stat().st_size, "weight_quant": "Q8_0",
                  "layers": QN.LAYERS, "hidden": QN.HIDDEN, "ffn": QN.FFN,
                  "heads": QN.NH, "kv_heads": QN.NKV, "head_dim": QN.HD, "vocab": QN.VOCAB},
        "calibration": {**cal_meta, **cal_stats_meta,
                        "protocol": "Q8_0 forward over 8 non-overlapping 2048-token windows of WikiText-2 train; per-layer/projection input activation second-moment mean h_j normalised to mean 1; no test tokens"},
        "evaluation": {"tokens_budget": args.tokens, "context": args.context,
                       "windows": n_windows, "predicted_tokens": eval_tokens,
                       "corpus": {k: v for k, v in test_meta.items() if k != "ids"},
                       "window_scheme": "non-overlapping 2048-token windows from the BOS-tokenized WikiText-2 test split; each window predicts positions 1..2047"},
        "production_unchanged": {
            "kernel_engine": "unchanged; experiments use existing dev_gemm_w4a16_ex with mode 0/1 and replicated G-block metadata",
            "production_selector": "unchanged",
            "production_int4_c8_blob": "unchanged",
            "w4a16_production_blob": "unchanged",
            "no_bloat": "runtime formats stay packed 4-bit + fp16 scales (and fp16 zeros for mode 0); no full-model FP16/FP32 copies in production",
        },
        "config_order": [n for n in CONFIG_BY_NAME if n in merged],
        "configs": ordered,
        "provenance": {
            "gpu": "AMD Radeon RX 6700 XT gfx1031",
            "toolchain": "ROCm 10, AMD clang 24.0.0git; bloodplugs.dll; build/w4a16_gfx1031.hsaco; kernels/w4a16_eval_ops.hip",
            "harness": "tests/w4a16_quant_opt.py",
            "git_commit": git_head(),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=QN.DEFAULT_MODEL)
    ap.add_argument("--configs", default="all", help="'all' or comma-separated config names")
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--context", type=int, default=QN.CTX)
    ap.add_argument("--report", default=str(DEFAULT_REPORT))
    ap.add_argument("--log", default=str(DEFAULT_LOG))
    ap.add_argument("--append", action="store_true", help="merge with existing report if present")
    ap.add_argument("--skip-perf", action="store_true")
    ap.add_argument("--skip-layerwise", action="store_true")
    args = ap.parse_args()
    assert args.context == QN.CTX and args.tokens % args.context == 0
    names = list(CONFIG_BY_NAME) if args.configs == "all" else [s.strip() for s in args.configs.split(",") if s.strip()]
    for n in names:
        if n not in CONFIG_BY_NAME:
            raise SystemExit(f"unknown config {n}; known: {list(CONFIG_BY_NAME)}")
    report_path = Path(args.report)
    if not report_path.is_absolute():
        report_path = ROOT / report_path
    log_path = Path(args.log)
    if not log_path.is_absolute():
        log_path = ROOT / log_path
    log = QN.Log(log_path, append=args.append and log_path.exists())
    t_start = time.time()
    try:
        log.line("W4A16 Quality Optimisation v1 (native HIP/Blood, no torch)")
        log.line(f"started {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
        model_path = Path(args.model)
        model_sha = QN.sha256_file(model_path)
        log.line(f"model={model_path} sha256={model_sha}")
        cal_ids, cal_meta = load_calibration()
        log.line(f"calibration={cal_meta['source']} text_sha256={cal_meta['text_sha256']} "
                 f"tokens={cal_meta['calibration_token_count']} (test split never used for calibration)")
        log.line(f"held-out tokens: cached {QN.WIKITEXT} sha256={QN.sha256_file(QN.WIKITEXT)}; "
                 f"evaluation budget {args.tokens} tokens")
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
        act_stats, cal_stats_meta = collect_activation_stats(model, cal_ids, args.context, log)
        w4_mod = H.Mod(str(W4_MODULE))
        results = {}
        for name in names:
            spec = CONFIG_BY_NAME[name]
            t_conf = time.time()
            log.line(f"[{name}] mode={spec.mode} G={spec.group} rule={spec.rule} "
                     f"act_weighted={spec.activation_weighted}")
            model.requantize_w4(make_quant_fn(spec, act_stats))
            tq = time.time() - t_conf
            storage = Q.expected_storage_stats(spec)
            weight_stats = aggregate_weight_stats(model.w4_stats, spec)
            quality = evaluate_quality(model, test_ids, n_windows, args.context,
                                       do_layerwise=not args.skip_layerwise)
            timing = None if args.skip_perf else bench_representative(model, spec, w4_mod, log)
            r = summarize_result(spec, storage, weight_stats, quality, timing)
            r["performance"] = timing
            r["timing"] = {"quantize_seconds": tq, "config_seconds": time.time() - t_conf}
            results[name] = r
            p = r["quality"]
            log.line(f"[{name}] PPL={p['w4_ppl']:.4f} (Q8 {p['q8_ppl']:.4f}, delta {p['ppl_delta_pct']:+.2f}%) "
                     f"KL={p['kl_mean']:.5f} top1={p['top1_agreement']*100:.2f}% "
                     f"top5set={p['top5_set_equal']*100:.2f}% "
                     f"hiddenL15={r['layerwise']['hidden_final_rms_rel']*100:.2f}% "
                     f"wRMS={weight_stats['overall_weight_rms_rel']*100:.2f}% "
                     f"bpw={storage['logical_bpw']:.3f} "
                     f"gate strict={r['gate']['strict']} lenient={r['gate']['lenient']} "
                     f"({r['timing']['config_seconds']:.1f}s)")
            if timing is not None:
                log.line(f"[{name}] perf gate 8192x2048: decode M1={timing['decode_m1']['median_ms']:.4f} ms "
                         f"M8={timing['decode_m8']['median_ms']:.4f} ms; prefill M128={timing['prefill_m128']['median_ms']:.4f} ms "
                         f"M512={timing['prefill_m512']['median_ms']:.4f} ms")
            merged_now = dict(existing)
            merged_now.update(results)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(build_report(args, model_path, model_sha, cal_meta,
                                                           cal_stats_meta, test_meta, n_windows,
                                                           eval_tokens, merged_now), indent=2) + "\n",
                                    encoding="utf-8")
        log.line(f"wrote report {report_path}")
        log.line(f"done in {time.time()-t_start:.1f}s")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
