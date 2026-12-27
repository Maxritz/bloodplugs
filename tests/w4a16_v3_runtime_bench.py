"""W4A16 v3 stage 3: AWQ scaling fusion verification and full-model forward benchmark.

Compares the canonical separate-channel-scale evaluator path against the fused
path where AWQ inverse scaling is folded into:
  * RMSNorm output (qkv; dual-output RMSNorm for gate+up),
  * attention output head store (o projection input),
  * SiLU * gate multiplication (down projection input).
The output is verified bit-exact (or reports max logit diff) and full-model
W4 forward latency is measured at decode/prefill batch sizes on the frozen
`combined-kl-g32` artifact. Production kernel/selector/blobs are untouched.

Run: python tests\\w4a16_v3_runtime_bench.py
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import hashlib
import json
import pickle
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import i4_v2_experiments as H
import w4a16_quality_native as QN
import w4a16_v3_validate as V3

MANIFEST = V3.MANIFEST
DEFAULT_REPORT = ROOT / "docs" / "w4a16-v3-runtime-integration.json"
DEFAULT_LOG = ROOT / "docs" / "w4a16-v3-runtime-integration-output.txt"


def bench_pair_forward(model: QN.NativeModel, ids: list[int], bursts: int, inner: int) -> tuple[dict, dict]:
    """Interleaved alternating-order bursts for canonical (False) vs fused (True)."""
    for fused in (False, True):
        model.awq_fused = fused
        for _ in range(2):
            model.forward("w4", ids, model.logits_w4)
    ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p()
    H.ck("ev0", H.hip.hipEventCreate(ctypes.byref(ev0)))
    H.ck("ev1", H.hip.hipEventCreate(ctypes.byref(ev1)))
    samples = {False: [], True: []}
    def one(fused):
        model.awq_fused = fused
        H.ck("rec0", H.hip.hipEventRecord(ev0, None))
        for _ in range(inner):
            model.forward("w4", ids, model.logits_w4)
        H.ck("rec1", H.hip.hipEventRecord(ev1, None))
        H.ck("sync", H.hip.hipEventSynchronize(ev1))
        ms = ctypes.c_float()
        H.ck("elapsed", H.hip.hipEventElapsedTime(ctypes.byref(ms), ev0, ev1))
        samples[fused].append(float(ms.value) / inner)
    try:
        for bi in range(bursts):
            order = (False, True) if bi % 2 == 0 else (True, False)
            for fused in order:
                one(fused)
    finally:
        H.ck("evd0", H.hip.hipEventDestroy(ev0))
        H.ck("evd1", H.hip.hipEventDestroy(ev1))
    out = {}
    for fused in (False, True):
        s = samples[fused]
        med = statistics.median(s)
        out[fused] = {"median_ms": med, "samples_ms": s,
                      "variance_pct": (max(s) - min(s)) / med * 100.0 if med > 0 else 0.0}
    return out[False], out[True]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=QN.DEFAULT_MODEL)
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--context", type=int, default=QN.CTX)
    ap.add_argument("--report", default=str(DEFAULT_REPORT))
    ap.add_argument("--log", default=str(DEFAULT_LOG))
    args = ap.parse_args()
    report_path = Path(args.report)
    if not report_path.is_absolute():
        report_path = ROOT / report_path
    log_path = Path(args.log)
    if not log_path.is_absolute():
        log_path = ROOT / log_path
    log = QN.Log(log_path)
    t_start = time.time()
    try:
        log.line("W4A16 v3 AWQ scaling fusion verification and full-model forward benchmark")
        log.line(f"started {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        art_dir = ROOT / manifest["artifact"]["directory"]
        layers = []
        for entry in sorted(manifest["artifact"]["layers"], key=lambda x: x["layer"]):
            with (art_dir / entry["file"]).open("rb") as f:
                layers.append(pickle.load(f)["pre_l"])
        model = QN.NativeModel(args.model, log, max_t=args.context)
        model.set_w4_precomputed(layers)
        ids_all, spec = V3.corpus_slice(args.model, V3.CORPORA["wikitext2-valid"], args.tokens, args.context)
        # Bit-exact forward check on one window: canonical separate scale vs fused path.
        w0 = ids_all[:args.context]
        model.awq_fused = False
        model.forward("q8", w0, model.logits_q8)
        model.forward("w4", w0, model.logits_w4)
        canon = QN.dread(model.logits_w4, (args.context, QN.VOCAB), np.float32).copy()
        model.awq_fused = True
        model.forward("w4", w0, model.logits_w4)
        fused = QN.dread(model.logits_w4, (args.context, QN.VOCAB), np.float32).copy()
        diff = np.abs(canon - fused)
        max_diff = float(diff.max())
        n_diff = int(np.count_nonzero(diff))
        logits_ok = max_diff == 0.0
        log.line(f"canonical vs fused logits on one 2048-token window: max_abs_diff={max_diff:.6g}, "
                 f"non_equal_entries={n_diff}/{canon.size}, bit_exact={logits_ok}")
        # Quality metrics canonical vs fused on 16 windows of WikiText-2 validation.
        n_windows = args.tokens // args.context
        t0 = time.time()
        model.awq_fused = False
        q_canon = V3.V2R.evaluate_quality_v2(model, ids_all, n_windows, args.context,
                                             do_layerwise=False, include_windows=False)
        t_canon = time.time() - t0
        t0 = time.time()
        model.awq_fused = True
        q_fused = V3.V2R.evaluate_quality_v2(model, ids_all, n_windows, args.context,
                                             do_layerwise=False, include_windows=False)
        t_fused = time.time() - t0
        pc = q_canon["perplexity_and_distribution"]
        pf = q_fused["perplexity_and_distribution"]
        quality_ok = (pc["w4_ppl"] == pf["w4_ppl"] and pc["kl_mean"] == pf["kl_mean"] and
                      pc["top1_agreement"] == pf["top1_agreement"])
        log.line(f"WikiText-2 valid quality equality: canonical PPL={pc['w4_ppl']:.6f} KL={pc['kl_mean']:.6f} "
                 f"top1={pc['top1_agreement']*100:.3f}% | fused PPL={pf['w4_ppl']:.6f} KL={pf['kl_mean']:.6f} "
                 f"top1={pf['top1_agreement']*100:.3f}% | exact={quality_ok}")
        # Full-model W4 forward latency: canonical vs fused at decode/prefill M.
        perf = {}
        for m in (1, 8, 128, 512):
            ids = ids_all[:m]
            bursts, inner = (11, 10) if m == 1 else ((9, 5) if m == 8 else ((7, 2) if m == 128 else (5, 1)))
            r_c, r_f = bench_pair_forward(model, ids, bursts, inner)
            saved_us = (r_c["median_ms"] - r_f["median_ms"]) * 1000.0
            perf[str(m)] = {
                "tokens": m, "canonical": r_c, "fused": r_f,
                "saved_ms": r_c["median_ms"] - r_f["median_ms"],
                "saved_us": saved_us,
                "speedup": r_c["median_ms"] / r_f["median_ms"] if r_f["median_ms"] > 0 else 0.0,
                "scale_kernels_eliminated": 16 * 5,
                "note": "full W4 forward GPU time via HIP events (16 layers + LM head; Q8 reference not included); canonical launches 80 separate channel-scale kernels per forward, fused launches 0",
            }
            log.line(f"W4 full forward M={m}: canonical={r_c['median_ms']:.4f} ms fused={r_f['median_ms']:.4f} ms "
                     f"saved={saved_us:.1f} us ({perf[str(m)]['speedup']:.3f}x) canonical_var={r_c['variance_pct']:.1f}% fused_var={r_f['variance_pct']:.1f}%")
        report = {
            "format": "bloodplugs.w4a16-runtime-integration-report",
            "schema_version": 1,
            "phase": "W4A16 Quality Optimisation v3 stage 3: AWQ scaling fusion in evaluator runtime",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "candidate": manifest["candidate"],
            "frozen_manifest_sha256": V3.sha_file(MANIFEST),
            "fusion": {
                "qkv": "eval_rmsnorm_scale_kernel (RMSNorm output multiplied by qkv inv_scale; two fp16 rounding emulation)",
                "gate_up": "eval_rmsnorm_dual_scale_kernel (single RMSNorm launch writes gate-scaled and up-scaled outputs)",
                "o": "eval_store_head_scale_kernel (attention head store multiplies by o inv_scale)",
                "down": "eval_silu_mul_scale_kernel (SiLU*gate output multiplied by down inv_scale)",
                "separate_kernel": "eval_channel_scale_copy_kernel remains only for canonical reference/equivalence checks; fused forward launches zero separate scale kernels",
            },
            "logits_equivalence_one_window": {"max_abs_diff": max_diff, "non_equal_entries": n_diff,
                                             "entries": int(canon.size), "bit_exact": logits_ok},
            "quality_equivalence_wikitext2_valid": {
                "canonical": {"w4_ppl": pc["w4_ppl"], "kl_mean": pc["kl_mean"], "top1_agreement": pc["top1_agreement"], "eval_seconds": t_canon},
                "fused": {"w4_ppl": pf["w4_ppl"], "kl_mean": pf["kl_mean"], "top1_agreement": pf["top1_agreement"], "eval_seconds": t_fused},
                "exact": quality_ok,
            },
            "full_forward_performance": perf,
            "provenance": {"gpu": "AMD Radeon RX 6700 XT gfx1031",
                           "toolchain": "ROCm 10, AMD clang 24.0.0git; bloodplugs.dll; kernels/w4a16_eval_ops.hip; tests/w4a16_v3_runtime_bench.py",
                           "harness": "tests/w4a16_v3_runtime_bench.py", "git_commit": V3.V2R.git_head()},
        }
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        log.line(f"wrote report {report_path}; done in {time.time()-t_start:.1f}s")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
