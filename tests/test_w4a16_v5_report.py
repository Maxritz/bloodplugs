"""Pure-Python validation of the W4A16 v5 outlier-aware experiment report and docs.

Run: python tests\\test_w4a16_v5_report.py
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "docs" / "w4a16-v5-experiment-report.json"
LOG = ROOT / "docs" / "w4a16-v5-experiment-output.txt"
DOC = ROOT / "docs" / "W4A16-QUANT-OPT-V5.md"
V3_MANIFEST = ROOT / "docs" / "w4a16-v3-frozen-candidate.json"
W2_CAL = ROOT / "data" / "wikitext-2-train" / "calibration.llama32.tokens.json"
PTB_CAL = ROOT / "data" / "calibration" / "v4" / "ptb-train.tokens.json"

BASE_FORMAT_BYTES = 486_539_264 + 121_634_816 + 524_288
META_LIMIT_BYTES = int(BASE_FORMAT_BYTES * 0.01)
OUTLIER_BUDGET = 16
REQUIRED_EXPS = ("E0", "E1", "E2", "E3", "E4")
SCOPE = ("o", "down")


def close(a, b, tol=1e-7):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def main() -> int:
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{name}: {'PASS' if cond else 'FAIL'}{(' - ' + detail) if detail else ''}")

    r = json.loads(REPORT.read_text(encoding="utf-8"))
    v3 = json.loads(V3_MANIFEST.read_text(encoding="utf-8"))

    # 1. format / provenance / constraints / control preservation
    cal_ok = (
        r["format"] == "bloodplugs.w4a16-v5-experiment-report" and
        r["schema_version"] == 1 and
        r["control_candidate"] == "combined-kl-g32" and
        r["projection_scope"] == list(SCOPE) and
        r["calibration"]["tokens"] == 16384 and r["calibration"]["windows"] == 8 and
        r["calibration"]["context"] == 2048 and
        set(s["name"] for s in r["calibration"]["sources"]) == {"wikitext2-train", "ptb-train"} and
        all(s["tokens"] == 8192 and s["windows"] == 4 for s in r["calibration"]["sources"]) and
        r["calibration"]["cache_files"] >= 33 and
        r["precompute"]["cache_prepare_seconds"] > 0 and
        r["constraints"] == {
            "five_min_max_gpu_per_experiment": True,
            "no_full_model_recalibration": True,
            "no_production_kernel_changes": True,
            "no_selector_or_blob_changes": True,
            "no_w4a8_w4a4": True,
            "no_full_precision_runtime_weight_copies": True,
            "no_held_out_test_tuning": True,
            "no_automatic_production_promotion": True,
        }
    )
    # recompute calibration token hash from source training slices
    w2_ids = json.loads(W2_CAL.read_text(encoding="utf-8"))["ids"][:8192]
    ptb_ids = json.loads(PTB_CAL.read_text(encoding="utf-8"))["ids"][:8192]
    exp_hash = hashlib.sha256(np.asarray(w2_ids + ptb_ids, dtype=np.int32).tobytes()).hexdigest()
    cal_ok = cal_ok and exp_hash == r["calibration"]["ids_sha256"]
    check("format, training-only calibration slices + token hash, hard constraints", cal_ok)

    frozen_ok = (
        v3["candidate"] == "combined-kl-g32" and
        v3["frozen_parameters"]["mode"] == 0 and v3["frozen_parameters"]["bit_width"] == 4 and
        r["production_unchanged"] == {"kernel_engine": True, "selector": True,
                                      "int4_c8_blob": True, "w4a16_blob": True} and
        "v3_independent_validation" in r["control_reference_metrics"] and
        "v4_control_on_untouched_corpora" in r["control_reference_metrics"] and
        "v4_ptb_diagnostic" in r["control_reference_metrics"]
    )
    check("frozen v3 control preserved, production unchanged, reference metrics recorded", frozen_ok)

    # 2. all five experiments: schema, parameters, metrics, timing
    exps = r["experiments"]
    schema_ok = set(exps) == set(REQUIRED_EXPS) and len(exps) == 5
    required_metrics = {
        "projection_rms_error_o", "projection_rms_error_down", "projection_rms_error_overall",
        "o_output_error", "down_output_error", "output_error_tokens",
        "calibration_kl", "calibration_top1", "calibration_ppl", "calibration_q8_ppl",
        "calibration_delta_ppl_pct", "calibration_top5_set_equal", "calibration_tail_kl_mean",
        "calibration_nll", "metadata_overhead_bytes", "outlier_channels",
        "outlier_budget_per_matrix", "model_logical_bytes", "model_bpw",
        "metadata_overhead_bpw_global", "metadata_overhead_bpw_od", "kernel_latency_ms",
    }
    required_lat = {"o_m1_ms", "down_m1_ms", "o_m128_ms", "down_m128_ms",
                    "decode_m1_total", "prefill_m128_total", "full_forward_m1_ms",
                    "outlier_correction_chain_ms"}
    for e in REQUIRED_EXPS:
        ent = exps[e]
        m = ent["metrics"]
        t = ent["timing"]
        lat = m["kernel_latency_ms"]
        p = ent["parameters"]
        schema_ok &= (
            ent["id"] == e and ent["scope_projections"] == list(SCOPE) and
            required_metrics <= set(m) and required_lat <= set(lat) and
            close(m["calibration_ppl"], math.exp(m["calibration_nll"])) and
            close(m["calibration_delta_ppl_pct"], (m["calibration_ppl"] / m["calibration_q8_ppl"] - 1.0) * 100.0) and
            close(m["calibration_q8_ppl"], math.exp(m["calibration_nll"] - math.log(m["calibration_ppl"] / m["calibration_q8_ppl"]))) and
            0 < m["calibration_kl"] < 1 and 0.5 < m["calibration_top1"] <= 1.0 and
            m["o_output_error"] > 0 and m["down_output_error"] > 0 and
            m["projection_rms_error_o"] > 0 and m["projection_rms_error_down"] > 0 and
            m["output_error_tokens"] == 2048 and
            all(lat[k] > 0 for k in required_lat if k != "outlier_correction_chain_ms") and
            close(lat["decode_m1_total"], lat["o_m1_ms"] + lat["down_m1_ms"] +
                  lat["outlier_correction_chain_ms"].get("o_m1_ms", 0.0) +
                  lat["outlier_correction_chain_ms"].get("down_m1_ms", 0.0)) and
            close(lat["prefill_m128_total"], lat["o_m128_ms"] + lat["down_m128_ms"] +
                  lat["outlier_correction_chain_ms"].get("o_m128_ms", 0.0) +
                  lat["outlier_correction_chain_ms"].get("down_m128_ms", 0.0)) and
            t["calibration_eval_seconds"] > 0 and t["kernel_benchmark_seconds"] > 0 and
            t["gpu_calibration_eval_windows"] == 8 and t["within_5min_gpu_budget"] is True and
            t["calibration_eval_seconds"] + t["kernel_benchmark_seconds"] < 300.0 and
            "awq_alpha_by_projection" in p and "clipping_thresholds" in p and
            p["outlier_budget_per_matrix"] == (OUTLIER_BUDGET if e == "E4" else 0)
        )
    schema_ok &= exps["E0"]["screening"]["pass"] is None and exps["E0"]["screening"]["role"] == "frozen_control_reference"
    for e in ("E1", "E2", "E3", "E4"):
        scr = exps[e]["screening"]
        schema_ok &= isinstance(scr["pass"], bool) and isinstance(scr["reasons"], list) and len(scr["reasons"]) >= 1
    check("all five experiments have parameters, metrics, latency/timing and screening records", schema_ok)

    # 3. E1-E4 parameter records: AWQ alpha histograms, clipping histogram, E4 outlier budget
    param_ok = True
    for e in ("E1", "E2", "E3", "E4"):
        p = exps[e]["parameters"]
        for proj in SCOPE:
            awq = p["awq_alpha_by_projection"][proj]
            param_ok &= (0.0 <= awq["min"] <= awq["mean"] <= awq["max"] <= 1.0 and
                         sum(awq["hist"].values()) == 16)
        clip = p["clipping_thresholds"]
        param_ok &= (len(clip["grid"]) >= 5 and len(clip["selected_histogram_counts"]) > 0 and
                     abs(sum(clip["selected_fractions"].values()) - 1.0) < 1e-6 and
                     sum(clip["selected_histogram_counts"].values()) > 0)
        if e in ("E2", "E3", "E4"):
            param_ok &= clip["grid"] == [0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10]
        else:
            param_ok &= clip["grid"] == [0.85, 0.90, 0.95, 1.00, 1.05]
    e4p = exps["E4"]["parameters"]["outlier_budget"]
    param_ok &= (e4p["per_matrix_channels"] == OUTLIER_BUDGET and e4p["matrices"] == 32 and
                 e4p["total_channels"] == 512 and e4p["residual_dtype"] == "float16" and
                 e4p["index_dtype"] == "int32")
    check("E1-E4 AWQ/clipping parameters recorded; E4 small outlier budget accounted", param_ok)

    # 4. E4 outlier channel selection + storage accounting
    sel = r["outlier_selection_E4"]
    sel_ok = len(sel) == 32 and len({(x["layer"], x["projection"]) for x in sel}) == 32
    for x in sel:
        k = 2048 if x["projection"] == "o" else 8192
        ch = x["channels"]
        sel_ok &= len(ch) == OUTLIER_BUDGET and len(set(ch)) == OUTLIER_BUDGET and all(0 <= c < k for c in ch)
    expected_extra = 32 * (OUTLIER_BUDGET * 2048 * 2 + OUTLIER_BUDGET * 4)
    e4m = exps["E4"]["metrics"]
    sel_ok &= (e4m["metadata_overhead_bytes"] == expected_extra and
               e4m["outlier_channels"] == 32 * OUTLIER_BUDGET and
               e4m["model_logical_bytes"] == BASE_FORMAT_BYTES + expected_extra and
               e4m["metadata_overhead_bytes"] <= META_LIMIT_BYTES)
    for e in REQUIRED_EXPS:
        if e != "E4":
            sel_ok &= exps[e]["metrics"]["metadata_overhead_bytes"] == 0 and exps[e]["metrics"]["outlier_channels"] == 0
    for e in REQUIRED_EXPS:
        extra = exps[e]["metrics"]["metadata_overhead_bytes"]
        sel_ok &= exps[e]["metrics"]["model_logical_bytes"] == BASE_FORMAT_BYTES + extra
    check("E4 outlier selection: 16 channels/matrix, in-range, fp16 residual + int32 index storage accounted", sel_ok)

    # 5. screening arithmetic and decision consistency
    ctrl = exps["E0"]["metrics"]
    scr_ok = True
    passed = []
    for e in ("E1", "E2", "E3", "E4"):
        s = exps[e]["screening"]
        m = exps[e]["metrics"]
        o_delta = (m["o_output_error"] - ctrl["o_output_error"]) / ctrl["o_output_error"] * 100.0
        d_delta = (m["down_output_error"] - ctrl["down_output_error"]) / ctrl["down_output_error"] * 100.0
        avg = 0.5 * (o_delta + d_delta)
        kl_delta = m["calibration_kl"] - ctrl["calibration_kl"]
        top1_delta = m["calibration_top1"] - ctrl["calibration_top1"]
        ratio = m["kernel_latency_ms"]["decode_m1_total"] / ctrl["kernel_latency_ms"]["decode_m1_total"]
        full_ratio = m["kernel_latency_ms"]["full_forward_m1_ms"] / ctrl["kernel_latency_ms"]["full_forward_m1_ms"]
        expect_pass = (o_delta < 0.0 and d_delta < 0.0 and avg <= -1.0 and kl_delta <= 0.002 and
                       top1_delta >= -0.002 and m["metadata_overhead_bytes"] <= META_LIMIT_BYTES and
                       ratio <= 1.05 and full_ratio <= 1.05)
        scr_ok &= (s["pass"] == expect_pass and
                   close(s["o_error_delta_pct"], o_delta, 1e-6) and
                   close(s["down_error_delta_pct"], d_delta, 1e-6) and
                   close(s["avg_error_delta_pct"], avg, 1e-6) and
                   close(s["kl_delta"], kl_delta) and
                   close(s["top1_delta_pp"], top1_delta * 100.0) and
                   close(s["decode_latency_ratio"], ratio) and
                   close(s["full_decode_forward_latency_ratio"], full_ratio))
        if expect_pass:
            passed.append(e)
    dec = r["decision"]
    scr_ok &= r["screening_rules"]["metadata_overhead_limit_bytes"] == META_LIMIT_BYTES
    scr_ok &= r["screening_rules"]["decode_kernel_latency_max_ratio"] == 1.05
    scr_ok &= r["screening_rules"]["full_decode_forward_latency_max_ratio"] == 1.05
    if not passed:
        scr_ok &= (dec["selected_candidate"] is None and "retain frozen v3" in dec["final_action"] and
                   "no candidate passed" in dec["reason"])
    else:
        scr_ok &= (dec["selected_candidate"] in passed and "independent_validation" in dec and
                   set(dec["independent_validation"]) == {"wikitext103-test", "ptb-valid", "gutenberg-pride-prejudice"} and
                   dec["quality_gates_pass_all"] == all(
                       v["gate"]["lenient"] for v in dec["independent_validation"].values()) and
                   "no automatic promotion" in dec["implementation_note"])
        if not dec["quality_gates_pass_all"]:
            scr_ok &= "retain frozen v3" in dec["final_action"]
    check("screening arithmetic consistent with predeclared rules; decision matches candidates", scr_ok)

    # 5b. independent held-out validation details (untouched v4 corpora, gates unchanged)
    if passed:
        prov = json.loads((ROOT / "data" / "v4-validation" / "provenance.json").read_text(encoding="utf-8"))
        iv = dec["independent_validation"]
        iv_ok = set(iv) == {"wikitext103-test", "ptb-valid", "gutenberg-pride-prejudice"}
        for cname, v in iv.items():
            q = v["quality"]["perplexity_and_distribution"]
            t = v["quality"]["tail_and_logit"]
            gate = v["gate"]
            iv_ok &= (
                v["corpus"]["text_sha256"] == prov[cname]["text_sha256"] and
                v["corpus"]["slice_ids_sha256"] == prov[cname]["slice_ids_sha256"] and
                len(q["per_window"]) == 16 and len(v["quality"]["layerwise"]["hidden_state_error"]) == 16 and
                close(q["w4_ppl"], math.exp(q["w4_nll"])) and close(q["q8_ppl"], math.exp(q["q8_nll"])) and
                gate["lenient"] == (q["ppl_delta_pct"] <= 10.0 and q["kl_mean"] <= 0.05 and q["top1_agreement"] >= 0.90) and
                gate["strict"] == (q["ppl_delta_pct"] <= 5.0 and q["kl_mean"] <= 0.05 and q["top1_agreement"] >= 0.95) and
                t["tail_kl_mean"] >= 0.0
            )
        check("selected-candidate independent validation uses untouched v4 corpora with unchanged gates", iv_ok)

    # 6. log + docs consistency
    log_ok = LOG.exists() and all(f"[{e}]" in LOG.read_text(encoding="utf-8") for e in REQUIRED_EXPS)
    if passed:
        log_ok &= any(f"[{e}] screening: pass=True" in LOG.read_text(encoding="utf-8") for e in passed)
    else:
        log_ok &= "no candidate met screening rules; retain frozen v3 and stop" in LOG.read_text(encoding="utf-8")
    check("experiment output log records all five experiments and the decision", log_ok)

    doc = DOC.read_text(encoding="utf-8") if DOC.exists() else ""
    doc_ok = all(s in doc for s in [
        "combined-kl-g32", "E0", "E1", "E2", "E3", "E4", "Robust AWQ", "Adaptive clipping",
        "Combined reconstruction", "Outlier protection", "outlier", "projection",
        "No W4A8/W4A4", "production", "No automatic production promotion",
    ])
    if not passed:
        doc_ok &= "retain" in doc.lower() and ("stop" in doc.lower() or "cycle" in doc.lower())
    else:
        doc_ok &= dec["selected_candidate"] in doc
    check("v5 doc records the five experiments, metrics, and engineering decision", doc_ok)

    print(f"W4A16 V5 REPORT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
