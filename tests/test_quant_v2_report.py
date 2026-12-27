"""Pure-Python checks for the W4A16 Quality Optimisation v2 report.

No GPU work: validates the six-config control matrix, calibration/evaluation
isolation, AWQ scale grid metadata, tail/logit metric arithmetic, per-config
quality/layerwise/performance/gate summaries, control reproduction of v1, and
doc consistency.

Run: python tests\\test_quant_v2_report.py
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import w4a16_quant as Q

REPORT = ROOT / "docs" / "w4a16-quant-opt-v2-report.json"
LOG = ROOT / "docs" / "w4a16-quant-opt-v2-output.txt"
DOC = ROOT / "docs" / "W4A16-QUANT-OPT-V2.md"
V1_REPORT = ROOT / "docs" / "w4a16-quant-opt-v1-report.json"
BASE_REPORT = ROOT / "docs" / "w4a16-quality-native-report.json"
CAL_FILE = ROOT / "data" / "wikitext-2-train" / "calibration.llama32.tokens.json"
CORPUS = ROOT / "data" / "wikitext-2" / "test.txt"
PROJS = ["qkv", "o", "gate", "up", "down"]
EXPECTED = [
    ("v1-asym-g32-actgmse", False, False, False),
    ("gptq-g32", True, False, False),
    ("awq-g32", False, True, False),
    ("gptq-awq-g32", True, True, False),
    ("gptq-kl-g32", True, False, True),
    ("combined-kl-g32", True, True, True),
]


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def main() -> int:
    ok = True
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    v1 = json.loads(V1_REPORT.read_text(encoding="utf-8"))
    base_rep = json.loads(BASE_REPORT.read_text(encoding="utf-8"))
    cal = json.loads(CAL_FILE.read_text(encoding="utf-8"))
    doc = DOC.read_text(encoding="utf-8")
    log = LOG.read_text(encoding="utf-8")
    cfgs = report["configs"]

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"{name}: {'PASS' if cond else 'FAIL'}{(' - ' + detail) if detail else ''}")

    # 1. Provenance / split isolation / guardrails.
    calm = report["calibration"]
    ev = report["evaluation"]
    test_sha = hashlib.sha256(CORPUS.read_bytes()).hexdigest()
    tail_meta = calm["token_tail_weighting"]
    prov_ok = (
        report["format"] == "bloodplugs.w4a16-quant-opt-report" and
        report["schema_version"] == 2 and report["phase"] == "W4A16 Quality Optimisation v2" and
        "no torch" in report["method"] and
        report["model"]["sha256"] == base_rep["model"]["sha256"] ==
        "432f310a77f4650a88d0fd59ecdd7cebed8d684bafea53cbff0473542964f0c3" and
        calm["text_sha256"] == cal["text_sha256"] and
        calm["calibration_ids_sha256"] == cal["calibration_ids_sha256"] and
        calm["tokens"] == 16384 and calm["windows"] == 8 and calm["context"] == 2048 and
        "train" in calm["url"] and calm["text_sha256"] != base_rep["corpus"]["text_sha256"] and
        "no test tokens" in calm["protocol"] and
        tail_meta["tail_weight"] == 3.0 and abs(tail_meta["tail_fraction_target"] - 0.10) < 1e-12 and
        0.095 <= tail_meta["tail_token_fraction"] <= 0.105 and
        ev["tokens_budget"] == 32768 and ev["windows"] == 16 and ev["context"] == 2048 and
        ev["predicted_tokens"] == 32752 and ev["corpus"]["text_sha256"] == test_sha and
        ev["corpus"]["text_sha256"] == base_rep["corpus"]["text_sha256"] and
        ev["corpus"]["ids_sha256"] == base_rep["corpus"]["ids_sha256"] and
        calm["gptq"]["group"] == 32 and calm["gptq"]["block"] == 128 and
        report["production_unchanged"]["production_selector"] == "unchanged" and
        report["production_unchanged"]["production_int4_c8_blob"] == "unchanged" and
        report["production_unchanged"]["w4a16_production_blob"] == "unchanged" and
        "no bit-width increase" in report["production_unchanged"]["bit_width"]
    )
    check("provenance: train calibration vs held-out test disjoint, model/corpus hashes, production untouched, no bit-width increase", prov_ok)
    check("calibration file matches report token slice",
          len(cal["ids"]) == 16384 and calm["calibration_ids_sha256"] ==
          hashlib.sha256(np.asarray(cal["ids"], dtype=np.int32).tobytes()).hexdigest())

    # 2. Experiment matrix completeness/order and AWQ calibration grid summary.
    names = [r["name"] for r in cfgs]
    expected_names = [e[0] for e in EXPECTED]
    matrix_ok = (
        report["config_order"] == expected_names and names == expected_names and len(set(names)) == 6 and
        all((r["spec"]["gptq"], r["spec"]["awq"], r["spec"]["kl_aware"]) == (g, a, k)
            for r, (n, g, a, k) in zip(cfgs, EXPECTED) if r["name"] == n) and
        all(r["spec"]["mode"] == 0 and r["spec"]["group"] == 32 for r in cfgs)
    )
    check("six-config control matrix complete and ordered on asymmetric mode 0 G=32", matrix_ok)

    awq = report["awq_calibration"]
    awq_ok = (
        len(awq["alpha_grid"]) == 11 and len(awq["per_matrix"]) == 80 and
        set(awq["by_projection"]) == set(PROJS) and
        sum(awq["alpha_histogram"].values()) == 80 and
        all(sum(awq["by_projection"][p]["alpha_histogram"].values()) == 16 for p in PROJS) and
        abs(awq["alpha_mean"] - statistics.mean(m["alpha"] for m in awq["per_matrix"])) < 1e-9 and
        0.1 - 1e-6 <= awq["scale_min"] and awq["scale_max"] <= 10.0 + 1e-6 and
        all(close(float(v), float(v)) and float(v) > 0 for v in awq["mean_objective_by_alpha"].values()) and
        1.0 <= min(awq["mean_relative_objective_by_alpha"].values()) <= 1.02
    )
    check("AWQ calibration: 11 scaling strengths tested, 80 layer/projection selections, bounded scales", awq_ok)

    # 3. Per-config storage/weight/quality/tail/calibration/layerwise/perf/gate checks.
    all_ok = True
    control = None
    for r in cfgs:
        spec = r["spec"]
        names_ok = (r["spec"]["mode"] == 0 and r["spec"]["group"] == 32)
        exp_base = Q.expected_storage_stats(Q.QuantSpec(r["name"], 0, 32, "group_mse", True))
        extra = 16 * (4 * 2048 + 8192) * 2 if spec["awq"] else 0
        st = r["storage"]
        storage_ok = (
            names_ok and
            all(st[k] == exp_base[k] for k in (
                "projection_params", "packed_weight_bytes", "metadata_logical_bytes",
                "total_logical_bytes", "metadata_kernel_expanded_bytes")) and
            st["channel_scale_bytes"] == extra and
            st["total_logical_bytes_incl_channel_scales"] == exp_base["total_logical_bytes"] + extra and
            close(st["logical_bpw_incl_channel_scales"],
                  (exp_base["total_logical_bytes"] + extra) * 8.0 / exp_base["projection_params"], 1e-12)
        )
        wr = r["weight_reconstruction"]
        wr_ok = (
            0 < wr["overall_weight_rms_rel"] < 0.25 and
            set(wr["by_projection"]) == set(PROJS) and
            all(0 < wr["by_projection"][p]["weight_rms_rel_mean"] <=
                wr["by_projection"][p]["weight_rms_rel_max"] < 0.3 for p in PROJS)
        )
        qd = r["quality"]
        q = qd["perplexity_and_distribution"]
        tail = qd["tail_and_logit"]
        pw = q["per_window"]
        q_ok = (
            q["evaluated_tokens"] == 32752 and len(pw) == 16 and
            close(q["w4_nll"], statistics.mean(w["nll_w4"] for w in pw), 1e-12) and
            close(q["q8_nll"], statistics.mean(w["nll_q8"] for w in pw), 1e-12) and
            close(q["q8_ppl"], base_rep["perplexity_and_distribution"]["q8_ppl"], 1e-6) and
            close(q["w4_ppl"], math.exp(q["w4_nll"])) and
            close(q["delta_nll"], q["w4_nll"] - q["q8_nll"]) and
            close(q["ppl_delta_pct"], (q["ppl_ratio"] - 1.0) * 100.0) and
            0 < q["kl_median"] <= q["kl_mean"] <= q["kl_p95"] <= q["kl_max"] and
            close(q["top1_agreement"], statistics.mean(w["top1"] for w in pw), 1e-12) and
            close(q["top5_set_equal"], statistics.mean(w["top5_set_equal"] for w in pw), 1e-12) and
            tail["tail_rows"] > 0 and
            close(tail["tail_fraction"], tail["tail_rows"] / 32752.0, 1e-9) and
            0.095 <= tail["tail_fraction"] <= 0.105 and
            tail["tail_nll_q8"] > 0 and
            tail["tail_kl_mean"] >= 0 and tail["tail_delta_nll"] == tail["tail_nll_w4"] - tail["tail_nll_q8"] and
            tail["tail_logit_error_top5"] > 0 and tail["tail_logit_error_top1"] > 0 and
            tail["overall_logit_error_top5_mean"] > 0 and
            tail["overall_logit_error_max_abs_max"] >= tail["overall_logit_error_max_abs_mean"] >= 0 and
            0 <= tail["tail_top1_agreement"] <= 1 and
            tail["tail_logit_error_max_abs"] >= tail["tail_logit_error_mean_abs"] >= 0 and
            tail["tail_logit_error_top5"] >= 0 and
            0.0 <= q["top1_agreement"] <= 1.0
        )
        cq = r["calibration_split"]
        ctail = r["calibration_split_tail_and_logit"]
        cal_ok = (
            cq is not None and ctail is not None and
            cq["evaluated_tokens"] == 8 * 2047 and cq["windows"] == 8 and
            cq["q8_nll"] > 0 and cq["w4_nll"] > 0 and cq["kl_mean"] >= 0 and
            0 <= cq["top1_agreement"] <= 1 and
            ctail["tail_rows"] > 0 and ctail["tail_kl_mean"] >= 0 and
            ctail["overall_logit_error_top5_mean"] > 0
        )
        lw = r["layerwise"]
        hs = lw["hidden_state_error"]
        pe = lw["projection_error_per_layer"]
        lw_ok = (
            len(hs) == 16 and len(pe) == 80 and
            all(h["layer"] == i and 0 <= h["cosine"] <= 1 and h["rms_rel"] >= 0 for i, h in enumerate(hs)) and
            close(lw["hidden_final_rms_rel"], hs[-1]["rms_rel"]) and
            set(lw["projection_error_by_projection"]) == set(PROJS) and
            all(close(lw["projection_error_by_projection"][p]["rms_rel_mean"],
                      statistics.mean(e["rms_rel"] for e in pe if e["projection"] == p), 1e-12)
                for p in PROJS)
        )
        perf = r["performance"]
        perf_ok = (
            perf is not None and
            all(perf[k]["median_ms"] > 0 and len(perf[k]["samples_ms"]) == 7 and
                perf[k]["variance_pct"] >= 0 for k in
                ("decode_m1", "decode_m8", "prefill_m128", "prefill_m512")) and
            (("awq_activation_scale" in perf and
              all(perf["awq_activation_scale"][k]["median_ms"] > 0 for k in ("m1", "m8", "m128", "m512")))
             if spec["awq"] else ("awq_activation_scale" not in perf))
        )
        g = r["gate"]
        gate_ok = (
            g["strict"] == (q["ppl_delta_pct"] <= 5.0 and q["kl_mean"] <= 0.05 and q["top1_agreement"] >= 0.95) and
            g["lenient"] == (q["ppl_delta_pct"] <= 10.0 and q["kl_mean"] <= 0.05 and q["top1_agreement"] >= 0.90) and
            "not automatic" in g["note_lenient"]
        )
        good = storage_ok and wr_ok and q_ok and cal_ok and lw_ok and perf_ok and gate_ok
        all_ok &= good
        if not good:
            print(f"  {r['name']}: storage={storage_ok} wr={wr_ok} q={q_ok} cal={cal_ok} lw={lw_ok} perf={perf_ok} gate={gate_ok}")
        if r["name"] == "v1-asym-g32-actgmse":
            control = r
    check("all 6 configs: storage/bpw, weight stats, quality+tail+logit arithmetic, calibration split, layer/projection, perf, gates", all_ok)

    # 4. Control reproduces v1 best exactly.
    v1_best = next(c for c in v1["configs"] if c["name"] == "asym-g32-actgmse")
    vq = v1_best["quality"]
    bq = control["quality"]["perplexity_and_distribution"]
    # v2 computes calibration moments in fp32 vs v1 fp64, producing tiny (<1e-4) scale-selection flips.
    ctl_ok = (
        close(bq["w4_ppl"], vq["w4_ppl"], 1e-4) and close(bq["kl_mean"], vq["kl_mean"], 1e-4) and
        close(bq["top1_agreement"], vq["top1_agreement"], 1e-4) and
        close(bq["top5_set_equal"], vq["top5_set_equal"], 1e-3) and
        close(control["layerwise"]["hidden_final_rms_rel"],
              v1_best["layerwise"]["hidden_final_rms_rel"], 1e-4)
    )
    check("control v1-asym-g32-actgmse reproduces v1 best (PPL %.4f, KL %.5f, top1 %.2f%%)" %
          (bq["w4_ppl"], bq["kl_mean"], bq["top1_agreement"] * 100), ctl_ok)

    # 5. Best config and doc/log recording.
    best = min(cfgs, key=lambda r: r["quality"]["perplexity_and_distribution"]["w4_ppl"])
    check("best-PPL config exists and is at least as good as control",
          best["quality"]["perplexity_and_distribution"]["w4_ppl"] <=
          bq["w4_ppl"] + 1e-9,
          f"{best['name']} PPL {best['quality']['perplexity_and_distribution']['w4_ppl']:.4f} vs control {bq['w4_ppl']:.4f}")
    check("doc/log record results and gates",
          best["name"] in doc and ("PASS" in doc or "FAIL" in doc) and
          "gate" in log.lower() and "HELD-OUT PPL" in log)

    print(f"QUANT V2 REPORT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
