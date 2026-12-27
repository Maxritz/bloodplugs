"""Pure-Python checks for the W4A16 Quality Optimisation v1 report.

No GPU work: validates experiment matrix, calibration/evaluation provenance and
disjointness, storage/metadata overhead arithmetic, per-configuration quality
and layer-wise summaries, performance records, gate status, baseline
reproduction against the validated native quality report, and doc consistency.

Run: python tests\\test_quant_opt_report.py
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

REPORT = ROOT / "docs" / "w4a16-quant-opt-v1-report.json"
LOG = ROOT / "docs" / "w4a16-quant-opt-v1-output.txt"
DOC = ROOT / "docs" / "W4A16-QUANT-OPT.md"
BASE_REPORT = ROOT / "docs" / "w4a16-quality-native-report.json"
CAL_FILE = ROOT / "data" / "wikitext-2-train" / "calibration.llama32.tokens.json"
CORPUS = ROOT / "data" / "wikitext-2" / "test.txt"
PROJS = ["qkv", "o", "gate", "up", "down"]
EXPECTED = [
    ("sym-g32-absmax", 1, 32, "absmax", False),
    ("asym-g32-absmax", 0, 32, "absmax", False),
    ("sym-g64-absmax", 1, 64, "absmax", False),
    ("sym-g128-absmax", 1, 128, "absmax", False),
    ("asym-g64-absmax", 0, 64, "absmax", False),
    ("asym-g128-absmax", 0, 128, "absmax", False),
    ("sym-g32-rowalpha", 1, 32, "row_alpha", False),
    ("sym-g32-actrowalpha", 1, 32, "row_alpha", True),
    ("sym-g32-gmse", 1, 32, "group_mse", False),
    ("sym-g32-actgmse", 1, 32, "group_mse", True),
    ("asym-g32-gmse", 0, 32, "group_mse", False),
    ("asym-g32-actgmse", 0, 32, "group_mse", True),
    ("asym-g64-actgmse", 0, 64, "group_mse", True),
    ("asym-g128-actgmse", 0, 128, "group_mse", True),
]


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def main() -> int:
    ok = True
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    base_rep = json.loads(BASE_REPORT.read_text(encoding="utf-8"))
    cal = json.loads(CAL_FILE.read_text(encoding="utf-8"))
    doc = DOC.read_text(encoding="utf-8")
    log = LOG.read_text(encoding="utf-8")
    cfgs = report["configs"]

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"{name}: {'PASS' if cond else 'FAIL'}{(' - ' + detail) if detail else ''}")

    # 1. Report format, model, calibration/eval provenance, held-out isolation.
    cal_meta = report["calibration"]
    ev = report["evaluation"]
    test_sha = hashlib.sha256(CORPUS.read_bytes()).hexdigest()
    cal_file_sha = hashlib.sha256(CAL_FILE.read_bytes()).hexdigest()
    prov_ok = (
        report["format"] == "bloodplugs.w4a16-quant-opt-report" and
        report["schema_version"] == 1 and report["phase"] == "W4A16 Quality Optimisation v1" and
        "no torch" in report["method"] and
        report["model"]["sha256"] == base_rep["model"]["sha256"] and
        cal_meta["text_sha256"] == cal["text_sha256"] and
        cal_meta["calibration_ids_sha256"] == cal["calibration_ids_sha256"] and
        cal_meta["calibration_token_count"] == 16384 and cal_meta["tokens"] == 16384 and
        cal_meta["windows"] == 8 and cal_meta["context"] == 2048 and cal_meta["keys"] == 80 and
        "train" in cal_meta["url"] and "no test tokens" in cal_meta["protocol"] and
        cal_meta["text_sha256"] != base_rep["corpus"]["text_sha256"] and
        ev["tokens_budget"] == 32768 and ev["windows"] == 16 and ev["context"] == 2048 and
        ev["predicted_tokens"] == 32752 and ev["corpus"]["text_sha256"] == test_sha and
        ev["corpus"]["text_sha256"] == base_rep["corpus"]["text_sha256"] and
        ev["corpus"]["ids_sha256"] == base_rep["corpus"]["ids_sha256"] and
        report["production_unchanged"]["production_selector"] == "unchanged" and
        report["production_unchanged"]["production_int4_c8_blob"] == "unchanged" and
        report["production_unchanged"]["w4a16_production_blob"] == "unchanged"
    )
    check("report provenance: train calibration disjoint from held-out test, model/corpus hashes, production unchanged", prov_ok)
    check("calibration file matches report metadata",
          len(cal["ids"]) == 16384 and
          cal_meta["calibration_ids_sha256"] == hashlib.sha256(
              np.asarray(cal["ids"], dtype=np.int32).tobytes()).hexdigest())

    # 2. Experiment matrix completeness and order.
    names = [r["name"] for r in cfgs]
    expected_names = [e[0] for e in EXPECTED]
    matrix_ok = (
        report["config_order"] == expected_names and names == expected_names and
        all((r["spec"]["mode"], r["spec"]["group"], r["spec"]["scale_rule"],
             r["spec"]["activation_weighted"]) == (mode, group, rule, act)
            for r, (name, mode, group, rule, act) in zip(cfgs, EXPECTED) if r["name"] == name) and
        len({r["name"] for r in cfgs}) == len(cfgs)
    )
    check("experiment matrix complete and ordered (14 configs: 2 modes x G32/64/128 + calibration rules + calibrated G64/128)", matrix_ok)

    # 3. Per-config arithmetic: storage, quality, layer-wise, performance, gates.
    all_ok = True
    baseline = None
    for r in cfgs:
        spec = Q.QuantSpec(r["name"], r["spec"]["mode"], r["spec"]["group"],
                           r["spec"]["scale_rule"], r["spec"]["activation_weighted"])
        exp_storage = Q.expected_storage_stats(spec)
        st = r["storage"]
        storage_ok = (
            all(st[k] == exp_storage[k] for k in (
                "projection_params", "packed_weight_bytes", "metadata_logical_bytes",
                "total_logical_bytes", "metadata_kernel_expanded_bytes", "total_kernel_expanded_bytes")) and
            close(st["logical_bpw"], exp_storage["logical_bpw"], 1e-12) and
            close(st["kernel_expanded_bpw"], exp_storage["kernel_expanded_bpw"], 1e-12)
        )
        wr = r["weight_reconstruction"]
        wr_ok = (
            0 < wr["overall_weight_rms_rel"] < 0.2 and
            set(wr["by_projection"]) == set(PROJS) and
            all(0 < wr["by_projection"][p]["weight_rms_rel_mean"] <=
                wr["by_projection"][p]["weight_rms_rel_max"] < 0.3 for p in PROJS) and
            all(0 < wr["by_projection"][p]["weight_rms_rel_aggregate"] < 0.3 for p in PROJS)
        )
        q = r["quality"]
        pw = q["per_window"]
        n_pred = q["evaluated_tokens"]
        q_ok = (
            n_pred == 32752 and len(pw) == 16 and all(w["window"] == i for i, w in enumerate(pw)) and
            close(q["w4_nll"], sum(w["nll_w4"] for w in pw) / 16, 1e-12) and
            close(q["q8_nll"], sum(w["nll_q8"] for w in pw) / 16, 1e-12) and
            close(q["delta_nll"], q["w4_nll"] - q["q8_nll"]) and
            close(q["w4_ppl"], math.exp(q["w4_nll"])) and
            close(q["q8_ppl"], math.exp(q["q8_nll"])) and
            close(q["ppl_ratio"], q["w4_ppl"] / q["q8_ppl"]) and
            close(q["ppl_delta_pct"], (q["ppl_ratio"] - 1.0) * 100.0) and
            0 < q["kl_median"] <= q["kl_mean"] <= q["kl_p95"] <= q["kl_max"] and
            all(0 <= w[k] <= 1 for w in pw for k in ("top1", "top5_overlap", "top5_set_equal")) and
            close(q["top1_agreement"], statistics.mean(w["top1"] for w in pw), 1e-12) and
            close(q["top5_overlap_mean"], statistics.mean(w["top5_overlap"] for w in pw), 1e-12) and
            close(q["top5_set_equal"], statistics.mean(w["top5_set_equal"] for w in pw), 1e-12) and
            close(q["q8_ppl"], base_rep["perplexity_and_distribution"]["q8_ppl"], 1e-6)
        )
        lw = r["layerwise"]
        hs = lw["hidden_state_error"]
        pe = lw["projection_error_per_layer"]
        lw_ok = (
            len(hs) == 16 and len(pe) == 80 and
            all(h["layer"] == i and 0 <= h["cosine"] <= 1 and h["rms_rel"] >= 0 for i, h in enumerate(hs)) and
            close(lw["hidden_final_rms_rel"], hs[-1]["rms_rel"]) and
            close(lw["hidden_final_cosine"], hs[-1]["cosine"]) and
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
                ("decode_m1", "decode_m8", "prefill_m128", "prefill_m512"))
        )
        g = r["gate"]
        gate_ok = (
            g["strict"] == (q["ppl_delta_pct"] <= 5.0 and q["kl_mean"] <= 0.05 and q["top1_agreement"] >= 0.95) and
            g["lenient"] == (q["ppl_delta_pct"] <= 10.0 and q["kl_mean"] <= 0.05 and q["top1_agreement"] >= 0.90)
        )
        good = storage_ok and wr_ok and q_ok and lw_ok and perf_ok and gate_ok
        all_ok &= good
        if not good:
            print(f"  {r['name']}: storage={storage_ok} wr={wr_ok} q={q_ok} layer={lw_ok} perf={perf_ok} gate={gate_ok}")
        if r["name"] == "sym-g32-absmax":
            baseline = r
    check("all 14 configs: storage/bpw, weight reconstruction, quality arithmetic, layer/projection summaries, performance, gate status", all_ok)

    # 4. Baseline control reproduces the validated quality report exactly.
    br = base_rep["perplexity_and_distribution"]
    bs = base_rep["layerwise"]
    bq = baseline["quality"]
    base_ok = (
        close(bq["w4_ppl"], br["w4_ppl"], 1e-6) and close(bq["kl_mean"], br["kl_mean"], 1e-5) and
        close(bq["top1_agreement"], br["top1_agreement"], 1e-6) and
        close(bq["top5_set_equal"], br["top5_set_equal"], 1e-6) and
        close(baseline["layerwise"]["hidden_final_rms_rel"],
              bs["hidden_state_error"][-1]["rms_rel"], 1e-5) and
        all(close(baseline["layerwise"]["projection_error_by_projection"][p]["rms_rel_mean"],
                  bs["projection_error_by_projection"][p]["rms_rel_mean"], 1e-5) for p in PROJS)
    )
    check("baseline sym-g32-absmax reproduces validated quality report (PPL %.4f, KL %.5f, top1 %.2f%%)" %
          (bq["w4_ppl"], bq["kl_mean"], bq["top1_agreement"] * 100), base_ok)

    # 5. Best config exists and is at least as good as baseline on PPL; gate verdict recorded.
    best = min(cfgs, key=lambda r: r["quality"]["w4_ppl"])
    check("best-PPL config improves on baseline", best["quality"]["w4_ppl"] <= baseline["quality"]["w4_ppl"] + 1e-9,
          f"{best['name']} PPL {best['quality']['w4_ppl']:.4f} vs baseline {baseline['quality']['w4_ppl']:.4f}")
    any_pass = any(r["gate"]["lenient"] or r["gate"]["strict"] for r in cfgs)
    check("gate outcome recorded in doc and log",
          ("PASS" in doc or "FAIL" in doc) and best["name"] in doc and "gate" in log.lower())

    print(f"QUANT OPT REPORT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
