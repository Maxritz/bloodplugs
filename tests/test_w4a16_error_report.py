"""Unit, negative and (when present) live-report validation for error propagation.

Workstream C tests: metric aggregation/joining, missing/duplicated/misaligned
records, KL direction/masking, frequency buckets, parity fields, provenance and
run-status fields, schema validation and synthetic example report.
Run: python tests\\test_w4a16_error_report.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import w4a16_error_capture as CAP
import w4a16_error_report as REP

SCHEMA_PATH = ROOT / "docs" / "w4a16-error-propagation.schema.json"
EXAMPLE = ROOT / "docs" / "w4a16-error-propagation-example-synthetic.json"
REPORT = ROOT / "docs" / "w4a16-error-propagation-report.json"
CSV = ROOT / "docs" / "w4a16-error-propagation-results.csv"
LOG = ROOT / "docs" / "w4a16-error-propagation-run.log"
D1M = ROOT / "data" / "error-propagation" / "d1-tinystories-v2-valid.manifest.json"
D2M = ROOT / "data" / "error-propagation" / "d2-dolly-15k.manifest.json"


def expect_capture_error(fn, needle=None):
    try:
        fn()
    except CAP.CaptureError as e:
        if needle is not None and needle not in str(e):
            raise AssertionError(f"expected CaptureError containing {needle!r}, got {str(e)!r}")
        return True
    raise AssertionError("expected CaptureError was not raised")


def validate_with_schema(report: dict, schema: dict) -> list[str]:
    import jsonschema
    v = jsonschema.Draft7Validator(schema)
    return [f"{list(e.path)}: {e.message}" for e in v.iter_errors(report)]


def main() -> int:
    ok = True
    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{name}: {'PASS' if cond else 'FAIL'}{(' - ' + detail) if detail else ''}")

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    # 0. Workstream B: D1/D2 manifests, immutable tokenised inputs, prior-use check, sealed D2
    d1m = json.loads(D1M.read_text(encoding="utf-8"))
    d2m = json.loads(D2M.read_text(encoding="utf-8"))
    d1_in = ROOT / d1m["input_file"]
    d2_in = ROOT / d2m["input_file"]
    d1_ids = json.loads(d1_in.read_text(encoding="utf-8"))["ids"]
    d2_ids = json.loads(d2_in.read_text(encoding="utf-8"))["ids"]
    prior_hashes = set()
    for p in (ROOT / "data").glob("*/provenance.json"):
        try:
            prov = json.loads(p.read_text(encoding="utf-8"))
            for v in prov.values():
                if isinstance(v, dict):
                    for k in ("text_sha256", "slice_ids_sha256"):
                        if k in v:
                            prior_hashes.add(v[k])
        except Exception:
            pass
    prior_hashes.add(json.loads((ROOT / "docs" / "w4a16-v3-frozen-candidate.json").read_text(encoding="utf-8"))["calibration"]["full_ids_sha256"])
    d1d2_ok = (
        d1m["format"] == d2m["format"] == "bloodplugs.w4a16-error-corpus-manifest" and
        d1m["corpus_id"] == "D1" and d1m["role"] == "diagnostic_corpus" and d1m["blind_confirmation"] is False and
        d2m["corpus_id"] == "D2" and d2m["role"] == "sealed_confirmation_corpus" and
        d2m["sealed"] is True and d2m["evaluated"] is False and d2m["blind_confirmation"] is True and
        d1m["prior_use_check"]["prior_use_match"] is False and d2m["prior_use_check"]["prior_use_match"] is False and
        any("WikiText-2" in x for x in d1m["prior_use_check"]["prior_corpora_excluded"]) and
        any("Penn Treebank" in x for x in d1m["prior_use_check"]["prior_corpora_excluded"]) and
        any("Gutenberg" in x for x in d1m["prior_use_check"]["prior_corpora_excluded"]) and
        hashlib.sha256(d1_in.read_bytes()).hexdigest() == d1m["input_file_sha256"] and
        hashlib.sha256(d2_in.read_bytes()).hexdigest() == d2m["input_file_sha256"] and
        hashlib.sha256(np.asarray(d1_ids, dtype=np.int32).tobytes()).hexdigest() == d1m["slice_token_ids_sha256"] and
        hashlib.sha256(np.asarray(d2_ids, dtype=np.int32).tobytes()).hexdigest() == d2m["slice_token_ids_sha256"] and
        len(d1_ids) == d1m["token_count"] == 16384 and len(d2_ids) == d2m["token_count"] == 16384 and
        d1m["windows"] == d2m["windows"] == 8 and d1m["context"] == d2m["context"] == 2048 and
        d1m["predicted_tokens"] == d2m["predicted_tokens"] == 16376 and
        d1m["bos_added"] is True and d2m["bos_added"] is True and
        d1m["slice_token_ids_sha256"] not in prior_hashes and d2m["slice_token_ids_sha256"] not in prior_hashes and
        d1m["slice_token_ids_sha256"] != d2m["slice_token_ids_sha256"] and
        "CDLA-Sharing-1.0" in d1m["license"] and "CC-BY-SA-3.0" in d2m["license"]
    )
    check("D1/D2 manifests: immutable tokenised inputs, hashes, prior-use exclusion, D2 sealed and unevaluated", d1d2_ok)

    # 1. metric definitions and aggregation/joining
    rng = np.random.default_rng(9)
    windows = 2
    ref_rec = CAP.CaptureRecorder("q8_ref", raw_budget_bytes=0)
    cand_rec = CAP.CaptureRecorder("w4a16_v3", raw_budget_bytes=0)
    point_rows = []
    for w in range(windows):
        for l in range(CAP.LAYERS):
            for p in CAP.CAPTURE_POINTS:
                width = CAP.EXPECTED_WIDTH[p]
                dt = np.float16 if CAP.EXPECTED_DTYPE[p] == "float16" else np.float32
                ref = rng.standard_normal((3, width)).astype(dt)
                cand = (ref.astype(np.float32) + 0.02 * rng.standard_normal((3, width)).astype(np.float32)).astype(dt)
                a = ref_rec.record(w, l, p, ref); b = cand_rec.record(w, l, p, cand)
                m = CAP.tensor_error_metrics(ref, cand)
                point_rows.append({"window": w, "layer": l, "point": p,
                                   "projection": CAP.PROJECTION_POINT_TO_PROJECTION.get(p),
                                   "tokens": 3, "width": width, "numel": 3 * width, **m,
                                   "reference_sha256": a["sha256"], "candidate_sha256": b["sha256"]})
    lm, pm = REP.build_layer_and_projection_metrics(point_rows, windows=windows)
    join_ok = (
        len(lm["hidden_state"]) == 16 and len(lm["residual_stream"]) == 16 and
        set(pm["per_projection"]) == {"qkv", "o", "gate", "up", "down"} and
        pm["per_projection"]["gate"]["aggregate"]["windows"] == 2 * 16 and
        lm["hidden_state"][0]["input"]["windows"] == 2 and
        lm["residual_stream"][0]["ffn_residual_after_add"]["windows"] == 2 and
        abs(pm["per_projection"]["qkv"]["aggregate"]["mean"]["rms_abs"] -
            np.mean([r["rms_abs"] for r in point_rows if r["point"] == "qkv_output"])) < 1e-15
    )
    bad_lm = [dict(r) for r in point_rows]
    bad_lm[0] = dict(bad_lm[0], window=1)  # duplicate key (1, layer, point)
    mismatch_ok = [
        expect_capture_error(lambda: REP.build_layer_and_projection_metrics(bad_lm, windows=windows), "duplicate"),
        expect_capture_error(lambda: REP.build_layer_and_projection_metrics(point_rows[:-1], windows=windows), "missing"),
    ]
    check("per-layer hidden/residual and per-projection aggregation joins by window/layer/point", join_ok and all(mismatch_ok))

    # 2. final logits, KL direction, masking and first disagreement
    rows_per_window = 3
    token_rows = []
    top1 = {0: [1, 0, 1], 1: [1, 1, 1]}
    for w in range(windows):
        for pos in range(rows_per_window):
            token_rows.append({
                "window": w, "position": pos, "target_id": [0, 2, 10][pos],
                "kl_q8_ref_w4": 0.01 * (pos + 1) + 0.02 * w, "temperature": REP.TEMPERATURE,
                "nll_q8_ref": 2.0 + pos, "nll_w4": 2.1 + pos + 0.05 * w,
                "top1_agree": top1[w][pos], "q8_top1_id": 5 + pos,
                "w4_top1_id": 5 + pos if top1[w][pos] else 99,
            })
    fl = REP.final_logit_summary(token_rows, windows=windows, rows_per_window=rows_per_window)
    fd = fl["first_disagreement"]
    fl_ok = (
        fl["kl_direction"] == REP.KL_DIRECTION and fl["rows"] == 6 and
        abs(fl["kl_mean"] - np.mean([r["kl_q8_ref_w4"] for r in token_rows])) < 1e-15 and
        fd["sequences_no_disagreement"] == 1 and fd["sequences_with_disagreement"] == 1 and
        fd["per_sequence"][0]["first_disagreement_position"] == 1 and
        fd["per_sequence"][0]["matching_prefix_rows"] == 1 and
        fd["per_sequence"][1]["first_disagreement_position"] is None and
        fd["per_sequence"][1]["no_disagreement"] is True and
        abs(fd["fraction_sequences_no_disagreement"] - 0.5) < 1e-12 and
        abs(fl["top1_agreement"] - 5 / 6) < 1e-12
    )
    dup_tok = [dict(r) for r in token_rows]; dup_tok[1] = dict(dup_tok[1], position=0)
    miss_tok = token_rows[:-1]
    tok_guard = [
        expect_capture_error(lambda: REP.final_logit_summary(dup_tok, windows=windows, rows_per_window=rows_per_window), "duplicate"),
        expect_capture_error(lambda: REP.final_logit_summary(miss_tok, windows=windows, rows_per_window=rows_per_window), "missing"),
    ]
    check("final-logit KL direction, top-1 agreement, first disagreement and token row guards", fl_ok and all(tok_guard))

    # 3. token-frequency bucket accounting
    freq_ids = [2, 2] + [10] * 10 + [3] * 5 + [7] * 3  # target ids 0(unseen), 2(rare), 10(mid)
    fr_token_rows = [dict(r) for r in token_rows]
    for w in range(windows):
        for pos in range(rows_per_window):
            fr_token_rows[w * rows_per_window + pos]["target_id"] = [0, 2, 10][pos]
    freq = REP.build_frequency_report(fr_token_rows, freq_ids, "synthetic://freq", "0" * 64,
                                      source_description="synthetic declared frequency source")
    b = freq["buckets"]
    freq_ok = (
        freq["source"]["candidate_output_independent"] is True and
        freq["bucket_boundaries"] == {"unseen": "count == 0", "rare": "1 <= count <= 4",
                                      "mid": "5 <= count <= 49", "common": "count >= 50"} and
        b["unseen"]["rows"] == 2 and b["rare"]["rows"] == 2 and b["mid"]["rows"] == 2 and b["common"]["rows"] == 0 and
        abs(sum(x["fraction"] for x in b.values()) - 1.0) < 1e-12 and
        abs(sum(x["rows"] for x in b.values()) - 6) == 0 and
        all(r["frequency_bucket"] in b and r["target_frequency_count"] == len([x for x in freq_ids if x == r["target_id"]])
            for r in fr_token_rows)
    )
    check("token-frequency buckets unseen/rare/mid/common accounting with declared independent source", freq_ok)

    # 4. synthetic example report + schema validation + negative schema tests
    syn = REP.build_synthetic_example_report()
    syn_errors = validate_with_schema(syn, schema)
    check("synthetic example report validates against versioned JSON schema", len(syn_errors) == 0, str(syn_errors[:2]))
    check("synthetic example is clearly marked as fixture, not live model run",
          syn.get("synthetic_example") is True and "SYNTHETIC" in syn["phase"] and
          "synthetic" in syn["conclusion"]["rationale"].lower())
    neg1 = json.loads(json.dumps(syn)); neg1.pop("final_logits")
    neg2 = json.loads(json.dumps(syn)); neg2["format"] = "wrong"
    neg3 = json.loads(json.dumps(syn)); neg3["evaluator"]["kl_direction"] = "KL(W4 || Q8)"
    neg4 = json.loads(json.dumps(syn)); neg4["conclusion"]["decision_outcome"] = "pending_analysis"
    check("schema rejects missing required fields, wrong format, wrong KL direction and invalid decision enum",
          all(len(validate_with_schema(x, schema)) > 0 for x in (neg1, neg2, neg3, neg4)))
    if EXAMPLE.exists():
        ex = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        check("committed synthetic example report matches generator/schema",
              ex == syn and len(validate_with_schema(ex, schema)) == 0)
    else:
        check("committed synthetic example report present", False)

    # 5. actual live report (after the single controlled GPU run)
    if REPORT.exists():
        r = json.loads(REPORT.read_text(encoding="utf-8"))
        errs = validate_with_schema(r, schema)
        d1 = json.loads(D1M.read_text(encoding="utf-8"))
        d2 = json.loads(D2M.read_text(encoding="utf-8"))
        live_ok = (
            len(errs) == 0 and r["run_status"]["diagnostic_complete"] is True and
            r["run_status"]["missing_records"] == 0 and r["run_status"]["missing_record_ids"] == [] and
            r["run_status"]["parity_passed_both_paths"] is True and
            r["run_status"]["d2_sealed_unevaluated"] is True and
            r["run_status"]["input_alignment_verified"] is True and
            r["datasets"]["D1"]["manifest_sha256"] == hashlib.sha256(D1M.read_bytes()).hexdigest() and
            r["datasets"]["D1"]["input_file_sha256"] == d1["input_file_sha256"] and
            r["datasets"]["D1"]["token_count"] == d1["token_count"] == 16384 and
            r["datasets"]["D1"]["windows"] == 8 and r["datasets"]["D1"]["context"] == 2048 and
            r["datasets"]["D1"]["blind_confirmation"] is False and
            r["datasets"]["D2"]["sealed"] is True and r["datasets"]["D2"]["evaluated"] is False and
            r["datasets"]["D2"]["manifest_sha256"] == hashlib.sha256(D2M.read_bytes()).hexdigest() and
            r["datasets"]["D2"]["results_available"] is False and
            r["datasets"]["D2"]["input_file_sha256"] == d2["input_file_sha256"] and
            r["final_logits"]["kl_direction"] == REP.KL_DIRECTION and
            r["evaluator"]["kl_direction"] == REP.KL_DIRECTION and
            r["final_logits"]["rows"] == 16376 and r["final_logits"]["windows"] == 8 and
            r["layer_metrics"]["hidden_state"] and len(r["layer_metrics"]["hidden_state"]) == 16 and
            len(r["layer_metrics"]["residual_stream"]) == 16 and
            set(r["projection_metrics"]["per_projection"]) == {"qkv", "o", "gate", "up", "down"} and
            all(len(r["projection_metrics"]["per_projection"][p]["per_layer"]) == 16
                for p in r["projection_metrics"]["per_projection"]) and
            all(r["parity"]["instrumented_vs_uninstrumented"][v]["passed"] is True and
                r["parity"]["instrumented_vs_uninstrumented"][v]["bit_exact"] is True
                for v in ("q8_ref", "w4a16_v3")) and
            r["capture_manifest"]["variants"]["q8_ref"]["recorded_records"] == 1408 and
            r["capture_manifest"]["variants"]["w4a16_v3"]["recorded_records"] == 1408 and
            r["capture_manifest"]["variants"]["q8_ref"]["missing_count"] == 0 and
            r["capture_manifest"]["variants"]["w4a16_v3"]["missing_count"] == 0 and
            r["token_frequency"]["source"]["candidate_output_independent"] is True and
            abs(sum(v["fraction"] for v in r["token_frequency"]["buckets"].values()) - 1.0) < 1e-9 and
            all(v["rows"] == 0 or v["mean_kl_q8_ref_w4"] >= 0 for v in r["token_frequency"]["buckets"].values()) and
            r["conclusion"]["decision_outcome"] in ("freeze_w4a16_research", "one_bounded_followup_experiment") and
            r["conclusion"]["d2_status"] == "sealed_unevaluated" and
            r["conclusion"]["production_unchanged"] is True and
            len(r["observations"]) >= 1 and len(r["interpretations"]) >= 1 and len(r["unresolved_questions"]) >= 1 and
            all(r["production_unchanged"][k] is True for k in
                ("kernels", "blobs", "selector", "format", "planner_defaults", "quantisation_parameters")) and
            r["gpu_environment"]["gpu_time_s"] > 0 and r["gpu_environment"]["wall_time_s"] > 0 and
            r["run_status"]["actual_gpu_seconds"] <= 30 * 60
        )
        csv_ok = False
        if CSV.exists():
            h = hashlib.sha256(CSV.read_bytes()).hexdigest()
            csv_ok = (r["results_csv"]["sha256"] == h and r["final_logits"]["per_token_records_ref"]["sha256"] == h and
                      r["results_csv"]["layer_point_rows"] == 1408 and r["results_csv"]["token_logit_rows"] == 16376 and
                      CSV.stat().st_size > 0)
        log_ok = LOG.exists() and "capture complete" in LOG.read_text(encoding="utf-8", errors="replace") and \
            "parity q8_ref" in LOG.read_text(encoding="utf-8", errors="replace") and \
            "parity w4a16_v3" in LOG.read_text(encoding="utf-8", errors="replace")
        raw_ok = True
        for v in ("q8_ref", "w4a16_v3"):
            fx = r["capture_manifest"]["raw_fixture"][v]
            p = ROOT / fx["path"]
            raw_ok &= (bool(fx.get("sha256")) and fx.get("record_count") == 176 and fx.get("slice_tokens") == 4)
            if p.exists():
                raw_ok &= (hashlib.sha256(p.read_bytes()).hexdigest() == fx["sha256"] and
                           p.stat().st_size == fx["byte_size"])
            else:
                raw_ok &= (fx["path"].startswith("build/") and fx["byte_size"] > 0)
        check("live report schema, D1/D2 provenance/sealed status, parity, layers/projections, frequency, conclusion, CSV/log/raw refs",
              live_ok and csv_ok and log_ok and raw_ok, str(errs[:2]))
    else:
        print("live report: SKIP (not generated yet)")

    print(f"W4A16 ERROR REPORT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
