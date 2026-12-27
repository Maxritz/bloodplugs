"""Pure-Python checks for the W4A16 real-model transformer validation artifacts.

No GPU work: validates the harness-emitted performance-profile document,
calibration/validation reports, planner prediction-error arithmetic, summary
statistics, numerical results, kernel identifiers and cumulative layer timing
against the committed files and the DLL registry.

Run: python tests\\test_transformer_validation.py
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import validate_profile as VP

PROFILES = ROOT / "profiles" / "gfx1031-w4a16-transformer.json"
CAL = ROOT / "docs" / "w4a16-transformer-calibration-report.json"
VAL = ROOT / "docs" / "w4a16-transformer-validation-report.json"
CANON = ROOT / "profiles" / "gfx1031-w4a16.json"
EXPECTED_MODEL_SHA = "432f310a77f4650a88d0fd59ecdd7cebed8d684bafea53cbff0473542964f0c3"
EXPECTED_MS = [1, 2, 4, 8, 128, 512, 2048, 4096, 8192]
EXPECTED_PROJS = ["qkv", "attn_out", "gate", "up", "down"]
EXPECTED_LAYOUTS = ["transposed", "row_major"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ok = True
    prof = json.loads(PROFILES.read_text(encoding="utf-8"))
    cal = json.loads(CAL.read_text(encoding="utf-8"))
    val = json.loads(VAL.read_text(encoding="utf-8"))
    canon = json.loads(CANON.read_text(encoding="utf-8"))

    # 1. Profile documents validate against schema + live registry.
    for name, doc, expected in (("canonical", canon, 66), ("transformer", prof, 423)):
        errs, warns = VP.validate_document(doc)
        good = not errs and not warns and len(doc["measurements"]) == expected
        ok &= good
        print(f"profile {name}: {len(doc['measurements'])} records validate={'PASS' if not errs and not warns else 'FAIL'}")
        for e in errs[:3]:
            print("  ", e)
    print(f"transformer records all raw_samples: "
          f"{all(m['timing']['distribution'] == 'raw_samples' and len(m['timing']['samples_ms']) == 9 for m in prof['measurements'])}")
    ok &= all(m["timing"]["distribution"] == "raw_samples" and len(m["timing"]["samples_ms"]) == 9 for m in prof["measurements"])

    # 2. Provenance and cross-references.
    model = val["model"]
    prov_ok = (
        model["name"] == "Llama 3.2 1B Instruct" and model["architecture"] == "llama" and
        model["sha256"] == EXPECTED_MODEL_SHA and model["layer"] == 0 and
        model["hidden_size"] == 2048 and model["feed_forward_length"] == 8192 and
        model["block_count"] == 16 and model["weight_file_quant"] == "Q8_0" and
        val["device"]["architecture"] == "gfx1031" and val["toolchain"]["rocm"] == "10" and
        cal["profile_document"]["sha256"] == sha(PROFILES) and
        val["calibration_profile_document"]["sha256"] == sha(PROFILES) and
        val["cold_calibration_report"]["sha256"] == sha(CAL) and
        cal["model"]["sha256"] == EXPECTED_MODEL_SHA and val["model"]["sha256"] == EXPECTED_MODEL_SHA
    )
    print(f"provenance/cross-references (model sha, layer, device, report/profile hashes): {'PASS' if prov_ok else 'FAIL'}")
    ok &= prov_ok

    # 3. Workload grid and candidate records.
    ws = val["workloads"]
    grid = {(w["projection"], w["m"], w["layout"]) for w in ws}
    expected_grid = {(p, m, l) for p in EXPECTED_PROJS for m in EXPECTED_MS for l in EXPECTED_LAYOUTS}
    cands = [c for w in ws for c in w["candidates"]]
    num_ok = all(c["numerical"]["passed"] and c["numerical"]["max_rms_rel"] <= 2e-4 and
                 c["numerical"]["max_abs_err"] <= c["numerical"]["tol"] for c in cands)
    prof_ids = {m["profile_id"] for m in prof["measurements"]}
    cand_pids = {c["profile_id"] for c in cands}
    grid_ok = (len(ws) == 90 and grid == expected_grid and len(cands) == 423 and
               len(prof_ids) == 423 and prof_ids == cand_pids and num_ok and len(cal["workloads"]) == 90)
    print(f"workload grid 90 (5 proj x 9 M x 2 layouts), 423 candidates, profile ids aligned, numerical all PASS: "
          f"{'PASS' if grid_ok else 'FAIL'}")
    ok &= grid_ok
    # raw samples recompute median/variance in the report
    sample_ok = True
    for c in cands:
        s = c["samples_ms"]
        med = statistics.median(s)
        var = (max(s) - min(s)) / med * 100.0
        if len(s) != 9 or abs(med - c["measured_ms"]) > 1e-12 or abs(var - c["variance_pct"]) > 1e-9:
            sample_ok = False
    # throughput formulas
    for w, c in ((w, c) for w in ws for c in w["candidates"]):
        m, n, k, med = w["m"], w["n"], w["k"], c["measured_ms"]
        tf = 2.0 * m * n * k / (med * 1e9)
        gbs = (n * (k // 2) + 2 * n * (k // 32)) / (med * 1e6)
        if abs(c["throughput"]["tflops"] - tf) > 1e-9 * max(1.0, tf) or abs(c["throughput"]["effective_packed_gbs"] - gbs) > 1e-9 * max(1.0, gbs):
            sample_ok = False
    print(f"raw samples/median/variance/throughput recomputation: {'PASS' if sample_ok else 'FAIL'}")
    ok &= sample_ok

    # 4. Planner errors, selection and summaries (validation phase).
    def recompute(rows):
        okr = [r for r in rows if r["rc"] == 0]
        rej = [r for r in rows if r["rc"] != 0]
        ex = [r for r in okr if r["prediction_error_pct"] is not None]
        errs = [r["prediction_error_pct"] for r in ex]
        ratios = [r["selected_vs_fastest"] for r in okr if r["selected_vs_fastest"] is not None]
        return {
            "valid_plans": len(okr), "rejected_by_policy": len(rej), "exact_predicted": len(ex),
            "unmeasured_fallbacks": sum(1 for r in okr if r["unmeasured"]),
            "prediction_error_pct_mean": statistics.mean(errs) if errs else None,
            "prediction_error_pct_median": statistics.median(errs) if errs else None,
            "prediction_error_pct_max": max(errs) if errs else None,
            "selected_fastest_kernel": sum(1 for r in okr if r["is_fastest_kernel"]),
            "selected_within_1pct_of_fastest": sum(1 for r in okr if r["selected_vs_fastest"] is not None and r["selected_vs_fastest"] <= 1.01),
            "selected_vs_fastest_median": statistics.median(ratios) if ratios else None,
            "selected_vs_fastest_max": max(ratios) if ratios else None,
        }

    def cmp_summary(label, want, got):
        good = True
        for k, wv in want.items():
            gv = got.get(k)
            if isinstance(wv, float) or isinstance(gv, float):
                if wv is None or gv is None or not math.isclose(wv, gv, rel_tol=1e-9, abs_tol=1e-9):
                    good = False
                    print(f"  FAIL {label}.{k}: report={wv} recomputed={gv}")
            elif wv != gv:
                good = False
                print(f"  FAIL {label}.{k}: report={wv} recomputed={gv}")
        return good

    err_ok = True
    for w in ws:
        by_kid = {c["kernel_id"]: c for c in w["candidates"]}
        fastest_kid = min(w["candidates"], key=lambda c: (c["measured_ms"], c["kernel_id"]))["kernel_id"]
        if fastest_kid != w["fastest_kernel_id"] or abs(min(c["measured_ms"] for c in w["candidates"]) - w["fastest_ms"]) > 1e-12:
            err_ok = False
        for pol in ("embedded_only", "allow_experimental"):
            s = w["planner"][pol]
            if s["rc"] != 0:
                if s["predicted_ms"] is not None or s["prediction_error_pct"] is not None or s["unmeasured"] is not True:
                    err_ok = False
                continue
            c = by_kid.get(s["kernel_id"])
            if c is None or s["selected_measured_ms"] != c["measured_ms"]:
                err_ok = False
            if s["predicted_ms"] is None:
                if s["unmeasured"] is not True or s["prediction_error_pct"] is not None:
                    err_ok = False
            else:
                exp = abs(c["measured_ms"] - s["predicted_ms"]) / c["measured_ms"] * 100.0
                if s["unmeasured"] or not math.isclose(exp, s["prediction_error_pct"], rel_tol=1e-12, abs_tol=1e-12):
                    err_ok = False
            if s["is_fastest_kernel"] != (c is not None and s["kernel_id"] == fastest_kid):
                err_ok = False
            if c is not None and not math.isclose(c["measured_ms"] / w["fastest_ms"], s["selected_vs_fastest"], rel_tol=1e-12, abs_tol=1e-12):
                err_ok = False
    print(f"per-workload E_prediction, selected measurement and fastest flags: {'PASS' if err_ok else 'FAIL'}")
    ok &= err_ok

    sum_ok = True
    for pol in ("embedded_only", "allow_experimental"):
        rows = [w["planner"][pol] for w in ws]
        sum_ok &= cmp_summary(pol, recompute(rows), val["summary"][pol])
        for regime in ("decode", "prefill"):
            rr = [w["planner"][pol] for w in ws if w["regime"] == regime]
            sum_ok &= cmp_summary(f"{pol}/{regime}", recompute(rr), val["summary"][pol][regime])
    win_counts = Counter(str(w["fastest_kernel_id"]) for w in ws)
    sum_ok &= dict(sorted(win_counts.items(), key=lambda kv: int(kv[0]))) == val["summary"]["fastest_kernel_wins"]
    print(f"summary statistics and fastest-kernel wins recomputation: {'PASS' if sum_ok else 'FAIL'}")
    ok &= sum_ok

    # 5. Expected headline counts.
    es = val["summary"]["embedded_only"]
    ex = val["summary"]["allow_experimental"]
    head_ok = (
        es["valid_plans"] == 60 and es["rejected_by_policy"] == 30 and es["exact_predicted"] == 60 and
        es["unmeasured_fallbacks"] == 0 and ex["valid_plans"] == 90 and ex["rejected_by_policy"] == 0 and
        ex["exact_predicted"] == 90 and ex["unmeasured_fallbacks"] == 0 and
        val["summary"]["workloads"] == 90 and val["summary"]["candidate_measurements"] == 423
    )
    cals = cal["summary"]
    cold_ok = (
        cals["embedded_only"]["exact_predicted"] == 1 and cals["embedded_only"]["unmeasured_fallbacks"] == 59 and
        cals["embedded_only"]["rejected_by_policy"] == 30 and cals["allow_experimental"]["exact_predicted"] == 1 and
        cals["allow_experimental"]["unmeasured_fallbacks"] == 59
    )
    print(f"validation headline counts (60/90 valid, 90 exact, 0 unmeasured) and calibration cold (1 exact, 59 unmeasured): "
          f"{'PASS' if head_ok and cold_ok else 'FAIL'}")
    ok &= head_ok and cold_ok

    # 6. Cumulative layer entries.
    lc = val["layer_cumulative"]
    by_key = {(w["projection"], w["m"], w["layout"]): w for w in ws}
    measured = [e for e in lc if e["status"] == "measured"]
    rejected = [e for e in lc if e["status"] == "rejected_by_policy"]
    lc_ok = (len(lc) == 36 and len(measured) == 30 and len(rejected) == 6)
    for e in measured:
        kids = [e["chosen_kernel_ids"][p] for p in EXPECTED_PROJS]
        if kids != [x["kernel_id"] for x in e["projections"]]:
            lc_ok = False
        iso = []
        for p, kid in zip(EXPECTED_PROJS, kids):
            w = by_key[(p, e["m"], e["layout"])]
            c = next((x for x in w["candidates"] if x["kernel_id"] == kid), None)
            if c is None:
                lc_ok = False
                break
            iso.append(c["measured_ms"])
        if len(iso) == 5 and not math.isclose(sum(iso), e["isolated_sum_ms"], rel_tol=1e-12, abs_tol=1e-12):
            lc_ok = False
        if e["cumulative_ms"] is None or e["cumulative_ms"] <= 0 or len(e["samples_ms"]) != 9:
            lc_ok = False
        if e["policy"] == "embedded_only" and e["layout"] == "row_major" and e["m"] >= 5:
            lc_ok = False
    for e in rejected:
        if not (e["policy"] == "embedded_only" and e["layout"] == "row_major" and e["m"] >= 8):
            lc_ok = False
        if e["cumulative_ms"] is not None or e["chosen_kernel_ids"]:
            lc_ok = False
    print(f"layer cumulative: 36 entries (30 measured, 6 row-major embedded rejections), isolated sums aligned: "
          f"{'PASS' if lc_ok else 'FAIL'}")
    ok &= lc_ok

    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
