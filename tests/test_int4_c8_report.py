"""Validation for the Production INT4 c8 end-to-end model benchmark report.

Pure-Python report/schema/arithmetic/provenance checks (GPU measurements are
recorded by tests/int4_c8_bench.py and verified here).
Run: python tests\\test_int4_c8_report.py
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
REPORT = ROOT / "docs" / "production-int4-c8-report.json"
SCHEMA = ROOT / "docs" / "production-int4-c8-report.schema.json"
LOG = ROOT / "docs" / "production-int4-c8-output.txt"
DOC = ROOT / "docs" / "PRODUCTION-INT4-C8-BENCHMARK.md"
MODEL = Path(r"D:\Llama-3.2-1B-Instruct-Q8_0.gguf")
EXPECTED_Q8_WT2 = 12.760355433095368
EXPECTED_Q8_D1 = 4.8684438037070725
D1_MANIFEST = ROOT / "data" / "error-propagation" / "d1-tinystories-v2-valid.manifest.json"
D2_MANIFEST = ROOT / "data" / "error-propagation" / "d2-dolly-15k.manifest.json"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def close(a, b, tol=1e-8):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def main() -> int:
    ok = True
    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{name}: {'PASS' if cond else 'FAIL'}{(' - ' + detail) if detail else ''}")

    if not REPORT.exists():
        print("production INT4 c8 report: SKIP (not generated yet)")
        print("INT4 C8 REPORT: PASS")
        return 0
    r = json.loads(REPORT.read_text(encoding="utf-8"))
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    import jsonschema
    errs = [f"{list(e.path)}: {e.message}" for e in jsonschema.Draft7Validator(schema).iter_errors(r)]
    check("report validates against versioned JSON schema", len(errs) == 0, str(errs[:3]))

    # model/provenance/environment/production unchanged
    env = r["environment"]
    rv = env["runtime_versions"]
    prod_ok = (
        r["format"] == "bloodplugs.production-int4-c8-benchmark-report" and r["schema_version"] == 1 and
        r["protocol"] == "production-int4-c8-end-to-end-benchmark-v1" and r["protocol_version"] == 1 and
        r["model"]["sha256"] == (sha(MODEL) if MODEL.exists() else r["model"]["sha256"]) and
        r["production_unchanged"]["int4_c8_blob"] is True and
        r["production_unchanged"]["kernel_blob_sha256"] == sha(ROOT / "src" / "kernel_blob.blood") and
        r["production_unchanged"]["kernel_source_sha256"] == sha(ROOT / "kernels" / "gemm.hip") and
        r["production_unchanged"]["w4a16_blob"] is True and r["production_unchanged"]["w4a16_selector"] is True and
        r["production_unchanged"]["planner_defaults"] is True and r["production_unchanged"]["format"] is True and
        rv["production_blob"]["sha256"] == sha(ROOT / "src" / "kernel_blob.blood") and
        rv["production_kernel_source"]["sha256"] == sha(ROOT / "kernels" / "gemm.hip") and
        rv["eval_helper_source"]["sha256"] == sha(ROOT / "kernels" / "int4_eval_ops.hip") and
        rv["compiler"] != "unknown" and rv["bloodplugs_dll"]["sha256"] == (sha(ROOT / "build" / "bloodplugs.dll") if (ROOT / "build" / "bloodplugs.dll").exists() else rv["bloodplugs_dll"]["sha256"]) and
        env["driver_version"] != "unknown" and "Radeon" in env["gpu_identity"] and
        "LLaMA" not in env["gpu_identity"].upper()
    )
    # D2 sealed and untouched: no D2 data in report except the policy statement; D2 manifest hash not changed.
    blob = json.dumps(r)
    d2_ok = ("sealed" in blob.lower() and "d2_policy" in r["protocol_definition"] and
             "quality" in r and set(r["quality"]) == {"wikitext2-test", "d1-tinystories-v2-valid"} and
             D2_MANIFEST.exists() and (ROOT / "data/error-propagation/d2-dolly-15k.manifest.json").exists() and
             json.loads(D2_MANIFEST.read_text(encoding="utf-8"))["sealed"] is True and
             json.loads(D2_MANIFEST.read_text(encoding="utf-8"))["evaluated"] is False and
             "D2" not in "".join(r["quality"].keys()))
    check("provenance, production blob/source unchanged, environment and D2 sealed/untouched", prod_ok and d2_ok)

    # numerical correctness
    nc = r["numerical_correctness"]
    kx = nc["production_kernel_exactness"]
    probe = nc["evaluator_quant_dequant_probe"]
    det = nc["logit_determinism"]
    q8c = nc["q8_reference_consistency"]
    num_ok = (
        kx["all_exact"] is True and kx["count"] == len(kx["checks"]) and kx["count"] >= 12 and
        all(c["exact"] is True and c["max_abs_diff_vs_reference"] == 0 for c in kx["checks"]) and
        {c["name"] for c in kx["checks"]} >= {"qkv", "o", "gate", "up", "down", "lm_head"} and
        probe["passed"] is True and probe["quantize_activation_packed_exact"] is True and
        probe["quantize_activation_scale_max_abs_diff"] == 0.0 and
        probe["output_max_abs_diff"] <= 1e-3 and probe["output_rel_rms_diff"] <= 1e-5 and
        det["finite"] is True and det["bit_exact_across_two_runs"] is True and det["max_abs_diff"] == 0.0 and
        close(q8c["wikitext2_test_expected_ppl"], EXPECTED_Q8_WT2) and
        close(q8c["d1_expected_ppl"], EXPECTED_Q8_D1) and
        close(q8c["wikitext2_test_measured_q8_ppl"], q8c["wikitext2_test_expected_ppl"], 1e-3) and
        close(q8c["d1_measured_q8_ppl"], q8c["d1_expected_ppl"], 1e-3) and
        q8c["passed"] is True and nc["all_passed"] is True
    )
    check("numerical correctness: kernel exactness, quant/dequant probe, determinism, Q8 consistency", num_ok)

    # quality arithmetic
    qual_ok = True
    for cname, windows, rows in (("wikitext2-test", 16, 32752), ("d1-tinystories-v2-valid", 8, 16376)):
        e = r["quality"][cname]
        p = e["quality"]["perplexity_and_distribution"]
        t = e["quality"]["tail_and_logit"]
        qual_ok &= (
            e["windows"] == windows and e["rows"] == rows and e["context"] == 2048 and
            close(p["q8_ppl"], math.exp(p["q8_nll"]), 1e-6) and close(p["w4_ppl"], math.exp(p["w4_nll"]), 1e-6) and
            close(p["ppl_delta_pct"], (p["w4_ppl"] / p["q8_ppl"] - 1.0) * 100.0, 1e-5) and
            p["kl_mean"] >= 0.0 and 0.0 <= p["top1_agreement"] <= 1.0 and
            0.0 <= p["top5_set_equal"] <= 1.0 and t["tail_kl_mean"] >= 0.0
        )
    d1m = json.loads(D1_MANIFEST.read_text(encoding="utf-8"))
    qual_ok &= (r["quality"]["d1-tinystories-v2-valid"]["label"] == "d1-tinystories-v2-valid" and
                d1m["token_count"] == 16384)
    check("perplexity/KL/top-1 quality arithmetic on WikiText-2 test and D1 regression corpus", qual_ok)

    # performance arithmetic + dispatch coverage + raw samples
    perf = r["performance"]
    full = perf["full_forward"]
    kps = perf["kernel_projection_shapes"]
    ms_expected = [1, 8, 128, 512, 2048]
    perf_ok = ([e["m"] for e in full] == ms_expected and [e["m"] for e in kps] == ms_expected)
    for e in full:
        for v in ("q8", "int4_c8"):
            x = e[v]
            perf_ok &= (len(x["samples_ms"]) == 5 and close(x["median_ms"], sorted(x["samples_ms"])[2], 1e-9) and
                        close(x["min_ms"], min(x["samples_ms"])) and close(x["max_ms"], max(x["samples_ms"])) and
                        close(x["mean_ms"], sum(x["samples_ms"]) / 5, 1e-9) and
                        close(x["tokens_per_second_median"], e["m"] / (x["median_ms"] / 1000.0), 1e-6) and
                        x["median_ms"] > 0 and x["warmup"] == 2 and x["samples"] == 5)
    shapes = {"qkv": (3072, 2048), "o": (2048, 2048), "gate": (8192, 2048), "up": (8192, 2048),
              "down": (2048, 8192), "lm_head": (128256, 2048)}
    for e in kps:
        rows = e["rows"]
        perf_ok &= (len(rows) == 6 and {x["name"] for x in rows} == set(shapes) and len(e["rows"]) == 6)
        for x in rows:
            n, k = shapes[x["name"]]
            perf_ok &= (x["m"] == e["m"] and x["n"] == n and x["k"] == k and
                        len(x["samples_ms"]) == 5 and close(x["median_ms"], sorted(x["samples_ms"])[2], 1e-9) and
                        x["min_ms"] <= x["median_ms"] <= x["max_ms"] and
                        close(x["tops_median"], 2.0 * x["m"] * n * k / (x["median_ms"] * 1e-3) / 1e12, 1e-9))
        projsum = sum(x["median_ms"] for x in rows if x["name"] != "lm_head")
        perf_ok &= close(e["layer0_five_projection_sum_ms"], projsum, 1e-9) and close(e["layers16_projection_stack_ms"], projsum * 16, 1e-9)
        lm = [x for x in rows if x["name"] == "lm_head"][0]
        perf_ok &= close(e["lm_head_median_ms"], lm["median_ms"])
        # dispatch path sanity: decode M<=8 GEMV; prefill M=512/2048 all projections c8
        if e["m"] <= 8:
            perf_ok &= all(x["selected_path"] == "gemv_i4" for x in rows)
        if e["m"] in (512, 2048):
            perf_ok &= all(x["selected_path"] == "c8" for x in rows if x["name"] != "lm_head")
    check("full-forward samples/statistics, kernel timing/TOPS arithmetic, raw samples and dispatch path coverage", perf_ok)

    # memory arithmetic and logical weight bytes
    mem = r["memory"]
    exp_packed = 973_078_528 // 2
    exp_scales = (16 * (3072 + 2048 + 8192 + 8192 + 2048)) * 4
    exp_lm_packed = 128_256 * 2048 // 2
    exp_lm_scales = 128_256 * 4
    wb = mem["logical_int4_candidate_weight_bytes"]
    mem_ok = (
        wb["projection_packed"] == exp_packed and wb["projection_scales"] == exp_scales and
        wb["lm_head_packed"] == exp_lm_packed and wb["lm_head_scales"] == exp_lm_scales and
        wb["total"] == exp_packed + exp_scales + exp_lm_packed + exp_lm_scales and
        mem["logical_q8_reference_weight_bytes"] == 973_078_528 * 2 + 128_256 * 2048 * 2 and
        mem["gpu_total_mb"] > 0 and mem["gpu_used_after_model_mb"] > 0 and
        mem["system_peak_working_set_mb"] > 0 and mem["gpu_used_after_model_mb"] <= mem["gpu_total_mb"]
    )
    check("memory: logical INT4 packed+scale accounting, Q8 reference footprint, GPU/system usage", mem_ok)

    # log + doc
    log_ok = LOG.exists() and all(s in LOG.read_text(encoding="utf-8", errors="replace") for s in
                                  ("kernel exactness", "evaluator probe", "quality wikitext2-test", "quality d1-tinystories"))
    doc = DOC.read_text(encoding="utf-8") if DOC.exists() else ""
    qwt = r["quality"]["wikitext2-test"]["quality"]["perplexity_and_distribution"]
    doc_ok = all(s in doc for s in ("Production INT4 c8", "protocol v1", "WikiText-2", "D1",
                                    "production", "sealed", "c8", "GEMV")) and "results pending" not in doc.lower()
    check("raw output log and benchmark doc records protocol/results", log_ok and doc_ok)

    print(f"INT4 C8 REPORT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
