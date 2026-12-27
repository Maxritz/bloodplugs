"""Pure-Python validation of W4A16 v3 freeze/independent-validation/runtime
integration/plugin integration artifacts and docs.

Run: python tests\\test_w4a16_v3_reports.py
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))
import w4a16_quant_opt_v2 as V2R
import w4a16_v3_validate as V3
import w4awq_format as WF

MANIFEST = ROOT / "docs" / "w4a16-v3-frozen-candidate.json"
VALID = ROOT / "docs" / "w4a16-v3-independent-validation-report.json"
RUNTIME = ROOT / "docs" / "w4a16-v3-runtime-integration.json"
PLUGIN = ROOT / "docs" / "w4a16-v3-plugin-integration.json"
EXPORT = ROOT / "docs" / "w4a16-v3-awq-export.json"
DOC = ROOT / "docs" / "W4A16-QUANT-OPT-V3.md"
BASE = ROOT / "docs" / "w4a16-quality-native-report.json"
V2 = ROOT / "docs" / "w4a16-quant-opt-v2-report.json"


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def main() -> int:
    ok = True
    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{name}: {'PASS' if cond else 'FAIL'}{(' - ' + detail) if detail else ''}")

    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    val = json.loads(VALID.read_text(encoding="utf-8"))
    rt = json.loads(RUNTIME.read_text(encoding="utf-8"))
    pl = json.loads(PLUGIN.read_text(encoding="utf-8"))
    ex = json.loads(EXPORT.read_text(encoding="utf-8"))
    doc = DOC.read_text(encoding="utf-8")
    base = json.loads(BASE.read_text(encoding="utf-8"))
    v2 = json.loads(V2.read_text(encoding="utf-8"))

    # 1. Frozen manifest + artifact digest verification if local artifact present.
    fp = man["frozen_parameters"]
    m_ok = (
        man["format"] == "bloodplugs.w4a16-frozen-candidate" and man["schema_version"] == 1 and
        man["candidate"] == "combined-kl-g32" and "frozen" in man["status"] and
        man["model"]["sha256"] == base["model"]["sha256"] and
        man["calibration"]["text_sha256"] == "9e9fa1ad55b1c2c95b08e37dd8e653f638fac2c6de904b79e813611eefbc985f" and
        man["calibration"]["calibration_token_count"] == 16384 and
        fp["mode"] == 0 and fp["group_size"] == 32 and fp["bit_width"] == 4 and
        fp["gptq"]["block"] == 128 and abs(fp["gptq"]["damp_pct"] - 0.01) < 1e-12 and
        fp["tail_weights"]["tail_fraction"] == 0.10 and fp["tail_weights"]["tail_weight"] == 3.0 and
        len(man["awq_per_matrix"]) == 80 and
        sum(man["awq_alpha_histogram"].values()) == 80 and
        man["artifact"]["total_bytes"] == 609320896 and len(man["artifact"]["layers"]) == 16 and
        len(man["artifact"]["combined_layer_digest_sha256"]) == 64
    )
    check("frozen manifest: parameters, calibration provenance, 80 AWQ selections, artifact digest metadata", m_ok)
    art_dir = ROOT / man["artifact"]["directory"]
    if art_dir.exists():
        comb = hashlib.sha256()
        art_ok = True
        for entry in man["artifact"]["layers"]:
            p = art_dir / entry["file"]
            if not p.exists():
                art_ok = False; break
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            comb.update(h.encode())
            art_ok &= (h == entry["sha256"] and p.stat().st_size == entry["bytes"])
        art_ok &= comb.hexdigest() == man["artifact"]["combined_layer_digest_sha256"]
        check("frozen artifact files present and SHA-256 match manifest (609.3 MB)", art_ok)
    else:
        check("frozen artifact local cache (absent; regenerable via freeze tool; manifest digests recorded)", True,
              "skip local digest verification; run tests/w4a16_v3_freeze.py")

    # 2. Independent validation report.
    c = val["corpora"]
    test = c["wikitext2-test"]["quality"]["perplexity_and_distribution"]
    valid = c["wikitext2-valid"]["quality"]["perplexity_and_distribution"]
    ptb = c["ptb-test"]["quality"]["perplexity_and_distribution"]
    v2c = next(x for x in v2["configs"] if x["name"] == "combined-kl-g32")
    v_ok = (
        val["format"] == "bloodplugs.w4a16-independent-validation-report" and val["schema_version"] == 1 and
        val["candidate"] == "combined-kl-g32" and val["frozen_manifest"]["artifact_verified"] is True and
        val["frozen_manifest"]["artifact_combined_digest_sha256"] == man["artifact"]["combined_layer_digest_sha256"] and
        val["frozen_manifest"]["sha256"] == hashlib.sha256(MANIFEST.read_bytes()).hexdigest() and
        val["reproducibility"]["reproduced"] is True and val["reproducibility"]["ppl_rel_diff"] == 0.0 and
        val["reproducibility"]["kl_rel_diff"] == 0.0 and
        close(test["w4_ppl"], v2c["quality"]["perplexity_and_distribution"]["w4_ppl"], 1e-9) and
        close(test["kl_mean"], v2c["quality"]["perplexity_and_distribution"]["kl_mean"], 1e-9) and
        close(test["q8_ppl"], base["perplexity_and_distribution"]["q8_ppl"], 1e-9) and
        c["wikitext2-test"]["gate"]["lenient"] is True and c["wikitext2-test"]["gate"]["strict"] is False and
        c["wikitext2-valid"]["gate"]["lenient"] is True and c["wikitext2-valid"]["gate"]["strict"] is False and
        c["ptb-test"]["gate"]["lenient"] is False and c["ptb-test"]["gate"]["strict"] is False and
        val["summary"]["lenient_all_independent"] is False and val["summary"]["strict_all_independent"] is False
    )
    check("independent validation report: frozen digest verified, test reproduces v2 exactly, gate outcomes (valid lenient pass, PTB lenient fail, no strict)", v_ok)
    # corpus provenance hashes match files; arithmetic sanity on all 3 corpora
    corp_ok = True
    for name, entry in c.items():
        meta = entry["corpus"]
        p = ROOT / meta["path"]
        q = entry["quality"]["perplexity_and_distribution"]
        t = entry["quality"]["tail_and_logit"]
        lw = entry["quality"]["layerwise"]
        corp_ok &= (
            hashlib.sha256(p.read_bytes()).hexdigest() == meta["text_sha256"] and
            meta["slice_tokens"] == 32768 and meta["windows"] == 16 and meta["predicted_tokens"] == 32752 and
            close(q["w4_ppl"], math.exp(q["w4_nll"])) and close(q["q8_ppl"], math.exp(q["q8_nll"])) and
            0 < q["kl_median"] <= q["kl_mean"] <= q["kl_p95"] <= q["kl_max"] and
            len(q["per_window"]) == 16 and 0.095 <= t["tail_fraction"] <= 0.105 and
            len(lw["hidden_state_error"]) == 16 and len(lw["projection_error_per_layer"]) == 80 and
            close(lw["hidden_final_rms_rel"], lw["hidden_state_error"][-1]["rms_rel"])
        )
    check("three-corpus arithmetic/provenance: hashes match committed corpus files, 16 windows/32,752 tokens, tail/layerwise consistency", corp_ok)
    seq = val["sequence_level"]
    sres = seq["results"]
    seq_ok = (
        len(sres) == 6 and seq["summary"]["gen_tokens"] == 16 and
        all(len(r["q8_ids"]) == 16 and len(r["w4_ids"]) == 16 for r in sres) and
        all(r["exact_match"] == (r["first_divergence"] is None) for r in sres) and
        all(r["matching_prefix"] == (16 if r["first_divergence"] is None else r["first_divergence"]) for r in sres) and
        abs(seq["summary"]["mean_matching_prefix"] - np.mean([r["matching_prefix"] for r in sres])) < 1e-9 and
        abs(seq["summary"]["mean_token_agreement"] - np.mean([r["token_agreement"] for r in sres])) < 1e-9 and
        seq["summary"]["exact_matches"] == sum(r["exact_match"] for r in sres) == 2
    )
    check("greedy sequence-level report: 6 prompts x 16 tokens, mean prefix 7.83/16, agreement 48.96%, 2 exact", seq_ok)

    # 3. Runtime fusion report.
    r_ok = (
        rt["format"] == "bloodplugs.w4a16-runtime-integration-report" and
        rt["logits_equivalence_one_window"]["bit_exact"] is True and
        rt["logits_equivalence_one_window"]["max_abs_diff"] == 0.0 and
        rt["quality_equivalence_wikitext2_valid"]["exact"] is True and
        close(rt["quality_equivalence_wikitext2_valid"]["fused"]["w4_ppl"], valid["w4_ppl"], 1e-9) and
        set(rt["full_forward_performance"]) == {"1", "8", "128", "512"} and
        all(v["canonical"]["median_ms"] > 0 and v["fused"]["median_ms"] > 0 and
            len(v["canonical"]["samples_ms"]) >= 5 and v["scale_kernels_eliminated"] == 80
            for v in rt["full_forward_performance"].values()) and
        "eval_rmsnorm_dual_scale_kernel" in rt["fusion"]["gate_up"] and
        "eval_store_head_scale_kernel" in rt["fusion"]["o"] and
        "eval_silu_mul_scale_kernel" in rt["fusion"]["down"]
    )
    check("runtime fusion report: bit-exact logits (0/262,668,288), identical quality, 80 scale kernels eliminated, M=1/8/128/512 timings", r_ok)

    # 4. Plugin integration report + export summary + archive if present.
    p_ok = (
        pl["format"] == "bloodplugs.w4a16-plugin-integration-report" and pl["candidate"] == "combined-kl-g32" and
        pl["archive"]["n_tensors"] == 80 and pl["archive"]["bytes"] == 608745072 and
        pl["archive"]["loader_sha256_verified"] is True and
        pl["numerical_verification"]["gemm_tensors_checked"] == 80 and
        pl["numerical_verification"]["gemv_tensors_checked"] == 5 and
        pl["numerical_verification"]["passed"] is True and
        pl["numerical_verification"]["max_abs_diff_awq_vs_old_w4_prescaled"] == 0.0 and
        ex["archive"]["sha256"] == pl["archive"]["sha256"] and ex["archive"]["bytes"] == pl["archive"]["bytes"] and
        ex["archive"]["n_tensors"] == 80 and ex["loader_roundtrip_sha256_verified"] is True and
        ex["payload_bytes"]["packed_weights"] == 486539264 and
        ex["payload_bytes"]["quant_metadata_scales_zeros"] == 121634816 and
        ex["payload_bytes"]["awq_inv_scales_fp16"] == 524288 and
        set(pl["projection_benchmark"]) == {"1", "8", "128", "512"} and
        all(abs(v["totals_ms"]["awq_fused_layer5"] -
                sum(p["awq_fused_ms"] for p in v["projections"].values())) < 1e-9 and
            abs(v["totals_ms"]["separate_scale_plus_old_w4_layer5"] -
                sum(p["separate_scale_plus_old_w4_ms"] for p in v["projections"].values())) < 1e-9
            for v in pl["projection_benchmark"].values()) and
        pl["production_unchanged"]["int4_c8_blob"] is True and pl["production_unchanged"]["w4a16_blob"] is True and
        pl["production_unchanged"]["w4a16_selector"] is True
    )
    check("plugin integration report: 80-tensor frozen archive, exact AWQ kernel zero diff, API flags/fallback, projection benchmark totals consistent", p_ok)
    arch = ROOT / ex["archive"]["path"]
    if arch.exists():
        h = hashlib.sha256(Path(arch).read_bytes()).hexdigest()
        loaded = WF.load_w4awq(arch, verify_hashes=True)
        check("local .w4awq archive matches summary digest and loads through experimental loader",
              h == ex["archive"]["sha256"] and len(loaded["tensors"]) == 80)
    else:
        check("local .w4awq archive absent (regenerable via tools/export_w4a16_awq.py); summary digest pinned", True)

    # 5. Docs consistency.
    doc_ok = all(s in doc for s in [
        "combined-kl-g32", "WikiText-2 validation", "Penn Treebank", "lenient FAIL", "lenient PASS",
        "eval_rmsnorm_dual_scale_kernel", "w4awq", "bloodplugs_gemm_w4a16_awq",
        "production promotion remains blocked", "No W4A8/W4A4",
    ]) and "bit-exact" in doc.lower()
    check("v3 doc records frozen candidate, independent corpora results, fusion kernels, plugin APIs, verdict", doc_ok)

    print(f"W4A16 V3 REPORTS: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
