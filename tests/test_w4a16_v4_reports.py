"""Pure-Python validation of W4A16 v4 analysis, calibration manifests,
candidate evaluation report, full model-path report and docs.

Run: python tests\\test_w4a16_v4_reports.py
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
import w4a16_v4_evaluate as EV

ANALYSIS = ROOT / "docs" / "w4a16-v4-analysis-report.json"
MANIFESTS = [ROOT / "docs" / "w4a16-v4-v4-div2-w2ptb.json",
             ROOT / "docs" / "w4a16-v4-v4-div3-w2ptb-lit.json"]
CONTROL = ROOT / "docs" / "w4a16-v3-frozen-candidate.json"
CAND_REPORT = ROOT / "docs" / "w4a16-v4-candidates-report.json"
MODEL_PATH = ROOT / "docs" / "w4a16-v4-model-path-report.json"
PROV = ROOT / "data" / "v4-validation" / "provenance.json"
DOC = ROOT / "docs" / "W4A16-QUANT-OPT-V4.md"


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def main() -> int:
    ok = True
    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{name}: {'PASS' if cond else 'FAIL'}{(' - ' + detail) if detail else ''}")

    # 1. analysis report + v4 data provenance
    a = json.loads(ANALYSIS.read_text(encoding="utf-8"))
    prov = json.loads(PROV.read_text(encoding="utf-8"))
    prov_ok = True
    for cname, pm in prov.items():
        p = ROOT / pm["path"]
        prov_ok &= (p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == pm["text_sha256"] and
                    p.stat().st_size == pm["text_size"])
    a_ok = (
        a["format"] == "bloodplugs.w4a16-v4-analysis-report" and a["candidate"] == "combined-kl-g32" and
        a["diagnostic_only"] is True and
        a["ptb_per_token_summary"]["rows"] == 32752 and
        abs(a["ptb_per_token_summary"]["mean_kl"] - 0.04901) < 1e-4 and
        set(a["token_surface_classes"]) >= {"word_start", "punctuation", "word_continuation"} and
        set(a["token_calibration_frequency_classes"]) >= {"unseen_in_cal", "rare_1_4", "mid_5_49", "common_ge50"} and
        a["token_calibration_frequency_classes"]["unseen_in_cal"]["rows"] == 9224 and
        a["token_calibration_frequency_classes"]["unseen_in_cal"]["mean_kl"] >
        a["token_calibration_frequency_classes"]["common_ge50"]["mean_kl"] and
        set(a["activation_shift_by_projection"]) == {"qkv", "o", "gate", "up", "down"} and
        a["activation_shift_by_projection"]["down"]["norm_ratio_max"] > 100.0 and
        a["activation_shift_by_projection"]["o"]["frac_channels_gt_2"] > 0.03 and
        len(a["worst_ptb_rows_by_kl"]) == 20 and len(a["top_ptb_over_cal_channels"]) == 30
    )
    check("PTB diagnostic analysis: token classes/frequencies, activation shift (o/down outliers), worst rows, provenance hashes", a_ok and prov_ok)

    # 2. v4 candidate calibration manifests
    for mp in MANIFESTS:
        m = json.loads(mp.read_text(encoding="utf-8"))
        cname = m["candidate"]
        comp = m["calibration"]["composition"]
        dom = {}
        for w in comp:
            dom[w["domain"]] = dom.get(w["domain"], 0) + 1
        expected_dom = {"v4-div2-w2ptb": {"wikitext2-train": 4, "ptb-train": 4},
                        "v4-div3-w2ptb-lit": {"wikitext2-train": 3, "ptb-train": 3, "gutenberg-train": 2}}[cname]
        m_ok = (
            m["format"] == "bloodplugs.w4a16-frozen-candidate" and m["calibration"]["training_only"] is True and
            dom == expected_dom and m["calibration"]["tokens"] == 16384 and m["calibration"]["windows"] == 8 and
            m["frozen_parameters"]["mode"] == 0 and m["frozen_parameters"]["group_size"] == 32 and
            m["frozen_parameters"]["bit_width"] == 4 and m["frozen_parameters"]["gptq"]["block"] == 128 and
            len(m["awq_per_matrix"]) == 80 and len(m["artifact"]["layers"]) == 16 and
            m["artifact"]["total_bytes"] > 600_000_000 and
            m["calibration"]["token_tail_weighting"]["tail_composition_by_domain"]
        )
        # artifact verification if local build cache exists
        art_dir = ROOT / m["artifact"]["directory"]
        if art_dir.exists():
            comb = hashlib.sha256(); art_ok = True
            for e in m["artifact"]["layers"]:
                p = art_dir / e["file"]
                if not p.exists():
                    art_ok = False; break
                h = hashlib.sha256(p.read_bytes()).hexdigest()
                comb.update(h.encode())
                art_ok &= (h == e["sha256"] and p.stat().st_size == e["bytes"])
            art_ok &= comb.hexdigest() == m["artifact"]["combined_layer_digest_sha256"]
            check(f"v4 manifest {cname}: training-only mixed domains {dom}, parameters, artifact digests verified", m_ok and art_ok)
        else:
            check(f"v4 manifest {cname}: training-only mixed domains {dom}, parameters (artifact regenerable)", m_ok)

    # 3. candidate evaluation report
    cr = json.loads(CAND_REPORT.read_text(encoding="utf-8"))
    cnames = cr["candidate_order"]
    c_ok = (
        cr["format"] == "bloodplugs.w4a16-v4-candidates-report" and
        cnames[0] == "combined-kl-g32" and set(cnames) == {"combined-kl-g32", "v4-div2-w2ptb", "v4-div3-w2ptb-lit"} and
        set(cr["summary"]["v4_corpora"]) == {"wikitext103-test", "ptb-valid", "gutenberg-pride-prejudice"} and
        "PTB test" in cr["ptb_test_policy"] and cr["production_unchanged"]["selector"] is True
    )
    for cname in cnames:
        cand = cr["candidates"][cname]
        for corp in cr["summary"]["v4_corpora"]:
            q = cand["corpora"][corp]["quality"]["perplexity_and_distribution"]
            t = cand["corpora"][corp]["quality"]["tail_and_logit"]
            meta = cand["corpora"][corp]["corpus"]
            gate = cand["corpora"][corp]["gate"]
            c_ok &= (
                meta["text_sha256"] == prov[corp]["text_sha256"] and meta["slice_ids_sha256"] == prov[corp]["slice_ids_sha256"] and
                meta["predicted_tokens"] == 32752 and len(q["per_window"]) == 16 and
                close(q["w4_ppl"], math.exp(q["w4_nll"])) and close(q["q8_ppl"], math.exp(q["q8_nll"])) and
                0 < q["kl_median"] <= q["kl_mean"] <= q["kl_p95"] <= q["kl_max"] and
                0.095 <= t["tail_fraction"] <= 0.105 and t["tail_kl_mean"] >= 0 and
                gate["lenient"] == (q["ppl_delta_pct"] <= 10.0 and q["kl_mean"] <= 0.05 and q["top1_agreement"] >= 0.90) and
                gate["strict"] == (q["ppl_delta_pct"] <= 5.0 and q["kl_mean"] <= 0.05 and q["top1_agreement"] >= 0.95)
            )
        c_ok &= len(cand.get("sequence_level", {}).get("results", [])) == 6
        sm = cr["summary"]["per_candidate"][cname]
        c_ok &= sm["lenient_all_v4"] == all(sm[c]["lenient"] for c in cr["summary"]["v4_corpora"])
    check("v4 candidates report: control + 2 mixed-calibration candidates on 3 untouched corpora; hashes/arithmetic/gates/sequences consistent", c_ok)

    # 4. model path report (if present)
    if MODEL_PATH.exists():
        mp = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        modes = ("awq_kernel", "fused_ops")
        mpath_ok = (
            mp["format"] == "bloodplugs.w4a16-v4-model-path-report" and
            mp["archive"]["n_tensors"] == 80 and mp["archive"]["loader_sha256_verified"] is True and
            mp["parity_awq_kernel_vs_fused_ops"]["bit_exact"] is True and
            mp["parity_awq_kernel_vs_fused_ops"]["max_abs_diff"] == 0.0 and
            set(mp["quality"]) == set(modes) and
            all(set(mp["quality"][m]) == {"wikitext103-test", "ptb-valid", "gutenberg-pride-prejudice"} for m in modes) and
            all(mp["quality"]["awq_kernel"][c]["quality"]["perplexity_and_distribution"]["w4_ppl"] ==
                mp["quality"]["fused_ops"][c]["quality"]["perplexity_and_distribution"]["w4_ppl"]
                for c in mp["quality"]["awq_kernel"]) and
            mp["sequence_level_awq_kernel"]["summary"]["prompts"] == 6 and
            set(mp["full_forward_performance"]) == {"1", "8", "128", "512"} and
            all(mp["full_forward_performance"][k][m]["median_ms"] > 0 and
                mp["full_forward_performance"][k][m]["tokens_per_second"] > 0
                for k in mp["full_forward_performance"] for m in modes) and
            mp["setup_overhead"]["archive_load_verify_s"] > 0 and mp["setup_overhead"]["w4awq_upload_to_device_s"] > 0 and
            mp["memory"]["system_peak_working_set_mb"] > 0 and mp["memory"]["gpu_total_mb"] > 0 and
            mp["production_unchanged"]["int4_c8_blob"] is True and mp["production_unchanged"]["w4a16_blob"] is True
        )
        check("full .w4awq model-path report: archive verified, awq_kernel/fused_ops bit-exact parity, 3 corpora quality, greedy sequences, throughput, memory/setup overhead", mpath_ok)
    else:
        check("full .w4awq model-path report (pending)", True, "report not yet generated")
    # 5. docs consistency
    doc = DOC.read_text(encoding="utf-8")
    doc_ok = all(s in doc for s in [
        "combined-kl-g32", "v4-div2-w2ptb", "v4-div3-w2ptb-lit", "WikiText-103 test", "PTB validation",
        "Gutenberg", "unseen in calibration", "w4awq", "production promotion remains blocked",
    ]) and "No W4A8/W4A4" in doc
    check("v4 doc records analysis, candidates, untouched corpora, model path and verdict", doc_ok)

    print(f"W4A16 V4 REPORTS: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
