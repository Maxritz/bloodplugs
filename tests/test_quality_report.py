"""Pure-Python checks for the W4A16 model-quality evaluation artifacts.

No GPU work: validates report provenance, held-out perplexity/KL/top-k
arithmetic, per-window aggregation, layer-wise and projection error summaries,
sequence-level greedy agreement arithmetic, external llama.cpp cross-check
thresholds, and doc consistency.

Run: python tests\\test_quality_report.py
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "docs" / "w4a16-quality-native-report.json"
DOC = ROOT / "docs" / "W4A16-MODEL-QUALITY.md"
LOG = ROOT / "docs" / "w4a16-quality-native-output.txt"
HARNESS = ROOT / "tests" / "w4a16_quality_native.py"
KERNELS = ROOT / "kernels" / "w4a16_eval_ops.hip"
CORPUS = ROOT / "data" / "wikitext-2" / "test.txt"

EXPECTED_MODEL_SHA = "432f310a77f4650a88d0fd59ecdd7cebed8d684bafea53cbff0473542964f0c3"
EXPECTED_MODEL_SIZE = 1321083008
EXPECTED_CORPUS_SHA = "d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0"
EXPECTED_CORPUS_SIZE = 1256449
EXPECTED_IDS_SHA = "960b76a638223a61aefa4d7fa72ea275c33e86e8c8a8c482345a3487e7830fc8"
PROJS = ["qkv", "o", "gate", "up", "down"]


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def main() -> int:
    ok = True
    d = json.loads(REPORT.read_text(encoding="utf-8"))
    doc = DOC.read_text(encoding="utf-8")
    harness = HARNESS.read_text(encoding="utf-8")
    kernels = KERNELS.read_text(encoding="utf-8")
    log = LOG.read_text(encoding="utf-8")

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"{name}: {'PASS' if cond else 'FAIL'}{(' - ' + detail) if detail else ''}")

    # 1. Format, provenance, and no-torch rule.
    m, c, ev = d["model"], d["corpus"], d["evaluation"]
    prov = (
        d["format"] == "bloodplugs.w4a16-model-quality-report" and d["schema_version"] == 1 and
        "no torch" in d["method"] and d["method"] == "native HIP/Blood (no torch)" and
        m["name"] == "Llama 3.2 1B Instruct" and m["sha256"] == EXPECTED_MODEL_SHA and
        m["file_size"] == EXPECTED_MODEL_SIZE and m["weight_quant"] == "Q8_0" and
        (m["layers"], m["hidden"], m["ffn"], m["heads"], m["kv_heads"], m["head_dim"], m["vocab"]) ==
        (16, 2048, 8192, 32, 8, 64, 128256) and
        c["text_sha256"] == EXPECTED_CORPUS_SHA and c["token_count"] == 299668 and
        c["bos_added"] is True and c["ids_sha256"] == EXPECTED_IDS_SHA and
        c["path"] == "data/wikitext-2/test.txt" and c["url"].endswith("/wikitext-2/test.txt") and
        ev["tokens_budget"] == 32768 and ev["context"] == 2048 and ev["windows"] == 16 and
        ev["predicted_tokens"] == 32752
    )
    check("report format/provenance (model+corpus hashes, Llama-3.2-1B shapes, 16x2048 eval)", prov)

    corpus_file = (CORPUS.exists() and CORPUS.stat().st_size == EXPECTED_CORPUS_SIZE and
                   hashlib.sha256(CORPUS.read_bytes()).hexdigest() == EXPECTED_CORPUS_SHA)
    check("held-out corpus file present with expected size and SHA-256", corpus_file)
    no_torch = ("import torch" not in harness and "from torch" not in harness and
                "import torch" not in kernels and "torch" not in kernels.lower())
    check("committed evaluator uses no torch (harness + HIP kernels)", no_torch)
    kernel_ops = all(k in kernels for k in (
        "eval_rmsnorm_kernel", "eval_rope_pack_qk_kernel", "eval_v_transpose_kernel",
        "eval_softmax_causal_kernel", "eval_silu_mul_kernel", "eval_residual_add_kernel",
        "eval_embed_gather_kernel", "eval_logit_stats_kernel", "eval_top5_kernel"))
    check("HIP helper kernels cover RMSNorm/RoPE/attention/SiLU/residual/embed/NLL/KL/top-5", kernel_ops)
    check("harness calls DLL projection API for W4A16 and Q8_ref",
          "bloodplugs_dev_gemm_w4a16_ex" in harness and "bloodplugs_dev_gemm_f16" in harness and
          "quantize_w4" in harness and "mode 1" in d["variants"]["w4a16"])

    # 2. Held-out perplexity / KL / top-k arithmetic and per-window aggregation.
    p = d["perplexity_and_distribution"]
    pw = p["per_window"]
    n = p["evaluated_tokens"]
    agg_ok = (
        len(pw) == 16 and n == 32752 and p["windows"] == 16 and p["context"] == 2048 and
        all(w["window"] == i for i, w in enumerate(pw)) and
        close(p["q8_nll"], sum(w["nll_q8"] for w in pw) / len(pw), 1e-12) and
        close(p["w4_nll"], sum(w["nll_w4"] for w in pw) / len(pw), 1e-12) and
        close(p["delta_nll"], p["w4_nll"] - p["q8_nll"]) and
        close(p["q8_ppl"], math.exp(p["q8_nll"])) and
        close(p["w4_ppl"], math.exp(p["w4_nll"])) and
        close(p["ppl_ratio"], p["w4_ppl"] / p["q8_ppl"]) and
        close(p["ppl_delta_pct"], (p["ppl_ratio"] - 1.0) * 100.0) and
        all(w["nll_q8"] > 0 and w["nll_w4"] > 0 and w["kl_mean"] >= 0 and
            0 <= w["top1"] <= 1 and 0 <= w["top5_overlap"] <= 1 and 0 <= w["top5_set_equal"] <= 1
            for w in pw)
    )
    check("held-out NLL/PPL/delta arithmetic and 16-window aggregation", agg_ok)
    dist_ok = (
        0 <= p["top1_agreement"] <= 1 and 0 <= p["top5_overlap_mean"] <= 1 and
        0 <= p["top5_set_equal"] <= 1 and p["top1_agreement"] > p["top5_set_equal"] and
        0 < p["kl_median"] <= p["kl_mean"] <= p["kl_p95"] <= p["kl_max"] and
        p["kl_mean"] <= 1.0 and
        close(p["top1_agreement"], float(statistics.mean(w["top1"] for w in pw)), 1e-12) and
        close(p["top5_overlap_mean"], float(statistics.mean(w["top5_overlap"] for w in pw)), 1e-12) and
        close(p["top5_set_equal"], float(statistics.mean(w["top5_set_equal"] for w in pw)), 1e-12)
    )
    check("KL quantile ordering and top-1/top-5 mean consistency", dist_ok)
    verdict_fail = p["ppl_delta_pct"] > 10.0 and p["kl_mean"] > 0.05
    check("quality gate verdict consistent with measured degradation (PPL +16.3%, KL 0.139)",
          verdict_fail and "NOT PASSED" in doc and "16.3%" in doc and "+16.29%" in doc)

    # 3. Layer-wise / per-projection error summaries.
    lw = d["layerwise"]
    hs = lw["hidden_state_error"]
    pe = lw["projection_error_per_layer"]
    ps = lw["projection_error_by_projection"]
    layer_ok = (
        lw["window"] == 0 and len(hs) == 16 and len(pe) == 80 and len(ps) == 5 and
        all(h["layer"] == i and 0 <= h["cosine"] <= 1 and h["rms_rel"] >= 0 and
            h["hidden_rms_q8"] > 0 and h["hidden_rms_w4"] > 0 for i, h in enumerate(hs)) and
        hs[0]["rms_rel"] > 0.11 and 5.7 < hs[1]["rms_rel"] * 100 < 5.9 and
        all(hs[i]["rms_rel"] < hs[i + 1]["rms_rel"] for i in range(1, 15)) and
        hs[15]["rms_rel"] > 0.30 and hs[15]["cosine"] > 0.94 and
        len({(e["layer"], e["projection"]) for e in pe}) == 80 and
        {e["projection"] for e in pe} == set(PROJS)
    )
    check("layer-wise hidden-state trajectory (L0 11.2%, L1 dip 5.8%, monotonic rise to L15 32.7%)", layer_ok)
    proj_ok = True
    for name in PROJS:
        rows = [e for e in pe if e["projection"] == name]
        s = ps[name]
        proj_ok &= (
            len(rows) == 16 and close(s["rms_rel_mean"], sum(e["rms_rel"] for e in rows) / 16, 1e-12) and
            close(s["rms_rel_max"], max(e["rms_rel"] for e in rows), 1e-12) and
            close(s["cosine_mean"], sum(e["cosine"] for e in rows) / 16, 1e-12) and
            close(s["cosine_min"], min(e["cosine"] for e in rows), 1e-12) and
            close(s["max_abs_err_max"], max(e["max_abs_err"] for e in rows), 1e-12) and
            all(0 <= e["cosine"] <= 1 and e["output_rms"] > 0 for e in rows)
        )
    check("per-projection summaries match 16-layer details", proj_ok)
    sensitive_ok = (
        ps["o"]["rms_rel_mean"] > 0.09 and ps["down"]["rms_rel_mean"] > 0.09 and
        ps["qkv"]["rms_rel_mean"] < 0.04 and
        max(PROJS, key=lambda k: ps[k]["rms_rel_mean"]) == "o" and
        max(PROJS, key=lambda k: ps[k]["max_abs_err_max"]) == "down"
    )
    check("sensitive projection finding (O worst mean RMS, Down worst max abs, QKV most tolerant)", sensitive_ok)
    doc_table = {int(a): (float(b), float(c)) for a, b, c in
                 re.findall(r"^\|\s*(\d+)\s*\|\s*([0-9.]+)%\s*\|\s*([0-9.]+)\s*\|", doc, re.M)}
    doc_rows = (len(doc_table) == 16 and
                all(abs(doc_table[i][0] - hs[i]["rms_rel"] * 100) < 0.006 and
                    abs(doc_table[i][1] - hs[i]["cosine"]) < 0.000006 for i in range(16)))
    check("doc 16-row layer table matches report values (11.20% L0, 5.81% L1, 32.73% L15)", doc_rows)

    # 4. Sequence-level arithmetic.
    seq = d["sequence_level"]
    res, sm = seq["results"], seq["summary"]
    seq_ok = (
        len(res) == 4 and sm["prompts"] == 4 and sm["gen_tokens"] == 16 and
        all(len(r["q8_ids"]) == 16 and len(r["w4_ids"]) == 16 for r in res) and
        all(r["prompt_id"] == i for i, r in enumerate(res)) and
        all(r["first_divergence"] == next((i for i, (a, b) in enumerate(zip(r["q8_ids"], r["w4_ids"])) if a != b), None)
            for r in res) and
        all(r["matching_prefix"] == (16 if r["first_divergence"] is None else r["first_divergence"]) for r in res) and
        all(r["exact_match"] == (r["first_divergence"] is None) for r in res) and
        all(close(r["token_agreement"], sum(a == b for a, b in zip(r["q8_ids"], r["w4_ids"])) / 16, 1e-12) for r in res) and
        close(sm["mean_matching_prefix"], sum(r["matching_prefix"] for r in res) / 4, 1e-12) and
        close(sm["mean_token_agreement"], sum(r["token_agreement"] for r in res) / 4, 1e-12) and
        sm["exact_matches"] == sum(r["exact_match"] for r in res)
    )
    check("sequence-level greedy agreement arithmetic (4 prompts x 16 tokens, 0/4 exact)", seq_ok and sm["exact_matches"] == 0)

    # 5. External llama.cpp cross-check.
    x = d.get("external_reference_check")
    if isinstance(x, dict):
        ours, ref, rel = x["harness_cumulative_ppl"], x["llama_cpp_cumulative_ppl"], x["cumulative_rel_diff_pct"]
        expected_rel = [abs(a - b) / b * 100.0 for a, b in zip(ours, ref)]
        x_ok = (
            len(ref) == 16 and len(ours) == 16 and len(rel) == 16 and
            all(close(a, b, 1e-9) for a, b in zip(rel, expected_rel)) and
            close(x["max_cumulative_rel_diff_pct"], max(rel), 1e-12) and
            close(x["final_rel_diff_pct"], abs(x["final_harness_ppl"] - x["final_llama_cpp_ppl"]) /
                  x["final_llama_cpp_ppl"] * 100.0, 1e-12) and
            x["passed"] is True and x["max_cumulative_rel_diff_pct"] <= 0.5 and
            x["final_rel_diff_pct"] <= 0.5 and
            "last 1023" in x["protocol"] and "llama-perplexity" in x["reference"]
        )
    else:
        x_ok = False
    if x_ok:
        check("external llama.cpp Q8_0 cross-check (final PPL %.4f vs %.4f, %.3f%% diff)" %
              (x["final_harness_ppl"], x["final_llama_cpp_ppl"], x["final_rel_diff_pct"]), True)
    else:
        check("external llama.cpp Q8_0 cross-check", False)
    check("docs and raw log record cross-check results",
          "11.4772" in doc and "11.4751" in doc and "CROSS-CHECK" in log and "0.018" in doc)

    # 6. No-bloat production rule documented.
    check("no-bloat production rule documented (native quantised storage, no full FP16/FP32 copies)",
          "No-bloat requirement" in doc and "no full-model FP16/FP32 weight copies" in doc and
          "fused inside kernels/LDS" in doc and "Q8_0 model stays Q8_0" in doc)
    src_text = "\n".join(p.read_text(encoding="utf-8", errors="replace")
                         for p in sorted((ROOT / "src").glob("*.blood")))
    isolated = ("w4a16_eval_ops" not in src_text and "w4a16_quality" not in src_text and
                "torch" not in src_text.lower() and
                "Evaluation-only temporary buffers/approaches must never leak into production dispatch"
                in doc)
    check("evaluation harness/kernels are isolated from production src/", isolated)

    print(f"QUALITY REPORT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
