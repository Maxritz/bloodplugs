"""W4A16 v4 workstream A: evaluate frozen v3 control + v4 domain-diverse
calibration candidates on untouched v4 evaluation corpora.

Corpora (never used for calibration or v1-v3 selection):
  * WikiText-103 test (first 32768 tokens; new Wikipedia corpus)
  * Penn Treebank validation (first 32768 tokens; new, untouched in v1-v3)
  * Project Gutenberg Pride and Prejudice (first 32768 tokens; literary books)
PTB test is NOT evaluated here (already used in v3; not a tuning target).

Also records 6x16 greedy sequence agreement per candidate and gates.
Writes docs/w4a16-v4-candidates-report.json + log. Held-out-only evaluation;
no weight or calibration changes happen here.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import w4a16_quality_native as QN
import w4a16_quant_opt_v2 as V2R
import w4a16_v3_validate as V3

PROVENANCE = ROOT / "data" / "v4-validation" / "provenance.json"
CONTROL = ROOT / "docs" / "w4a16-v3-frozen-candidate.json"
REPORT = ROOT / "docs" / "w4a16-v4-candidates-report.json"
LOG = ROOT / "docs" / "w4a16-v4-candidates-output.txt"
CORPORA = {
    "wikitext103-test": {"role": "new untouched v4 corpus: WikiText-103 test (Wikipedia)"},
    "ptb-valid": {"role": "new untouched v4 corpus: Penn Treebank validation (news; same domain family as PTB test, not used in v1-v3)"},
    "gutenberg-pride-prejudice": {"role": "new untouched v4 corpus: Project Gutenberg Pride and Prejudice (literary books)"},
}


def load_candidate_manifest_list(explicit: list[str] | None):
    manifests = [CONTROL]
    for p in sorted((ROOT / "docs").glob("w4a16-v4-*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if d.get("format") == "bloodplugs.w4a16-frozen-candidate" and str(d.get("candidate", "")).startswith("v4-"):
            manifests.append(p)
    if explicit:
        want = set(explicit)
        out = []
        for p in manifests:
            d = json.loads(p.read_text(encoding="utf-8"))
            if p == CONTROL or d.get("candidate") in want:
                out.append(p)
        manifests = out
    return manifests


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=QN.DEFAULT_MODEL)
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--context", type=int, default=QN.CTX)
    ap.add_argument("--candidates", nargs="*", default=None)
    ap.add_argument("--skip-sequences", action="store_true")
    args = ap.parse_args()
    assert args.tokens % args.context == 0
    log = QN.Log(LOG)
    t_start = time.time()
    try:
        log.line("W4A16 v4 candidate evaluation on untouched corpora")
        log.line(f"started {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
        prov = json.loads(PROVENANCE.read_text(encoding="utf-8"))
        manifests = load_candidate_manifest_list(args.candidates)
        names = [json.loads(p.read_text(encoding="utf-8"))["candidate"] for p in manifests]
        log.line(f"candidates: {names}")
        model = QN.NativeModel(args.model, log, max_t=args.context)
        # prepare corpora once
        corp_data = {}
        for cname, spec in CORPORA.items():
            pm = prov[cname]
            path = ROOT / pm["path"]
            ids = V3.tokenize_file(args.model, path)
            sl = ids[:args.tokens]
            meta = {**pm, **spec, "total_tokens": len(ids), "slice_tokens": args.tokens,
                    "windows": args.tokens // args.context,
                    "predicted_tokens": args.tokens // args.context * (args.context - 1),
                    "text_sha256": V3.sha_file(path), "text_size": path.stat().st_size,
                    "slice_ids_sha256": hashlib.sha256(np.asarray(sl, dtype=np.int32).tobytes()).hexdigest()}
            if pm.get("slice_ids_sha256") != meta["slice_ids_sha256"]:
                raise RuntimeError(f"{cname}: slice ids hash mismatch vs provenance")
            corp_data[cname] = (sl, meta)
            log.line(f"corpus {cname}: {meta['predicted_tokens']} predicted tokens ({meta['windows']} x {args.context}); text sha {meta['text_sha256'][:16]}… verified")
        results = {}
        for manifest_path in manifests:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            cname = manifest["candidate"]
            log.line(f"=== candidate {cname} ===")
            art_dir = ROOT / manifest["artifact"]["directory"]
            layers = []
            combined = hashlib.sha256()
            for entry in sorted(manifest["artifact"]["layers"], key=lambda x: x["layer"]):
                p = art_dir / entry["file"]
                if not p.exists():
                    raise RuntimeError(f"missing artifact {p}")
                h = V3.sha_file(p)
                if h != entry["sha256"]:
                    raise RuntimeError(f"digest mismatch {p}")
                combined.update(h.encode())
                with p.open("rb") as f:
                    layers.append(pickle.load(f)["pre_l"])
            if combined.hexdigest() != manifest["artifact"]["combined_layer_digest_sha256"]:
                raise RuntimeError(f"{cname}: combined digest mismatch")
            model.set_w4_precomputed(layers)
            cand = {"manifest": str(manifest_path.relative_to(ROOT)).replace("\\", "/"),
                    "artifact_verified": True, "calibration": manifest["calibration"],
                    "awq_alpha_histogram": manifest["awq_alpha_histogram"],
                    "corpora": {}}
            for corp_name, (ids, meta) in corp_data.items():
                t0 = time.time()
                res = V2R.evaluate_quality_v2(model, ids, args.tokens // args.context, args.context,
                                              do_layerwise=True, include_windows=True)
                q = res["perplexity_and_distribution"]
                tail = res["tail_and_logit"]
                gate = V2R.gate_status(q)
                cand["corpora"][corp_name] = {"corpus": meta, "quality": res, "gate": gate}
                log.line(f"[{cname} | {corp_name}] Q8 PPL={q['q8_ppl']:.4f} W4 PPL={q['w4_ppl']:.4f} "
                         f"(delta {q['ppl_delta_pct']:+.2f}%) KL={q['kl_mean']:.5f} top1={q['top1_agreement']*100:.2f}% "
                         f"top5set={q['top5_set_equal']*100:.2f}% tailKL={tail['tail_kl_mean']:.5f} "
                         f"tailTop1={tail['tail_top1_agreement']*100:.2f}% hiddenL15={res['layerwise']['hidden_final_rms_rel']*100:.2f}% "
                         f"gate strict={gate['strict']} lenient={gate['lenient']} ({time.time()-t0:.1f}s)")
            if not args.skip_sequences:
                seq = V3.greedy_sequences(model, args.model, 16)
                cand["sequence_level"] = seq
                log.line(f"[{cname}] greedy 6x16: mean_prefix={seq['summary']['mean_matching_prefix']:.2f}/16 "
                         f"agreement={seq['summary']['mean_token_agreement']*100:.2f}% exact={seq['summary']['exact_matches']}/6")
            results[cname] = cand
            del layers
        # Predeclared comparison summary vs control across v4 corpora
        control_name = "combined-kl-g32"
        summary = {"v4_corpora": list(CORPORA), "predeclared_selection_rule":
                   "evaluate control + candidates once on untouched v4 corpora; report gates per corpus; do not tune on already-evaluated PTB test; prefer a v4 candidate only if it passes lenient on all v4 corpora and improves PTB-valid/WikiText-103 without regressing",
                   "per_candidate": {}}
        for cname, cand in results.items():
            per = {}
            for corp in CORPORA:
                q = cand["corpora"][corp]["quality"]["perplexity_and_distribution"]
                per[corp] = {
                    "ppl_delta_pct": q["ppl_delta_pct"], "kl_mean": q["kl_mean"],
                    "top1_agreement": q["top1_agreement"], "top5_set_equal": q["top5_set_equal"],
                    "tail_kl_mean": cand["corpora"][corp]["quality"]["tail_and_logit"]["tail_kl_mean"],
                    "hidden_final_rms_rel": cand["corpora"][corp]["quality"]["layerwise"]["hidden_final_rms_rel"],
                    "lenient": cand["corpora"][corp]["gate"]["lenient"],
                    "strict": cand["corpora"][corp]["gate"]["strict"],
                }
            per["lenient_all_v4"] = all(per[c]["lenient"] for c in CORPORA)
            per["strict_all_v4"] = all(per[c]["strict"] for c in CORPORA)
            summary["per_candidate"][cname] = per
        report = {
            "format": "bloodplugs.w4a16-v4-candidates-report",
            "schema_version": 1,
            "phase": "W4A16 v4 workstream A: domain-diverse calibration evaluation on untouched corpora",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "method": "native HIP/Blood evaluator (no torch); frozen artifacts; Q8_0 reference; no tuning in this script",
            "candidate_order": names,
            "candidates": results,
            "summary": summary,
            "ptb_test_policy": "PTB test was already evaluated in v3 and is NOT used here for v4 tuning/selection",
            "production_unchanged": {"kernel_engine": True, "selector": True, "int4_c8_blob": True, "w4a16_blob": True},
            "provenance": {"gpu": "AMD Radeon RX 6700 XT gfx1031",
                           "toolchain": "ROCm 10, AMD clang 24.0.0git; bloodplugs.dll; kernels/w4a16_eval_ops.hip; tests/w4a16_v4_evaluate.py",
                           "harness": "tests/w4a16_v4_evaluate.py", "git_commit": V2R.git_head()},
        }
        REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        log.line(f"wrote {REPORT}; done in {time.time()-t_start:.1f}s")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
