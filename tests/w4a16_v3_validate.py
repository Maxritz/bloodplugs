"""W4A16 Quality Optimisation v3: independent validation of the frozen
`combined-kl-g32` candidate.

Loads the frozen artifact produced by tests/w4a16_v3_freeze.py, verifies its
SHA-256 digests against docs/w4a16-v3-frozen-candidate.json, then evaluates the
frozen candidate (no retraining, no test-set tuning) against Q8_0 reference on:
  * WikiText-2 test split (reproducibility check of the v2 result)
  * WikiText-2 validation split (independent corpus 1, first 32,768 tokens)
  * Penn Treebank test split (independent corpus 2, first 32,768 tokens)
plus greedy sequence agreement on fixed prompts.

Production kernel/selector/blobs are untouched; evaluation uses the isolated
native evaluator process (no torch).

Run: python tests\\w4a16_v3_validate.py
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pickle
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import w4a16_quant_opt_v2 as V2R
import w4a16_quality_native as QN

MANIFEST = ROOT / "docs" / "w4a16-v3-frozen-candidate.json"
TOKENIZE_EXE = QN.TOKENIZE_EXE
CORPORA = {
    "wikitext2-test": {
        "path": "data/wikitext-2/test.txt",
        "url": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt",
        "role": "original held-out test (reproducibility check; already used in v1/v2)",
    },
    "wikitext2-valid": {
        "path": "data/validation/wikitext2-valid.txt",
        "url": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/valid.txt",
        "role": "independent held-out corpus 1 (never used for calibration or config selection)",
    },
    "ptb-test": {
        "path": "data/validation/ptb-test.txt",
        "url": "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.test.txt",
        "role": "independent held-out corpus 2 (different dataset/domain; never used for calibration or config selection)",
    },
}
PROMPTS = [
    "The capital of France is",
    "Once upon a time, a small robot lived in a workshop and learned to paint. One day,",
    "Explain in simple terms why the sky is blue:",
    "Write a Python function that adds two numbers:\n\ndef add(a, b):\n",
    "What is the boiling point of water at sea level?",
    "Translate 'good morning' into French:",
]
DEFAULT_REPORT = ROOT / "docs" / "w4a16-v3-independent-validation-report.json"
DEFAULT_LOG = ROOT / "docs" / "w4a16-v3-independent-validation-output.txt"


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tokenize_file(model_path: str, path: Path) -> list[int]:
    r = subprocess.run([TOKENIZE_EXE, "-m", model_path, "-f", str(path), "--ids"],
                       capture_output=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError("llama-tokenize failed: " + r.stderr.decode("utf-8", "replace")[:300])
    out = r.stdout.decode("utf-8", "replace")
    m = re.search(r"\[([^\]]*)\]", out)
    if not m:
        raise RuntimeError("llama-tokenize output parse failed")
    return [int(x) for x in re.findall(r"-?\d+", m.group(1))]


def corpus_slice(model_path: str, spec: dict, tokens: int, context: int) -> tuple[list[int], dict]:
    path = ROOT / spec["path"]
    ids_all = tokenize_file(model_path, path)
    sl = ids_all[:tokens]
    if len(sl) < tokens:
        raise RuntimeError(f"{path}: only {len(sl)} tokens, need {tokens}")
    return sl, {
        "path": spec["path"], "url": spec["url"], "role": spec["role"],
        "text_sha256": sha_file(path), "text_size": path.stat().st_size,
        "tokenizer": "Llama-3.2 tokenizer via llama.cpp llama-tokenize 1.2.0-dev build 13599; BOS included once",
        "total_tokens": len(ids_all), "bos_added": bool(ids_all and ids_all[0] == 128000),
        "slice_tokens": tokens, "context": context, "windows": tokens // context,
        "predicted_tokens": tokens // context * (context - 1),
        "slice_token_ids_sha256": hashlib.sha256(np.asarray(sl, dtype=np.int32).tobytes()).hexdigest(),
        "first_ids": sl[:8],
        "window_scheme": "non-overlapping 2048-token windows; each window predicts positions 1..2047",
    }


def greedy_sequences(model: QN.NativeModel, model_path: str, gen_tokens: int) -> dict:
    results = []
    for pi, prompt in enumerate(PROMPTS):
        pids = QN.tokenize_text(model_path, prompt)
        gens = {}
        for variant in ("q8", "w4"):
            ids = list(pids)
            gen = []
            dst = model.logits_q8 if variant == "q8" else model.logits_w4
            for _ in range(gen_tokens):
                model.forward(variant, ids, dst)
                tok = model.argmax_last(len(ids), dst)
                ids.append(tok); gen.append(tok)
            gens[variant] = gen
        gq, gw = gens["q8"], gens["w4"]
        first_div = next((i for i, (a, b) in enumerate(zip(gq, gw)) if a != b), None)
        prefix = gen_tokens if first_div is None else first_div
        agree = sum(1 for a, b in zip(gq, gw) if a == b) / gen_tokens
        results.append({
            "prompt_id": pi, "prompt": prompt, "prompt_tokens": len(pids),
            "q8_ids": gq, "w4_ids": gw,
            "first_divergence": first_div, "matching_prefix": prefix,
            "exact_match": first_div is None, "token_agreement": agree,
        })
    summary = {
        "prompts": len(results), "gen_tokens": gen_tokens,
        "mean_matching_prefix": float(np.mean([r["matching_prefix"] for r in results])),
        "mean_token_agreement": float(np.mean([r["token_agreement"] for r in results])),
        "exact_matches": int(sum(1 for r in results if r["exact_match"])),
    }
    return {"summary": summary, "results": results}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=QN.DEFAULT_MODEL)
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--context", type=int, default=QN.CTX)
    ap.add_argument("--gen-tokens", type=int, default=16)
    ap.add_argument("--report", default=str(DEFAULT_REPORT))
    ap.add_argument("--log", default=str(DEFAULT_LOG))
    ap.add_argument("--artifacts-dir", default=None, help="override frozen artifact dir (default from manifest)")
    args = ap.parse_args()
    assert args.context == QN.CTX and args.tokens % args.context == 0
    report_path = Path(args.report)
    if not report_path.is_absolute():
        report_path = ROOT / report_path
    log_path = Path(args.log)
    if not log_path.is_absolute():
        log_path = ROOT / log_path
    log = QN.Log(log_path)
    t_start = time.time()
    try:
        log.line("W4A16 v3 independent validation of frozen combined-kl-g32 (native HIP/Blood, no torch)")
        log.line(f"started {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        model_path = Path(args.model)
        model_sha = sha_file(model_path)
        if model_sha != manifest["model"]["sha256"]:
            raise RuntimeError(f"model sha mismatch: {model_sha} != {manifest['model']['sha256']}")
        art_dir = Path(args.artifacts_dir) if args.artifacts_dir else ROOT / manifest["artifact"]["directory"]
        if not art_dir.is_absolute():
            art_dir = ROOT / art_dir
        log.line(f"manifest={MANIFEST.name} candidate={manifest['candidate']} artifact={art_dir}")
        # Verify frozen artifact digests against manifest.
        layers = []
        combined = hashlib.sha256()
        art_ok = True
        for entry in sorted(manifest["artifact"]["layers"], key=lambda x: x["layer"]):
            p = art_dir / entry["file"]
            if not p.exists():
                raise RuntimeError(f"missing frozen artifact file {p}")
            h = sha_file(p)
            if h != entry["sha256"] or p.stat().st_size != entry["bytes"]:
                art_ok = False
                log.line(f"  DIGEST MISMATCH {p.name}: {h} != {entry['sha256']}")
            combined.update(h.encode())
            with p.open("rb") as f:
                obj = pickle.load(f)
            layers.append(obj["pre_l"])
        digest = combined.hexdigest()
        if digest != manifest["artifact"]["combined_layer_digest_sha256"]:
            art_ok = False
        if not art_ok:
            raise RuntimeError("frozen artifact digest verification failed")
        log.line(f"frozen artifact verified: {len(layers)} layers, combined digest {digest[:16]}…, bytes={manifest['artifact']['total_bytes']}")

        model = QN.NativeModel(args.model, log, max_t=args.context)
        model.set_w4_precomputed(layers)
        # evaluate each corpus
        corpora_out = {}
        for cname, spec in CORPORA.items():
            ids, meta = corpus_slice(args.model, spec, args.tokens, args.context)
            n_windows = args.tokens // args.context
            t0 = time.time()
            res = V2R.evaluate_quality_v2(model, ids, n_windows, args.context,
                                          do_layerwise=True, include_windows=True)
            q = res["perplexity_and_distribution"]
            tail = res["tail_and_logit"]
            gate = V2R.gate_status(q)
            corpora_out[cname] = {"corpus": meta, "quality": res, "gate": gate}
            log.line(f"[{cname}] Q8 PPL={q['q8_ppl']:.4f} W4 PPL={q['w4_ppl']:.4f} (delta {q['ppl_delta_pct']:+.2f}%) "
                     f"KL={q['kl_mean']:.5f} top1={q['top1_agreement']*100:.2f}% top5set={q['top5_set_equal']*100:.2f}% "
                     f"tailKL={tail['tail_kl_mean']:.5f} tailTop1={tail['tail_top1_agreement']*100:.2f}% "
                     f"hiddenL15={res['layerwise']['hidden_final_rms_rel']*100:.2f}% "
                     f"gate strict={gate['strict']} lenient={gate['lenient']} ({time.time()-t0:.1f}s)")
        # greedy sequence-level agreement (prompt-only, independent of corpora)
        t0 = time.time()
        seq = greedy_sequences(model, args.model, args.gen_tokens)
        log.line(f"greedy sequences: {seq['summary']} ({time.time()-t0:.1f}s)")
        for r in seq["results"]:
            log.line(f"  prompt {r['prompt_id']}: prefix={r['matching_prefix']}/{args.gen_tokens} "
                     f"agree={r['token_agreement']*100:.1f}% first_div={r['first_divergence']}")
        # verify reproducibility on WikiText-2 test vs v2 reference
        ref = manifest.get("v2_reference_metrics") or {}
        test_q = corpora_out["wikitext2-test"]["quality"]["perplexity_and_distribution"]
        test_tail = corpora_out["wikitext2-test"]["quality"]["tail_and_logit"]
        test_lw = corpora_out["wikitext2-test"]["quality"]["layerwise"]
        repro = {
            "v2_reference": ref,
            "frozen_reeval": {
                "q8_ppl": test_q["q8_ppl"], "w4_ppl": test_q["w4_ppl"],
                "ppl_delta_pct": test_q["ppl_delta_pct"], "kl_mean": test_q["kl_mean"],
                "top1_agreement": test_q["top1_agreement"], "top5_set_equal": test_q["top5_set_equal"],
                "hidden_final_rms_rel": test_lw["hidden_final_rms_rel"],
                "tail_kl_mean": test_tail["tail_kl_mean"],
            },
        }
        if ref:
            dp = abs(test_q["w4_ppl"] - ref["w4_ppl"]) / ref["w4_ppl"]
            dkl = abs(test_q["kl_mean"] - ref["kl_mean"]) / max(ref["kl_mean"], 1e-12)
            repro["ppl_rel_diff"] = dp
            repro["kl_rel_diff"] = dkl
            repro["reproduced"] = bool(dp <= 1e-5 and dkl <= 1e-5)
            log.line(f"frozen artifact reproduces v2 test result: PPL {test_q['w4_ppl']:.5f} vs {ref['w4_ppl']:.5f} "
                     f"(rel {dp:.2e}), KL {test_q['kl_mean']:.6f} vs {ref['kl_mean']:.6f} (rel {dkl:.2e}), reproduced={repro['reproduced']}")
            if not repro["reproduced"]:
                raise RuntimeError("frozen artifact did not reproduce v2 reference metrics")
        # Independent gate summary (exclude original test from 'independent' pass)
        indep = {k: v for k, v in corpora_out.items() if k != "wikitext2-test"}
        summary = {
            "independent_corpora": list(indep),
            "lenient_all_independent": all(v["gate"]["lenient"] for v in indep.values()),
            "strict_all_independent": all(v["gate"]["strict"] for v in indep.values()),
            "per_corpus_quality": {k: {
                "q8_ppl": v["quality"]["perplexity_and_distribution"]["q8_ppl"],
                "w4_ppl": v["quality"]["perplexity_and_distribution"]["w4_ppl"],
                "ppl_delta_pct": v["quality"]["perplexity_and_distribution"]["ppl_delta_pct"],
                "kl_mean": v["quality"]["perplexity_and_distribution"]["kl_mean"],
                "top1_agreement": v["quality"]["perplexity_and_distribution"]["top1_agreement"],
                "top5_set_equal": v["quality"]["perplexity_and_distribution"]["top5_set_equal"],
                "hidden_final_rms_rel": v["quality"]["layerwise"]["hidden_final_rms_rel"],
                "tail_kl_mean": v["quality"]["tail_and_logit"]["tail_kl_mean"],
                "gate": v["gate"],
            } for k, v in corpora_out.items()},
        }
        report = {
            "format": "bloodplugs.w4a16-independent-validation-report",
            "schema_version": 1,
            "phase": "W4A16 Quality Optimisation v3: frozen candidate independent validation",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "method": "native HIP/Blood evaluator (no torch); frozen artifact loaded from disk; Q8_0 reference; no tuning",
            "candidate": manifest["candidate"],
            "frozen_manifest": {"path": "docs/w4a16-v3-frozen-candidate.json", "sha256": sha_file(MANIFEST),
                                "artifact_verified": True, "artifact_combined_digest_sha256": digest,
                                "artifact_total_bytes": manifest["artifact"]["total_bytes"]},
            "model": manifest["model"],
            "calibration": manifest["calibration"],
            "frozen_parameters": manifest["frozen_parameters"],
            "evaluation": {"tokens_budget": args.tokens, "context": args.context,
                           "windows": args.tokens // args.context,
                           "predicted_tokens": args.tokens // args.context * (args.context - 1),
                           "gate_strict": "deltaPPL <= 5%, mean KL <= 0.05, top-1 >= 95%",
                           "gate_lenient": "deltaPPL <= 10%, mean KL <= 0.05, top-1 >= 90% (not automatic approval)"},
            "corpora": corpora_out,
            "sequence_level": seq,
            "reproducibility": repro,
            "summary": summary,
            "production_unchanged": {"kernel_engine": True, "selector": True, "int4_c8_blob": True, "w4a16_blob": True},
            "provenance": {"gpu": "AMD Radeon RX 6700 XT gfx1031",
                           "toolchain": "ROCm 10, AMD clang 24.0.0git; bloodplugs.dll; kernels/w4a16_eval_ops.hip; tests/w4a16_v3_validate.py",
                           "harness": "tests/w4a16_v3_validate.py",
                           "git_commit": V2R.git_head()},
        }
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        log.line(f"wrote report {report_path}")
        log.line(f"done in {time.time()-t_start:.1f}s")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
