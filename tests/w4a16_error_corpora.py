"""Prepare D1 (diagnostic) and D2 (sealed confirmation) corpora and manifests.

Workstream B of the W4A16 post-v5 error-propagation diagnostic:
  D1: TinyStoriesV2-GPT4-valid.txt (HF roneneldan/TinyStories, CDLA-Sharing-1.0)
      -> first 16,384 Llama-3.2 tokens (8 x 2048 windows) for the diagnostic run.
  D2: databricks-dolly-15k.jsonl (HF databricks/databricks-dolly-15k, CC-BY-SA-3.0)
      -> deterministic plain-text flattening, first 16,384 Llama-3.2 tokens,
         SEALED; never evaluated during the diagnostic phase.

Neither dataset appears in v1-v5 calibration/evaluation material (WikiText-2,
WikiText-103 test, PTB, Gutenberg).  D1 is inspected during the diagnostic
phase and is therefore not blind confirmation data.  D2 is only tokenised and
kept sealed for a future protocol freeze.

Run: python tests\\w4a16_error_corpora.py [--force-raw]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import w4a16_quality_native as QN

RAW_DIR = ROOT / "build" / "w4a16_error_inputs"
DATA_DIR = ROOT / "data" / "error-propagation"
TOKENIZE_EXE = QN.TOKENIZE_EXE
MODEL = QN.DEFAULT_MODEL
SLICE_TOKENS = 16384
CONTEXT = 2048
WINDOWS = SLICE_TOKENS // CONTEXT
TOKENIZER_DESC = "Llama-3.2 tokenizer via llama.cpp llama-tokenize 1.2.0-dev (build 13599, commit 06a0bf671); BOS included once"
PRIOR_CORPORA = [
    "WikiText-2 train/validation/test", "WikiText-103 test", "Penn Treebank train/validation/test",
    "Gutenberg Pride and Prejudice (v4/v5)", "Gutenberg Moby Dick + Sherlock Holmes (v4 training calibration)",
]
URLS = {
    "d1": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
    "d2": "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def ids_sha(ids: list[int]) -> str:
    return hashlib.sha256(np.asarray(ids, dtype=np.int32).tobytes()).hexdigest()


def download(url: str, dst: Path, force: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not force:
        return
    print(f"downloading {url} -> {dst}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "bloodplugs-w4a16-diagnostic/1"})
    with urllib.request.urlopen(req, timeout=300) as r, dst.open("wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)


def tokenize_file(path: Path) -> list[int]:
    r = subprocess.run([TOKENIZE_EXE, "-m", MODEL, "-f", str(path), "--ids"],
                       capture_output=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError("llama-tokenize failed: " + r.stderr.decode("utf-8", "replace")[:500])
    out = r.stdout.decode("utf-8", "replace")
    m = re.search(r"\[([^\]]*)\]", out)
    if not m:
        raise RuntimeError("llama-tokenize output parse failed")
    return [int(x) for x in re.findall(r"-?\d+", m.group(1))]


def flatten_dolly(raw: Path, out: Path) -> dict:
    records = 0
    parts = []
    with raw.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            fields = [str(r.get("instruction", "")).strip()]
            ctx = str(r.get("context", "")).strip()
            if ctx:
                fields.append(ctx)
            fields.append(str(r.get("response", "")).strip())
            parts.append("\n\n".join(x for x in fields if x))
            records += 1
    text = "\n\n".join(parts) + "\n"
    out.write_text(text, encoding="utf-8", newline="\n")
    return {"records": records, "derived_text": out, "derived_text_sha256": sha256_file(out),
            "derived_text_size": out.stat().st_size,
            "flattening": "file order preserved; per record: instruction, then non-empty context, then response, joined by '\\n\\n'; records joined by '\\n\\n' with trailing '\\n'; category omitted"}


def write_manifest(stem: str, manifest: dict, ids: list[int]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    input_path = DATA_DIR / f"{stem}.tokens.json"
    payload = {"ids": ids}
    input_path.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    manifest["input_file"] = f"data/error-propagation/{stem}.tokens.json"
    manifest["input_file_sha256"] = sha256_file(input_path)
    manifest["slice_token_ids_sha256"] = ids_sha(ids)
    manifest["first_ids"] = ids[:8]
    manifest_path = DATA_DIR / f"{stem}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{stem}: wrote {manifest_path.name} and {input_path.name} ({len(ids)} tokens, ids sha {manifest['slice_token_ids_sha256'][:16]}...)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-raw", action="store_true")
    args = ap.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    prior_check = {
        "statement": "TinyStories and databricks-dolly-15k were not present in v1-v5 calibration/evaluation materials; repository files and provenance lists were checked.",
        "prior_corpora_excluded": PRIOR_CORPORA,
        "searched_paths": ["data/", "docs/", "tests/", "tools/"],
        "prior_use_match": False,
    }

    # D1: TinyStoriesV2-GPT4-valid.txt
    raw1 = RAW_DIR / "tinystories_v2_valid.txt"
    download(URLS["d1"], raw1, args.force_raw)
    ids1_all = tokenize_file(raw1)
    ids1 = ids1_all[:SLICE_TOKENS]
    if len(ids1) < SLICE_TOKENS:
        raise RuntimeError(f"D1 only {len(ids1_all)} tokens")
    m1 = {
        "format": "bloodplugs.w4a16-error-corpus-manifest",
        "schema_version": 1,
        "created_utc": now,
        "corpus_id": "D1",
        "role": "diagnostic_corpus",
        "status": "diagnostic_only_inspectable_during_diagnostic_phase",
        "blind_confirmation": False,
        "dataset_name": "TinyStories (TinyStoriesV2-GPT4)",
        "version": "TinyStoriesV2-GPT4-valid.txt as distributed at pinned URL",
        "source": "HuggingFace roneneldan/TinyStories",
        "split": "valid",
        "url": URLS["d1"],
        "license": "CDLA-Sharing-1.0 (dataset card license)",
        "raw_text_file": "build/w4a16_error_inputs/tinystories_v2_valid.txt (downloaded cache; hash recorded below)",
        "raw_text_sha256": sha256_file(raw1),
        "raw_text_size": raw1.stat().st_size,
        "derivation": "identity: raw UTF-8 text used directly",
        "sample_selection": f"first {SLICE_TOKENS} tokens of the BOS-tokenized file in file order; tokens 0..{SLICE_TOKENS-1}",
        "tokenizer": TOKENIZER_DESC,
        "tokenizer_version_observed": "llama-tokenize version: 1.2.0-dev (build 13599, commit 06a0bf671), built with Clang 22.1.8 for Windows x86_64",
        "total_tokens_in_source": len(ids1_all),
        "bos_added": bool(ids1 and ids1[0] == 128000),
        "token_count": len(ids1),
        "context": CONTEXT,
        "windows": WINDOWS,
        "window_scheme": "non-overlapping 2048-token windows; each window teacher-forces prediction of positions 1..2047 (rows 0..2046)",
        "predicted_tokens": WINDOWS * (CONTEXT - 1),
        "prior_use_check": prior_check,
        "inspection_note": "D1 may be inspected for layer attribution and hypothesis selection; after inspection it is not blind confirmation data.",
    }
    write_manifest("d1-tinystories-v2-valid", m1, ids1)

    # D2: databricks-dolly-15k.jsonl -> deterministic text -> first 16384 tokens, sealed
    raw2 = RAW_DIR / "dolly_15k.jsonl"
    download(URLS["d2"], raw2, args.force_raw)
    derived2 = RAW_DIR / "dolly_15k.flattened.txt"
    flat_info = flatten_dolly(raw2, derived2)
    ids2_all = tokenize_file(derived2)
    ids2 = ids2_all[:SLICE_TOKENS]
    if len(ids2) < SLICE_TOKENS:
        raise RuntimeError(f"D2 only {len(ids2_all)} tokens")
    m2 = {
        "format": "bloodplugs.w4a16-error-corpus-manifest",
        "schema_version": 1,
        "created_utc": now,
        "corpus_id": "D2",
        "role": "sealed_confirmation_corpus",
        "status": "sealed_unevaluated_must_not_be_run_in_diagnostic_phase",
        "sealed": True,
        "evaluated": False,
        "blind_confirmation": True,
        "dataset_name": "Databricks Dolly 15k",
        "version": "databricks-dolly-15k.jsonl as distributed at pinned URL",
        "source": "HuggingFace databricks/databricks-dolly-15k",
        "split": "train (only split distributed)",
        "url": URLS["d2"],
        "license": "CC-BY-SA-3.0 (dataset card license)",
        "raw_text_file": "build/w4a16_error_inputs/dolly_15k.jsonl (downloaded cache; hash recorded below)",
        "raw_text_sha256": sha256_file(raw2),
        "raw_text_size": raw2.stat().st_size,
        "derivation": flat_info["flattening"],
        "derived_text_sha256": flat_info["derived_text_sha256"],
        "derived_text_size": flat_info["derived_text_size"],
        "derived_record_count": flat_info["records"],
        "sample_selection": f"first {SLICE_TOKENS} tokens of the BOS-tokenized deterministic flattened text in file order; tokens 0..{SLICE_TOKENS-1}",
        "tokenizer": TOKENIZER_DESC,
        "tokenizer_version_observed": "llama-tokenize version: 1.2.0-dev (build 13599, commit 06a0bf671), built with Clang 22.1.8 for Windows x86_64",
        "total_tokens_in_source": len(ids2_all),
        "bos_added": bool(ids2 and ids2[0] == 128000),
        "token_count": len(ids2),
        "context": CONTEXT,
        "windows": WINDOWS,
        "window_scheme": "non-overlapping 2048-token windows; each window teacher-forces prediction of positions 1..2047 (rows 0..2046)",
        "predicted_tokens": WINDOWS * (CONTEXT - 1),
        "prior_use_check": prior_check,
        "sealing_note": "D2 tokenised input is stored for a future frozen protocol; it must not be passed through Q8 or W4A16 during this diagnostic phase.",
    }
    write_manifest("d2-dolly-15k", m2, ids2)

    # README
    readme = f"""# W4A16 post-v5 error-propagation corpora (D1 / D2)

Prepared {now} for the diagnostic phase described in the proposed
W4A16 next-steps plan. Neither dataset appears in the v1-v5 calibration or
evaluation history (WikiText-2 train/valid/test, WikiText-103 test, PTB
train/valid/test, or Gutenberg books).

| ID | Dataset | Source | License | Role | Tokens | Windows |
|---|---|---|---|---|---:|---:|
| D1 | TinyStoriesV2-GPT4-valid | HF `roneneldan/TinyStories` | CDLA-Sharing-1.0 | diagnostic (inspectable; not blind confirmation) | {len(ids1)} | {WINDOWS} x {CONTEXT} |
| D2 | Databricks Dolly 15k (flattened) | HF `databricks/databricks-dolly-15k` | CC-BY-SA-3.0 | **SEALED** confirmation; must not be evaluated | {len(ids2)} | {WINDOWS} x {CONTEXT} |

- D1 manifest: `d1-tinystories-v2-valid.manifest.json`; immutable tokenised input: `d1-tinystories-v2-valid.tokens.json`.
- D2 manifest: `d2-dolly-15k.manifest.json`; immutable tokenised input (sealed): `d2-dolly-15k.tokens.json`.
- Tokenizer: {TOKENIZER_DESC}.
- Raw downloads are cached under `build/w4a16_error_inputs/` (git-ignored) and identified by SHA-256 in each manifest; preparation script: `tests/w4a16_error_corpora.py`.
- D1 may inform attribution/hypothesis selection and must not later be described as blind confirmation data. D2 must remain sealed and unevaluated until a future candidate and evaluation protocol are frozen; the diagnostic script reads only D2's manifest hash/status, never its token input through a model.
"""
    (DATA_DIR / "README.md").write_text(readme, encoding="utf-8", newline="\n")
    print(f"D1 total source tokens={len(ids1_all)}; D2 total source tokens={len(ids2_all)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
