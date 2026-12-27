# W4A16 post-v5 error-propagation corpora (D1 / D2)

Prepared 2026-12-27T23:21:22Z for the diagnostic phase described in the proposed
W4A16 next-steps plan. Neither dataset appears in the v1-v5 calibration or
evaluation history (WikiText-2 train/valid/test, WikiText-103 test, PTB
train/valid/test, or Gutenberg books).

| ID | Dataset | Source | License | Role | Tokens | Windows |
|---|---|---|---|---|---:|---:|
| D1 | TinyStoriesV2-GPT4-valid | HF `roneneldan/TinyStories` | CDLA-Sharing-1.0 | diagnostic (inspectable; not blind confirmation) | 16384 | 8 x 2048 |
| D2 | Databricks Dolly 15k (flattened) | HF `databricks/databricks-dolly-15k` | CC-BY-SA-3.0 | **SEALED** confirmation; must not be evaluated | 16384 | 8 x 2048 |

- D1 manifest: `d1-tinystories-v2-valid.manifest.json`; immutable tokenised input: `d1-tinystories-v2-valid.tokens.json`.
- D2 manifest: `d2-dolly-15k.manifest.json`; immutable tokenised input (sealed): `d2-dolly-15k.tokens.json`.
- Tokenizer: Llama-3.2 tokenizer via llama.cpp llama-tokenize 1.2.0-dev (build 13599, commit 06a0bf671); BOS included once.
- Raw downloads are cached under `build/w4a16_error_inputs/` (git-ignored) and identified by SHA-256 in each manifest; preparation script: `tests/w4a16_error_corpora.py`.
- D1 may inform attribution/hypothesis selection and must not later be described as blind confirmation data. D2 must remain sealed and unevaluated until a future candidate and evaluation protocol are frozen; the diagnostic script reads only D2's manifest hash/status, never its token input through a model.
