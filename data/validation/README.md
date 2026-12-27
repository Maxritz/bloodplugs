# Independent held-out validation corpora (W4A16 v3)

Neither corpus was used for calibration (WikiText-2 train slice), v1/v2
configuration selection or hyperparameter tuning (WikiText-2 test split).

| File | Source | Size | Text SHA-256 | Llama-3.2 tokens (BOS once) | Evaluation slice | Slice IDs SHA-256 |
|---|---|---:|---|---:|---|---|
| `wikitext2-valid.txt` | WikiText-2 validation raw text, `https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/valid.txt` | 1,121,681 B | `f0737ed31fc1329026e95cb8b98e19c2a182c39c240ab909dc31abf2f8af58e8` | 262,067 | first 32,768 tokens (16 × 2048 windows, 32,752 predicted tokens) | `569555f632c8b41486614e2bddba0367445febc950c6bf076f6af62152d37f05` |
| `ptb-test.txt` | Penn Treebank (PTB) test raw text, `https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.test.txt` | 449,945 B | `dd65dff31e70846b2a6030a87482edcd5d199130cdcfa1f3dccbb033728deee0` | 98,830 | first 32,768 tokens (16 × 2048 windows, 32,752 predicted tokens) | `81464a12245645faf432f22867e0d9811f0d2f5bf2f42fdc450e96f38c2fcf47` |

Tokenizer: Llama-3.2 via llama.cpp `llama-tokenize` 1.2.0-dev build 13599,
BOS included once (same tokenizer as calibration and WikiText-2 test).

Note: the PTB slice hash above is recorded in the v3 report metadata; see the
machine-readable v3 report for the authoritative full hashes.
