# W4A16 v4 domain-diverse calibration slices (training data only)

Used by `tests/w4a16_v4_calibrate.py` to build combined-kl-g32 candidates on
mixed **training** data. No evaluation corpus (WikiText-2 test/valid, PTB test,
WikiText-103 test, Gutenberg Pride and Prejudice) is used for calibration.

| File | Source | Raw text SHA-256 | Slice | Slice IDs SHA-256 |
|---|---|---|---:|---|
| `ptb-train.tokens.json` | Penn Treebank train split (raw text), `https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.train.txt` (5,101,618 B, 1,103,139 tokens) | `fcea919f6cf83f35d4d00c6cbf08040d13d4155226340912e2fef9c9c4102cbf` | first 8,192 tokens (4×2048 windows) | `56cfbe5792d5dce91a13180527da3bd02daa712789f28786850eaf24b9ccf615` |
| `gutenberg-train.tokens.json` | Project Gutenberg Moby Dick (`2701-0.txt`, SHA-256 `f12eb530…`) + Adventures of Sherlock Holmes (`1661-0.txt`, SHA-256 `b9c105a5…`), header/footer stripped and joined (1,822,285 B, 449,035 tokens) | `d7952775fd88e77767afbfc13819b6f3086cd17cda07d2c7e71152456baf6662` | first 4,096 tokens (2×2048 windows) | `6fb294a70c403a9bd13f5de957eb07fd181c32c2897b9b0b9be3f0f20f6a4470` |

WikiText-2 train slice remains `data/wikitext-2-train/calibration.llama32.tokens.json`
(first 16,384 tokens; candidates use 8,192 or 6,144 of them).

Tokenizer: Llama-3.2 via llama.cpp `llama-tokenize` 1.2.0-dev build 13599, BOS once.
