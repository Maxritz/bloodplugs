# WikiText-2 test split (held-out quality evaluation corpus)

- File: `test.txt` (raw WikiText-2 test split, 1,256,449 bytes)
- SHA-256: `d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0`
- Source URL: `https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt`
- Original dataset: WikiText-2 (Merity et al., 2016), https://blog.einstein.ai/the-wikitext-download/ ; test split is held out and never used for training or calibration.
- Tokenizer used by the quality harness: Llama-3.2 tokenizer via `llama.cpp` `llama-tokenize` 1.2.0-dev build 13599, BOS included once; the tokenized cache (`*.tokens.json`) is generated locally and git-ignored (reproducible from this file + tokenizer).
- Token count with BOS: 299,668; token IDs SHA-256 (little-endian int32 array): `960b76a638223a61aefa4d7fa72ea275c33e86e8c8a8c482345a3487e7830fc8`.
- Evaluation slice: first 32,768 tokens = 16 non-overlapping 2048-token windows; each window predicts positions 1..2047 = 32,752 predicted tokens (`tests/w4a16_quality_native.py`).
- External cross-check: `llama-perplexity` on this file with `-c 2048 --chunks 16` (its v1 protocol replaces each window's first token with BOS and scores only the last 1023 predictions). The harness reproduces that protocol and matches it to 0.018% on final PPL (11.4772 vs 11.4751).
