# WikiText-2 train split calibration slice

- Source: WikiText-2 **train** split raw text (not the held-out test split), from
  `https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt`.
- Full train text: 10,797,148 bytes, SHA-256 `9e9fa1ad55b1c2c95b08e37dd8e653f638fac2c6de904b79e813611eefbc985f`.
- Tokenizer: Llama-3.2 via llama.cpp `llama-tokenize` 1.2.0-dev build 13599, BOS included once;
  full train tokenization = 2,470,962 tokens (IDs SHA-256 `953b3191445fa64d92592cce369249482260800116c4d89afe1b9ea850104a16`).
- **Calibration slice:** first 16,384 tokens of the BOS-tokenized train split = 8 × 2048-token
  windows, stored as `calibration.llama32.tokens.json` (IDs SHA-256
  `9b6da6c4ee09af5be7066aa1b92f916b6aaca0e7204c6d367e7580f5292b875a`).
- Used only to fit quantisation scales/zero points/clipping factors and calibration activation
  second moments (`h_j`) for W4A16 Quality Optimisation v1. It is disjoint from
  `data/wikitext-2/test.txt`, which is used exclusively for held-out evaluation/PPL/KL.
- The full train text is not committed; only the deterministic token slice needed to reproduce
  calibration is stored here.
