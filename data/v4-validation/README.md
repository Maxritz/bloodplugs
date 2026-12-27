# W4A16 v4 untouched evaluation corpora

Both corpora were downloaded only for v4 final evaluation. Neither was used in
v1/v2/v3 calibration, configuration selection or later v4 calibration.

| Corpus | Source | Text file | Size | SHA-256 | Llama-3.2 tokens (BOS once) | Slice |
|---|---|---|---:|---|---:|---|
| WikiText-103 test | HF `Salesforce/wikitext` `wikitext-103-raw-v1/test-00000-of-00001.parquet` (parquet SHA-256 `5f1bea06…`, 732,610 B) | `wikitext103-test.txt` | 1,290,547 B | `4f3e427e4aff23acff917a8a51aeae21bf12832256e26914c8fc250dcef4103c` | 288,937 | first 32,768 tokens (16×2048 windows), IDs SHA-256 `ee59128a1859dc623b7908273e167315f6f12685c9c3318ba1ed7d188bcf592f` |
| Gutenberg Pride and Prejudice | Project Gutenberg `1342-0.txt`, header/footer stripped | `gutenberg-pride-prejudice.txt` | 752,485 B | `67e9d40149510250a4acf3c43fc6ef0f68d11677924e349bdda18f5456ce9c05` | 173,033 | first 32,768 tokens (16×2048 windows), IDs SHA-256 `20d747b77929ecf23c41093b0862c21a52684355a5424af1179ac6352496599a` |
| Penn Treebank validation | PTB validation split (raw text), `https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.valid.txt`, untouched in v1–v3 | `ptb-valid.txt` | 399,782 B | `c9fe6985fe0d4ccb578183407d7668fc6066c20700cb4cf87d8ff1cc34df1bf2` | 87,133 | first 32,768 tokens (16×2048 windows), IDs SHA-256 `0c827518456f60dea4772245f9ee05319a6836c79894f6e332a8cea14ea2ee1f` |

Tokenizer: Llama-3.2 via llama.cpp `llama-tokenize` 1.2.0-dev build 13599,
BOS included once. `provenance.json` records URLs, parquet/text hashes and sizes.
The raw parquet archive is not committed; the extracted raw text is.
