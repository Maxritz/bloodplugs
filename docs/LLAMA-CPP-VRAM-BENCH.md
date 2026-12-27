# llama.cpp ROCm VRAM-resident full-model inference — reference baseline

This is a **full-model llama.cpp baseline**, not a Blood kernel benchmark. Blood currently provides the W4A16 projection kernels + planner; it does not yet contain a full transformer runtime (tokenizer, attention, RoPE, KV cache, sampling).

## Provenance

| Item | Value |
|---|---|
| Binaries | `C:\Users\rr\Desktop\llamabins\rocm\llama-bench.exe` (with `ggml-hip.dll`, `amdhip64_7.dll`, etc.) |
| Build | llama.cpp `1.2.0-dev` (build `13599`, commit `06a0bf671`), built with Clang `22.1.8`, Windows x86_64 |
| Backend | ROCm/HIP — **general ROCm build, not a gfx1031-specific tuned build**; detected RX 6700 XT `gfx1031`, Wave32, 12272 MiB VRAM |
| GPU / driver | AMD Radeon RX 6700 XT, driver `32.0.21045.29003` (17-11-2026) |
| Model | `D:\Llama-3.2-1B-Instruct-Q8_0.gguf`, 1,321,083,008 bytes, SHA-256 `432f310a77f4650a88d0fd59ecdd7cebed8d684bafea53cbff0473542964f0c3` |
| Model params | 1,235,814,432 (Llama 3.2 1B Instruct, Q8_0) |
| Options | `-ngl 99` (all layers + KV on GPU), f16 K/V, default Flash Attention auto, `n_batch=2048`, `n_ubatch=512`, `-t 6`, `-r 3`, `repack=true` |
| Raw logs | [`llama-cpp-vram-prefill.json`](llama-cpp-vram-prefill.json), [`llama-cpp-vram-decode.json`](llama-cpp-vram-decode.json) |

## Prefill (prompt processing, `-p N -n 0`, 3 reps)

| Prompt tokens | Time (ms) | Throughput (tok/s) | Std (tok/s) |
|---:|---:|---:|---:|
| 128 | 21.82 | 5,878.8 | 321.3 |
| 512 | 68.61 | 7,465.7 | 184.6 |
| 2048 | 299.54 | 6,837.2 | 19.1 |
| 4096 | 685.82 | 5,972.4 | 7.7 |
| 8192 | 1,736.93 | 4,716.4 | 2.2 |

## Decode (token generation, `-p 0 -n 64 -d depth`, 3 reps)

| KV depth (context tokens) | 64-token time (ms) | Throughput (tok/s) | Std (tok/s) |
|---:|---:|---:|---:|
| 0 | 309.79 | 206.6 | 0.7 |
| 4096 | 345.97 | 185.0 | 0.6 |
| 8192 | 368.08 | 173.9 | 0.4 |

## VRAM residency

Sampled with Windows GPU performance counters during the runs (dedicated GPU memory):

| Run | llama-bench process peak | Whole-adapter peak |
|---|---:|---:|
| Prefill matrix (up to 8192) | 2,367 MiB | 2,887 MiB |
| Decode depths 0/4096/8192 | 2,144 MiB | 2,663 MiB |

The 1.3 GB Q8_0 model is loaded into VRAM (`-ngl 99`), plus KV cache and compute buffers; total process dedicated VRAM stays around 2.1–2.4 GiB out of 12 GiB.

## Caveats

- General ROCm build; not tuned for gfx1031. Numbers are a real reference, not an upper bound for a gfx1031-tuned build.
- This does **not** use Blood W4A16 kernels and is not mixed into the Blood performance-profile dataset (`profiles/gfx1031-w4a16*.json`) or planner.
- For comparison, Blood W4A16 projection validation (real layer-0 Llama-3.2-1B weights) is tracked separately by `tests/w4a16_transformer_bench.py`; that validation measures projection kernels + planner accuracy, not end-to-end sampling.
