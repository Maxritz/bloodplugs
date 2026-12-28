# RDNA2 LLM Kernel Pack — Numerical Contracts and Gates

Every operator family has an independent CPU reference and isolated tests before integration. Tolerances derive from the operator's reference and accumulation type, never one arbitrary tolerance for all kernels.

## 1. Common correctness gates

- Correct results for contiguous and explicitly supported strided layouts.
- Ragged sizes and tails are bounds-safe (no out-of-bounds reads/writes, uninitialised LDS reads or allocator-padding dependence).
- Null pointers, invalid dimensions/rank, wrong alignment, unsupported layouts/dtypes/formats and insufficient buffers return explicit errors before launch.
- Determinism documented/tested where required; repeat runs bitwise deterministic when no nondeterministic reduction/atomics are used.
- Output finite for finite supported inputs unless the mathematical reference legitimately overflows.
- No hidden global synchronisation, atomics or GDS/GWS spin barriers.
- Operation order and rounding documented per op (e.g., where FP16 rounding occurs in SwiGLU/residual/norm).

## 2. Matrix numerical gates

- **INT4/INT8/INT16 integer paths:** bit-exact against integer reference (`v_dot8_i32_i4`, `v_dot4_i32_i8`, `v_dot2_i32_i16` exact integer accumulation). Production INT4 c8 output must remain bit-identical to the protected baseline on its validated shapes.
- **FP16 dot2:** compare against FP64 reference using the documented FP16 operand semantics and FP32 accumulation tolerance; include ragged M/N/K and K-stage tails.
- **W4A16 G32:** compare against canonical `rn_f16(scale * (u - z))` dequantised reference (FP32/FP64 accumulation reference); check every quant mode, nibble packing order, metadata layout, K-group boundary and ragged dimension; preserve exact pair-interleaved contract.
- **GGUF formats:** compare device output against independent CPU unpack/dequant reference for each format (block size, scale/min, signedness, subgroup order, tail).
- **BF16:** conversion/rounding semantics documented and compared against CPU reference; no bit-reinterpretation shortcuts.
- **Determinism:** repeat kernel/config runs bitwise identical where reduction order is fixed.

## 3. Attention/normalisation/elementwise/rope gates

- Attention: compare outputs and, where practical, online-softmax statistics (running max/normalizer) to high-precision reference; test lengths 1/small/medium/long, causal/non-causal, GQA/MQA head ratios, batch/variable lengths, page boundaries/partial final pages, masks/sliding window, null/masked rows, long-context stability.
- RoPE: known-vector CPU reference for NORM and NeoX pair layouts, partial rotary dimensions, explicit non-contiguous positions, long positions, all scaling modes; no hidden `position = token index` assumption.
- Norms: deterministic reduction; small/non-power-of-two/large hidden sizes (4K/8K/16K/32K) and multiple rows; explicit epsilon/dtype/weight convention (including Gemma `1 + weight` flag separately).
- SwiGLU/elementwise: exact operation order and FP16 rounding point; strided/cast/broadcast variants checked against CPU reference.
- Sampling: deterministic replay, tie-breaking, all-masked rows, equal logits, NaN/Inf policy, vocab sizes not divisible by block size; explicit counter RNG state (no hidden global RNG).

## 4. Performance gates

- HIP-event timing on caller stream, separating **kernel-only** and **end-to-end operator** latency and launch overhead.
- Warm-up then report median plus p10/p90 or min/max and raw samples; never only the best sample.
- Record GPU clocks/temperature where available, memory state, shape/strides/dtype/format, runtime/compiler versions, architecture and feature flags.
- Compare against same-run baseline (existing BloodPlugs kernel and/or rocBLAS where applicable). Publish per-shape profiles and known regressions; no universal speedup promise.
- Preserve the existing INT4 c8 regression suite; extraction must not degrade production c8 correctness or performance.

## 5. Phase 0 status

No operator kernels beyond the float32 smoke vector-add exist yet; all operator entry points return `RDNA2_ERR_UNSUPPORTED`. The Phase 0 capability registry marks every format `implemented=0` and every kernel record `PLANNED, compiled=0, reachable=0`. Future operators must pass the gates above before status changes.
