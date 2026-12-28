# RDNA2 LLM Kernel Pack — Format Support Plan

Formats are explicit public IDs (`include/rdna2_llm/formats.h`). **Phase 0 implements no format loader**: every `rdna2_format_info` reports `implemented=0, validated=0`; the catalogue records the planned tiers and order of work. A format is registered as supported only after its specification, CPU unpack/dequant reference, device tile loader, numerical tests (random/edge/zero/max/tail cases), determinism check and performance measurement pass.

## 1. Tiers

| Tier | Formats | Priority / phase | Planned optimal device path |
|---|---|---|---|
| A — first useful GGUF + canonical W4A16 | F16, F32, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, W4A16 G32 | Phase 1 (F16/F32, W4A16 G32), Phase 5 (Q8_0, Q4/Q5) | Decode blocks directly into VGPR/LDS fragments consumed by existing dot2/dot4 paths; never materialise a full dequantised weight matrix in global memory for the hot path |
| B — K-quants | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K | Phase 5 | Block spec + CPU reference first; device-side sub-block unpack/dequant into fragments; tie to matrix primitive layer |
| C — later special formats | IQ family, ternary, FP8 (reserved IDs) | Not first release; requires demand + tested RDNA2 implementation | Reserved identifiers only in Phase 0; no claims |

## 2. Format implementation rule (per format)

1. Write a format specification document and CPU unpack/dequant reference independent of device code; verify block size, scale/min packing, signedness, subgroup order, alignment and tail rules against the authoritative implementation.
2. Add a device-side tile/block loader that decodes directly into VGPR/LDS fragments consumed by GEMM/GEMV kernels.
3. Do not materialise full dequantised tensors to global memory as the normal inference path; a generic dequant-to-FP16 compatibility kernel may exist only as a debugging/fallback path with explicit cost.
4. Test device output against CPU reference for random, edge, zero, maximum and tail cases, plus determinism.
5. Register the format in capability/registry metadata only after all tests and a performance profile exist.

## 3. Preserved W4A16 G32 contract (Tier A, exact)

The initial portable weight-only path preserves the frozen BloodPlugs W4A16 G32 semantics exactly, per the plan and `docs/W4A16-SPEC.md`:

- Pair-interleaved packed nibble layout; per-group G=32 scales/zero points along K; unsigned, symmetric and signed two's-complement modes where validated; both metadata layouts (transposed `[K/32,N]` and row-major `[N,K/32]`) where supported.
- Fused unpack/dequantisation in the load path; FP16 activation operands with FP32 accumulation via `v_dot2_f32_f16`; GEMM and small-M GEMV paths.
- Do not silently widen group size, change rounding, reorder nibbles, add a scale dtype or change packing to simplify the API. Any format change needs a new format identifier and its own reference tests.
- The AWQ-specific kernel module is excluded from the default pack; the W4A16 v5 quantisation experiments are not defaults; no quantisation-quality tuning is part of the pack.

## 4. BF16 note

RDNA2 `gfx1031` does not provide the same native BF16 dot instruction path as FP16/INT dot families used here; a BF16 input path must state its conversion/rounding semantics explicitly (e.g., convert to FP32/FP16 operands and accumulate as documented) and be validated against a CPU reference before being marked implemented. No silent reinterpretation of BF16 bits as FP16 is allowed.

## 5. Current Phase 0 status

- Public enum IDs and `rdna2_query_format` skeleton exist; all `implemented=0`.
- Planned format mask from the Phase 0 registry: F16, F32, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, W4A16_G32, Q2_K..Q6_K; Tier C IDs reserved.
- No format loaders or device dequant kernels are compiled into the pack yet; the Phase 0 smoke test uses only a float32 vector-add kernel.
