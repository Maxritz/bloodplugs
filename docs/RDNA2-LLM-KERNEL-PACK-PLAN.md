# RDNA2 LLM Kernel Pack
## Implementation blueprint for OpenCode

**Project objective:** Build a reusable, engine-independent library of ROCm/HIP kernels for AMD RDNA2 (`gfx1031` first), so an LLM engine can call a stable C ABI and use the GPU kernels without taking a dependency on the Blood language runtime, the BloodPlugs inference wrapper, or a particular model runtime.

**Core design:** a software cooperative matrix engine built from RDNA2 wave32 execution, VALU dot instructions, VGPR fragments, LDS staging, vector loads and host-side dispatch. WMMA is the programming-model reference. This is software emulation using RDNA2 instructions, not a claim that RDNA2 has hardware WMMA/MFMA units.

**Primary target:** RX 6700 XT / Navi 22 / `gfx1031`. Other RDNA2 targets may be added after separate compilation, correctness and performance validation. Do not silently claim that a `gfx1031` result proves every RDNA2 ASIC.

---

# 1. What we are building

Deliver a drop-in **RDNA2 LLM kernel library**, not a new inference engine.

An engine should be able to:

1. Include one public C header.
2. Link or load one ROCm/HIP library.
3. Pass its existing GPU-resident tensor pointers, dimensions, strides, data formats and HIP stream.
4. Query which kernels and formats are supported on the active GPU.
5. Call GEMM/GEMV, attention, normalisation, RoPE, KV-cache, activation, sampling and MoE operations.
6. Keep ownership of allocation, model loading, tokenisation, scheduling, sampling policy and KV-cache policy unless it explicitly opts into our helpers.

The library must not require the caller to use Blood, llama.cpp, ggml, PyTorch, a particular GGUF loader, or our own allocator.

## Deliverables

- HIP kernel sources, divided by operator family.
- A versioned C ABI and public headers.
- A shared library (`.dll` on supported Windows builds, `.so` on Linux) and optional static library.
- Architecture-specific code objects / build outputs for `gfx1031`.
- CPU reference implementations and correctness tests.
- GPU benchmark suite and machine-readable profiles.
- Kernel capability registry and shape-aware dispatcher.
- Minimal integration examples for a generic engine and a ggml-style engine.
- Packaging/install rules, CMake package, versioning and documentation.

The source tree must build without the Blood compiler. BloodPlugs remains a reference implementation and regression baseline while the portable library is developed.

---

# 2. Existing code to reuse

Do not rewrite working kernels from scratch. First extract/refactor them behind the new ABI, with their current numerical semantics preserved.

| Existing source | Reuse | Status in the new pack |
|---|---|---|
| `kernels/gemm.hip` | FP16, INT8, INT16 and INT4 GEMM bodies; existing GEMV bodies; INT4 c8 implementation | First matrix backend candidates. Preserve current production INT4 c8 code and benchmark contract. |
| `kernels/i4_variants.hip` | Alternative INT4 tile/layout experiments | Experimental candidates only until retested through the new harness. |
| `kernels/w4a16.hip` | W4A16 G32 GEMM and GEMV, fused nibble unpack/dequant and FP16 dot2 | Reuse as the initial weight-only INT4 path. Preserve pair-interleaved format and rounding semantics. |
| `kernels/w4a16_smallm.hip` | M=16 and M=32 small-M W4A16 GEMM candidates | Optional candidates; revalidate before enabling. |
| `kernels/w4a16_chunk.hip` | Chunked W4A16 GEMV, especially M=8 | Experimental candidate; keep separate until standalone parity and benchmarks pass. |
| `kernels/w4a16_awq.hip` | AWQ-specific fused activation scaling | Excluded from default pack. Keep behind an experimental feature flag only. v5 did not justify model-quality promotion. |
| `kernels/w4a16_eval_ops.hip` | RMSNorm, RoPE, SiLU multiply, residual add, embedding gather, V transpose, causal softmax and diagnostic helpers | Extract reusable operators selectively. This file is an evaluator, not a production attention implementation. Rewrite contracts and add tests before shipping. |
| `src/registry.blood` | Capability registry structure, alignment/shape/status concepts | Port the data model and rules to C/C++; do not make the portable library depend on Blood. |
| `src/profile_store.blood`, `src/profiles.blood`, `src/planner.blood` | Performance profile and shape-aware planning ideas | Port after ABI and kernel IDs stabilise. Use measured exact-shape profiles, no guessed extrapolation. |
| `src/hip_bridge.c`, `src/lib.blood` | Existing device-resident C ABI behaviour and error handling | Use as reference only. Build a new standalone HIP library with caller-supplied streams and pointers. |

## W4A16 reuse boundary

Reuse the **kernel technique and stable G32 format**, not the W4A16 v5 quantisation experiment as a model-quality recommendation.

Retain these semantics exactly:

- Pair-interleaved packed nibble layout documented in `docs/W4A16-SPEC.md`.
- G=32 scale/zero-point groups for the initial portable path.
- Existing unsigned, symmetric and signed two's-complement modes where their validated paths apply.
- Fused unpack/dequantisation in the load path. Never materialise the entire dequantised model weight matrix in global memory.
- FP16 activation operands with FP32 accumulation using the RDNA2 FP16 dot2 path.
- Both GEMM and small-M GEMV execution paths.
- Existing row-major and transposed metadata layout contracts where supported.

Do **not** silently widen group-size support, alter rounding, change nibble order, add a new scale dtype, or change packing to make the portable API easier. A format change needs a new format identifier and its own reference tests.

The `w4a16_chunk.hip` and `w4a16_smallm.hip` candidates are useful for decode and small-token batches, but remain experimental until the new library independently verifies them.

The AWQ runtime module and v5 E2 quantiser are not defaults. W4A16 is a reusable matrix operator; it is not a claim that the frozen quantised model passes cross-domain quality gates.

---

# 3. Kernel inventory: the complete decoder-LLM set

The list below is the target operator catalogue. Implement it in priority order. Do not attempt every item in one giant coding task.

Priority definitions:

- **P0:** necessary for a usable general decoder-LLM backend.
- **P1:** needed for efficient modern model families and long-context operation.
- **P2:** optional architecture or specialised optimisation.

## 3.1 Matrix and linear algebra kernels

| Kernel family | Required variants | Main use | Priority |
|---|---|---|---|
| Dense GEMM | FP16 × FP16 -> FP32/FP16; FP32 fallback/reference; BF16 input path | Prefill QKV, attention output, MLP, LM head | P0 |
| Dense GEMV / batched GEMV | FP16, BF16-compatible, INT8, INT16, INT4 | Single-token and small-batch decode | P0 |
| Software cooperative matrix tiles | Wave32 fragment layout, tile load/store, dot2/dot4/dot8 primitives, LDS staging and swizzles | Common execution substrate for the matrix family | P0 |
| INT4 GEMM | Existing production c8 plus safe shape fallbacks | Integer activation/weight paths and quantised models | P0 |
| INT8 GEMM/GEMV | Existing `sdot4` path and quant scale handling | Q8 and integer activation paths | P0 |
| INT16 GEMM/GEMV | Existing `sdot2` path | Higher precision integer path and fallback | P1 |
| W4A16 GEMM | Existing G32 kernel, symmetric/asymmetric modes | Weight-only 4-bit LLM weights | P0 |
| W4A16 GEMV | Existing decode path; M=1/2/4/8 where validated | Weight-only 4-bit decode | P0 |
| W4A16 chunked GEMV | chunk256/512/1024/2048 variants | Small-M decode and large K | P1 |
| W4A16 small-M GEMM | 16x64 and 32x64 candidates | M=16/32 prefill/decode crossover | P1 |
| Grouped/batched GEMM | Multiple matrices with per-problem dimensions/offsets | MoE expert batches and batched projections | P1 |
| Split-K GEMM/reduction | Split K into independent partials, deterministic final reduction | Small M, large K, low occupancy | P1 |
| Fused linear epilogues | Bias, residual add, optional activation, output cast | Reduce extra launches and memory passes | P1 |
| Strided/batched projection | QKV or grouped projections with explicit strides | Engine-specific fused projection layouts | P1 |

### Quantised weight-format coverage

The public API must identify the storage format explicitly. Never guess a format from a byte count or a model name.

Implement in tiers:

**Tier A, first useful GGUF coverage:**
- F16 and F32 source weights.
- BF16 source weights, with explicit conversion semantics.
- Q8_0.
- Q4_0 and Q4_1.
- Q5_0 and Q5_1.
- BloodPlugs canonical W4A16 G32.

**Tier B, K-quant coverage:**
- Q2_K.
- Q3_K.
- Q4_K.
- Q5_K.
- Q6_K.

**Tier C, later plugin formats:**
- IQ family and other specialised block formats.
- Ternary and model-specific packed formats.
- FP8 only if a tested RDNA2 implementation and clear demand exist.

Implementation rule for each format:

1. Write a format specification and CPU unpack/dequant reference first.
2. Verify block size, scale/min packing, signedness, subgroup order, alignment and tail rules against the format's authoritative implementation.
3. Add a device-side tile loader that decodes directly into VGPR/LDS fragments consumed by a GEMM/GEMV kernel.
4. Avoid full-tensor dequantisation to global memory as the normal inference path.
5. Compare device output against the CPU reference for random, edge, zero, maximum and tail cases.
6. Register it as supported only after numerical and performance tests pass.

A generic dequant-to-FP16 conversion kernel is useful as a compatibility fallback and debugging tool. It is not the preferred hot path because it writes and rereads a full intermediate tensor.

## 3.2 Normalisation and residual kernels

| Kernel | Required behaviour | Priority |
|---|---|---|
| RMSNorm | Per-row sum of squares, epsilon, weight vector, FP16/BF16 input and output variants | P0 |
| Fused residual + RMSNorm | Add residual then normalise; preserve model-specific rounding order | P0 |
| LayerNorm | Mean, variance, epsilon, scale and bias | P1 |
| Gemma-style RMSNorm | Explicit scale convention, including any `1 + weight` model convention in a separate flag/path | P1 |
| Residual add | FP16, BF16, FP32; optional scaling | P0 |
| Bias add / scale / cast | Strided elementwise kernels | P0 |
| Fused residual + bias + norm | Only where the exact model operator order is known | P1 |

Implementation:

- Start from `eval_rmsnorm_kernel` and `eval_residual_add_kernel` in `kernels/w4a16_eval_ops.hip`.
- Replace evaluator-only names with documented generic names.
- Support explicit row stride, hidden size, number of rows, dtype and epsilon.
- Use a deterministic reduction. Select one-wave or multi-wave reduction from hidden size and benchmark it.
- Avoid assuming all norm weights are FP32; make input dtype explicit.
- Add reference tests for small hidden sizes, non-power-of-two sizes, 4K/8K/16K/32K hidden sizes and multiple rows.
- Add fused variants only after standalone operators are correct.

## 3.3 RoPE and positional kernels

| Kernel | Required behaviour | Priority |
|---|---|---|
| RoPE interleaved/NORM | Adjacent pair rotation | P0 |
| RoPE NeoX | Split-half rotation | P0 |
| Partial RoPE | Rotate only the configured rotary dimensions | P0 |
| RoPE with explicit position IDs | Non-contiguous positions and cache offsets | P0 |
| Linear/NTK-scaled RoPE | Explicit scaling parameters | P1 |
| Llama 3 frequency scaling | Separate, parameterised implementation | P1 |
| YaRN | Explicit parameters and reference vectors | P1 |
| ALiBi bias | Add per-head positional bias to attention scores or fuse into attention | P1 |

Implementation:

- Extract the existing `eval_rope_pack_qk_kernel` only as a starting reference. Its current evaluator layout and assumptions are not a generic contract.
- One public operator must state pair ordering, rotary dimension, base/theta, position IDs, scaling mode, scaling factors, tensor layout and dtype.
- Provide both standalone Q and K RoPE and a fused QKV split-plus-RoPE option.
- Test known vectors against a CPU reference for both NORM and NeoX layouts, odd/partial rotary sizes where allowed, long positions and every scaling mode.
- Do not silently assume `position = token index`; the engine supplies positions.

## 3.4 Attention kernels

This is a core missing family. A materialised `T x T` score matrix plus softmax is only a reference/evaluator path, not the production implementation.

| Kernel | Required behaviour | Priority |
|---|---|---|
| Flash-style prefill attention | Tiled QK, online stable softmax, weighted V accumulation; no full score/probability matrix | P0 |
| Causal attention | Correct causal mask and optional attention mask | P0 |
| GQA attention | Multiple query heads share each KV head | P0 |
| MQA attention | One KV head shared by query heads | P0 |
| Decode attention | One or small number of query tokens against cached K/V | P0 |
| Paged decode attention | Block table/page-indexed KV cache | P1 |
| Sliding-window attention | Causal local window and optional global/sink tokens | P1 |
| Split-KV decode | Independent context partitions plus stable merge of partial softmax outputs | P1 |
| ALiBi/attention bias | Bias integrated into score calculation | P1 |
| Quantised-KV attention | FP16 or INT8 KV cache, with per-page/per-head scales | P1 |
| Variable-length/batched attention | Sequence lengths and offsets per batch element | P1 |

Implementation strategy:

1. Implement a simple direct decode attention reference first.
2. Implement prefill attention with online softmax over K/V tiles. Maintain per-query-row running max, normaliser and output accumulator so the full score matrix is never stored.
3. Add GQA/MQA head mapping explicitly. Do not assume `num_q_heads == num_kv_heads`.
4. Add page-table indirection only after contiguous KV attention is correct.
5. Add split-KV only for shapes where profiling demonstrates a benefit; merge partials using stable log-sum-exp semantics.
6. Keep causal, sliding-window and additive-mask semantics explicit in descriptors.
7. No cross-workgroup spin barriers, no GDS/GWS dependency and no global atomics for synchronisation.

Tests must include different query/KV head counts, sequence lengths 1, small, medium and long, causal and non-causal modes, odd batch lengths, page boundaries, and numerical comparisons against a CPU or trusted library reference.

## 3.5 KV-cache operators

| Kernel | Required behaviour | Priority |
|---|---|---|
| KV append/update | Write new K/V rows at supplied positions | P0 |
| KV scatter to pages | Write tokens into paged cache according to block table | P1 |
| KV gather/reorder | Gather selected pages or reorder cache during beam search | P1 |
| KV copy/compaction | Move cache blocks safely when allocator changes mappings | P1 |
| KV quantise/dequantise | INT8 cache with documented scale granularity | P1 |
| KV layout conversion | Head-major, sequence-major and page-major conversions | P1 |
| Prefix cache hash/metadata | Host-side metadata, not a GPU shader requirement | P2 |

The engine owns page allocation and eviction. Our library receives a page table and device pointers. Do not build a hidden KV allocator into the kernel pack.

## 3.6 Activation and elementwise kernels

| Kernel | Required behaviour | Priority |
|---|---|---|
| SiLU | `x / (1 + exp(-x))` | P0 |
| SwiGLU | `SiLU(gate) * up` | P0 |
| GELU | Exact or tanh-approximation selected by explicit enum | P1 |
| GeGLU | `GELU(gate) * up` | P1 |
| ReLU / squared ReLU | Explicit variants for model compatibility | P2 |
| Multiply/add/scale | Vector and broadcast variants | P0 |
| Clamp / softcap | Explicit bounds or softcap formula | P1 |
| Cast and transpose | Common dtype/layout conversions | P0 |
| Contiguous copy | Strided copy, zero fill, concatenate/split helpers | P0 |

Implementation:

- Reuse the arithmetic from `eval_silu_mul_kernel`, but give it generic strides, dtypes and sizes.
- Preserve exact model operation order. For example, do not change where the FP16 rounding occurs in SwiGLU.
- Add fused activation output variants after the plain elementwise operators pass tests.

## 3.7 Embedding and output-head kernels

| Kernel | Required behaviour | Priority |
|---|---|---|
| Token embedding gather | Gather rows by token IDs | P0 |
| Position embedding gather | Gather learned position rows when required | P1 |
| Embedding add | Token + position/type embedding | P1 |
| LM head | Reuse GEMM/GEMV with tied or untied embedding weights | P0 |
| Logit bias / softcap | Apply per-vocabulary transformations | P1 |
| Vocabulary masking | Apply allow/block mask when supplied by engine | P1 |

The existing `eval_embed_gather_kernel` is a starting point. It must become a bounds-checked, stride-aware operator. The final vocabulary projection should use the general matrix API rather than a separate hard-coded LM-head implementation.

## 3.8 Softmax and token sampling kernels

| Kernel | Required behaviour | Priority |
|---|---|---|
| Row-wise softmax | Stable max-subtracted softmax | P0 |
| Greedy/argmax | Return token ID and value | P0 |
| Top-K | Return sorted or explicitly unordered candidates | P0 |
| Top-P/nucleus | Exact threshold semantics after sorting or equivalent validated selection | P0 |
| Temperature | Apply temperature before softmax | P0 |
| Repetition penalty | History-based, engine supplies token history | P0 |
| Frequency/presence penalty | History count input | P1 |
| Min-P | Threshold relative to maximum probability/logit, explicitly defined | P1 |
| Typical sampling | Entropy-based candidate selection | P2 |
| Random categorical sample | Deterministic seed/counter interface, no hidden global RNG state | P0 |
| Speculative acceptance helper | Acceptance/rejection calculations with explicit probabilities and RNG state | P2 |

Implementation:

- Separate logits transforms, candidate selection and random draw so engines can reuse pieces.
- Use a documented counter-based RNG interface (seed plus counter/sequence) to make tests reproducible.
- Define stable tie-breaking for top-K and greedy.
- Test all-masked rows, equal logits, NaNs/Infs policy, vocab sizes not divisible by block size, and deterministic replay.
- The engine owns grammar constraints and complex token policy. The library may accept a mask or bias vector but does not implement a grammar engine.

## 3.9 Mixture-of-Experts kernels

| Kernel | Required behaviour | Priority |
|---|---|---|
| Router projection | Use generic GEMM/GEMV | P0 for MoE models |
| Router softmax and top-k | Top-1/2/4/8 expert selection | P1 |
| Expert token count/offset | Count tokens per expert and build offsets | P1 |
| Token permutation/pack | Group tokens by selected expert | P1 |
| Grouped expert GEMM | Run many expert projections using grouped/batched matrix kernels | P1 |
| SwiGLU expert FFN | Gate/up activation and down projection | P1 |
| Unpermute and combine | Restore token order and weighted sum experts | P1 |
| Capacity/overflow handling | Explicit policy from engine/model config | P2 |

Do not implement MoE by launching a separate tiny GEMM per token per expert if grouped GEMM can batch the work. The router and permutation stages must be independently testable. Multi-GPU expert communication is outside this library's scope; this pack handles one GPU's local expert computation.

## 3.10 Optional non-standard architecture families

These are separate modules and must not delay the decoder-transformer P0 set.

| Family | Kernel types | Priority |
|---|---|---|
| Multi-head Latent Attention (MLA) | Latent KV append/cache, latent attention, absorbed/up-projection paths | P2 |
| Mamba/SSM | Causal depthwise conv1d, selective scan/state update, state gather/scatter | P2 |
| Hybrid transformer/SSM | Reuse attention plus SSM modules | P2 |
| Vision-language front-end | Patchify/vision projection and basic image tensor transforms | P2 |
| Audio front-end | Common feature transforms and projection helpers | P2 |

For any new architecture family, first write its operator equations and tensor layouts. Do not infer a kernel contract from a model name.

---

# 4. Software matrix unit design

This is the core differentiator and must be treated as an explicit reusable subsystem.

## 4.1 Internal execution model

Create a small internal matrix primitive layer for `gfx1031`:

- Wave size is fixed and validated as wave32 for the supported kernel family.
- Fragments have a documented mapping from `(row, column, k)` to lane and VGPR slots.
- Dot primitives wrap the actual RDNA2 builtins used by the current code: FP16 dot2, INT16 dot2, INT8 dot4 and INT4 dot8.
- LDS tile staging uses conflict-aware padded strides and explicit barriers.
- Double buffering and software pipelining are optional variants selected by measured profiles.
- Global load vector width, LDS layout, register tile and waves per block are explicit kernel parameters or compile-time variants.
- Reductions use wave operations/shuffles or LDS only where required and validated.

Do not create a pretend generic `wmma()` API that hides all layout details and prevents RDNA2-specific tuning. Create reusable low-level fragment/load/store primitives and multiple specialised kernels above them.

## 4.2 Required matrix execution modes

1. **GEMV mode:** decode for M=1 or very small M, reuse each weight row across a small batch of tokens.
2. **Small-M tiled mode:** M=2/4/8/16/32 where measured kernels justify it.
3. **GEMM mode:** prefill and larger token batches.
4. **Split-K mode:** optional for low-M, large-K cases that cannot occupy enough CUs.
5. **Grouped GEMM mode:** MoE expert groups and multiple independent projections.

The dispatcher must select from measured shape profiles, not a fixed assumption that one tile wins for every shape.

## 4.3 Explicit anti-goals

- Do not use GDS/GWS as a global workgroup barrier.
- Do not spin-wait across workgroups.
- Do not assume cross-WGP LDS sharing.
- Do not introduce CUDA WMMA fragments or CUDA-style architecture assumptions.
- Do not materialise full dequantised W4 weights in global memory in the hot path.
- Do not modify the protected existing production INT4 c8 kernel while extracting other code.

---

# 5. Public API: engine-agnostic contract

Create a stable C ABI. C++ wrappers may be supplied, but the C ABI is authoritative.

## 5.1 API design rules

- Caller owns GPU allocations and their lifetime.
- Caller supplies device pointers and a HIP stream.
- Operations are asynchronous by default. No hidden device-wide synchronisation.
- No hidden host copies or internal tensor allocations in operator calls.
- Every tensor descriptor includes dtype, rank, dimensions and byte strides.
- Every quantised tensor descriptor includes a format enum and any scale/zero metadata descriptors.
- Return explicit error codes for unsupported device, dtype, shape, layout, alignment or feature.
- Expose `get_version`, `query_device`, `query_capabilities`, `query_kernel_registry`, `get_last_error` and optional event timing helpers.
- ABI structs include `struct_size` and `abi_version` for forward compatibility.
- Do not expose internal HIP kernel IDs as permanent public API. Public operator IDs and registry records can evolve with versioning.

## 5.2 Suggested public descriptors

```c
typedef enum rdna_dtype {
    RDNA_F32, RDNA_F16, RDNA_BF16,
    RDNA_I8, RDNA_I16, RDNA_I32, RDNA_U8
} rdna_dtype;

typedef struct rdna_tensor {
    void *data;                 /* device pointer */
    rdna_dtype dtype;
    uint32_t rank;
    uint64_t dim[4];
    uint64_t stride_bytes[4];
} rdna_tensor;

typedef struct rdna_quant_tensor {
    const void *data;           /* packed device weights */
    uint32_t format;            /* explicit format enum */
    uint32_t block_size;
    const void *scales;
    const void *zeros;
    uint32_t metadata_layout;
    uint32_t flags;
    uint64_t data_bytes;
    uint64_t scale_bytes;
    uint64_t zero_bytes;
} rdna_quant_tensor;

typedef struct rdna_matmul_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t m, n, k;
    uint64_t stride_a_bytes, stride_b_bytes, stride_c_bytes;
    float alpha;
    float beta;
    uint32_t activation;        /* NONE, SILU, GELU, RELU, etc. */
    uint32_t epilogue_flags;
} rdna_matmul_desc;

int32_t rdna_matmul(const rdna_tensor *a,
                    const rdna_quant_tensor *b,
                    rdna_tensor *c,
                    const rdna_matmul_desc *desc,
                    void *hip_stream);
```

This is a sketch, not permission to freeze an incomplete ABI. Finalise descriptors in Phase 0 and add compile-time layout/size assertions. Use const-correct pointers and 64-bit byte strides.

## 5.3 Required public entry points

At minimum:

```c
rdna_status rdna_get_version(...);
rdna_status rdna_query_device(...);
rdna_status rdna_query_capabilities(...);
rdna_status rdna_matmul(...);
rdna_status rdna_matvec_batch(...);
rdna_status rdna_rmsnorm(...);
rdna_status rdna_layernorm(...);
rdna_status rdna_rope(...);
rdna_status rdna_attention_prefill(...);
rdna_status rdna_attention_decode(...);
rdna_status rdna_kv_append(...);
rdna_status rdna_swiglu(...);
rdna_status rdna_embedding_gather(...);
rdna_status rdna_sample(...);
rdna_status rdna_moe_dispatch(...);
rdna_status rdna_moe_combine(...);
rdna_status rdna_get_kernel_registry(...);
rdna_status rdna_get_last_error(...);
```

Not every function needs to exist in the first milestone. The header should define a versioned path for the full catalogue, with unsupported functions returning `RDNA_ERR_UNSUPPORTED` until implemented. Do not provide success stubs.

---

# 6. Proposed repository layout

Keep the new portable library isolated from the existing Blood plugin.

```text
rdna2-llm-kernels/
  CMakeLists.txt
  README.md
  LICENSE
  include/
    rdna2_llm/rdna2_llm.h
    rdna2_llm/types.h
    rdna2_llm/formats.h
    rdna2_llm/registry.h
  src/
    runtime/
      hip_context.cpp
      device_query.hip
      error.cpp
    matrix/
      matrix_primitives_gfx1031.hip
      gemm_f16.hip
      gemv_f16.hip
      gemm_i8.hip
      gemv_i8.hip
      gemm_i16.hip
      gemv_i16.hip
      gemm_i4_c8.hip
      gemv_i4.hip
      w4a16_gemm.hip
      w4a16_gemv.hip
      w4a16_smallm.hip
      w4a16_chunked.hip
      gguf_q4.hip
      gguf_q5.hip
      gguf_q8.hip
      gguf_kquant.hip
      grouped_gemm.hip
      split_k.hip
    ops/
      rmsnorm.hip
      layernorm.hip
      residual.hip
      rope.hip
      activations.hip
      embedding.hip
      softmax.hip
      transpose_copy.hip
    attention/
      attention_decode.hip
      flash_prefill.hip
      attention_gqa.hip
      attention_paged.hip
      attention_splitkv.hip
      kv_cache.hip
    sampling/
      logits_transform.hip
      argmax_topk.hip
      topp.hip
      categorical.hip
    moe/
      router_topk.hip
      token_pack.hip
      expert_grouped_gemm.hip
      token_unpack_combine.hip
    optional/
      mla/
      ssm/
      vision/
      audio/
    host/
      dispatch.cpp
      registry.cpp
      profile_db.cpp
      packers.cpp
    reference/
      cpu_reference.cpp
      gguf_reference.cpp
  tests/
    test_abi.cpp
    test_matmul.py
    test_w4a16.py
    test_norm.py
    test_rope.py
    test_attention.py
    test_kv_cache.py
    test_sampling.py
    test_moe.py
    test_format_loaders.py
    test_determinism.py
    test_error_paths.py
  benchmarks/
    bench_gemm.py
    bench_gemv.py
    bench_attention.py
    bench_decode.py
    bench_prefill.py
    bench_moe.py
  profiles/
    gfx1031/
  adapters/
    generic_c/
    ggml/
  docs/
    API.md
    KERNEL_CATALOGUE.md
    FORMAT_SUPPORT.md
    BUILD.md
    NUMERICS.md
    PERFORMANCE.md
```

OpenCode may adjust filenames, but it must preserve the family boundaries and public/private separation.

---

# 7. Build and packaging requirements

## 7.1 Build target

- HIP C++ sources compiled for `gfx1031` first.
- CMake project with an explicit architecture variable, defaulting to `gfx1031` for this branch.
- No include or link dependency on Blood.
- No PyTorch dependency in the library.
- Tests may use Python/NumPy for CPU references.
- Produce a shared library and public header. Optionally produce static library and standalone code object bundles.
- Record compiler version, ROCm/HIP version, target ID, compile flags and git commit in build metadata.

## 7.2 Windows and Linux

The portable interface must not expose Windows-only types. Build and validate each supported OS separately. A passing Windows build does not establish Linux packaging, and vice versa.

## 7.3 Caller integration

The caller should be able to:

1. Link `rdna2_llm_kernels`.
2. Query the device and capability registry.
3. Pass its already-allocated GPU buffers and stream.
4. Call a kernel.
5. Continue enqueueing work on the same stream.

Provide a minimal example that calls one GEMM, RMSNorm, RoPE, attention and sampling function. Also provide a ggml-style adapter as an example, not as a dependency of the core library.

---

# 8. Dispatch, capability registry and performance profiles

Port the current registry/profile/planner concepts into the standalone library after the public ABI is stable.

Every kernel record should describe:

- Stable public kernel ID and name.
- Supported architecture IDs.
- Operator and arithmetic type.
- Supported input/weight formats.
- Layout and stride requirements.
- Shape range and alignment requirements.
- Tile dimensions, workgroup size and wave count.
- VGPR, LDS, spill and occupancy measurements where collected.
- Numerical status: reference-only, experimental, validated, production.
- Whether the kernel is compiled into the package and reachable by dispatch.
- Feature flags and known limitations.

Performance profile keys must include at least:

`architecture + driver/runtime/compiler + kernel_id + dtype/quant_format + M/N/K or attention shape + layout + batch/head dimensions + relevant flags`.

Rules:

- Exact measured profiles outrank heuristics.
- Do not extrapolate an exact latency from a nearby shape.
- The planner may return an unmeasured candidate but must mark predicted latency unavailable.
- Experimental kernels require explicit opt-in.
- Unsupported layout/shape returns a clear error or falls back to a documented supported kernel.
- No silent data transposes or hidden allocations in the dispatcher.

---

# 9. Correctness and performance gates

Each operator must have a CPU reference and isolated tests before integration.

## 9.1 Common correctness gates

- Correct results for contiguous and explicitly supported strided layouts.
- Ragged sizes and tails are bounds-safe.
- Null pointers, invalid dimensions, wrong alignment, unsupported layouts and insufficient buffers return errors before launch.
- No out-of-bounds reads/writes, uninitialised LDS reads or dependence on allocator padding.
- Determinism documented and tested where required.
- All output values finite for finite supported test inputs unless the mathematical reference legitimately overflows.
- No hidden global synchronisation.
- Error tolerance derives from the operator reference and accumulation type, not a single arbitrary tolerance for every kernel.

## 9.2 Matrix numerical gates

- INT4/INT8/INT16 integer paths: bit-exact where the reference and operation order are integer exact.
- FP16 dot2: compare against an FP64 reference using the documented FP16 operand semantics and FP32 accumulation tolerance.
- W4A16: compare against the existing canonical `rn_f16(scale * (u-z))` dequantised reference. Check every quant mode, packing order, metadata layout and K-group boundary.
- GGUF formats: compare device output to an independent CPU unpack/dequant reference for each format.
- Same kernel/config repeat runs must be bitwise deterministic if the kernel uses no nondeterministic reduction or atomics.

## 9.3 Attention numerical gates

- Compare outputs and, where practical, log-sum-exp/softmax statistics to a high-precision reference.
- Test long sequence stability, masks, causal edges, GQA/MQA mapping, page boundaries and partial final pages.
- Check both prefill and decode paths.

## 9.4 Performance gates

- Benchmark with HIP events on the caller stream and separate launch overhead from device time.
- Warm-up, then report median, p10/p90 or min/max, not only the single best sample.
- Record GPU clocks/temperature where available, memory state, shape, strides, dtype/format and runtime/compiler versions.
- Compare against a same-run baseline: existing BloodPlugs kernel and/or rocBLAS where applicable.
- Report kernel-only latency and end-to-end operator latency separately.
- Do not set a universal speedup promise. Publish per-shape profiles and known regressions.
- Preserve the existing INT4 c8 regression suite. Extraction must not alter the production c8 code or its validated output.

---

# 10. OpenCode implementation plan

This is the execution order. OpenCode must work phase by phase, maintain a task ledger, and stop at each gate. Do not ask an agent to implement the whole catalogue in one prompt.

## Phase 0 — Repository audit, freeze and ABI design

**Tasks**

1. Inspect current source and tests. Produce a complete source-to-new-library reuse map.
2. Mark protected files and kernels: production INT4 c8, existing BloodPlugs ABI, v3 frozen W4A16 quant parameters, and existing regression fixtures.
3. Create the new standalone project directory and CMake build.
4. Define the versioned public C ABI, descriptors, error codes and capability query.
5. Build a tiny HIP smoke-test library for `gfx1031` that queries the GPU and launches a vector-add kernel.
6. Add a test that proves the new project builds without the Blood compiler/runtime.

**Gate**

- Standalone build succeeds on the target toolchain.
- C and C++ consumers compile against the public header.
- Device query reports the actual architecture.
- No protected source or production blob changes.

## Phase 1 — Matrix foundation and W4A16 extraction

**Tasks**

1. Port FP16 GEMM/GEMV.
2. Port INT8 and INT16 GEMM/GEMV.
3. Port production INT4 c8 plus the safe fallback variants without algorithmic changes.
4. Port W4A16 G32 GEMM/GEMV and existing pack/unpack references.
5. Port the matrix registry and shape dispatcher.
6. Add small-M W4A16 candidates and chunked GEMV as experimental profiles, not default dispatch.
7. Add tests for all matrix formats, shapes, alignments, tails, quant modes and metadata layouts.

**Gate**

- Existing matrix numerical parity retained.
- W4A16 exactness and format compatibility retained.
- Existing INT4 c8 regression output and performance are not degraded by the extraction.
- New library calls are asynchronous on caller-supplied streams.

## Phase 2 — Core transformer operators

**Tasks**

1. RMSNorm and fused residual-RMSNorm.
2. Residual add, bias, scale and cast.
3. SiLU and fused SwiGLU.
4. RoPE interleaved/NORM and NeoX, then partial RoPE and explicit positions.
5. Embedding gather and QKV/V layout transforms.
6. Stable row-wise softmax and attention-mask helpers.
7. Add model-shaped tests for a decoder block's operations in isolation.

**Gate**

- CPU parity for all operators.
- Operation ordering and rounding are documented.
- All ops accept explicit strides and dtypes where claimed.

## Phase 3 — Attention and KV cache

**Tasks**

1. Direct decode attention over contiguous KV.
2. Tiled causal prefill attention using online softmax.
3. GQA and MQA support.
4. KV append/update and contiguous cache layout.
5. Paged KV append and paged decode attention.
6. Sliding window and attention bias.
7. Split-KV decode for long contexts if benchmarks justify it.
8. Optional INT8 KV cache after FP16 cache path is solid.

**Gate**

- No materialised full attention matrix in the production prefill path.
- CPU/reference parity over required lengths and masks.
- Correct GQA/MQA and page addressing.
- Stable long-context softmax.

## Phase 4 — Sampling and output path

**Tasks**

1. Greedy/argmax.
2. Temperature and stable softmax.
3. Top-K.
4. Top-P with deterministic tie/order rules.
5. Repetition, frequency and presence penalties.
6. Min-P and optional typical sampling.
7. Seeded categorical sampling.
8. Vocabulary masks and logit bias inputs.

**Gate**

- CPU reference and deterministic replay.
- Correct all-masked and tie cases.
- No hidden RNG state.

## Phase 5 — Quant-format coverage and MoE

**Tasks**

1. Q8_0, Q4_0/Q4_1, Q5_0/Q5_1 format loaders.
2. Q2_K through Q6_K K-quant loaders.
3. Grouped GEMM.
4. MoE router top-k and token packing.
5. Grouped expert GEMM reusing matrix kernels.
6. Unpack/unpermute and weighted combine.
7. Add per-format and per-expert tests.

**Gate**

- Independent reference parity for each format.
- No hidden full model dequantisation.
- Correct token ordering across expert pack/unpack.
- MoE outputs match a CPU reference for top-1/top-2 test cases.

## Phase 6 — Model integration, tuning and packaging

**Tasks**

1. Provide a tiny standalone decoder-layer integration example.
2. Provide a generic C integration example and ggml-style adapter.
3. Add kernel profile generation and profile-aware planner.
4. Benchmark decode and prefill on representative transformer dimensions.
5. Generate a release package with headers, library, build metadata, examples and docs.
6. Validate clean install from a separate consumer project.

**Gate**

- A consumer project links the library without source-tree hacks.
- A real decoder block runs end-to-end using the library operators.
- The selected kernels and any fallbacks are visible in a trace.
- Package contains only kernels marked supported for the built architecture.

---

# 11. How to split work across OpenCode agents

First have one lead agent complete Phase 0 and freeze the ABI. Only then start parallel implementation. All agents must use the same frozen public descriptors and must not edit shared headers independently.

| Agent | Owns | Must not edit |
|---|---|---|
| Lead / integrator | ABI, CMake, registry, dispatch, final integration | Kernel inner loops unless fixing integration defects |
| Matrix agent | `src/matrix/`, matrix tests and benchmarks | Public ABI after freeze; protected BloodPlugs kernels |
| W4A16 agent | W4A16 extraction, packer/reference, W4 tests | Quantisation quality parameters or production dispatch in BloodPlugs |
| Transformer ops agent | `src/ops/`, norm/RoPE/activation/embedding tests | Attention and matrix implementations |
| Attention agent | `src/attention/`, attention/KV tests | Matrix kernel inner loops; shared ABI after freeze |
| Sampling agent | `src/sampling/`, sampling tests | Attention and matrix code |
| MoE agent | `src/moe/`, grouped GEMM integration tests | Public ABI after freeze; matrix core implementation |
| Audit/test agent | CPU references, fuzz/negative tests, docs and report aggregation | Production kernel source and shared implementation files |

**Concurrency rules**

- Coding and CPU-reference work can run in parallel after Phase 0.
- Separate agents own separate directories and tests.
- Only the lead changes shared headers, CMake integration and registry schema.
- GPU tests and benchmarks on the RX 6700 XT are serialised with one `GPU_BENCH_LOCK`.
- Parallel agents may compile or run CPU tests, but must not run simultaneous GPU workloads.
- Each agent submits a manifest of files changed, build commands, test results, unimplemented cases and benchmark commands.
- No agent may mark a kernel production-ready based only on compilation.

---

# 12. Standard OpenCode task template

Use this template for every kernel family.

```text
Implement only the assigned kernel family in the standalone RDNA2 LLM Kernel Pack.

Before editing:
1. Read this plan, the public ABI and the relevant existing BloodPlugs source.
2. Identify reusable code and exact mathematical semantics.
3. List assumptions, unsupported layouts, dtype constraints and edge cases.
4. Do not change shared ABI files. Request a lead-owned ABI change if required.

Implementation:
1. Add HIP kernel source in the assigned directory.
2. Add a CPU reference independent of the device implementation.
3. Add launch wrapper using caller-supplied device pointers and HIP stream.
4. Add shape/layout/alignment validation before launch.
5. Add positive, negative, ragged, tail, determinism and numerical tests.
6. Add microbenchmarks over representative decode and prefill shapes.
7. Register capability metadata only after correctness passes.
8. Keep experimental kernels opt-in until a measured dispatch profile exists.

Restrictions:
- No Blood runtime dependency in the new library.
- No hidden allocation, host copy or device-wide synchronisation.
- No global spin barrier, GDS/GWS dependency or cross-workgroup LDS assumption.
- No unsupported fallback advertised as success.
- Do not change protected BloodPlugs production INT4 c8 code.
- Do not alter W4A16 G32 packing or rounding semantics.
- Do not modify v3 quantisation parameters or restart W4A16 quality optimisation.

Deliver:
- Source files changed.
- Public API usage example.
- CPU reference and tests.
- Build/test output.
- Benchmark output with full environment metadata.
- Kernel resource report: VGPR, LDS, spills, occupancy where available.
- Known limitations and exact unsupported cases.
```

---

# 13. Definition of done for the whole library

The first useful release is complete when it can execute a decoder-only transformer layer with:

1. Embedding lookup (or caller-supplied hidden input).
2. RMSNorm.
3. QKV projections using dense or W4A16 matrix kernels.
4. RoPE.
5. Causal GQA/MQA attention with KV cache.
6. Attention output projection.
7. Residual add.
8. RMSNorm.
9. Gate/up projections.
10. Fused SwiGLU.
11. Down projection.
12. Residual add.
13. LM head GEMV/GEMM.
14. Greedy and top-K/top-P sampling.

For MoE models, add router, token grouping, grouped expert projections and combine.

A library that only exposes GEMM is not yet an LLM kernel pack. A library that only has all operators but no standalone C ABI, tests, capability query and packaging is not drop-in.

---

# 14. First OpenCode prompt: do this before implementation

Paste this as the first task. It is intentionally an audit/design task, not a request to code every kernel.

```text
Read `docs/RDNA2-LLM-KERNEL-PACK-PLAN.md` in full.

We are building a standalone, engine-independent ROCm/HIP kernel library for RDNA2 gfx1031. It is a software cooperative matrix engine using wave32 and the RDNA2 dot instruction family. WMMA is the programming-model reference, not a hardware feature claim.

Do Phase 0 only:
1. Audit the current BloodPlugs source tree and tests.
2. Produce a precise reuse map for every existing matrix, W4A16 and evaluator operator.
3. Identify the protected production INT4 c8 files and tests that must remain untouched.
4. Design the versioned C ABI and capability registry for the full operator catalogue in the plan.
5. Create the standalone directory, CMake build and minimal HIP vector-add/device-query smoke test.
6. Prove the new project builds without Blood compiler/runtime dependencies.
7. Write an implementation task ledger with one task per kernel family, dependencies, owner and acceptance gates.

Do not start implementing the full kernel catalogue. Do not modify protected BloodPlugs production code. Do not claim support for any kernel that has not been implemented and tested. Return the source audit, ABI proposal, build output, test output and task ledger.
```

---

# 15. Strategic guardrails

- Reuse the validated matrix work and W4A16 G32 operator. Do not restart the quantisation-quality cycle as part of this library project.
- Treat every operator as independently reusable. A model engine should not need to adopt our scheduler, tokenizer, model loader or memory manager.
- Keep device pointers resident. Do not copy tensors to host between kernels.
- Keep the C ABI stable and versioned. Kernel implementation and internal dispatch may evolve behind it.
- Test the exact target architecture and runtime. A source-level builtin is not proof that the emitted instruction or performance is correct.
- Preserve separate status labels: reference, experimental, validated, production.
- Make the library useful first for decoder-only dense and MoE transformer LLMs. Add MLA, SSM, vision and audio modules later without bloating the P0 release.

**North-star deliverable:** `rdna2-llm-kernels` is a self-contained ROCm package that an unrelated LLM engine can link, query and call through one C header, with a documented set of tested operators and visible fallback behaviour.
