# RDNA2 LLM Kernel Pack — Public C ABI Design (ABI version 1)

**Status:** Phase 0 proposal, frozen for Phase 1 development. Public headers are `include/rdna2_llm/{rdna2_llm,types,formats,registry}.h`. Pure C99-compatible, C++17-compatible, no external runtime headers required.

## 1. Design rules

- **Caller owns GPU allocations and streams.** Every operator takes caller-provided device pointers and an opaque `void *hip_stream` (a `hipStream_t` cast to `void*`). Operations are asynchronous by default and perform **no hidden allocations, host copies, device-wide synchronisation or hidden transposes**.
- **Explicit tensors and formats.** `rdna2_tensor` carries data pointer, dtype, rank (1–4), dimensions and byte strides per dimension (0 = contiguous). `rdna2_quant_tensor` carries data pointer, explicit `format` enum, block size, metadata pointers (`scales`, `zeros`), metadata layout, flags and byte lengths. Formats are never guessed from byte count or model name.
- **Versioned ABI.** Every query/descriptor struct begins with `uint32_t struct_size` and `uint32_t abi_version` (use `RDNA2_LLM_DESC_INIT(type)`). The library validates `abi_version == RDNA2_LLM_ABI_VERSION` and `struct_size == sizeof(current struct)` in Phase 0, returning `RDNA2_ERR_ABI_MISMATCH` / `RDNA2_ERR_INVALID_STRUCT_SIZE`; additive fields in a future ABI version use a new `abi_version` and larger `struct_size`.
- **No success stubs.** Unimplemented entry points return `RDNA2_ERR_UNSUPPORTED` and set a descriptive thread-local error string; queries never claim unavailable kernels/formats.
- **Public operator IDs vs internal kernel IDs.** `include/rdna2_llm/registry.h` defines public operator IDs and registry record IDs; internal HIP kernel IDs/bridge IDs from the legacy plugin are not part of this ABI.
- **Error handling.** `rdna2_status_t` is `int32_t` (`RDNA2_OK == 0`, negative errors listed in `types.h`). `rdna2_get_last_error(buffer, size)` copies the thread-local last error; `rdna2_status_name(status)` returns a static name.
- **Build metadata.** `rdna2_get_version` reports semver 0.1.0, ABI 1, compiler string, ROCm/HIP version, target arch, compile flags and git commit captured at CMake configure time; `build_metadata.txt` is generated in the build directory.
- **ROCm runtime loading.** On Windows the library loads the ROCm HIP runtime explicitly (`RDNA2_HIP_DLL`, then `ROCM_PATH`/`HIP_PATH` `bin/amdhip64_7.dll`, then `C:\Rocm10\bin\amdhip64_7.dll`, then default names) to avoid System32 DLL shadowing; on other platforms it links the ROCm runtime normally. The public library has no compile/link/runtime dependency on Blood, PyTorch, llama.cpp or ggml.

## 2. Query/control entry points (implemented in Phase 0)

| Function | Behaviour |
|---|---|
| `rdna2_get_version(rdna2_version_info *out)` | Fills version/ABI/build metadata. Validates ABI/struct size. |
| `rdna2_query_device(uint32_t device_id, rdna2_device_info *out)` | Queries HIP device name, `gcnArchName`, wavefront size (32 on gfx1031), compute-unit count reported by HIP, max threads/regs/clock, global/shared memory, and `arch_supported` (1 for `gfx1031*`). |
| `rdna2_query_capabilities(rdna2_capabilities *out)` | Reports active device/arch, registry counts, planned operator/format masks, and implemented/supported masks. Phase 0: `implemented_operator_mask == 0`, `supported_format_mask == 0`, `kernel_available_count == 0`. |
| `rdna2_kernel_registry_count()` | Number of design catalogue records (Phase 0: 27 planned family-level records). |
| `rdna2_get_kernel_registry(index, rdna2_kernel_record *out)` | Copies a registry record; Phase 0 all `status=PLANNED`, `compiled=0`, `reachable=0`, `arch_mask=gfx1031`. Returns `RDNA2_ERR_NOT_FOUND` out of range. |
| `rdna2_query_format(format, rdna2_format_info *out)` | Returns format catalogue entry (Tier A/B/C, name, `implemented=0`, `validated=0`); unknown format returns `RDNA2_ERR_UNSUPPORTED_FORMAT`. |
| `rdna2_get_last_error(buffer, size)` | Copies NUL-terminated last error (thread-local). Returns `RDNA2_ERR_INVALID_ARGUMENT` for null/zero buffer. |
| `rdna2_status_name(status)` | Static error name string. |

## 3. Operator entry points (ABI declared in Phase 0; return `RDNA2_ERR_UNSUPPORTED` until implemented)

All operator descriptors are defined in `types.h` and must be initialised with `RDNA2_LLM_DESC_INIT(type)`. Tensor descriptors are passed by pointer and are caller-owned.

| Entry point | Purpose / key descriptor fields |
|---|---|
| `rdna2_matmul(a, b, c, desc, stream)` | General linear projection `C[M,N] = alpha * A[M,K] * B[N,K]^T + beta * C`, `B` quantised (`rdna2_quant_tensor`), `A`/`C` typed/strided, activation/epilogue flags, optional bias/residual. |
| `rdna2_matvec_batch(x, w, y, desc, stream)` | Batched GEMV/small-M decode path with explicit strides/activation/epilogue and quantised weights. |
| `rdna2_rmsnorm(x, weight, bias, y, desc, stream)` | Per-row RMSNorm with epsilon, explicit input/output dtype, optional Gemma `1+weight` flag. |
| `rdna2_layernorm(x, weight, bias, y, desc, stream)` | Per-row LayerNorm with mean/variance, epsilon, dtypes/flags. |
| `rdna2_residual_add(dst, src, desc, stream)` | Strided residual add/scale/cast. |
| `rdna2_rope(q, k, positions_device, desc, stream)` | NORM/NeoX pair layout, partial rotary dim, explicit positions, NONE/LINEAR/NTK/YaRN/Llama3 scaling parameters. |
| `rdna2_swiglu(gate, up, out, desc, stream)` | `SiLU(gate) * up` with explicit dtypes/shape and documented FP16 rounding order. |
| `rdna2_embedding_gather(table, ids_device, out, desc, stream)` | Bounds-checked stride-aware token embedding gather with dtypes. |
| `rdna2_softmax(x, y, desc, stream)` | Stable row-wise max-subtracted softmax with optional scale/dtype. |
| `rdna2_attention_prefill(desc, stream)` | Flash-style tiled prefill attention descriptor (Q/K/V/O, batch, GQA/MQA head counts, causal/mask/sliding/ALiBi/paged flags, scale, q/kv lengths). |
| `rdna2_attention_decode(desc, stream)` | Direct decode attention over contiguous or paged KV cache with same head mapping/flags. |
| `rdna2_kv_append(desc, stream)` | KV append/update into contiguous or paged cache with positions/block tables. |
| `rdna2_sample(logits, desc, out_token_ids, stream)` | Logits transform/selection/RNG with temperature, top-K, top-P, min-P, penalties, history, logit bias, vocab mask, explicit seed/counter state; greedy when flagged. |
| `rdna2_moe_dispatch(router_logits, desc, expert_indices, expert_weights, stream)` | MoE router top-k selection, optional weight normalisation/capacity policy, explicit outputs; no hidden allocator. |
| `rdna2_moe_combine(expert_outputs, expert_indices, expert_weights, out, desc, stream)` | Weighted expert unpermute/combine for a single GPU. |

**Phase 1–5 implementation contract:** each operator family must add CPU reference tests, positive/negative/ragged/tail/determinism tests, explicit error handling for null/invalid sizes/alignment/unsupported layout/dtype/format, and HIP event benchmarks with warm-up/median/dispersion. No operator is added to `implemented_operator_mask` or marked `compiled/reachable/validated` until its gates pass.

## 4. Threading, lifetime and compatibility

- Errors are thread-local; no global mutable state in operator calls; caller must not free buffers before stream completion.
- No hidden allocation means callers provide scratch/workspace where needed (e.g., split-K partial buffers) as explicit tensor arguments/descriptors; Phase 0 descriptors reserve fields for future additive ABI extensions.
- Unsupported shape/layout/dtype/format/arch returns a specific negative error before any launch.
- Struct fields not listed as reserved may be consumed by library code; reserved fields must be zeroed by `RDNA2_LLM_DESC_INIT`/caller zero-init.
- ABI changes before 1.0 follow the version field: additive fields increment `abi_version` and callers/library check exact match; no silent reinterpretation of old struct sizes.

## 5. Phase 0 verification

- C99 consumer `tests/test_abi_c.c` and C++17 consumer `tests/test_abi_cpp.cpp` compile against the public header and link to `rdna2_llm_kernels.dll`; both verify version/device/registry/format validation, unsupported operator errors and actual `gfx1031` wave32 device query.
- The built DLL's COFF imports contain only system/CRT libraries (no Blood, no PyTorch); the standalone smoke vector-add kernel runs on a caller-created HIP stream (`tests/smoke_driver.cpp`).
