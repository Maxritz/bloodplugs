/* RDNA2 LLM Kernel Pack — public master header (ABI version 1).
 *
 * Standalone ROCm/HIP library for AMD RDNA2 (gfx1031 first). This header is
 * pure C and has no external language runtime, PyTorch, llama.cpp or ggml dependency. Callers own
 * device allocations and supply a HIP stream as an opaque void*.
 *
 * Phase 0 status: infrastructure only. Version/device/capability/registry/
 * format queries are implemented; all LLM operator entry points return
 * RDNA2_ERR_UNSUPPORTED until their kernel family passes its correctness and
 * performance gates. No unsupported operation returns success.
 */
#ifndef RDNA2_LLM_H
#define RDNA2_LLM_H

#include "rdna2_llm/types.h"
#include "rdna2_llm/formats.h"
#include "rdna2_llm/registry.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Version, device, capability, registry and error queries ---- */

RDNA2_LLM_API rdna2_status_t rdna2_get_version(rdna2_version_info *out);
RDNA2_LLM_API rdna2_status_t rdna2_query_device(uint32_t device_id, rdna2_device_info *out);
RDNA2_LLM_API rdna2_status_t rdna2_query_capabilities(rdna2_capabilities *out);
RDNA2_LLM_API uint32_t rdna2_kernel_registry_count(void);
RDNA2_LLM_API rdna2_status_t rdna2_get_kernel_registry(uint32_t index, rdna2_kernel_record *out);
RDNA2_LLM_API rdna2_status_t rdna2_query_format(uint32_t format, rdna2_format_info *out);
RDNA2_LLM_API rdna2_status_t rdna2_get_last_error(char *buffer, size_t buffer_size);
RDNA2_LLM_API const char *rdna2_status_name(rdna2_status_t status);

/* ---- Matrix and linear algebra ---- */

RDNA2_LLM_API rdna2_status_t rdna2_matmul(const rdna2_tensor *a,
                                          const rdna2_quant_tensor *b,
                                          rdna2_tensor *c,
                                          const rdna2_matmul_desc *desc,
                                          void *hip_stream);
RDNA2_LLM_API rdna2_status_t rdna2_matvec_batch(const rdna2_tensor *x,
                                                const rdna2_quant_tensor *w,
                                                rdna2_tensor *y,
                                                const rdna2_matvec_desc *desc,
                                                void *hip_stream);

/* ---- Normalisation, residual, RoPE, activations, embedding, softmax ---- */

RDNA2_LLM_API rdna2_status_t rdna2_rmsnorm(const rdna2_tensor *x,
                                           const rdna2_tensor *weight,
                                           const rdna2_tensor *bias,
                                           rdna2_tensor *y,
                                           const rdna2_rmsnorm_desc *desc,
                                           void *hip_stream);
RDNA2_LLM_API rdna2_status_t rdna2_layernorm(const rdna2_tensor *x,
                                             const rdna2_tensor *weight,
                                             const rdna2_tensor *bias,
                                             rdna2_tensor *y,
                                             const rdna2_layernorm_desc *desc,
                                             void *hip_stream);
RDNA2_LLM_API rdna2_status_t rdna2_residual_add(rdna2_tensor *dst,
                                                const rdna2_tensor *src,
                                                const rdna2_residual_desc *desc,
                                                void *hip_stream);
RDNA2_LLM_API rdna2_status_t rdna2_rope(rdna2_tensor *q,
                                        rdna2_tensor *k,
                                        const int32_t *positions_device,
                                        const rdna2_rope_desc *desc,
                                        void *hip_stream);
RDNA2_LLM_API rdna2_status_t rdna2_swiglu(const rdna2_tensor *gate,
                                          const rdna2_tensor *up,
                                          rdna2_tensor *out,
                                          const rdna2_swiglu_desc *desc,
                                          void *hip_stream);
RDNA2_LLM_API rdna2_status_t rdna2_embedding_gather(const rdna2_tensor *table,
                                                    const int32_t *ids_device,
                                                    rdna2_tensor *out,
                                                    const rdna2_embedding_desc *desc,
                                                    void *hip_stream);
RDNA2_LLM_API rdna2_status_t rdna2_softmax(const rdna2_tensor *x,
                                           rdna2_tensor *y,
                                           const rdna2_softmax_desc *desc,
                                           void *hip_stream);

/* ---- Attention and KV cache ---- */

RDNA2_LLM_API rdna2_status_t rdna2_attention_prefill(const rdna2_attention_desc *desc, void *hip_stream);
RDNA2_LLM_API rdna2_status_t rdna2_attention_decode(const rdna2_attention_desc *desc, void *hip_stream);
RDNA2_LLM_API rdna2_status_t rdna2_kv_append(const rdna2_kv_append_desc *desc, void *hip_stream);

/* ---- Sampling ---- */

RDNA2_LLM_API rdna2_status_t rdna2_sample(const rdna2_tensor *logits,
                                          const rdna2_sampling_desc *desc,
                                          int32_t *out_token_ids,
                                          void *hip_stream);

/* ---- Mixture of Experts ---- */

RDNA2_LLM_API rdna2_status_t rdna2_moe_dispatch(const rdna2_tensor *router_logits,
                                                const rdna2_moe_dispatch_desc *desc,
                                                int32_t *expert_indices,
                                                float *expert_weights,
                                                void *hip_stream);
RDNA2_LLM_API rdna2_status_t rdna2_moe_combine(const rdna2_tensor *expert_outputs,
                                               const int32_t *expert_indices,
                                               const float *expert_weights,
                                               rdna2_tensor *out,
                                               const rdna2_moe_combine_desc *desc,
                                               void *hip_stream);

#ifdef __cplusplus
}
#endif

#endif /* RDNA2_LLM_H */
