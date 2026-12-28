#include "rdna2_llm/rdna2_llm.h"
#include "internal/error_internal.h"

#include <cstdio>
#include <cstring>

namespace {
rdna2_status_t unsupported(const char *name) {
    rdna2_set_error("%s is not implemented in Phase 0 (returns RDNA2_ERR_UNSUPPORTED)", name);
    return RDNA2_ERR_UNSUPPORTED;
}
}

extern "C" RDNA2_LLM_API rdna2_status_t rdna2_query_capabilities(rdna2_capabilities *out) {
    if (!out) {
        rdna2_set_error("capabilities output pointer is null");
        return RDNA2_ERR_INVALID_ARGUMENT;
    }
    if (out->abi_version != RDNA2_LLM_ABI_VERSION) {
        rdna2_set_error("ABI version mismatch: caller=%u library=%u", out->abi_version, RDNA2_LLM_ABI_VERSION);
        return RDNA2_ERR_ABI_MISMATCH;
    }
    if (out->struct_size != (uint32_t)sizeof(rdna2_capabilities)) {
        rdna2_set_error("struct_size mismatch for rdna2_capabilities");
        return RDNA2_ERR_INVALID_STRUCT_SIZE;
    }
    int32_t count = 0;
    int32_t rc = rdna2_hip_device_count(&count);
    if (rc != RDNA2_OK) return rc;
    const uint32_t active = (count > 0) ? 0u : 0u;
    if (count > 0) {
        rdna2_device_info dev;
        std::memset(&dev, 0, sizeof(dev));
        dev.struct_size = (uint32_t)sizeof(dev);
        dev.abi_version = RDNA2_LLM_ABI_VERSION;
        int32_t qrc = rdna2_hip_query_props(active, &dev);
        if (qrc != RDNA2_OK) return qrc;
        out->device_count = (uint32_t)count;
        out->active_device_id = active;
        std::snprintf(out->active_arch, sizeof(out->active_arch), "%s", dev.gcn_arch_name);
        out->active_arch_supported = dev.arch_supported;
    } else {
        out->device_count = 0;
        out->active_device_id = 0;
        out->active_arch[0] = '\0';
        out->active_arch_supported = 0;
    }
    out->kernel_registry_count = rdna2_kernel_registry_count();
    out->kernel_available_count = 0; /* Phase 0: no kernels built/reachable */
    out->planned_operator_mask = (uint64_t)rdna2_registry_planned_operator_mask();
    out->implemented_operator_mask = 0;
    out->planned_format_mask = (uint64_t)rdna2_registry_planned_format_mask();
    out->supported_format_mask = 0;
    out->flags = 0;
    rdna2_clear_error();
    return RDNA2_OK;
}

extern "C" RDNA2_LLM_API rdna2_status_t rdna2_matmul(const rdna2_tensor *, const rdna2_quant_tensor *,
                                                      rdna2_tensor *, const rdna2_matmul_desc *, void *) {
    return unsupported("rdna2_matmul");
}
extern "C" RDNA2_LLM_API rdna2_status_t rdna2_matvec_batch(const rdna2_tensor *, const rdna2_quant_tensor *,
                                                            rdna2_tensor *, const rdna2_matvec_desc *, void *) {
    return unsupported("rdna2_matvec_batch");
}
extern "C" RDNA2_LLM_API rdna2_status_t rdna2_rmsnorm(const rdna2_tensor *, const rdna2_tensor *, const rdna2_tensor *,
                                                       rdna2_tensor *, const rdna2_rmsnorm_desc *, void *) {
    return unsupported("rdna2_rmsnorm");
}
extern "C" RDNA2_LLM_API rdna2_status_t rdna2_layernorm(const rdna2_tensor *, const rdna2_tensor *, const rdna2_tensor *,
                                                         rdna2_tensor *, const rdna2_layernorm_desc *, void *) {
    return unsupported("rdna2_layernorm");
}
extern "C" RDNA2_LLM_API rdna2_status_t rdna2_residual_add(rdna2_tensor *, const rdna2_tensor *,
                                                            const rdna2_residual_desc *, void *) {
    return unsupported("rdna2_residual_add");
}
extern "C" RDNA2_LLM_API rdna2_status_t rdna2_rope(rdna2_tensor *, rdna2_tensor *, const int32_t *,
                                                    const rdna2_rope_desc *, void *) {
    return unsupported("rdna2_rope");
}
extern "C" RDNA2_LLM_API rdna2_status_t rdna2_swiglu(const rdna2_tensor *, const rdna2_tensor *, rdna2_tensor *,
                                                      const rdna2_swiglu_desc *, void *) {
    return unsupported("rdna2_swiglu");
}
extern "C" RDNA2_LLM_API rdna2_status_t rdna2_embedding_gather(const rdna2_tensor *, const int32_t *, rdna2_tensor *,
                                                                const rdna2_embedding_desc *, void *) {
    return unsupported("rdna2_embedding_gather");
}
extern "C" RDNA2_LLM_API rdna2_status_t rdna2_softmax(const rdna2_tensor *, rdna2_tensor *,
                                                       const rdna2_softmax_desc *, void *) {
    return unsupported("rdna2_softmax");
}
extern "C" RDNA2_LLM_API rdna2_status_t rdna2_attention_prefill(const rdna2_attention_desc *, void *) {
    return unsupported("rdna2_attention_prefill");
}
extern "C" RDNA2_LLM_API rdna2_status_t rdna2_attention_decode(const rdna2_attention_desc *, void *) {
    return unsupported("rdna2_attention_decode");
}
extern "C" RDNA2_LLM_API rdna2_status_t rdna2_kv_append(const rdna2_kv_append_desc *, void *) {
    return unsupported("rdna2_kv_append");
}
extern "C" RDNA2_LLM_API rdna2_status_t rdna2_sample(const rdna2_tensor *, const rdna2_sampling_desc *,
                                                      int32_t *, void *) {
    return unsupported("rdna2_sample");
}
extern "C" RDNA2_LLM_API rdna2_status_t rdna2_moe_dispatch(const rdna2_tensor *, const rdna2_moe_dispatch_desc *,
                                                            int32_t *, float *, void *) {
    return unsupported("rdna2_moe_dispatch");
}
extern "C" RDNA2_LLM_API rdna2_status_t rdna2_moe_combine(const rdna2_tensor *, const int32_t *, const float *,
                                                           rdna2_tensor *, const rdna2_moe_combine_desc *, void *) {
    return unsupported("rdna2_moe_combine");
}
