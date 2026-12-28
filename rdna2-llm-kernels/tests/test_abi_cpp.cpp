// C++17 consumer compilation/ABI smoke test.
#include "rdna2_llm/rdna2_llm.h"
#include <cstdio>
#include <cstring>
#include <type_traits>

static_assert(std::is_standard_layout<rdna2_tensor>::value, "tensor must be standard layout");
static_assert(std::is_standard_layout<rdna2_quant_tensor>::value, "quant tensor must be standard layout");
static_assert(std::is_standard_layout<rdna2_kernel_record>::value, "kernel record must be standard layout");
static_assert(sizeof(rdna2_tensor::dim) == 32, "dim[4] is 32 bytes");
static_assert(RDNA2_LLM_ABI_VERSION == 1u, "ABI version");

int main() {
    rdna2_version_info ver = RDNA2_LLM_DESC_INIT(rdna2_version_info);
    if (rdna2_get_version(&ver) != RDNA2_OK) return 1;
    rdna2_device_info dev = RDNA2_LLM_DESC_INIT(rdna2_device_info);
    if (rdna2_query_device(0, &dev) != RDNA2_OK) return 2;
    if (std::strstr(dev.gcn_arch_name, "gfx1031") == nullptr) return 3;
    rdna2_capabilities caps = RDNA2_LLM_DESC_INIT(rdna2_capabilities);
    if (rdna2_query_capabilities(&caps) != RDNA2_OK) return 4;
    if (caps.implemented_operator_mask != 0 || caps.supported_format_mask != 0) return 5;
    uint32_t n = rdna2_kernel_registry_count();
    for (uint32_t i = 0; i < n; ++i) {
        rdna2_kernel_record rec = RDNA2_LLM_DESC_INIT(rdna2_kernel_record);
        if (rdna2_get_kernel_registry(i, &rec) != RDNA2_OK) return 6;
        if (rec.status != RDNA2_KERNEL_STATUS_PLANNED || rec.compiled != 0 || rec.reachable != 0) return 7;
        if (rec.arch_mask != RDNA2_ARCH_GFX1031) return 8;
    }
    rdna2_attention_desc attn = RDNA2_LLM_DESC_INIT(rdna2_attention_desc);
    if (rdna2_attention_prefill(&attn, nullptr) != RDNA2_ERR_UNSUPPORTED) return 9;
    rdna2_sampling_desc samp = RDNA2_LLM_DESC_INIT(rdna2_sampling_desc);
    if (rdna2_sample(nullptr, &samp, nullptr, nullptr) != RDNA2_ERR_UNSUPPORTED) return 10;
    std::printf("C++ ABI version=%s ABI=%u device=%s arch=%s registry=%u (all planned, unsupported ops fail cleanly)\n",
                ver.version_string, ver.abi_version, dev.name, dev.gcn_arch_name, n);
    return 0;
}
