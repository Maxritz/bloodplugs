/* Pure C99 consumer compilation/ABI smoke test. */
#include "rdna2_llm/rdna2_llm.h"

#include <stdio.h>
#include <string.h>

int main(void) {
    rdna2_version_info ver = RDNA2_LLM_DESC_INIT(rdna2_version_info);
    rdna2_status_t rc = rdna2_get_version(&ver);
    if (rc != RDNA2_OK || ver.version_major != RDNA2_LLM_VERSION_MAJOR) {
        printf("C ABI get_version failed: %s\n", rdna2_status_name(rc));
        return 1;
    }
    printf("C ABI version=%s ABI=%u compiler=%s arch=%s commit=%s\n",
           ver.version_string, ver.abi_version, ver.build_compiler, ver.build_arch, ver.build_git_commit);

    /* Negative struct/ABI validation. */
    rdna2_device_info bad = RDNA2_LLM_DESC_INIT(rdna2_device_info);
    bad.abi_version = 99u;
    if (rdna2_query_device(0, &bad) != RDNA2_ERR_ABI_MISMATCH) return 2;
    bad = (rdna2_device_info)RDNA2_LLM_DESC_INIT(rdna2_device_info);
    bad.struct_size = 8u;
    if (rdna2_query_device(0, &bad) != RDNA2_ERR_INVALID_STRUCT_SIZE) return 3;

    rdna2_device_info dev = RDNA2_LLM_DESC_INIT(rdna2_device_info);
    rc = rdna2_query_device(0, &dev);
    if (rc != RDNA2_OK) return 4;
    printf("C ABI device=%s arch=%s wavefront=%u CUs=%u supported=%u\n",
           dev.name, dev.gcn_arch_name, dev.wavefront_size, dev.compute_units, dev.arch_supported);
    if (strstr(dev.gcn_arch_name, "gfx1031") == NULL || dev.wavefront_size != 32) return 5;

    rdna2_capabilities caps = RDNA2_LLM_DESC_INIT(rdna2_capabilities);
    if (rdna2_query_capabilities(&caps) != RDNA2_OK) return 6;
    if (caps.implemented_operator_mask != 0 || caps.supported_format_mask != 0 || caps.kernel_available_count != 0) return 7;
    if (caps.kernel_registry_count == 0 || caps.active_arch_supported != 1) return 8;

    uint32_t n = rdna2_kernel_registry_count();
    if (n != caps.kernel_registry_count) return 9;
    rdna2_kernel_record kr = RDNA2_LLM_DESC_INIT(rdna2_kernel_record);
    if (rdna2_get_kernel_registry(0, &kr) != RDNA2_OK) return 10;
    if (kr.status != RDNA2_KERNEL_STATUS_PLANNED || kr.compiled != 0 || kr.reachable != 0) return 11;
    kr = (rdna2_kernel_record)RDNA2_LLM_DESC_INIT(rdna2_kernel_record);
    if (rdna2_get_kernel_registry(n, &kr) != RDNA2_ERR_NOT_FOUND) return 12;

    rdna2_format_info fi = RDNA2_LLM_DESC_INIT(rdna2_format_info);
    if (rdna2_query_format(RDNA2_FMT_W4A16_G32, &fi) != RDNA2_OK) return 13;
    if (fi.implemented != 0 || fi.validated != 0) return 14;
    fi = (rdna2_format_info)RDNA2_LLM_DESC_INIT(rdna2_format_info);
    if (rdna2_query_format(999u, &fi) != RDNA2_ERR_UNSUPPORTED_FORMAT) return 15;

    rdna2_tensor t; memset(&t, 0, sizeof(t));
    rdna2_quant_tensor q; memset(&q, 0, sizeof(q));
    rdna2_matmul_desc md = RDNA2_LLM_DESC_INIT(rdna2_matmul_desc);
    rc = rdna2_matmul(&t, &q, &t, &md, NULL);
    if (rc != RDNA2_ERR_UNSUPPORTED) return 16;
    char err[256];
    if (rdna2_get_last_error(err, sizeof(err)) != RDNA2_OK || strstr(err, "not implemented") == NULL) return 17;
    printf("C ABI registry=%u planned_ops=0x%llx planned_formats=0x%llx unsupported=%s\n",
           n, (unsigned long long)caps.planned_operator_mask, (unsigned long long)caps.planned_format_mask,
           rdna2_status_name(rc));
    return 0;
}
