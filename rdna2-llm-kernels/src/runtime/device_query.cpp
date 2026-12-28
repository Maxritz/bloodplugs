#include "rdna2_llm/rdna2_llm.h"
#include "internal/error_internal.h"

#include <cstdio>
#include <cstring>

#ifndef RDNA2_BUILD_COMPILER
#define RDNA2_BUILD_COMPILER "unknown compiler"
#endif
#ifndef RDNA2_BUILD_ROCM
#define RDNA2_BUILD_ROCM "unknown ROCm"
#endif
#ifndef RDNA2_BUILD_ARCH
#define RDNA2_BUILD_ARCH "gfx1031"
#endif
#ifndef RDNA2_BUILD_GIT
#define RDNA2_BUILD_GIT "unknown"
#endif
#ifndef RDNA2_BUILD_FLAGS
#define RDNA2_BUILD_FLAGS "ABI=1"
#endif


extern "C" RDNA2_LLM_API rdna2_status_t rdna2_get_version(rdna2_version_info *out) {
    if (!out) {
        rdna2_set_error("version output pointer is null");
        return RDNA2_ERR_INVALID_ARGUMENT;
    }
    if (out->abi_version != RDNA2_LLM_ABI_VERSION) {
        rdna2_set_error("ABI version mismatch: caller=%u library=%u", out->abi_version, RDNA2_LLM_ABI_VERSION);
        return RDNA2_ERR_ABI_MISMATCH;
    }
    if (out->struct_size != (uint32_t)sizeof(rdna2_version_info)) {
        rdna2_set_error("struct_size mismatch for rdna2_version_info");
        return RDNA2_ERR_INVALID_STRUCT_SIZE;
    }
    out->version_major = RDNA2_LLM_VERSION_MAJOR;
    out->version_minor = RDNA2_LLM_VERSION_MINOR;
    out->version_patch = RDNA2_LLM_VERSION_PATCH;
    std::snprintf(out->version_string, sizeof(out->version_string), "%u.%u.%u",
                  RDNA2_LLM_VERSION_MAJOR, RDNA2_LLM_VERSION_MINOR, RDNA2_LLM_VERSION_PATCH);
    std::snprintf(out->build_compiler, sizeof(out->build_compiler), "%s", RDNA2_BUILD_COMPILER);
    std::snprintf(out->build_rocm, sizeof(out->build_rocm), "%s", RDNA2_BUILD_ROCM);
    std::snprintf(out->build_arch, sizeof(out->build_arch), "%s", RDNA2_BUILD_ARCH);
    std::snprintf(out->build_git_commit, sizeof(out->build_git_commit), "%s", RDNA2_BUILD_GIT);
    std::snprintf(out->build_flags, sizeof(out->build_flags), "%s", RDNA2_BUILD_FLAGS);
    rdna2_clear_error();
    return RDNA2_OK;
}

extern "C" RDNA2_LLM_API rdna2_status_t rdna2_query_device(uint32_t device_id, rdna2_device_info *out) {
    if (!out) {
        rdna2_set_error("device output pointer is null");
        return RDNA2_ERR_INVALID_ARGUMENT;
    }
    if (out->abi_version != RDNA2_LLM_ABI_VERSION) {
        rdna2_set_error("ABI version mismatch: caller=%u library=%u", out->abi_version, RDNA2_LLM_ABI_VERSION);
        return RDNA2_ERR_ABI_MISMATCH;
    }
    if (out->struct_size != (uint32_t)sizeof(rdna2_device_info)) {
        rdna2_set_error("struct_size mismatch for rdna2_device_info");
        return RDNA2_ERR_INVALID_STRUCT_SIZE;
    }
    int32_t rc = rdna2_hip_query_props(device_id, out);
    if (rc != RDNA2_OK) return rc;
    rdna2_clear_error();
    return RDNA2_OK;
}
