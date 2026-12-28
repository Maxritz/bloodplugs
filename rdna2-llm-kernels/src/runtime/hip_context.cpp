#include "internal/error_internal.h"
#include "rdna2_llm/rdna2_llm.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hip/hip_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {
using GetCountFn = hipError_t (*)(int *);
using GetPropsFn = hipError_t (*)(hipDeviceProp_tR0600 *, int);
using GetErrorStringFn = const char *(*)(hipError_t);

struct HipApi {
    HMODULE module = nullptr;
    GetCountFn get_count = nullptr;
    GetPropsFn get_props = nullptr;
    GetErrorStringFn error_string = nullptr;
    bool attempted = false;
};

HipApi &hip_api() {
    static HipApi api;
    if (api.attempted) return api;
    api.attempted = true;
    auto load = [&](const std::string &path) -> HMODULE {
        if (path.empty()) return nullptr;
        return LoadLibraryA(path.c_str());
    };
    const char *env_dll = std::getenv("RDNA2_HIP_DLL");
    if (env_dll && env_dll[0]) api.module = load(env_dll);
    if (!api.module) {
        const char *roots[] = {"ROCM_PATH", "HIP_PATH"};
        for (const char *name : roots) {
            const char *root = std::getenv(name);
            if (root && root[0]) {
                std::string p = std::string(root) + "\\bin\\amdhip64_7.dll";
                api.module = load(p);
                if (api.module) break;
                p = std::string(root) + "\\bin\\amdhip64.dll";
                api.module = load(p);
                if (api.module) break;
            }
        }
    }
    if (!api.module) api.module = load("C:\\Rocm10\\bin\\amdhip64_7.dll");
    if (!api.module) api.module = load("amdhip64_7.dll");
    if (!api.module) api.module = load("amdhip64.dll");
    if (api.module) {
        api.get_count = reinterpret_cast<GetCountFn>(reinterpret_cast<void *>(GetProcAddress(api.module, "hipGetDeviceCount")));
        api.get_props = reinterpret_cast<GetPropsFn>(reinterpret_cast<void *>(GetProcAddress(api.module, "hipGetDevicePropertiesR0600")));
        api.error_string = reinterpret_cast<GetErrorStringFn>(reinterpret_cast<void *>(GetProcAddress(api.module, "hipGetErrorString")));
    }
    return api;
}
}
#else
#include <hip/hip_runtime.h>
#endif

int32_t rdna2_hip_device_count(int32_t *count_out) {
    if (!count_out) {
        rdna2_set_error("device count output pointer is null");
        return RDNA2_ERR_INVALID_ARGUMENT;
    }
    int count = 0;
#if defined(_WIN32)
    HipApi &api = hip_api();
    if (!api.module || !api.get_count) {
        rdna2_set_error("could not load ROCm HIP runtime (set RDNA2_HIP_DLL/ROCM_PATH/HIP_PATH)");
        return RDNA2_ERR_HIP;
    }
    hipError_t rc = api.get_count(&count);
    if (rc != hipSuccess) {
        const char *detail = api.error_string ? api.error_string(rc) : "unknown HIP error";
        rdna2_set_error("hipGetDeviceCount failed: %s (%d)", detail, (int)rc);
        return RDNA2_ERR_HIP;
    }
#else
    hipError_t rc = hipGetDeviceCount(&count);
    if (rc != hipSuccess) {
        rdna2_set_error("hipGetDeviceCount failed: %s (%d)", hipGetErrorString(rc), (int)rc);
        return RDNA2_ERR_HIP;
    }
#endif
    *count_out = (int32_t)count;
    return RDNA2_OK;
}

int32_t rdna2_hip_query_props(uint32_t device_id, rdna2_device_info *out) {
    if (!out) {
        rdna2_set_error("device info pointer is null");
        return RDNA2_ERR_INVALID_ARGUMENT;
    }
    int count = 0;
#if defined(_WIN32)
    HipApi &api = hip_api();
    if (!api.module || !api.get_count) {
        rdna2_set_error("could not load ROCm HIP runtime (set RDNA2_HIP_DLL/ROCM_PATH/HIP_PATH)");
        return RDNA2_ERR_HIP;
    }
    hipError_t rc = api.get_count(&count);
    if (rc != hipSuccess) {
        const char *detail = api.error_string ? api.error_string(rc) : "unknown HIP error";
        rdna2_set_error("hipGetDeviceCount failed: %s (%d)", detail, (int)rc);
        return RDNA2_ERR_HIP;
    }
    if (device_id >= (uint32_t)count) {
        rdna2_set_error("device_id %u out of range (count=%d)", device_id, count);
        return RDNA2_ERR_NOT_FOUND;
    }
    if (!api.get_props) {
        rdna2_set_error("hipGetDevicePropertiesR0600 symbol not found in ROCm runtime");
        return RDNA2_ERR_HIP;
    }
    hipDeviceProp_t prop;
    std::memset(&prop, 0, sizeof(prop));
    rc = api.get_props(&prop, (int)device_id);
    if (rc != hipSuccess) {
        const char *detail = api.error_string ? api.error_string(rc) : "unknown HIP error";
        rdna2_set_error("hipGetDeviceProperties failed: %s (%d)", detail, (int)rc);
        return RDNA2_ERR_HIP;
    }
#else
    hipError_t rc = hipGetDeviceCount(&count);
    if (rc != hipSuccess) {
        rdna2_set_error("hipGetDeviceCount failed: %s (%d)", hipGetErrorString(rc), (int)rc);
        return RDNA2_ERR_HIP;
    }
    if (device_id >= (uint32_t)count) {
        rdna2_set_error("device_id %u out of range (count=%d)", device_id, count);
        return RDNA2_ERR_NOT_FOUND;
    }
    hipDeviceProp_t prop;
    std::memset(&prop, 0, sizeof(prop));
    rc = hipGetDeviceProperties(&prop, (int)device_id);
    if (rc != hipSuccess) {
        rdna2_set_error("hipGetDeviceProperties failed: %s (%d)", hipGetErrorString(rc), (int)rc);
        return RDNA2_ERR_HIP;
    }
#endif
    out->device_id = device_id;
    out->device_count = (uint32_t)count;
    std::snprintf(out->name, sizeof(out->name), "%s", prop.name);
    std::snprintf(out->gcn_arch_name, sizeof(out->gcn_arch_name), "%s", prop.gcnArchName);
    out->wavefront_size = (uint32_t)prop.warpSize;
    out->compute_units = (uint32_t)prop.multiProcessorCount;
    out->max_threads_per_block = (uint32_t)prop.maxThreadsPerBlock;
    out->regs_per_block = (uint32_t)prop.regsPerBlock;
    out->clock_khz = (uint32_t)prop.clockRate;
    out->global_mem_bytes = (uint64_t)prop.totalGlobalMem;
    out->shared_mem_per_block = (uint64_t)prop.sharedMemPerBlock;
    out->shared_mem_per_multiprocessor = (uint64_t)prop.sharedMemPerMultiprocessor;
    out->arch_supported = (std::strncmp(prop.gcnArchName, "gfx1031", 7) == 0) ? 1u : 0u;
    return RDNA2_OK;
}
