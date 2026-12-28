// Phase 0 smoke driver: public C ABI device query + separate smoke vector-add
// kernel launched on a caller-supplied HIP stream.
#include <hip/hip_runtime.h>
#include "rdna2_llm/rdna2_llm.h"

#include <cstdio>
#include <cstring>
#include <vector>

extern "C" int32_t rdna2_smoke_vector_add(const float *a, const float *b, float *c,
                                          uint32_t n, void *hip_stream);

int main() {
    rdna2_version_info ver = RDNA2_LLM_DESC_INIT(rdna2_version_info);
    rdna2_status_t rc = rdna2_get_version(&ver);
    if (rc != RDNA2_OK) {
        std::printf("get_version failed: %s\n", rdna2_status_name(rc));
        return 1;
    }
    rdna2_device_info dev = RDNA2_LLM_DESC_INIT(rdna2_device_info);
    rc = rdna2_query_device(0, &dev);
    if (rc != RDNA2_OK) {
        char err[256] = {0};
        rdna2_get_last_error(err, sizeof(err));
        std::printf("query_device failed: %s (%s)\n", rdna2_status_name(rc), err);
        return 2;
    }
    std::printf("rdna2_llm_kernels %s ABI %u | device=%s arch=%s wavefront=%u CUs=%u mem=%llu MB arch_supported=%u\n",
                ver.version_string, ver.abi_version, dev.name, dev.gcn_arch_name, dev.wavefront_size, dev.compute_units,
                (unsigned long long)(dev.global_mem_bytes / (1024ull * 1024ull)), dev.arch_supported);
    if (dev.wavefront_size != 32 || !dev.arch_supported) {
        std::printf("smoke: expected gfx1031 wave32 device\n");
        return 3;
    }

    const uint32_t n = 4096;
    std::vector<float> ha(n), hb(n), hc(n, 0.0f);
    for (uint32_t i = 0; i < n; ++i) { ha[i] = (float)i * 0.5f; hb[i] = 1.25f; }
    float *da = nullptr, *db = nullptr, *dc = nullptr;
    if (hipMalloc(&da, n * sizeof(float)) != hipSuccess ||
        hipMalloc(&db, n * sizeof(float)) != hipSuccess ||
        hipMalloc(&dc, n * sizeof(float)) != hipSuccess) return 4;
    if (hipMemcpy(da, ha.data(), n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(db, hb.data(), n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) return 5;
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) return 6;
    int32_t lrc = rdna2_smoke_vector_add(da, db, dc, n, reinterpret_cast<void *>(stream));
    if (lrc != 0) { std::printf("vector_add launch failed: %d\n", lrc); return 7; }
    if (hipStreamSynchronize(stream) != hipSuccess) return 8;
    if (hipMemcpy(hc.data(), dc, n * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return 9;
    int mismatches = 0;
    for (uint32_t i = 0; i < n; ++i) {
        float want = ha[i] + hb[i];
        if (hc[i] != want) ++mismatches;
    }
    (void)hipStreamDestroy(stream);
    (void)hipFree(da); (void)hipFree(db); (void)hipFree(dc);
    std::printf("smoke vector-add n=%u mismatches=%d (caller HIP stream)\n", n, mismatches);
    return mismatches == 0 ? 0 : 10;
}
