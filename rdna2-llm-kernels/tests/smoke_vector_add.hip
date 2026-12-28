// Phase 0 standalone HIP smoke-test kernel (separate test-only library).
// Exercises gfx1031 device code compilation, a caller-supplied HIP stream and
// an asynchronous kernel launch with no external runtime/plugin dependency.
#include <hip/hip_runtime.h>
#include <stdint.h>

__global__ void rdna2_smoke_vector_add_kernel(const float *a, const float *b, float *c, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

#if defined(_WIN32)
#define RDNA2_SMOKE_API extern "C" __declspec(dllexport)
#else
#define RDNA2_SMOKE_API extern "C" __attribute__((visibility("default")))
#endif

RDNA2_SMOKE_API int32_t rdna2_smoke_vector_add(const float *a, const float *b, float *c,
                                               uint32_t n, void *hip_stream) {
    if (!a || !b || !c || n == 0) return -1;
    const uint32_t threads = 256;
    const uint32_t blocks = (n + threads - 1) / threads;
    hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
    rdna2_smoke_vector_add_kernel<<<blocks, threads, 0, stream>>>(a, b, c, n);
    return (int32_t)hipGetLastError();
}
