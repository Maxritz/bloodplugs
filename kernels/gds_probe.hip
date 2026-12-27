// GDS (Global Data Share) hardware probes for gfx1031.
// WARNING: DO NOT RUN ON gfx1031 WITH THIS ROCm/HIP DRIVER. ds_* ... gds faults
// (rc=719 unspecified launch failure) even with M0 set: M0 is only a window
// descriptor and ROCm/HIP never grants a kernel a GDS allocation (no KFD
// allocation ioctl; LLVM marks GDS addrspace 2 'not implemented for AMDHSA').
// Repeated faults wedged the GPU until reboot. Kept only as a negative-result
// reproducer; see docs/SHERLOCK-REPORT.md 8.9.
// ISA: GDS = 64 kB, all WGPs, 32 banks x 512 x 4B, 128 B/cycle, 32 atomic
// units; DS instructions with GDS bit; LGKM_CNT; M0 = {base[15:0], size[15:0]}.
//
// Helpers use inline asm with explicit s_waitcnt lgkmcnt(0) so ordering is
// deterministic for probes (probe-only, not tuned for throughput).

#include <hip/hip_runtime.h>
#include <stdint.h>

// GDS requires M0 = {base[15:0], size[15:0]}; base=0, size=0xFFFF covers 0..65534.
static __device__ __forceinline__ void gds_set_window(uint32_t size) {
    asm volatile("s_mov_b32 m0, %0" :: "s"(size) : "memory");
}
static __device__ __forceinline__ void gds_write(uint32_t addr, uint32_t val) {
    asm volatile("ds_write_b32 %0, %1 gds" :: "v"(addr), "v"(val) : "memory");
}
static __device__ __forceinline__ uint32_t gds_read(uint32_t addr) {
    uint32_t r;
    asm volatile("ds_read_b32 %0, %1 gds" : "=v"(r) : "v"(addr) : "memory");
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    return r;
}
static __device__ __forceinline__ uint32_t gds_add_rtn(uint32_t addr, uint32_t val) {
    uint32_t r;
    asm volatile("ds_add_rtn_u32 %0, %1, %2 gds" : "=v"(r) : "v"(addr), "v"(val) : "memory");
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    return r;
}
static __device__ __forceinline__ void gds_wait() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}

// G0a: per-thread write/read roundtrip in one kernel.
extern "C" __global__ __launch_bounds__(256)
void gds_roundtrip_kernel(uint32_t* __restrict__ out, uint32_t pattern) {
    gds_set_window(0xFFFFu);
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t addr = tid * 4u;
    const uint32_t val = pattern ^ (tid * 0x9e3779b9u);
    gds_write(addr, val);
    gds_wait();
    const uint32_t r = gds_read(addr);
    out[tid] = r;
}

// G0b: read GDS (same addresses) in a later kernel launch -> persistence test.
extern "C" __global__ __launch_bounds__(256)
void gds_persist_read_kernel(uint32_t* __restrict__ out) {
    gds_set_window(0xFFFFu);
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    out[tid] = gds_read(tid * 4u);
}

// G1/G3/G4: cross-WG coordination via GDS token + atomic counter + slots.
// Layout: [0] = arrival counter, [1024] = ready token,
//         [1028 + 4*b] = slot written by block b.
// Grid must be co-resident (small kernel, grid <= 60 blocks of 256 threads is
// easily resident on 20 WGPs).
extern "C" __global__ __launch_bounds__(256)
void gds_cross_wg_kernel(uint32_t* __restrict__ out, uint32_t token, uint32_t nblocks) {
    gds_set_window(0xFFFFu);
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t BASE = 1024u;
    if (b == 0 && tid == 0) {
        gds_write(0u, 0u);
        gds_write(BASE, token);
        gds_wait();
    }
    if (tid == 0) {
        while (gds_read(BASE) != token) { }
        gds_write(BASE + 4u + b * 4u, 0x100u + b);
        gds_wait();
        const uint32_t old = gds_add_rtn(0u, 1u);
        (void)old;
        while (gds_read(0u) < nblocks) { }
    }
    __syncthreads();
    for (uint32_t i = tid; i < nblocks; i += blockDim.x) {
        out[b * nblocks + i] = gds_read(BASE + 4u + i * 4u);
    }
}

// G1 atomic contention probe: each block's on-lane does `iters` atomic adds to
// the same GDS counter; out[0] = final counter.
extern "C" __global__ __launch_bounds__(256)
void gds_atomic_bench_kernel(uint32_t* __restrict__ out, uint32_t token, uint32_t iters) {
    gds_set_window(0xFFFFu);
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t BASE = 1024u;
    if (b == 0 && tid == 0) {
        gds_write(0u, 0u);
        gds_write(BASE, token);
        gds_wait();
    }
    if (tid == 0) {
        while (gds_read(BASE) != token) { }
    }
    __syncthreads();
    if (tid == 0) {
        for (uint32_t i = 0; i < iters; ++i) {
            gds_add_rtn(0u, 1u);
        }
    }
    __syncthreads();
    if (b == 0 && tid == 0) out[0] = gds_read(0u);
}


// M0 sweep probe: caller supplies M0 value; 1 block, 16 threads, addresses 0..60.
extern "C" __global__ __launch_bounds__(256)
void gds_roundtrip_m0_kernel(uint32_t* __restrict__ out, uint32_t pattern, uint32_t m0val) {
    gds_set_window(m0val);
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t addr = tid * 4u;
    const uint32_t val = pattern ^ (tid * 0x9e3779b9u);
    gds_write(addr, val);
    gds_wait();
    const uint32_t r = gds_read(addr);
    out[tid] = r;
}
