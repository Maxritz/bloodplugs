// SCMU v4: 8x16 lane tile (128 int32 accumulators/lane) prototype.
//
// Tile 128x128, 2x2 waves, 128 threads (4 waves), BK=128, LR=8, LC=16.
// Lane map: wave_m = wave/2, wave_n = wave%2, lane_m = lane/4 (0..7),
// lane_n = lane%4 (0..3); rm = wave_m*64 + lane_m*8, cn = wave_n*64 + lane_n*16.
// Each kp per lane: 2 ds_read_b128 (A) + 4 ds_read_b128 (B) = 6 ds_read per
// 128 SDOT8 (0.0469 per dot vs 0.0625 for 8x8).
//
// Strict fast-path contract: M % 128 == 0, N % 128 == 0, K % 128 == 0,
// A/B/C 16-byte aligned.
//
// Variants:
//   i4v4_8x16_s128_kernel : strides 128/128 -> LDS 32,768 B (4 blocks/WGP).
//       Staging is remapped (one row per lane per wave, 4 iterations = 64 B of
//       one row per thread) so ds_write2_b32 is bank-conflict-free on the
//       64-bank LDS despite stride 128 (bank == row mod 64, distinct per wave).
//   i4v4_8x16_s132_kernel : strides 132/132 -> LDS 33,792 B (3 blocks/WGP),
//       standard staging (conflict-free at stride 132).
//
// Exported for exactness/perf experiments only; not embedded in the plugin.

#include <hip/hip_runtime.h>
#include <stdint.h>

static __device__ __forceinline__ void i4v4_tile_coords(uint32_t group_m, int& tile_m, int& tile_n) {
    uint32_t pid = blockIdx.x + blockIdx.y * gridDim.x;
    uint32_t gm = group_m;
    if (gm == 0u) {
        tile_n = static_cast<int>(blockIdx.x) * 128;
        tile_m = static_cast<int>(blockIdx.y) * 128;
        return;
    }
    if (gm > gridDim.y) gm = gridDim.y;
    uint32_t group_size = gm * gridDim.x;
    uint32_t group_id = pid / group_size;
    uint32_t first_m = group_id * gm;
    uint32_t group_m_actual = gridDim.y - first_m;
    if (group_m_actual > gm) group_m_actual = gm;
    uint32_t in_group = pid - group_id * group_size;
    tile_m = static_cast<int>(first_m + (in_group % group_m_actual)) * 128;
    tile_n = static_cast<int>(in_group / group_m_actual) * 128;
}

template <int ST, int UNROLL>
static __device__ __forceinline__ void i4v4_compute(
        uint32_t (*sA)[16][ST], uint32_t (*sB)[16][ST], int buf, int rm, int cn, int32_t (*acc)[16]) {
    #pragma unroll (UNROLL)
    for (int kp = 0; kp < 16; ++kp) {
        uint32_t av[8], bv[16];
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 v = *reinterpret_cast<const uint4*>(&sA[buf][kp][rm + c * 4]);
            av[c * 4 + 0] = v.x; av[c * 4 + 1] = v.y; av[c * 4 + 2] = v.z; av[c * 4 + 3] = v.w;
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 v = *reinterpret_cast<const uint4*>(&sB[buf][kp][cn + c * 4]);
            bv[c * 4 + 0] = v.x; bv[c * 4 + 1] = v.y; bv[c * 4 + 2] = v.z; bv[c * 4 + 3] = v.w;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            #pragma unroll
            for (int j = 0; j < 16; ++j)
                acc[i][j] = __builtin_amdgcn_sdot8(static_cast<int>(av[i]), static_cast<int>(bv[j]), acc[i][j], false);
    }
}

// Staging mode 0: remapped row-per-lane (for stride 128, conflict-free stores).
// Staging mode 1: standard (for stride 132, conflict-free stores).
template <int ST, int UNROLL, int SMODE>
static __device__ __forceinline__ void i4v4_body(
        const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
        uint32_t (*sA)[16][ST], uint32_t (*sB)[16][ST], int N, int K, int tile_m, int tile_n) {
    const int KB = K / 2;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave >> 1;
    const int wave_n = wave & 1;
    const int lane_m = lane >> 2;
    const int lane_n = lane & 3;
    const int rm = wave_m * 64 + lane_m * 8;
    const int cn = wave_n * 64 + lane_n * 16;

    int32_t acc[8][16];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 16; ++j) acc[i][j] = 0;

    uint32_t ra[16], rb[16];
    const int k_stages = K / 128;

    // SMODE 0 precomputed bases: thread owns row = wave*32 + lane, 4 chunks q=it.
    const int row0 = wave * 32 + lane;
    const int8_t* pa0 = A + static_cast<size_t>(tile_m + row0) * KB;
    const int8_t* pb0 = B + static_cast<size_t>(tile_n + row0) * KB;

    auto load_stage = [&](int ks) {
        const int off = ks * 64;
        if (SMODE == 0) {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const uint4 va = *reinterpret_cast<const uint4*>(pa0 + off + it * 16);
                const uint4 vb = *reinterpret_cast<const uint4*>(pb0 + off + it * 16);
                ra[it * 4 + 0] = va.x; ra[it * 4 + 1] = va.y; ra[it * 4 + 2] = va.z; ra[it * 4 + 3] = va.w;
                rb[it * 4 + 0] = vb.x; rb[it * 4 + 1] = vb.y; rb[it * 4 + 2] = vb.z; rb[it * 4 + 3] = vb.w;
            }
        } else {
            const int c0 = tid;
            const int kp0 = (c0 & 3) * 4;
            const int r = c0 >> 2;  // 0..31 for tid<128; row = r + it*32
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int row = r + it * 32;
                const uint4 va = *reinterpret_cast<const uint4*>(A + static_cast<size_t>(tile_m + row) * KB + off + kp0 * 4);
                const uint4 vb = *reinterpret_cast<const uint4*>(B + static_cast<size_t>(tile_n + row) * KB + off + kp0 * 4);
                ra[it * 4 + 0] = va.x; ra[it * 4 + 1] = va.y; ra[it * 4 + 2] = va.z; ra[it * 4 + 3] = va.w;
                rb[it * 4 + 0] = vb.x; rb[it * 4 + 1] = vb.y; rb[it * 4 + 2] = vb.z; rb[it * 4 + 3] = vb.w;
            }
        }
    };
    auto store_stage = [&](int buf) {
        if (SMODE == 0) {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sA[buf][it * 4 + j][row0] = ra[it * 4 + j];
                    sB[buf][it * 4 + j][row0] = rb[it * 4 + j];
                }
            }
        } else {
            const int kp0 = (tid & 3) * 4;
            const int r = tid >> 2;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int row = r + it * 32;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sA[buf][kp0 + j][row] = ra[it * 4 + j];
                    sB[buf][kp0 + j][row] = rb[it * 4 + j];
                }
            }
        }
    };

    load_stage(0); store_stage(0); __syncthreads();
    for (int ks = 0; ks + 1 < k_stages; ++ks) {
        const int cur = ks & 1;
        load_stage(ks + 1);
        i4v4_compute<ST, UNROLL>(sA, sB, cur, rm, cn, acc);
        store_stage(cur ^ 1);
        __syncthreads();
    }
    i4v4_compute<ST, UNROLL>(sA, sB, (k_stages - 1) & 1, rm, cn, acc);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int32_t* prow = C + static_cast<size_t>(tile_m + rm + i) * N + tile_n + cn;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 v = make_uint4(acc[i][c * 4 + 0], acc[i][c * 4 + 1], acc[i][c * 4 + 2], acc[i][c * 4 + 3]);
            reinterpret_cast<uint4*>(prow)[c] = v;
        }
    }
}

#define I4V4_KERNEL(NAME, ST, UNROLL, SMODE)                                                  \
extern "C" __global__ __launch_bounds__(128)                                                  \
void NAME(const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C, \
          uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m) {                       \
    __shared__ __align__(16) uint32_t sA[2][16][ST];                                          \
    __shared__ __align__(16) uint32_t sB[2][16][ST];                                          \
    const int N = static_cast<int>(N64), K = static_cast<int>(K64);                           \
    int tile_m = 0, tile_n = 0;                                                               \
    i4v4_tile_coords(static_cast<uint32_t>(group_m), tile_m, tile_n);                         \
    i4v4_body<ST, UNROLL, SMODE>(A, B, C, sA, sB, N, K, tile_m, tile_n);                      \
}

I4V4_KERNEL(i4v4_8x16_s128_u1_kernel, 128, 1, 0)
I4V4_KERNEL(i4v4_8x16_s128_u2_kernel, 128, 2, 0)
I4V4_KERNEL(i4v4_8x16_s128_u4_kernel, 128, 4, 0)
I4V4_KERNEL(i4v4_8x16_s132_u1_kernel, 132, 1, 1)
I4V4_KERNEL(i4v4_8x16_s132_u2_kernel, 132, 2, 1)
I4V4_KERNEL(i4v4_8x16_s132_u4_kernel, 132, 4, 1)
