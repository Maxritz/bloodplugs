// Isolated INT4 SDOT8 GEMM variant experiments (gfx1031), control retained in
// the main gemm.hip. All variants share the same data layout and 128 threads,
// K stage = 128 int4 elements (64 packed bytes = 16 dwords = 16 kp) unless
// noted, double-buffered LDS, 1 barrier per stage, exact i32 accumulation.
//
// Variants:
//   i4v_ctrl_kernel       : generic re-expression of the main kernel (4x8 lane, 2x2 waves, stride 68)
//   i4v_stride64_kernel   : same but zero-padded LDS stride 64 -> 16 KiB LDS, 8 waves/SIMD
//   i4v_8x4_kernel        : 8 rows x 4 cols per lane (2 b128 A + 1 b128 B per kp)
//   i4v_4x1_kernel        : 4 waves along M -> block tile 128x32
//   i4v_1x4_kernel        : 4 waves along N -> block tile 32x128
//   i4v_8x8_kernel        : 8 rows x 8 cols per lane (64 accumulators), block tile 64x128
//
// Shared layout: sA[2][KP][STRIDE_A], sB[2][KP][STRIDE_B]; per-thread staging
// RA = TILE_M*KP/128 dwords A, RB = TILE_N*KP/128 dwords B.

#include <hip/hip_runtime.h>
#include <stdint.h>

#define I4V_BK 128
#define I4V_KP (I4V_BK / 8)     // 16 k-octets (8 int4 per dot)
#define I4V_BSTAGE (I4V_BK / 2) // 64 packed bytes per stage

static __device__ __forceinline__ uint32_t i4v_load_b4(const int8_t* row, int idx, int Kbytes) {
    if (idx + 3 < Kbytes) {
        if ((reinterpret_cast<uintptr_t>(row + idx) & 3u) == 0u) {
            return *reinterpret_cast<const uint32_t*>(row + idx);
        }
        const uint8_t* p = reinterpret_cast<const uint8_t*>(row + idx);
        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    }
    uint32_t v = 0u;
    uint8_t* b = reinterpret_cast<uint8_t*>(&v);
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (idx + t < Kbytes) b[t] = static_cast<uint8_t>(row[idx + t]);
    }
    return v;
}

template <int TILE_M, int TILE_N>
static __device__ __forceinline__ void i4v_tile_coords(uint32_t group_m, int& tile_m, int& tile_n) {
    uint32_t pid = blockIdx.x + blockIdx.y * gridDim.x;
    uint32_t gm = group_m;
    if (gm == 0u) {
        tile_n = static_cast<int>(blockIdx.x) * TILE_N;
        tile_m = static_cast<int>(blockIdx.y) * TILE_M;
        return;
    }
    if (gm > gridDim.y) gm = gridDim.y;
    uint32_t group_size = gm * gridDim.x;
    uint32_t group_id = pid / group_size;
    uint32_t first_m = group_id * gm;
    uint32_t group_m_actual = gridDim.y - first_m;
    if (group_m_actual > gm) group_m_actual = gm;
    uint32_t in_group = pid - group_id * group_size;
    tile_m = static_cast<int>(first_m + (in_group % group_m_actual)) * TILE_M;
    tile_n = static_cast<int>(in_group / group_m_actual) * TILE_N;
}

// Load one tile (TILE rows x 16 kp dwords = TILE x 4 chunks of 4 dwords).
template <bool ALIGNED, int TILE, int STRIDE>
static __device__ __forceinline__ void i4v_load_tile(
        const int8_t* base, int rows_total, int row_base, int Kbytes, int b0, int tid, uint32_t* r) {
    constexpr int ITERS = TILE * (I4V_KP / 4) / 128;   // TILE*4/128 -> 1,2,4
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int c = tid + it * 128;
        const int row = c >> 2;
        const int kp0 = (c & 3) * 4;
        const int bb = b0 + kp0 * 4;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (row_base + row < rows_total) {
            const int8_t* rp = base + static_cast<size_t>(row_base + row) * Kbytes;
            if (ALIGNED && bb + 16 <= Kbytes) {
                v = *reinterpret_cast<const uint4*>(rp + bb);
            } else {
                v.x = i4v_load_b4(rp, bb, Kbytes);      v.y = i4v_load_b4(rp, bb + 4, Kbytes);
                v.z = i4v_load_b4(rp, bb + 8, Kbytes);  v.w = i4v_load_b4(rp, bb + 12, Kbytes);
            }
        }
        r[it * 4 + 0] = v.x; r[it * 4 + 1] = v.y; r[it * 4 + 2] = v.z; r[it * 4 + 3] = v.w;
    }
}

template <int TILE, int STRIDE>
static __device__ __forceinline__ void i4v_store_tile(
        uint32_t (*s)[I4V_KP][STRIDE], int buf, int tid, const uint32_t* r) {
    constexpr int ITERS = TILE * (I4V_KP / 4) / 128;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int c = tid + it * 128;
        const int row = c >> 2;
        const int kp0 = (c & 3) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[buf][kp0 + j][row] = r[it * 4 + j];
    }
}

template <int LR, int LC, int STRIDE_A, int STRIDE_B>
static __device__ __forceinline__ void i4v_compute(
        uint32_t (*sA)[I4V_KP][STRIDE_A], uint32_t (*sB)[I4V_KP][STRIDE_B], int buf,
        int rm, int cn, int32_t (*acc)[LC]) {
    constexpr int ACH = LR / 4;
    constexpr int BCH = LC / 4;
    #pragma unroll 4
    for (int kp = 0; kp < I4V_KP; ++kp) {
        uint32_t av[LR];
        #pragma unroll
        for (int c = 0; c < ACH; ++c) {
            const uint4 v = *reinterpret_cast<const uint4*>(&sA[buf][kp][rm + c * 4]);
            av[c * 4 + 0] = v.x; av[c * 4 + 1] = v.y; av[c * 4 + 2] = v.z; av[c * 4 + 3] = v.w;
        }
        uint32_t bv[LC];
        #pragma unroll
        for (int c = 0; c < BCH; ++c) {
            const uint4 v = *reinterpret_cast<const uint4*>(&sB[buf][kp][cn + c * 4]);
            bv[c * 4 + 0] = v.x; bv[c * 4 + 1] = v.y; bv[c * 4 + 2] = v.z; bv[c * 4 + 3] = v.w;
        }
        #pragma unroll
        for (int i = 0; i < LR; ++i) {
            #pragma unroll
            for (int j = 0; j < LC; ++j) {
                acc[i][j] = __builtin_amdgcn_sdot8(static_cast<int>(av[i]), static_cast<int>(bv[j]), acc[i][j], false);
            }
        }
    }
}

template <bool ALIGNED, int TILE_M, int TILE_N, int WAVES_M, int WAVES_N,
          int LR, int LC, int STRIDE_A, int STRIDE_B>
static __device__ __forceinline__ void i4v_body(
        const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
        uint32_t (*sA)[I4V_KP][STRIDE_A], uint32_t (*sB)[I4V_KP][STRIDE_B],
        int M, int N, int K, uint64_t group_m) {
    constexpr int RA = TILE_M * I4V_KP / 128;
    constexpr int RB = TILE_N * I4V_KP / 128;
    constexpr int WTM = TILE_M / WAVES_M;
    constexpr int WTN = TILE_N / WAVES_N;
    constexpr int LNC = WTN / LC;
    const int KB = K / 2;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave / WAVES_N;
    const int wave_n = wave % WAVES_N;
    const int lane_m = lane / LNC;
    const int lane_n = lane % LNC;
    const int rm = wave_m * WTM + lane_m * LR;
    const int cn = wave_n * WTN + lane_n * LC;

    int tile_m = 0, tile_n = 0;
    i4v_tile_coords<TILE_M, TILE_N>(static_cast<uint32_t>(group_m), tile_m, tile_n);

    int32_t acc[LR][LC];
    #pragma unroll
    for (int i = 0; i < LR; ++i)
        #pragma unroll
        for (int j = 0; j < LC; ++j) acc[i][j] = 0;

    uint32_t ra[RA], rb[RB];
    const int k_stages = (KB + I4V_BSTAGE - 1) / I4V_BSTAGE;

    i4v_load_tile<ALIGNED, TILE_M, STRIDE_A>(A, M, tile_m, KB, 0, tid, ra);
    i4v_load_tile<ALIGNED, TILE_N, STRIDE_B>(B, N, tile_n, KB, 0, tid, rb);
    i4v_store_tile<TILE_M, STRIDE_A>(sA, 0, tid, ra);
    i4v_store_tile<TILE_N, STRIDE_B>(sB, 0, tid, rb);
    __syncthreads();

    for (int ks = 0; ks + 1 < k_stages; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        i4v_load_tile<ALIGNED, TILE_M, STRIDE_A>(A, M, tile_m, KB, (ks + 1) * I4V_BSTAGE, tid, ra);
        i4v_load_tile<ALIGNED, TILE_N, STRIDE_B>(B, N, tile_n, KB, (ks + 1) * I4V_BSTAGE, tid, rb);
        i4v_compute<LR, LC, STRIDE_A, STRIDE_B>(sA, sB, cur, rm, cn, acc);
        i4v_store_tile<TILE_M, STRIDE_A>(sA, nxt, tid, ra);
        i4v_store_tile<TILE_N, STRIDE_B>(sB, nxt, tid, rb);
        __syncthreads();
    }
    i4v_compute<LR, LC, STRIDE_A, STRIDE_B>(sA, sB, (k_stages - 1) & 1, rm, cn, acc);

    #pragma unroll
    for (int i = 0; i < LR; ++i) {
        const int gm = tile_m + rm + i;
        if (gm < M) {
            int32_t* crow = C + static_cast<size_t>(gm) * N;
            #pragma unroll
            for (int j = 0; j < LC; ++j) {
                const int gn = tile_n + cn + j;
                if (gn < N) crow[gn] = acc[i][j];
            }
        }
    }
}

// --- exported kernels ------------------------------------------------------

extern "C" __global__ __launch_bounds__(128)
void i4v_ctrl_kernel(const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
                     uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m) {
    __shared__ __align__(16) uint32_t sA[2][I4V_KP][68];
    __shared__ __align__(16) uint32_t sB[2][I4V_KP][68];
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    if ((K & 31) == 0)
        i4v_body<true, 64, 64, 2, 2, 4, 8, 68, 68>(A, B, C, sA, sB, M, N, K, group_m);
    else
        i4v_body<false, 64, 64, 2, 2, 4, 8, 68, 68>(A, B, C, sA, sB, M, N, K, group_m);
}

extern "C" __global__ __launch_bounds__(128)
void i4v_stride64_kernel(const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
                         uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m) {
    __shared__ __align__(16) uint32_t sA[2][I4V_KP][64];
    __shared__ __align__(16) uint32_t sB[2][I4V_KP][64];
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    if ((K & 31) == 0)
        i4v_body<true, 64, 64, 2, 2, 4, 8, 64, 64>(A, B, C, sA, sB, M, N, K, group_m);
    else
        i4v_body<false, 64, 64, 2, 2, 4, 8, 64, 64>(A, B, C, sA, sB, M, N, K, group_m);
}

extern "C" __global__ __launch_bounds__(128)
void i4v_8x4_kernel(const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
                    uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m) {
    __shared__ __align__(16) uint32_t sA[2][I4V_KP][68];
    __shared__ __align__(16) uint32_t sB[2][I4V_KP][68];
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    if ((K & 31) == 0)
        i4v_body<true, 64, 64, 2, 2, 8, 4, 68, 68>(A, B, C, sA, sB, M, N, K, group_m);
    else
        i4v_body<false, 64, 64, 2, 2, 8, 4, 68, 68>(A, B, C, sA, sB, M, N, K, group_m);
}

extern "C" __global__ __launch_bounds__(128)
void i4v_4x1_kernel(const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
                    uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m) {
    __shared__ __align__(16) uint32_t sA[2][I4V_KP][132];
    __shared__ __align__(16) uint32_t sB[2][I4V_KP][36];
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    if ((K & 31) == 0)
        i4v_body<true, 128, 32, 4, 1, 4, 8, 132, 36>(A, B, C, sA, sB, M, N, K, group_m);
    else
        i4v_body<false, 128, 32, 4, 1, 4, 8, 132, 36>(A, B, C, sA, sB, M, N, K, group_m);
}

extern "C" __global__ __launch_bounds__(128)
void i4v_1x4_kernel(const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
                    uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m) {
    __shared__ __align__(16) uint32_t sA[2][I4V_KP][36];
    __shared__ __align__(16) uint32_t sB[2][I4V_KP][132];
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    if ((K & 31) == 0)
        i4v_body<true, 32, 128, 1, 4, 4, 8, 36, 132>(A, B, C, sA, sB, M, N, K, group_m);
    else
        i4v_body<false, 32, 128, 1, 4, 4, 8, 36, 132>(A, B, C, sA, sB, M, N, K, group_m);
}

extern "C" __global__ __launch_bounds__(128)
void i4v_8x8_kernel(const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
                    uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m) {
    __shared__ __align__(16) uint32_t sA[2][I4V_KP][68];
    __shared__ __align__(16) uint32_t sB[2][I4V_KP][132];
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    if ((K & 31) == 0)
        i4v_body<true, 64, 128, 1, 4, 8, 8, 68, 132>(A, B, C, sA, sB, M, N, K, group_m);
    else
        i4v_body<false, 64, 128, 1, 4, 8, 8, 68, 132>(A, B, C, sA, sB, M, N, K, group_m);
}
