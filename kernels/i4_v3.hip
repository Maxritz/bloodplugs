// SCMU v3 INT4 fast-path prototypes (isolated experiment suite).
//
// Derived from the agent prototypes (temp test6.hip / fastc8.hip) and the
// SCMU v2 frozen kernels. All kernels here are INT4 NT GEMM C[m,n]=A[m,k]@B[n,k]^T
// with 8x8 lane fragments (64 int32 accumulators/lane), 64x128 tile (1x4 waves,
// 128 threads) or 128x128 cluster (2x4 waves, 256 threads), BK=128, LDS strides
// 68/132 (or 132/132).
//
// FAST PATH CONTRACT (8x8 kernels): caller must guarantee
//   M % 64 == 0, N % 128 == 0, K % 128 == 0, 16-byte aligned A/B/C rows.
// Under that contract the staging loads are unguarded full-tile loads and the
// epilogue is 2 x 16-byte vector stores per row (N%128==0). The generic
// guarded kernel (i4v2_base_kernel / gemm_nt_i4_8x8_kernel) remains the
// fallback for all other shapes.
//
// Variants:
//   i4v3_fast16_kernel         : fast load + full KP unroll 16, lb(128)
//   i4v3_fast16_o2_kernel      : + outer stage loop unrolled by 2, lb(128)
//   i4v3_fast16_o2_lb5_kernel  : same with __launch_bounds__(128,5) (V<=192 gate)
//   i4v3_fast16_o2_dlc_kernel  : lb5 + C stores with DLC=1 (L2 bypass)
//   i4v3_fast16_o2_slcdlc_kernel: lb5 + C stores with SLC=1,DLC=1 (Hit No Allocate)
//   i4v3_fastc8_kernel         : fast 8-wave 128x128 cluster, UNROLL4, lb(256)
//   i4v3_fastc8_u16_kernel     : fast cluster, full KP unroll 16
//   i4v3_fastc8_dlc_kernel     : fast cluster + DLC stores
//   i4v3_fastc8_remap_kernel   : fast cluster + staging thread->chunk remap (design B)

#include <hip/hip_runtime.h>
#include <stdint.h>

typedef int v4i32 __attribute__((ext_vector_type(4)));

// 16-byte global stores with explicit L2 cache policy (RDNA2 ISA GLC/DLC/SLC).
static __device__ __forceinline__ void i4v3_st4_dlc(int32_t* p, const v4i32& v) {
    uint64_t a = reinterpret_cast<uint64_t>(p);
    asm volatile("global_store_dwordx4 %0, %1, off dlc" :: "v"(a), "v"(v) : "memory");
}
static __device__ __forceinline__ void i4v3_st4_slc_dlc(int32_t* p, const v4i32& v) {
    uint64_t a = reinterpret_cast<uint64_t>(p);
    asm volatile("global_store_dwordx4 %0, %1, off slc dlc" :: "v"(a), "v"(v) : "memory");
}

template <int MODE>
static __device__ __forceinline__ void i4v3_store_vec(int32_t* p, const v4i32& v) {
    if (MODE == 1) i4v3_st4_dlc(p, v);
    else if (MODE == 2) i4v3_st4_slc_dlc(p, v);
    else *reinterpret_cast<v4i32*>(p) = v;
}

template <int TILE_M, int TILE_N>
static __device__ __forceinline__ void i4v3_tile_coords(uint32_t group_m, int& tile_m, int& tile_n) {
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

// Full-tile unguarded loader: TILE rows x 16 dwords (BK=128), NT threads.
template <int TILE, int NT>
static __device__ __forceinline__ void i4v3_load_full(
        const int8_t* base, int row_base, int Kbytes, int b0, int tid, uint32_t* r) {
    constexpr int CPR = 4;
    constexpr int ITERS = TILE * CPR / NT;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int c = tid + it * NT;
        const int row = c / CPR;
        const int kp0 = (c % CPR) * 4;
        const int8_t* rp = base + static_cast<size_t>(row_base + row) * Kbytes + b0 + kp0 * 4;
        const uint4 v = *reinterpret_cast<const uint4*>(rp);
        r[it * 4 + 0] = v.x; r[it * 4 + 1] = v.y; r[it * 4 + 2] = v.z; r[it * 4 + 3] = v.w;
    }
}

template <int TILE, int NT, int ST>
static __device__ __forceinline__ void i4v3_store_full(
        uint32_t (*s)[16][ST], int buf, int tid, const uint32_t* r) {
    constexpr int CPR = 4;
    constexpr int ITERS = TILE * CPR / NT;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int c = tid + it * NT;
        const int row = c / CPR;
        const int kp0 = (c % CPR) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[buf][kp0 + j][row] = r[it * 4 + j];
    }
}

template <int BUF, int TILE, int NT, int ST>
static __device__ __forceinline__ void i4v3_store_full_c(
        uint32_t (*s)[16][ST], int tid, const uint32_t* r) {
    constexpr int CPR = 4;
    constexpr int ITERS = TILE * CPR / NT;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int c = tid + it * NT;
        const int row = c / CPR;
        const int kp0 = (c % CPR) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[BUF][kp0 + j][row] = r[it * 4 + j];
    }
}

// 8x8 compute: 16 kp per BK=128 stage, LR=LC=8.
template <int UNROLL>
static __device__ __forceinline__ void i4v3_compute_8x8(
        uint32_t (*sA)[16][68], uint32_t (*sB)[16][132], int buf, int rm, int cn, int32_t (*acc)[8]) {
    #pragma unroll (UNROLL)
    for (int kp = 0; kp < 16; ++kp) {
        uint32_t av[8], bv[8];
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 v = *reinterpret_cast<const uint4*>(&sA[buf][kp][rm + c * 4]);
            av[c * 4 + 0] = v.x; av[c * 4 + 1] = v.y; av[c * 4 + 2] = v.z; av[c * 4 + 3] = v.w;
        }
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 v = *reinterpret_cast<const uint4*>(&sB[buf][kp][cn + c * 4]);
            bv[c * 4 + 0] = v.x; bv[c * 4 + 1] = v.y; bv[c * 4 + 2] = v.z; bv[c * 4 + 3] = v.w;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[i][j] = __builtin_amdgcn_sdot8(static_cast<int>(av[i]), static_cast<int>(bv[j]), acc[i][j], false);
    }
}

template <int UNROLL, bool OUTER2, int STORE_MODE>
static __device__ __forceinline__ void i4v3_body_8x8(
        const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
        uint32_t (*sA)[16][68], uint32_t (*sB)[16][132], int N, int K, int tile_m, int tile_n) {
    const int KB = K / 2;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int lane_m = lane >> 2;
    const int lane_n = lane & 3;
    const int rm = lane_m * 8;
    const int cn = (tid >> 5) * 32 + lane_n * 8;

    int32_t acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;

    uint32_t ra[8], rb[16];
    const int k_stages = K / 128;

    i4v3_load_full<64, 128>(A, tile_m, KB, 0, tid, ra);
    i4v3_load_full<128, 128>(B, tile_n, KB, 0, tid, rb);
    i4v3_store_full<64, 128, 68>(sA, 0, tid, ra);
    i4v3_store_full<128, 128, 132>(sB, 0, tid, rb);
    __syncthreads();

    if (OUTER2) {
        int ks = 0;
        for (; ks + 2 < k_stages; ks += 2) {
            i4v3_load_full<64, 128>(A, tile_m, KB, (ks + 1) * 64, tid, ra);
            i4v3_load_full<128, 128>(B, tile_n, KB, (ks + 1) * 64, tid, rb);
            i4v3_compute_8x8<UNROLL>(sA, sB, 0, rm, cn, acc);
            i4v3_store_full_c<1, 128, 128, 132>(sB, tid, rb);
            i4v3_store_full_c<1, 64, 128, 68>(sA, tid, ra);
            __syncthreads();
            i4v3_load_full<64, 128>(A, tile_m, KB, (ks + 2) * 64, tid, ra);
            i4v3_load_full<128, 128>(B, tile_n, KB, (ks + 2) * 64, tid, rb);
            i4v3_compute_8x8<UNROLL>(sA, sB, 1, rm, cn, acc);
            i4v3_store_full_c<0, 128, 128, 132>(sB, tid, rb);
            i4v3_store_full_c<0, 64, 128, 68>(sA, tid, ra);
            __syncthreads();
        }
        for (; ks + 1 < k_stages; ++ks) {
            const int cur = ks & 1, nxt = cur ^ 1;
            i4v3_load_full<64, 128>(A, tile_m, KB, (ks + 1) * 64, tid, ra);
            i4v3_load_full<128, 128>(B, tile_n, KB, (ks + 1) * 64, tid, rb);
            i4v3_compute_8x8<UNROLL>(sA, sB, cur, rm, cn, acc);
            i4v3_store_full<128, 128, 132>(sB, nxt, tid, rb);
            i4v3_store_full<64, 128, 68>(sA, nxt, tid, ra);
            __syncthreads();
        }
        i4v3_compute_8x8<UNROLL>(sA, sB, (k_stages - 1) & 1, rm, cn, acc);
    } else {
        for (int ks = 0; ks + 1 < k_stages; ++ks) {
            const int cur = ks & 1, nxt = cur ^ 1;
            i4v3_load_full<64, 128>(A, tile_m, KB, (ks + 1) * 64, tid, ra);
            i4v3_load_full<128, 128>(B, tile_n, KB, (ks + 1) * 64, tid, rb);
            i4v3_compute_8x8<UNROLL>(sA, sB, cur, rm, cn, acc);
            i4v3_store_full<128, 128, 132>(sB, nxt, tid, rb);
            i4v3_store_full<64, 128, 68>(sA, nxt, tid, ra);
            __syncthreads();
        }
        i4v3_compute_8x8<UNROLL>(sA, sB, (k_stages - 1) & 1, rm, cn, acc);
    }

    // Fast epilogue: N % 128 == 0, M % 64 == 0 guaranteed by caller.
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int32_t* prow = C + static_cast<size_t>(tile_m + rm + i) * N + tile_n + cn;
        const v4i32 v0 = {acc[i][0], acc[i][1], acc[i][2], acc[i][3]};
        const v4i32 v1 = {acc[i][4], acc[i][5], acc[i][6], acc[i][7]};
        i4v3_store_vec<STORE_MODE>(prow, v0);
        i4v3_store_vec<STORE_MODE>(prow + 4, v1);
    }
}

#define I4V3_FAST_KERNEL(NAME, UNROLL, OUTER2, MODE, LB)                                      \
extern "C" __global__ __launch_bounds__ LB                                                    \
void NAME(const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C, \
          uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m) {                       \
    __shared__ __align__(16) uint32_t sA[2][16][68];                                          \
    __shared__ __align__(16) uint32_t sB[2][16][132];                                         \
    const int N = static_cast<int>(N64), K = static_cast<int>(K64);                           \
    int tile_m = 0, tile_n = 0;                                                               \
    i4v3_tile_coords<64, 128>(static_cast<uint32_t>(group_m), tile_m, tile_n);                \
    i4v3_body_8x8<UNROLL, OUTER2, MODE>(A, B, C, sA, sB, N, K, tile_m, tile_n);               \
}

I4V3_FAST_KERNEL(i4v3_fast16_kernel,          16, false, 0, (128))
I4V3_FAST_KERNEL(i4v3_fast16_lb5_kernel,      16, false, 0, (128, 5))
I4V3_FAST_KERNEL(i4v3_fast16_o2_kernel,       16, true,  0, (128))
I4V3_FAST_KERNEL(i4v3_fast16_o2_lb5_kernel,   16, true,  0, (128, 5))
I4V3_FAST_KERNEL(i4v3_fast16_o2_dlc_kernel,   16, true,  1, (128, 5))
I4V3_FAST_KERNEL(i4v3_fast16_o2_slcdlc_kernel,16, true,  2, (128, 5))

// ---------------------------------------------------------------------------
// Fast 8-wave 128x128 cluster (2x4 waves, 256 threads). LDS 2x16x132 for A
// and B = 33,792 B. Fast path assumes K % 128 == 0; M/N may be ragged (rows
// clamped for loads, stores guarded; vector stores when N%4==0 and in bounds).
// ---------------------------------------------------------------------------
template <int UNROLL>
static __device__ __forceinline__ void i4v3_compute_c8(
        uint32_t (*sA)[16][132], uint32_t (*sB)[16][132], int buf, int rm, int cn, int32_t (*acc)[8]) {
    #pragma unroll (UNROLL)
    for (int kp = 0; kp < 16; ++kp) {
        uint32_t av[8], bv[8];
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 v = *reinterpret_cast<const uint4*>(&sA[buf][kp][rm + c * 4]);
            av[c * 4 + 0] = v.x; av[c * 4 + 1] = v.y; av[c * 4 + 2] = v.z; av[c * 4 + 3] = v.w;
        }
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 v = *reinterpret_cast<const uint4*>(&sB[buf][kp][cn + c * 4]);
            bv[c * 4 + 0] = v.x; bv[c * 4 + 1] = v.y; bv[c * 4 + 2] = v.z; bv[c * 4 + 3] = v.w;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[i][j] = __builtin_amdgcn_sdot8(static_cast<int>(av[i]), static_cast<int>(bv[j]), acc[i][j], false);
    }
}

template <int UNROLL, int STORE_MODE, bool OUTER2=false>
static __device__ __forceinline__ void i4v3_fastc8_body(
        const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
        uint32_t (*sA)[16][132], uint32_t (*sB)[16][132], int M, int N, int K, uint64_t group_m) {
    constexpr int TILE_M = 128, TILE_N = 128, NT = 256, WAVES_N = 4;
    const int KB = K / 2;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave / WAVES_N;
    const int wave_n = wave % WAVES_N;
    const int lane_m = lane >> 2;
    const int lane_n = lane & 3;
    const int rm = wave_m * 64 + lane_m * 8;
    const int cn = wave_n * 32 + lane_n * 8;
    const int r0 = tid >> 2;              // 0..63
    const int kp0 = (tid & 3) * 4;

    int tile_m = 0, tile_n = 0;
    i4v3_tile_coords<TILE_M, TILE_N>(static_cast<uint32_t>(group_m), tile_m, tile_n);

    int32_t acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;

    const int8_t* pA[2];
    const int8_t* pB[2];
    int rA0 = tile_m + r0;        int rA1 = tile_m + r0 + 64;
    int rB0 = tile_n + r0;        int rB1 = tile_n + r0 + 64;
    if (rA0 >= M) rA0 = M - 1;
    if (rA1 >= M) rA1 = M - 1;
    if (rB0 >= N) rB0 = N - 1;
    if (rB1 >= N) rB1 = N - 1;
    pA[0] = A + static_cast<size_t>(rA0) * KB + kp0 * 4;
    pA[1] = A + static_cast<size_t>(rA1) * KB + kp0 * 4;
    pB[0] = B + static_cast<size_t>(rB0) * KB + kp0 * 4;
    pB[1] = B + static_cast<size_t>(rB1) * KB + kp0 * 4;

    uint32_t ra[8], rb[8];
    const int k_stages = KB / 64;
    auto load_stage = [&](int ks) {
        const int off = ks * 64;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const uint4 v = *reinterpret_cast<const uint4*>(pA[it] + off);
            ra[it * 4 + 0] = v.x; ra[it * 4 + 1] = v.y; ra[it * 4 + 2] = v.z; ra[it * 4 + 3] = v.w;
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const uint4 v = *reinterpret_cast<const uint4*>(pB[it] + off);
            rb[it * 4 + 0] = v.x; rb[it * 4 + 1] = v.y; rb[it * 4 + 2] = v.z; rb[it * 4 + 3] = v.w;
        }
    };
    auto store_stage = [&](int buf) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int row = r0 + it * 64;
            #pragma unroll
            for (int j = 0; j < 4; ++j) sA[buf][kp0 + j][row] = ra[it * 4 + j];
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int row = r0 + it * 64;
            #pragma unroll
            for (int j = 0; j < 4; ++j) sB[buf][kp0 + j][row] = rb[it * 4 + j];
        }
    };

    load_stage(0); store_stage(0); __syncthreads();
    if (OUTER2) {
        int ks = 0;
        for (; ks + 2 < k_stages; ks += 2) {
            load_stage(ks + 1);
            i4v3_compute_c8<UNROLL>(sA, sB, 0, rm, cn, acc);
            store_stage(1);
            __syncthreads();
            load_stage(ks + 2);
            i4v3_compute_c8<UNROLL>(sA, sB, 1, rm, cn, acc);
            store_stage(0);
            __syncthreads();
        }
        for (; ks + 1 < k_stages; ++ks) {
            const int cur = ks & 1;
            load_stage(ks + 1);
            i4v3_compute_c8<UNROLL>(sA, sB, cur, rm, cn, acc);
            store_stage(cur ^ 1);
            __syncthreads();
        }
    } else {
        for (int ks = 0; ks + 1 < k_stages; ++ks) {
            const int cur = ks & 1;
            load_stage(ks + 1);
            i4v3_compute_c8<UNROLL>(sA, sB, cur, rm, cn, acc);
            store_stage(cur ^ 1);
            __syncthreads();
        }
    }
    i4v3_compute_c8<UNROLL>(sA, sB, (k_stages - 1) & 1, rm, cn, acc);

    const bool vec_ok = ((N & 3) == 0) && (tile_n + cn + 8 <= N);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int gm = tile_m + rm + i;
        if (gm < M) {
            int32_t* crow = C + static_cast<size_t>(gm) * N + tile_n + cn;
            if (vec_ok) {
                const v4i32 v0 = {acc[i][0], acc[i][1], acc[i][2], acc[i][3]};
                const v4i32 v1 = {acc[i][4], acc[i][5], acc[i][6], acc[i][7]};
                i4v3_store_vec<STORE_MODE>(crow, v0);
                i4v3_store_vec<STORE_MODE>(crow + 4, v1);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int gn = tile_n + cn + j;
                    if (gn < N) crow[j] = acc[i][j];
                }
            }
        }
    }
}

#define I4V3_FASTC8_KERNEL(NAME, UNROLL, MODE, O2)                                            \
extern "C" __global__ __launch_bounds__(256)                                                  \
void NAME(const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C, \
          uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m) {                       \
    __shared__ __align__(16) uint32_t sA[2][16][132];                                         \
    __shared__ __align__(16) uint32_t sB[2][16][132];                                         \
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64); \
    i4v3_fastc8_body<UNROLL, MODE, O2>(A, B, C, sA, sB, M, N, K, group_m);                    \
}

I4V3_FASTC8_KERNEL(i4v3_fastc8_kernel,          4, 0, false)
I4V3_FASTC8_KERNEL(i4v3_fastc8_u8_kernel,       8, 0, false)
I4V3_FASTC8_KERNEL(i4v3_fastc8_o2_kernel,       4, 0, true)
I4V3_FASTC8_KERNEL(i4v3_fastc8_o2_u8_kernel,    8, 0, true)
I4V3_FASTC8_KERNEL(i4v3_fastc8_u16_kernel,     16, 0, false)
I4V3_FASTC8_KERNEL(i4v3_fastc8_dlc_kernel,      4, 1, false)
