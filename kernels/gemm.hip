// RDNA2 (gfx1031 / Navi 22) GEMM kernels built on the VOP3P dot-product family.
//
// RDNA2 has no WMMA/MFMA. The VALU dot instructions are the matrix engine:
//   v_dot2_f32_f16 : D.f32 = a.f16[0]*b.f16[0] + a.f16[1]*b.f16[1] + D.f32   (2 MACs)
//   v_dot4_i32_i8  : D.i32 = sum_{i=0..3} a.i8[i]*b.i8[i] + D.i32            (4 MACs, exact)
//   v_dot8_i32_i4  : D.i32 = sum_{i=0..7} a.i4[i]*b.i4[i] + D.i32            (8 MACs, exact)
//
// Layouts (NT): C[M,N] = A[M,K] @ B[N,K]^T, all row-major.
//   f16:  A,B fp16 [M|N,K]          -> C fp32 [M,N]
//   i8 :  A,B int8 [M|N,K]          -> C i32  [M,N]
//   i4 :  A,B packed signed nibbles [M|N,K/2], low nibble first, K % 8 == 0 -> C i32
//
// Tile: 64x64 per block, 128 threads = 4 wave32 (2x2 waves of 32x32).
// Per lane: 4 rows x 8 cols = 32 accumulators; lane grid 8(M) x 4(N) per wave.
// K stage: 64 bytes per row (BK=32 fp16 elements, 64 int8, 64 packed int4).
// LDS holds two buffers (double-buffered) as packed dwords in [kp][row] layout
// with stride 68 dwords: a multiple of 4 dwords so every per-lane fragment read
// is a 16-byte aligned ds_read_b128, and 68 mod 32 spreads banks across the 8
// lane-row chunks with no conflicts.
//
// Software pipeline (no async global->LDS copy on gfx1031):
//   prologue: stage 0 -> LDS buf 0; barrier
//   for ks in 0 .. stages-2:
//       issue global loads of stage ks+1 into VGPRs
//       compute stage ks from LDS buf[ks&1]   (32 dots per k-step)
//       write the staged VGPRs to LDS buf[(ks+1)&1]
//       one barrier
//   epilogue: compute the last stage
//
// Infinity Cache (96 MiB on gfx1031): the host tiles the grid with a swizzled
// rasterisation order (group_m M-tiles per N column) so concurrently running
// blocks share A rows / B columns, and sizes the working set so A+B+C stays
// inside the 96 MiB L3.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#define BM 64
#define BN 64
#define STRIDE 68        // dwords per kp row in LDS

#define F16_BK 32
#define F16_KP (F16_BK / 2)     // 16 k-pairs (2 elements per dot)
#define I8_BK 64
#define I8_KP (I8_BK / 4)       // 16 k-quads (4 elements per dot)
#define I4_BK 128
#define I4_KP (I4_BK / 8)       // 16 k-octets (8 elements per dot), 64 B/row/stage
#define C1_BK 64                // coop1 experiment keeps the original 64-element stage
#define C1_KP (C1_BK / 8)       // 8 k-octets

static __device__ __forceinline__ __half2 as_h2(uint32_t v) {
    return *reinterpret_cast<__half2*>(&v);
}

// Load a packed half2 (two fp16 at idx, idx+1) from a K-contiguous row.
static __device__ __forceinline__ uint32_t load_h2(const __half* row, int idx, int K) {
    if (idx + 1 < K) {
        if ((reinterpret_cast<uintptr_t>(row + idx) & 3u) == 0u) {
            return *reinterpret_cast<const uint32_t*>(row + idx);
        }
        uint16_t lo = *reinterpret_cast<const uint16_t*>(row + idx);
        uint16_t hi = *reinterpret_cast<const uint16_t*>(row + idx + 1);
        return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
    if (idx < K) {
        uint16_t lo = *reinterpret_cast<const uint16_t*>(row + idx);
        return static_cast<uint32_t>(lo);
    }
    return 0u;
}

// Load a packed 4-byte dword at byte offset idx from a K-byte row (zero padded).
static __device__ __forceinline__ uint32_t load_b4(const int8_t* row, int idx, int K) {
    if (idx + 3 < K) {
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
        if (idx + t < K) b[t] = static_cast<uint8_t>(row[idx + t]);
    }
    return v;
}

// Cache-aware tile swizzle: consecutive blocks walk a column of `group_m`
// M-tiles at the same N-tile (reusing B's K-strip) before moving to the next
// N-tile. Keeps the active A/B strips resident in L2 / Infinity Cache.
static __device__ __forceinline__ void tile_coords(uint32_t group_m, int& tile_m, int& tile_n) {
    uint32_t pid = blockIdx.x + blockIdx.y * gridDim.x;
    uint32_t gm = group_m;
    if (gm == 0u) {
        tile_n = static_cast<int>(blockIdx.x) * BN;
        tile_m = static_cast<int>(blockIdx.y) * BM;
        return;
    }
    if (gm > gridDim.y) gm = gridDim.y;
    uint32_t group_size = gm * gridDim.x;
    uint32_t group_id = pid / group_size;
    uint32_t first_m = group_id * gm;
    uint32_t group_m_actual = gridDim.y - first_m;
    if (group_m_actual > gm) group_m_actual = gm;
    uint32_t in_group = pid - group_id * group_size;
    uint32_t tm = first_m + (in_group % group_m_actual);
    uint32_t tn = in_group / group_m_actual;
    tile_m = static_cast<int>(tm) * BM;
    tile_n = static_cast<int>(tn) * BN;
}

// ===========================================================================
// fp16  C[M,N] f32 = A[M,K] f16 @ B[N,K]^T   (v_dot2_f32_f16)
// ===========================================================================
// A thread owns 2 chunks of 4 dwords per matrix: chunk c -> row c>>2, kp0=(c&3)*4.
template <bool ALIGNED>
static __device__ __forceinline__ void load_stage_f16(
        const __half* A, const __half* B, int M, int N, int K,
        int tile_m, int tile_n, int k0, int tid, uint32_t* ra, uint32_t* rb) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int c = tid + it * 128;
        const int row = c >> 2;
        const int kp0 = (c & 3) * 4;
        const int kk = k0 + kp0 * 2;
        uint4 va = make_uint4(0u, 0u, 0u, 0u);
        uint4 vb = make_uint4(0u, 0u, 0u, 0u);
        if (tile_m + row < M) {
            const __half* ar = A + static_cast<size_t>(tile_m + row) * K;
            if (ALIGNED && kk + 8 <= K) {
                va = *reinterpret_cast<const uint4*>(ar + kk);
            } else {
                va.x = load_h2(ar, kk, K);     va.y = load_h2(ar, kk + 2, K);
                va.z = load_h2(ar, kk + 4, K); va.w = load_h2(ar, kk + 6, K);
            }
        }
        if (tile_n + row < N) {
            const __half* br = B + static_cast<size_t>(tile_n + row) * K;
            if (ALIGNED && kk + 8 <= K) {
                vb = *reinterpret_cast<const uint4*>(br + kk);
            } else {
                vb.x = load_h2(br, kk, K);     vb.y = load_h2(br, kk + 2, K);
                vb.z = load_h2(br, kk + 4, K); vb.w = load_h2(br, kk + 6, K);
            }
        }
        ra[it * 4 + 0] = va.x; ra[it * 4 + 1] = va.y; ra[it * 4 + 2] = va.z; ra[it * 4 + 3] = va.w;
        rb[it * 4 + 0] = vb.x; rb[it * 4 + 1] = vb.y; rb[it * 4 + 2] = vb.z; rb[it * 4 + 3] = vb.w;
    }
}

static __device__ __forceinline__ void store_lds_f16(
        uint32_t (*sA)[F16_KP][STRIDE], uint32_t (*sB)[F16_KP][STRIDE], int buf,
        int tid, const uint32_t* ra, const uint32_t* rb) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int c = tid + it * 128;
        const int row = c >> 2;
        const int kp0 = (c & 3) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sA[buf][kp0 + j][row] = ra[it * 4 + j];
            sB[buf][kp0 + j][row] = rb[it * 4 + j];
        }
    }
}

static __device__ __forceinline__ void compute_f16(
        uint32_t (*sA)[F16_KP][STRIDE], uint32_t (*sB)[F16_KP][STRIDE], int buf,
        int rm, int cn, float (*acc)[8]) {
    #pragma unroll 4
    for (int kp = 0; kp < F16_KP; ++kp) {
        const uint4 a4 = *reinterpret_cast<const uint4*>(&sA[buf][kp][rm]);
        const uint4 b0 = *reinterpret_cast<const uint4*>(&sB[buf][kp][cn]);
        const uint4 b1 = *reinterpret_cast<const uint4*>(&sB[buf][kp][cn + 4]);
        const uint32_t av[4] = {a4.x, a4.y, a4.z, a4.w};
        const uint32_t bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[i][j] = __builtin_amdgcn_fdot2(as_h2(av[i]), as_h2(bv[j]), acc[i][j], false);
            }
        }
    }
}

template <bool ALIGNED>
static __device__ __forceinline__ void gemm_nt_f16_body(
        const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C,
        uint32_t (*sA)[F16_KP][STRIDE], uint32_t (*sB)[F16_KP][STRIDE],
        int M, int N, int K, uint64_t group_m) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave & 1;
    const int wave_n = wave >> 1;
    const int lane_m = lane >> 2;          // 0..7
    const int lane_n = lane & 3;           // 0..3
    const int rm = wave_m * 32 + lane_m * 4;
    const int cn = wave_n * 32 + lane_n * 8;

    int tile_m = 0, tile_n = 0;
    tile_coords(static_cast<uint32_t>(group_m), tile_m, tile_n);

    float acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    uint32_t ra[8], rb[8];
    const int k_stages = (K + F16_BK - 1) / F16_BK;

    load_stage_f16<ALIGNED>(A, B, M, N, K, tile_m, tile_n, 0, tid, ra, rb);
    store_lds_f16(sA, sB, 0, tid, ra, rb);
    __syncthreads();

    for (int ks = 0; ks + 1 < k_stages; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        load_stage_f16<ALIGNED>(A, B, M, N, K, tile_m, tile_n, (ks + 1) * F16_BK, tid, ra, rb);
        compute_f16(sA, sB, cur, rm, cn, acc);
        store_lds_f16(sA, sB, nxt, tid, ra, rb);
        __syncthreads();
    }
    compute_f16(sA, sB, (k_stages - 1) & 1, rm, cn, acc);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = tile_m + rm + i;
        if (gm < M) {
            float* crow = C + static_cast<size_t>(gm) * N;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int gn = tile_n + cn + j;
                if (gn < N) crow[gn] = acc[i][j];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void gemm_nt_f16_kernel(const __half* __restrict__ A,
                        const __half* __restrict__ B,
                        float* __restrict__ C,
                        uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m) {
    __shared__ __align__(16) uint32_t sA[2][F16_KP][STRIDE];
    __shared__ __align__(16) uint32_t sB[2][F16_KP][STRIDE];
    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    const int K = static_cast<int>(K64);
    if ((K & 7) == 0) {
        gemm_nt_f16_body<true>(A, B, C, sA, sB, M, N, K, group_m);
    } else {
        gemm_nt_f16_body<false>(A, B, C, sA, sB, M, N, K, group_m);
    }
}

// ===========================================================================
// int8  C[M,N] i32 = A[M,K] i8 @ B[N,K]^T   (v_dot4_i32_i8, exact)
// ===========================================================================
// BK=64 bytes: a thread owns 2 chunks of 4 dwords per matrix:
// chunk c -> row c>>2, kp0=(c&3)*4.
template <bool ALIGNED>
static __device__ __forceinline__ void load_stage_i8(
        const int8_t* A, const int8_t* B, int M, int N, int K,
        int tile_m, int tile_n, int k0, int tid, uint32_t* ra, uint32_t* rb) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int c = tid + it * 128;
        const int row = c >> 2;
        const int kp0 = (c & 3) * 4;
        const int kk = k0 + kp0 * 4;
        uint4 va = make_uint4(0u, 0u, 0u, 0u);
        uint4 vb = make_uint4(0u, 0u, 0u, 0u);
        if (tile_m + row < M) {
            const int8_t* ar = A + static_cast<size_t>(tile_m + row) * K;
            if (ALIGNED && kk + 16 <= K) {
                va = *reinterpret_cast<const uint4*>(ar + kk);
            } else {
                va.x = load_b4(ar, kk, K);     va.y = load_b4(ar, kk + 4, K);
                va.z = load_b4(ar, kk + 8, K); va.w = load_b4(ar, kk + 12, K);
            }
        }
        if (tile_n + row < N) {
            const int8_t* br = B + static_cast<size_t>(tile_n + row) * K;
            if (ALIGNED && kk + 16 <= K) {
                vb = *reinterpret_cast<const uint4*>(br + kk);
            } else {
                vb.x = load_b4(br, kk, K);     vb.y = load_b4(br, kk + 4, K);
                vb.z = load_b4(br, kk + 8, K); vb.w = load_b4(br, kk + 12, K);
            }
        }
        ra[it * 4 + 0] = va.x; ra[it * 4 + 1] = va.y; ra[it * 4 + 2] = va.z; ra[it * 4 + 3] = va.w;
        rb[it * 4 + 0] = vb.x; rb[it * 4 + 1] = vb.y; rb[it * 4 + 2] = vb.z; rb[it * 4 + 3] = vb.w;
    }
}

static __device__ __forceinline__ void store_lds_i8(
        uint32_t (*sA)[I8_KP][STRIDE], uint32_t (*sB)[I8_KP][STRIDE], int buf,
        int tid, const uint32_t* ra, const uint32_t* rb) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int c = tid + it * 128;
        const int row = c >> 2;
        const int kp0 = (c & 3) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sA[buf][kp0 + j][row] = ra[it * 4 + j];
            sB[buf][kp0 + j][row] = rb[it * 4 + j];
        }
    }
}

static __device__ __forceinline__ void compute_i8(
        uint32_t (*sA)[I8_KP][STRIDE], uint32_t (*sB)[I8_KP][STRIDE], int buf,
        int rm, int cn, int32_t (*acc)[8]) {
    #pragma unroll 4
    for (int kp = 0; kp < I8_KP; ++kp) {
        const uint4 a4 = *reinterpret_cast<const uint4*>(&sA[buf][kp][rm]);
        const uint4 b0 = *reinterpret_cast<const uint4*>(&sB[buf][kp][cn]);
        const uint4 b1 = *reinterpret_cast<const uint4*>(&sB[buf][kp][cn + 4]);
        const uint32_t av[4] = {a4.x, a4.y, a4.z, a4.w};
        const uint32_t bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[i][j] = __builtin_amdgcn_sdot4(static_cast<int>(av[i]), static_cast<int>(bv[j]), acc[i][j], false);
            }
        }
    }
}

template <bool ALIGNED>
static __device__ __forceinline__ void gemm_nt_i8_body(
        const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
        uint32_t (*sA)[I8_KP][STRIDE], uint32_t (*sB)[I8_KP][STRIDE],
        int M, int N, int K, uint64_t group_m) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave & 1;
    const int wave_n = wave >> 1;
    const int lane_m = lane >> 2;
    const int lane_n = lane & 3;
    const int rm = wave_m * 32 + lane_m * 4;
    const int cn = wave_n * 32 + lane_n * 8;

    int tile_m = 0, tile_n = 0;
    tile_coords(static_cast<uint32_t>(group_m), tile_m, tile_n);

    int32_t acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;

    uint32_t ra[8], rb[8];
    const int k_stages = (K + I8_BK - 1) / I8_BK;

    load_stage_i8<ALIGNED>(A, B, M, N, K, tile_m, tile_n, 0, tid, ra, rb);
    store_lds_i8(sA, sB, 0, tid, ra, rb);
    __syncthreads();

    for (int ks = 0; ks + 1 < k_stages; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        load_stage_i8<ALIGNED>(A, B, M, N, K, tile_m, tile_n, (ks + 1) * I8_BK, tid, ra, rb);
        compute_i8(sA, sB, cur, rm, cn, acc);
        store_lds_i8(sA, sB, nxt, tid, ra, rb);
        __syncthreads();
    }
    compute_i8(sA, sB, (k_stages - 1) & 1, rm, cn, acc);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = tile_m + rm + i;
        if (gm < M) {
            int32_t* crow = C + static_cast<size_t>(gm) * N;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int gn = tile_n + cn + j;
                if (gn < N) crow[gn] = acc[i][j];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void gemm_nt_i8_kernel(const int8_t* __restrict__ A,
                       const int8_t* __restrict__ B,
                       int32_t* __restrict__ C,
                       uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m) {
    __shared__ __align__(16) uint32_t sA[2][I8_KP][STRIDE];
    __shared__ __align__(16) uint32_t sB[2][I8_KP][STRIDE];
    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    const int K = static_cast<int>(K64);
    if ((K & 15) == 0) {
        gemm_nt_i8_body<true>(A, B, C, sA, sB, M, N, K, group_m);
    } else {
        gemm_nt_i8_body<false>(A, B, C, sA, sB, M, N, K, group_m);
    }
}

// ===========================================================================
// int4  C[M,N] i32 = A[M,K] i4 @ B[N,K]^T   (v_dot8_i32_i4, exact)
// Packed signed 4-bit nibbles: element k lives at byte k/2, low nibble for
// even k, high nibble for odd k. K must be a multiple of 8.
// ===========================================================================
// BK=128 elements = 64 packed bytes = 16 kp dwords per row (same 64 B/row/stage
// as f16/i8). A thread owns 2 chunks of 4 dwords per matrix:
// chunk c -> row c>>2, kp0=(c&3)*4.
template <bool ALIGNED>
static __device__ __forceinline__ void load_stage_i4(
        const int8_t* A, const int8_t* B, int M, int N, int Kbytes,
        int tile_m, int tile_n, int b0, int tid, uint32_t* ra, uint32_t* rb) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int c = tid + it * 128;
        const int row = c >> 2;
        const int kp0 = (c & 3) * 4;
        const int bb = b0 + kp0 * 4;
        uint4 va = make_uint4(0u, 0u, 0u, 0u);
        uint4 vb = make_uint4(0u, 0u, 0u, 0u);
        if (tile_m + row < M) {
            const int8_t* ar = A + static_cast<size_t>(tile_m + row) * Kbytes;
            if (ALIGNED && bb + 16 <= Kbytes) {
                va = *reinterpret_cast<const uint4*>(ar + bb);
            } else {
                va.x = load_b4(ar, bb, Kbytes);      va.y = load_b4(ar, bb + 4, Kbytes);
                va.z = load_b4(ar, bb + 8, Kbytes);  va.w = load_b4(ar, bb + 12, Kbytes);
            }
        }
        if (tile_n + row < N) {
            const int8_t* br = B + static_cast<size_t>(tile_n + row) * Kbytes;
            if (ALIGNED && bb + 16 <= Kbytes) {
                vb = *reinterpret_cast<const uint4*>(br + bb);
            } else {
                vb.x = load_b4(br, bb, Kbytes);      vb.y = load_b4(br, bb + 4, Kbytes);
                vb.z = load_b4(br, bb + 8, Kbytes);  vb.w = load_b4(br, bb + 12, Kbytes);
            }
        }
        ra[it * 4 + 0] = va.x; ra[it * 4 + 1] = va.y; ra[it * 4 + 2] = va.z; ra[it * 4 + 3] = va.w;
        rb[it * 4 + 0] = vb.x; rb[it * 4 + 1] = vb.y; rb[it * 4 + 2] = vb.z; rb[it * 4 + 3] = vb.w;
    }
}

static __device__ __forceinline__ void store_lds_i4(
        uint32_t (*sA)[I4_KP][STRIDE], uint32_t (*sB)[I4_KP][STRIDE], int buf,
        int tid, const uint32_t* ra, const uint32_t* rb) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int c = tid + it * 128;
        const int row = c >> 2;
        const int kp0 = (c & 3) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sA[buf][kp0 + j][row] = ra[it * 4 + j];
            sB[buf][kp0 + j][row] = rb[it * 4 + j];
        }
    }
}

static __device__ __forceinline__ void compute_i4(
        uint32_t (*sA)[I4_KP][STRIDE], uint32_t (*sB)[I4_KP][STRIDE], int buf,
        int rm, int cn, int32_t (*acc)[8]) {
    #pragma unroll 4
    for (int kp = 0; kp < I4_KP; ++kp) {
        const uint4 a4 = *reinterpret_cast<const uint4*>(&sA[buf][kp][rm]);
        const uint4 b0 = *reinterpret_cast<const uint4*>(&sB[buf][kp][cn]);
        const uint4 b1 = *reinterpret_cast<const uint4*>(&sB[buf][kp][cn + 4]);
        const uint32_t av[4] = {a4.x, a4.y, a4.z, a4.w};
        const uint32_t bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[i][j] = __builtin_amdgcn_sdot8(static_cast<int>(av[i]), static_cast<int>(bv[j]), acc[i][j], false);
            }
        }
    }
}

template <bool ALIGNED>
static __device__ __forceinline__ void gemm_nt_i4_body(
        const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
        uint32_t (*sA)[I4_KP][STRIDE], uint32_t (*sB)[I4_KP][STRIDE],
        int M, int N, int K, uint64_t group_m) {
    const int KB = K / 2;                        // packed bytes per row
    const int bstage = I4_BK / 2;                // 64 packed bytes per stage
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave & 1;
    const int wave_n = wave >> 1;
    const int lane_m = lane >> 2;
    const int lane_n = lane & 3;
    const int rm = wave_m * 32 + lane_m * 4;
    const int cn = wave_n * 32 + lane_n * 8;

    int tile_m = 0, tile_n = 0;
    tile_coords(static_cast<uint32_t>(group_m), tile_m, tile_n);

    int32_t acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;

    uint32_t ra[8], rb[8];
    const int k_stages = (KB + bstage - 1) / bstage;

    load_stage_i4<ALIGNED>(A, B, M, N, KB, tile_m, tile_n, 0, tid, ra, rb);
    store_lds_i4(sA, sB, 0, tid, ra, rb);
    __syncthreads();

    for (int ks = 0; ks + 1 < k_stages; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        load_stage_i4<ALIGNED>(A, B, M, N, KB, tile_m, tile_n, (ks + 1) * bstage, tid, ra, rb);
        compute_i4(sA, sB, cur, rm, cn, acc);
        store_lds_i4(sA, sB, nxt, tid, ra, rb);
        __syncthreads();
    }
    compute_i4(sA, sB, (k_stages - 1) & 1, rm, cn, acc);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = tile_m + rm + i;
        if (gm < M) {
            int32_t* crow = C + static_cast<size_t>(gm) * N;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int gn = tile_n + cn + j;
                if (gn < N) crow[gn] = acc[i][j];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void gemm_nt_i4_kernel(const int8_t* __restrict__ A,
                       const int8_t* __restrict__ B,
                       int32_t* __restrict__ C,
                       uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m) {
    __shared__ __align__(16) uint32_t sA[2][I4_KP][STRIDE];
    __shared__ __align__(16) uint32_t sB[2][I4_KP][STRIDE];
    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    const int K = static_cast<int>(K64);
    if ((K & 31) == 0) {
        gemm_nt_i4_body<true>(A, B, C, sA, sB, M, N, K, group_m);
    } else {
        gemm_nt_i4_body<false>(A, B, C, sA, sB, M, N, K, group_m);
    }
}

// ===========================================================================
// int16  C[M,N] i32 = A[M,K] i16 @ B[N,K]^T   (v_dot2_i32_i16, exact)
// ===========================================================================
#define I16_BK 32
#define I16_KP (I16_BK / 2)     // 16 pairs (2 elements per dot)

static __device__ __forceinline__ uint32_t load_i16pair(const int16_t* row, int idx, int K) {
    if (idx + 1 < K) {
        if ((reinterpret_cast<uintptr_t>(row + idx) & 3u) == 0u) {
            return *reinterpret_cast<const uint32_t*>(row + idx);
        }
        uint16_t lo = *reinterpret_cast<const uint16_t*>(row + idx);
        uint16_t hi = *reinterpret_cast<const uint16_t*>(row + idx + 1);
        return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
    if (idx < K) {
        uint16_t lo = *reinterpret_cast<const uint16_t*>(row + idx);
        return static_cast<uint32_t>(lo);
    }
    return 0u;
}

template <bool ALIGNED>
static __device__ __forceinline__ void load_stage_i16(
        const int16_t* A, const int16_t* B, int M, int N, int K,
        int tile_m, int tile_n, int k0, int tid, uint32_t* ra, uint32_t* rb) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int c = tid + it * 128;
        const int row = c >> 2;
        const int kp0 = (c & 3) * 4;
        const int kk = k0 + kp0 * 2;
        uint4 va = make_uint4(0u, 0u, 0u, 0u);
        uint4 vb = make_uint4(0u, 0u, 0u, 0u);
        if (tile_m + row < M) {
            const int16_t* ar = A + static_cast<size_t>(tile_m + row) * K;
            if (ALIGNED && kk + 8 <= K) {
                va = *reinterpret_cast<const uint4*>(ar + kk);
            } else {
                va.x = load_i16pair(ar, kk, K);     va.y = load_i16pair(ar, kk + 2, K);
                va.z = load_i16pair(ar, kk + 4, K); va.w = load_i16pair(ar, kk + 6, K);
            }
        }
        if (tile_n + row < N) {
            const int16_t* br = B + static_cast<size_t>(tile_n + row) * K;
            if (ALIGNED && kk + 8 <= K) {
                vb = *reinterpret_cast<const uint4*>(br + kk);
            } else {
                vb.x = load_i16pair(br, kk, K);     vb.y = load_i16pair(br, kk + 2, K);
                vb.z = load_i16pair(br, kk + 4, K); vb.w = load_i16pair(br, kk + 6, K);
            }
        }
        ra[it * 4 + 0] = va.x; ra[it * 4 + 1] = va.y; ra[it * 4 + 2] = va.z; ra[it * 4 + 3] = va.w;
        rb[it * 4 + 0] = vb.x; rb[it * 4 + 1] = vb.y; rb[it * 4 + 2] = vb.z; rb[it * 4 + 3] = vb.w;
    }
}

static __device__ __forceinline__ void store_lds_i16(
        uint32_t (*sA)[I16_KP][STRIDE], uint32_t (*sB)[I16_KP][STRIDE], int buf,
        int tid, const uint32_t* ra, const uint32_t* rb) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int c = tid + it * 128;
        const int row = c >> 2;
        const int kp0 = (c & 3) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sA[buf][kp0 + j][row] = ra[it * 4 + j];
            sB[buf][kp0 + j][row] = rb[it * 4 + j];
        }
    }
}

typedef short v2short __attribute__((vector_size(4)));
static __device__ __forceinline__ v2short as_s2(uint32_t v) {
    return *reinterpret_cast<v2short*>(&v);
}

static __device__ __forceinline__ void compute_i16(
        uint32_t (*sA)[I16_KP][STRIDE], uint32_t (*sB)[I16_KP][STRIDE], int buf,
        int rm, int cn, int32_t (*acc)[8]) {
    #pragma unroll 4
    for (int kp = 0; kp < I16_KP; ++kp) {
        const uint4 a4 = *reinterpret_cast<const uint4*>(&sA[buf][kp][rm]);
        const uint4 b0 = *reinterpret_cast<const uint4*>(&sB[buf][kp][cn]);
        const uint4 b1 = *reinterpret_cast<const uint4*>(&sB[buf][kp][cn + 4]);
        const uint32_t av[4] = {a4.x, a4.y, a4.z, a4.w};
        const uint32_t bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[i][j] = __builtin_amdgcn_sdot2(as_s2(av[i]), as_s2(bv[j]), acc[i][j], false);
            }
        }
    }
}

template <bool ALIGNED>
static __device__ __forceinline__ void gemm_nt_i16_body(
        const int16_t* __restrict__ A, const int16_t* __restrict__ B, int32_t* __restrict__ C,
        uint32_t (*sA)[I16_KP][STRIDE], uint32_t (*sB)[I16_KP][STRIDE],
        int M, int N, int K, uint64_t group_m) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave & 1;
    const int wave_n = wave >> 1;
    const int lane_m = lane >> 2;
    const int lane_n = lane & 3;
    const int rm = wave_m * 32 + lane_m * 4;
    const int cn = wave_n * 32 + lane_n * 8;

    int tile_m = 0, tile_n = 0;
    tile_coords(static_cast<uint32_t>(group_m), tile_m, tile_n);

    int32_t acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;

    uint32_t ra[8], rb[8];
    const int k_stages = (K + I16_BK - 1) / I16_BK;

    load_stage_i16<ALIGNED>(A, B, M, N, K, tile_m, tile_n, 0, tid, ra, rb);
    store_lds_i16(sA, sB, 0, tid, ra, rb);
    __syncthreads();

    for (int ks = 0; ks + 1 < k_stages; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        load_stage_i16<ALIGNED>(A, B, M, N, K, tile_m, tile_n, (ks + 1) * I16_BK, tid, ra, rb);
        compute_i16(sA, sB, cur, rm, cn, acc);
        store_lds_i16(sA, sB, nxt, tid, ra, rb);
        __syncthreads();
    }
    compute_i16(sA, sB, (k_stages - 1) & 1, rm, cn, acc);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = tile_m + rm + i;
        if (gm < M) {
            int32_t* crow = C + static_cast<size_t>(gm) * N;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int gn = tile_n + cn + j;
                if (gn < N) crow[gn] = acc[i][j];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void gemm_nt_i16_kernel(const int16_t* __restrict__ A,
                        const int16_t* __restrict__ B,
                        int32_t* __restrict__ C,
                        uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m) {
    __shared__ __align__(16) uint32_t sA[2][I16_KP][STRIDE];
    __shared__ __align__(16) uint32_t sB[2][I16_KP][STRIDE];
    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    const int K = static_cast<int>(K64);
    if ((K & 7) == 0) {
        gemm_nt_i16_body<true>(A, B, C, sA, sB, M, N, K, group_m);
    } else {
        gemm_nt_i16_body<false>(A, B, C, sA, sB, M, N, K, group_m);
    }
}

// ===========================================================================
// Experiment: cooperative SDOT8, ONE accumulator group per lane
//   Same 64x64 output tile and K stage as gemm_nt_i4_kernel, but 512 threads
//   = 16 waves cooperate on the tile, and each lane owns 1 row x 8 cols = one
//   group of 8 INT32 accumulators. Compare against the 4-group / 4-wave kernel.
// ===========================================================================
extern "C" __global__ __launch_bounds__(512)
void gemm_nt_i4_coop1_kernel(const int8_t* __restrict__ A,
                             const int8_t* __restrict__ B,
                             int32_t* __restrict__ C,
                             uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m) {
    __shared__ __align__(16) uint32_t sA[2][C1_KP][STRIDE];
    __shared__ __align__(16) uint32_t sB[2][C1_KP][STRIDE];
    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    const int K = static_cast<int>(K64);
    const int KB = K / 2;
    const int bstage = C1_BK / 2;

    const int tid = threadIdx.x;               // 0..511
    const int wave = tid >> 5;                 // 0..15
    const int lane = tid & 31;
    // Lane-to-output map: row = (wave&1)*32 + lane; col group = (wave>>1)*8.
    const int rm = (wave & 1) * 32 + lane;     // 0..63
    const int cn = (wave >> 1) * 8;            // 0, 8, ..., 56
    // Fragment loader map: thread tid loads dword kp = tid&7 of row tid>>3.
    const int lrow = tid >> 3;                 // 0..63
    const int lkp = tid & 7;                   // 0..7

    int tile_m = 0, tile_n = 0;
    tile_coords(static_cast<uint32_t>(group_m), tile_m, tile_n);

    int32_t acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0;

    uint32_t ra = 0u, rb = 0u;
    const int k_stages = (KB + bstage - 1) / bstage;

    // Prologue: stage 0 -> buf 0.
    {
        const int bb = lkp * 4;
        if (tile_m + lrow < M && bb + 4 <= KB)
            ra = *reinterpret_cast<const uint32_t*>(A + static_cast<size_t>(tile_m + lrow) * KB + bb);
        else if (tile_m + lrow < M)
            ra = load_b4(A + static_cast<size_t>(tile_m + lrow) * KB, bb, KB);
        if (tile_n + lrow < N && bb + 4 <= KB)
            rb = *reinterpret_cast<const uint32_t*>(B + static_cast<size_t>(tile_n + lrow) * KB + bb);
        else if (tile_n + lrow < N)
            rb = load_b4(B + static_cast<size_t>(tile_n + lrow) * KB, bb, KB);
        sA[0][lkp][lrow] = ra;
        sB[0][lkp][lrow] = rb;
    }
    __syncthreads();

    for (int ks = 0; ks + 1 < k_stages; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        {
            const int bb = (ks + 1) * bstage + lkp * 4;
            ra = 0u; rb = 0u;
            if (tile_m + lrow < M) {
                if (bb + 4 <= KB)
                    ra = *reinterpret_cast<const uint32_t*>(A + static_cast<size_t>(tile_m + lrow) * KB + bb);
                else
                    ra = load_b4(A + static_cast<size_t>(tile_m + lrow) * KB, bb, KB);
            }
            if (tile_n + lrow < N) {
                if (bb + 4 <= KB)
                    rb = *reinterpret_cast<const uint32_t*>(B + static_cast<size_t>(tile_n + lrow) * KB + bb);
                else
                    rb = load_b4(B + static_cast<size_t>(tile_n + lrow) * KB, bb, KB);
            }
        }
        #pragma unroll
        for (int kp = 0; kp < C1_KP; ++kp) {
            const uint32_t a = sA[cur][kp][rm];
            const uint4 b0 = *reinterpret_cast<const uint4*>(&sB[cur][kp][cn]);
            const uint4 b1 = *reinterpret_cast<const uint4*>(&sB[cur][kp][cn + 4]);
            const uint32_t bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] = __builtin_amdgcn_sdot8(static_cast<int>(a), static_cast<int>(bv[j]), acc[j], false);
            }
        }
        sA[nxt][lkp][lrow] = ra;
        sB[nxt][lkp][lrow] = rb;
        __syncthreads();
    }
    {
        const int cur = (k_stages - 1) & 1;
        #pragma unroll
        for (int kp = 0; kp < C1_KP; ++kp) {
            const uint32_t a = sA[cur][kp][rm];
            const uint4 b0 = *reinterpret_cast<const uint4*>(&sB[cur][kp][cn]);
            const uint4 b1 = *reinterpret_cast<const uint4*>(&sB[cur][kp][cn + 4]);
            const uint32_t bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] = __builtin_amdgcn_sdot8(static_cast<int>(a), static_cast<int>(bv[j]), acc[j], false);
            }
        }
    }

    const int gm = tile_m + rm;
    if (gm < M) {
        int32_t* crow = C + static_cast<size_t>(gm) * N;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gn = tile_n + cn + j;
            if (gn < N) crow[gn] = acc[j];
        }
    }
}

// ===========================================================================
// Decode GEMV: Y[M,N] = X[M,K] @ W[N,K]^T for M <= 8 (weight-stationary)
// One wave (32 lanes) per output row, grid-stride over rows; activation X is
// staged in dynamic LDS; lanes stride the weight row in 16-byte (uint4) chunks
// (= 512 B per wave load, coalesced); lane reduction via __shfl_xor.
// MT = padded M in {1,2,4,8}; VEC selects uint4 loads (aligned rows) vs
// scalar dword loads (tail/odd K). Instantiated per dtype.
// ===========================================================================
#define GEMV_THREADS 128
#define GEMV_WAVES 4

template <int MT, bool VEC>
static __device__ __forceinline__ void gemv_f16_body(
        const __half* __restrict__ X, const __half* __restrict__ W, float* __restrict__ Y,
        uint32_t* sx, int M, int N, int K) {
    const int kd = (K + 1) / 2;
    const int tid = threadIdx.x;
    for (int i = tid; i < MT * kd; i += GEMV_THREADS) {
        const int m = i / kd;
        const int j = i - m * kd;
        sx[i] = (m < M) ? load_h2(X + static_cast<size_t>(m) * K, j * 2, K) : 0u;
    }
    __syncthreads();
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = gridDim.x * GEMV_WAVES;
    const bool keven = ((K & 1) == 0);
    for (int row = blockIdx.x * GEMV_WAVES + wave; row < N; row += nwarps) {
        const __half* wrow = W + static_cast<size_t>(row) * K;
        float acc[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
        if (VEC) {
            const int c4 = kd / 4;
            for (int c = lane; c < c4; c += 32) {
                const uint4 wv = *reinterpret_cast<const uint4*>(wrow + c * 8);
                const uint32_t wd[4] = {wv.x, wv.y, wv.z, wv.w};
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(&sx[m * kd + c * 4]);
                    const uint32_t xd[4] = {xv.x, xv.y, xv.z, xv.w};
                    #pragma unroll
                    for (int t = 0; t < 4; ++t)
                        acc[m] = __builtin_amdgcn_fdot2(as_h2(wd[t]), as_h2(xd[t]), acc[m], false);
                }
            }
        } else {
            for (int j = lane; j < kd; j += 32) {
                uint32_t wv = keven ? *reinterpret_cast<const uint32_t*>(wrow + j * 2)
                                    : load_h2(wrow, j * 2, K);
                __half2 hw = as_h2(wv);
                #pragma unroll
                for (int m = 0; m < MT; ++m)
                    acc[m] = __builtin_amdgcn_fdot2(hw, as_h2(sx[m * kd + j]), acc[m], false);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) acc[m] += __shfl_xor(acc[m], off);
        }
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) Y[static_cast<size_t>(m) * N + row] = acc[m];
            }
        }
    }
}

template <int MT, bool VEC>
static __device__ __forceinline__ void gemv_i16_body(
        const int16_t* __restrict__ X, const int16_t* __restrict__ W, int32_t* __restrict__ Y,
        uint32_t* sx, int M, int N, int K) {
    const int kd = (K + 1) / 2;
    const int tid = threadIdx.x;
    for (int i = tid; i < MT * kd; i += GEMV_THREADS) {
        const int m = i / kd;
        const int j = i - m * kd;
        sx[i] = (m < M) ? load_i16pair(X + static_cast<size_t>(m) * K, j * 2, K) : 0u;
    }
    __syncthreads();
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = gridDim.x * GEMV_WAVES;
    const bool keven = ((K & 1) == 0);
    for (int row = blockIdx.x * GEMV_WAVES + wave; row < N; row += nwarps) {
        const int16_t* wrow = W + static_cast<size_t>(row) * K;
        int32_t acc[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0;
        if (VEC) {
            const int c4 = kd / 4;
            for (int c = lane; c < c4; c += 32) {
                const uint4 wv = *reinterpret_cast<const uint4*>(wrow + c * 8);
                const uint32_t wd[4] = {wv.x, wv.y, wv.z, wv.w};
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(&sx[m * kd + c * 4]);
                    const uint32_t xd[4] = {xv.x, xv.y, xv.z, xv.w};
                    #pragma unroll
                    for (int t = 0; t < 4; ++t)
                        acc[m] = __builtin_amdgcn_sdot2(as_s2(wd[t]), as_s2(xd[t]), acc[m], false);
                }
            }
        } else {
            for (int j = lane; j < kd; j += 32) {
                uint32_t wv = keven ? *reinterpret_cast<const uint32_t*>(wrow + j * 2)
                                    : load_i16pair(wrow, j * 2, K);
                v2short hw = as_s2(wv);
                #pragma unroll
                for (int m = 0; m < MT; ++m)
                    acc[m] = __builtin_amdgcn_sdot2(hw, as_s2(sx[m * kd + j]), acc[m], false);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) acc[m] += __shfl_xor(acc[m], off);
        }
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) Y[static_cast<size_t>(m) * N + row] = acc[m];
            }
        }
    }
}

template <int MT, bool VEC>
static __device__ __forceinline__ void gemv_i8_body(
        const int8_t* __restrict__ X, const int8_t* __restrict__ W, int32_t* __restrict__ Y,
        uint32_t* sx, int M, int N, int K) {
    const int kd = (K + 3) / 4;
    const int tid = threadIdx.x;
    for (int i = tid; i < MT * kd; i += GEMV_THREADS) {
        const int m = i / kd;
        const int j = i - m * kd;
        sx[i] = (m < M) ? load_b4(X + static_cast<size_t>(m) * K, j * 4, K) : 0u;
    }
    __syncthreads();
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = gridDim.x * GEMV_WAVES;
    const bool k4 = ((K & 3) == 0);
    for (int row = blockIdx.x * GEMV_WAVES + wave; row < N; row += nwarps) {
        const int8_t* wrow = W + static_cast<size_t>(row) * K;
        int32_t acc[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0;
        if (VEC) {
            const int c4 = kd / 4;
            for (int c = lane; c < c4; c += 32) {
                const uint4 wv = *reinterpret_cast<const uint4*>(wrow + c * 16);
                const uint32_t wd[4] = {wv.x, wv.y, wv.z, wv.w};
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(&sx[m * kd + c * 4]);
                    const uint32_t xd[4] = {xv.x, xv.y, xv.z, xv.w};
                    #pragma unroll
                    for (int t = 0; t < 4; ++t)
                        acc[m] = __builtin_amdgcn_sdot4(static_cast<int>(wd[t]), static_cast<int>(xd[t]), acc[m], false);
                }
            }
        } else {
            for (int j = lane; j < kd; j += 32) {
                uint32_t wv = k4 ? *reinterpret_cast<const uint32_t*>(wrow + j * 4)
                                 : load_b4(wrow, j * 4, K);
                #pragma unroll
                for (int m = 0; m < MT; ++m)
                    acc[m] = __builtin_amdgcn_sdot4(static_cast<int>(wv), static_cast<int>(sx[m * kd + j]), acc[m], false);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) acc[m] += __shfl_xor(acc[m], off);
        }
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) Y[static_cast<size_t>(m) * N + row] = acc[m];
            }
        }
    }
}

template <int MT, bool VEC>
static __device__ __forceinline__ void gemv_i4_body(
        const int8_t* __restrict__ X, const int8_t* __restrict__ W, int32_t* __restrict__ Y,
        uint32_t* sx, int M, int N, int K) {
    const int KB = K / 2;              // K % 8 == 0 enforced by the API
    const int kd = K / 8;              // dwords of 8 packed nibbles
    const int tid = threadIdx.x;
    for (int i = tid; i < MT * kd; i += GEMV_THREADS) {
        const int m = i / kd;
        const int j = i - m * kd;
        sx[i] = (m < M) ? *reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(m) * KB + j * 4) : 0u;
    }
    __syncthreads();
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = gridDim.x * GEMV_WAVES;
    for (int row = blockIdx.x * GEMV_WAVES + wave; row < N; row += nwarps) {
        const int8_t* wrow = W + static_cast<size_t>(row) * KB;
        int32_t acc[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0;
        if (VEC) {
            const int c4 = kd / 4;
            for (int c = lane; c < c4; c += 32) {
                const uint4 wv = *reinterpret_cast<const uint4*>(wrow + c * 16);
                const uint32_t wd[4] = {wv.x, wv.y, wv.z, wv.w};
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(&sx[m * kd + c * 4]);
                    const uint32_t xd[4] = {xv.x, xv.y, xv.z, xv.w};
                    #pragma unroll
                    for (int t = 0; t < 4; ++t)
                        acc[m] = __builtin_amdgcn_sdot8(static_cast<int>(wd[t]), static_cast<int>(xd[t]), acc[m], false);
                }
            }
        } else {
            for (int j = lane; j < kd; j += 32) {
                uint32_t wv = *reinterpret_cast<const uint32_t*>(wrow + j * 4);
                #pragma unroll
                for (int m = 0; m < MT; ++m)
                    acc[m] = __builtin_amdgcn_sdot8(static_cast<int>(wv), static_cast<int>(sx[m * kd + j]), acc[m], false);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) acc[m] += __shfl_xor(acc[m], off);
        }
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) Y[static_cast<size_t>(m) * N + row] = acc[m];
            }
        }
    }
}

#define GEMV_DISPATCH_F16(X, W, Y, sx, M, N, K, V4)                                   \
    if (M <= 1) { if (V4) gemv_f16_body<1, true>(X, W, Y, sx, M, N, K); else gemv_f16_body<1, false>(X, W, Y, sx, M, N, K); } \
    else if (M <= 2) { if (V4) gemv_f16_body<2, true>(X, W, Y, sx, M, N, K); else gemv_f16_body<2, false>(X, W, Y, sx, M, N, K); } \
    else if (M <= 4) { if (V4) gemv_f16_body<4, true>(X, W, Y, sx, M, N, K); else gemv_f16_body<4, false>(X, W, Y, sx, M, N, K); } \
    else { if (V4) gemv_f16_body<8, true>(X, W, Y, sx, M, N, K); else gemv_f16_body<8, false>(X, W, Y, sx, M, N, K); }

extern "C" __global__ __launch_bounds__(128)
void gemv_nt_f16_kernel(const __half* __restrict__ X, const __half* __restrict__ W, float* __restrict__ Y,
                        uint64_t M64, uint64_t N64, uint64_t K64) {
    extern __shared__ uint32_t sx[];
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    const bool v4 = ((K & 7) == 0);
    GEMV_DISPATCH_F16(X, W, Y, sx, M, N, K, v4)
}

extern "C" __global__ __launch_bounds__(128)
void gemv_nt_i16_kernel(const int16_t* __restrict__ X, const int16_t* __restrict__ W, int32_t* __restrict__ Y,
                        uint64_t M64, uint64_t N64, uint64_t K64) {
    extern __shared__ uint32_t sx[];
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    const bool v4 = ((K & 7) == 0);
    if (M <= 1) { if (v4) gemv_i16_body<1, true>(X, W, Y, sx, M, N, K); else gemv_i16_body<1, false>(X, W, Y, sx, M, N, K); }
    else if (M <= 2) { if (v4) gemv_i16_body<2, true>(X, W, Y, sx, M, N, K); else gemv_i16_body<2, false>(X, W, Y, sx, M, N, K); }
    else if (M <= 4) { if (v4) gemv_i16_body<4, true>(X, W, Y, sx, M, N, K); else gemv_i16_body<4, false>(X, W, Y, sx, M, N, K); }
    else { if (v4) gemv_i16_body<8, true>(X, W, Y, sx, M, N, K); else gemv_i16_body<8, false>(X, W, Y, sx, M, N, K); }
}

extern "C" __global__ __launch_bounds__(128)
void gemv_nt_i8_kernel(const int8_t* __restrict__ X, const int8_t* __restrict__ W, int32_t* __restrict__ Y,
                       uint64_t M64, uint64_t N64, uint64_t K64) {
    extern __shared__ uint32_t sx[];
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    const bool v4 = ((K & 15) == 0);
    if (M <= 1) { if (v4) gemv_i8_body<1, true>(X, W, Y, sx, M, N, K); else gemv_i8_body<1, false>(X, W, Y, sx, M, N, K); }
    else if (M <= 2) { if (v4) gemv_i8_body<2, true>(X, W, Y, sx, M, N, K); else gemv_i8_body<2, false>(X, W, Y, sx, M, N, K); }
    else if (M <= 4) { if (v4) gemv_i8_body<4, true>(X, W, Y, sx, M, N, K); else gemv_i8_body<4, false>(X, W, Y, sx, M, N, K); }
    else { if (v4) gemv_i8_body<8, true>(X, W, Y, sx, M, N, K); else gemv_i8_body<8, false>(X, W, Y, sx, M, N, K); }
}

extern "C" __global__ __launch_bounds__(128)
void gemv_nt_i4_kernel(const int8_t* __restrict__ X, const int8_t* __restrict__ W, int32_t* __restrict__ Y,
                       uint64_t M64, uint64_t N64, uint64_t K64) {
    extern __shared__ uint32_t sx[];
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    const bool v4 = ((K & 31) == 0);
    if (M <= 1) { if (v4) gemv_i4_body<1, true>(X, W, Y, sx, M, N, K); else gemv_i4_body<1, false>(X, W, Y, sx, M, N, K); }
    else if (M <= 2) { if (v4) gemv_i4_body<2, true>(X, W, Y, sx, M, N, K); else gemv_i4_body<2, false>(X, W, Y, sx, M, N, K); }
    else if (M <= 4) { if (v4) gemv_i4_body<4, true>(X, W, Y, sx, M, N, K); else gemv_i4_body<4, false>(X, W, Y, sx, M, N, K); }
    else { if (v4) gemv_i4_body<8, true>(X, W, Y, sx, M, N, K); else gemv_i4_body<8, false>(X, W, Y, sx, M, N, K); }
}


// ===========================================================================
// Shape-aware INT4 dispatch kernels (SCMU v2): 8x8 lane (64 acc) and 8x4 lane.
// Same generic template as kernels/i4_variants.hip, embedded here so the Blood
// plugin can dispatch by shape: 8x8 for large M,N; 8x4 otherwise; GEMV for
// small M; gemm_nt_i4_kernel kept as the control / tiny-shape fallback.
// ===========================================================================
template <bool ALIGNED, int TILE, int ST>
static __device__ __forceinline__ void i4s_load(
        const int8_t* base, int rows_total, int row_base, int Kbytes, int b0, int tid, uint32_t* r) {
    constexpr int ITERS = TILE * (I4_KP / 4) / 128;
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
                v.x = load_b4(rp, bb, Kbytes);      v.y = load_b4(rp, bb + 4, Kbytes);
                v.z = load_b4(rp, bb + 8, Kbytes);  v.w = load_b4(rp, bb + 12, Kbytes);
            }
        }
        r[it * 4 + 0] = v.x; r[it * 4 + 1] = v.y; r[it * 4 + 2] = v.z; r[it * 4 + 3] = v.w;
    }
}

template <int TILE, int ST>
static __device__ __forceinline__ void i4s_store(
        uint32_t (*s)[I4_KP][ST], int buf, int tid, const uint32_t* r) {
    constexpr int ITERS = TILE * (I4_KP / 4) / 128;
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
static __device__ __forceinline__ void i4s_compute(
        uint32_t (*sA)[I4_KP][STRIDE_A], uint32_t (*sB)[I4_KP][STRIDE_B], int buf,
        int rm, int cn, int32_t (*acc)[LC]) {
    constexpr int ACH = LR / 4;
    constexpr int BCH = LC / 4;
    #pragma unroll 4
    for (int kp = 0; kp < I4_KP; ++kp) {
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
static __device__ __forceinline__ void i4s_body(
        const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
        uint32_t (*sA)[I4_KP][STRIDE_A], uint32_t (*sB)[I4_KP][STRIDE_B],
        int M, int N, int K, uint64_t group_m) {
    constexpr int RA = TILE_M * I4_KP / 128;
    constexpr int RB = TILE_N * I4_KP / 128;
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

    uint32_t pid = blockIdx.x + blockIdx.y * gridDim.x;
    uint32_t gm = static_cast<uint32_t>(group_m);
    int tile_m = 0, tile_n = 0;
    if (gm == 0u) {
        tile_n = static_cast<int>(blockIdx.x) * TILE_N;
        tile_m = static_cast<int>(blockIdx.y) * TILE_M;
    } else {
        if (gm > gridDim.y) gm = gridDim.y;
        uint32_t group_size = gm * gridDim.x;
        uint32_t group_id = pid / group_size;
        uint32_t first_m = group_id * gm;
        uint32_t gma = gridDim.y - first_m;
        if (gma > gm) gma = gm;
        uint32_t in_group = pid - group_id * group_size;
        tile_m = static_cast<int>(first_m + (in_group % gma)) * TILE_M;
        tile_n = static_cast<int>(in_group / gma) * TILE_N;
    }

    int32_t acc[LR][LC];
    #pragma unroll
    for (int i = 0; i < LR; ++i)
        #pragma unroll
        for (int j = 0; j < LC; ++j) acc[i][j] = 0;

    uint32_t ra[RA], rb[RB];
    const int k_stages = (KB + (I4_BK / 2) - 1) / (I4_BK / 2);

    i4s_load<ALIGNED, TILE_M, STRIDE_A>(A, M, tile_m, KB, 0, tid, ra);
    i4s_load<ALIGNED, TILE_N, STRIDE_B>(B, N, tile_n, KB, 0, tid, rb);
    i4s_store<TILE_M, STRIDE_A>(sA, 0, tid, ra);
    i4s_store<TILE_N, STRIDE_B>(sB, 0, tid, rb);
    __syncthreads();

    for (int ks = 0; ks + 1 < k_stages; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        i4s_load<ALIGNED, TILE_M, STRIDE_A>(A, M, tile_m, KB, (ks + 1) * (I4_BK / 2), tid, ra);
        i4s_load<ALIGNED, TILE_N, STRIDE_B>(B, N, tile_n, KB, (ks + 1) * (I4_BK / 2), tid, rb);
        i4s_compute<LR, LC, STRIDE_A, STRIDE_B>(sA, sB, cur, rm, cn, acc);
        i4s_store<TILE_M, STRIDE_A>(sA, nxt, tid, ra);
        i4s_store<TILE_N, STRIDE_B>(sB, nxt, tid, rb);
        __syncthreads();
    }
    i4s_compute<LR, LC, STRIDE_A, STRIDE_B>(sA, sB, (k_stages - 1) & 1, rm, cn, acc);

    #pragma unroll
    for (int i = 0; i < LR; ++i) {
        const int gm_row = tile_m + rm + i;
        if (gm_row < M) {
            int32_t* crow = C + static_cast<size_t>(gm_row) * N;
            #pragma unroll
            for (int j = 0; j < LC; ++j) {
                const int gn = tile_n + cn + j;
                if (gn < N) crow[gn] = acc[i][j];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void gemm_nt_i4_8x8_kernel(const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
                           uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m) {
    __shared__ __align__(16) uint32_t sA[2][I4_KP][68];
    __shared__ __align__(16) uint32_t sB[2][I4_KP][132];
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    if ((K & 31) == 0)
        i4s_body<true, 64, 128, 1, 4, 8, 8, 68, 132>(A, B, C, sA, sB, M, N, K, group_m);
    else
        i4s_body<false, 64, 128, 1, 4, 8, 8, 68, 132>(A, B, C, sA, sB, M, N, K, group_m);
}

extern "C" __global__ __launch_bounds__(128)
void gemm_nt_i4_8x4_kernel(const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
                           uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m) {
    __shared__ __align__(16) uint32_t sA[2][I4_KP][68];
    __shared__ __align__(16) uint32_t sB[2][I4_KP][68];
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    if ((K & 31) == 0)
        i4s_body<true, 64, 64, 2, 2, 8, 4, 68, 68>(A, B, C, sA, sB, M, N, K, group_m);
    else
        i4s_body<false, 64, 64, 2, 2, 8, 4, 68, 68>(A, B, C, sA, sB, M, N, K, group_m);
}


// ===========================================================================
// SCMU v3 fast 8-wave cluster kernel: tile 128x128, 2x4 waves, 256 threads,
// 8x8 lanes (64 int32 acc/lane), BK=128, LDS 33,792 B, 141 VGPR ->
// 3 blocks/WGP = 6 waves/SIMD. Outer stage loop unrolled by 2, unguarded
// full-tile staging loads, 16-byte vector epilogue when in bounds.
// CONTRACT (enforced by lib.blood dispatcher): K % 128 == 0, K >= 128,
// A/B 16-byte aligned, C 16-byte aligned when N % 4 == 0, M >= 128, N >= 128.
// Ragged M/N are still handled correctly (row clamp on loads, output guards);
// the guarded i4s_body kernels remain the fallback for other shapes.
// ===========================================================================
static __device__ __forceinline__ void i4c8_tile_coords(uint32_t group_m, int& tile_m, int& tile_n) {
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

template <int UNROLL>
static __device__ __forceinline__ void i4c8_compute(
        uint32_t (*sA)[I4_KP][132], uint32_t (*sB)[I4_KP][132], int buf,
        int rm, int cn, int32_t (*acc)[8]) {
    #pragma unroll (UNROLL)
    for (int kp = 0; kp < I4_KP; ++kp) {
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

static __device__ __forceinline__ void i4c8_compute_dyn(
        uint32_t (*sA)[I4_KP][132], uint32_t (*sB)[I4_KP][132], int buf,
        int rm, int cn, int32_t (*acc)[8]) {
    #pragma unroll 4
    for (int kp = 0; kp < I4_KP; ++kp) {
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

static __device__ __forceinline__ void i4c8_body(
        const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
        uint32_t (*sA)[I4_KP][132], uint32_t (*sB)[I4_KP][132],
        int M, int N, int K, uint64_t group_m) {
    const int KB = K / 2;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave >> 2;
    const int wave_n = wave & 3;
    const int lane_m = lane >> 2;
    const int lane_n = lane & 3;
    const int rm = wave_m * 64 + lane_m * 8;
    const int cn = wave_n * 32 + lane_n * 8;
    const int r0 = tid >> 2;              // 0..63
    const int kp0 = (tid & 3) * 4;

    int tile_m = 0, tile_n = 0;
    i4c8_tile_coords(static_cast<uint32_t>(group_m), tile_m, tile_n);

    int32_t acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;

    int rA0 = tile_m + r0, rA1 = tile_m + r0 + 64;
    int rB0 = tile_n + r0, rB1 = tile_n + r0 + 64;
    if (rA0 >= M) rA0 = M - 1;
    if (rA1 >= M) rA1 = M - 1;
    if (rB0 >= N) rB0 = N - 1;
    if (rB1 >= N) rB1 = N - 1;
    const int8_t* pA0 = A + static_cast<size_t>(rA0) * KB + kp0 * 4;
    const int8_t* pA1 = A + static_cast<size_t>(rA1) * KB + kp0 * 4;
    const int8_t* pB0 = B + static_cast<size_t>(rB0) * KB + kp0 * 4;
    const int8_t* pB1 = B + static_cast<size_t>(rB1) * KB + kp0 * 4;

    uint32_t ra[8], rb[8];
    const int k_stages = KB / 64;
    auto load_stage = [&](int ks) {
        const int off = ks * 64;
        const uint4 a0 = *reinterpret_cast<const uint4*>(pA0 + off);
        const uint4 a1 = *reinterpret_cast<const uint4*>(pA1 + off);
        const uint4 b0 = *reinterpret_cast<const uint4*>(pB0 + off);
        const uint4 b1 = *reinterpret_cast<const uint4*>(pB1 + off);
        ra[0] = a0.x; ra[1] = a0.y; ra[2] = a0.z; ra[3] = a0.w;
        ra[4] = a1.x; ra[5] = a1.y; ra[6] = a1.z; ra[7] = a1.w;
        rb[0] = b0.x; rb[1] = b0.y; rb[2] = b0.z; rb[3] = b0.w;
        rb[4] = b1.x; rb[5] = b1.y; rb[6] = b1.z; rb[7] = b1.w;
    };
    auto store_stage = [&](int buf) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sA[buf][kp0 + j][r0] = ra[j];
            sA[buf][kp0 + j][r0 + 64] = ra[4 + j];
            sB[buf][kp0 + j][r0] = rb[j];
            sB[buf][kp0 + j][r0 + 64] = rb[4 + j];
        }
    };

    load_stage(0);
    store_stage(0);
    __syncthreads();

    int ks = 0;
    for (; ks + 2 < k_stages; ks += 2) {
        load_stage(ks + 1);
        i4c8_compute<4>(sA, sB, 0, rm, cn, acc);
        store_stage(1);
        __syncthreads();
        load_stage(ks + 2);
        i4c8_compute<4>(sA, sB, 1, rm, cn, acc);
        store_stage(0);
        __syncthreads();
    }
    for (; ks + 1 < k_stages; ++ks) {
        load_stage(ks + 1);
        i4c8_compute_dyn(sA, sB, ks & 1, rm, cn, acc);
        store_stage((ks & 1) ^ 1);
        __syncthreads();
    }
    i4c8_compute_dyn(sA, sB, (k_stages - 1) & 1, rm, cn, acc);

    const bool vec_ok = ((N & 3) == 0) && (tile_n + cn + 8 <= N);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int gm = tile_m + rm + i;
        if (gm < M) {
            int32_t* crow = C + static_cast<size_t>(gm) * N + tile_n + cn;
            if (vec_ok) {
                const uint4 v0 = make_uint4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                const uint4 v1 = make_uint4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
                reinterpret_cast<uint4*>(crow)[0] = v0;
                reinterpret_cast<uint4*>(crow)[1] = v1;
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

extern "C" __global__ __launch_bounds__(256)
void gemm_nt_i4_c8_kernel(const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
                          uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m) {
    __shared__ __align__(16) uint32_t sA[2][I4_KP][132];
    __shared__ __align__(16) uint32_t sB[2][I4_KP][132];
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    i4c8_body(A, B, C, sA, sB, M, N, K, group_m);
}
