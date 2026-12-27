// SCMU v5: split-K c8 prototype (isolated experiment; not embedded).
//
// i4v5_c8_splitk_kernel: same 8x8 lane / 128x128 tile / 2x4 waves / 256-thread
// fast cluster as the frozen c8 kernel, but processes a K slice:
//   grid = (ceil(N/128), ceil(M/128), splits)
//   total K stages = K / 128 (K % 128 == 0, full row stride KB = K/2)
//   stages_per_split = ceil(total_stages / splits)
//   split s handles stages [s*sps, min(total, (s+1)*sps))
// Output partials: P + s * M * N (int32, row stride N, same layout as C).
// A/B/C-like partial alignment: 16-byte; A/B rows 16-byte aligned.
// PRECONDITION: 1 <= splits <= K / 128 (enforced by the host launch wrapper;
// splits above K/128 would leave partial slots unwritten).
//
// i4v5_combine_kernel: sums P[0..splits-1] (each M*N int32) into C, vectorized
// int4 when total % 4 == 0, scalar fallback otherwise.

#include <hip/hip_runtime.h>
#include <stdint.h>

static __device__ __forceinline__ void i4v5_tile_coords(uint32_t group_m, int& tile_m, int& tile_n) {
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
static __device__ __forceinline__ void i4v5_compute(
        uint32_t (*sA)[16][132], uint32_t (*sB)[16][132], int buf,
        int rm, int cn, int32_t (*acc)[8]) {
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

static __device__ __forceinline__ void i4v5_compute_dyn(
        uint32_t (*sA)[16][132], uint32_t (*sB)[16][132], int buf,
        int rm, int cn, int32_t (*acc)[8]) {
    #pragma unroll 4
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

extern "C" __global__ __launch_bounds__(256, 3)
void i4v5_c8_splitk_kernel(const int8_t* __restrict__ A, const int8_t* __restrict__ B,
                           int32_t* __restrict__ P,
                           uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m,
                           uint64_t splits64) {
    __shared__ __align__(16) uint32_t sA[2][16][132];
    __shared__ __align__(16) uint32_t sB[2][16][132];
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    const int splits = static_cast<int>(splits64);
    const int total_stages = K / 128;
    const int stages_per_split = (total_stages + splits - 1) / splits;
    const int split = static_cast<int>(blockIdx.z);
    const int s0 = split * stages_per_split;
    int s1 = s0 + stages_per_split;
    if (s1 > total_stages) s1 = total_stages;
    if (s0 >= s1) return;
    const int k_stages = s1 - s0;
    const int KB = K / 2;
    const int kbase = s0 * 64;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave >> 2;
    const int wave_n = wave & 3;
    const int lane_m = lane >> 2;
    const int lane_n = lane & 3;
    const int rm = wave_m * 64 + lane_m * 8;
    const int cn = wave_n * 32 + lane_n * 8;
    const int r0 = tid >> 2;
    const int kp0 = (tid & 3) * 4;

    int tile_m = 0, tile_n = 0;
    i4v5_tile_coords(static_cast<uint32_t>(group_m), tile_m, tile_n);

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
    const int8_t* pA0 = A + static_cast<size_t>(rA0) * KB + kbase + kp0 * 4;
    const int8_t* pA1 = A + static_cast<size_t>(rA1) * KB + kbase + kp0 * 4;
    const int8_t* pB0 = B + static_cast<size_t>(rB0) * KB + kbase + kp0 * 4;
    const int8_t* pB1 = B + static_cast<size_t>(rB1) * KB + kbase + kp0 * 4;

    uint32_t ra[8], rb[8];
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
        i4v5_compute<4>(sA, sB, 0, rm, cn, acc);
        store_stage(1);
        __syncthreads();
        load_stage(ks + 2);
        i4v5_compute<4>(sA, sB, 1, rm, cn, acc);
        store_stage(0);
        __syncthreads();
    }
    for (; ks + 1 < k_stages; ++ks) {
        load_stage(ks + 1);
        i4v5_compute_dyn(sA, sB, ks & 1, rm, cn, acc);
        store_stage((ks & 1) ^ 1);
        __syncthreads();
    }
    i4v5_compute_dyn(sA, sB, (k_stages - 1) & 1, rm, cn, acc);

    int32_t* Pout = P + static_cast<size_t>(split) * M * N;
    const bool vec_ok = ((N & 3) == 0) && (tile_n + cn + 8 <= N);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int gm = tile_m + rm + i;
        if (gm < M) {
            int32_t* crow = Pout + static_cast<size_t>(gm) * N + tile_n + cn;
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
void i4v5_combine_kernel(const int32_t* __restrict__ P, int32_t* __restrict__ C,
                         uint64_t total64, uint64_t splits64) {
    const uint64_t total = total64;
    const uint64_t splits = splits64;
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    if ((total & 3) == 0) {
        const uint64_t total4 = total >> 2;
        const int4* p4 = reinterpret_cast<const int4*>(P);
        int4* c4 = reinterpret_cast<int4*>(C);
        for (uint64_t idx = i; idx < total4; idx += stride) {
            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (uint64_t sp = 0; sp < splits; ++sp) {
                const int4 v = p4[sp * total4 + idx];
                s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
            }
            c4[idx] = make_int4(s0, s1, s2, s3);
        }
    } else {
        for (uint64_t idx = i; idx < total; idx += stride) {
            int32_t s = 0;
            for (uint64_t sp = 0; sp < splits; ++sp) s += P[sp * total + idx];
            C[idx] = s;
        }
    }
}
