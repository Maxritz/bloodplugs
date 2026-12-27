// SCMU v6 experiment: Hierarchical supercluster tile scheduling.
//
// On RDNA2 a workgroup must live inside one WGP (no cross-WGP LDS, no cluster
// barrier, no WGP pinning from HIP). A "supercluster" is therefore a scheduling
// group of independent c8 workgroups: cluster geometry (CM x CN) output tiles
// whose member workgroups are consecutive in launch order and processed
// back-to-back by the hardware block scheduler, so their A/B strips overlap in
// L1/L2/Infinity Cache. No partial reduction, no cross-WGP synchronisation.
//
// Kernel: gemm_nt_i4_sc_kernel(A, B, C, M, N, K, group_m, cluster_m, cluster_n)
//   - Same 8x8 lane / 128x128 tile / 2x4 waves / 256-thread fast c8 core.
//   - Grid is 1-D: ncm*ncn*CM*CN blocks (ncm=ceil(tiles_m/CM), ncn=ceil(tiles_n/CN));
//     blocks whose tile is beyond tiles_m/tiles_n return immediately (dummy slots).
//   - Cluster members are consecutive pids: member = pid % (CM*CN),
//     mm = member / CN, nn = member % CN -> tm = cm*CM + mm, tn = cn*CN + nn.
//   - Clusters are ordered with the c8 group_m swizzle over cluster rows.
//   - cluster_m=cluster_n=1, group_m=G reproduces the frozen c8 swizzle order
//     (with a 1-D grid; tile assignment is identical).
//   - Contract: K % 128 == 0, K >= 128, A/B 16-byte aligned, C 16-byte aligned
//     when N % 4 == 0. Ragged M/N are handled by row clamp + output guards.
//
// Modes tested (i4_v6_probe.py):
//   A baseline : (CM,CN)=(1,1), group_m=4  (frozen c8 order)
//   B/C 2-pod  : (1,2) N-pair (share A), (2,1) M-pair (share B)
//   4-pod      : (2,2)
//   8-pod      : (2,4), (4,2)
//
// Isolated experiment; NOT embedded in the production blob.

#include <hip/hip_runtime.h>
#include <stdint.h>

template <int UNROLL>
static __device__ __forceinline__ void i4v6_compute(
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

static __device__ __forceinline__ void i4v6_compute_dyn(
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

// Supercluster tile coordinates from 1-D pid.
static __device__ __forceinline__ void i4v6_cluster_coords(
        int M, int N, uint32_t group_m, int CM, int CN,
        int& tile_m, int& tile_n, bool& valid) {
    const int tiles_m = (M + 127) / 128;
    const int tiles_n = (N + 127) / 128;
    const int ncm = (tiles_m + CM - 1) / CM;
    const int ncn = (tiles_n + CN - 1) / CN;
    const uint32_t pid = blockIdx.x;
    const uint32_t members = static_cast<uint32_t>(CM * CN);
    const uint32_t cid = pid / members;
    const uint32_t mem = pid - cid * members;
    uint32_t gm = group_m;
    if (gm == 0u) gm = ncm;
    if (gm > static_cast<uint32_t>(ncm)) gm = static_cast<uint32_t>(ncm);
    const uint32_t group_size = gm * static_cast<uint32_t>(ncn);
    const uint32_t gid = cid / group_size;
    const uint32_t first_m = gid * gm;
    uint32_t gma = static_cast<uint32_t>(ncm) - first_m;
    if (gma > gm) gma = gm;
    const uint32_t in_group = cid - gid * group_size;
    const int cm = static_cast<int>(first_m + (in_group % gma));
    const int cn = static_cast<int>(in_group / gma);
    const int mm = static_cast<int>(mem) / CN;
    const int nn = static_cast<int>(mem) % CN;
    const int tm = cm * CM + mm;
    const int tn = cn * CN + nn;
    valid = (tm < tiles_m) && (tn < tiles_n);
    tile_m = tm * 128;
    tile_n = tn * 128;
}

extern "C" __global__ __launch_bounds__(256)
void gemm_nt_i4_sc_kernel(const int8_t* __restrict__ A, const int8_t* __restrict__ B,
                          int32_t* __restrict__ C,
                          uint64_t M64, uint64_t N64, uint64_t K64,
                          uint64_t group_m64, uint64_t cm64, uint64_t cn64) {
    __shared__ __align__(16) uint32_t sA[2][16][132];
    __shared__ __align__(16) uint32_t sB[2][16][132];
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    const int CM = static_cast<int>(cm64), CN = static_cast<int>(cn64);
    int tile_m = 0, tile_n = 0;
    bool valid = false;
    i4v6_cluster_coords(M, N, static_cast<uint32_t>(group_m64), CM, CN, tile_m, tile_n, valid);
    if (!valid) return;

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
    const int r0 = tid >> 2;
    const int kp0 = (tid & 3) * 4;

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
        i4v6_compute<4>(sA, sB, 0, rm, cn, acc);
        store_stage(1);
        __syncthreads();
        load_stage(ks + 2);
        i4v6_compute<4>(sA, sB, 1, rm, cn, acc);
        store_stage(0);
        __syncthreads();
    }
    for (; ks + 1 < k_stages; ++ks) {
        load_stage(ks + 1);
        i4v6_compute_dyn(sA, sB, ks & 1, rm, cn, acc);
        store_stage((ks & 1) ^ 1);
        __syncthreads();
    }
    i4v6_compute_dyn(sA, sB, (k_stages - 1) & 1, rm, cn, acc);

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
