/* RDNA2 LLM Kernel Pack — public capability registry and kernel records.
 *
 * Public registry records are separate from internal HIP kernel IDs; record_id
 * is a stable public identifier that may evolve with ABI versioning. Phase 0
 * defines the catalogue and returns PLANNED records only (compiled=0,
 * reachable=0). No kernel is advertised as implemented until it passes its
 * correctness/performance gates.
 */
#ifndef RDNA2_LLM_REGISTRY_H
#define RDNA2_LLM_REGISTRY_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Public operator IDs (bit positions in rdna2_capabilities masks). */
enum {
    RDNA2_OP_MATMUL = 1,
    RDNA2_OP_MATVEC_BATCH = 2,
    RDNA2_OP_RMSNORM = 3,
    RDNA2_OP_LAYERNORM = 4,
    RDNA2_OP_RESIDUAL = 5,
    RDNA2_OP_ROPE = 6,
    RDNA2_OP_ATTENTION_PREFILL = 7,
    RDNA2_OP_ATTENTION_DECODE = 8,
    RDNA2_OP_KV_APPEND = 9,
    RDNA2_OP_SWIGLU = 10,
    RDNA2_OP_EMBEDDING_GATHER = 11,
    RDNA2_OP_SOFTMAX = 12,
    RDNA2_OP_SAMPLE = 13,
    RDNA2_OP_MOE_DISPATCH = 14,
    RDNA2_OP_MOE_COMBINE = 15,
    RDNA2_OP_LAST = 16
};

/* Lifecycle labels. PLANNED is Phase 0 design-only and is never reachable. */
enum {
    RDNA2_KERNEL_STATUS_PLANNED = 0,
    RDNA2_KERNEL_STATUS_REFERENCE = 1,
    RDNA2_KERNEL_STATUS_EXPERIMENTAL = 2,
    RDNA2_KERNEL_STATUS_VALIDATED = 3,
    RDNA2_KERNEL_STATUS_PRODUCTION = 4
};

enum {
    RDNA2_ARITH_NONE = 0,
    RDNA2_ARITH_F16F16 = 1,
    RDNA2_ARITH_F32F32 = 2,
    RDNA2_ARITH_BF16 = 3,
    RDNA2_ARITH_I8I8 = 4,
    RDNA2_ARITH_I16I16 = 5,
    RDNA2_ARITH_I4I4 = 6,
    RDNA2_ARITH_W4A16 = 7,
    RDNA2_ARITH_ELEMENTWISE = 8
};

enum {
    RDNA2_EXEC_GEMM = 1,
    RDNA2_EXEC_GEMV = 2,
    RDNA2_EXEC_BATCHED_GEMV = 3,
    RDNA2_EXEC_SMALL_M_GEMM = 4,
    RDNA2_EXEC_GROUPED_GEMM = 5,
    RDNA2_EXEC_SPLIT_K = 6,
    RDNA2_EXEC_ELEMENTWISE = 7,
    RDNA2_EXEC_ATTENTION = 8,
    RDNA2_EXEC_ROPE = 9,
    RDNA2_EXEC_SAMPLING = 10,
    RDNA2_EXEC_MOE = 11
};

enum {
    RDNA2_ARCH_GFX1031 = 1u << 0
};

enum {
    RDNA2_LAYOUT_NT_ROW_MAJOR = 1ull << 0,
    RDNA2_LAYOUT_W4_META_TRANSPOSED = 1ull << 1,
    RDNA2_LAYOUT_W4_META_ROW_MAJOR = 1ull << 2,
    RDNA2_LAYOUT_STRIDED = 1ull << 3,
    RDNA2_LAYOUT_HEAD_MAJOR_KV = 1ull << 4,
    RDNA2_LAYOUT_PAGED_KV = 1ull << 5
};

/* Public kernel record. All records in Phase 0 are PLANNED with compiled=0,
 * reachable=0; tile/resource fields are zero until measured/implemented. */
typedef struct rdna2_kernel_record {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t record_id;
    char name[64];
    uint32_t op;                 /* RDNA2_OP_* */
    uint32_t status;             /* RDNA2_KERNEL_STATUS_* */
    uint32_t arithmetic;         /* RDNA2_ARITH_* */
    uint32_t execution;          /* RDNA2_EXEC_* */
    uint64_t format_mask;        /* bit i = RDNA2_FMT_i */
    uint64_t layout_mask;        /* RDNA2_LAYOUT_* */
    uint64_t arch_mask;          /* RDNA2_ARCH_* */
    uint32_t compiled;           /* 1 only if compiled into the package */
    uint32_t reachable;          /* 1 only if dispatch can select it */
    uint32_t flags;              /* feature/experimental opt-in flags */
    uint32_t reserved0;
    uint32_t tile_m;
    uint32_t tile_n;
    uint32_t tile_k;
    uint32_t workgroup_size;
    uint32_t waves_per_block;
    uint32_t vgpr;
    uint32_t lds_static_bytes;
    uint32_t lds_dynamic_max_bytes;
    uint32_t spills;
    uint32_t align_a;
    uint32_t align_b;
    uint32_t align_c;
    uint32_t align_meta;
    uint32_t reserved1[3];
    uint64_t min_m;
    uint64_t max_m;
    uint64_t min_n;
    uint64_t max_n;
    uint64_t min_k;
    uint64_t max_k;
    uint64_t reserved[8];
} rdna2_kernel_record;

#ifdef __cplusplus
}
#endif

#endif /* RDNA2_LLM_REGISTRY_H */
