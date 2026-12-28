/* RDNA2 LLM Kernel Pack — public C ABI types and descriptors.
 *
 * Phase 0 ABI proposal (ABI version 1), standalone ROCm/HIP library.
 * No external language runtime dependency. Caller owns GPU allocations and
 * supplies a HIP stream (as an opaque void*); operations are asynchronous by
 * default and perform no hidden allocations, host copies or device-wide sync.
 */
#ifndef RDNA2_LLM_TYPES_H
#define RDNA2_LLM_TYPES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RDNA2_LLM_ABI_VERSION 1u
#define RDNA2_LLM_VERSION_MAJOR 0u
#define RDNA2_LLM_VERSION_MINOR 1u
#define RDNA2_LLM_VERSION_PATCH 0u

#if defined(_WIN32)
#  if defined(RDNA2_LLM_BUILDING)
#    define RDNA2_LLM_API __declspec(dllexport)
#  elif defined(RDNA2_LLM_USE_DLLIMPORT)
#    define RDNA2_LLM_API __declspec(dllimport)
#  else
#    define RDNA2_LLM_API
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define RDNA2_LLM_API __attribute__((visibility("default")))
#else
#  define RDNA2_LLM_API
#endif

/* Explicit status codes. No success stub is provided for unimplemented ops. */
typedef int32_t rdna2_status_t;
enum {
    RDNA2_OK = 0,
    RDNA2_ERR_INVALID_ARGUMENT = -1,
    RDNA2_ERR_INVALID_STRUCT_SIZE = -2,
    RDNA2_ERR_ABI_MISMATCH = -3,
    RDNA2_ERR_UNSUPPORTED = -4,
    RDNA2_ERR_UNSUPPORTED_ARCH = -5,
    RDNA2_ERR_UNSUPPORTED_FORMAT = -6,
    RDNA2_ERR_INVALID_SHAPE = -7,
    RDNA2_ERR_INVALID_ALIGNMENT = -8,
    RDNA2_ERR_NO_DEVICE = -9,
    RDNA2_ERR_HIP = -10,
    RDNA2_ERR_OUT_OF_MEMORY = -11,
    RDNA2_ERR_BUFFER_TOO_SMALL = -12,
    RDNA2_ERR_NOT_FOUND = -13,
    RDNA2_ERR_INTERNAL = -14
};

/* Dtypes (explicit in every tensor descriptor). */
enum {
    RDNA2_DTYPE_F32 = 0,
    RDNA2_DTYPE_F16 = 1,
    RDNA2_DTYPE_BF16 = 2,
    RDNA2_DTYPE_I8 = 3,
    RDNA2_DTYPE_I16 = 4,
    RDNA2_DTYPE_I32 = 5,
    RDNA2_DTYPE_U8 = 6
};

/* Quantised metadata layout identifiers (public, not internal kernel IDs). */
enum {
    RDNA2_META_LAYOUT_NONE = 0,
    RDNA2_META_LAYOUT_TRANSPOSED = 1,
    RDNA2_META_LAYOUT_ROW_MAJOR = 2
};

/* Explicit format identifiers live in formats.h. */

/* Caller-initialised descriptor header. First two fields of every descriptor
 * and query struct must be struct_size and abi_version. */
#define RDNA2_LLM_DESC_INIT(type) { (uint32_t)sizeof(type), RDNA2_LLM_ABI_VERSION }

typedef struct rdna2_tensor {
    void *data;                  /* device pointer; caller owns lifetime */
    uint32_t dtype;              /* RDNA2_DTYPE_* */
    uint32_t rank;               /* 1..4 */
    uint32_t reserved0;
    uint32_t reserved1;
    uint64_t dim[4];             /* logical extent per dimension */
    uint64_t stride_bytes[4];    /* byte stride per dimension; 0 = contiguous */
    uint32_t reserved[8];        /* grow only with a new ABI version */
} rdna2_tensor;

typedef struct rdna2_quant_tensor {
    const void *data;            /* packed device weights */
    uint32_t format;             /* RDNA2_FMT_* */
    uint32_t block_size;         /* format-defined block extent */
    const void *scales;          /* optional scale metadata, device pointer */
    const void *zeros;           /* optional zero/min metadata, device pointer */
    uint32_t metadata_layout;    /* RDNA2_META_LAYOUT_* */
    uint32_t flags;              /* format-specific flags (explicit enum eventually) */
    uint64_t data_bytes;
    uint64_t scale_bytes;
    uint64_t zero_bytes;
    uint32_t reserved[4];
} rdna2_quant_tensor;

typedef struct rdna2_version_info {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t version_major;
    uint32_t version_minor;
    uint32_t version_patch;
    uint32_t reserved0;
    char version_string[64];
    char build_compiler[256];
    char build_rocm[64];
    char build_arch[32];
    char build_git_commit[64];
    char build_flags[256];
} rdna2_version_info;

typedef struct rdna2_device_info {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t device_id;
    uint32_t device_count;
    char name[256];
    char gcn_arch_name[256];
    uint32_t wavefront_size;
    uint32_t compute_units;
    uint32_t max_threads_per_block;
    uint32_t regs_per_block;
    uint32_t clock_khz;
    uint32_t arch_supported;     /* 1 if this pack supports the device arch */
    uint64_t global_mem_bytes;
    uint64_t shared_mem_per_block;
    uint64_t shared_mem_per_multiprocessor;
    uint32_t reserved[8];
} rdna2_device_info;

typedef struct rdna2_capabilities {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t device_count;
    uint32_t active_device_id;
    char active_arch[256];
    uint32_t active_arch_supported;
    uint32_t kernel_registry_count;
    uint32_t kernel_available_count;
    uint32_t reserved0;
    uint64_t planned_operator_mask;     /* bit i = operator i is in catalogue */
    uint64_t implemented_operator_mask; /* bit i = operator i is callable now */
    uint64_t planned_format_mask;       /* bit i = format i is in catalogue */
    uint64_t supported_format_mask;     /* bit i = format i is implemented/validated now */
    uint32_t flags;
    uint32_t reserved[7];
} rdna2_capabilities;

/* ---------------- Operator descriptors (all have struct_size/abi_version) ---------------- */

enum {
    RDNA2_ACTIVATION_NONE = 0,
    RDNA2_ACTIVATION_SILU = 1,
    RDNA2_ACTIVATION_GELU_EXACT = 2,
    RDNA2_ACTIVATION_GELU_TANH = 3,
    RDNA2_ACTIVATION_RELU = 4,
    RDNA2_ACTIVATION_SQUARED_RELU = 5
};

enum {
    RDNA2_EPILOGUE_NONE = 0,
    RDNA2_EPILOGUE_BIAS = 1u << 0,
    RDNA2_EPILOGUE_PRODUCT = 1u << 1,
    RDNA2_EPILOGUE_SUM = 1u << 2,
    RDNA2_EPILOGUE_CAST_F16 = 1u << 3,
    RDNA2_EPILOGUE_RESIDUAL = 1u << 4
};

/* C[M,N] = alpha * A[M,K] * B[N,K]^T + beta * C, optional epilogue.
 * B is a quantised tensor with explicit format and metadata descriptors;
 * A and C carry explicit dtype/rank/dim/strides. NT row-major A/B default. */
typedef struct rdna2_matmul_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t m;
    uint64_t n;
    uint64_t k;
    uint64_t stride_a_bytes;
    uint64_t stride_b_bytes;
    uint64_t stride_c_bytes;
    float alpha;
    float beta;
    uint32_t activation;         /* RDNA2_ACTIVATION_* */
    uint32_t epilogue_flags;     /* RDNA2_EPILOGUE_* */
    const rdna2_tensor *bias;    /* optional; used only with EPILOGUE_BIAS */
    const void *residual;        /* optional device pointer; EPILOGUE_RESIDUAL */
    uint32_t layout;             /* 0 = NT row-major A[M,K], B[N,K] */
    uint32_t reserved[7];
} rdna2_matmul_desc;

typedef struct rdna2_matvec_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t m;                  /* token rows */
    uint64_t n;
    uint64_t k;
    uint64_t stride_x_bytes;
    uint64_t stride_w_bytes;
    uint64_t stride_y_bytes;
    float alpha;
    float beta;
    uint32_t activation;
    uint32_t epilogue_flags;
    const rdna2_tensor *bias;
    uint32_t reserved[8];
} rdna2_matvec_desc;

typedef struct rdna2_rmsnorm_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t rows;
    uint64_t hidden_size;
    float epsilon;
    uint32_t input_dtype;
    uint32_t output_dtype;
    uint32_t flags;              /* bit0: gemma-style (1 + weight); reserved otherwise */
    uint32_t reserved[6];
} rdna2_rmsnorm_desc;

typedef struct rdna2_layernorm_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t rows;
    uint64_t hidden_size;
    float epsilon;
    uint32_t input_dtype;
    uint32_t output_dtype;
    uint32_t flags;
    uint32_t reserved[6];
} rdna2_layernorm_desc;

typedef struct rdna2_residual_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t elements;
    float scale;
    uint32_t dtype;
    uint32_t flags;
    uint32_t reserved[6];
} rdna2_residual_desc;

enum {
    RDNA2_ROPE_LAYOUT_NORM = 0,  /* adjacent pair (2i, 2i+1) */
    RDNA2_ROPE_LAYOUT_NEOX = 1   /* split-half (i, i + rotary_dim/2) */
};
enum {
    RDNA2_ROPE_SCALING_NONE = 0,
    RDNA2_ROPE_SCALING_LINEAR = 1,
    RDNA2_ROPE_SCALING_NTK = 2,
    RDNA2_ROPE_SCALING_YARN = 3,
    RDNA2_ROPE_SCALING_LLAMA3 = 4
};
typedef struct rdna2_rope_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t batch;
    uint64_t seq_len;
    uint64_t num_heads;
    uint64_t head_dim;
    uint64_t rotary_dim;         /* <= head_dim; odd/unsupported sizes rejected */
    uint32_t pair_layout;        /* RDNA2_ROPE_LAYOUT_* */
    uint32_t scaling_mode;       /* RDNA2_ROPE_SCALING_* */
    float base_theta;
    float scale_factor;
    float ntk_alpha;
    float yarn_beta_fast;
    float yarn_beta_slow;
    uint32_t reserved[6];
} rdna2_rope_desc;

typedef struct rdna2_embedding_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t vocab_size;
    uint64_t hidden_size;
    uint32_t table_dtype;
    uint32_t out_dtype;
    uint32_t flags;
    uint32_t reserved[5];
} rdna2_embedding_desc;

typedef struct rdna2_swiglu_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t rows;
    uint64_t columns;
    uint32_t input_dtype;
    uint32_t output_dtype;
    uint32_t flags;
    uint32_t reserved[6];
} rdna2_swiglu_desc;

enum {
    RDNA2_ATTN_FLAG_CAUSAL = 1u << 0,
    RDNA2_ATTN_FLAG_ALIBI = 1u << 1,
    RDNA2_ATTN_FLAG_PAGED = 1u << 2,
    RDNA2_ATTN_FLAG_SLIDING_WINDOW = 1u << 3,
    RDNA2_ATTN_FLAG_ADDITIVE_MASK = 1u << 4
};
typedef struct rdna2_attention_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    rdna2_tensor q;
    rdna2_tensor k;              /* unused when kv_cache supplied */
    rdna2_tensor v;
    rdna2_tensor o;
    rdna2_tensor k_cache;        /* optional contiguous/paged cache */
    rdna2_tensor v_cache;
    const int32_t *block_tables; /* optional [batch, max_blocks_per_seq] device ptr */
    const uint64_t *seq_lens;    /* optional device ptr (future variable length) */
    const void *mask;            /* optional additive mask device ptr */
    const void *alibi_slopes;    /* optional device ptr */
    uint64_t batch;
    uint64_t num_q_heads;
    uint64_t num_kv_heads;
    uint64_t head_dim;
    uint64_t q_seq_len;
    uint64_t kv_seq_len;
    float scale;
    uint32_t flags;              /* RDNA2_ATTN_FLAG_* */
    uint64_t sliding_window;
    uint32_t max_blocks_per_seq;
    uint32_t block_size;         /* paged KV page size in tokens */
    uint32_t dtype;
    uint32_t reserved[8];
} rdna2_attention_desc;

typedef struct rdna2_kv_append_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    rdna2_tensor k_cache;
    rdna2_tensor v_cache;
    rdna2_tensor new_k;
    rdna2_tensor new_v;
    const int32_t *positions;    /* [batch, seq_len] device ptr */
    const int32_t *block_tables; /* optional paged cache table */
    uint64_t batch;
    uint64_t seq_len;
    uint64_t num_kv_heads;
    uint64_t head_dim;
    uint32_t flags;              /* bit0: paged cache, bit1: quantised cache */
    uint32_t block_size;
    uint32_t reserved[8];
} rdna2_kv_append_desc;

typedef struct rdna2_softmax_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t rows;
    uint64_t columns;
    float scale;
    uint32_t dtype;
    uint32_t flags;
    uint32_t reserved[6];
} rdna2_softmax_desc;

enum {
    RDNA2_SAMPLE_FLAG_GREEDY = 1u << 0,
    RDNA2_SAMPLE_FLAG_APPLY_TEMPERATURE = 1u << 1,
    RDNA2_SAMPLE_FLAG_TOP_K = 1u << 2,
    RDNA2_SAMPLE_FLAG_TOP_P = 1u << 3,
    RDNA2_SAMPLE_FLAG_MIN_P = 1u << 4,
    RDNA2_SAMPLE_FLAG_REPETITION_PENALTY = 1u << 5,
    RDNA2_SAMPLE_FLAG_FREQUENCY_PENALTY = 1u << 6,
    RDNA2_SAMPLE_FLAG_PRESENCE_PENALTY = 1u << 7,
    RDNA2_SAMPLE_FLAG_LOGIT_BIAS = 1u << 8,
    RDNA2_SAMPLE_FLAG_VOCAB_MASK = 1u << 9
};
typedef struct rdna2_sampling_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t vocab_size;
    uint64_t num_rows;
    uint32_t logits_dtype;
    uint32_t flags;
    float temperature;
    uint32_t top_k;
    float top_p;
    float min_p;
    float repetition_penalty;
    float frequency_penalty;
    float presence_penalty;
    const int32_t *history_tokens;   /* optional device ptr */
    uint64_t history_len;
    const float *logit_bias;         /* optional [vocab_size] device ptr */
    const uint32_t *vocab_mask;      /* optional [vocab_size] device ptr */
    uint64_t seed;
    uint64_t counter;                /* explicit counter-based RNG state (no hidden RNG) */
    uint32_t reserved[8];
} rdna2_sampling_desc;

typedef struct rdna2_moe_dispatch_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t num_tokens;
    uint64_t num_experts;
    uint32_t top_k;
    uint32_t capacity_factor;        /* fixed-point or 0 = unlimited; policy explicit */
    uint32_t normalize_weights;
    uint32_t flags;
    uint32_t reserved[8];
} rdna2_moe_dispatch_desc;

typedef struct rdna2_moe_combine_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t num_tokens;
    uint64_t hidden_size;
    uint64_t top_k;
    uint32_t num_experts;
    uint32_t dtype;
    uint32_t flags;
    uint32_t reserved[8];
} rdna2_moe_combine_desc;

#ifdef __cplusplus
}
#endif

#endif /* RDNA2_LLM_TYPES_H */
