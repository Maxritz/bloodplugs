# Blood SCMU Architecture Review and Revised Development Plan

**Document type:** Engineering architecture review\
**Target hardware:** AMD RDNA2, initially Radeon RX 6700 XT (`gfx1031`)\
**Project:** Blood SCMU\
**Status:** Revised proposal based on W4A16 Phase 0, Phase 1 and Phase 3
results

------------------------------------------------------------------------

## 1. Executive summary

The original Blood SCMU mode architecture remains a valid long-term
target. It should not, however, be treated as the immediate
implementation plan without revision.

The W4A16 work has advanced beyond the original roadmap:

-   Phase 0 reference and format validation is complete.
-   Phase 1 large-GEMM baseline is implemented and measured.
-   Phase 3 GEMV and batched decode are implemented, validated and
    measured.
-   The W4A16 GEMV implementation supports M = 1, 2, 4 and 8.
-   The existing 64x64 W4A16 GEMM is currently the preferred path for M
    \>= 8 on the measured workload.
-   Production C ABI integration and automatic dispatch remain pending.
-   The SCMU dispatcher architecture remains a proposal, not an
    implemented subsystem.

The most important new architectural finding is that **physical data
layout must be a first-class planning dimension**. GEMM and GEMV perform
the same logical W4A16 operation, but benefit from different metadata
layouts.

The revised architecture should make four decisions independently:

1.  **Numerical contract:** What operation and precision are required?
2.  **Physical layout:** How should weights, activations and metadata be
    stored?
3.  **Execution strategy:** GEMV, batched GEMV, GEMM or another
    validated strategy?
4.  **Kernel selection:** Which validated implementation performs best
    for this workload?

The immediate recommendation is to finish W4A16 integration and
dispatch, investigate the M=8 LDS cliff, evaluate dedicated small-M GEMM
variants, and validate the kernels on real transformer projections
before expanding the arithmetic catalogue.

------------------------------------------------------------------------

## 2. Current implementation status

  -----------------------------------------------------------------------
  Component               Status                  Notes
  ----------------------- ----------------------- -----------------------
  I4I4 production c8 GEMM Production              Preserve the existing
                                                  implementation and
                                                  embedded blob

  I4I4 GEMV               Existing                Retain as an
                                                  established execution
                                                  path

  W4A16 reference and     Complete                Canonical
  packing                                         pair-interleaved
                                                  packing and reference
                                                  implementation

  W4A16 large GEMM        Phase 1 complete        64x64 tile, BK=32

  W4A16 GEMV              Implemented             M = 1, 2, 4 and 8

  W4A16 batched decode    Implemented             Reuses loaded weight
                                                  fragments across
                                                  activation rows

  W4A16 small-M GEMM      Further optimisation    M = 16, 32 and 64
                                                  currently use the 64x64
                                                  GEMM

  W4A16 C ABI integration Pending                 Not yet part of
                                                  production dispatch

  SCMU kernel registry    Proposed                Not implemented

  SCMU dispatcher and     Proposed                Not implemented
  cost model                                      

  Transformer benchmarks  Pending                 Real projection and
                                                  layer-level validation
                                                  required
  -----------------------------------------------------------------------

### 2.1 W4A16 GEMM baseline

The Phase 1 implementation uses:

-   64x64 output tile.
-   128 threads.
-   BK=32.
-   Group size G=32.
-   Double-buffered LDS with stride 68.
-   Fused dequantisation in the staging path.
-   Three supported quantisation modes: unsigned, symmetric and signed
    two's-complement via XOR.
-   Ragged M and N guards.
-   Deterministic execution.
-   No atomics, GDS or GWS.

Reported resources:

  Resource            Result
  ----------- --------------
  VGPR                   115
  LDS           17,408 bytes
  Spills                   0
  Occupancy     7 waves/SIMD

Reported Phase 1 validation:

-   23/23 exactness checks passed.
-   Maximum error versus the FP64 FP16-dequantisation reference: \<=
    1.4e-5.
-   RMS relative error: \<= 3e-7.

Reported same-run performance:

  Shape              W4A16 TFLOPS   FP16 baseline   W4A16 / FP16
  ---------------- -------------- --------------- --------------
  1024\^3                   11.34            9.38          1.21x
  2048\^3                   13.81           13.71          1.01x
  3072\^3                   13.77           14.04          0.98x
  4096\^3                   13.76           13.79          1.00x
  128x4096x4096             11.42            9.95          1.15x
  128x11008x4096            12.96           11.45          1.13x
  512x4096x11008            13.42           13.67          0.98x

The 15-16 TFLOPS target remains a stretch objective for later scheduling
and tile optimisation, not a release requirement.

### 2.2 W4A16 GEMV and batched decode

The Phase 3 implementation adds `gemv_nt_w4a16_kernel` to
`kernels/w4a16.hip`.

Design:

-   128 threads / 4 waves.
-   One wave per output N row.
-   Grid-stride traversal over rows.
-   Padded M values in {1, 2, 4, 8}.
-   Each lane loads `uint4`, representing 32 weights and one G=32 group.
-   Dequantises a weight group once and reuses its K pairs across the
    active token rows.
-   Swizzled 1024-K activation LDS layout.
-   Conflict-free `ds_read_b128` per lane.
-   No LDS padding in the tested layout.

Reported resources:

  Resource               Result
  -------------------- --------
  VGPR                       62
  Spills                      0
  Dynamic LDS at M=1      8 KiB
  Dynamic LDS at M=2     16 KiB
  Dynamic LDS at M=4     32 KiB
  Dynamic LDS at M=8     64 KiB

Reported validation:

-   42/42 exactness checks passed.
-   Three quantisation modes.
-   Seven shapes.
-   Both metadata layouts.
-   Ragged dimensions, M padding and K=11008 tail coverage.
-   Bit-identical determinism checks.
-   Maximum error \<= 1.1e-5.
-   RMS relative error \<= 5e-7.

### 2.3 W4A16 GEMV measurements

Reported measurements use same-run FP16 baselines, 9x20 bursts, mode 1.

  --------------------------------------------------------------------------------------------------
  Shape            W4 GEMV   Microseconds/token    Packed   Tokens/s FP16 GEMV W4 / FP16 Preferred
                  row time                           GB/s                 time           path
  -------------- --------- -------------------- --------- ---------- --------- --------- -----------
  1x4096x4096    0.0358 ms                 35.8     263.5     27,918 0.0560 ms     1.56x GEMV

  1x11008x4096   0.0570 ms                 57.0     445.3     17,558 0.1023 ms     1.80x GEMV

  1x4096x11008   0.0948 ms                 94.8     267.4     10,543 0.1724 ms     1.82x GEMV

  2x4096x4096    0.0478 ms                 23.9     197.6     41,869 0.0675 ms     1.41x GEMV

  4x4096x4096    0.1126 ms                 28.2      83.8     35,522 0.1149 ms     1.02x GEMV

  8x4096x4096    0.4488 ms                 56.1      21.0     17,823 0.3244 ms     0.72x GEMM
                                                                                         preferred

  16x4096x4096   0.2213 ms                  ---       ---        --- 0.2445 ms     1.11x GEMM
                      GEMM                                                GEMM           

  32x4096x4096   0.2226 ms                  ---       ---        --- 0.2454 ms     1.10x GEMM
                      GEMM                                                GEMM           

  64x4096x4096   0.2281 ms                  ---       ---        --- 0.2527 ms     1.11x GEMM
                      GEMM                                                GEMM           
  --------------------------------------------------------------------------------------------------

The 445 GB/s result is a packed-weight effective bandwidth measurement
and is reported as cache-resident. It should not be interpreted as DRAM
bandwidth; it exceeds the stated 384 GB/s DRAM ceiling.

### 2.4 Current W4A16 dispatch conclusion

For the measured 4096x4096 workload:

     M Preferred path   Reason
  ---- ---------------- -----------------------------------------------------
     1 GEMV             1.56x versus same-run FP16 GEMV
     2 Batched GEMV     1.41x versus same-run FP16 GEMV
     4 Batched GEMV     Approximately parity with FP16 GEMV
     8 GEMM             GEMV reaches the 64 KiB LDS cliff and loses to GEMM
    16 GEMM             Existing 64x64 GEMM is faster than FP16 GEMM
    32 GEMM             Existing 64x64 GEMM is faster than FP16 GEMM
    64 GEMM             Existing 64x64 GEMM is faster than FP16 GEMM

These are measured dispatch observations for the tested workload, not
universal hard-coded boundaries. The planner must account for N, K,
layout, quantisation mode and device profile as well as M.

------------------------------------------------------------------------

## 3. Revised SCMU architecture

The original architecture remains useful, but it needs an explicit
data-layout planning layer.

### 3.1 Four independent planning decisions

``` text
Application operation
        |
        v
1. Numerical contract
   - Weight format
   - Activation format
   - Accumulation type
   - Quantisation semantics
        |
        v
2. Physical layout
   - Weight packing
   - Metadata layout
   - Tensor strides
   - Alignment and padding
        |
        v
3. Execution strategy
   - GEMV
   - Batched GEMV
   - Small GEMM
   - Large GEMM
   - Split-K / Stream-K where validated
        |
        v
4. Kernel selection
   - Device-specific capability
   - Resource limits
   - Measured performance profile
        |
        v
SCMU backend execution
```

The numerical contract, physical storage layout and execution strategy
must not be conflated.

### 3.2 Architectural layers

  -----------------------------------------------------------------------
  Layer                               Responsibility
  ----------------------------------- -----------------------------------
  Application interface               LLM inference, neural networks,
                                      general GEMM and custom operations

  SCMU execution API                  GEMM, GEMV, batched GEMV, fused
                                      operations and reductions

  Numerical and layout descriptors    Explicit operand semantics,
                                      quantisation and physical layouts

  Execution planner                   Candidate generation, shape
                                      analysis and dispatch

  Arithmetic engines                  I4I4, I8I8, I16I16, F16F16, W4A16
                                      and future modes

  Execution strategies                GEMV, batched GEMV, GEMM, Split-K,
                                      Stream-K and fused execution

  Cooperative runtime                 Workgroup mapping, LDS staging,
                                      VGPR ownership, synchronisation and
                                      resource management

  Hardware backend                    RDNA2/RDNA4-specific execution and
                                      capability definitions
  -----------------------------------------------------------------------

Arithmetic engines and execution strategies remain separate. A numerical
mode should not own global scheduling policy, and a scheduler should not
own the numerical semantics of a mode.

------------------------------------------------------------------------

## 4. Numerical mode catalogue

  Mode     Weights   Activations   Accumulation                    Status
  -------- --------- ------------- ------------------------------- ---------------------------
  I4I4     INT4      INT4          INT32                           Production
  I8I8     INT8      INT8          INT32                           Existing
  I16I16   INT16     INT16         INT32                           Existing
  F16F16   FP16      FP16          FP32                            Existing
  W4A16    INT4      FP16          FP32                            GEMM and GEMV implemented
  W4A8     INT4      INT8          INT32 plus scaling/correction   Proposed
  W4A4     INT4      INT4          INT32                           Proposed
  W8A16    INT8      FP16          FP32                            Proposed
  W8A8     INT8      INT8          INT32                           Proposed

Do not expand the arithmetic catalogue until the W4A16 execution family
is integrated and validated in real workloads.

Every numerical mode must declare:

-   Input encoding.
-   Quantisation granularity and axis.
-   Scale and zero-point encoding.
-   Signedness.
-   Packing scheme.
-   Rounding behaviour.
-   Accumulation type.
-   Overflow behaviour.
-   Output encoding.
-   Numerical tolerance and reference implementation.

The scheduler may only select implementations compatible with the
caller's numerical policy.

------------------------------------------------------------------------

## 5. Physical layout architecture

### 5.1 Logical format versus physical layout

A logical quantisation format describes the meaning of the values. A
physical layout describes how those values are stored and accessed.

**Logical W4A16 contract:**

-   INT4 weight encoding.
-   FP16 activations.
-   Group size 32 for the current implementation.
-   Pair-interleaved weight packing.
-   Defined signedness and zero-point semantics.
-   FP32 accumulation.
-   Defined output conversion.

**Physical layout descriptor:**

-   Weight packing layout.
-   Metadata layout.
-   Tensor strides.
-   Alignment.
-   Padding.
-   Quantisation axis.
-   Preferred access pattern.
-   Device-specific layout constraints.

The execution planner must be able to distinguish two physical
representations of the same logical tensor.

### 5.2 W4A16 metadata layouts

The measured results show that the best metadata layout differs by
execution strategy.

  Metadata layout          GEMM          GEMV
  ------------------------ ------------- -----------
  Transposed `[K/32, N]`   Preferred     Slower
  Row-major `[N, K/32]`    Alternative   Preferred

For 1x4096x4096, reported metadata-layout timings were:

  Layout                          GEMV latency
  ------------------------ -------------------
  Row-major `[N, K/32]`      35.8 microseconds
  Transposed `[K/32, N]`     65.2 microseconds

The row-major representation allows a warp's 32 groups to be accessed as
a coalesced 64-byte load, rather than 32 cache-line gathers in the
transposed arrangement.

Both layouts are supported by the current implementation through flags
bit 2 (`BP_W4_META_ROW=4`).

**Design decision:** preserve transposed metadata for GEMM and row-major
metadata for GEMV unless further measurements justify a different
representation.

### 5.3 Metadata preparation

Metadata preparation should be an explicit model-loading or
weight-preparation operation.

``` text
Quantised model weights
        |
        v
Validate quantisation contract
        |
        v
Prepare execution layouts
        |
        +------ GEMM metadata: transposed
        |
        +------ GEMV metadata: row-major
        |
        v
Execution-ready SCMU weights
```

Do not transpose or rebuild metadata on every matrix invocation.

Evaluate whether both representations should be retained simultaneously.
Metadata is smaller than the packed weight matrix, but its duplication,
upload cost and cache footprint still need to be measured.

------------------------------------------------------------------------

## 6. Revised W4A16 execution family

### 6.1 GEMV: M=1

Use the dedicated W4A16 GEMV path.

Priorities:

-   Coalesced packed-weight loads.
-   Row-major metadata.
-   Fused dequantisation.
-   Multiple independent memory requests.
-   Low register pressure.
-   Efficient output-channel parallelism.
-   No full dequantised weight matrix.

### 6.2 Batched GEMV: M=2 and M=4

Reuse loaded weight fragments across activation rows.

Priorities:

-   Preserve weight reuse.
-   Avoid unnecessary activation staging.
-   Keep LDS use below residency cliffs.
-   Measure latency per token as well as total invocation latency.
-   Compare against same-run FP16 batched baselines.

### 6.3 M=8 crossover

The current M=8 GEMV uses 64 KiB of activation LDS for 8 rows and
K=4096:

\[ 8 `\times 4096`{=tex} `\times 2`{=tex} = 65536 `\text{bytes}`{=tex}
\]

The measured W4A16 GEMV latency is 0.4488 ms, while the existing W4A16
GEMM takes 0.2283 ms.

The GEMM is therefore the preferred path for this measured shape.

The planner should not choose GEMV simply because the kernel supports
M=8.

### 6.4 Small-M GEMM: M=16, 32 and 64

The existing 64x64 GEMM currently handles these shapes and is
approximately 1.10-1.11x faster than the same-run FP16 GEMM baseline.

Dedicated small-M variants remain worth investigating:

-   16x64.
-   32x64.
-   64x64 control.

A smaller M tile may reduce unnecessary accumulator work and register
pressure. It may also reduce weight reuse and increase weight traffic.
The result must be measured.

### 6.5 Large GEMM

Retain the existing 64x64, BK=32 kernel as the reference implementation
while Phase 2 tuning proceeds.

The 15-16 TFLOPS target is a stretch objective. Do not compromise
correctness or production stability to pursue it.

------------------------------------------------------------------------

## 7. M=8 LDS optimisation experiments

The current M=8 GEMV configuration reaches 64 KiB of activation staging.
Investigate whether K-chunked staging can reduce the LDS footprint while
preserving enough reuse.

For eight FP16 activation rows:

    K chunk   Activation staging footprint
  --------- ------------------------------
        256                          4 KiB
        512                          8 KiB
       1024                         16 KiB
       2048                         32 KiB
       4096                         64 KiB

These figures describe one activation buffer and exclude other
allocations.

Test:

1.  Single-buffer K-chunked staging.
2.  Double-buffered K-chunked staging.
3.  LDS reuse across output channels.
4.  Reloading activations from cache.
5.  Different wave-to-row ownership.
6.  Different activation prefetch distances.

Measure:

-   Total kernel latency.
-   LDS footprint.
-   VGPR.
-   Occupancy.
-   Activation bytes fetched.
-   Weight bytes fetched.
-   Synchronisation overhead.
-   Numerical correctness.

A smaller LDS footprint does not automatically mean a faster kernel.
Repeated activation loads and additional synchronisation may erase the
occupancy benefit.

Keep GEMM as the M=8 fallback unless an alternative demonstrates a
repeatable end-to-end win.

------------------------------------------------------------------------

## 8. Execution strategy catalogue

  -----------------------------------------------------------------------
  Strategy                Purpose                 Status
  ----------------------- ----------------------- -----------------------
  GEMM                    General matrix          Existing
                          multiplication          

  GEMV                    Single-row              Existing
                          matrix-vector operation 

  Batched GEMV            Reuse weights across a  W4A16 implemented
                          small number of rows    

  Small-M GEMM            Efficient medium-small  Optimisation pending
                          M workloads             

  Split-K                 Increase parallelism by Experimental
                          partitioning K          

  Stream-K                Reduce tile             Experimental
                          quantisation and        
                          scheduling imbalance    

  Fused execution         Remove intermediate     Planned
                          memory traffic          

  Persistent execution    Reduce repeated         Research
                          scheduling and launch   
                          overhead                
  -----------------------------------------------------------------------

### 8.1 Split-K and Stream-K

Keep both as optional scheduling strategies.

Their cost models must include:

-   Partial-buffer size.
-   Partial-result traffic.
-   Reduction cost.
-   Additional launches.
-   Accumulation order.
-   Atomic or synchronisation overhead where applicable.

Do not integrate an experimental strategy globally because it wins on
one shape.

### 8.2 Fused execution

Initial fusion candidates:

-   W4A16 dequantisation plus GEMM.
-   GEMM plus bias.
-   GEMM plus scaling.
-   GEMM plus activation.
-   Gate/up projection with shared input staging.
-   MLP projection epilogues.

Fusion must be measured against the unfused path. Increased VGPR usage,
LDS pressure or occupancy loss can make a fused kernel slower.

### 8.3 Persistent execution

Persistent execution is a research strategy, not an immediate
requirement.

It should use:

-   Bounded global work queues.
-   Atomic work assignment.
-   Explicit ownership.
-   Bounded progress.
-   No WGP pinning assumption.
-   No unsafe cross-workgroup spin barrier.

Do not make GDS or GWS a dependency of the current Windows ROCm path
without a separately validated runtime and hardware access mechanism.

------------------------------------------------------------------------

## 9. SCMU kernel registry

The proposed registry should separate what a kernel can execute from
what the performance profile says it should execute.

### 9.1 Capability record

A kernel capability record should declare:

-   Arithmetic mode.
-   Execution mode.
-   Supported layouts.
-   Supported dimensions.
-   Alignment requirements.
-   Tile dimensions.
-   BK.
-   Group size.
-   Accumulation type.
-   VGPR.
-   LDS.
-   Workgroup size.
-   Supported architectures.
-   Numerical reference.
-   Determinism and concurrency properties.

Example:

``` cpp
struct ScmuKernelCapability {
    ScmuArithmeticMode arithmetic;
    ScmuExecutionMode execution;

    ScmuLayoutCapability layouts;

    uint32_t min_m, max_m;
    uint32_t min_n, max_n;
    uint32_t min_k, max_k;

    uint32_t tile_m, tile_n, tile_k;
    uint32_t vgpr;
    uint32_t lds_bytes;
    uint32_t workgroup_size;

    ScmuArchitectureMask architectures;
};
```

This is a proposed interface, not an existing project API.

### 9.2 Performance profile

Keep empirical measurements separate from capability declarations.

A performance profile should record:

-   Device and architecture.
-   Driver and compiler versions.
-   Kernel build identifier.
-   Shape and layout.
-   Quantisation mode.
-   Warm-up policy.
-   Timing method.
-   Median and distribution.
-   Throughput.
-   Resource data.
-   Correctness result.
-   Benchmark provenance.

A kernel may support a shape but perform poorly on it. Capability must
not imply dispatch preference.

------------------------------------------------------------------------

## 10. Revised execution planner

The planner should generate valid candidates, estimate cost and select
from measured implementations.

### 10.1 Request descriptor

A request should include:

``` cpp
struct ScmuMatmulDesc {
    uint32_t m, n, k;

    ScmuWeightFormat weight_format;
    ScmuActivationFormat activation_format;
    ScmuOutputFormat output_format;
    ScmuAccumulationType accumulation;

    ScmuQuantizationDesc quantization;
    ScmuLayoutDesc layout;

    ScmuOperation operation;
    ScmuNumericalPolicy numerical_policy;

    ScmuFlags flags;
};
```

The descriptor must represent logical numerical semantics and physical
layout independently.

### 10.2 Candidate generation

For a W4A16 request, candidates might include:

-   W4A16 GEMV.
-   W4A16 batched GEMV.
-   W4A16 small GEMM.
-   W4A16 large GEMM.
-   W4A16 Split-K, once validated.

The planner must not silently substitute W4A4, W4A8 or another numerical
mode unless the caller explicitly permits the conversion and its
numerical policy allows it.

### 10.3 Cost model

Estimate complete operation time:

\[ `\widehat{T}`{=tex} = T\_{`\text{launch}`{=tex}}+
T\_{`\text{memory}`{=tex}}+ T\_{`\text{staging}`{=tex}}+
T\_{`\text{compute}`{=tex}}+ T\_{`\text{reduction}`{=tex}}+
T\_{`\text{sync}`{=tex}} \]

Include:

-   Output tile count.
-   K-stage count.
-   Workgroup count.
-   Occupancy constraints.
-   LDS and VGPR usage.
-   Weight traffic.
-   Activation traffic.
-   Metadata traffic.
-   Partial-result traffic.
-   Number of launches.
-   Layout conversion or preparation cost where applicable.

### 10.4 Dispatch policy

1.  Reject candidates that violate correctness, layout or resource
    constraints.
2.  Generate only candidates supported by the kernel registry.
3.  Estimate cost using device-specific calibration.
4.  Prefer measured profiles over generic theoretical estimates.
5.  Select the lowest predicted latency when confidence is adequate.
6.  Fall back to a known validated implementation when confidence is
    low.

Do not benchmark every possible kernel during normal inference.

------------------------------------------------------------------------

## 11. Memory and cooperative runtime

The runtime should make memory movement and resource use explicit.

  -----------------------------------------------------------------------
  Scope                   Resources               Purpose
  ----------------------- ----------------------- -----------------------
  Wave                    VGPR                    Operand fragments and
                                                  accumulators

  Workgroup               LDS                     Shared operand staging

  Device                  Global memory and cache Weights, activations
                                                  and partial results
  -----------------------------------------------------------------------

For W4A16:

``` text
VRAM:
  Packed INT4 weights
  Quantisation metadata
        |
        v
Coalesced global loads
        |
        v
LDS staging
        |
        v
Unpack and dequantise
        |
        v
VGPR fragments
        |
        v
FP16 multiply / FP32 accumulation
        |
        v
Output
```

The full dequantised weight matrix should not be materialised as an
intermediate.

The runtime must record and respect:

-   VGPR usage.
-   LDS usage.
-   Workgroup size.
-   Waves per workgroup.
-   Register-limited occupancy.
-   LDS-limited occupancy.
-   Spill count.
-   Architecture-specific limits.

RDNA2 workgroup-local cooperation uses LDS and workgroup barriers.
Independent WGPs do not share one common LDS allocation. Device-wide
coordination must use mechanisms that are actually supported and
validated by the active runtime.

------------------------------------------------------------------------

## 12. Transformer integration

The next major validation step is real transformer projection workloads.

Initial operators:

  Operation                     SCMU relevance
  ----------------------------- ---------------------------------------
  QKV projection                GEMM/GEMV dispatch
  Attention output projection   GEMM/GEMV dispatch
  Gate/up projection            GEMM and possible shared-input fusion
  Down projection               GEMM
  RMSNorm                       Separate specialised operator
  RoPE                          Separate specialised operator
  Attention                     Separate specialised operator

A representative layer path:

``` text
Input activations
       |
       v
RMSNorm
       |
       v
QKV projections
       |
       v
RoPE
       |
       v
Attention
       |
       v
Output projection
       |
       v
Residual / norm
       |
       v
Gate and Up projections
       |
       v
SiLU and gating
       |
       v
Down projection
       |
       v
Residual output
```

Each matrix projection should use the SCMU planner. Attention and
normalisation can remain separate operators.

Benchmark actual model weights and activation distributions, not only
synthetic matrices.

Required workloads:

-   Single-token decode.
-   Small-batch decode.
-   128-token prefill.
-   512-token prefill.
-   2048-token prefill.
-   Representative QKV and MLP projections.
-   Full transformer layer execution.

Measure end-to-end latency, tokens per second, weight traffic and
numerical quality.

------------------------------------------------------------------------

## 13. Autotuning and experiment management

Autotuning should be a first-class subsystem, but it should not
destabilise production kernels.

For every experiment, record:

-   Arithmetic mode.
-   Execution mode.
-   Physical layout.
-   Tile dimensions.
-   Wave arrangement.
-   BK.
-   LDS strides.
-   Unroll factor.
-   VGPR and LDS usage.
-   Occupancy.
-   Static instruction counts.
-   Correctness.
-   Median runtime and variability.
-   Effective bandwidth and throughput.
-   Device and toolchain provenance.

Maintain three experiment categories:

1.  Production kernels.
2.  Validated experimental kernels.
3.  Rejected experiments, with reasons.

Build a Pareto frontier. Prefer candidates that improve performance
without unacceptable resource cost or regressions elsewhere.

Previously rejected experiments should remain documented so the
optimiser does not repeatedly rediscover known failures.

------------------------------------------------------------------------

## 14. Revised roadmap

  Phase                  Work                                        Status
  ---------------------- ------------------------------------------- --------------------------
  W4A16 Phase 0          Reference and format validation             Complete
  W4A16 Phase 1          Large-GEMM baseline                         Complete
  W4A16 Phase 2          Large-GEMM schedule and tile optimisation   Pending
  W4A16 Phase 3          GEMV and batched decode                     Implemented and measured
  W4A16 Phase 4          C ABI integration and production dispatch   Pending
  W4A16 Phase 5          Transformer benchmarks                      Pending
  SCMU architecture      Descriptors and kernel registry             Proposed
  SCMU planner           Shape-, layout- and device-aware dispatch   Proposed
  SCMU fusion            Fused projections and MLP operations        Proposed
  Arithmetic expansion   W4A8 and W4A4                               Later

### Recommended implementation sequence

1.  Integrate W4A16 GEMV into the C ABI behind an explicit feature flag.
2.  Add deterministic dispatch for validated M=1, 2 and 4 GEMV paths.
3.  Use the existing W4A16 GEMM for M=8 and larger until further
    measurements justify a different choice.
4.  Add explicit metadata-layout selection and validation.
5.  Investigate K-chunked activation staging for M=8.
6.  Benchmark 16x64 and 32x64 small-M GEMM variants against the 64x64
    control.
7.  Build the kernel registry and performance-profile format.
8.  Add the shape- and layout-aware planner.
9.  Validate on real transformer projections.
10. Expand arithmetic modes only after W4A16 integration is stable.

------------------------------------------------------------------------

## 15. Acceptance criteria

  -----------------------------------------------------------------------
  Area                                Acceptance requirement
  ----------------------------------- -----------------------------------
  Existing I4I4                       No production regression

  W4A16 GEMM                          Preserve Phase 1 numerical and
                                      performance baselines

  W4A16 GEMV                          Preserve 42/42 reported checks

  GEMV metadata                       Correctly support both physical
                                      metadata layouts

  M=1 and M=2                         Preserve measured advantage over
                                      same-run FP16 GEMV

  M=4                                 Preserve performance or document
                                      any regression

  M=8                                 Dispatch to the measured faster
                                      path

  Small-M GEMM                        Beat the 64x64 control before
                                      replacing it

  Planner                             Select only numerically and
                                      structurally valid candidates

  Layout preparation                  No repeated unnecessary metadata
                                      transformation

  Memory                              No unintended full-weight
                                      dequantisation

  Transformer tests                   Demonstrate end-to-end benefit on
                                      real projections

  Production integration              Existing INT4 c8 and embedded blob
                                      remain unchanged unless separately
                                      approved
  -----------------------------------------------------------------------

For all performance gates, retain raw measurements, warm-up policy,
timing methodology and toolchain details.

------------------------------------------------------------------------

## 16. Final architectural decisions

The original SCMU architecture remains the correct long-term direction,
with these refinements:

1.  **Numerical semantics and physical storage layout are separate
    concepts.**
2.  **Kernel capability and measured dispatch preference are separate
    records.**
3.  **Execution crossover points are measured, not inferred from nominal
    kernel support.**
4.  **Metadata preparation is an explicit model-loading operation.**
5.  **W4A16 integration takes priority over adding more arithmetic
    formats.**
6.  **Production I4I4 c8 remains protected while the new execution
    system develops.**
7.  **The SCMU dispatcher architecture is a proposed subsystem until
    implemented and tested.**

The strongest immediate milestone is a production-safe W4A16 execution
family with layout-aware dispatch:

-   GEMV for validated low-M decode workloads.
-   Batched GEMV where weight reuse produces a measured benefit.
-   Existing GEMM for M=8 and larger until alternatives prove better.
-   Dedicated small-M GEMM experiments.
-   Large-GEMM Phase 2 optimisation.
-   Real transformer projection benchmarks.

**The central design principle remains: no arithmetic kernel should own
global scheduling policy, and no scheduler should own the numerical
semantics of an arithmetic kernel. The revised addition is that neither
should own or assume a universal physical tensor layout.**
