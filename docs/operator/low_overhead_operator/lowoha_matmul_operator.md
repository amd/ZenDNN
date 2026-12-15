(Copyright (c) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.)

# LowOHA MatMul Operator

## Table of Contents

- [Overview](#overview)
- [General MatMul Operation](#general-matmul-operation)
- [Core API: `matmul_direct`](#core-api-matmul_direct)
- [Parameters Structure](#parameters-structure)
- [Usage Examples](#usage-examples)
- [Reorder Quantization](#reorder-quantization-source-quantization-via-reorder)
- [Weight Caching and Reordering](#weight-caching-and-reordering)
- [Clearing Weight Caches](#clearing-weight-caches)
- [Zero-Point Compensation Caching (INT8)](#zero-point-compensation-caching-int8)
- [Backend Selection](#backend-selection)

## Overview

The LowOHA MatMul Operator is the primary matrix multiplication API in ZenDNN — a high-performance, low-overhead matrix multiplication operator designed for latency-sensitive inference workloads. It provides a direct, function-based interface (`matmul_direct`) to native kernels and backend libraries (AOCL-DLP and oneDNN) with built-in weight caching and fused post-operations, making it the recommended entry point for most inference paths (model serving, LLM decoding, batched MatMul, INT8 / WOQ quantized inference).

Key characteristics:

- **Minimal execution overhead** — direct function call with no operator-factory or object-construction cost on the hot path
- **Repeated weight reuse** — reordered weights are cached across calls and keyed on the weight pointer
- **Backend-native post-operation fusion** — post-ops, INT8, and WOQ paths exposed directly to the backend
- **Direct control over execution parameters** — the caller picks dtypes, layout, threading, and (optionally) the backend algorithm

For the operator-factory-based API (`matmul_operator_t`, used for graph-style composition and framework integration patterns), see [MatMul Operator](../tensor_operator/matmul_operator.md).

## General MatMul Operation

Let:

- *A* ∈ ℝ<sup>mxk</sup> or ℝ<sup>bsxmxk</sup>: Input Matrix or Batched Input Matrix
- *B* ∈ ℝ<sup>kxn</sup> or ℝ<sup>bsxkxn</sup>: Weight Matrix or Batched Weight Matrix
- *C* ∈ ℝ<sup>mxn</sup> or ℝ<sup>bsxmxn</sup>: Output Matrix or Batched Output Matrix
- *Bias* ∈ ℝ<sup>1xn</sup>: Optional Bias vector
- *Alpha* (*α*): Scaling factor for the matrix product
- *Beta* (*β*): Scaling factor for the output (for accumulation)
- *Post_ops(x)*: Optional activation, binary or sum post operations (e.g., ReLU, GELU, `binary_add`, `sum`, etc.)
- *Transpose(A, B)*: Optional transpose operation on matrices A or B

The computation can be expressed as:

$$
C = \text{PostOps}(\alpha \cdot (A \cdot B) + \beta \cdot C + \text{Bias})
$$

A `sum` post-op adds the destination as the call found it, *C₀*, at its place in the chain: the chain's value *x* becomes *x* + *s* · (*C₀* − *z*), with *s* the sum's scale and *z* its zero point. β · *C* reads the same *C₀*. See [Sum Post-Op](#sum-post-op).

### LowOHA MatMul Flow Diagram

```text
       Input A                            Weights B
  ([M x K] or [BS x M x K])         ([K x N] or [BS x K x N])
    (Optional:                          (Constant weights:
 dynamic quant to S8/U8)            reorder cached on first call)
       |                                    |
       +------------------x-----------------+
                          |
                       MatMul    ← alpha * (A x B) + beta * C
                          |
                   +------v------+
                   |   Add Bias  |
                   +------v------+
                   | Scale / ZP  |  ← INT8 dequant or WOQ dequant
                   +------v------+
                   |   Post-Op   |  ← Activation / Binary Op / Sum (fused)
                   +------v------+
                       Output C
```

## Core API: `matmul_direct`

The primary interface for LowOHA MatMul is the `matmul_direct` function:

```cpp
status_t matmul_direct(
  const char layout,           // 'r' for row-major
  const bool transA,           // Transpose input matrix A
  const bool transB,           // Transpose weight matrix B
  const int M,                 // Number of rows in A (and C)
  const int N,                 // Number of columns in B (and C)
  const int K,                 // Number of columns in A / rows in B
  const float alpha,           // Scaling factor for A*B
  const void *src,             // Input matrix A
  const int lda,               // Leading dimension of A
  const void *weight,          // Weight matrix B
  const int ldb,               // Leading dimension of B
  const void *bias,            // Optional bias vector (can be nullptr)
  const float beta,            // Scaling factor for output C
  void *dst,                   // Output matrix C
  const int ldc,               // Leading dimension of C
  const bool is_weights_const, // Whether weights are constant (enables caching)
  matmul_batch_params_t batch_params, // Batch parameters (batch sizes and strides)
  matmul_params params         // LowOHA parameters (dtypes, post-ops, quantization)
);
```

## Parameters Structure

### `matmul_batch_params_t`

Structure for batch dimensions and strides:

```cpp
struct matmul_batch_params_t {
  int Batch_A;                    // Batch size for source tensor (default: 1)
  int Batch_B;                    // Batch size for weight tensor (default: 1)
  size_t batch_stride_src;        // Source elements between batches (-1 = auto-calculate)
  size_t batch_stride_wei;        // Weight elements between batches (-1 = auto-calculate)
  size_t batch_stride_dst;        // Destination elements between batches (-1 = auto-calculate)
};
```

### `matmul_params`

The main configuration structure for LowOHA MatMul:

```cpp
struct matmul_params {
  matmul_data_types dtypes;                  // Data types for tensors
  std::vector<matmul_post_op> postop_;       // Post-operations
  matmul_quantization_params_t quant_params; // Quantization parameters
  char mem_format_a;                         // Memory format for A ('n'=non-reordered, 'r'=reordered)
  char mem_format_b;                         // 'n'=raw, 'r'=caller-prepacked
  reorder_format_tag reorder_format;         // 'r' layout; any => A16W4 AOCL, other supported contracts native
  matmul_algo_t lowoha_algo;                 // Per-call override; unset defaults supported dense/INT8/DA8W4 calls to native
  int32_t num_threads;                       // Number of threads (0 = auto)
  std::string plugin_op;                     // Plugin op name
  bool dynamic_quant;                        // Enable dynamic quantization of source (default: false)
  int32_t weight_cache_type;                 // Per-call weight cache mode (0=disabled, 1=out-of-place, 2=allow in-place, needs a writable weight buffer; capped by ZENDNNL_MATMUL_WEIGHT_CACHE env var). GGML packs are the exception: their writable normalization is library-owned and internally admits mode 2; the process setting still caps it.
  size_t wei_buffer_capacity_bytes;          // Available bytes at weight pointer (0 = derive raw extent); validates prepacked buffers and enables INT8 in-place when large enough.
};
```

For `mem_format_b = 'r'`, pass the same input `reorder_format_tag` that the
framework supplied to `reorder_direct`. The tag is not an output of reorder and
is never mutated. A default-constructed `any` tag resolves A16W4 WOQ
(BF16×S4/U4, non-dynamic) to AOCL-DLP. Every other supported contract—BF16,
FP32, FP16, INT8, and DA8W4—resolves to native BRGEMM when its execution ISA
is available (AOCL-DLP otherwise), unless
`ZENDNNL_MATMUL_ALGO` is one of the supported format-directed values:
`aocl_dlp_blocked`, `native_brgemm_blocked`, or `moe_custom_kernel`. Explicit
API tags and per-call algorithms override the environment. The only legal
explicit pairs are AOCL/AOCL-blocked, native/native-blocked, and either CK
physical tag/CK; mismatches return failure before execution. The
per-call algorithm is not visible to `reorder_direct`: a caller selecting
`aocl_dlp_blocked` per call must pass concrete `packed_format::aocl_dlp` to
both reorder and MatMul rather than `any`, which may produce native bytes.
The
`moe_custom_kernel_split_halves` tag is required for a CK prepack derived from
canonical `[gate | up]` columns and is validated against fused SiLU/GELU before
the buffer is aliased. Dimensions, quantization,
threading, capacity and CK layout inputs stay in their existing API parameters;
the tag contains only the packed-format selector. `unspecified` and unknown
formats are rejected.

A partitioned BMM that shares one weight and has a source zero-point stays out-of-place under mode 2, even when the blocked image already equals `k*n`.

### `matmul_data_types`

Specifies the data types for each tensor:

```cpp
struct matmul_data_types {
  data_type_t src;      // Input data type
  data_type_t wei;      // Weight data type
  data_type_t dst;      // Output data type
  data_type_t bias;     // Bias data type
  data_type_t compute;  // Computation type
};
```

**Supported Combinations:**

| Src Type | Weight Type | Bias Type | Dst Type | Notes |
|----------|-------------|-----------|-------------|-------|
| F32 | F32 | F32 | F32 | Standard floating-point |
| BF16 | BF16 | F32/BF16 | F32/BF16 | Mixed-precision BFloat16 |
| F16 | F16 | F32/F16 | F16/F32 | Half-precision (requires AVX512-FP16, except on the native BRGEMM). No scales or zero-points. |
| BF16 | S4/U4 | F32/BF16 | F32/BF16 | Weight-only (`dynamic_quant=false`). Source stays BF16. S4 is symmetric (no zero-point). U4 is asymmetric (weight zero-point required, S8 or BF16). |
| BF16/F32/S8 | S4 | F32/BF16 | F32/BF16 | W4A8 (`compute=s8`, no zero-points). A BF16 or F32 source requires `dynamic_quant=true`. S8 source requires `dynamic_quant=false`; an omitted source scale is read as 1. An F32 source writes an F32 destination. See [W4A8](#w4a8-symmetric-w4--a8). |
| BF16/F32/S8 | F4_E2M1 | F32/BF16/F16 | F32/BF16 | MXFP4 (`compute=s8`, no zero-points), group-matmul custom kernel only. Weight scale is `f8_e8m0` with dims `{K/32, N}`. A BF16 or F32 source requires `dynamic_quant=true`. S8 source requires `dynamic_quant=false` and its source scale. The source scale is per token `{M, 1}` or per block `{M, K/32}`. Destination is BF16 or F32. See [MXFP4](#mxfp4-f4_e2m1-weights-f8_e8m0-scales). |
| BF16/F32/S8 | F4_E2M1 | F32/BF16/F16 | F32/BF16 | NVFP4: MXFP4's contract with `f8_e4m3` weight scales of dims `{K/16, N}` and one F32 `wei_global_scale`. A per-block source scale is `{M, K/16}`. See [NVFP4](#nvfp4-f4_e2m1-weights-f8_e4m3-scales-f32-global). |
| S8 | S4 | F32/BF16 | F32 | GGML Q4_0. Packed symmetric S4 with an S8 source. Source scale is per-token or per-group. No zero-point. |
| U8/S8 | S8 | F32/BF16/S8/U8/S32 | F32/BF16/S8/U8/S32/F16 | INT8. U8 source scale is per-tensor only. An S8 per-token or per-group source scale writes F32 or BF16 only. S32, S8, U8, and F16 outputs need a per-tensor source scale. |
| BF16/F32 | S8 | F32/BF16/S8/U8 | F32/BF16/S8/U8 | INT8. No S32 or F16 output. A per-token source scale writes F32 or BF16 only. |

> **Note:** The default F16 MatMul uses native BRGEMM, which needs the native AVX-512 base ISA and can widen F16 internally. An explicitly selected non-native F16 route requires AVX512-FP16 and returns `status_t::isa_unsupported` without it. F32, BF16, and F16 matmul have no scales and no zero-points.

### `matmul_post_op`

Defines a single post-operation:

```cpp
struct matmul_post_op {
  post_op_type_t po_type;      // Type of post-operation
  void *buff;                  // Buffer for binary ops (nullptr for activations and sum)
  data_type_t dtype;           // Data type of the buffer
  std::vector<int64_t> dims;   // Dimensions of the buffer
  float alpha;                 // Alpha parameter (sum: scale, 1 when left NaN)
  float beta;                  // Beta parameter (sum: zero point)
};
```

**Supported Post-Op Types:**

| Post-Op Type | Description | Requires Buffer |
|--------------|-------------|-----------------|
| `post_op_type_t::relu` | Rectified Linear Unit | No |
| `post_op_type_t::gelu_erf` | GELU (erf variant) | No |
| `post_op_type_t::gelu_tanh` | GELU (tanh variant) | No |
| `post_op_type_t::swish` | SiLU / Swish | No |
| `post_op_type_t::sigmoid` | Sigmoid | No |
| `post_op_type_t::tanh` | Hyperbolic Tangent | No |
| `post_op_type_t::clip` | Element-wise Clip to `[alpha, beta]` (lower, upper); where the native BRGEMM is selected, an infinite bound leaves that side open | No |
| `post_op_type_t::mish` | Mish | No |
| `post_op_type_t::hardswish` | `x * max(0, min(1, alpha * x + beta))`; with `alpha` left NaN the standard hardswish, `alpha = 1/6` and `beta = 1/2`; see [Hardswish and Clip](#hardswish-and-clip) | No |
| `post_op_type_t::hardsigmoid` | `max(0, min(1, alpha * x + beta))`; with `alpha` left NaN the standard hardsigmoid, `alpha = 1/6` and `beta = 1/2`; see [Hardswish and Clip](#hardswish-and-clip) | No |
| `post_op_type_t::binary_add` | Element-wise Add | Yes |
| `post_op_type_t::binary_mul` | Element-wise Multiply | Yes |
| `post_op_type_t::binary_sub` | Element-wise Subtract: the result minus the tensor | Yes |
| `post_op_type_t::binary_div` | Element-wise Divide: the result divided by the tensor | Yes |
| `post_op_type_t::sum` | Adds `alpha * (dst - beta)`, dst as the call found it; see [Sum Post-Op](#sum-post-op) | No |

> **Note:** On AOCL-DLP INT8 `sym_quant` / `dynamic_quant` kernel paths, the `mish` post-op is rejected by `validate_matmul_direct_inputs` (input validation runs by default unless `ZENDNNL_DIAGNOSTICS_ENABLE=0`). A call that asks for the native BRGEMM (see [Native BRGEMM](#native-brgemm)) takes it on those calls, except on GGML packed weights other than the dense Q4_0, Q4_K and Q8_0 forms described below.

> **Note:** `matmul_direct` also takes the `post_op_type_t::elu`, `square`, `abs`, `sqrt`, `exp`, `log` and `softmax` post-ops (`softmax` over each output row). Native BRGEMM (`ZENDNNL_MATMUL_ALGO=3`, or `lowoha_algo = matmul_algo_t::native_brgemm_blocked`) applies them, and `hardswish`, `hardsigmoid`, `binary_sub` and `binary_div`, on the BF16, INT8 and FP32 calls it serves. The AOCL-DLP chain does not map them: a call explicitly routed to AOCL-DLP, runs on the reference kernel when its chain holds one of them, or is refused where that kernel does not serve it, and a `pooling` post-op is refused; see [AOCL-DLP route](#aocl-dlp-route).

**Binary Post-Op Dimensions:**

For binary post-ops (`binary_add`, `binary_mul`, `binary_sub` and `binary_div`), the `dims` field specifies the tensor shape:

| Operation | Dims | Shape | Description |
|-----------|------|-------|-------------|
| MM (Matrix Multiply) | 2D | `{M, N}` | Element-wise operation on output |
| BMM (Batched Matrix Multiply) | 2D | `{M, N}` | Same values broadcast to all batches |
| BMM (Batched Matrix Multiply) | 3D | `{Batch, M, N}` | Different values per batch |

#### Hardswish and Clip

A `hardswish` post-op gives `x * max(0, min(1, alpha * x + beta))`, as oneDNN's `eltwise_hardswish` does. With `alpha` left NaN (the default) it is the standard hardswish, `alpha = 1/6` and `beta = 1/2`, whatever `beta` holds; with `alpha` given, `beta` is read as given (0 by default), and both must be finite (`status_t::failure` otherwise, with the checks on). The native BRGEMM, the reference kernel and oneDNN apply it. The AOCL-DLP chain does not map it: a call with it that runs on the AOCL-DLP route runs on the reference kernel, as with the other post-ops the chain does not map (see [AOCL-DLP route](#aocl-dlp-route)). The Tensor Operator API does not take it.

A `hardsigmoid` post-op gives `max(0, min(1, alpha * x + beta))`, as oneDNN's `eltwise_hardsigmoid` does, with the defaults and the rules of `hardswish`. `binary_sub` subtracts the tensor at `buff` from the result and `binary_div` divides the result by it, over the operand shapes of `binary_add`. The same kernels apply the three: the native BRGEMM, the reference kernel and oneDNN, and a call with one on the AOCL-DLP route runs on the reference kernel. The Tensor Operator API takes none of them.

A `clip` post-op clips to `[alpha, beta]`, both finite; an `alpha` left NaN is the default lower bound, 0, and a bound that is NaN or infinite is refused (`status_t::failure`, with the checks on). Where the native BRGEMM is selected, for the process (`ZENDNNL_MATMUL_ALGO` of `3` or `6`, or `ZENDNNL_BMM_ALGO` of `3` or `6` for a batched call without `lowoha_algo`) or by the call (a native `lowoha_algo`), a bound of minus or plus infinity is taken and leaves its side open, so `clip(0, +inf)` is relu, as oneDNN's `eltwise_clip` of a one-sided clamp; only a NaN bound is refused. The native BRGEMM clips at the bounds as given. A route such a call runs on instead takes an infinite bound as the largest finite value of its side: of F32, or of int32 for an S32, S8 or U8 destination, whose AOCL-DLP kernels read the bounds as int32 values (for such a destination the upper bound is 2147483520, the largest float below 2^31, so an S32 result above it is clipped to it). No other finite result changes.

#### Sum Post-Op

A `sum` post-op adds the destination as the call found it, *C₀*, at its place in the post-op chain, as oneDNN's sum post-op does: the chain's value *x* becomes *x* + `alpha` · (*C₀* − `beta`). `alpha` is the scale (1 when left NaN, the default) and `beta` the zero point. *C₀* is read in the destination's data type before the call writes dst, so β · *C* and the sum both read the values the call found, in every batch of a batched call.

On an INT8 call the sum, like every post-op, applies after the source and weight scales and before the destination scale and zero point: it adds `alpha * (C0 - beta)`, with *C₀* the quantized values dst held, to the dequantized result, and the destination scale and zero point then quantize the sum.

```cpp
matmul_post_op sum_op;
sum_op.po_type = post_op_type_t::sum;
sum_op.alpha = 0.5f;  // scale; leave it NaN for 1
sum_op.beta = 0.0f;   // zero point; nonzero only with an S8 / U8 destination
params.postop_.push_back(sum_op);
```

Rules (checked by `validate_matmul_direct_inputs`, which runs by default unless `ZENDNNL_DIAGNOSTICS_ENABLE=0`):
- `buff` stays `nullptr`, and `dtype` is `data_type_t::none` or the destination type. `dims` and `leading_dim` are not read.
- `alpha` is finite; `beta` is an integer that int32 holds, nonzero only with an S8 or U8 destination.
- A call takes at most one sum post-op; a second returns `status_t::failure`, with the checks on or off.

Where it runs:
- **AOCL-DLP** (`aocl_dlp`, `aocl_dlp_blocked`): before anything writes dst, the call copies `alpha * (C0 - beta)` of every matrix of dst into one F32 buffer, M x N values for a single call and batch x M x N for a batched one, and the chain adds the buffer as a `binary_add` at the sum's place. The copy costs that buffer and one pass over dst per call; a call whose copy does not fit in `size_t`, or cannot be allocated, returns `status_t::failure` with dst untouched.
- **oneDNN** (`onednn`, `onednn_blocked`): `append_sum(alpha, beta)` at the sum's place. oneDNN adds β · *C* as a sum at the head of the chain; with a nonzero beta, a sum post-op that leads the chain without a zero point joins it, as one sum of scale `beta + alpha`. It does not join when `beta + alpha` is not finite, or on an S8 / U8 source into an S32, S8 or U8 destination, where β · *C* belongs in the integer sum before the source and weight scales and the sum post-op after them (see [AOCL-DLP route](#aocl-dlp-route)). oneDNN takes a sum zero point only over an S8 or U8 source. A call oneDNN does not take this way returns `status_t::unimplemented` when it asks for oneDNN and kernel selection keeps it there, and runs on AOCL-DLP when dynamic dispatch picked oneDNN. A call kernel selection moves off oneDNN for another reason (an M = 1 call of an F32 source, for one) runs on AOCL-DLP.
- **Reference kernel**: at the sum's place in the chain.
- **Every other kernel** (the batched SGEMM, the auto tuner, and the MoE custom kernel) does not apply it: a call that asks for one of them runs on AOCL-DLP instead, or on the reference kernel in a build without AOCL-DLP. The calls without a sum on the same weight stay on the kernel asked for, which may read the weight raw, so the moved call keeps its weight cache at mode 1 at most. An auto-tuner call on non-constant weights or in a batch runs under dynamic dispatch instead, as any such call does, and may stay on oneDNN as above.
- **Native BRGEMM**: at the sum's place in the chain. Each tile reads the values of dst that it then stores over (after a softmax, the row it finishes), so the call copies nothing. It does not apply a sum under a gated activation: that call goes back to the default route, as [Native BRGEMM](#native-brgemm) describes for the calls it does not serve, which refuses it.
- **Refused** with `status_t::unimplemented`, dst untouched: a column-major call, `group_matmul_direct`, and a gated activation.

The Tensor Operator API ([MatMul Operator](../tensor_operator/matmul_operator.md)) does not take the sum post-op: creating a `matmul_context_t` with it fails.

### `matmul_quantization_params_t`

Quantization scale and zero-point parameters for quantized operations (WOQ and INT8):

```cpp
struct matmul_quantization_params_t {
  /**
   * Individual quantization parameter (scale or zero-point)
   * 
   * Dimensions determine quantization granularity:
   *   - Per-tensor:  dims = {1} or {1,1}  → single scale for entire tensor
   *   - Per-channel: dims = {1, N}        → one scale per output channel
   *   - Per-group:   dims = {G, N}        → G groups along K, where G = K/group_size
   */
  struct matmul_quant_t {
    const void *buff;              // Pointer to scale/zero-point data
    data_type_t dt;                // Scale: f32/bf16. INT8 zero-point: s8/u8/s32. WOQ U4 weight ZP: s8 or bf16.
    std::vector<int64_t> dims;     // Dimensions of the quantization tensor
  };
  
  matmul_quant_t src_scale;     // Source tensor scale (for INT8)
  matmul_quant_t wei_scale;     // Weight tensor scale (required for WOQ and INT8)
  matmul_quant_t dst_scale;     // Destination tensor scale (for INT8)
  matmul_quant_t src_zp;        // Source tensor zero-point (for INT8 asymmetric quantization)
  matmul_quant_t wei_zp;        // Weight tensor zero-point (for WOQ asymmetric or INT8)
  matmul_quant_t dst_zp;        // Destination tensor zero-point (for INT8)
  matmul_quant_t wei_global_scale; // F32 multiplier on top of wei_scale (NVFP4 only)
};
```

**INT8 Quantization Granularity:**

| Buffer  | Scale Granularity (mandatory)              | Zero-Point Granularity (when present) |
|---------|--------------------------------------------|----------------------------------------|
| Input   | Per-tensor, per-token, or per-group        | Per-tensor                             |
| Weights | Per-tensor, per-channel, or per-group      | Per-tensor                             |
| Output  | Per-tensor                                 | Per-tensor                             |

> **Note:**
> - Zero-points are not supported when input or weight scales are per-token or per-group.
> - Only bf16 and f32 output data types are supported when input or weight scales are per-token or per-group; a call that asks for the native BRGEMM also takes u8, s8 and s32 outputs there (not f16).

**INT8 Source Scale Granularity Details:**

| Granularity | Scale Dims | Description |
|-------------|------------|-------------|
| Per-tensor  | `{1}` or `{1, 1}` | Single scale for entire source matrix |
| Per-token   | `{M, 1}` | One scale per row (token) of the source matrix |
| Per-group   | `{M, G}` | G groups along K dimension, where G = K/group_size |

**INT8 Weight Scale Granularity Details:**

| Granularity | Scale Dims | Description |
|-------------|------------|-------------|
| Per-tensor  | `{1}` or `{1, 1}` | Single scale for entire weight matrix |
| Per-channel | `{1, N}` | One scale per output channel (column) |
| Per-group   | `{G, N}` | G groups along K dimension (G = K/group_size) |

> **Note:** When both source and weight use per-group scales, the number of groups (G) must match. `group_size = K / G`. Per-tensor shapes may also be `{}`. Per-channel weight scales may also be `{N}`.

**INT8 source × weight scale pairs:**

Scales are F32 or BF16. A zero-point, when present, is per-tensor: source and weight zero-points are S32, S8, or U8; the destination zero-point is S8, U8, or S32. Destination scale and destination zero-point are per-tensor. A zero-point is not combined with a per-token or per-group scale.

| Source | Source scale | Weight scale | Zero-point | Output |
|--------|--------------|--------------|------------|--------|
| U8 or S8 | per-tensor | per-tensor | none, or per-tensor source and/or weight | U8, S8, S32, F32, BF16, F16 |
| U8 or S8 | per-tensor | per-channel | none, or per-tensor source and/or weight | U8, S8, S32, F32, BF16, F16 |
| S8 | per-token | per-channel | none | F32, BF16 |
| S8 | per-token | per-group | none | F32, BF16 |
| S8 | per-group | per-group (same G) | none | F32, BF16 |
| S8, M = 1 | per-token (one element) | per-group | none | F32, BF16 |
| S8 | per-tensor | per-group | none | F32, BF16 |
| BF16 or F32 | per-tensor | per-tensor | none, or per-tensor source | BF16 source: F32, BF16, S8, U8. F32 source: F32, BF16, S8, U8 |
| BF16 or F32 | per-tensor | per-channel | none, or per-tensor source | same as the row above |
| BF16 or F32 | per-token | per-channel | none | F32, BF16 |

A per-group BF16 or F32 source is quantized to S8 first, then uses the S8 per-group row. A per-token source is not paired with a per-tensor weight. A per-group source is not paired with a per-channel or per-tensor weight.

On the [AOCL-DLP route](#aocl-dlp-route), per-group weight scales `{G, N}` need a group size `K / G` that is a multiple of 4. The S8 rows with F32 or BF16 output run on AOCL-DLP's sym-quant kernel when the source scale is per-token or per-group, when the weight scale is per-group, or at M = 1 with one source value and a per-channel or per-group weight scale. That kernel reads F32 weight scales, or weight scales of the source scale's type; BF16 weight scales with F32 source scales return `status_t::unimplemented` there. The other rows take BF16 weight scales with either source scale type.

**WOQ Quantization Granularity for weights:**

The source is plain BF16. It has no scale and no zero-point. Weight scales are F32 or BF16. S4 has no zero-point. U4 requires a zero-point, S8 or BF16. The U4 zero-point granularity is chosen separately from the scale. `group_size` follows the scale: `K` for per-tensor and per-channel, `K / G` for per-group. A per-group size other than `K` is even.

| Weight scale | U4 zero-point |
|--------------|---------------|
| per-tensor | per-tensor, per-channel, or per-group |
| per-channel | per-tensor, per-channel, or per-group |
| per-group | per-tensor, per-channel, or per-group (same G when both are per-group) |

> **Note:** WOQ requires `is_weights_const = true` for weight reordering and caching.

### W4A8 (symmetric W4 + A8)

Symmetric 4-bit weights with **s8** activations at GEMM time (AOCL-DLP `sym_quant`, the custom kernel, or the native BRGEMM). Distinct from WOQ, which keeps **bf16** activations. Destination is **bf16** or **f32**. Scale tensors accept **f32** or **bf16**. No `src_zp` / `wei_zp`. `dtypes.compute` must be **s8**. A call that asks for the native BRGEMM (see [Native BRGEMM](#native-brgemm)) also takes **f16** weight and source scales.

Two entry contracts:

| Entry | Src dtype | `dynamic_quant` | Who quantizes A | `src_scale.buff` |
|-------|-----------|-----------------|-----------------|------------------|
| **Dynamic** | BF16 or F32 | `true` | Library at runtime | Optional (computed if null); `dims`/`dt` required |
| **Static** | S8 (pre-quantized) | `false` | Caller | Optional (read as ones if null) |

`s8` source with `dynamic_quant = true` is rejected. `bf16` source with `dynamic_quant = false` is **WOQ**, not W4A8.

| Tensor  | Caller dtype | Compute dtype | Scale dtype | Scale granularity | Zero-point |
|---------|--------------|---------------|-------------|-------------------|------------|
| Source  | BF16 or F32 (dynamic), or S8 (static) | S8 | F32, BF16; F16 on the native BRGEMM | Per-token `{M, 1}` or per-group `{M, G}` (`{1, 1}` only when `M == 1`) | Not supported |
| Weights | S4 (packed)  | S8            | F32, BF16; F16 on the native BRGEMM | Per-group `{G, N}` (G = K / group_size; `{1, N}` is one group over K) | Not supported (symmetric) |
| Output  | BF16 or F32 (F32 for an F32 source) | —             | —           | —                 | —          |

> **Notes:**
> - **Backends:** with the algorithm unset, an eligible DA8W4 call defaults to native BRGEMM when AVX512-VNNI is available. Explicit AOCL/custom-kernel policy retains its route. A call that explicitly asks for blocked native BRGEMM (`ZENDNNL_MATMUL_ALGO=3`, or `lowoha_algo = matmul_algo_t::native_brgemm_blocked`) may use a raw W4A8 weight or a dense GGML Q4_0/Q4_K pack; GGML Q4 is unpacked once to raw S4 plus `{G, N}` scales before native runs.
> - **Shape constraints:** `src_scale` dims `{M, 1}` or `{M, G}` (`G` matching `wei_scale.dims[0]`); `wei_scale` dims `{G, N}` with `N` matching the matmul `N`; `K` divisible by `G`; `K / G` (group size) a multiple of 4. Compact `{M, 1}` scales are broadcast to `{M, G}` in the AOCL path before GEMM.
> - **Default source scale:** a static call without `src_scale.buff` reads it as 1, as oneDNN does. `matmul_direct` makes it `{M, 1}` ones of the weight scale's type (F32 or BF16; F16 on the native BRGEMM) in its copy of `params`; the caller's buffers are not modified. This holds for raw weights and for weights prepacked by AOCL-DLP (`mem_format_b = 'r'`). The weight scale is never defaulted: its dims give the group count of a prepacked weight, so a prepacked W4A8 weight, or a prepacked S8 weight with a per-token or per-group source scale over several rows, is rejected without one. At `M = 1` a one-value S8 source scale looks the same as a per-tensor one, so on a prepacked S8 weight the weight scale's form picks the kernel: `{1, N}` (or `{G, N}`) runs the sym-quant kernel and needs a sym-quant prepack (`sym_group_size`); `{N}`, or no weight scale, runs the classic kernel and needs a classic prepack. The default applies only in `matmul_direct`: `group_matmul_direct` / MoE static W4A8, MXFP4 (which requires its source scale) and GGML packed weights are not defaulted, nor is a call with a zero-point or dynamic quantization. W4A8 with `Batch_B > 1` is rejected, with or without a source scale, unless `batch_stride_wei = 0` (one weight shared by every batch): the default batch stride of several packed S4 weight matrices is out of bounds. The rejection precedes building the default scale.
> - **vs WOQ:** WOQ is bf16×s4 with `dynamic_quant = false`. W4A8 uses the symmetric grouped blocked weight layout, not the weight-only s4 layout.

### MXFP4 (`f4_e2m1` weights, `f8_e8m0` scales)

OCP MX FP4 weights: 4-bit E2M1 codes with one power-of-two E8M0 scale per 32 elements along K, declared by data type alone:

| Field | Value |
|-------|-------|
| `dtypes.wei` | `f4_e2m1` — two codes per byte in the weight's element order, the even linear index in the low nibble (the s4 convention): with `transB = true` (`[N, K]`) a byte holds two neighbouring k, with `transB = false` two neighbouring n |
| `quant_params.wei_scale` | `dt = f8_e8m0`, `dims = {K/32, N}`, the raw E8M0 bytes (2^(e-127); 0xFF is NaN) |
| `dtypes.src` / `dynamic_quant` | `bf16` or `f32` with `dynamic_quant = true`, or pre-quantized `s8` with `dynamic_quant = false` |
| `quant_params.src_scale` | f32 or bf16, per token `{M, 1}` or per block `{M, K/32}` (one per row and E8M0 block; dynamic quantization then quantizes each block on its own). `buff` is required for an s8 source |
| `dtypes.dst` / `dtypes.compute` | `bf16` or `f32` / `s8`. The kernel fuses a gated activation into a bf16 store, except SiLU or GELU with a bias. Into a destination N wide, any other gated call runs the activation in place after the kernel; into a narrower one it is refused before any work |

Not part of the contract: zero points, destination quantization, post-ops, batching, caller-reordered (`mem_format_b='r'`) or GGML-packed weights, non-constant weights. `validate_mxfp4_inputs` checks the whole contract for every `f4_e2m1` call, and `group_matmul_direct` applies it to every active expert, refusing a call that mixes MXFP4 with other weight types.

The types have one role each: `f4_e2m1` is a weight type, and `f8_e8m0` and `f8_e4m3` (NVFP4) are the weight scales of an `f4_e2m1` weight. Both entries refuse any other use, such as `f8_e8m0` scales on `s8` or `s4` weights, an `f8_e8m0` weight, or any of the types as a source, destination, bias, zero point or post-op buffer, and refuse a `wei_global_scale` on any call but NVFP4. None of the types has a kernel in the legacy `matmul_operator_t` or reorder operator, which refuse it too.

**Backend: the group-matmul custom kernel only.** Grouped calls run ALGO 3; `matmul_direct` sends every MXFP4 call through its one-op grouped route, so dense layers reach the same kernel (a prompt reaches its prompt-tile executor). No other backend reads `f4_e2m1`, and a call the custom kernel cannot serve fails instead of falling back:

- a grouped scheduler pinned to ALGO 1, 2, 5 or 6 (`ZENDNNL_GRP_MATMUL_ALGO`, or `ZENDNNL_GRP_MATMUL_AUTO_{PROMPT,DECODE}_ALGO` for the call's phase). N-tile flat parallel, the W8A8 interceptor, declines MXFP4, which then runs ALGO 3;
- `ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL=0`, or a CPU without AVX-512 VNNI (`status_t::isa_unsupported`);
- more than 256 active experts, `transA`, `alpha != 1`, `beta != 0`, or an `N` that the kernel's pack width (32 or 64) does not divide;
- a NaN scale, or any refusal the kernel can only make while preparing the call (`execution_path = error_mxfp4_no_ck`);
- for `matmul_direct`, a per-call `lowoha_algo` other than `none` / `moe_custom_kernel`. The scalar `ZENDNNL_MATMUL_ALGO` chooses among backends that do not read `f4_e2m1` and does not apply.

These refusals, the role rule above and the whole MXFP4 contract run outside the diagnostic gate: `ZENDNNL_DIAGNOSTICS_ENABLE=0` skips validation but opens no path to another backend and drops no part of the call. The custom kernel's prepack API (`weight_prepack_size` and `reorder_direct` with `prepack.format_tag.format = packed_format::moe_custom_kernel`) packs `bf16`, `f16` and `s8` weights only; it refuses `f4_e2m1` rather than pack it as another type.

> **Notes:**
> - **Decode:** the kernel maps each code through a lookup table to twice its value plus 12, an exact u8 in [0, 24] for VPDPBUSD's unsigned side, and removes the 12 with each source row's per-group sum. A call with at least 256 KiB of source (M x K summed over its experts) computes the sums once, before the tiles run; a smaller call computes them in each tile. It folds each E8M0 scale's halving into the pack (`byte - 1`), so the hot loop reads one scale byte per group. Scales of 2^-126 and below flush to zero.
> - **Range:** when an o-block's largest halved scale exceeds 2^100, the pack lowers that o-block's scales by the excess and the kernel restores it after the source scale, so the f32 sums stay finite for any E8M0 scale. Scales that fall below 2^-126 in that o-block flush to zero. Real checkpoints sit far below 2^100 and pack unchanged.
> - **Packing:** the custom kernel packs the weight and its scales together, out of place, and caches the pack by weight address and scale-buffer address and stride: the weight and its scales must stay constant while the weights are in use.

### NVFP4 (`f4_e2m1` weights, `f8_e4m3` scales, f32 global)

NVFP4 weights use MXFP4's E2M1 codes with one E4M3 scale per 16 elements along K and one f32 global per weight, so each weight is `code * block_scale * global`. The scale type selects the format, and the contract is MXFP4's apart from these fields:

| Field | Value |
|-------|-------|
| `quant_params.wei_scale` | `dt = f8_e4m3`, `dims = {K/16, N}`, the raw OCP E4M3 bytes, subnormals included. The NaN bytes `0x7F` and `0xFF` fail the call |
| `quant_params.wei_global_scale` | `dt = f32`, `dims = {}` or `{1}`, non-null. A multiplier, as ModelOpt's `weight_scale_2`; compressed-tensors stores the inverse as `weight_global_scale`, so pass `1 / weight_global_scale` for its checkpoints |
| `quant_params.src_scale` | as MXFP4, with a per-block scale of `{M, K/16}` |

Each expert of a grouped call carries its own global. `routed_fused_moe_direct` takes the experts' globals stacked as `{E, 1}` and slices one per expert; `{}` or `{1}` applies one global to every expert, and a bare `{E}` is refused. A fused MoE takes the down projection's globals in `fused_moe.down_global_scale`. A call missing a global, or with one of another type or shape, is refused before any work, and every format other than NVFP4 refuses a global.

**Backend: the group-matmul custom kernel only**, with every MXFP4 refusal above. A call cannot mix NVFP4 and MXFP4 experts.

> **Notes:**
> - **Decode:** the codes decode as MXFP4's. The pack keeps the E4M3 bytes as they are, one per block, and the kernel converts them to f32 in the hot loop. It folds the code decode's halving into the global, since an E4M3 byte cannot always be halved exactly, and forms each row's final factor (source scale times `0.5 * global`) in f64. The factor is applied as one f32 multiply when it is zero or a normal f32, and in f64 otherwise.
> - **Per-block source scales:** when a row's largest block scale lies outside [2^-64, 2^64], the row's scales are divided by a power of two that brings it near 1, and a block whose scale is more than f32's range below the largest then underflows to zero and drops out of the dot product, even when the exact result is representable.
> - **Packing:** the global stays out of the pack and is read on every call. The NVFP4 and MXFP4 packs of one weight are cached under separate keys.

**Supported Data Types for Scales and Zero Points by Backend:**

| Quant Mode | Tensor  | Parameter  | DLP Backend                        | OneDNN Backend                      |
|------------|---------|------------|------------------------------------|-------------------------------------|
| INT8       | Source  | Scale      | F32, BF16                          | F32                                 |
| INT8       | Source  | Zero-Point | S32, S8, U8                        | S32                                 |
| INT8       | Weights | Scale      | F32, BF16                          | F32                                 |
| INT8       | Weights | Zero-Point | S32, S8, U8                        | S32                                 |
| INT8       | Output  | Scale      | F32, BF16                          | F32, BF16 *(BF16 converted to F32)* |
| INT8       | Output  | Zero-Point | S8, U8, S32                        | S32                                 |
| WOQ (S4)   | Weights | Scale      | F32, BF16                          | ✗ *(WOQ always dispatches to DLP)*  |
| WOQ (S4)   | Weights | Zero-Point | ✗ *(symmetric, no zero-point)*     | ✗ *(WOQ always dispatches to DLP)* |
| WOQ (U4)   | Weights | Scale      | F32, BF16                          | ✗ *(WOQ always dispatches to DLP)*  |
| WOQ (U4)   | Weights | Zero-Point | S8, BF16                           | ✗ *(WOQ always dispatches to DLP)*  |
| W4A8      | Source  | Scale      | F32, BF16 (F16 on the native BRGEMM) | ✗ *(W4A8 never runs on oneDNN)*    |
| W4A8      | Weights | Scale      | F32, BF16 (F16 on the native BRGEMM) | ✗ *(W4A8 never runs on oneDNN)*    |
| MXFP4     | Source  | Scale      | ✗ *(custom kernel: F32, BF16)*     | ✗ *(custom kernel only)*            |
| MXFP4     | Weights | Scale      | ✗ *(custom kernel: F8_E8M0)*       | ✗ *(custom kernel only)*            |
| NVFP4     | Source  | Scale      | ✗ *(custom kernel: F32, BF16)*     | ✗ *(custom kernel only)*            |
| NVFP4     | Weights | Scale      | ✗ *(custom kernel: F8_E4M3, plus an F32 global)* | ✗ *(custom kernel only)* |

> **Notes:**
> - **WOQ Routing:** WOQ is supported by the AOCL-DLP backend only. With `packed_format::any`, BF16×S4/U4 is packed directly as AOCL-DLP and executes on AOCL-DLP. A caller-owned prepack explicitly tagged `native_brgemm` uses the existing native-to-AOCL adapter.
> - **WOQ metadata:** A weight scale is required, with F32 or BF16 storage and per-tensor, per-channel (`{N}` / `{1,N}`), or per-group (`{G,N}`) shape. A partial-K group must divide K and have even size. Native-packed S4 is symmetric and rejects a weight zero point. U4 requires an S8 or BF16 zero point with the same shape choices; a per-group zero point must use the scale's group count.
> - **W4A8 Routing:** Eligible raw or native-prepacked DA8W4 defaults to native BRGEMM when AVX512-VNNI is available. An explicit non-native algorithm retains its route. A selected dense GGML Q4_0/Q4_K call enters the same native S4 path; Q4_K keeps its F32 `{K/32, N}` affine offset.
> - **MXFP4 and NVFP4 Routing:** both are supported by the group-matmul custom kernel only; see [MXFP4](#mxfp4-f4_e2m1-weights-f8_e8m0-scales) and [NVFP4](#nvfp4-f4_e2m1-weights-f8_e4m3-scales-f32-global).
> - **S4 vs U4:** S4 weights use symmetric quantization (no zero-point). U4 weights use asymmetric quantization with zero-point.
> - **U4 Zero-Point Domain:** The dequantization formula for U4 depends on the zero-point data type. See the dequantization formulas in the WOQ key points section below for details.

## Usage Examples

### Example 1: BF16 MatMul with Multiple Post-Ops

```cpp
int lowoha_matmul_bf16_fused_ops_example() {
  using namespace zendnnl::lowoha::matmul;
  
  int M = 64, N = 128, K = 256;
  int lda = K, ldb = N, ldc = N;
  
  // Allocate BF16 matrices (stored as uint16_t)
  std::vector<uint16_t> A_bf16(M * K);
  std::vector<uint16_t> B_bf16(K * N);
  std::vector<uint16_t> C_bf16(M * N);
  std::vector<float> bias(N, 0.0f);
  
  // Binary add tensor
  std::vector<uint16_t> add_tensor(M * N);
  
  // Configure data types
  matmul_data_types dtypes;
  dtypes.src = data_type_t::bf16;
  dtypes.wei = data_type_t::bf16;
  dtypes.dst = data_type_t::bf16;
  dtypes.bias = data_type_t::f32;
  dtypes.compute = data_type_t::f32;
  
  // Configure post-operations: GELU -> Binary Add
  matmul_params params;
  params.dtypes = dtypes;
  
  // Post-op 1: GELU
  matmul_post_op gelu_op;
  gelu_op.po_type = post_op_type_t::gelu_erf;
  gelu_op.buff = nullptr;
  gelu_op.dtype = data_type_t::none;
  gelu_op.dims = {M, N};
  params.postop_.push_back(gelu_op);
  
  // Post-op 2: Binary Add
  matmul_post_op add_op;
  add_op.po_type = post_op_type_t::binary_add;
  add_op.buff = add_tensor.data();
  add_op.dtype = data_type_t::bf16;
  add_op.dims = {M, N};
  params.postop_.push_back(add_op);
  
  // Configure batch parameters
  matmul_batch_params_t batch_params;
  batch_params.Batch_A = 1;
  batch_params.Batch_B = 1;
  
  // Execute MatMul
  status_t status = matmul_direct(
    'r', false, false,
    M, N, K,
    1.0f,
    A_bf16.data(), lda,
    B_bf16.data(), ldb,
    bias.data(),
    0.0f,
    C_bf16.data(), ldc,
    true,  // is_weights_const (enables caching)
    batch_params,
    params
  );
  
  return (status == status_t::success) ? 0 : -1;
}
```

### Example 2: Batched MatMul

```cpp
int lowoha_batched_matmul_example() {
  using namespace zendnnl::lowoha::matmul;
  
  int batch_size = 16;
  int M = 32, N = 64, K = 128;
  int lda = K, ldb = N, ldc = N;
  
  // Allocate batched matrices
  std::vector<float> A(batch_size * M * K, 1.0f);  // Batched input
  std::vector<float> B(K * N, 0.5f);               // Shared weights
  std::vector<float> C(batch_size * M * N, 0.0f);  // Batched output
  std::vector<float> bias(N, 0.0f);
  
  // Configure data types
  matmul_data_types dtypes;
  dtypes.src = data_type_t::f32;
  dtypes.wei = data_type_t::f32;
  dtypes.dst = data_type_t::f32;
  dtypes.bias = data_type_t::f32;
  dtypes.compute = data_type_t::f32;
  
  matmul_params params;
  params.dtypes = dtypes;
  
  // Configure batch parameters
  matmul_batch_params_t batch_params;
  batch_params.Batch_A = batch_size;  // Batched input
  batch_params.Batch_B = 1;           // Shared weights
  
  // Execute batched MatMul
  status_t status = matmul_direct(
    'r', false, false,
    M, N, K,
    1.0f,
    A.data(), lda,
    B.data(), ldb,
    bias.data(),
    0.0f,
    C.data(), ldc,
    true,  // is_weights_const (enables caching)
    batch_params,
    params
  );
  
  return (status == status_t::success) ? 0 : -1;
}
```

### Example 3: WOQ MatMul with BF16 Input and S4 Weights (Symmetric)

This example demonstrates Weight-Only Quantization (WOQ) with signed 4-bit weights and per-group quantization, commonly used in LLM inference:

```cpp
int lowoha_woq_bf16s4_matmul_example() {
  using namespace zendnnl::lowoha::matmul;
  
  // Matrix dimensions
  constexpr int M = 16, K = 128, N = 64;
  constexpr int GROUP_SIZE = 32;              // Typical group size for LLM quantization
  constexpr int NUM_GROUPS = K / GROUP_SIZE;  // = 4 groups
  
  // Create weight scale tensor (per-group: {NUM_GROUPS, N})
  std::vector<float> wei_scale(NUM_GROUPS * N);
  for (int g = 0; g < NUM_GROUPS; ++g) {
    for (int n = 0; n < N; ++n) {
      wei_scale[g * N + n] = 1.0f + 0.1f * g;  // Varying scales per group
    }
  }
  
  // Create S4 packed weights (2 values per byte)
  size_t packed_weight_size = (K * N + 1) / 2;
  std::vector<int8_t> weights(packed_weight_size);
  int8_t s4_val = 1 & 0x0F;
  int8_t packed_val = s4_val | (s4_val << 4);  // Same value in both nibbles
  std::fill(weights.begin(), weights.end(), packed_val);
  
  // Create BF16 input (stored as int16_t)
  std::vector<int16_t> input(M * K);
  std::fill(input.begin(), input.end(), 0x3F80);  // BF16 representation of 1.0f
  
  // Output tensor
  std::vector<float> output(M * N, 0.0f);
  
  // Configure data types for WOQ
  matmul_data_types dtypes;
  dtypes.src = data_type_t::bf16;
  dtypes.wei = data_type_t::s4;
  dtypes.dst = data_type_t::f32;
  dtypes.bias = data_type_t::none;
  dtypes.compute = data_type_t::none;
  
  matmul_params params;
  params.dtypes = dtypes;
  
  // Setup per-group quantization parameters
  params.quant_params.wei_scale.buff = wei_scale.data();
  params.quant_params.wei_scale.dt = data_type_t::f32;
  params.quant_params.wei_scale.dims = {NUM_GROUPS, N};
  
  // Batch parameters
  matmul_batch_params_t batch_params;
  batch_params.Batch_A = 1;
  batch_params.Batch_B = 1;
  
  // Execute WOQ MatMul
  status_t status = matmul_direct(
    'r', false, false,
    M, N, K,
    1.0f,
    input.data(), K,
    weights.data(), N,
    nullptr,  // no bias
    0.0f,
    output.data(), N,
    true,  // is_weights_const (required for WOQ)
    batch_params,
    params
  );
  
  return (status == status_t::success) ? 0 : -1;
}
```

**Key Points for WOQ:**

- **S4 Weight Packing**: Weights are stored as 4-bit signed integers (range [-8, 7]), with 2 values packed per byte (low nibble and high nibble). S4 uses symmetric quantization — no zero-point is passed to the AOCL-DLP kernel.
- **U4 Weight Packing**: Weights are stored as 4-bit unsigned integers (range [0, 15]), with 2 values packed per byte. U4 uses asymmetric quantization with a zero-point. The zero-point data type can be `s8` (integer domain) or `bf16` (float domain), which determines the dequantization formula.
- **Quantization Granularity**: Per-group quantization divides K dimension into groups, each with its own scale (and zero-point for U4). The group size must be even and must divide K evenly.
- **Constant Weights**: `is_weights_const = true` is required for WOQ to enable weight reordering and caching.
- **Dequantization Formula (S4)**: `dequant_value = s4_weight * scale`
- **Dequantization Formulas (U4)**: The formula depends on the zero-point data type:

| Zero-Point Type | Formula | Description |
|-----------------|---------|-------------|
| `s8` (integer domain) | `dequant = (u4_weight - zp) * scale` | Standard affine dequantization with integer zero-point |
| `bf16` (float domain) | `dequant = (u4_weight - 8) * scale + zp` | Asymmetric dequantization with midpoint shift (8 = midpoint of [0, 15]) and float zero-point added post-scaling |

**Key Differences from S4 WOQ:**

- **Weight type**: `data_type_t::u4` (unsigned, range [0, 15]) vs `data_type_t::s4` (signed, range [-8, 7])
- **Zero-point**: Required for U4 (asymmetric). S4 does not use zero-point in the AOCL-DLP kernel. U4 zero-point can be `s8` or `bf16`.
- **Dequantization**: Depends on zero-point data type — see the dequantization formulas table above.

### Static per-tensor U8×S8 custom-kernel route

Eligible decode-class calls (`M <= 64`) can use the grouped N-tile VNNI custom
kernel when `ZENDNNL_MATMUL_CUSTOM_KERNEL=1` and
`ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL_INT8=1`:

- source: U8 with one positive finite F32/BF16 scale and one S32 zero-point;
- weight: symmetric S8 with either one positive finite F32/BF16 scale or
  per-channel `{N}` / `{1,N}` F32/BF16 scales, and no weight zero-point;
- destination: BF16, F32, or U8;
- U8 destination additionally supplies one positive finite F32/BF16
  destination multiplier and one S32 zero-point;
- accepted per-tensor metadata shapes are `{}`, `{1}`, and `{1,1}`;
- row-major, `transA=false`, constant raw weights, `alpha=1`, `beta=0`, and
  either no post-op, one buffer-free ReLU/sigmoid, or the exact
  `binary_mul(F32[M,N]) -> binary_add(F32[M,N])` chain are required.

Prompt-sized calls and unsupported metadata remain on the standard scalar
backend. U8 output follows the AOCL/reference SCALE convention:
`RNE(real * dst_scale + dst_zp)`, saturated to `[0,255]`.

### Example 4: INT8 MatMul with Zero-Point Compensation Caching

This example demonstrates INT8 matmul with asymmetric quantization and automatic zero-point compensation caching:

```cpp
int lowoha_int8_matmul_example() {
  using namespace zendnnl::lowoha::matmul;
  
  // Matrix dimensions (realistic sizes for LLM inference)
  constexpr int M = 32;    // Batch size / sequence length
  constexpr int K = 4096;  // Hidden dimension
  constexpr int N = 4096;  // Output dimension
  
  // Create INT8 weights (s8)
  std::vector<int8_t> weights(K * N);
  for (size_t i = 0; i < weights.size(); ++i) {
    weights[i] = static_cast<int8_t>((i % 7) - 3);  // Values: -3 to 3
  }
  
  // Create U8 input (asymmetric quantization)
  std::vector<uint8_t> input(M * K);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<uint8_t>(i % 256);
  }
  
  // Output tensor
  std::vector<float> output(M * N, 0.0f);
  
  // Quantization parameters
  float src_scale_val = 0.05f;   // Source scale (per-tensor)
  float dst_scale_val = 0.1f;    // Destination scale (per-tensor)
  int32_t src_zp_val = 128;      // Source zero-point (asymmetric u8)
  
  // Weight scale: per-channel (one scale per output column)
  std::vector<float> wei_scale(N);
  for (int n = 0; n < N; ++n) {
    wei_scale[n] = 0.01f + 0.0001f * (n % 100);
  }
  
  // Configure data types for INT8
  matmul_data_types dtypes;
  dtypes.src = data_type_t::u8;   // Unsigned 8-bit activations
  dtypes.wei = data_type_t::s8;   // Signed 8-bit weights
  dtypes.dst = data_type_t::f32;  // Float32 output
  dtypes.bias = data_type_t::none;
  dtypes.compute = data_type_t::none;
  
  matmul_params params;
  params.dtypes = dtypes;
  
  // Set source scale (per-tensor)
  params.quant_params.src_scale.buff = &src_scale_val;
  params.quant_params.src_scale.dt = data_type_t::f32;
  params.quant_params.src_scale.dims = {1};
  
  // Set weight scale (per-channel)
  params.quant_params.wei_scale.buff = wei_scale.data();
  params.quant_params.wei_scale.dt = data_type_t::f32;
  params.quant_params.wei_scale.dims = {1, N};
  
  // Set destination scale (per-tensor)
  params.quant_params.dst_scale.buff = &dst_scale_val;
  params.quant_params.dst_scale.dt = data_type_t::f32;
  params.quant_params.dst_scale.dims = {1};
  
  // Set source zero-point (triggers 1D compensation caching)
  params.quant_params.src_zp.buff = &src_zp_val;
  params.quant_params.src_zp.dt = data_type_t::s32;
  params.quant_params.src_zp.dims = {1};
  
  // Note: Weight zero-point is 0 (symmetric) - no need to set
  // This results in 1D compensation which is cached
  
  // Add ReLU post-op
  matmul_post_op relu_op;
  relu_op.po_type = post_op_type_t::relu;
  relu_op.buff = nullptr;
  relu_op.dtype = data_type_t::none;
  params.postop_.push_back(relu_op);
  
  // Batch parameters
  matmul_batch_params_t batch_params;
  batch_params.Batch_A = 1;
  batch_params.Batch_B = 1;
  
  // Execute INT8 MatMul
  // First execution: computes and caches zero-point compensation
  // Subsequent executions: reuses cached compensation
  status_t status = matmul_direct(
    'r', false, false,
    M, N, K,
    1.0f,
    input.data(), K,
    weights.data(), N,
    nullptr,  // no bias
    0.0f,
    output.data(), N,
    true,  // is_weights_const (required for caching)
    batch_params,
    params
  );
  
  return (status == status_t::success) ? 0 : -1;
}
```

### Example 5: F16 (Half-Precision) MatMul

This example demonstrates F16 MatMul where all tensors (source, weights, destination) use half-precision floating point. F16 requires AVX512-FP16.

```cpp
int lowoha_matmul_f16_example() {
  using namespace zendnnl::lowoha::matmul;

  // Matrix dimensions
  constexpr int M = 64, N = 128, K = 256;

  // F16 is represented as uint16_t (IEEE 754 half-precision format)
  std::vector<uint16_t> src(M * K);
  std::vector<uint16_t> wei(K * N);
  std::vector<uint16_t> dst(M * N, 0);

  // Initialize with simple pattern using float16_t conversion
  std::fill(src.begin(), src.end(), float16_t(1.0f).raw());
  std::fill(wei.begin(), wei.end(), float16_t(1.0f).raw());

  // Setup data types - all F16
  matmul_data_types matmul_dtype;
  matmul_dtype.src = data_type_t::f16;
  matmul_dtype.wei = data_type_t::f16;
  matmul_dtype.dst = data_type_t::f16;
  matmul_dtype.bias = data_type_t::none;
  matmul_dtype.compute = data_type_t::none;

  matmul_params params;
  params.dtypes = matmul_dtype;

  matmul_batch_params_t batch_params;
  batch_params.Batch_A = 1;
  batch_params.Batch_B = 1;

  // Execute F16 matmul
  status_t status = matmul_direct(
    'r', false, false,
    M, N, K,
    1.0f, src.data(), K,
    wei.data(), N,
    nullptr,  // no bias
    0.0f, dst.data(), N,
    true,  // is_weights_const
    batch_params, params);

  // Handle ISA-unsupported gracefully
  if (status == status_t::isa_unsupported) {
    // F16 not supported on this platform - skip gracefully
    return 0;
  }
  return (status == status_t::success) ? 0 : -1;
}
```

**Key Points for F16:**

- **ISA Requirement**: F16 requires AVX512-FP16 (CPUID leaf 7, subleaf 0, EDX bit 23), except a call that asks for the native BRGEMM, which needs AVX-512 F, BW, VL and DQ and FMA, and multiplies in F16 with AVX512-FP16 where the CPU has it.
- **Backend**: AOCL-DLP (which accumulates in F16) and OneDNN; blocked native BRGEMM (`ZENDNNL_MATMUL_ALGO=3`, or `lowoha_algo = matmul_algo_t::native_brgemm_blocked`), which on a CPU with AVX512-FP16 accumulates in F16 over blocks of 256 K steps and adds the blocks in F32 (`ZENDNNL_MATMUL_NATIVE_F16_ACCUM=f32` keeps F32 accumulation there), and elsewhere accumulates in F32 (see [Native BRGEMM](#native-brgemm)).

## Reorder Quantization (Source Quantization via Reorder)

Reorder quantization enables **BF16 or F32 source tensors to be quantized to S8/U8 on-the-fly** before dispatching to INT8 matmul kernels. This is useful when the model provides floating-point activations but the weights are already in INT8 format.

To enable reorder quantization, `dtypes.compute` must be set to the target quantization type (`s8` for symmetric or `u8` for asymmetric), `dynamic_quant` must be enabled, and the source type must be BF16 or F32.

### How It Works

When eligible (src is BF16/F32, weight is S8, `dtypes.compute` is S8 or U8, and `dynamic_quant` is true), `matmul_direct` automatically invokes the reorder quantization path before the matmul dispatch:

1. **Quantize source**: Converts the BF16/F32 source tensor to S8/U8 using the LOWOHA reorder engine
2. **Execute matmul**: Dispatches the quantized source with INT8 weights to the selected backend (using per-group symmetric quantization when per-group scales are provided)
3. **Free buffers**: Releases the temporary quantized source, scale, and zero-point buffers

### Source Scale Granularity

The reorder quantization path supports multiple scale granularities for the source tensor:

| Granularity | Scale Dims | Description |
|-------------|------------|-------------|
| Per-tensor  | `{1, 1}` | Single scale for entire source matrix |
| Per-token   | `{M, 1}` | One scale per row; each token is independently quantized |
| Per-group   | `{M, G}` | G groups along K dimension (G = K/group_size); finer granularity reduces quantization error |

When `transA` is true, the reorder quantization wrapper automatically transposes the scale dimensions and scale buffer data to match the physical tensor layout, then transposes back for downstream consumption.

### Quantization Modes

Currently only **dynamic quantization** is supported. Static quantization support is planned for a future release.

| Mode | `dynamic_quant` | Scale/ZP Buffers | Status |
|------|----------------|-----------------|--------|
| **Dynamic** | `true` | Optional — allocated internally if `buff` is `nullptr` | Supported |
| **Static** | `false` | User must provide pre-computed `src_scale.buff` (and `src_zp.buff` for U8) | Not yet supported |

> **Post-op restriction:** the `mish` post-op is **not supported** on the reorder/dynamic-quantization path. `matmul_direct` returns `status_t::failure` for `dynamic_quant` configurations that include `mish` in `params.postop_`, because the underlying AOCL-DLP `sym_quant` kernel does not implement `mish` and would otherwise silently drop it. A call that asks for the native BRGEMM takes it: the native BRGEMM applies `mish` in its epilogue.

### Zero-Point Handling

Zero-point behavior depends on the target quantization type (`dtypes.compute`):

| Compute Type | Quantization | Zero-Point | Formula |
|--------------|-------------|------------|---------|
| `s8` (symmetric) | Signed 8-bit | Implicitly 0 (ignored) | `int8_val = clamp(round(src / scale), -128, 127)` |
| `u8` (asymmetric) | Unsigned 8-bit | Required (`src_zp` dims/dt must be set) | `uint8_val = clamp(round(src / scale) + zp, 0, 255)` |

### Required Parameters

For reorder quantization to activate, the following must be set:

| Parameter | Requirement |
|-----------|-------------|
| `dtypes.src` | `bf16` or `f32` |
| `dtypes.wei` | `s8` |
| `dtypes.compute` | `s8` or `u8` |
| `quant_params.src_scale.dims` | Must be non-empty (e.g., `{1, 1}` for per-tensor, `{M, 1}` for per-token, `{M, G}` for per-group) |
| `quant_params.src_scale.dt` | Must be set (`f32` or `bf16`) |
| `quant_params.src_scale.buff` | Required for static mode; optional for dynamic mode |
| `quant_params.src_zp.dims` | Required only for U8 (asymmetric) |
| `quant_params.src_zp.dt` | Required only for U8 (asymmetric) |
| `quant_params.src_zp.buff` | Required for static U8; optional for dynamic U8 |

### Example 6: Dynamic Reorder Quantization (BF16 → U8)

```cpp
int lowoha_dynamic_reorder_quant_example() {
  using namespace zendnnl::lowoha::matmul;

  constexpr int M = 64, K = 256, N = 128;

  // BF16 source activations (stored as uint16_t)
  std::vector<uint16_t> input_bf16(M * K);
  // S8 weights (pre-quantized)
  std::vector<int8_t> weights_s8(K * N);
  // F32 output
  std::vector<float> output(M * N, 0.0f);
  // BF16 bias
  std::vector<uint16_t> bias_bf16(N);

  // Configure data types
  matmul_data_types dtypes;
  dtypes.src = data_type_t::bf16;
  dtypes.wei = data_type_t::s8;
  dtypes.dst = data_type_t::f32;
  dtypes.bias = data_type_t::bf16;
  dtypes.compute = data_type_t::u8;  // Asymmetric quantization target

  matmul_params params;
  params.dtypes = dtypes;
  params.dynamic_quant = true;  // Enable dynamic quantization

  // Source scale: dims and dt must be set; buff is nullptr so it will be
  // allocated internally and filled by the dynamic quantization pass
  params.quant_params.src_scale.buff = nullptr;
  params.quant_params.src_scale.dt = data_type_t::f32;
  params.quant_params.src_scale.dims = {1, 1};  // Per-tensor

  // Source zero-point: required for U8 (asymmetric)
  params.quant_params.src_zp.buff = nullptr;
  params.quant_params.src_zp.dt = data_type_t::s32;
  params.quant_params.src_zp.dims = {1, 1};  // Per-tensor

  // Weight quantization params (pre-quantized weights)
  float wei_scale_val = 0.05f;
  int32_t wei_zp_val = 0;
  params.quant_params.wei_scale.buff = &wei_scale_val;
  params.quant_params.wei_scale.dt = data_type_t::f32;
  params.quant_params.wei_scale.dims = {1, 1};
  params.quant_params.wei_zp.buff = &wei_zp_val;
  params.quant_params.wei_zp.dt = data_type_t::s32;
  params.quant_params.wei_zp.dims = {1, 1};

  matmul_batch_params_t batch_params;

  status_t status = matmul_direct(
    'r', false, false,
    M, N, K,
    1.0f,
    input_bf16.data(), K,
    weights_s8.data(), N,
    bias_bf16.data(),
    0.0f,
    output.data(), N,
    true,
    batch_params,
    params
  );

  return (status == status_t::success) ? 0 : -1;
}
```

### Example 7: INT8 Per-Group Symmetric Quantization with Dynamic Source Quantization

This example demonstrates per-group symmetric quantization where both source and weight scales are per-group, and the BF16 source is dynamically quantized to S8 before the matmul:

```cpp
int lowoha_int8_per_group_dynamic_quant_example() {
  using namespace zendnnl::lowoha::matmul;

  constexpr int M = 32, K = 256, N = 128;
  constexpr int GROUP_SIZE = 64;
  constexpr int NUM_GROUPS = K / GROUP_SIZE;  // = 4 groups

  // BF16 source activations
  std::vector<uint16_t> input_bf16(M * K);

  // S8 weights (pre-quantized with per-group scales)
  std::vector<int8_t> weights_s8(K * N);

  // Weight scale: per-group {NUM_GROUPS, N}
  std::vector<float> wei_scale(NUM_GROUPS * N);
  for (int g = 0; g < NUM_GROUPS; ++g)
    for (int n = 0; n < N; ++n)
      wei_scale[g * N + n] = 0.02f + 0.001f * g;

  // Source scale: per-group {M, NUM_GROUPS}
  // buff is nullptr — will be computed dynamically during quantization
  // Output
  std::vector<float> output(M * N, 0.0f);

  // Configure data types
  matmul_data_types dtypes;
  dtypes.src = data_type_t::bf16;
  dtypes.wei = data_type_t::s8;
  dtypes.dst = data_type_t::f32;
  dtypes.bias = data_type_t::none;
  dtypes.compute = data_type_t::s8;  // Symmetric quantization target

  matmul_params params;
  params.dtypes = dtypes;
  params.dynamic_quant = true;

  // Source scale: per-group {M, NUM_GROUPS}
  params.quant_params.src_scale.buff = nullptr;  // Dynamic — computed at runtime
  params.quant_params.src_scale.dt = data_type_t::f32;
  params.quant_params.src_scale.dims = {M, NUM_GROUPS};

  // Weight scale: per-group {NUM_GROUPS, N}
  params.quant_params.wei_scale.buff = wei_scale.data();
  params.quant_params.wei_scale.dt = data_type_t::f32;
  params.quant_params.wei_scale.dims = {NUM_GROUPS, N};

  matmul_batch_params_t batch_params;

  status_t status = matmul_direct(
    'r', false, false,
    M, N, K,
    1.0f,
    input_bf16.data(), K,
    weights_s8.data(), N,
    nullptr,
    0.0f,
    output.data(), N,
    true,
    batch_params,
    params
  );

  return (status == status_t::success) ? 0 : -1;
}
```

**Key Points for Per-Group INT8:**

- **Source and weight groups must match**: When both use per-group scales, `K / group_size` must be the same for source dims `{M, G}` and weight dims `{G, N}`.
- **Scale data types**: Both `f32` and `bf16` are supported for scale tensors.
- **Dynamic source quantization**: When `src_scale.buff` is `nullptr` with `dynamic_quant = true`, the scale is computed from the source data at runtime using per-group statistics.
- **Weight reorder caching**: The weight reorder cache key includes the group size, so different group sizes for the same weight tensor produce separate cache entries.

### Example 8: W4A8 dynamic (bf16 activations + symmetric s4 weights)

Eligible DA8W4 defaults to **native BRGEMM** when AVX512-VNNI is available. An explicit non-native algorithm keeps the custom-kernel/AOCL route. A supported raw W4A8 or dense GGML Q4_0/Q4_K call runs on blocked native BRGEMM under `ZENDNNL_MATMUL_ALGO=3`. Dynamic entry: the library quantizes **bf16** activations to **s8** at runtime (`dynamic_quant = true`, `dtypes.compute = s8`). Packed **s4** weights use **per-group** `wei_scale` `{G, N}`; `src_scale` is `{M, 1}` or `{M, G}`. Output is **bf16** or **f32** (**f32** for an **f32** source). Scale tensors may be **f32** or **bf16**; a call on native BRGEMM also takes **f16** weight scales. No ordinary `src_zp` / `wei_zp`; normalized Q4_K alone carries its marked F32 affine offset in `wei_zp`. Requires **`K` divisible by `G`** and **`(K/G) % 4 == 0`**.

```cpp
int lowoha_w4a8_matmul_example() {
  using namespace zendnnl::lowoha::matmul;
  using zendnnl::common::matmul_algo_t;

  constexpr int M = 8, K = 128, N = 64;
  constexpr int NUM_GROUPS = K / 32;  // G = 4, group_size = 32

  std::vector<bfloat16_t> src_scale(M);           // per-token {M, 1} as flat M elems
  for (int m = 0; m < M; ++m) {
    src_scale[m] = bfloat16_t(0.02f + 0.001f * static_cast<float>(m));
  }

  std::vector<bfloat16_t> wei_scale(NUM_GROUPS * N);
  for (int g = 0; g < NUM_GROUPS; ++g)
    for (int n = 0; n < N; ++n)
      wei_scale[g * N + n] = bfloat16_t(1.0f + 0.05f * static_cast<float>(g));

  std::vector<int8_t> weights((K * N + 1) / 2);    // packed s4
  const int8_t nib = 1 & 0x0F;
  std::fill(weights.begin(), weights.end(),
              static_cast<int8_t>(nib | (nib << 4)));

  std::vector<uint16_t> input(M * K, 0x3F80u);     // bf16 1.0
  std::vector<uint16_t> output(M * N, 0);

  matmul_data_types dtypes;
  dtypes.src = data_type_t::bf16;
  dtypes.wei = data_type_t::s4;
  dtypes.dst = data_type_t::bf16;
  dtypes.bias = data_type_t::none;
  dtypes.compute = data_type_t::s8;

  matmul_params params;
  params.dtypes = dtypes;
  params.dynamic_quant = true;
  params.lowoha_algo = matmul_algo_t::aocl_dlp_blocked;

  params.quant_params.src_scale.buff = src_scale.data();
  params.quant_params.src_scale.dt = data_type_t::bf16;
  params.quant_params.src_scale.dims = {M, 1};

  params.quant_params.wei_scale.buff = wei_scale.data();
  params.quant_params.wei_scale.dt = data_type_t::bf16;
  params.quant_params.wei_scale.dims = {NUM_GROUPS, N};

  matmul_batch_params_t batch_params;

  status_t status = matmul_direct(
    'r', false, false,
    M, N, K,
    1.0f,
    input.data(), K,
    weights.data(), N,
    nullptr,
    0.0f,
    output.data(), N,
    true,   // constant weights (reorder/cache)
    batch_params,
    params);

  return (status == status_t::success) ? 0 : -1;
}
```

### Example 8b: W4A8 static (pre-quantized s8 activations + symmetric s4 weights)

Static entry: the caller passes **s8** activations and a populated `wei_scale.buff` (`src_scale.buff` is optional and read as ones when omitted, see [Default source scale](#w4a8-symmetric-w4--a8)) with `dynamic_quant = false` and `dtypes.compute = s8`. Do **not** set `dynamic_quant = true` on an s8 source (validation fails). `src_scale` dims remain **logical** `{M, 1}` or `{M, G}` even if `transA` is true.

```cpp
int lowoha_w4a8_static_matmul_example() {
  using namespace zendnnl::lowoha::matmul;
  using zendnnl::common::matmul_algo_t;

  constexpr int M = 8, K = 128, N = 64;
  constexpr int NUM_GROUPS = K / 32;  // G = 4, group_size = 32

  std::vector<bfloat16_t> src_scale(M * NUM_GROUPS);  // per-group {M, G}
  for (int m = 0; m < M; ++m)
    for (int g = 0; g < NUM_GROUPS; ++g)
      src_scale[m * NUM_GROUPS + g]
              = bfloat16_t(0.02f + 0.001f * static_cast<float>(m));

  std::vector<bfloat16_t> wei_scale(NUM_GROUPS * N);
  for (int g = 0; g < NUM_GROUPS; ++g)
    for (int n = 0; n < N; ++n)
      wei_scale[g * N + n] = bfloat16_t(1.0f + 0.05f * static_cast<float>(g));

  std::vector<int8_t> weights((K * N + 1) / 2);
  const int8_t nib = 1 & 0x0F;
  std::fill(weights.begin(), weights.end(),
              static_cast<int8_t>(nib | (nib << 4)));

  std::vector<int8_t> input(M * K, 1);
  std::vector<uint16_t> output(M * N, 0);

  matmul_data_types dtypes;
  dtypes.src = data_type_t::s8;
  dtypes.wei = data_type_t::s4;
  dtypes.dst = data_type_t::bf16;
  dtypes.bias = data_type_t::none;
  dtypes.compute = data_type_t::s8;

  matmul_params params;
  params.dtypes = dtypes;
  params.dynamic_quant = false;
  params.lowoha_algo = matmul_algo_t::aocl_dlp_blocked;

  params.quant_params.src_scale.buff = src_scale.data();
  params.quant_params.src_scale.dt = data_type_t::bf16;
  params.quant_params.src_scale.dims = {M, NUM_GROUPS};

  params.quant_params.wei_scale.buff = wei_scale.data();
  params.quant_params.wei_scale.dt = data_type_t::bf16;
  params.quant_params.wei_scale.dims = {NUM_GROUPS, N};

  matmul_batch_params_t batch_params;

  status_t status = matmul_direct(
    'r', false, false,
    M, N, K,
    1.0f,
    input.data(), K,
    weights.data(), N,
    nullptr,
    0.0f,
    output.data(), N,
    true,
    batch_params,
    params);

  return (status == status_t::success) ? 0 : -1;
}
```

**Key points for W4A8:**

- **Not WOQ**: `dynamic_quant = false` with **bf16×s4** selects weight-only quantization, not W4A8.
- **Static vs dynamic**: pre-quantized **s8×s4** requires `dynamic_quant = false`; `src_scale.buff` is optional and read as ones when omitted (`wei_scale.buff` stays required). Dynamic **bf16×s4** requires `dynamic_quant = true`. Mixing s8 src with `dynamic_quant = true` is rejected.
- **Source scales**: logical dims `{M, 1}` or `{M, G}` (or `{1, 1}` when `M == 1`); dtype **f32** or **bf16**. `{M, 1}` is broadcast to `{M, G}` before the sym_quant GEMM.
- **Weight scales**: `wei_scale` dims `{G, N}`; dtype **f32** or **bf16** (**f16** too on the native BRGEMM).
- **Weight prepack**: WOQ s4/u4 uses the weight-only blocked layout. Native W4A8 (`s4` weights, source `s8`) uses a separate blocked layout. Widening s4 to s8 before the GEMM uses the symmetric grouped s8 layout. Blocked native BRGEMM keeps the s4 weight as nibbles in its own layout, the raw weight's size when `K` is a multiple of 8 and `N` of 32; for a contiguous weight (`ldb` equal to its row) of that size, weight cache mode 2 writes the layout over the weight under `ZENDNNL_MATMUL_ALGO=3`.
- **Bits on the native BRGEMM**: a call with alpha 1 and beta 0 into an f32 or bf16 destination sums its groups as the custom kernel does: with a per-token (or `{1, 1}`) source scale, one FMA of each group's sum by its weight scale, then the source scale, whose product is rounded before the bias is added; with an `{M, G}` source scale, one FMA of each group's sum by the product of the group's source and weight scales (zero where the sum is zero); then the bias. A call with alpha or beta sums them as the reference kernel (`lowoha_algo = matmul_algo_t::reference`) does, and so does a call into an integer destination (with the checks off): with one group over K (`{1, N}` weight scales), alpha applies to the integer sum before the source and weight scales, and beta * C after them into an f32, bf16 or f16 destination, `((alpha * S) * src_scale) * wei_scale + beta * C`, as `matmul_direct` defines it and AOCL-DLP computes it, or before them into an integer destination, `((alpha * S + beta * C) * src_scale) * wei_scale`, as with per-channel s8 weights; with more groups, after the sum of the scaled groups, `alpha * sum + beta * C`. Without a gated activation or a post-op of a transcendental function (such as gelu), an f32 or bf16 result equals that of the custom kernel (the first order) or of the reference kernel (the second) bit for bit where that kernel serves the same call, with one exception: a per-token (or `{1, 1}`) call keeps the custom kernel's bits only without a bias. With a bias, the custom kernel may fuse the source scale's product and the bias into one FMA on some rows of a call, so its result can differ from the native BRGEMM's in the last bit on those rows.
- **Runnable examples**: `run_lowoha_matmul_w4a8_test` (dynamic) and `run_lowoha_matmul_w4a8_static_test` (static) in `examples/lowoha_matmul_example.cpp`.

## Weight Caching and Reordering

One of the key features of LowOHA MatMul is **automatic weight reordering and caching**.

### How Weight Caching Works

1. **First Execution**:
   - Weights are reordered to the optimal format for the selected backend
   - Reordered weights are stored in an LRU cache
   - Cache key is generated from weight pointer, dimensions, data type, backend, and (for per-group symmetric quantization) group size

2. **Subsequent Executions**:
   - Cache is queried using the same key
   - On cache hit: reordered weights are retrieved (fast path)
   - On cache miss: weights are reordered and cached

3. **Cache Eviction**:
   - When cache is full, least recently used weights are evicted
   - Evicted weights are freed to make room for new entries

4. **Blocked native BRGEMM** (ALGO 3): its layout cache evicts nothing. Once it holds `ZENDNNL_LRU_CACHE_CAPACITY` layouts (unlimited by default), further weights are packed for each call, with one warning line per process. A layout dropped because its weight's bytes changed may stay allocated until a clear.

### Clearing Weight Caches

These APIs flush weight caches for the **AOCL-DLP, oneDNN, native, grp_matmul, and shared GGML unpack** paths. Call them only in a quiescent window: no in-flight `matmul_direct` (or `group_matmul_direct`) and no thread holding cached weight pointers. They are not safe inside an OpenMP parallel region.

| API | What it clears |
|-----|----------------|
| `clear_matmul_weight_caches()` | Preferred entry: native, grp_matmul, AOCL, and oneDNN dependent caches, then the shared GGML unpack buffers, plus the **calling thread's** AOCL post-op metadata |
| `clear_matmul_aocl_weight_caches()` | grp_matmul/CK and AOCL-DLP dependent weight layouts, then the shared GGML unpack buffers; the next GGML call rebuilds from the immutable pack. Caller-owned mode-2 grouped/AOCL images must be freed/replaced or reloaded before reuse. Native layouts are retained. No-op without AOCL-DLP |
| `clear_matmul_aocl_postop_metadata_cache()` | Calling thread's AOCL post-op metadata LRU only. No-op without AOCL-DLP |
| `clear_matmul_onednn_weight_caches()` | oneDNN blocked weight cache. No-op when built without oneDNN (`ZENDNNL_DEPENDS_ONEDNN=0`) |
| `clear_matmul_native_weight_caches()` | Native layouts, native BMM pack arenas, native-derived AOCL fallback prepacks, widened-F16/staged-row buffers, then shared GGML unpack buffers that may hold a native image. Caller-owned mode-2 native images must be freed/replaced or reloaded before reuse; GGML recreates its library-owned normalization from the immutable pack. Ordinary grp_matmul/CK and AOCL layouts are retained |
| `clear_grp_matmul_weight_caches()` | grp_matmul pack arenas (BF16, DQ-INT8, FP16, W4A8/S4), the N-tile f32 weight-scale memo, and the prepack fingerprint (including AUTO mixed-in-place warm latches). Under `ZENDNNL_MATMUL_WEIGHT_CACHE=2` this also drops in-place pack sentinels so the next call repacks |

**Native BRGEMM weights rewritten in place** (weight cache mode 2): a clear cannot give such a buffer its raw weight back, and it acts on every model in the process. After a clear, a call that finds its weight buffer still holding the native layout fails with `status_t::failure` (dst untouched, one error line) until the raw weight is reloaded into the buffer. To unload one model of several, free its buffers and do not clear: its layouts cached out of place then stay allocated, and count toward `ZENDNNL_LRU_CACHE_CAPACITY`, until some later clear, and a small new weight that lands in one of its freed images may be refused until the second clear after the unload. The native BRGEMM keeps a record of up to about 72 KiB for each buffer it rewrote, outside `ZENDNNL_LRU_CACHE_CAPACITY`, which no clear frees: a process that loads models at new addresses may keep those of the models it unloaded for its lifetime. A child process forked while no native call runs is served right from the caches it inherits; one forked while a call runs may block on that call's weight or lock.

They do **not** clear routed-MoE packed weights (`group_matmul_routed_moe_flush_weight_cache()`). AOCL/oneDNN LRUs are process-wide, so a call can also drop entries that `group_matmul_direct` warmed on those same backends. The native layout cache is process-wide too, but only blocked native `matmul_direct` calls fill it. The prepack fingerprint is cleared with the grp_matmul arenas so a later call, including SwiGLU-OAI on ALGO 3, re-warms instead of skipping on a stale "already warmed" record.

Declarations: `zendnnl::lowoha::matmul` in `lowoha_operators/matmul/lowoha_matmul.hpp`.

## Zero-Point Compensation Caching (INT8)

For INT8 MatMul with asymmetric quantization, LowOHA provides **automatic caching of 1D zero-point compensation**:

### How ZP Compensation Caching Works

1. **1D Compensation (src_zp only)**:
   - Compensation depends only on weight column sums: `comp[n] = -src_zp × Σ(B[k,n])`
   - Computed once on first execution and stored in LRU cache
   - Subsequent inferences reuse cached compensation

2. **2D Compensation (wei_zp ≠ 0)**:
   - Compensation depends on source row sums (changes per inference)
   - Cannot be cached; recomputed every execution

### Cache Configuration

| Environment Variable | Values | Description |
|---------------------|--------|-------------|
| `ZENDNNL_ZP_COMP_CACHE` | `1` (default) | Enable ZP compensation caching |
| `ZENDNNL_ZP_COMP_CACHE` | `0` | Disable ZP compensation caching |

## Backend Selection

LowOHA MatMul supports multiple backends. A backend (kernel) can be selected either programmatically via `matmul_params` or at runtime via an environment variable.

### Supported Algorithms

The same algorithms can be selected by either the `matmul_algo_t` enum value (in code) or the `ZENDNNL_MATMUL_ALGO` environment variable value (at runtime).

| `ZENDNNL_MATMUL_ALGO` | `matmul_algo_t` enum | Description |
|-----------------------|----------------------|-------------|
| `auto`                | `auto_tuner`         | Auto Tuner — selects the most performant backend at runtime |
| `0`                   | `dynamic_dispatch`   | Automatic backend selection based on heuristics |
| `1`                   | `aocl_dlp_blocked`   | Blocked AOCL-DLP backend |
| `2`                   | `onednn_blocked`     | Blocked OneDNN backend |
| `3`                   | `native_brgemm_blocked` | Native BRGEMM with cached blocked weights |
| `4`                   | `aocl_dlp`           | AOCL-DLP backend |
| `5`                   | `onednn`             | OneDNN backend |
| `6`                   | `native_brgemm`      | Transient/nonblocked native BRGEMM |
| `7`                   | `batched_sgemm`      | AOCL-DLP's batch GEMM for batched calls (`ZENDNNL_BMM_ALGO`); a single call runs on AOCL-DLP, and so does an F16 batch with a bias or a post-op, at weight cache mode 1 at most, since the batches without them keep reading the weight raw |
| `8`                   | `auto_tuner`         | Auto Tuner, as `auto` |
| `9`                   | `reference`          | Reference kernel |
| `11`                  | `moe_custom_kernel`  | Group matmul's MoE custom kernel. A weight packed for it (`reorder_direct` with `prepack.format_tag.format = packed_format::moe_custom_kernel`) is read only by group matmul's custom-kernel route: a single call on such a weight returns `status_t::failure`, and a single call on any other weight runs on AOCL-DLP |

> **Note:** When `params.lowoha_algo` and the runtime setting are unset,
> supported single BF16×BF16, F32×F32, F16×F16, INT8, and DA8W4 MatMul
> defaults to `native_brgemm_blocked` when the host supports that family's
> ISA. A16W4 and unsupported hosts retain their main-flow selection. Raw
> batched MatMul defaults to `native_brgemm_blocked`.

### Native BRGEMM

A call asks for cached native BRGEMM with `params.lowoha_algo =
matmul_algo_t::native_brgemm_blocked`, with `ZENDNNL_MATMUL_ALGO=3`, or by
leaving both unset on a supported single BF16×BF16, F32×F32, F16×F16, INT8, or
DA8W4 call. Explicit algorithm selections keep their existing precedence.
A selected dense GGML Q4_0 or Q4_K call is normalized through its unpack cache
before entering the same native S4 path as raw W4A8, and a dense Q8_0 call the
native S8 path with its per-group weight scales; Q4_K additionally applies
its F32 affine offset in both GEMV and tile kernels. ID 6 (`native_brgemm`) is
the transient/nonblocked route. Raw batched calls default to blocked native,
while native-prepacked batches follow their format tag.

`reorder_direct` uses `packed_format::any` by default: A16W4 WOQ packs directly
as AOCL-DLP, while BF16, F32, F16, S8/INT8, and eligible S4 DA8W4 resolve to
native BRGEMM when the host can execute the family and to AOCL-DLP otherwise.
An explicitly native-tagged S4/U4 A16W4 prepack uses the existing
native-to-AOCL adapter because native has no WOQ kernel. Explicit
`prepack.format_tag` format selection and `lowoha_algo` execution overrides
remain available.

It serves a single (not batched), row-major call with a plain source (`mem_format_a = 'n'`) that has:
- bf16 × bf16, u8 / s8 × s8 (or a bf16 / f32 source the call quantizes to u8 / s8: `dynamic_quant` with `dtypes.compute` u8 / s8), s8 × s4 (an s8 source, given or quantized by the call from bf16 / f32, with symmetric s4 weights: W4A8), f32 × f32 or f16 × f16 data types, into an f32, bf16, f16, u8, s8 or s32 dst (f32 or bf16 for f32 × f32 and for s4 weights with the checks on, f16 or f32 for f16 × f16), with a bias of f32, bf16, f16, s8, u8 or s32;
- a raw weight (`mem_format_b = 'n'`), a dense GGML Q4_0, Q4_K or Q8_0 pack that `matmul_direct` unpacks out of place first, a caller-owned native prepack (`mem_format_b = 'r'`, selected explicitly or by `ZENDNNL_MATMUL_ALGO=3`), or a buffer the blocked native BRGEMM rewrote in place; an explicitly tagged AOCL-DLP prepack stays on AOCL-DLP even when the process environment names native BRGEMM;
- N from 1 to 2147483616, the largest multiple of 32 an int holds, K ≥ 1 and ldb at least the weight row (a weight whose N is not a multiple of 32 is packed with zero columns up to whole 32-column blocks, about 32 / N times the weight's bytes for N below 32, never in place, and only its N columns are read and written); for bf16 weights, K at most 67108864 (2^26), whose K pairs the bf16 kernels offset in an int, and at M above 1 a source whose rows those kernels offset in an int too, (min(M, 12) - 1) * lda + K at most 2147483647 (a transposed source is copied into rows K apart); for f16 weights, K at most 2147483632, whose steps of 16 an int holds; for s8 weights, K at most 2147483644, whose whole K quads an int holds: the INT8 kernels sum the source as they read it (u8, or an s8 source plus 128) with the weight in int32, so up to K = 65793 no byte values overflow, and at a larger K such a dot product that does not fit int32 wraps (a source zero point is then taken in int64); for s4 weights, each weight scale group within the int32 accumulation bound and K at most 2147483640, whose whole K octets an int holds; for both, per-group weight scales over groups of whole K quads (s4 weights always take `{G, N}` weight scales, `{1, N}` for one group over K). Every call reads the weight's one layout: an M = 1 call on the GEMV kernels of the native BRGEMM (below), every other M on the native tiles (the `[MATMUL.NATIVE_BRGEMM]` line names the GEMV kernels of an M = 1 call in its `gemv` field and shows `gemv=none` on the tiles). An M = 1 call whose layout is at most a quarter of the L2 (`gemv_one_thread_pct`, below) runs on the calling thread (`team=1` on that line), as one core reads such a layout in less time than the call's team takes to start;
- for INT8 and W4A8, no ordinary weight zero point (normalized Q4_K alone takes its marked F32 `{K/32, N}` affine offset), and for s4 weights no u8 source and no source zero point, also with a source the call quantizes; no source zero point with a source the call quantizes to s8; f32, bf16 or f16 scales per tensor or per row for the source, per tensor, per column or per group for the weight (for s4 weights `{G, N}` only, `{1, N}` for one group over K); s32, s8 or u8 source zero points per tensor or per row (with per-group weight scales, one per tensor and only with a u8 source); an `{M, G}` source scale with an s8 source and no zero point;
- the post-ops and gated activations of `matmul_direct`, except a pooling post-op, and a sum post-op or a softmax with a gated activation, and beta with a gated activation only over a dst of at least N columns.

In short, under `ZENDNNL_MATMUL_ALGO=3` (the lists below give every form):

| Calls | Where they run |
|---|---|
| bf16, DA8W8 (u8 / s8 sources, given or quantized from bf16 / f32), DA8W4 (s8 sources over symmetric s4 weights with `{G, N}` scales), dense GGML Q4_0, Q4_K (with its F32 affine offset) and Q8_0, f32 and f16 single row-major calls on raw or caller-prepacked native weights, AOCL-DLP blocked prepacks of bf16 × bf16 or static u8 × s8 calls (in a build with AOCL-DLP, with no DLP M hint) or images of the native BRGEMM, any M, N and K within the bounds above, with the post-ops, gated activations, biases, alpha and beta of `matmul_direct`; batched calls of the non-GGML types on raw weights or native prepacks (see [Batched calls](#batched-calls)) | the native BRGEMM |
| raw-weight single calls the native BRGEMM safely hands back; GGML packed weights other than the supported dense Q4_0, Q4_K and Q8_0 forms; an s8 weight's zero point of one value over a static u8 / s8 source; explicitly tagged AOCL-DLP prepacks and other non-native formats | the API-selected backend; an explicit AOCL format/algo pair stays on AOCL-DLP and outranks `ZENDNNL_MATMUL_ALGO=3` |
| caller-owned explicitly native-tagged S4/U4 prepack with BF16 source (A16W4 WOQ) | cached native→AOCL-DLP conversion, then AOCL-DLP; `any` WOQ is AOCL-DLP already |
| grouped BF16 or INT8 MatMul on caller-owned native prepacks | unreorder to temporary plain weights, then cached native→custom-kernel conversion when every active expert and the complete epilogue are CK-eligible; cached native→AOCL-DLP conversion otherwise |
| grouped non-BF16/non-INT8 MatMul | existing grouped routing and fallback behavior remains unchanged |
| every other direct/BMM caller-owned native prepack the native BRGEMM declines | `unimplemented` with destination and packed weight untouched |
| the forms the default route computes wrongly or has no kernel for (W8A16, W4A16 with f16 weight scales, a column-major call on a constant weight or with integer operands, a reordered source, mixed float types, `gelu_tanh_and_mul`, the other forms listed below) | keep the native BRGEMM's error, dst untouched |

#### Batched calls

The batched layer (`bmm`) partitions a batched call for whatever kernel runs its tiles: the planner blocks the M rows of each matrix over the threads of a batch, and the parallel loops run the batch x M-block tiles, each on one thread. With the native BRGEMM as that kernel, the threads take equal shares of the batch x M rows instead, one after the other, and a thread runs a tile for each matrix its share reaches into: the rows of that matrix in its share, on the native BRGEMM. A share ends inside a matrix only where it leaves tiles of two rows or more, and a call of few rows runs on the threads its rows keep busy (a thread takes the rows of about 0.2 million multiply-adds at least, a row counted as its N × K and a thousand more for its kernel calls; two rows at least, or one where the matrices have one row, so that a decode batch of at most one matrix per thread runs one on each). Where every tile takes the same params (no binary operand that is a matrix, no source scale or zero point per row), a thread of a bf16 or f32 call of two rows or more per matrix, with a source that is not transposed and no softmax, checks and plans one call of M rows and runs its tiles on it, so that a matrix costs its kernel calls alone; the tiles of any other call are calls of the native BRGEMM of their own. The shares run in one parallel region of the call, and no exception leaves it: a share that throws fails the call.

| | |
|---|---|
| Selected | by default for a call without `lowoha_algo`; explicitly with `ZENDNNL_BMM_ALGO=3` or `6`; or with `ZENDNNL_BMM_ALGO=-1` under `ZENDNNL_MATMUL_ALGO=3` or `6`; on a CPU with AVX-512 F, BW, VL and DQ and FMA |
| Not selected | another `ZENDNNL_BMM_ALGO`; `ZENDNNL_BMM_ALGO=-1` without a native MatMul algorithm; or a call that names a non-native algorithm. A raw batched call that names a native single-call ID uses these tiles when native BMM is selected, and otherwise keeps the named call's existing refusal |
| Weights | the `Batch_B` raw matrices lie `[K, N]` `ldb` apart, or `[N, K]` with `transB`, `batch_stride_wei` elements apart (by default a matrix apart). A thread packs the weight of the matrix it is on into the native layout, in a pack of its own, once for the rows of that matrix in its share (a matrix two shares cut is packed by both threads), and its tiles read it there; a weight the batch shares is packed once for the call, and a few large weights (fewer matrices than threads, each of 1 MiB or more in the layout) are packed before the tiles, part by part by the threads of the call; the shares of a call that packs its weights before the tiles in a region of its threads run in a region of the same team, so that the runtime does not resize its team inside the call where the shares are fewer than its threads. No weight layout is cached and no caller buffer is written. The packs of a call come from a process-wide reusable arena pool, in one lease: idle arenas retain at most 256 MiB total and `clear_matmul_weight_caches()` frees them; a clear while a call holds an arena leaves that call valid and prevents the arena from returning afterward. A pack starts 128 bytes into a page: the kernel calls of a tile read it block by block, and where a block is a whole number of pages (32 bf16 columns by a K that is a multiple of 64) each call starts at the same place in a page, which the 128-byte lead keeps off the ends of one. Nothing is packed where the kernels read the raw weights in place: the plain BF16/F32 decode and narrow-N calls, and an f32 call whose threads prepare one call (above) that only stores its sums to an f32 destination (alpha 1, beta 0, no bias, no post-op) in one pass over K, on weights that lie `[K, N]`, when it has more rows than one share of a thread |
| Served | the calls a single call on a native prepack serves: bf16, f32, f16 and s8 weights (with u8 / s8 sources, scales and zero points given), row-major, with the bias, alpha, beta and post-ops of such a call, a sum post-op included, into every destination type of such a call (an f16 destination or bias on a CPU without AVX512-FP16 too). A source scale of one value per row, or per row and group (`{M, 1}`, `{M, G}`), scales the rows of every matrix of the batch, and each tile takes those of its rows. A binary post-op operand is a scalar, a row of N values, or a matrix of M rows for the call (`{M, N}`) or for each batch (`{batch, M, N}`) |
| Quantized source | a call that quantizes a bf16 / f32 source over s8 weights (`dynamic_quant` to s8, or to u8 with a zero point): the source of the whole batch is quantized once, as for any kernel, and the tiles run on the quantized rows with the scales and zero point it made. Raw and native-prepacked weights take the same path; distinct prepacks keep their explicit stride |
| Result | the bits of one native BRGEMM call per matrix for native-layout tiles, whatever the shares of the threads, and for the f32 kernels that read a raw weight in place. Plain raw BF16/F32 decode and narrow-N kernels use a different reduction grouping and match the independent reference within the destination type's numerical tolerance |
| Not served | s4 / u4 weights (a W4A8 call that quantizes its source included), a reordered or GGML packed weight, a column-major call, a binary operand of another shape, and every form a single call on the native BRGEMM does not serve. Under native BMM selection the call returns the native status, with dst and its weights untouched; it never falls back to AOCL-DLP |
| Log line | the line of the call, with `Batch_A`, `Batch_B`, `kernel=native_brgemm_blocked, layout=native_nr32, weight_cache=0` (`layout=raw` for the plain raw BF16/F32 narrow/decode calls, `kernel=native_brgemm` where `6` selects the tiles, and `weight_cache=prepacked` for native prepacks); any other f32 call whose kernels read its raw weights in place is a call on the native tiles and keeps `layout=native_nr32`; its tiles log none |

A batched call on native prepacks (`mem_format_b = 'r'` with a native `lowoha_algo`, or without `lowoha_algo` under `ZENDNNL_MATMUL_ALGO=3`; each weight of the batch a `reorder_direct` prepack of the native layout, `batch_stride_wei` elements apart, or one prepack the batch shares) runs its tiles on the native BRGEMM over them where they lie, with nothing packed, in a process that names a native algorithm for its single or its batched calls (`ZENDNNL_MATMUL_ALGO` or `ZENDNNL_BMM_ALGO` of `3` or `6`), whatever the other names. A batch that names several prepacks without `batch_stride_wei`, with a nonzero stride shorter than one layout, or with a declared capacity shorter than the batch span returns `status_t::failure`, with nothing read or written. Dynamic source quantization preserves the prepack and runs the quantized rows on it. When native BMM is not selected, a prepack the batch shares may be unreordered and cached in AOCL-DLP layout for the selected batched kernel; a batch of several prepacks returns `status_t::unimplemented`.

**One layout per weight.** The native layout of a weight is made from the weight alone: its type, its bytes, K, N, ldb, transB and the format of its buffer (raw, a caller-owned native prepack, or an AOCL-DLP blocked prepack the native BRGEMM unreorders), in blocks of 32 columns. Nothing of a call (M, the post-ops or gated activation, the thread count, the weight cache mode, the route) changes it, and calls in any order share it. The weight cache mode decides only where a layout made from raw/AOCL bytes lives; a caller prepack is read where it lies:
- mode 0 (or a weight that is not constant): packed for each call, M = 1 included, and freed when it returns; a weight buffer that takes a new weight between calls gives the new weight's result;
- mode 1: cached for the weight pointer, next to the raw weight, and packed again from the buffer's new bytes when the two ends of the bytes it was packed from change;
- mode 2: as mode 1, except that under `ZENDNNL_MATMUL_ALGO=3` the first call rewrites a raw bf16, f16 or s4 weight, or the library-owned normalization of a GGML pack (the S4 of Q4_0/Q4_K, the S8 of Q8_0, whose unpack allocates room for the native image), in place when its layout fits the buffer (a contiguous ldb and N a multiple of 32; bf16 with K even, s4 with K a multiple of 8), and every later call, of any M or post-op, reads that image. The transient `lowoha_algo = native_brgemm` route does not retain a blocked layout.
- caller-owned native prepack: all cache modes read the supplied layout directly; no call packs, caches or rewrites it.

**A buffer rewritten in place belongs to blocked native BRGEMM.** Weight cache mode 2 (`ZENDNNL_MATMUL_WEIGHT_CACHE`) is the default. Under `ZENDNNL_MATMUL_ALGO=3`, from the first call with `is_weights_const` set that rewrites a weight in place, its buffer holds the native layout instead of the weight. A framework that reads, updates, or shares that buffer must use `weight_cache_type = 1` or `is_weights_const = false` from the first call; the same applies to read-only memory. A GGML call whose effective algorithm is ALGO 3 unpacks its pack into a library buffer, which native rewrites in place at mode 2 whatever the weight type, Q8_0's s8 included; when native cannot serve that call it falls back to the default route over that buffer while the buffer holds no native image (a Q4_K call there takes only the grouped S4 kernel, which applies its offset), and fails over one. An explicit per-call non-native algorithm wins over the process default and follows the established unpacked route. At mode 1 its normalization remains raw; at mode 2 a later override on a normalization already rewritten by native fails rather than reading the native image. One mode-2 packed pointer/shape stays in one call family until clear: a dense native weight is not also submitted directly to `group_matmul_direct`, or conversely. Clearing the native cache also drops those library-owned GGML buffers, so their next call recreates raw normalization from the immutable pack.

**M = 1 calls.** An M = 1 call runs on the GEMV kernels of the native BRGEMM, which read the weight's layout as it is (the layout cached at weight cache mode 1, the image at mode 2, the pack of the call at mode 0), with no other pack or copy of the weight: one kernel per type (`gemv=bf16`, `f32`, `f16`, `f16_ph`, `s8` where the source scales are per tensor or per row and the weight scales per tensor or per column, `s8_group` where the source or the weight scales are per group, `s4`) reads a few 32-column blocks side by side, each a stream of its own, all fed by one load of the source per K step. Each output column takes the steps of the tile kernel of its type in K order (the dot products of K pairs of bf16, the fused multiply-adds of f32 and of widened f16, the f16 multiply-adds in blocks of 256 K steps, the exact int32 sums of INT8 and s4 with the tiles' dequantization and group steps), and the epilogue is the tiles' (alpha and beta, every bias type, post-ops, gated activations, requantization, the dst types), so an M = 1 call gives the bits the tiles give it. The columns go to the threads of the call's plan in whole blocks (a gate block of a gated call with its up block, or runs of 16 columns where the halves are not whole blocks; the f32 and f16 GEMV kernels read a block's second 16 columns right after its first, so a gated f32 or f16 call whose halves are not whole blocks stages its rows), each block over all of K, the threads spread over the team when there are fewer blocks than threads. Each thread reads two blocks at a time, each continuing the stream of the block it read before, or four where its share of a bf16, f32 or f16 layout fits half its L2, which gives the multiply-adds more accumulators to hide their latency. Three keys of `ZENDNNL_MATMUL_NATIVE_CONFIG` and of a tuning file set these choices, each keeping the bits: `gemv` (1 by default; 0 runs M = 1 calls on the tiles instead), `gemv_blocks` (the most blocks one kernel call reads, 1 to 4, a thread's share of fewer in one call; at most 2 for s8 and s4 weights, whose kernels take two at most; a gated call whose halves pair as whole blocks reads a gate block with its up block, so 1 and 3 read 2 there; unset: the rule above) and `gemv_one_thread_pct` (the percent of the L2, 0 to 1000, that the layout of an M = 1 call on the calling thread takes at most, on the GEMV kernels or the tiles; 25 by default, 0 for none). The `[MATMUL.NATIVE_BRGEMM]` line of a call on the GEMV kernels names the threads that took its columns, at most its `team=`, and the most blocks one of their kernel calls read (`gemv_threads=`, `gemv_blocks=`) when `gemv_blocks` or `gemv_one_thread_pct` is set.

**Gated activations.** The native layout of a weight depends on the weight alone, not on the call: a gated call reads the layout a plain call on the same weight cached or wrote in place, and the two share it, so a weight a first call rewrote in place (weight cache mode 2) serves later plain and gated calls alike. `silu_and_mul` and `gelu_and_mul` take the `[gate | up]` halves of the weight's N columns, gate column i paired with up column N / 2 + i. With N a multiple of 32, each tile computes gate columns and their up columns side by side and pairs them, for every weight type. Tiles of 64 columns or more hold whole 32-column blocks of each half; a plan of narrower tiles runs tiles of 64 columns where those deal out evenly over the team (or number at least 8 per thread), and otherwise tiles of 32 columns, a run of 16 gate columns and its 16 up columns, whose kernel calls read the up run where it lies (the bf16, s8 and s4 kernels at a second address, the f32 and f16 kernels in a call of 16 columns per run), keeping the tile count the plan was balanced for; a plan of 16-column tiles runs half as many, in row blocks of fewer rows where the team would otherwise have fewer units than threads. With any other even N, and at M = 1 for f32 and f16 weights whose halves are not whole 32-column blocks (above), the call stages whole rows of its pre-activation in an M × N f32 buffer of the calling thread, kept across its calls up to 4 MiB; rows a call needs above that serve the thread's calls that need them, and its next staged call that fits in 4 MiB frees them. A check of the call (`native_brgemm_refusal`) allocates none. The threads of the tiles' parallel region pair the halves of all rows once every tile is done. The `[MATMUL.NATIVE_BRGEMM]` line of a call over the halves ends with `pairing=` and the tile width at which its tiles paired them, or `pairing=staged`. `swiglu_oai_mul` takes interleaved pairs, gate column 2i and up column 2i + 1. Either way alpha, beta, the bias and the post-ops act on the N pre-activation columns, then the activation, as `matmul_direct` defines it. `gelu_tanh_and_mul` is `gelu_and_mul` with GELU's tanh approximation, `0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3)))` (the `gelu_tanh` post-op's), over the same halves; `gelu_and_mul` is GELU's erf form on every route. Only the native BRGEMM serves `gelu_tanh_and_mul`: on any other route the call returns `status_t::unimplemented`, with dst untouched and one error line.

`matmul_direct` checks its inputs before any route runs, unless `ZENDNNL_DIAGNOSTICS_ENABLE=0` turns the checks off, and returns `status_t::failure` with an error line for a call they reject. With the checks on, four parts of the list above are narrower:
- source scales: per tensor, or per row or `{M, G}` only with an s8 source or a bf16 / f32 source the call quantizes to s8, no source zero point, an f32, bf16, u8, s8 or s32 dst (not f16), and weight scales per column or per group (`G × N` of them with an `{M, G}` source scale);
- W4A8 source scales: f32, bf16 or f16, per row or `{M, G}` (`{1, 1}` only at M = 1);
- source zero points: per tensor, and on native U8 execution per row as `{M,1}` or batched `{1,M,1}`;
- data types, by the type of the source whatever the weight (a bf16 / f32 source the call quantizes included): no f32 source into a bf16 or f16 dst, no bf16 source into an f16 dst (but for a bf16 × bf16 call that asks for the native BRGEMM, below), and no f16 source into a bf16 dst.

With the checks on they also refuse, with `status_t::failure` before any route, an f16 source the call quantizes for s4 weights, an f16 call with a weight zero point, and an f16 call into a bf16 dst; with the checks off the native BRGEMM refuses the first with `status_t::unimplemented`.

The native BRGEMM serves the whole list only with the checks off. On every other route an f16 source, weight, dst, bias or binary operand needs AVX512-FP16, which `matmul_direct` checks before the checks above: without it such a call returns `status_t::isa_unsupported`. A call that asks for the native BRGEMM takes them without AVX512-FP16: there the native BRGEMM widens f16 values to f32 and rounds f32 results to f16 with AVX-512 F.

An f16 × f16 call keeps the weight in f16 in the native layout (per block of 32 columns, K rows of 32 values: the raw weight's size when N is a multiple of 32, so weight cache mode 2 rewrites a contiguous weight in place under `ZENDNNL_MATMUL_ALGO=3`, as a bf16 one) and runs on one of two kernel families over that layout, which the CPU and `ZENDNNL_MATMUL_NATIVE_F16_ACCUM` pick once per process; the `[MATMUL.NATIVE_BRGEMM]` line of the call names them (`kernels=f16_ph` or `kernels=f16`):

- On a CPU with AVX512-FP16, in a build whose compiler has the AVX512-FP16 intrinsics, with `ZENDNNL_MATMUL_NATIVE_F16_ACCUM` unset or `f16` (the default), the f16_ph kernels read the call's f16 source rows as they are (a transposed source is copied once into rows K apart) and multiply-add in f16, 32 lanes to an instruction. Where N is a multiple of 64, a tile can span two 32-column blocks that share each source broadcast. By default (`f16_wide_min_m=0` in `ZENDNNL_MATMUL_NATIVE_CONFIG`), the planner considers these wide tiles for batches of at least 8 rows that fit in one kernel call (up to 12 with default settings), and at exactly 32 rows, provided the call's original N is a multiple of 64, there are at least two wide tiles per requested thread and the busiest worker retained by `min_tiles_per_thread` has at most 125% of the average number of tiles. It also considers wide tiles from 192 rows. A positive `f16_wide_min_m` sets a single lower bound instead. The planner still uses 32- or 16-column tiles for other N or where the team would have fewer tiles than threads.

  Each output accumulates in f16 over blocks of 256 K steps from the start of K, and each block's sum, widened to f32 exactly, is added in K order to the output's f32 sum. f16 has 10 mantissa bits: a running f16 sum over a long K loses the products that fall below its last bit (a sum of ones stops at 2048), and the blocks bound that loss by one block whatever K. A block of k products (k ≤ 256) is off by at most k·2⁻¹¹ / (1 − k·2⁻¹¹) of the sum of their magnitudes, 0.143 at 256 (a worst case; rounding errors of random sign mostly cancel), and the f32 additions of the blocks add about 2⁻²⁴ of the magnitudes per block. The bound holds while a block's partial sums stay in the normal range of f16, 2⁻¹⁴ to 65504 in magnitude. Above it a partial sum overflows to infinity. Below it each f16 step is off by up to 2⁻²⁵ absolutely, so a block of tiny products can lose them all: 256 products of 2⁻¹³ × 2⁻¹³ give 0 instead of 2⁻¹⁸. `ZENDNNL_MATMUL_NATIVE_F16_ACCUM=f32` sums such products in f32, where only the f16 dst then rounds. The K passes of every plan are whole blocks and every tile width takes the same steps for an output, so the bits do not depend on the plan, the threads or the M split. These calls widen nothing and keep no buffer.
- On a CPU without AVX512-FP16, in a build without the intrinsics, or with `ZENDNNL_MATMUL_NATIVE_F16_ACCUM=f32`, the f16 kernels widen the source to f32 once per call (into a buffer of M × K floats; the process keeps such buffers for later calls, at most 32 of them and 512 MiB over all threads, and `clear_matmul_native_weight_caches()` frees them) and add the products of the widened values in K order, one f32 fused multiply-add each, whatever the plan: the error of an f32 sum, at half the multiply-adds per instruction of the f16_ph kernels.

Either way alpha, beta, the bias, the post-ops and an f16 dst's rounding to nearest even follow, and M = 1 calls run on the GEMV kernels with the same steps. The AOCL-DLP route accumulates F16 in F16 too, over K blocks of its own (its measured error stops growing from K 2048 and stays above the native BRGEMM's), so its results differ from the native BRGEMM's.

The checks also take, for a call that asks for the native BRGEMM, the `mish` post-op on the INT8 sym-quant, dynamically quantized and W4A8 calls that the other routes refuse it on (not on GGML packed weights), and an f16 dst of a bf16 × bf16 call (not one the call quantizes), which the native BRGEMM rounds from its f32 results, on a CPU without AVX512-FP16 too.

Both an explicit native `lowoha_algo` and process-wide
`ZENDNNL_MATMUL_ALGO=3` treat native BRGEMM as preferred: a safe
`status_t::unimplemented` or `status_t::isa_unsupported` refusal runs on
AOCL-DLP instead (an ALGO-3 call over a GGML pack takes the default route,
over its unpacked weight while that weight holds no image the native BRGEMM
rewrote in place). WOQ S4/U4 calls therefore stay on AOCL, including supported
per-group F32/BF16 scales and U4 zero points. A caller-owned native prepack is
unreordered and cached in AOCL layout before that fallback. Raw weights remain
raw and AOCL owns their normal reorder/cache:
- on a CPU without AVX512-FP16, a call with an f16 source, weight, dst, bias or binary operand, which only the native BRGEMM takes there, returns `status_t::isa_unsupported` before any other check, with dst untouched and the error line of the default route's AVX512-FP16 check, as with the algorithm unset;
- `matmul_direct` runs the default route's input checks on it first: a call the checks take only for the native BRGEMM (f16 W4A8 scales, `mish` on a quantized call, a u8 / s8 / s32 dst of a per-token or per-group call) fails there with their error line, before any route reads it;
- the call caches its weight out of place (weight cache mode 1 at most), as a later call on the buffer may read the raw weight on the native BRGEMM;
- whatever the process's weight cache mode is now (an image written in place, and a native call that took mode 2, outlive a downgrade of the mode), the call holds the bytes of its raw weight of any type, as it lays the weight out (a column-major `[K, N]` weight spans `(N - 1) * ldb + K` elements, two to a byte for u4 and s4), until it returns: a concurrent native call that would rewrite the buffer in place waits for it, and if such a rewrite ran after the native BRGEMM looked at the call, the call returns `status_t::failure` with one error line instead, as no other route reads a buffer the native BRGEMM rewrote;
- one warning line per process for each reason says so. A batched call takes its kernel from the batched route (see [Batched calls](#batched-calls)): one whose tiles the native BRGEMM was to run and does not logs the line for the reason they are turned away with, and one whose kernel is not the native BRGEMM logs it for `a batched call`.

Such a call keeps its error instead when its arguments are wrong (N or K below 1, an ldb below a weight row as the call lays the weight out, K elements for a row-major `[N, K]` weight (transB) or a column-major `[K, N]` one and N otherwise, a bad shape, leading dimension or buffer), when its buffer holds an image the native BRGEMM wrote in place (`status_t::failure`, the error line saying no other route reads it) or a custom-kernel image, and when the native BRGEMM fails after it took the call (`status_t::failure`). The default route serves the calls it takes as it does with the algorithm unset, with that route's own limits.

It also keeps the native BRGEMM's error (`status_t::unimplemented`, or `status_t::isa_unsupported`), with dst untouched, for the forms the default route returns success for with a dst that is wrong or not written, and for an activation it does not implement:
- a column-major call on a constant weight, or with an s8 / s4 / u4 weight or a u8 / s8 source;
- a reordered source (`mem_format_a = 'r'`);
- W8A16 (an s8 weight with a bf16, f32 or f16 source the call does not quantize);
- W4A16 (an s4 or u4 weight with a source the call does not quantize) with f16 weight scales;
- a call of a float source the call does not quantize into an s32, s8 or u8 dst (with a float, s4 or u4 weight);
- source, weight and dst types the default route has no kernel for: a float source and weight of two types (a bf16 source with an f32 weight, for example), a bf16 × bf16 call into an f16 dst, a u8 / s8 source with a float or u4 weight, and an s4 weight with an f32 or u8 source;
- a source the call quantizes to s8 with a source zero point, or to u8 with a zero point per row;
- a weight zero point of an s8 weight with more than one value or over a source the call quantizes, and zero points with an alpha other than 1 over an s8 weight;
- f16 weight or source scales over an s8 weight, f32 weight scales with bf16 source scales, and bf16 weight scales with f32 source scales over an s4 weight (W4A8);
- `gelu_tanh_and_mul`, which only the native BRGEMM implements;
- in a build without AOCL-DLP, what the default route of that build, the reference kernel, does not compute: a column-major call, a reordered (`mem_format_b = 'r'`) or GGML packed weight, per-group weight scales of an s8 weight without source scales of the same groups, a binary operand that is neither `{1, N}` nor rows of N values, and a pooling post-op.

Its error line says why: `matmul_direct: native BRGEMM did not serve the call (<reason>); not handed back: the default route does not compute <form> correctly` (`...; not handed back: the default route does not compute a call of these source, weight and dst types` for the types it has no kernel for, `...; not handed back: the default route does not implement gelu_tanh_and_mul`, `...; not handed back: the default route of a build without AOCL-DLP does not compute <form>` for the reference kernel's forms), and no default-route line is logged.

Under `ZENDNNL_MATMUL_ALGO=3` a call on an AOCL-DLP blocked prepack whose `lowoha_algo` names AOCL-DLP blocked keeps its AOCL-DLP route when blocked native BRGEMM does not serve it. Group matmul never reaches native BRGEMM and runs as with the algorithm unset.

Each call's plan (tile widths, rows per call, M blocks, K passes, schedule and team) comes from the native BRGEMM's built-in planner, which reads the CPU's cache sizes and L3 domains. `ZENDNNL_MATMUL_NATIVE_CONFIG` and a tuning file (`ZENDNNL_MATMUL_NATIVE_TUNING_FILE`) set it for classes of calls (see [runtime_env.md](../../runtime_env.md)); the offline tuner in `tools/native_brgemm_tuning` measures plans on a machine and writes such a file: for M from 2 the plans of the tiles, and for M = 1, which runs on the GEMV kernels (see M = 1 calls above) and takes none of the plan's tiles, M blocks or K passes, their keys.

An entry of a tuning file and a clause of `ZENDNNL_MATMUL_NATIVE_CONFIG` name the weights they apply to with `dtype`: `bf16`, `f32`, `f16`, `s8` or `s4` for a weight of that type, and `q4_0`, `q8_0` or `q4_k` for a GGML weight of that format that the call unpacked (the dense Q4_0, Q4_K and Q8_0 calls above, on their s4 and s8 normalizations). An entry of `s4` or `s8` takes no GGML weight, and an entry of one GGML format no weight of another, so each is tuned apart. The plans of Q4_0 and Q4_K weights follow keys of their own, `q4_0_l1_pct` and `cm_q4_0_min_m`, `q4_k_l1_pct` and `cm_q4_k_min_m`, with the defaults of the s4 keys `int4_l1_pct` and `cm_int4_min_m`, which apply to s4 weights alone; the INT8 tile's keys (`int8_mr`, `int8_cw`, `direct_store`, `int8_copy_par_min`, `int8_blocks_min_m`) apply to all of them, and an entry's `dtype` scopes them to one format. With the built-in keys a GGML weight takes the plan of the same call on its s4 or s8 normalization.

### AOCL-DLP route

With `lowoha_algo` and the algorithm unset, BF16×BF16, F32×F32, F16×F16,
INT8, and eligible DA8W4 first try native BRGEMM and safely hand supported
raw-weight refusals back to this route. A16W4 retains the main flow. `aocl_dlp`,
`aocl_dlp_blocked`, and every other kernel except the reference kernel and
oneDNN pass the calls they do not serve to AOCL-DLP. On that route:
- **Sharing raw weights with an implicit native default.** With the process algorithm unset, an explicit non-native call of a default-native family caps effective weight-cache mode 2 to mode 1 and holds a shared raw-reader lease for the call. A concurrent backend may publish an in-place image only after that reader finishes. If native already published an image, the later non-native call fails without touching dst instead of interpreting native bytes as raw AOCL input.
- **Post-ops the chain does not map.** The AOCL-DLP chain applies relu, leaky relu, gelu tanh, gelu erf, sigmoid, swish, tanh, clip, mish, binary add, binary mul and sum (from a copy of dst, see [Sum Post-Op](#sum-post-op)). A call whose chain holds elu, square, abs, sqrt, exp, log, hardswish, hardsigmoid, binary sub, binary div or softmax runs on the reference kernel instead, with one info line, and gets the results of the same call with `lowoha_algo = matmul_algo_t::reference`. It returns `status_t::unimplemented` where the reference kernel does not serve it: a column-major call, AOCL-prepacked or GGML packed weights, per-group weight scales of an S8 or S4 weight without a source scale of the same groups, a BF16 / F32 source with S8 weights and no source scale, or a binary operand that is neither `{1, N}` nor rows of N values. The reference kernel reads the weight buffer as given. Outside the shared-raw case above, every call on one weight buffer must take the same route, since at weight cache mode 2 AOCL-DLP may rewrite a constant weight in place.
- **Refused post-ops.** A `pooling` post-op returns `status_t::unimplemented`, and so does a gated activation with any of the post-ops above.
- **Weight scales.** With s8 weights, one weight scale value or one per column runs on any wiring. Per-group weight scales `{G, N}` run only on the S8 rows of the INT8 pair table with F32 or BF16 output, with no zero point, a group size `K / G` that is a multiple of 4 and `G × N` values. Those rows run on the sym-quant kernel, which reads F32 weight scales, or weight scales of the source scale's type. Any other weight scale returns `status_t::unimplemented`.
- **INT8 alpha and beta.** AOCL-DLP's GEMMs with s8 weights, or with s4 weights and a u8 / s8 source, take alpha and beta as int32. An alpha or beta that is not an integer int32 holds returns `status_t::unimplemented`. A nonzero beta with s8 weights is applied in two places. For a u8 / s8 source with one source scale value into an S32, S8 or U8 destination, beta * C is added to the int32 sum before the scales. On the sym-quant kernel (S8 source, no zero point, F32 or BF16 destination), it is added after the scales, with per-token source scales (`{1, 1}` at M = 1 included), per-group source scales or per-group weight scales. Any other nonzero beta with s8 weights returns `status_t::unimplemented`: for example into an F32, BF16 or F16 destination with one source scale value and per-tensor or per-channel weight scales, or with a BF16 / F32 source the call does not quantize. The reference kernel and the native BRGEMM place beta * C as these kernels do: after the scales into an F32, BF16 or F16 destination, `alpha * (A x B) + beta * C`. Into an S32, S8 or U8 destination they add it to the integer sum before the scales, `(alpha * S + beta * C) * src_scale * wei_scale`, when the source scale and the weight scale have one group over K each (per tensor or per token, over per-tensor or per-channel weight scales); with `{G, N}` weight scales it follows the sum of the scaled groups, `alpha * sum + beta * C`, and with `{M, G}` source scales over per-tensor or per-channel weight scales it precedes the weight scale only, `(alpha * sum + beta * C) * wei_scale`, where sum adds each group's integer sum times its source scale.
- **Auto tuner.** Under `ZENDNNL_MATMUL_ALGO=auto` (8) these rules apply to the calls that run on AOCL-DLP. When every candidate of `ZENDNNL_MATMUL_AUTO_ALGO_CANDIDATES` is oneDNN or the reference kernel, no rule applies. Otherwise a call with a post-op the chain does not map runs on the reference kernel as above, and a call AOCL-DLP refuses for its weight scales, alpha or beta runs on the first candidate off AOCL-DLP, or is refused when there is none. A call with a sum post-op the auto tuner would run is not the auto tuner's: it runs on AOCL-DLP whatever the candidates (see [Sum Post-Op](#sum-post-op)), and is refused when AOCL-DLP refuses it.

A refused call leaves dst untouched and writes one error line. The one-op group route, which runs gated activations and the calls `single_matmul_group_routable` admits, applies the weight-scale count rule, the int32 alpha and beta rule, and the post-op rule of gated activations. `group_matmul_direct` refuses an operation with a post-op the chain does not map, or pooling, unless the operation runs on oneDNN, and an operation with a sum post-op on any backend. oneDNN and the reference kernel keep their own handling of these calls.

### Via `matmul_params`

Set the `lowoha_algo` field on the `matmul_params` struct using the `matmul_algo_t` enum:

```cpp
matmul_params params;
params.lowoha_algo = matmul_algo_t::aocl_dlp;
```

### Via Environment Variable

Export `ZENDNNL_MATMUL_ALGO` before running the application using the value from the table above:

```bash
export ZENDNNL_MATMUL_ALGO=1   # selects aocl_dlp_blocked
```
