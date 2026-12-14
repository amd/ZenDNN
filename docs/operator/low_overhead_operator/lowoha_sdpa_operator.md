
(Copyright (c) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.)

# LowOHA SDPA Operator

## Overview

The **SDPA (Scaled Dot-Product Attention) API** (`sdpa_direct`) is a high-performance, framework-agnostic implementation of the flash attention algorithm for CPU inference. It accepts raw pointers and stride metadata, eliminating any dependency on PyTorch ATen or other framework tensors.

It computes the standard multi-head attention:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q \cdot K^T}{\sqrt{d_k}} + M\right) \cdot V
$$

Where:
- *Q* ∈ ℝ<sup>B×H×S<sub>q</sub>×D</sup>: Query tensor
- *K* ∈ ℝ<sup>B×H<sub>kv</sub>×S<sub>kv</sub>×D</sup>: Key tensor
- *V* ∈ ℝ<sup>B×H<sub>kv</sub>×S<sub>kv</sub>×D</sup>: Value tensor
- *M*: Optional attention mask (additive, broadcastable 2-D or 4-D)
- *d<sub>k</sub>*: Head dimension (used for default scaling)

For self-attention S<sub>q</sub> == S<sub>kv</sub>. For cross-attention (e.g. encoder-decoder models like T5/MT5, or attention pooling in SigLIP) they may differ.

The `sdpa_params` structure is a *unified* parameter block designed for both a flash-style backend and a future BMM-based backend. Today only the **flash backend** is active (the BMM path is reserved and disabled in `lowoha_sdpa.cpp`); the flash backend selects its tile sizes and SIMD specialization automatically from the workload, with no manual algorithm knob.

Include `lowoha_operators/sdpa/lowoha_sdpa.hpp` (namespace `zendnnl::lowoha::sdpa`).

### Key benefits

- Zero framework overhead — operates on raw data pointers with explicit strides
- Runtime SIMD dispatch — AVX-512 when available, scalar fallback otherwise
- Tiled flash attention — O(S) memory instead of O(S²) for the attention matrix
- OpenMP parallelization across batch × heads × query tiles
- Thread-local scratch buffer reuse across calls
- Self- and cross-attention support, with optional additive 2-D / 4-D mask and causal masking
- FP32 / BF16 / FP16 inputs with FP32 internal precision for numerical stability
- Optional BF16 dynamic-INT8 compute for Q×K^T and/or probability×V using
  ZenDNN reorder and matmul APIs

## API signature

```cpp
status_t sdpa_direct(
  const void *query,      // Query tensor data pointer  [B, H, S_q,  D]
  const void *key,        // Key tensor data pointer    [B, H_kv, S_kv, D]
  const void *value,      // Value tensor data pointer  [B, H_kv, S_kv, D]
  const void *attn_mask,  // Optional attention mask (can be nullptr)
  void *output,           // Output tensor data pointer [B, H, S_q,  D]
  sdpa_params &params     // SDPA parameters (dimensions, strides, dtypes, etc.)
);
```

### Parameters

`sdpa_params` is the unified parameter structure for all SDPA backends:

```cpp
struct sdpa_params {
  // Tensor dimensions
  int64_t batch;
  int64_t num_heads;
  int64_t kv_num_heads;   // K/V heads for GQA/MQA; 0 = num_heads
  int64_t seq_len;         // Q / Output sequence length (S_q)
  int64_t kv_seq_len;      // K / V sequence length (S_kv); 0 = same as seq_len
  int64_t head_dim;

  // Per-tensor BHSD strides
  int64_t q_stride_b, q_stride_h, q_stride_s, q_stride_d;
  int64_t k_stride_b, k_stride_h, k_stride_s, k_stride_d;
  int64_t v_stride_b, v_stride_h, v_stride_s, v_stride_d;
  int64_t o_stride_b, o_stride_h, o_stride_s, o_stride_d;

  // Mask parameters (raw 4-D sizes + strides)
  int mask_ndims;
  int64_t mask_sizes[4];
  int64_t mask_strides[4];

  // Data types
  data_type_t qkv_dt;      // Q/K/V data type (f32, bf16, or f16)
  data_type_t out_dt;      // Output data type (must equal qkv_dt, or none)
  data_type_t mask_dt;     // Mask data type (f32 for any supported qkv_dt; bf16 only with bf16 Q/K/V; f16 only with f16 Q/K/V)

  // Computation parameters
  double scale;            // Attention scale (0 = auto: 1/sqrt(head_dim))
  bool is_causal;          // Enable causal (upper-triangular) masking
  bool sliding_window;          // Enable sliding-window attention (default false)
  int64_t sliding_window_size;  // Window width W; required when sliding_window
  double dropout_p;        // Dropout probability (must be 0)
  bool is_qk_quant;        // BF16 Q/K dynamic-INT8 Q×K^T compute (default false)
  bool is_pv_quant;        // BF16 V / u8 probability INT8 P×V compute (default false)

  int32_t num_threads;     // Number of OpenMP threads (0 = auto)

  // Packed variable-length mode (see "Packed variable-length batches")
  const int32_t *cu_seqlens_q;  // batch + 1 query offsets; nullptr = dense mode
  const int32_t *cu_seqlens_k;  // batch + 1 key offsets; nullptr = same as cu_seqlens_q
};
```

| Field | Type | Description |
|-------|------|-------------|
| `batch` | `int64_t` | Batch size (B) |
| `num_heads` | `int64_t` | Number of query/output attention heads (H) |
| `kv_num_heads` | `int64_t` | Number of key/value heads (H<sub>kv</sub>) for GQA/MQA; `0` = same as `num_heads` |
| `seq_len` | `int64_t` | Query / output sequence length (S<sub>q</sub>) |
| `kv_seq_len` | `int64_t` | Key / value sequence length (S<sub>kv</sub>); `0` = same as `seq_len` |
| `head_dim` | `int64_t` | Per-head feature dimension (D) |
| `q/k/v/o_stride_*` | `int64_t` | Per-tensor BHSD strides (see [Stride requirements](#stride-requirements)) |
| `mask_ndims` | `int` | Mask rank: `0` (none), `2`, or `4` |
| `mask_sizes` / `mask_strides` | `int64_t[4]` | Mask shape and strides |
| `qkv_dt` | `data_type_t` | Q/K/V data type (`f32`, `bf16`, or `f16`) |
| `out_dt` | `data_type_t` | Output data type (must equal `qkv_dt`, or `none`) |
| `mask_dt` | `data_type_t` | Mask data type (see [Supported data types](#supported-data-types)) |
| `scale` | `double` | Attention scale; `0` = auto (`1/sqrt(head_dim)`) |
| `is_causal` | `bool` | Enable causal (upper-triangular) masking |
| `sliding_window` | `bool` | Enable sliding-window attention; defaults to `false` |
| `sliding_window_size` | `int64_t` | Window width W, must be `> 0` when `sliding_window` is `true` |
| `dropout_p` | `double` | Dropout probability (must be `0`) |
| `is_qk_quant` | `bool` | Quantize BF16 Q/K per token and run Q×K^T in INT8; requires AOCL-DLP and AVX512-VNNI |
| `is_pv_quant` | `bool` | Quantize BF16 V per channel and the softmax tile to u8, and run probability×V in INT8; requires AOCL-DLP and AVX512-VNNI |
| `num_threads` | `int32_t` | OpenMP thread count; `0` = auto |
| `cu_seqlens_q` | `const int32_t *` | Query offsets for packed variable-length batches; `nullptr` (default) = dense BHSD mode |
| `cu_seqlens_k` | `const int32_t *` | Key/value offsets for packed batches; `nullptr` = same as `cu_seqlens_q` (self-attention) |

#### `seq_len` vs `kv_seq_len`

| Field | Applies to | Description |
|-------|-----------|-------------|
| `seq_len` | Q, Output | Query sequence length (S<sub>q</sub>) |
| `kv_seq_len` | K, V | Key/Value sequence length (S<sub>kv</sub>). Set to `0` to use `seq_len` (self-attention). |

For **self-attention** (e.g. ViT encoder, GPT), set `kv_seq_len = 0` or `kv_seq_len = seq_len`.

For **cross-attention** (e.g. T5/MT5 decoder attending to encoder, SigLIP attention pooling), set `kv_seq_len` to the actual K/V sequence length.

#### `num_heads` vs `kv_num_heads`

For standard MHA, set `kv_num_heads = 0` or `kv_num_heads = num_heads`.
For MQA/GQA, set `kv_num_heads` to the compact K/V head count. The flash
backend requires `num_heads % kv_num_heads == 0` and maps each query head `h`
to K/V head `h / (num_heads / kv_num_heads)`, so K/V do not need to be
expanded or copied before calling `sdpa_direct`.

#### Stride requirements

The flash backend uses per-tensor BHSD strides to support non-contiguous memory layouts. The following constraints must be satisfied:

| Stride | Requirement | Reason |
|--------|-------------|--------|
| `q_stride_d`, `k_stride_d`, `v_stride_d` | Must be `1` | GEMM requires contiguous head dimension |
| `q_stride_s`, `k_stride_s`, `v_stride_s` | Must be `> 0` | Sequence stride is the GEMM leading dimension |
| `o_stride_s`, `o_stride_d` | Must be `> 0` | Output must be writable |
| `o_stride_b` | Must be `> 0` when `batch > 1` | Parallel writes must not alias |
| `o_stride_h` | Must be `> 0` when `num_heads > 1` | Parallel writes must not alias |

#### Supported data types

| Q/K/V Type | Mask Type | Output Type | Notes |
|------------|-----------|-------------|-------|
| FP32 | FP32 | FP32 | Standard floating-point |
| FP32 | None | FP32 | No attention mask |
| BF16 | FP32 | BF16 | Mixed-precision BFloat16 |
| BF16 | BF16 | BF16 | Full BF16 pipeline |
| BF16 | None | BF16 | No attention mask |
| FP16 | FP32 | FP16 | Mixed-precision IEEE half (requires AVX512-FP16, see below) |
| FP16 | FP16 | FP16 | Full FP16 pipeline (requires AVX512-FP16, see below) |
| FP16 | None | FP16 | No attention mask (requires AVX512-FP16, see below) |

> **Note:** Internal precision is FP32 across all paths. Both the Q×K^T and softmax×V matmuls write FP32 outputs into the per-thread accumulators (`aocl_gemm_bf16bf16f32of32` for BF16 inputs, or by default the BF16 custom kernel, which `ZENDNNL_SDPA_BF16_CK=0` turns off, see [runtime_env.md](../../runtime_env.md); `aocl_gemm_f16f16f32of32` for FP16 inputs, `aocl_gemm_f32f32f32of32` for FP32 inputs). Online-softmax max/sum reductions and the running output accumulator stay in FP32. `out_dt` must either equal `qkv_dt` or be `data_type_t::none`.

#### Dynamic INT8 compute

`is_qk_quant` and `is_pv_quant` independently select INT8 compute for the two
attention matmuls. Both default to `false`, both require BF16 Q/K/V with BF16
output, and each may be set on its own:

| `is_qk_quant` | `is_pv_quant` | Q×K^T | probability×V |
| --- | --- | --- | --- |
| `false` | `false` | BF16 | BF16 |
| `true` | `false` | INT8 s8×s8 | BF16 |
| `false` | `true` | BF16 | INT8 u8×s8 |
| `true` | `true` | INT8 s8×s8 | INT8 u8×s8 |

Either flag selects INT8 only when the Q/K/V data type is BF16. FP32 and FP16
calls continue through their normal floating-point paths, so mixed-dtype
workloads are unaffected. Both flags require the flash backend; requesting
either with another kernel returns `status_t::unimplemented`.

The public tensor data types do not change. Internally, the INT8 matmuls run
on the INT8 custom kernel, and their K and V operands are quantized while
they are packed into its layout: once per (batch, K/V head, 32-key block),
inside the flash loop's parallel region, so every query tile and every query
head of a GQA group reads the same packed blocks. With `is_qk_quant`:

- K is quantized per token to symmetric s8 while it is packed, and each query
  tile quantizes its own Q rows per token to the u8 (s8 + 128) the custom
  kernel reads.
- Q×K^T writes dequantized FP32 scores.
- The attention scale is folded into the per-token Q dequantization scales.

With `is_pv_quant`:

- V is quantized to s8 with one scale per channel over all keys of its head
  while it is packed.
- The online-softmax exponential loop writes its known `[0, 1]` output directly
  as u8 with scale `1/255`, avoiding a separate probability min/max scan or
  reorder.
- probability×V runs u8×s8 and accumulates dequantized FP32 output.

When `is_pv_quant` is set without `is_qk_quant`, Q×K^T stays on the BF16 GEMM
with the attention scale folded into its alpha, and only the V and probability
tensors are quantized. When `is_qk_quant` is set without `is_pv_quant`,
probability×V stays on the BF16 GEMM.

The variable-length path keeps the up-front scheme: Q and K are quantized per
token and V per channel by grouped LOWOHA `group_dynamic_quant` calls before
the flash loop, and its INT8 matmuls pack B on every call, on the INT8 custom
kernel by default or on AOCL-DLP with `ZENDNNL_SDPA_INT8_CK=0` (see
[runtime_env.md](../../runtime_env.md)).

Online softmax max/sum reductions and the running output accumulator remain
FP32 in every combination. Both paths require an AOCL-DLP-enabled build and
AVX512-F, AVX512-BW, AVX512-VL and AVX512-VNNI.

##### ISA requirement for FP16

The FP16 paths require **AVX512-FP16** at runtime (CPUID leaf 7, subleaf 0, EDX bit 23). Availability is CPU-model dependent, so callers should use the runtime check rather than infer support from the processor family. The operator probes this via `zendnnl_platform_info().get_avx512_f16_status()` and rejects FP16 calls early with `status_t::isa_unsupported` when the ISA is absent, mirroring the gate enforced by the matmul backend (`lowoha_matmul.cpp`).

#### Attention mask

The attention mask is an optional additive mask applied before the softmax. It supports two layouts:

| `mask_ndims` | Shape | Broadcasting |
|--------------|-------|-------------|
| `2` | `[S_q, S_kv]` | Broadcast across batch and heads |
| `4` | `[B, H, S_q, S_kv]` | Per-batch, per-head mask (dims of size 1 are broadcast) |

The last dimension (`S_kv`) must have stride 1 (contiguous). When `is_causal = true`, future positions are filled with `-inf` regardless of the mask.

#### Sliding window

Sliding-window attention (Gemma 3 / EmbeddingGemma SWA layers, vLLM's `sliding_window`) is off by default. Set `sliding_window = true` and `sliding_window_size = W` to restrict query position *i* to key positions

$$
i - (W - 1) \le j \le i + (W - 1)
$$

matching vLLM's `(W-1, W-1)` left/right convention for bidirectional encoder attention. Combining it with `is_causal = true` drops the right half of the band, leaving `i - (W-1) <= j <= i`.

The band is applied inside the kernel, so no `[S_q, S_kv]` mask tensor has to be built. The flash backend (floating-point and dynamic-INT8) skips whole KV tiles that fall outside the band and shrinks the remaining GEMM to the live `[band_lo, band_hi)` keys inside a visited tile, making the cost O(S·W) instead of O(S²). A window can still be combined with an additive `attn_mask` (e.g. a padding mask); the band is applied first, then the mask is added.

`sliding_window = true` with `sliding_window_size <= 0` is rejected with `status_t::failure`. The BMM backend does not support sliding window.

#### Packed variable-length batches

Setting `cu_seqlens_q` switches `sdpa_direct` to packed mode. Sequences of different lengths are stored back to back instead of being padded to a common length:

| Tensor | Packed shape |
|--------|--------------|
| Q, output | `[total_q, num_heads, head_dim]` |
| K, V | `[total_kv, kv_num_heads, head_dim]` |

Sequence `b` owns query/output rows `[cu_seqlens_q[b], cu_seqlens_q[b + 1])` and key/value rows `[cu_seqlens_k[b], cu_seqlens_k[b + 1])`, and attends only to its own keys. These offsets are the same prefix sums that vLLM passes as `query_start_loc` and vision encoders pass as `cu_seqlens`, so a caller can hand them over unchanged.

In packed mode the existing fields mean:

| Field | Meaning in packed mode |
|-------|------------------------|
| `batch` | Number of sequences; each offset array holds `batch + 1` entries |
| `seq_len` | Upper bound on any sequence's query length (`max_seqlen_q`) |
| `kv_seq_len` | Upper bound on any sequence's key length (`max_seqlen_k`); `0` = same as `seq_len` |
| `q/k/v/o_stride_s` | Token stride (row-to-row distance in the packed buffer) |
| `q/k/v/o_stride_h` | Head stride |
| `q/k/v/o_stride_d` | Same requirements as dense mode |
| `q/k/v/o_stride_b` | Ignored |

Because only token and head strides are used, Q, K and V can be strided views of one fused QKV projection output. Tile sizes and scratch follow the longest sequence actually present in the offsets, so a loose `seq_len` bound costs nothing.

Packed mode supports `f32`, `bf16` and `f16`, GQA/MQA, `is_causal`, sliding window and the dynamic-INT8 modes (V per-channel scales are computed over each sequence's own rows). It does not support `attn_mask`, and runs on the flash and reference backends only.

For the causal and window bands, each sequence's queries are aligned to the **end** of its keys: query row `r` sits at key position `r + (kv_len − q_len)`. With equal lengths that is the usual `j <= i`; for an LLM prefill chunk that follows a cached prefix (`kv_len > q_len`), every query sees the whole prefix plus the chunk up to itself. This matches FlashAttention's variable-length API and vLLM's CPU attention. Rows that end up with no visible key (a chunk longer than its keys) produce zeros. Every query tile is processed with one tile size, chosen from the longest sequence and the sequence count. More than four sequences and no window uses 512 rows; any sequence of 192 or more otherwise uses 64, including lengths where the dense kernel uses 256. That size is then fitted to the thread count the same way as in the dense kernel (see **Tiling heuristics**), counting each sequence's actual tiles. Packed tiles are handed out dynamically, which already evens out small imbalances, so a packed call takes a smaller size only if it cuts the estimated cost by at least 15%. A shorter sequence gets fewer tiles and a partial last one, and a sequence with no keys produces zeros.

Validation (enabled unless `ZENDNNL_DIAGNOSTICS_ENABLE=0`) checks that each offset array starts at `0`, never decreases, and keeps every sequence within `seq_len` / `kv_seq_len`.

### Return value

- `status_t::success` — attention computed and written to `output`
- `status_t::failure` — validation or kernel failure (null pointers, invalid dims/strides, unsupported dtype combination, non-zero dropout, non-contiguous mask last dim)
- `status_t::isa_unsupported` — FP16 request on a host without **AVX512-FP16** (see [ISA requirement for FP16](#isa-requirement-for-fp16))
- `status_t::unimplemented` — packed variable-length request with `attn_mask`, or on the BMM backend

## Execution Flow

`sdpa_direct` is a thin profiling/logging wrapper around the flash backend. The backend validates inputs, builds lightweight tensor/mask views, then dispatches on the runtime ISA and the Q sequence length:

```
sdpa_direct()
  │  Profiling / logging wrapper
  │
  ▼
flash_sdpa()
  │  1. Validate inputs (null checks, dimensions, strides, dtypes)
  │  2. Build lightweight tensor views from sdpa_params
  │  3. Build mask view (if mask provided)
  │
  ▼
sdpa_flash_cpu_run_internal()
  │  1. Reject FP16 without AVX512-FP16
  │  2. INT8 ISA gate: is_qk_quant || is_pv_quant requires
  │     AVX512-F, AVX512-BW, AVX512-VL, AVX512-VNNI (else isa_unsupported)
  │  3. Runtime SIMD dispatch:
  │       if (AVX-512 available) → SimdOps<avx512_tag>  (16-lane __m512)
  │       else                   → SimdOps<scalar_tag>   (1-lane scalar)
  │  4. if (is_qk_quant || is_pv_quant) → sdpa_flash_cpu_run_int8()
  │       same KV loop as below; does not enter the FP dispatch
  │
  ▼
flash_attention_kernel_sa_dispatch<SimdTag>()   (floating point only)
  │  Select tile sizes based on Q sequence length (seq_len):
  │    seq_len >= 768, no window → q_split=256, kv_split=512
  │    seq_len >= 192            → q_split=64,  kv_split=512
  │    seq_len <  192            → q_split=32,  kv_split=512
  │    batch > 4, no window      → q_split=512  (override)
  │  Shrink q_split (multiples of 8, >= 32) if that lowers the busiest
  │  thread's cost, ceil(tasks / threads) × (q_split + 12)
  │
  ▼
cpu_flash_attention_sa / INT8 kernel
  │  OpenMP parallel loop over batch × heads × q_tiles
  │  Query block starts at m. KV tile start is n; GEMM start is n_gemm.
  │
  │  For each (batch_i, head_j, q_tile at m):
  │    if sliding_window:
  │      win_left = W-1; win_right = 0 if causal else W-1
  │      num_keys = min(kvSize, m + qBlock + win_right)
  │      n_start  = tile-align max(0, m - win_left)
  │    else:
  │      n_start = 0
  │      num_keys = m + qBlock if causal, else kvSize
  │    ┌─ for n = n_start; n < num_keys; n += kv_split:
  │    │    if sliding_window:
  │    │      shrink to live keys [band_lo, band_hi) inside the tile
  │    │      skip the tile when that span is empty
  │    │    1. GEMM: Q_tile × K[n_gemm:]^T       (AOCL BLAS, or BF16 / INT8 CK)
  │    │    2. if window: fill keys outside the row band with -inf
  │    │       else if causal and the KV tile reaches past key m: fill each
  │    │         row's future keys with -inf
  │    │    3. Scale + additive mask fusion at column n_gemm
  │    │    4. Row-wise max + exp + sum           (SIMD fused reductions)
  │    │    5. Rescale the accumulator only after the first live tile
  │    │    6. GEMM: softmax_tile × V[n_gemm:]   (AOCL BLAS, or BF16 / INT8 CK)
  │    │       beta = 0 on the first live tile, else 1
  │    └─
  │    if no live KV tile: write zeros
  │    else: output = accumulator / sum          (SIMD scaled store)
```

Packed variable-length calls (`cu_seqlens_q` set) take a separate path with the same per-tile steps: `flash_sdpa_varlen()` validates the offsets and finds the longest query and key lengths, then `sdpa_flash_cpu_varlen_run_internal()` (or its dynamic-INT8 counterpart) builds a list of the query tiles that exist — each sequence's full tiles plus its partial last tile — and loops over `tiles × heads`. No iteration is empty however uneven the lengths are, and tiles never span two sequences.

## Flash Attention Algorithm

The kernel implements the online softmax flash attention algorithm, which avoids materializing the full S×S attention matrix:

1. **Tiling**: Q is split into tiles of `q_split_size` rows. K and V are split into tiles of `kv_split_size` rows. Only one Q×K tile is materialized at a time.

2. **Online Softmax**: For each Q tile, the kernel iterates over KV tiles and maintains running statistics (row-wise max and sum) to compute the softmax incrementally. When a new KV tile produces a larger max, the previously accumulated output is rescaled.

3. **Memory Efficiency**: Scratch memory per thread is `O(q_split × kv_split + q_split × head_dim)` instead of `O(S × S)` for the full attention matrix. Scratch buffers are thread-local and reused across calls. The dynamic-INT8 path is the exception: its packed K/V buffers are whole-tensor, `O(batch × kv_heads × kv_seq_len × head_dim)`, and therefore grow with sequence length (the variable-length path also keeps a whole-tensor quantized Q) — see **Scratch memory** below.

4. **Parallelization**: The outer loop over `batch × heads × q_tiles` work items is parallelized with `#pragma omp parallel for schedule(static)`.

## SIMD Dispatch

The kernel uses a tag-based template dispatch to select the SIMD implementation at runtime:

```cpp
if (zendnnl::common::zendnnl_platform_info().get_avx512f_status()) {
    run(simd::avx512_tag{});   // 16-lane AVX-512
} else {
    run(simd::scalar_tag{});   // 1-lane scalar fallback
}
```

The `SimdTag` template parameter propagates through all helper functions, so the compiler generates separate instantiations for each ISA. The AVX-512 methods use `__attribute__((target("avx512f,avx512bw,avx512vl,fma")))`, allowing the binary to be compiled without global `-mavx512f` flags.

### `SimdOps<Tag>` Specializations

| Tag | `VecF32` Type | Lanes | ISA Requirement |
|-----|---------------|-------|-----------------|
| `avx512_tag` | `__m512` | 16 | AVX-512F + BW + VL + FMA |
| `scalar_tag` | `struct { float v; }` | 1 | None (portable) |

### SIMD-Accelerated Operations

| Operation | Function | Description |
|-----------|----------|-------------|
| Scale + Mask | `scale_attn_mask_fusion` | Fused `out = a * scale + mask` (FMA) |
| Scale + Max | `mul_reduce_max_fusion` | Fused multiply and row-wise max |
| Exp + Sum | `exp_reduce_sum_fusion` | Fused `exp(x - max)` and reduction sum |
| Row Max | `row_max` | SIMD row-wise maximum |
| Row Scale | `scale_dst_row` | SIMD element-wise multiply |
| Output Write | `write_scaled_output_row` | SIMD scaled store (FP32 / BF16 / FP16 conversion) |
| Fast Exp | `vec_exp_u20` / `vec_fexp_u20` | ~20 ULP polynomial exp approximation |


## Usage Examples

### Example 1: Basic FP32 SDPA

```cpp
#include "lowoha_operators/sdpa/lowoha_sdpa.hpp"

int lowoha_sdpa_fp32_example() {
  using namespace zendnnl::lowoha::sdpa;

  int64_t B = 1, H = 12, S = 384, D = 64;

  // Allocate contiguous BHSD tensors
  std::vector<float> query(B * H * S * D, 0.1f);
  std::vector<float> key(B * H * S * D, 0.1f);
  std::vector<float> value(B * H * S * D, 0.1f);
  std::vector<float> output(B * H * S * D, 0.0f);

  // Configure parameters
  sdpa_params params;
  params.batch      = B;
  params.num_heads  = H;
  params.seq_len    = S;
  params.kv_seq_len = S;  // self-attention: Q and K/V have the same length
  params.head_dim   = D;

  // Contiguous BHSD strides
  params.q_stride_b = H * S * D;
  params.q_stride_h = S * D;
  params.q_stride_s = D;
  params.q_stride_d = 1;

  params.k_stride_b = H * S * D;
  params.k_stride_h = S * D;
  params.k_stride_s = D;
  params.k_stride_d = 1;

  params.v_stride_b = H * S * D;
  params.v_stride_h = S * D;
  params.v_stride_s = D;
  params.v_stride_d = 1;

  params.o_stride_b = H * S * D;
  params.o_stride_h = S * D;
  params.o_stride_s = D;
  params.o_stride_d = 1;

  params.qkv_dt = data_type_t::f32;
  params.out_dt = data_type_t::f32;
  params.scale  = 1.0 / std::sqrt(static_cast<double>(D));
  params.is_causal = false;
  params.dropout_p = 0.0;

  // Execute SDPA (no mask)
  status_t status = sdpa_direct(
    query.data(), key.data(), value.data(),
    nullptr,  // no attention mask
    output.data(),
    params
  );

  return (status == status_t::success) ? 0 : -1;
}
```

### Example 2: BF16 SDPA with Causal Masking

```cpp
int lowoha_sdpa_bf16_causal_example() {
  using namespace zendnnl::lowoha::sdpa;

  int64_t B = 4, H = 16, S = 1024, D = 64;

  // BF16 stored as uint16_t
  std::vector<uint16_t> query(B * H * S * D);
  std::vector<uint16_t> key(B * H * S * D);
  std::vector<uint16_t> value(B * H * S * D);
  std::vector<uint16_t> output(B * H * S * D, 0);

  sdpa_params params;
  params.batch      = B;
  params.num_heads  = H;
  params.seq_len    = S;
  params.kv_seq_len = S;  // self-attention
  params.head_dim   = D;

  // Contiguous BHSD strides
  params.q_stride_b = H * S * D;
  params.q_stride_h = S * D;
  params.q_stride_s = D;
  params.q_stride_d = 1;

  params.k_stride_b = H * S * D;
  params.k_stride_h = S * D;
  params.k_stride_s = D;
  params.k_stride_d = 1;

  params.v_stride_b = H * S * D;
  params.v_stride_h = S * D;
  params.v_stride_s = D;
  params.v_stride_d = 1;

  params.o_stride_b = H * S * D;
  params.o_stride_h = S * D;
  params.o_stride_s = D;
  params.o_stride_d = 1;

  params.qkv_dt   = data_type_t::bf16;
  params.out_dt   = data_type_t::bf16;
  params.scale    = 1.0 / std::sqrt(static_cast<double>(D));
  params.is_causal = true;
  params.dropout_p = 0.0;

  status_t status = sdpa_direct(
    query.data(), key.data(), value.data(),
    nullptr,  // causal masking is applied internally
    output.data(),
    params
  );

  return (status == status_t::success) ? 0 : -1;
}
```

### Example 3: FP16 SDPA with FP16 Attention Mask

The setup mirrors the BF16 example; only `qkv_dt`/`out_dt`/`mask_dt` change.
The call returns `status_t::isa_unsupported` if the host lacks **AVX512-FP16** — see
[ISA requirement for FP16](#isa-requirement-for-fp16).

```cpp
int lowoha_sdpa_fp16_example() {
  using namespace zendnnl::lowoha::sdpa;

  int64_t B = 2, H = 12, S = 512, D = 64;

  // FP16 stored as uint16_t (IEEE 754 half).
  std::vector<uint16_t> query(B * H * S * D);
  std::vector<uint16_t> key(B * H * S * D);
  std::vector<uint16_t> value(B * H * S * D);
  std::vector<uint16_t> output(B * H * S * D, 0);

  // FP16 mask, broadcast across batch and heads ([S_q, S_kv]).
  std::vector<uint16_t> mask(S * S, 0);

  sdpa_params params;
  params.batch      = B;
  params.num_heads  = H;
  params.seq_len    = S;
  params.kv_seq_len = S;
  params.head_dim   = D;

  // Contiguous BHSD strides
  params.q_stride_b = H * S * D;  params.q_stride_h = S * D;
  params.q_stride_s = D;          params.q_stride_d = 1;
  params.k_stride_b = H * S * D;  params.k_stride_h = S * D;
  params.k_stride_s = D;          params.k_stride_d = 1;
  params.v_stride_b = H * S * D;  params.v_stride_h = S * D;
  params.v_stride_s = D;          params.v_stride_d = 1;
  params.o_stride_b = H * S * D;  params.o_stride_h = S * D;
  params.o_stride_s = D;          params.o_stride_d = 1;

  params.qkv_dt    = data_type_t::f16;
  params.out_dt    = data_type_t::f16;   // must match qkv_dt
  params.mask_dt   = data_type_t::f16;   // f32 is also valid with FP16 Q/K/V
  params.scale     = 1.0 / std::sqrt(static_cast<double>(D));
  params.is_causal = false;
  params.dropout_p = 0.0;

  // 2-D mask metadata [S_q, S_kv]
  params.mask_ndims      = 2;
  params.mask_sizes[0]   = S;   params.mask_strides[0] = S;
  params.mask_sizes[1]   = S;   params.mask_strides[1] = 1;

  status_t status = sdpa_direct(
    query.data(), key.data(), value.data(),
    mask.data(),
    output.data(),
    params
  );

  // status == status_t::isa_unsupported if the runtime CPU lacks
  // AVX512-FP16.
  return (status == status_t::success) ? 0 : -1;
}
```

### Example 4: FP32 SDPA with 4-D Attention Mask

```cpp
int lowoha_sdpa_with_mask_example() {
  using namespace zendnnl::lowoha::sdpa;

  int64_t B = 2, H = 8, S = 512, D = 64;

  std::vector<float> query(B * H * S * D, 0.1f);
  std::vector<float> key(B * H * S * D, 0.1f);
  std::vector<float> value(B * H * S * D, 0.1f);
  std::vector<float> output(B * H * S * D, 0.0f);

  // 4-D attention mask [B, H, S_q, S_kv]
  std::vector<float> mask(B * H * S * S, 0.0f);

  sdpa_params params;
  params.batch      = B;
  params.num_heads  = H;
  params.seq_len    = S;
  params.kv_seq_len = S;  // self-attention
  params.head_dim   = D;

  // Q/K/V strides (contiguous BHSD)
  params.q_stride_b = H * S * D;  params.q_stride_h = S * D;
  params.q_stride_s = D;          params.q_stride_d = 1;
  params.k_stride_b = H * S * D;  params.k_stride_h = S * D;
  params.k_stride_s = D;          params.k_stride_d = 1;
  params.v_stride_b = H * S * D;  params.v_stride_h = S * D;
  params.v_stride_s = D;          params.v_stride_d = 1;
  params.o_stride_b = H * S * D;  params.o_stride_h = S * D;
  params.o_stride_s = D;          params.o_stride_d = 1;

  params.qkv_dt   = data_type_t::f32;
  params.out_dt   = data_type_t::f32;
  params.mask_dt  = data_type_t::f32;
  params.scale    = 1.0 / std::sqrt(static_cast<double>(D));
  params.is_causal = false;
  params.dropout_p = 0.0;

  // Mask metadata: 4-D [B, H, S_q, S_kv]
  params.mask_ndims = 4;
  params.mask_sizes[0]   = B;      params.mask_strides[0] = H * S * S;
  params.mask_sizes[1]   = H;      params.mask_strides[1] = S * S;
  params.mask_sizes[2]   = S;      params.mask_strides[2] = S;
  params.mask_sizes[3]   = S;      params.mask_strides[3] = 1;

  status_t status = sdpa_direct(
    query.data(), key.data(), value.data(),
    mask.data(),
    output.data(),
    params
  );

  return (status == status_t::success) ? 0 : -1;
}
```

### Example 5: SDPA with Broadcast 2-D Mask

```cpp
int lowoha_sdpa_broadcast_mask_example() {
  using namespace zendnnl::lowoha::sdpa;

  int64_t B = 8, H = 12, S = 384, D = 64;

  std::vector<float> query(B * H * S * D, 0.1f);
  std::vector<float> key(B * H * S * D, 0.1f);
  std::vector<float> value(B * H * S * D, 0.1f);
  std::vector<float> output(B * H * S * D, 0.0f);

  // 2-D mask [S_q, S_kv] — broadcast across all batches and heads
  std::vector<float> mask(S * S, 0.0f);

  sdpa_params params;
  params.batch      = B;
  params.num_heads  = H;
  params.seq_len    = S;
  params.kv_seq_len = S;  // self-attention
  params.head_dim   = D;

  // Contiguous BHSD strides (same pattern as above)
  params.q_stride_b = H * S * D;  params.q_stride_h = S * D;
  params.q_stride_s = D;          params.q_stride_d = 1;
  params.k_stride_b = H * S * D;  params.k_stride_h = S * D;
  params.k_stride_s = D;          params.k_stride_d = 1;
  params.v_stride_b = H * S * D;  params.v_stride_h = S * D;
  params.v_stride_s = D;          params.v_stride_d = 1;
  params.o_stride_b = H * S * D;  params.o_stride_h = S * D;
  params.o_stride_s = D;          params.o_stride_d = 1;

  params.qkv_dt   = data_type_t::f32;
  params.out_dt   = data_type_t::f32;
  params.mask_dt  = data_type_t::f32;
  params.scale    = 0.0;  // 0 = auto (1/sqrt(head_dim))
  params.is_causal = false;
  params.dropout_p = 0.0;

  // Mask metadata: 2-D [S_q, S_kv]
  params.mask_ndims = 2;
  params.mask_sizes[0]   = S;   params.mask_strides[0] = S;
  params.mask_sizes[1]   = S;   params.mask_strides[1] = 1;

  status_t status = sdpa_direct(
    query.data(), key.data(), value.data(),
    mask.data(),
    output.data(),
    params
  );

  return (status == status_t::success) ? 0 : -1;
}
```

### Example 6: Cross-Attention (Encoder-Decoder)

Cross-attention is used in encoder-decoder models (T5, MT5) where the decoder query attends to encoder key/value with a different sequence length.

```cpp
int lowoha_sdpa_cross_attention_example() {
  using namespace zendnnl::lowoha::sdpa;

  int64_t B = 2, H = 12, D = 64;
  int64_t S_q  = 1;     // decoder query length (e.g. current token)
  int64_t S_kv = 512;   // encoder key/value length

  std::vector<float> query(B * H * S_q * D, 0.1f);
  std::vector<float> key(B * H * S_kv * D, 0.1f);
  std::vector<float> value(B * H * S_kv * D, 0.1f);
  std::vector<float> output(B * H * S_q * D, 0.0f);

  // 4-D cross-attention mask [B, 1, S_q, S_kv]
  std::vector<float> mask(B * 1 * S_q * S_kv, 0.0f);

  sdpa_params params;
  params.batch      = B;
  params.num_heads  = H;
  params.seq_len    = S_q;    // query sequence length
  params.kv_seq_len = S_kv;   // key/value sequence length (different!)
  params.head_dim   = D;

  // Q strides [B, H, S_q, D]
  params.q_stride_b = H * S_q * D;   params.q_stride_h = S_q * D;
  params.q_stride_s = D;             params.q_stride_d = 1;

  // K strides [B, H, S_kv, D]
  params.k_stride_b = H * S_kv * D;  params.k_stride_h = S_kv * D;
  params.k_stride_s = D;             params.k_stride_d = 1;

  // V strides [B, H, S_kv, D]
  params.v_stride_b = H * S_kv * D;  params.v_stride_h = S_kv * D;
  params.v_stride_s = D;             params.v_stride_d = 1;

  // Output strides [B, H, S_q, D]
  params.o_stride_b = H * S_q * D;   params.o_stride_h = S_q * D;
  params.o_stride_s = D;             params.o_stride_d = 1;

  params.qkv_dt   = data_type_t::f32;
  params.out_dt   = data_type_t::f32;
  params.mask_dt  = data_type_t::f32;
  params.scale    = 1.0 / std::sqrt(static_cast<double>(D));
  params.is_causal = false;
  params.dropout_p = 0.0;

  // Mask metadata: 4-D [B, 1, S_q, S_kv] — broadcast across heads
  params.mask_ndims = 4;
  params.mask_sizes[0]   = B;      params.mask_strides[0] = S_q * S_kv;
  params.mask_sizes[1]   = 1;      params.mask_strides[1] = 0;
  params.mask_sizes[2]   = S_q;    params.mask_strides[2] = S_kv;
  params.mask_sizes[3]   = S_kv;   params.mask_strides[3] = 1;

  status_t status = sdpa_direct(
    query.data(), key.data(), value.data(),
    mask.data(),
    output.data(),
    params
  );

  return (status == status_t::success) ? 0 : -1;
}
```

### Example 7: Packed Variable-Length Batch

Three sequences of 200, 300 and 50 tokens with GQA (3 query heads sharing 1 K/V head) and a 512 window, read in place from one fused QKV projection output `[total, H + 2 * H_kv, D]`.

```cpp
int lowoha_sdpa_varlen_example() {
  using namespace zendnnl::lowoha::sdpa;
  using zendnnl::common::bfloat16_t;

  const int64_t H = 3, H_kv = 1, D = 256;
  const std::vector<int32_t> cu_seqlens = {0, 200, 500, 550};  // query_start_loc
  const int64_t total = cu_seqlens.back();
  const int64_t row = (H + 2 * H_kv) * D;  // fused QKV token stride

  std::vector<bfloat16_t> qkv(total * row, bfloat16_t(0.1f));
  std::vector<bfloat16_t> output(total * H * D);

  sdpa_params params;
  params.batch        = 3;     // number of sequences
  params.num_heads    = H;
  params.kv_num_heads = H_kv;
  params.seq_len      = 300;   // longest sequence (an upper bound is fine)
  params.head_dim     = D;

  // Token and head strides; stride_b is unused in packed mode.
  params.q_stride_s = row;     params.q_stride_h = D;   params.q_stride_d = 1;
  params.k_stride_s = row;     params.k_stride_h = D;   params.k_stride_d = 1;
  params.v_stride_s = row;     params.v_stride_h = D;   params.v_stride_d = 1;
  params.o_stride_s = H * D;   params.o_stride_h = D;   params.o_stride_d = 1;

  params.qkv_dt = data_type_t::bf16;
  params.out_dt = data_type_t::bf16;
  params.scale  = 1.0 / std::sqrt(static_cast<double>(D));
  params.sliding_window      = true;
  params.sliding_window_size = 512;

  params.cu_seqlens_q = cu_seqlens.data();  // cu_seqlens_k = nullptr: same offsets

  const bfloat16_t *q = qkv.data();
  const bfloat16_t *k = q + H * D;
  const bfloat16_t *v = q + (H + H_kv) * D;
  status_t status = sdpa_direct(q, k, v, /*attn_mask=*/nullptr,
                                output.data(), params);

  return (status == status_t::success) ? 0 : -1;
}
```

## Notes and best practices

1. **Tiling heuristics**: The flash kernel selects tile sizes from the Q sequence length (`seq_len`) to balance parallelism and cache efficiency; `kv_split_size` is clamped at runtime to `min(512, kv_seq_len)`.

   | Condition | `q_split_size` | `kv_split_size` | Rationale |
   |-----------|---------------|-----------------|-----------|
   | `seq_len >= 768`, no sliding window | 256 | 512 | Large tiles maximize GEMM efficiency |
   | `seq_len >= 192` | 64 | 512 | Moderate tiles for medium sequences; sliding-window calls of 768 or more also use 64, so each tile visits a narrow KV band |
   | `seq_len < 192` | 32 | 512 | Small tiles preserve parallelism for short sequences |
   | `batch > 4`, no sliding window (override) | 512 | 512 | Larger Q tiles when batch parallelism is sufficient |

   The table gives the preferred `q_split_size`; the kernel then fits it to the thread count. Each (batch, head, query tile) is one task, and the busiest thread runs `ceil(tasks / threads)` of them, so few heads (EmbeddingGemma has 3) can leave threads idle or give some threads one extra tile. The kernel tries the preferred size and every smaller multiple of 8 down to 32, costs each as `ceil(tasks / threads) × (q_split + 12)`, where the 12 rows stand for the fixed per-tile work (packing the K/V blocks, softmax setup; measured on Turin and Venice), and keeps the cheapest, preferring the larger size on a tie. It never picks a size larger than the preferred one, so shapes that already fill the threads are unchanged, and sliding-window tiles never grow past 64 rows, which keeps the KV band each tile visits narrow. For example, one 2048-token EmbeddingGemma sequence (3 heads) runs 24 full-attention tasks of 256 rows; on 16 threads the kernel switches to 128-row tiles (48 tasks, 3 per thread) and on 32 threads to 208-row tiles (30 tasks, at most one per thread). Its window layers run 96 tasks of 64 rows and are unchanged.

2. **Scratch memory**: Each calling thread retains grow-only scratch storage
   that is reused across calls. The dynamic-INT8 paths also retain their
   quantized operands, scale, FP32 tile, and BF16/u8 probability buffers, avoiding
   repeated allocation and value-initialization for stable or smaller shapes.
   Call `sdpa_flash_cpu_free_scratch()` on the owning thread to release all
   retained flash scratch storage eagerly. With the BF16 custom kernel (on
   unless `ZENDNNL_SDPA_BF16_CK=0`), each worker thread also keeps one packed
   32-column B block of the custom-kernel GEMM (`ceil(K/2) * 128` bytes, 32 KB
   for 512-key tiles) until it exits. The dynamic-INT8 path retains the
   packed K and V of every (batch, K/V head), about `kv_seq_len * head_dim`
   bytes each (K rounds `kv_seq_len` up to a multiple of 32 keys, so a short
   sequence still takes `32 * head_dim` bytes) plus their per-key and
   per-channel scales and the per-block V column maxima (`head_dim` floats
   per 32 keys), and the tiles of every worker, including their U8 Q tiles;
   it keeps no whole-tensor Q copy.
   On the variable-length path, with the INT8 custom kernel (on unless
   `ZENDNNL_SDPA_INT8_CK=0`), each worker thread keeps one packed INT8 B block
   (`ceil(K/4) * 128` bytes, 16 KB for 512-key tiles) and the U8 copy of its Q
   tile (rows * head_dim bytes, 128 KB for 512 x 256) until it exits.

   | Buffer | Size | Purpose |
   |--------|------|---------|
   | `qk_data` | `q_split × kv_split` | Q×K^T tile (FP32 accumulation) |
   | `qk_max_data` | `q_split` | Running row-wise max for online softmax |
   | `qk_sum_data` | `q_split` | Running row-wise sum for online softmax |
   | `dst_data` | `q_split × head_dim` | Running output accumulator (FP32) |
   | `qk_reduced_data` | `q_split × kv_split` | Reduced-precision softmax weights/tile feeding the softmax×V GEMM (BF16 / FP16 path) |

3. **Threading**: Set `params.num_threads` to control parallelism (`0` = auto: uses `OMP_NUM_THREADS` or the system default). Work is distributed across `batch × heads × query-tiles`, so larger batch/head counts expose more parallel work. The query tile size is fitted to the threads that will run the loop (see **Tiling heuristics**): `num_threads`, or the OpenMP default when it is 0, capped by the OpenMP thread limit, and a single thread when the call is made inside an active parallel region (the flash loops always run with one active level).

4. **Self- vs cross-attention**: For self-attention set `kv_seq_len = 0` (or `seq_len`); for cross-attention set `kv_seq_len` to the K/V length. K and V always share `S_kv`.

5. **Dropout**: Only `dropout_p = 0.0` is supported. Non-zero dropout returns `status_t::failure`.

6. **Head dimension contiguity**: `stride_d` must be `1` for Q, K, and V (required by the underlying GEMM).

7. **Mask contiguity**: The last mask dimension (`S_kv`) must have stride `1`.

8. **FP16 ISA gate**: FP16 requests on hosts without **AVX512-FP16** return `status_t::isa_unsupported`; check for this status and fall back or skip gracefully.
