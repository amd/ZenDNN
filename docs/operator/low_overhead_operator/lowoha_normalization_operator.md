
(Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.)

# LowOHA Normalization Operator

## Overview

The **LowOHA Normalization Operator** is a high-performance, low-overhead normalization operator designed for **latency-sensitive inference workloads**. It provides a single `normalization_direct` entry point that dispatches to seven normalization variants — LayerNorm, RMSNorm, FusedAddRMSNorm, FusedLayerNormAdd, FusedGatedLayerNorm, RMSNormAddRMSNorm, and BatchNorm — with minimal per-call overhead.

Unlike the standard operator factory pattern, LowOHA Normalization provides a **function-based interface** optimized for:
- Minimal execution overhead — no operator / context object lifecycle on the hot path
- FP32, BF16, and F16 data types for input, output, gamma, and beta (chosen independently)
- Seven normalization variants behind a single API
- Native AVX-512 and AVX-512-FP16 vectorized kernels for LayerNorm, RMSNorm, FusedAddRMSNorm, and FusedLayerNormAdd; AVX-512 kernels for FusedGatedLayerNorm and RMSNormAddRMSNorm
- Optional fused BF16 LayerNorm, GatedLayerNorm, RMSNorm, and FusedAddRMSNorm
  to symmetric per-token S8 output, avoiding an intermediate BF16 tensor
  before an INT8 matmul
- Build-time switch to force FP32 accumulation for numerical reproducibility
- Direct control over execution parameters (data types, threads, epsilon)


## Normalization Formulas

### LayerNorm

Normalizes each sample across the trailing dimensions; mean and variance are computed on-the-fly from the input.

$$
y_i = \gamma_i \cdot \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta_i
$$

Where $\mu = \frac{1}{N}\sum_i x_i$ and $\sigma^2 = \frac{1}{N}\sum_i (x_i - \mu)^2$.

**Use case:** Transformer encoder blocks (BERT, GPT pre-norm layers).

### RMSNorm

Root Mean Square normalization — LayerNorm without mean subtraction or shift parameter.

$$
y_i = \gamma_i \cdot \frac{x_i}{\sqrt{\frac{1}{N}\sum_j x_j^2 + \epsilon}}
$$

**Use case:** LLaMA, Mistral, and other modern LLM architectures.

### FusedAddRMSNorm

Fuses a residual addition with RMSNorm in a single kernel call; the residual buffer is updated **in-place**, then the result is normalized.

$$
\text{residual}_i \mathrel{+}= \text{input}_i
$$

$$
y_i = \gamma_i \cdot \frac{\text{residual}_i}{\sqrt{\frac{1}{N}\sum_j \text{residual}_j^2 + \epsilon}}
$$

**Use case:** Transformer decoder sub-layers (LLaMA, Mistral) where each block adds to a running residual stream and immediately normalizes.

### Normalization with Dynamic S8 Output

`LAYER_NORM`, `FUSED_GATED_LAYER_NORM`, `RMS_NORM`, and
`FUSED_ADD_RMS_NORM` can directly emit an S8 tensor plus one scale per
flattened row. The normalized value $y_{b,i}$ is quantized directly from
FP32; it is not rounded to BF16 first:

$$
s_b = \max_i |y_{b,i}| / 127,\qquad
q_{b,i} = \operatorname{nearbyint}(y_{b,i} / s_b)
$$

The scale is floored at `1e-10`. Non-finite values do not contribute to the
absmax and quantize to zero. For concatenating GatedLayerNorm, one scale covers
the complete `[act(gate), input, gated_norm]` row. This mode writes no
intermediate normalized tensor; the caller passes `q` and `s` directly to a
pre-quantized INT8 matmul with matmul `dynamic_quant=false`.

The result equals an FP32-output normalization followed by per-token dynamic
quantization, up to the order of the FP32 multiplications (RMSNorm reduces
$|x_i \gamma_i|$ in its statistics pass and applies $1/\mathrm{rms}$
afterwards, so the scale can differ in the last bits). It is not bit-identical
to a BF16-output normalization followed by dynamic quantization: skipping the
BF16 rounding moves the row scale by up to about 0.4% and individual S8 values
by a step.

### FusedLayerNormAdd

Applies LayerNorm and then adds a **read-only** residual to the result (norm-then-add). The residual is an addend in the output domain (element type `dst_dt`) applied right before the store; the residual buffer is **not** modified.

$$
y_i = \gamma_i \cdot \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta_i + \text{residual}_i
$$

Where $\mu$ and $\sigma^2$ are computed over the input $x$ exactly as in LayerNorm.

**Use case:** Transformer/MLP blocks shaped as `AddV2(LayerNorm(F(x)), x)` — a residual skip added to the LayerNorm output. Fuses the trailing residual add into the LayerNorm kernel, saving one elementwise read+write pass.

### FusedGatedLayerNorm

Multiplies the LayerNorm of the input by an activation of a second tensor, the gate, and can also write `act(gate)` and a copy of the input. Every buffer has its own row stride, so the three results can be the slices of one concatenated output.

$$
y_i = \mathrm{act}(g_i) \cdot \left(\gamma_i \cdot \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta_i\right), \qquad \mathrm{act} \in \{\mathrm{silu}, \mathrm{identity}\}
$$

Math is FP32; the AVX-512 kernel's silu uses a fast exp (relative error about 5e-5; `silu(-inf)` gives `-inf`). f16 buffers need only AVX-512 (F16C conversions), not AVX-512-FP16. The gate and its options are in `norm_params::gated`:

| Field | Meaning |
|-------|---------|
| `gate`, `gate_dt`, `gate_stride` | Gate rows `[batch, norm_size]` (`f32` / `bf16` / `f16`) and their row stride |
| `gate_silu` | `act` = silu (`true`) or identity (`false`) |
| `gate_out`, `gate_out_stride` | Optional copy of `act(gate)` (`dst_dt`; `nullptr` skips it) |
| `src_out`, `src_out_stride` | Optional copy of `x` (`dst_dt`; `nullptr` skips it) |

`norm_params::src_stride` and `dst_stride` are the row strides of the input and output. All strides are in elements, and 0 means `norm_size`. The output, `gate_out` and `src_out` must not overlap each other or the gate; the output may be the input itself (same pointer and stride), but must not partially overlap it.

**Use case:** The HSTU output block of DLRM v3 / generative-recommenders, `cat([silu(u), x, silu(u) * LayerNorm(x)])` before the output projection. `u` is read directly from the fused `uvqk` GEMM output (row stride `4 * D`), and the three slices of the `[L, 3D]` result are written in one pass (`gate_out` = column 0, `src_out` = column `D`, `output` = column `2D`, all with stride `3D`).

### RMSNormAddRMSNorm

Normalizes the input, adds the result into the residual buffer **in-place**, and normalizes the updated residual with a second scale, which is passed through `beta`. The intermediate never leaves a per-thread row buffer.

$$
\text{residual}_i \mathrel{+}= \gamma_i \cdot \frac{x_i}{\sqrt{\frac{1}{N}\sum_j x_j^2 + \epsilon}}
$$

$$
y_i = \beta_i \cdot \frac{\text{residual}_i}{\sqrt{\frac{1}{N}\sum_j \text{residual}_j^2 + \epsilon}}
$$

The intermediate is rounded to `dst_dt`, and both steps run on the FP32-accumulating AVX-512 kernel, so the result matches an `RMS_NORM` call followed by a `FUSED_ADD_RMS_NORM` call whenever those two calls also run on that kernel. That covers every call without `f16` data, and every call when the library is built with `-DZENDNNL_NATIVE_F32_ACCUM=ON`. On AVX-512-FP16 hosts, a standalone `f16` `RMS_NORM` uses the [F16 FMA Mode](#f16-fma-mode) kernel instead, so the two-call sequence can differ slightly from this type, which always accumulates in FP32.

**Use case:** Sandwich-norm decoder layers (Gemma 2/3/4), where a sub-layer output is normalized (post-norm), added to the residual stream, and normalized again for the next sub-layer (pre-norm). Saves the full read+write pass the intermediate costs between two separate calls.

### BatchNorm (Inference)

Normalizes per channel using **pre-computed** running statistics from training.

$$
y_{n,c,s} = \gamma_c \cdot \frac{x_{n,c,s} - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}} + \beta_c
$$

**Use case:** CNN inference (ResNet, VGG, MobileNet).


## Core API: `normalization_direct`

The primary interface for LowOHA Normalization is the `normalization_direct` function:

```cpp
status_t normalization_direct(
  const void *input,         // Input tensor (read-only)
  void       *output,        // Output tensor (same shape as input)
  const void *gamma,         // Scale parameters (may be nullptr)
  const void *beta,          // Shift parameters; second scale for RMSNormAddRMSNorm (may be nullptr)
  const void *running_mean,  // Pre-computed mean (BatchNorm only, may be nullptr)
  const void *running_var,   // Pre-computed variance (BatchNorm only, may be nullptr)
  void       *residual,      // Residual buffer (FusedAddRMSNorm / FusedLayerNormAdd / RMSNormAddRMSNorm, may be nullptr)
  norm_params &params        // Normalization parameters (non-const reference)
);
```

### Return Value

| Value                          | Description |
|--------------------------------|-------------|
| `status_t::success`            | Operation completed successfully |
| `status_t::failure`            | Validation or runtime error (check logs for details) |
| `status_t::isa_unsupported`    | F16 buffer was requested but host lacks AVX-512-FP16 (unless built with `-DZENDNNL_NATIVE_F32_ACCUM=ON`) |

### Dispatch Logic

- `LAYER_NORM` / `RMS_NORM` → AVX-512-FP16 (`__m512h`) when [F16 FMA Mode](#f16-fma-mode) eligibility holds, otherwise the FP32-accumulating AVX-512 kernel.
- `FUSED_ADD_RMS_NORM` → the FP32-accumulating AVX-512 kernel by default. When the library is built with `-DZENDNNL_FUSED_ADD_RMS_F16=ON`, it uses the AVX-512-FP16 (`__m512h`) kernel under a strict all-f16 gate (see [F16 FMA Mode](#f16-fma-mode)); otherwise it falls through to the FP32-accumulating AVX-512 kernel.
- `FUSED_LAYER_NORM_ADD` → same path as `LAYER_NORM`: AVX-512-FP16 (`__m512h`) when [F16 FMA Mode](#f16-fma-mode) eligibility holds, otherwise the FP32-accumulating AVX-512 kernel. The residual add is a store-time epilogue (residual dtype `dst_dt`), so the native FP16 path needs no build flag.
- `FUSED_GATED_LAYER_NORM` → the FP32-accumulating AVX-512 kernel, which shares the LayerNorm statistics pass; silu is the grouped-MatMul AVX-512 activation.
- `RMS_NORM_ADD_RMS_NORM` → the FP32-accumulating AVX-512 kernel (no AVX-512-FP16 fast path).
- `BATCH_NORM` → Reference (scalar) kernel.
- For non-F16 configurations, any path falls back to the reference kernel when AVX-512 is unavailable.
- F16 configurations (any actually-used buffer is `f16`) other than `FUSED_GATED_LAYER_NORM` require AVX-512-FP16 up-front; the API returns `status_t::isa_unsupported` and does **not** fall back to the reference kernel.


## Parameters Structure

### `norm_params`

The main configuration structure for LowOHA Normalization. The caller must set `norm_type`, `batch`, `norm_size`, and (for BatchNorm) `num_channels`. The kernel treats the input as a logically 2-D `[batch, norm_size]` matrix and normalizes each row independently.

```cpp
struct norm_params {
  // --- Normalization variant ---
  norm_type_t  norm_type;       // LAYER_NORM / RMS_NORM / FUSED_ADD_RMS_NORM / FUSED_LAYER_NORM_ADD / FUSED_GATED_LAYER_NORM / RMS_NORM_ADD_RMS_NORM / BATCH_NORM

  // --- Flattened dimensions (set by caller) ---
  uint64_t     batch;           // Product of all outer (non-normalized) dims
  uint64_t     norm_size;       // Product of all normalized (trailing) dims
  uint64_t     num_channels;    // Channel count C (BatchNorm only)

  // --- Normalization parameters ---
  float        epsilon;         // Numerical-stability constant (default 1e-5)
  bool         use_scale;       // Apply gamma
  bool         use_shift;       // Apply beta (ignored by RMSNorm / FusedAddRMSNorm / RMSNormAddRMSNorm)

  // --- Data types ---
  data_type_t  src_dt;          // Source dtype:      f32 / bf16 / f16
  data_type_t  dst_dt;          // Destination dtype: f32 / bf16 / f16
  data_type_t  gamma_dt;        // Gamma dtype:       f32 (default) / bf16 / f16
  data_type_t  beta_dt;         // Beta dtype:        f32 (default) / bf16 / f16

  // --- Optional direct S8 output ---
  norm_quantized_output_params quantized_output;
  // enabled=false by default
  // scale: caller-owned [batch] output buffer
  // scale_dt: f32 or bf16

  // --- Backend selection ---
  norm_algo_t  algorithm;       // Backend (default: none = auto)
  int32_t      num_threads;     // 0 = auto

  // --- FUSED_GATED_LAYER_NORM only (elements, 0 = norm_size) ---
  uint64_t     src_stride;      // Input row stride
  uint64_t     dst_stride;      // Output row stride
  gated_norm_params gated;      // Gate, activation and optional copies

  // --- Internal dispatch breadcrumb (callers should leave at default) ---
  data_type_t  accum_type;
};
```

### Normalization Type

```cpp
enum class norm_type_t : int {
  NONE                 = -1,  // Not specified
  LAYER_NORM           =  0,
  BATCH_NORM           =  1,
  RMS_NORM             =  2,
  FUSED_ADD_RMS_NORM   =  3,
  FUSED_LAYER_NORM_ADD =  4,
  FUSED_GATED_LAYER_NORM = 5,
  RMS_NORM_ADD_RMS_NORM = 6
};
```

### Dimension Flattening Rules

The caller flattens tensor dimensions before calling `normalization_direct`. The total element count must equal `batch × norm_size` (or `batch × num_channels × norm_size` for BatchNorm).

| Tensor Shape       | Norm Dims   | `batch`   | `norm_size`  | `num_channels` |
|--------------------|-------------|-----------|--------------|----------------|
| `[B, D]`           | last 1      | `B`       | `D`          | —              |
| `[B, S, D]`        | last 1      | `B * S`   | `D`          | —              |
| `[B, S, H, D]`     | last 2      | `B * S`   | `H * D`      | —              |
| `[N, C, H, W]`     | per-channel | `N`       | `H * W`      | `C`            |

### Supported Data Type Combinations

**Input / Output (`src_dt`, `dst_dt`):**

| Input | Output |
|-------|--------|
| FP32  | FP32   |
| BF16  | BF16   |
| BF16  | FP32   |
| FP32  | BF16   |
| F16   | F16    |
| F16   | FP32   |
| FP32  | F16    |

> **Note:** F16 cannot be cross-mixed with BF16 between `src_dt` and `dst_dt` (e.g. `F16 → BF16` is rejected at validation). BF16 and non-native-F16 paths perform compute in FP32 internally, with conversions at the load/store boundary. Native AVX-512-FP16 kernels accumulate in `__m512h`.

For fused dynamic-quant output, the supported storage contract is
`src_dt=bf16`, `dst_dt=s8`, with `gamma_dt` and the output scale dtype in
`{f32,bf16}`. This S8 destination is valid only when
`params.quantized_output.enabled=true`.

**Gamma / Beta (`gamma_dt`, `beta_dt`):** `f32` (default), `bf16`, or `f16`. Chosen independently of `src_dt` / `dst_dt`.

**BatchNorm running mean / variance:** FP32 only (cast to `const float *` internally).

### Parameter Requirements by Norm Type

| Parameter      | LayerNorm     | RMSNorm      | FusedAddRMSNorm     | FusedLayerNormAdd      | FusedGatedLayerNorm      | RMSNormAddRMSNorm         | BatchNorm        |
|----------------|---------------|--------------|---------------------|------------------------|--------------------------|---------------------------|------------------|
| `norm_type`    | `LAYER_NORM`  | `RMS_NORM`   | `FUSED_ADD_RMS_NORM`| `FUSED_LAYER_NORM_ADD` | `FUSED_GATED_LAYER_NORM` | `RMS_NORM_ADD_RMS_NORM`   | `BATCH_NORM`     |
| `batch`        | required      | required     | required            | required               | required                 | required                  | required (`N`)   |
| `norm_size`    | required      | required     | required            | required               | required                 | required                  | required (`H*W`) |
| `num_channels` | unused        | unused       | unused              | unused                 | unused                   | unused                    | required (`C`)   |
| `gamma`        | optional      | optional     | optional            | optional               | optional                 | optional (first scale)    | optional         |
| `beta`         | optional      | nullptr      | nullptr             | optional               | optional                 | second scale, required if `use_scale` | optional         |
| `running_mean` | nullptr       | nullptr      | nullptr             | nullptr                | nullptr                  | nullptr                   | required (FP32)  |
| `running_var`  | nullptr       | nullptr      | nullptr             | nullptr                | nullptr                  | nullptr                   | required (FP32)  |
| `residual`     | nullptr       | nullptr      | required (`src_dt`) | required (`dst_dt`)    | nullptr                  | required (`dst_dt`)       | nullptr          |
| `use_scale`    | true / false  | true / false | true / false        | true / false           | true / false             | true / false (both scales)| true / false     |
| `use_shift`    | true / false  | unused       | unused              | true / false           | true / false             | unused                    | true / false     |

For `LAYER_NORM`, `FUSED_GATED_LAYER_NORM`, `RMS_NORM`, and
`FUSED_ADD_RMS_NORM`, setting
`params.quantized_output.enabled=true` changes the normal output buffer to S8
and requires `params.quantized_output.scale` to point to at least `batch`
elements. The fixed scale layout is `[batch,1]`; quantization is symmetric and
has no zero-point.

### Backend Selection

```cpp
enum class norm_algo_t : int {
  none             = -1,  // Auto-select (default; routes to AVX-512 or reference)
  dynamic_dispatch =  0,  // Dynamic dispatch
  reference        =  1   // Reference (scalar) implementation
};
```

`normalization_direct()` resolves `params.algorithm` before dispatch:

- `none` is treated as `dynamic_dispatch`.
- `dynamic_dispatch` runs the auto-selecting path (best available AVX-512-FP16 / AVX-512 kernel, falling back to the scalar reference; BatchNorm always uses the reference).
- `reference` forces the scalar reference kernel directly, bypassing the AVX-512 dispatch.


## Buffer Requirements

### Gamma and Beta

- **Gamma (scale):** Shape `[norm_size]` for LayerNorm / RMSNorm / FusedAddRMSNorm / FusedLayerNormAdd / RMSNormAddRMSNorm, `[num_channels]` for BatchNorm. Supports `f32` (default), `bf16`, or `f16` — set `params.gamma_dt` to match the buffer's element type. Pass `nullptr` if `use_scale == false`.
- **Beta (shift):** Shape `[norm_size]` for LayerNorm / FusedLayerNormAdd, `[num_channels]` for BatchNorm. Unused by RMSNorm and FusedAddRMSNorm. Supports `f32` (default), `bf16`, or `f16` — set `params.beta_dt` accordingly. For LayerNorm / FusedLayerNormAdd / BatchNorm, pass `nullptr` if `use_shift == false`; for RMSNorm and FusedAddRMSNorm, pass `nullptr`.
- **Beta (second scale, RMSNormAddRMSNorm only):** RMSNormAddRMSNorm reads `beta` as the second norm's scale, shape `[norm_size]`, element type `params.beta_dt`. It follows `use_scale`, not `use_shift`: `beta` is **required** when `use_scale == true` (a null `beta` is rejected even with diagnostics disabled), and may be `nullptr` when `use_scale == false`. `use_shift` is ignored.

If `gamma_dt` / `beta_dt` is not explicitly set, it defaults to `data_type_t::f32`. When providing BF16/F16 gamma/beta buffers, you **must** set the corresponding dtype field — a mismatch between the field and the actual buffer leads to undefined behavior.

### Residual Buffer (FusedAddRMSNorm / FusedLayerNormAdd / RMSNormAddRMSNorm)

The `residual` parameter is used by three norm types, with different semantics:

**`FUSED_ADD_RMS_NORM`** (add-then-norm):
- **Required:** non-null when `norm_type == FUSED_ADD_RMS_NORM`.
- **Element type:** same as `params.src_dt` (f32 / bf16 / f16).
- **Access:** read-write, modified in-place.
- **After the call:** `residual[i] = old_residual[i] + input[i]`.

**`FUSED_LAYER_NORM_ADD`** (norm-then-add):
- **Required:** non-null when `norm_type == FUSED_LAYER_NORM_ADD`.
- **Element type:** same as `params.dst_dt` (the output domain; f32 / bf16 / f16).
- **Access:** read-only; **not** modified. Must not alias the `output` buffer.
- **Effect:** the residual is added to the LayerNorm result before the store — `y[i] = LayerNorm(x)[i] + residual[i]`.

**`RMS_NORM_ADD_RMS_NORM`** (norm-add-norm):
- **Required:** non-null when `norm_type == RMS_NORM_ADD_RMS_NORM`.
- **Element type:** same as `params.dst_dt` (the output domain; f32 / bf16 / f16).
- **Access:** read-write, modified in-place. Must not alias the `input` or `output` buffer. `output` itself may alias `input`, but only when `src_dt == dst_dt`: input rows are strided by the `src_dt` width and output rows by the `dst_dt` width, so with mixed widths one row's output would overlap another row's input. Both rules are checked even with diagnostics disabled.
- **After the call:** `residual[i] = old_residual[i] + RMSNorm(input, gamma)[i]`, and `y[i] = RMSNorm(residual, beta)[i]`.

For all other norm types, pass `nullptr`.

### BatchNorm Running Statistics

`running_mean` and `running_var` are required for `BATCH_NORM`, must be FP32, and have shape `[num_channels]`.

### Quantized Normalization Output

- `output`: S8, shape `[batch,norm_size]`.
- `params.quantized_output.scale`: writable, shape `[batch,1]`.
- `params.quantized_output.scale_dt`: `f32` or `bf16`.
- The scale buffer must be disjoint from input, output, affine parameters,
  gate/copy buffers, and residual.
- `input`, gate, and residual remain BF16. For FusedAddRMSNorm, residual is
  still updated in place.
- Quantized GatedLayerNorm uses one scale for all requested slices of a logical
  row, including the DLRM-v3 concatenated output.
- The S8 output must not alias the BF16 input or residual.


## F16 FMA Mode

Native AVX-512-FP16 acceleration is selected when **all** of the following hold:

- `norm_type` is `LAYER_NORM`, `RMS_NORM`, or `FUSED_LAYER_NORM_ADD` (BatchNorm and RMSNormAddRMSNorm are never F16-eligible; FusedAddRMSNorm is F16-eligible only when built with `-DZENDNNL_FUSED_ADD_RMS_F16=ON`, and then only under a strict `src_dt == dst_dt == gamma_dt == f16` gate). `FUSED_LAYER_NORM_ADD` follows the same F16 eligibility as `LAYER_NORM` with no build flag — its residual add (dtype `dst_dt`) is a pure store-time epilogue and does not affect accumulation precision.
- At least one of `src_dt` / `dst_dt` is `f16`.
- Actually-used `gamma_dt` / `beta_dt` is `f16` or `f32` (`bf16` forces the FP32 path).
- Host CPU exposes AVX-512-FP16.
- Build was **not** configured with `-DZENDNNL_NATIVE_F32_ACCUM=ON`.

When eligible, the inner loop runs in `__m512h` registers (32 lanes/register, ~2× throughput vs the FP32-accumulating AVX-512 path). Conversions to/from FP32 happen only at the load/store boundary.

### Dispatch Matrix (LayerNorm / RMSNorm)

| `(src_dt, dst_dt)` | `gamma_dt` | `beta_dt` (LayerNorm + `use_shift`) | Kernel chosen |
|---|---|---|---|
| `(f16, f16)` / `(f16, f32)` / `(f32, f16)` | `f16` or `f32` | `f16` or `f32` | **AVX-512-FP16** |
| as above, but `gamma_dt = bf16` or `beta_dt = bf16` | bf16 | bf16 | AVX-512 (FP32-accumulating) |
| `(f32, f32)` (no F16 anywhere) | any | any | AVX-512 (FP32-accumulating) |
| `(bf16, bf16)` / `(bf16, f32)` / `(f32, bf16)` | any | any | AVX-512 (FP32-accumulating) |
| `(f16, bf16)` / `(bf16, f16)` | any | any | **Rejected** — `status_t::failure` |

By default `FUSED_ADD_RMS_NORM` has no AVX-512-FP16 fast path and always runs on the FP32-accumulating AVX-512 kernel. The in-place residual add plus F16 sum-of-squares accumulation produced unacceptable precision loss, so the native FP16 fused-add kernel is compiled out by default.

> **Opt-in fast path:** Build with `-DZENDNNL_FUSED_ADD_RMS_F16=ON` to re-enable the native AVX-512-FP16 (F16-accumulating) fused-add kernel. It uses a strict `src_dt == dst_dt == gamma_dt == f16` gate (the residual buffer aliases `src` and is read-modify-written in place, so it must share the f16 storage layout); mixed-dtype fused-add still falls through to the FP32-accumulating AVX-512 kernel. Intended for A/B precision experiments only — expect reduced accuracy vs. the FP32 path.

`BATCH_NORM` always uses the reference kernel (no AVX-512 BatchNorm fast path).

### Build-Time Opt-Out

Pass `-DZENDNNL_NATIVE_F32_ACCUM=ON` to CMake to disable the native AVX-512-FP16 fast path for LayerNorm / RMSNorm. With this flag set:

- Those calls take the FP32-accumulating AVX-512 kernel instead (useful for A/B precision comparisons and reproducibility studies).
- F16 inputs are also **enabled on hosts without AVX-512-FP16**: the FP32 kernel converts F16 storage via F16C (`_mm512_cvtph_ps` / `_mm512_cvtps_ph`). Without the flag, F16 calls on such hosts return `status_t::isa_unsupported`.
- It has no effect on BatchNorm (always reference) or `bf16`-gamma/beta combos (already on the FP32 path).
- If the library was also built with `-DZENDNNL_FUSED_ADD_RMS_F16=ON`, this flag takes precedence: `ZENDNNL_NATIVE_F32_ACCUM=ON` disables the opt-in FusedAddRMSNorm F16 path too (both share the `can_use_f16_fma_kernel()` gate), so FusedAddRMSNorm stays on the FP32-accumulating kernel.

The same switch also covers the F16 path in the [LowOHA EmbeddingBag operator](lowoha_embedding_bag_operator.md).


## Usage Examples

### Example 1: LayerNorm (FP32)

```cpp
#include "lowoha_operators/normalization/lowoha_normalization.hpp"

int layer_norm_fp32_example() {
  using namespace zendnnl::lowoha::normalization;

  const uint64_t batch      = 4;
  const uint64_t hidden_dim = 768;

  std::vector<float> input(batch * hidden_dim);
  std::vector<float> gamma(hidden_dim, 1.0f);
  std::vector<float> beta(hidden_dim, 0.0f);
  std::vector<float> output(batch * hidden_dim, 0.0f);

  // Configure parameters
  norm_params params;
  params.batch      = batch;
  params.norm_size  = hidden_dim;
  params.norm_type  = norm_type_t::LAYER_NORM;
  params.src_dt     = data_type_t::f32;
  params.dst_dt     = data_type_t::f32;
  params.epsilon    = 1e-5f;
  params.use_scale  = true;
  params.use_shift  = true;

  // Execute
  status_t status = normalization_direct(
      input.data(), output.data(),
      gamma.data(), beta.data(),
      /*running_mean=*/nullptr, /*running_var=*/nullptr,
      /*residual=*/nullptr, params);

  return (status == status_t::success) ? 0 : -1;
}
```

### Example 2: RMSNorm (FP32) on a 2D Tensor

```cpp
#include "lowoha_operators/normalization/lowoha_normalization.hpp"

int rms_norm_fp32_example() {
  using namespace zendnnl::lowoha::normalization;

  const uint64_t batch      = 4;
  const uint64_t hidden_dim = 4096;

  std::vector<float> input(batch * hidden_dim);
  std::vector<float> gamma(hidden_dim, 1.0f);
  std::vector<float> output(batch * hidden_dim, 0.0f);

  norm_params params;
  params.batch      = batch;
  params.norm_size  = hidden_dim;
  params.norm_type  = norm_type_t::RMS_NORM;
  params.src_dt     = data_type_t::f32;
  params.dst_dt     = data_type_t::f32;
  params.epsilon    = 1e-6f;
  params.use_scale  = true;

  status_t status = normalization_direct(
      input.data(), output.data(),
      gamma.data(), /*beta=*/nullptr,
      /*running_mean=*/nullptr, /*running_var=*/nullptr,
      /*residual=*/nullptr, params);

  return (status == status_t::success) ? 0 : -1;
}
```

### Example 3: RMSNorm on a 3D Transformer Tensor

For a 3D tensor `[batch, seq_len, hidden_dim]` normalized over the last dim, flatten the outer dims into `params.batch`:

```cpp
#include "lowoha_operators/normalization/lowoha_normalization.hpp"

int rms_norm_3d_example() {
  using namespace zendnnl::lowoha::normalization;

  const uint64_t batch      = 2;
  const uint64_t seq_len    = 512;
  const uint64_t hidden_dim = 4096;

  std::vector<float> input(batch * seq_len * hidden_dim);
  std::vector<float> gamma(hidden_dim, 1.0f);
  std::vector<float> output(batch * seq_len * hidden_dim, 0.0f);

  norm_params params;
  params.batch      = batch * seq_len;   // flatten outer dims
  params.norm_size  = hidden_dim;        // normalize over hidden_dim
  params.norm_type  = norm_type_t::RMS_NORM;
  params.src_dt     = data_type_t::f32;
  params.dst_dt     = data_type_t::f32;
  params.epsilon    = 1e-6f;
  params.use_scale  = true;

  status_t status = normalization_direct(
      input.data(), output.data(),
      gamma.data(), nullptr,
      nullptr, nullptr, nullptr, params);

  return (status == status_t::success) ? 0 : -1;
}
```

### Example 4: FusedAddRMSNorm (Transformer Decoder Block)

```cpp
#include "lowoha_operators/normalization/lowoha_normalization.hpp"

int fused_add_rms_norm_example() {
  using namespace zendnnl::lowoha::normalization;

  const uint64_t batch      = 2;
  const uint64_t seq_len    = 512;
  const uint64_t hidden_dim = 4096;
  const uint64_t total      = batch * seq_len * hidden_dim;

  std::vector<float> sublayer_output(total);   // attention / FFN output
  std::vector<float> residual(total);          // running residual stream (in-place)
  std::vector<float> gamma(hidden_dim, 1.0f);
  std::vector<float> hidden_states(total, 0.0f);

  norm_params params;
  params.batch      = batch * seq_len;
  params.norm_size  = hidden_dim;
  params.norm_type  = norm_type_t::FUSED_ADD_RMS_NORM;
  params.src_dt     = data_type_t::f32;
  params.dst_dt     = data_type_t::f32;
  params.epsilon    = 1e-6f;
  params.use_scale  = true;

  status_t status = normalization_direct(
      sublayer_output.data(), hidden_states.data(),
      gamma.data(), /*beta=*/nullptr,
      /*running_mean=*/nullptr, /*running_var=*/nullptr,
      residual.data(), params);

  // After the call:
  //   residual[i]      == old_residual[i] + sublayer_output[i]
  //   hidden_states[i] == gamma[i] * residual[i] / rms
  return (status == status_t::success) ? 0 : -1;
}
```

### Example 5: RMSNorm with BF16 Storage and BF16 Gamma

```cpp
#include "lowoha_operators/normalization/lowoha_normalization.hpp"

int rms_norm_bf16_example() {
  using namespace zendnnl::lowoha::normalization;

  const uint64_t batch      = 2;
  const uint64_t seq_len    = 512;
  const uint64_t hidden_dim = 4096;
  const uint64_t total      = batch * seq_len * hidden_dim;

  // BF16 buffers stored as int16_t (or uint16_t)
  std::vector<int16_t> input(total);
  std::vector<int16_t> gamma(hidden_dim);
  std::vector<int16_t> output(total, 0);

  norm_params params;
  params.batch      = batch * seq_len;
  params.norm_size  = hidden_dim;
  params.norm_type  = norm_type_t::RMS_NORM;
  params.src_dt     = data_type_t::bf16;
  params.dst_dt     = data_type_t::bf16;
  params.gamma_dt   = data_type_t::bf16;   // gamma buffer is BF16
  params.epsilon    = 1e-6f;
  params.use_scale  = true;

  status_t status = normalization_direct(
      input.data(), output.data(),
      gamma.data(), /*beta=*/nullptr,
      /*running_mean=*/nullptr, /*running_var=*/nullptr,
      /*residual=*/nullptr, params);

  return (status == status_t::success) ? 0 : -1;
}
```

### Example 6: F16 LayerNorm (Native AVX-512-FP16)

```cpp
#include "lowoha_operators/normalization/lowoha_normalization.hpp"

int layer_norm_f16_example() {
  using namespace zendnnl::lowoha::normalization;

  const uint64_t batch      = 4;
  const uint64_t hidden_dim = 768;
  const uint64_t total      = batch * hidden_dim;

  // F16 buffers stored as uint16_t (IEEE 754 half-precision bit patterns)
  std::vector<uint16_t> input(total);
  std::vector<uint16_t> gamma(hidden_dim);
  std::vector<uint16_t> beta(hidden_dim);
  std::vector<uint16_t> output(total, 0);

  norm_params params;
  params.batch      = batch;
  params.norm_size  = hidden_dim;
  params.norm_type  = norm_type_t::LAYER_NORM;
  params.src_dt     = data_type_t::f16;
  params.dst_dt     = data_type_t::f16;
  params.gamma_dt   = data_type_t::f16;
  params.beta_dt    = data_type_t::f16;
  params.epsilon    = 1e-5f;
  params.use_scale  = true;
  params.use_shift  = true;

  status_t status = normalization_direct(
      input.data(), output.data(),
      gamma.data(), beta.data(),
      nullptr, nullptr, nullptr, params);

  if (status == status_t::isa_unsupported) {
    // Host lacks AVX-512-FP16 -- skip or fall back to FP32
    return 0;
  }
  return (status == status_t::success) ? 0 : -1;
}
```

### Example 7: BatchNorm Inference (NCHW)

```cpp
#include "lowoha_operators/normalization/lowoha_normalization.hpp"

int batch_norm_inference_example() {
  using namespace zendnnl::lowoha::normalization;

  const uint64_t N = 2, C = 64, H = 56, W = 56;

  std::vector<float> input(N * C * H * W);
  std::vector<float> gamma(C, 1.0f);
  std::vector<float> beta(C, 0.0f);
  std::vector<float> running_mean(C, 0.0f);
  std::vector<float> running_var(C, 1.0f);
  std::vector<float> output(N * C * H * W, 0.0f);

  norm_params params;
  params.batch        = N;
  params.num_channels = C;
  params.norm_size    = H * W;
  params.norm_type    = norm_type_t::BATCH_NORM;
  params.src_dt       = data_type_t::f32;
  params.dst_dt       = data_type_t::f32;
  params.epsilon      = 1e-5f;
  params.use_scale    = true;
  params.use_shift    = true;

  status_t status = normalization_direct(
      input.data(), output.data(),
      gamma.data(), beta.data(),
      running_mean.data(), running_var.data(),
      /*residual=*/nullptr, params);

  return (status == status_t::success) ? 0 : -1;
}
```


## Performance Considerations

- **Algorithm Selection:** Leave `params.algorithm = norm_algo_t::none` for auto-selection (routes to the best available AVX-512 / AVX-512-FP16 kernel; falls back to reference on non-AVX-512 hosts for non-F16 paths). Set `params.algorithm = norm_algo_t::reference` to force the scalar reference kernel (portability / debugging / bit-exact validation).
- **Data-Type Selection:**

  | Dtype Combo        | Best For                                   | Notes                                                    |
  |--------------------|--------------------------------------------|----------------------------------------------------------|
  | `(f32, f32)`       | Numerical precision, reproducibility       | Reference path on non-AVX-512 hosts                      |
  | `(bf16, bf16)`     | Training-compatible inference              | FP32 internal accumulation                               |
  | `(f16, f16)`       | Lowest memory bandwidth                    | Requires AVX-512-FP16; ~2× kernel throughput             |
  | Mixed F32 ↔ F16    | F16 storage, downstream F32 compute        | One-sided F16 still triggers AVX-512-FP16 path           |

- **Threading:** `params.num_threads` controls intra-op parallelism (`0` = auto, honors `OMP_NUM_THREADS`). The kernel parallelizes across rows of the flattened `[batch, norm_size]` matrix — taller batches scale better than wider rows.
- **Variant-to-Architecture Mapping:**

  | Variant            | Where it shows up                                                       |
  |--------------------|-------------------------------------------------------------------------|
  | LayerNorm          | BERT, GPT pre-norm blocks                                               |
  | RMSNorm            | LLaMA, Mistral, Qwen, modern LLMs                                       |
  | FusedAddRMSNorm    | LLM decoder blocks with residual streams (fuses add + norm in one pass) |
  | FusedLayerNormAdd  | Blocks shaped `AddV2(LayerNorm(F(x)), x)` (fuses norm + trailing residual add) |
  | RMSNormAddRMSNorm  | Sandwich-norm decoder layers (Gemma 2/3/4): post-norm, residual add, pre-norm in one pass |
  | BatchNorm          | CNN inference (ResNet, VGG, MobileNet)                                  |

- **Diagnostics Toggle:** Input validation runs by default. On verified production hot paths, set `ZENDNNL_DIAGNOSTICS_ENABLE=0` to reduce the gate to a single predicted-taken branch. The always-on checks listed under [Validation](#validation) are still performed.


## Integration Workflow

1. **Flatten** the tensor: derive `batch`, `norm_size`, and (for BatchNorm) `num_channels` from the real tensor shape (see [Dimension Flattening Rules](#dimension-flattening-rules)).
2. **Populate** `norm_params` with the norm type, dimensions, dtypes, and epsilon. Match `gamma_dt` / `beta_dt` to the buffers you provide.
3. **Call** `normalization_direct`, passing `nullptr` for arguments not used by the chosen variant (see [Parameter Requirements by Norm Type](#parameter-requirements-by-norm-type)).
4. **Check** `status_t`. Treat `status_t::isa_unsupported` separately from `failure` so F16 paths can fall back gracefully on hosts without AVX-512-FP16.

```cpp
using namespace zendnnl::lowoha::normalization;

norm_params p;
p.norm_type = norm_type_t::RMS_NORM;          // 1. choose variant
p.batch     = batch * seq_len;                // 2. flatten outer dims
p.norm_size = hidden_dim;
p.src_dt    = data_type_t::f32;
p.dst_dt    = data_type_t::f32;
p.epsilon   = 1e-6f;
p.use_scale = true;

status_t s = normalization_direct(            // 3. invoke
    input, output, gamma, /*beta=*/nullptr,
    /*running_mean=*/nullptr, /*running_var=*/nullptr,
    /*residual=*/nullptr, p);

if (s == status_t::isa_unsupported) { /* fall back, e.g. promote to F32 */ }
else if (s != status_t::success)    { /* handle error */ }
```


## Validation

The operator performs the following validations:

**Always-on (production hot path):**

1. F16 / BF16 cross-mixing between `src_dt` and `dst_dt` (rejected).
2. `FUSED_ADD_RMS_NORM` with a null `residual` buffer (rejected).
3. `FUSED_LAYER_NORM_ADD` with a null `residual` buffer (rejected).
4. `FUSED_LAYER_NORM_ADD` with `residual` aliasing the `output` buffer (rejected).
5. `RMS_NORM_ADD_RMS_NORM` with a null `residual` buffer, or with `use_scale == true` and a null `gamma` or `beta` (rejected).
6. `RMS_NORM_ADD_RMS_NORM` with `residual` aliasing the `input` or `output` buffer (rejected).
7. `RMS_NORM_ADD_RMS_NORM` with `output` aliasing `input` and `src_dt != dst_dt` (rejected).
8. F16 buffer requested on a host without AVX-512-FP16 (returns `status_t::isa_unsupported`, unless the request runs on the scalar reference kernel — `params.algorithm == norm_algo_t::reference`, or `BATCH_NORM`, which has no native kernel — since it converts F16 in software and runs on any host; also skipped when the library was built with `-DZENDNNL_NATIVE_F32_ACCUM=ON`).

**Additional checks when `ZENDNNL_DIAGNOSTICS_ENABLE=1` (default):**

9. Null `input` or `output` pointer.
10. `norm_type == NONE` (not specified).
11. Unsupported `src_dt` / `dst_dt` (not one of `f32`, `bf16`, `f16`).
12. `batch == 0` or `norm_size == 0`.
13. Unsupported `gamma_dt` (when `use_scale == true`) or `beta_dt` (when `use_shift == true`, or `use_scale == true` for RMSNormAddRMSNorm).
14. `use_scale == true` but `gamma == nullptr`.
15. `use_shift == true` but `beta == nullptr` (LayerNorm / BatchNorm / FusedLayerNormAdd only; RMSNorm, FusedAddRMSNorm and RMSNormAddRMSNorm skip this check).
16. BatchNorm missing `running_mean` or `running_var`.
17. `epsilon <= 0`.

## Diagnostics and Profiling

- **Input validation** runs by default; toggle with `ZENDNNL_DIAGNOSTICS_ENABLE` (defaults to `1`). Set to `0` to skip optional validation on production hot paths — the always-on checks (F16/BF16 cross-mixing, FusedAddRMSNorm with null residual, FusedLayerNormAdd with null or output-aliasing residual, RMSNormAddRMSNorm with null residual or scales, an aliasing residual, or a mixed-width in-place call) remain in place.
- **Profiling** is controlled by `ZENDNNL_ENABLE_PROFILER=1` and `ZENDNNL_PROFILE_LOG_LEVEL=4`. When active, `normalization_direct` logs execution time and operator parameters.
- **F16-FMA build-time toggle:** Build with `-DZENDNNL_NATIVE_F32_ACCUM=ON` to disable the native AVX-512-FP16 fast path for LayerNorm / RMSNorm on AVX-512-FP16-capable hosts; those dispatches take the FP32-accumulating AVX-512 kernel instead. The flag also enables F16 inputs on hosts without AVX-512-FP16 (storage handled via F16C convert in the FP32 kernel). It has no effect on BatchNorm or `bf16`-gamma/beta combos. See the [F16 FMA Mode](#f16-fma-mode) section for details.
- **FusedAddRMSNorm F16 opt-in:** FusedAddRMSNorm has no native AVX-512-FP16 path by default. Build with `-DZENDNNL_FUSED_ADD_RMS_F16=ON` to enable it under a strict `src_dt == dst_dt == gamma_dt == f16` gate (A/B precision experiments only). `-DZENDNNL_NATIVE_F32_ACCUM=ON` overrides it and keeps FusedAddRMSNorm on the FP32-accumulating kernel.
