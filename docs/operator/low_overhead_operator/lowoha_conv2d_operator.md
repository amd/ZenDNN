
(Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.)

# LOWOHA Conv2D Operator

## Overview

The **LOWOHA Conv2D Operator** is a high-performance, low-overhead 2D convolution operator designed for **latency-sensitive inference workloads**. It provides a direct API to ZenDNN's native direct convolution and to backend libraries (OneDNN), with built-in weight caching and fused post-operations, in FP32, BF16 and INT8 (u8 or s8 activations over s8 filters, as PyTorch's PT2E static quantization produces them).

Unlike the standard Conv2D operator which uses the operator factory pattern, LOWOHA Conv2D provides a **function-based interface** optimized for:
- Minimal execution overhead
- Repeated weight reuse
- Backend-native post-operation fusion
- Direct control over execution parameters
- Support for depthwise and grouped convolutions


# General Conv2D Operation

Let:

- *Input* ∈ ℝ<sup>N×H×W×C</sup>: Input Tensor (NHWC format)
- *Filter* ∈ ℝ<sup>KH×KW×C_in×C_out</sup>: Filter/Weight Tensor
- *Bias* ∈ ℝ<sup>C_out</sup>: Optional Bias vector
- *Output* ∈ ℝ<sup>N×H_out×W_out×C_out</sup>: Output Tensor
- *stride*: Stride values (stride_h, stride_w)
- *pad*: Padding values (pad_top, pad_bottom, pad_left, pad_right)
- *dilation*: Dilation values (dilation_h, dilation_w)
- *Post_ops(x)*: Optional activation or binary post operations (Example: ReLU, ReLU6, Binary_add, etc.)

The computation can be expressed as:

$$
\text{Output}[n, h, w, c] = \text{PostOps}\left(\sum_{kh, kw, c_{in}} \text{Input}[n, h \cdot s_h + kh \cdot d_h - p_t, w \cdot s_w + kw \cdot d_w - p_l, c_{in}] \cdot \text{Filter}[kh, kw, c_{in}, c] + \text{Bias}[c]\right)
$$

Where:
- *s_h*, *s_w* are stride height and width
- *d_h*, *d_w* are dilation height and width
- *p_t*, *p_l* are padding top and left


## Core API: `conv_direct`

The primary interface for LOWOHA Conv2D is the `conv_direct` function:

```cpp
status_t conv_direct(
  const void *input,           // Input tensor [N, H, W, C] (NHWC format)
  const void *filter,          // Filter tensor [KH, KW, C_in, C_out]
  const void *bias,            // Optional bias vector [C_out] (can be nullptr)
  void *output,                // Output tensor [N, H_out, W_out, C_out]
  const bool is_weights_const, // Whether filters are constant (enables caching)
  conv_params &params          // LOWOHA parameters (dims, strides, padding, dtypes, post-ops)
);
```


## Parameters Structure

### `conv_params`

The main configuration structure for LOWOHA Conv2D:

```cpp
struct conv_params {
  // Strides [stride_h, stride_w]
  uint32_t stride_h;                      // Stride along height dimension
  uint32_t stride_w;                      // Stride along width dimension

  // Padding [top, left, bottom, right]
  uint32_t pad_top;                       // Padding at top (height)
  uint32_t pad_left;                      // Padding at left (width)
  uint32_t pad_bottom;                    // Padding at bottom (height)
  uint32_t pad_right;                     // Padding at right (width)

  // Dilations [dilation_h, dilation_w]
  uint32_t dilation_h;                    // Dilation along height dimension (default: 1)
  uint32_t dilation_w;                    // Dilation along width dimension (default: 1)

  depthwise_params depthwise;             // Depthwise convolution parameters

  char data_format[8];                    // Data format string (currently "NHWC" only)

  conv_dims_t dims;                       // Convolution dimensions
  conv_algo_t algo;                       // Convolution algorithm (none: ZENDNNL_CONV_ALGO)
  conv_data_types dtypes;                 // Data types for tensors
  std::vector<conv_postop> postop_;       // Post-operations

  conv_weight_layout_t weight_layout;     // The filter's layout (default: hwio)
  conv_quantization_params_t quant;       // INT8 quantization (u8 or s8 input)
  int32_t num_threads;                    // Threads of the call (0: OpenMP's max threads)
  int32_t weight_cache_type;              // The call's weight cache mode, 0, 1 or 2
                                          // (default: 2), capped by ZENDNNL_CONV_WEIGHT_CACHE
  size_t wei_buffer_capacity_bytes;       // Bytes writable at the filter for a rewrite in
                                          // place (default: 0, the filter's own bytes)
};
```


### `conv_dims_t`

Structure for convolution tensor dimensions:

```cpp
struct conv_dims_t {
  uint64_t batch;                // Batch size (N)
  uint64_t in_height;            // Input height (H)
  uint64_t in_width;             // Input width (W)
  uint64_t in_channels;          // Input channels (C_in)

  uint64_t filter_height;        // Filter height (KH)
  uint64_t filter_width;         // Filter width (KW)
  uint64_t out_channels;         // Output channels (C_out)

  uint64_t out_height;           // Output height
  uint64_t out_width;            // Output width
};
```

**Output Spatial Dimensions:**

The output spatial dimensions are computed as:

$$
H_{out} = \left\lfloor \frac{H + p_{top} + p_{bottom} - d_h \cdot (KH - 1) - 1}{s_h} \right\rfloor + 1
$$

$$
W_{out} = \left\lfloor \frac{W + p_{left} + p_{right} - d_w \cdot (KW - 1) - 1}{s_w} \right\rfloor + 1
$$


### `conv_data_types`

Specifies the data types for each tensor:

```cpp
struct conv_data_types {
  data_type_t input;     // Input data type
  data_type_t filter;    // Filter data type
  data_type_t bias;      // Bias data type
  data_type_t output;    // Output data type
};
```

**Supported Combinations:**

| Input Type | Filter Type | Bias Type | Output Type | Notes |
|------------|-------------|-----------|-------------|-------|
| FP32 | FP32 | FP32 | FP32 | Standard floating-point |
| BF16 | BF16 | FP32/BF16 | FP32/BF16 | Mixed-precision BFloat16 |
| U8/S8 | S8 | FP32/BF16 | U8/S8/FP32/BF16 | INT8; takes `conv_params::quant` (see INT8 Quantization) |
| FP32 | S8 | FP32/BF16 | U8/S8/FP32/BF16 | INT8 over the input quantized to `quant.src_dt` (U8 or S8) first |


### `conv_postop`

Defines a single post-operation:

```cpp
struct conv_postop {
  post_op_type_t po_type;      // Type of post-operation
  void *buff;                  // Buffer for binary ops (nullptr for activations)
  data_type_t dtype;           // Data type of the buffer
  std::vector<int64_t> dims;   // Dimensions of the buffer
  float alpha;                 // Alpha parameter
  float beta;                  // Beta parameter
  float scale;                 // Scale of a binary or sum operand (default 1)
  int32_t zero_point;          // Zero point of a binary or sum operand (default 0)
};
```

A binary operand enters as `(v - zero_point) * scale`, and so does the output before the call
for a `sum` post-op: a u8 or s8 residual is dequantized with its own quantization, and a float one,
at the defaults, enters as it is.

**Supported Post-Op Types:**

| Post-Op Type | Description | Requires Buffer |
|--------------|-------------|-----------------|
| `post_op_type_t::relu` | Rectified Linear Unit | No |
| `post_op_type_t::clip` | Clip values (use for ReLU6: alpha=0, beta=6) | No |
| `post_op_type_t::gelu_erf` | GELU (erf variant) | No |
| `post_op_type_t::gelu_tanh` | GELU (tanh variant) | No |
| `post_op_type_t::swish` | SiLU / Swish | No |
| `post_op_type_t::sigmoid` | Sigmoid | No |
| `post_op_type_t::tanh` | Hyperbolic Tangent | No |
| `post_op_type_t::leaky_relu` | Leaky ReLU (slope alpha) | No |
| `post_op_type_t::elu` | ELU (alpha) | No |
| `post_op_type_t::hardswish` | x · max(0, min(1, alpha · x + beta)); alpha 0 (or NaN) is PyTorch's, alpha 1/6 and beta 1/2 | No |
| `post_op_type_t::hardsigmoid` | max(0, min(1, alpha · x + beta)), of the same default | No |
| `post_op_type_t::binary_add` | Element-wise Add | Yes |
| `post_op_type_t::binary_mul` | Element-wise Multiply | Yes |
| `post_op_type_t::sum` | Adds the output as it was before the call | No (reads the output) |

Other post-op types are refused (`status_t::failure`); a post-op of type `none` is dropped.

**Binary Post-Op Dimensions:**

A binary operand (`binary_add` and `binary_mul`) covers the whole output: `dims` is empty or
`{N, H_out, W_out, C_out}` (any shape of that many elements), NHWC like the output. Broadcast shapes
are refused. An operand of no `dtype` takes the output's type.


### `depthwise_params`

Parameters for depthwise and grouped convolutions:

```cpp
struct depthwise_params {
  uint32_t groups;               // Number of groups for grouped convolution (1 = standard conv)
  bool is_depthwise;             // True if depthwise convolution (groups == in_channels)
  uint32_t depth_multiplier;     // Depth multiplier for depthwise (output_channels / in_channels)
};
```

**Convolution Types:**

| Type | Groups | is_depthwise | Description |
|------|--------|--------------|-------------|
| Standard | 1 | false | Regular convolution |
| Grouped | > 1 | false | Input/output channels split into groups |
| Depthwise | in_channels | true | Separate filter per input channel |

**Depthwise Convolution:**
- Used in MobileNet architectures
- Dramatically reduces parameters: `KH × KW × C_in × multiplier` vs `KH × KW × C_in × C_out`
- Often combined with pointwise (1×1) convolution


## INT8 Quantization

Over a u8 or s8 input and an s8 filter, `conv_direct` computes PyTorch's quantized convolution:

```cpp
struct conv_quant_t {
  const void *buff;            // The values, or nullptr when absent
  data_type_t dt;              // f32 or bf16 scales, s32 (or u8 / s8) zero points
  std::vector<int64_t> dims;   // {} or {1}: per tensor; {C_out}: per output channel
};

struct conv_quantization_params_t {
  conv_quant_t src_scale;      // Input scale, per tensor (required)
  conv_quant_t wei_scale;      // Filter scale, per tensor or per output channel
  conv_quant_t dst_scale;      // Output scale (required for a u8 or s8 output)
  conv_quant_t src_zp;         // Input zero point, per tensor (0 when absent)
  conv_quant_t wei_zp;         // Filter zero point: absent or zero
  conv_quant_t dst_zp;         // Output zero point (0 when absent)
  data_type_t src_dt;          // u8 or s8: the type an f32 input is quantized to; none otherwise
};
```

Each output element is y = src_scale · wei_scale[c] · Σ (x − src_zp) · w, plus the bias in f32,
then the post-ops; a u8 or s8 output is requantized as
saturate(round_half_even(y · (1 / dst_scale)) + dst_zp), the order and rounding of
`quantize_per_tensor`; a NaN saturates to the type's largest value unless a post-op maps it first
(relu and hardsigmoid take it to zero; hardswish keeps it, as x · 0). INT8 grouped and depthwise
convolutions run on the reference. The sum Σ (x − src_zp) · w is exact: a call whose reduction
(kernel height × width × input channels per group) could take it past 64 bits, at its input zero
point, is refused.

An f32 input with `src_dt` u8 or s8 is quantized first, as `quantize_per_tensor` of `src_scale` and
`src_zp` over the type's whole range: x = saturate(round_half_even(x_f32 · (1 / src_scale)) +
src_zp), with 1 / src_scale rounded to f32; the convolution then runs over that input. The native
direct convolution quantizes it as it copies its input for a staged plan (the 3-channel stem of a
CNN), so the quantized input is never written whole; the other algorithms, and unstaged native
plans, quantize it into a buffer first.

## Filter Layouts

`conv_params::weight_layout` names the filter's layout:

| Layout | Filter | Note |
|--------|--------|------|
| `hwio` | [KH, KW, C_in, C_out] | The default (TensorFlow's layout) |
| `oihw` | [C_out, C_in, KH, KW] | PyTorch's contiguous weight |
| `ohwi` | [C_out, KH, KW, C_in] | PyTorch's channels-last weight |
| `native` | A buffer `conv_native_prepack` wrote | `native_direct` only |

A grouped filter of G groups is [G, KH, KW, C_in / G, C_out / G] in `hwio`, [C_out, C_in / G, KH,
KW] in `oihw` (PyTorch's weight) and [C_out, KH, KW, C_in / G] in `ohwi`; output channel c belongs
to group c / (C_out / G). A depthwise filter is [KH, KW, C_in, multiplier] in `hwio` and
[C_out, KH, KW] in `oihw` and `ohwi`, output channel c reading input channel c / multiplier.


## Usage Examples

### Example 1: Basic FP32 Conv2D with ReLU

```cpp
int lowoha_conv2d_relu_fp32_example() {
  using namespace zendnnl::lowoha::conv;
  
  // Convolution dimensions
  int batch = 4;
  int in_h = 56, in_w = 56, in_c = 64;
  int filter_h = 3, filter_w = 3, out_c = 128;
  
  // Calculate output dimensions (stride=1, pad=1)
  int out_h = in_h;  // SAME padding
  int out_w = in_w;
  
  // Allocate tensors
  std::vector<float> input(batch * in_h * in_w * in_c, 1.0f);
  std::vector<float> filter(filter_h * filter_w * in_c * out_c, 0.5f);
  std::vector<float> bias(out_c, 0.1f);
  std::vector<float> output(batch * out_h * out_w * out_c, 0.0f);
  
  // Configure conv_params
  conv_params params;
  
  // Set dimensions
  params.dims.batch = batch;
  params.dims.in_height = in_h;
  params.dims.in_width = in_w;
  params.dims.in_channels = in_c;
  params.dims.filter_height = filter_h;
  params.dims.filter_width = filter_w;
  params.dims.out_channels = out_c;
  params.dims.out_height = out_h;
  params.dims.out_width = out_w;
  
  // Set stride and padding
  params.stride_h = 1;
  params.stride_w = 1;
  params.pad_top = 1;
  params.pad_bottom = 1;
  params.pad_left = 1;
  params.pad_right = 1;
  
  // Set data types
  params.dtypes.input = data_type_t::f32;
  params.dtypes.filter = data_type_t::f32;
  params.dtypes.bias = data_type_t::f32;
  params.dtypes.output = data_type_t::f32;
  
  // Add ReLU post-op
  conv_postop relu_op;
  relu_op.po_type = post_op_type_t::relu;
  relu_op.buff = nullptr;
  relu_op.dtype = data_type_t::none;
  params.postop_.push_back(relu_op);
  
  // Execute Conv2D
  status_t status = conv_direct(
    input.data(),
    filter.data(),
    bias.data(),
    output.data(),
    true,  // is_weights_const (enables caching)
    params
  );
  
  return (status == status_t::success) ? 0 : -1;
}
```


### Example 2: BF16 Conv2D with Multiple Post-Ops

```cpp
int lowoha_conv2d_bf16_fused_ops_example() {
  using namespace zendnnl::lowoha::conv;
  
  // Convolution dimensions
  int batch = 8;
  int in_h = 28, in_w = 28, in_c = 128;
  int filter_h = 3, filter_w = 3, out_c = 256;
  int out_h = 28, out_w = 28;
  
  // Allocate BF16 tensors (stored as uint16_t)
  std::vector<uint16_t> input_bf16(batch * in_h * in_w * in_c);
  std::vector<uint16_t> filter_bf16(filter_h * filter_w * in_c * out_c);
  std::vector<float> bias(out_c, 0.0f);
  std::vector<uint16_t> output_bf16(batch * out_h * out_w * out_c);
  
  // Binary add tensor (for residual connection)
  std::vector<uint16_t> add_tensor(batch * out_h * out_w * out_c);
  
  // Configure conv_params
  conv_params params;
  
  // Set dimensions
  params.dims.batch = batch;
  params.dims.in_height = in_h;
  params.dims.in_width = in_w;
  params.dims.in_channels = in_c;
  params.dims.filter_height = filter_h;
  params.dims.filter_width = filter_w;
  params.dims.out_channels = out_c;
  params.dims.out_height = out_h;
  params.dims.out_width = out_w;
  
  // Set stride and padding
  params.stride_h = 1;
  params.stride_w = 1;
  params.pad_top = 1;
  params.pad_bottom = 1;
  params.pad_left = 1;
  params.pad_right = 1;
  
  // Set data types
  params.dtypes.input = data_type_t::bf16;
  params.dtypes.filter = data_type_t::bf16;
  params.dtypes.bias = data_type_t::f32;
  params.dtypes.output = data_type_t::bf16;
  
  // Post-op 1: Binary Add (residual connection)
  conv_postop add_op;
  add_op.po_type = post_op_type_t::binary_add;
  add_op.buff = add_tensor.data();
  add_op.dtype = data_type_t::bf16;
  add_op.dims = {batch, out_h, out_w, out_c};
  params.postop_.push_back(add_op);
  
  // Post-op 2: ReLU
  conv_postop relu_op;
  relu_op.po_type = post_op_type_t::relu;
  relu_op.buff = nullptr;
  relu_op.dtype = data_type_t::none;
  params.postop_.push_back(relu_op);
  
  // Execute Conv2D
  status_t status = conv_direct(
    input_bf16.data(),
    filter_bf16.data(),
    bias.data(),
    output_bf16.data(),
    true,  // is_weights_const (enables caching)
    params
  );
  
  return (status == status_t::success) ? 0 : -1;
}
```


### Example 3: Depthwise Conv2D (MobileNet Pattern)

```cpp
int lowoha_depthwise_conv2d_example() {
  using namespace zendnnl::lowoha::conv;
  
  // Depthwise convolution dimensions
  int batch = 4;
  int in_h = 112, in_w = 112, in_c = 32;
  int filter_h = 3, filter_w = 3;
  int depth_multiplier = 1;
  int out_c = in_c * depth_multiplier;  // 32
  int out_h = 112, out_w = 112;
  
  // Allocate tensors
  std::vector<float> input(batch * in_h * in_w * in_c, 1.0f);
  std::vector<float> filter(filter_h * filter_w * in_c * depth_multiplier, 0.5f);
  std::vector<float> bias(out_c, 0.0f);
  std::vector<float> output(batch * out_h * out_w * out_c, 0.0f);
  
  // Configure conv_params
  conv_params params;
  
  // Set dimensions
  params.dims.batch = batch;
  params.dims.in_height = in_h;
  params.dims.in_width = in_w;
  params.dims.in_channels = in_c;
  params.dims.filter_height = filter_h;
  params.dims.filter_width = filter_w;
  params.dims.out_channels = out_c;
  params.dims.out_height = out_h;
  params.dims.out_width = out_w;
  
  // Set stride and padding
  params.stride_h = 1;
  params.stride_w = 1;
  params.pad_top = 1;
  params.pad_bottom = 1;
  params.pad_left = 1;
  params.pad_right = 1;
  
  // Configure depthwise convolution
  params.depthwise.groups = in_c;
  params.depthwise.is_depthwise = true;
  params.depthwise.depth_multiplier = depth_multiplier;
  
  // Set data types
  params.dtypes.input = data_type_t::f32;
  params.dtypes.filter = data_type_t::f32;
  params.dtypes.bias = data_type_t::f32;
  params.dtypes.output = data_type_t::f32;
  
  // Add ReLU6 post-op (common in MobileNet): a clip to [0, 6]
  conv_postop relu6_op;
  relu6_op.po_type = post_op_type_t::clip;
  relu6_op.alpha = 0.0f;
  relu6_op.beta = 6.0f;
  params.postop_.push_back(relu6_op);
  
  // Execute Depthwise Conv2D
  status_t status = conv_direct(
    input.data(),
    filter.data(),
    bias.data(),
    output.data(),
    true,  // is_weights_const (enables caching)
    params
  );
  
  return (status == status_t::success) ? 0 : -1;
}
```


### Example 4: Strided Conv2D for Downsampling

```cpp
int lowoha_strided_conv2d_example() {
  using namespace zendnnl::lowoha::conv;
  
  // Strided convolution for 2x downsampling
  int batch = 4;
  int in_h = 56, in_w = 56, in_c = 64;
  int filter_h = 3, filter_w = 3, out_c = 128;
  
  // Output dimensions with stride=2
  int out_h = (in_h + 2 - filter_h) / 2 + 1;  // 28
  int out_w = (in_w + 2 - filter_w) / 2 + 1;  // 28
  
  // Allocate tensors
  std::vector<float> input(batch * in_h * in_w * in_c, 1.0f);
  std::vector<float> filter(filter_h * filter_w * in_c * out_c, 0.5f);
  std::vector<float> bias(out_c, 0.0f);
  std::vector<float> output(batch * out_h * out_w * out_c, 0.0f);
  
  // Configure conv_params
  conv_params params;
  
  // Set dimensions
  params.dims.batch = batch;
  params.dims.in_height = in_h;
  params.dims.in_width = in_w;
  params.dims.in_channels = in_c;
  params.dims.filter_height = filter_h;
  params.dims.filter_width = filter_w;
  params.dims.out_channels = out_c;
  params.dims.out_height = out_h;
  params.dims.out_width = out_w;
  
  // Set stride=2 for downsampling
  params.stride_h = 2;
  params.stride_w = 2;
  params.pad_top = 1;
  params.pad_bottom = 1;
  params.pad_left = 1;
  params.pad_right = 1;
  
  // Set data types
  params.dtypes.input = data_type_t::f32;
  params.dtypes.filter = data_type_t::f32;
  params.dtypes.bias = data_type_t::f32;
  params.dtypes.output = data_type_t::f32;
  
  // Add ReLU post-op
  conv_postop relu_op;
  relu_op.po_type = post_op_type_t::relu;
  relu_op.buff = nullptr;
  relu_op.dtype = data_type_t::none;
  params.postop_.push_back(relu_op);
  
  // Execute Strided Conv2D
  status_t status = conv_direct(
    input.data(),
    filter.data(),
    bias.data(),
    output.data(),
    true,  // is_weights_const (enables caching)
    params
  );
  
  return (status == status_t::success) ? 0 : -1;
}
```


### Example 5: Dilated Conv2D (Atrous Convolution)

```cpp
int lowoha_dilated_conv2d_example() {
  using namespace zendnnl::lowoha::conv;
  
  // Dilated convolution (used in DeepLab, WaveNet)
  int batch = 2;
  int in_h = 64, in_w = 64, in_c = 128;
  int filter_h = 3, filter_w = 3, out_c = 128;
  
  // With dilation=2, effective kernel size is 5x5
  int dilation = 2;
  int effective_filter_h = (filter_h - 1) * dilation + 1;  // 5
  int effective_filter_w = (filter_w - 1) * dilation + 1;  // 5
  
  // Calculate output dimensions
  int out_h = (in_h + 4 - effective_filter_h) + 1;  // 64 (with pad=2)
  int out_w = (in_w + 4 - effective_filter_w) + 1;  // 64
  
  // Allocate tensors
  std::vector<float> input(batch * in_h * in_w * in_c, 1.0f);
  std::vector<float> filter(filter_h * filter_w * in_c * out_c, 0.5f);
  std::vector<float> bias(out_c, 0.0f);
  std::vector<float> output(batch * out_h * out_w * out_c, 0.0f);
  
  // Configure conv_params
  conv_params params;
  
  // Set dimensions
  params.dims.batch = batch;
  params.dims.in_height = in_h;
  params.dims.in_width = in_w;
  params.dims.in_channels = in_c;
  params.dims.filter_height = filter_h;
  params.dims.filter_width = filter_w;
  params.dims.out_channels = out_c;
  params.dims.out_height = out_h;
  params.dims.out_width = out_w;
  
  // Set stride and padding
  params.stride_h = 1;
  params.stride_w = 1;
  params.pad_top = 2;
  params.pad_bottom = 2;
  params.pad_left = 2;
  params.pad_right = 2;
  
  // Set dilation
  params.dilation_h = dilation;
  params.dilation_w = dilation;
  
  // Set data types
  params.dtypes.input = data_type_t::f32;
  params.dtypes.filter = data_type_t::f32;
  params.dtypes.bias = data_type_t::f32;
  params.dtypes.output = data_type_t::f32;
  
  // Add ReLU post-op
  conv_postop relu_op;
  relu_op.po_type = post_op_type_t::relu;
  relu_op.buff = nullptr;
  relu_op.dtype = data_type_t::none;
  params.postop_.push_back(relu_op);
  
  // Execute Dilated Conv2D
  status_t status = conv_direct(
    input.data(),
    filter.data(),
    bias.data(),
    output.data(),
    true,  // is_weights_const (enables caching)
    params
  );
  
  return (status == status_t::success) ? 0 : -1;
}
```


## Weight Caching and Reordering

One of the key features of LOWOHA Conv2D is **automatic filter reordering and caching**.

### How It Works

1. **First Execution**: 
   - Filters are reordered to the optimal format for the selected backend
   - Reordered filters are stored in an LRU cache
   - Cache key is generated from filter pointer, dimensions, data type, and backend

2. **Subsequent Executions**:
   - Cache is queried using the same key
   - If cache hit: reordered filters are retrieved (fast path)
   - If cache miss: filters are reordered and cached

3. **Cache Eviction**:
   - When cache is full, least recently used filters are evicted
   - Evicted filters are freed to make room for new entries

### Requirements

- Set `is_weights_const = true` to enable caching
- Filter pointer must remain stable across invocations
- Cache provides significant speedup for repeated inference


## Native Direct Convolution

`conv_algo_t::native_direct` (algo 10) runs ZenDNN's own direct convolution of NHWC tensors: BF16
(f32 accumulation, a bf16 or f32 output) and INT8 (int32 accumulation, a u8, s8, f32 or bf16
output), on CPUs with AVX512-BF16 and AVX512-VNNI respectively, `groups = 1`, any stride, padding
and dilation. A call it does not take (other types, grouped and depthwise convolutions, an
unsupported post-op) runs on the reference; the API log gives the reason. A call over a
natively packed filter (`weight_layout = native`) that it does not take has no other algorithm and
returns `status_t::unimplemented`.

- **Filter.** Packed per block of 32 output channels: one segment of [K / v][32][v] per filter
  position (v = 2 for bf16, 4 for s8), or per filter row when few input channels fold the row into
  K (a 3-channel stem); an s8 segment ends in its 32 int32 column sums. A filter is packed for
  the call, packed once and cached out of place, or packed once in its own buffer (in place),
  by the call's weight cache mode: the lower of `ZENDNNL_CONV_WEIGHT_CACHE` (default 2) and
  `params.weight_cache_type` (default 2), and 0 for a filter that is not constant
  (`is_weights_const = false`) or under the global kill switch (`ZENDNNL_CACHE_OFF=1`, JSON
  `global_cache_off`):
  - **0** packs the filter for every call.
  - **1** caches the pack out of place, by the filter's address, layout, data types and dims (up
    to 1024 filters or 2 GiB of packs, then the cache starts over). The cache finds a pack again
    while 8 words of 8 bytes, sampled evenly over the filter, hash as they did when it was
    packed: a filter whose other bytes change at the same address keeps its old pack, so after
    changing a constant filter in place call `clear_conv_native_weight_caches()`, or pass
    `is_weights_const = false` for a filter that changes. A call running during the clear keeps
    the pack it took.
  - **2** rewrites the filter's own buffer to the packed layout, an *image*, when the buffer
    holds it: `params.wei_buffer_capacity_bytes` at least `conv_native_packed_bytes(params)` (the
    raw filter at its start), at a 64-byte aligned address, for a raw filter of at least 64 bytes
    (the image's header) that does not start with the image's magic bytes (a call reading the
    buffer while it is rewritten would take those for a written image's); else as 1. Since a
    packed filter is larger than its raw one (the header, padded channels, the column sums), a
    call with the default capacity (0, the filter's own bytes) never rewrites. The image holds
    the packed filter `conv_native_prepack` writes, its header marked as written in place with a
    digest of its header's other fields and of its first and last lines. From
    that call on, every call that reads the buffer as the same
    filter reads the image, at every mode and whatever capacity it states; the oneDNN and
    reference algorithms (a call the native convolution declines, or another `algo`) read the
    raw filter rebuilt out of it: for a constant filter at mode 1 or 2, rebuilt once and kept
    at its address until `clear_conv_onednn_weight_caches()`, which frees it once the calls
    reading it are done (oneDNN keeps its reorder of it by that address), else for that call; up
    to 1024 rebuilt filters (or 2 GiB) are kept, and the calls past them rebuild their own (one
    warning line). The buffer must be writable and read by the
    library only: pass `weight_cache_type = 1` for a read-only buffer (a read-only mmap of a
    checkpoint) or one the framework also reads, saves or shares. The capacity a call states is
    its own memory, as with matmul's in-place mode: one that overlaps another filter's buffer, or
    a filter that starts inside another call's capacity, is undefined. The first rewrite of a process
    logs one warning line. A process records up to 16384 images; the filters past them are
    packed out of place, with one warning line.
  - **The image's buffer.** Raw weights copied back over it (the same or new ones) are packed
    again at the next call, unless they start with the magic's bytes: those read as the image,
    damaged, and fail their calls (below). The raw filter rebuilt from the image before, for
    the other algorithms, stays allocated with oneDNN's reorder of it until
    `clear_conv_onednn_weight_caches()`: a framework that reloads such a buffer often calls the
    clear after its reloads. A call whose image no longer holds its digest (its first or last
    line changed, or its header's dims or origin changed, the dims to others of the same packed
    size), whose header
    names its filter but whose origin and digest are
    neither a prepacked filter's (both 0) nor an image's, or, where a rewrite wrote an image,
    whose bytes start with the magic but whose header names no packed filter of the call
    (another filter's, or its own header changed), fails, on every algorithm and whatever
    capacity it states; a change between the two lines it checks is not found, as with the
    out-of-place cache's samples. A call that states a smaller buffer than the image reads past
    its raw bytes only when the image's record shows it there (its sampled words in those bytes
    hold, the header's first among them); an image of other dims there, or one whose words in
    those bytes changed, fails the call. The record shows the image's words, not the buffer's
    size: as with matmul's in-place mode, a rewritten buffer is the library's, and a call on
    its address reused for fewer bytes that copy the image's first bytes (a clone of the raw
    filter's view of the buffer, say) is undefined. Where no rewrite wrote an image, a header of the call's
    filter in its raw bytes (the fields that name the filter) fails such a call too: that of a
    prepacked filter, or of an image copied there, which the call cannot read past its raw
    bytes; stating the buffer's capacity reads it. A raw filter of under 64 bytes holds no
    header: its bytes are raw. The image's header records the raw layout it was packed from: a
    call, or a `conv_native_prepack`, that describes the buffer in another raw layout fails,
    as a call of other dims does (the two layouts read the raw bytes as other weights), unless
    the two put the filter's elements in the same order (OIHW and OHWI of a 1×1 filter), while
    a call of the native layout reads the image whatever layout it came from. A grouped or
    depthwise call, or one of no packed layout, on a buffer where a rewrite wrote an image
    fails: no such call reads a packed filter. Elsewhere, bytes
    that start with the magic without a header of the call's filter are a raw filter's, which
    may start with the magic's bytes. A raw filter that starts inside an image, or runs into
    one, whose sampled words its bytes still hold, fails its call. A call's buffer is its own:
    a record of an image over its raw filter whose sampled words the filter does not hold
    (written over, or the memory reused) is forgotten, and a call that rewrites the buffer also
    forgets a record seen only in the capacity past the raw filter.
    `clear_conv_native_weight_caches()` leaves images, which serve their calls as before. Calls on one buffer at once rewrite it
    once. A rewrite waits for the calls already reading the raw filter's bytes (to pack them, to
    look them up in the out-of-place cache, or on another algorithm), and the calls that start
    reading them after it wait for it; before its image is visible, it drops the caches'
    copies of every filter whose bytes the image overlaps. `conv_native_prepack` of a raw filter
    that a call rewrites in place meanwhile packs the raw bytes before the rewrite, or copies the
    image after it.
  - A filter `conv_native_prepack` packed, passed in a raw layout with its capacity stated, is
    read as the packed filter it is; with no capacity stated, its calls fail (above). A natively packed filter (`weight_layout = native`) is
    checked as such a call checks it: an image by its digest, a prepacked filter by its header.

  Each calling thread also keeps, for its next calls, the largest staged input
  (N × staged rows × staged columns × padded channels × the element size) and quantized f32 input
  (one byte per input element) it has used; one past 256 MiB is freed by the thread's next call
  that needs less. The clear has every thread release them at its next call, and a thread's exit
  frees them. The oneDNN convolution's runs also keep one scratchpad per calling thread, as large
  as the largest a run on it took: `clear_conv_onednn_weight_caches()` frees the calling
  thread's, and another thread's is freed when that thread ends. Grouped and depthwise filters
  are not packed. A caller can pack a filter ahead of
  time and pass the pack with `weight_layout = native`:

  ```cpp
  size_t conv_native_packed_bytes(const conv_params &params);
  status_t conv_native_prepack(const void *filter, void *dst, const conv_params &params);
  std::string conv_native_plan_line(const conv_params &params);  // the plan, without running
  void clear_conv_native_weight_caches();                        // drops the cached packs
  void clear_conv_onednn_weight_caches();  // drops oneDNN's reordered filters and primitives
  ```
- **Threads and processes.** Calls from several threads at once share the caches under mutexes;
  each call runs on its own team (`num_threads`, else the calling thread's OpenMP setting). The
  caches and the plan state are never destroyed, so a call from an exit handler, or from a thread
  still running at exit, finds them. A process forked while another thread is inside a
  convolution may inherit a held mutex: fork only while no convolution runs, as for OpenMP
  itself.
- **Kernels.** Tiles of up to 12 output pixels by 32 output channels, or of up to 6 by 64, two
  blocks (the heuristic's tile over two blocks or more, INT8 and BF16), sum every filter tap in
  registers (u8 × s8 dot products, or bf16 pairs), and finish a residual add, relu and the
  requantization in registers: a full 64-channel u8 or s8 row in one store, and a full 32 or
  64-channel bf16 row in 64-byte stores. Where the call's input and output, and a residual it
  reads from another buffer, exceed the L3 of its threads' domains (the plan's `stream`), those bf16 rows that start on a 64-byte
  boundary are streaming stores, which bypass the caches, each thread fencing its own before the
  call returns. Other post-op chains run after each tile, with cached stores. One kernel call takes a run of pixels, a row's
  or a chunk's, in tiles of balanced height. Border pixels, whose taps the padding cuts, run over
  the taps inside the input: down a group of output rows at once, a border column a run of its
  own, or, on rows too few for groups, in tiles of their own.
- **Plan.** The threads form a grid of output-channel shares by spatial shares, neighbouring
  threads (one L3 domain) on one region of the output; on few pixels the planner's cost model may
  spread the channels over more threads, each then running all its pixels over fewer blocks. A
  new plan is logged at info level as a `[CONV.NATIVE]` line. `ZENDNNL_CONV_NATIVE_CONFIG`
  overrides its fields and `ZENDNNL_CONV_NATIVE_TUNING_FILE` sets them per problem, from files
  `tools/native_conv_tuning` writes (see the runtime environment page).

```cpp
// A PT2E quantized convolution: u8 activation, s8 weight with per-channel scales, the residual
// add (u8, its own quantization) and relu fused, a u8 output.
conv_params params;
params.dims = dims;                            // N, H, W, C_in, KH, KW, C_out, H_out, W_out
params.stride_h = params.stride_w = 1;
params.pad_top = params.pad_bottom = params.pad_left = params.pad_right = 1;
params.dtypes = {data_type_t::u8, data_type_t::s8, data_type_t::f32, data_type_t::u8};
params.weight_layout = conv_weight_layout_t::oihw;
params.quant.src_scale = {&src_scale, data_type_t::f32, {1}};
params.quant.src_zp = {&src_zp, data_type_t::s32, {1}};
params.quant.wei_scale = {wei_scales, data_type_t::f32, {C_out}};
params.quant.dst_scale = {&dst_scale, data_type_t::f32, {1}};
params.quant.dst_zp = {&dst_zp, data_type_t::s32, {1}};
conv_postop add;
add.po_type = post_op_type_t::binary_add;
add.buff = residual;
add.dtype = data_type_t::u8;
add.scale = residual_scale;
add.zero_point = residual_zp;
params.postop_.push_back(add);
conv_postop relu;
relu.po_type = post_op_type_t::relu;
params.postop_.push_back(relu);

std::vector<uint8_t> packed(conv_native_packed_bytes(params));
conv_native_prepack(filter, packed.data(), params);   // once, at load time
params.weight_layout = conv_weight_layout_t::native;
params.algo = conv_algo_t::native_direct;
conv_direct(input, packed.data(), bias, output, true, params);
```

Packed on the fly instead, in the filter's own buffer: the framework gives the raw filter a buffer
that holds its packed layout, and the first call rewrites it in place (weight cache mode 2):

```cpp
const size_t raw_bytes = C_out * C_in * KH * KW;    // s8, oihw
const size_t capacity = std::max(raw_bytes, conv_native_packed_bytes(params));
uint8_t *buffer = static_cast<uint8_t *>(std::aligned_alloc(64, (capacity + 63) / 64 * 64));
std::memcpy(buffer, filter, raw_bytes);               // the raw filter at its start
params.weight_layout = conv_weight_layout_t::oihw;
params.wei_buffer_capacity_bytes = capacity;
conv_direct(input, buffer, bias, output, true, params);  // packs it in place, once
conv_direct(input, buffer, bias, output, true, params);  // reads the packed filter
```

## Backend Selection

LowOHA Conv2D supports multiple backends. The backend is selected via `conv_params`, or for a
call that sets `conv_algo_t::none`, by `ZENDNNL_CONV_ALGO` (or the JSON configuration's
`runtime_variables.conv.algo`); without either, the native direct convolution, which hands the
calls it declines (f32, grouped and depthwise convolutions, and INT8 ones whose input or output zero
point lies outside its type, among others) to the reference. On
oneDNN a grouped convolution (not depthwise), an INT8 depthwise one, a depthwise filter of another
layout than `hwio`, a sum of a zero point into a float output, and an INT8 sum beside a quantized
residual run on the reference. oneDNN's primitives are kept by their whole configuration (shapes, types,
post-ops and their exact values, quantization and the call's thread count), up to 4096, after which
the set starts over:

```cpp
conv_params params;
params.algo = conv_algo_t::onednn_blocked;
```

**Available Algorithms:**
- `conv_algo_t::dynamic_dispatch` - Automatic backend selection (not implemented: runs the reference)
- `conv_algo_t::aocl_dlp_blocked` - Blocked AOCL DLP backend (not implemented: runs the reference)
- `conv_algo_t::onednn_blocked` - Blocked OneDNN backend
- `conv_algo_t::aocl_dlp` - AOCL DLP backend (not implemented: runs the reference)
- `conv_algo_t::onednn` - OneDNN backend
- `conv_algo_t::auto_tuner` - Auto Tuner (not implemented: runs the reference)
- `conv_algo_t::reference` - Reference implementation
- `conv_algo_t::native_direct` - Native direct convolution (BF16 and INT8)

### Supported LowOHA Conv2D Kernels

| Algo |       Kernel          |
|------|-----------------------|
| 0    | dynamic_dispatch      |
| 1    | aocl_dlp_blocked      |
| 2    | onednn_blocked        |
| 4    | aocl_dlp              |
| 5    | onednn                |
| 8    | auto_tuner            |
| 9    | reference             |
| 10   | native_direct         |

## Troubleshooting

### Common Issues

1. **Output dimensions mismatch:**
   - Verify padding and stride calculations
   - Use output dimension formulas provided above

2. **Performance not optimal:**
   - Ensure `is_weights_const = true` for repeated inference
   - Try different backends via `conv_algo_t`
   - Use BF16 on supported hardware

3. **Depthwise convolution errors:**
   - Verify `groups == in_channels`
   - Set `is_depthwise = true`
   - Ensure `out_channels = in_channels * depth_multiplier`

4. **Binary post-op shape mismatch:**
   - Verify binary buffer dims match output shape
   - Use `{1, 1, 1, C_out}` for channel-wise broadcast
