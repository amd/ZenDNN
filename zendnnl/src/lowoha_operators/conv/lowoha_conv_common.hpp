/********************************************************************************
# * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# *
# * Licensed under the Apache License, Version 2.0 (the "License");
# * you may not use this file except in compliance with the License.
# * You may obtain a copy of the License at
# *
# *     http://www.apache.org/licenses/LICENSE-2.0
# *
# * Unless required by applicable law or agreed to in writing, software
# * distributed under the License is distributed on an "AS IS" BASIS,
# * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# * See the License for the specific language governing permissions and
# * limitations under the License.
# *******************************************************************************/

#ifndef _LOWOHA_CONV_COMMON_HPP
#define _LOWOHA_CONV_COMMON_HPP

#include <cstdint>
#include <string>
#include "common/logging.hpp"
#include "common/post_op.hpp"
#include "common/zendnnl_global.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {

using namespace zendnnl::common;

/**
 * @brief Conv tensor dimensions
 *
 * Represents dimensions for convolution tensors in NHWC format:
 * - Input: [N, H, W, C]
 * - Filter: [KH, KW, C_in, C_out]
 * - Output: [N, H_out, W_out, C_out]
 */
struct conv_dims_t {

    uint64_t batch; ///< Batch size (N)
    uint64_t in_height; ///< Input height (H)
    uint64_t in_width; ///< Input width (W)
    uint64_t in_channels; ///< Input channels (C = C_in)

    uint64_t filter_height; ///< Filter height (KH)
    uint64_t filter_width; ///< Filter width (KW)
    uint64_t out_channels; ///< Output channels (C_out)

    uint64_t out_height; ///< Output height
    uint64_t out_width; ///< Output width

    /**
     * @brief Default constructor
     */
    conv_dims_t()
        : batch(0)
        , in_height(0)
        , in_width(0)
        , in_channels(0)
        , filter_height(0)
        , filter_width(0)
        , out_channels(0)
        , out_height(0)
        , out_width(0) {}
};

/**
 * @brief Structure to hold data types for convolution operands
 */
struct conv_data_types {
    data_type_t input = data_type_t::none; ///< Input data type
    data_type_t filter = data_type_t::none; ///< Filter data type
    data_type_t bias = data_type_t::none; ///< Bias data type
    data_type_t output = data_type_t::none; ///< Output data type
};

/**
 * @brief Structure for post-operation parameters
 *
 * A binary post-op (binary_add, binary_mul) reads its operand from `buff`, an
 * [N, H_out, W_out, C_out] NHWC tensor of `dtype`; a sum post-op reads the
 * output as it was before the call, in the output's data type. Either operand
 * enters as (v - zero_point) * scale, so a u8 or s8 operand is dequantized
 * with its own quantization and a float one, at the defaults, as it is.
 */
struct conv_postop {
    zendnnl::common::post_op_type_t po_type; ///< Type of post-operation
    void *buff; ///< Buffer for binary operations
    data_type_t dtype; ///< Data type of the buffer
    std::vector<int64_t> dims; ///< Dimensions of the buffer
    float alpha; ///< Alpha parameter for post-operation
    float beta; ///< Beta parameter for post-operation
    float scale; ///< Scale of a binary or sum operand (1: as it is)
    int32_t zero_point; ///< Zero point of a binary or sum operand

    /**
     * @brief Default constructor for postop
     */
    conv_postop()
        : po_type(zendnnl::common::post_op_type_t::none)
        , buff(nullptr)
        , dtype(data_type_t::none)
        , dims()
        , alpha(0.0f)
        , beta(0.0f)
        , scale(1.0f)
        , zero_point(0) {}
};

/**
 * @brief The layout of a filter
 */
enum class conv_weight_layout_t : uint8_t {
    hwio, ///< [KH, KW, C_in, C_out], the TensorFlow layout (the default)
    oihw, ///< [C_out, C_in, KH, KW], PyTorch's contiguous layout
    ohwi, ///< [C_out, KH, KW, C_in], PyTorch's channels-last layout
    native, ///< A buffer conv_native_prepack wrote (native_direct only)
};

/**
 * @brief One quantization parameter of a convolution: a scale or zero point
 *
 * `dims` empty or {1} is one value for the tensor; {C_out} is one per output
 * channel, which only the weight scale takes.
 */
struct conv_quant_t {
    const void *buff = nullptr; ///< The values, or nullptr when absent
    data_type_t dt = data_type_t::none; ///< f32 or bf16 scales, s32 zero points
    std::vector<int64_t> dims; ///< {} or {1}: per tensor; {C_out}: per channel
};

/**
 * @brief Quantization of an INT8 convolution
 *
 * Over a u8 or s8 input and an s8 filter, the convolution computes, for each
 * output element, y = src_scale * wei_scale[oc] * sum((x - src_zp) * w) plus
 * the bias in f32, then the post-ops, then for a u8 or s8 output
 * q = saturate(round_half_even(y * (1 / dst_scale)) + dst_zp), the order and
 * rounding of PyTorch's quantize_per_tensor. The filter takes no zero point.
 *
 * An f32 input with src_dt u8 or s8 is quantized first, as quantize_per_tensor
 * of src_scale and src_zp: x = saturate(round_half_even(x_f32 * (1 /
 * src_scale)) + src_zp) of type src_dt; the convolution then runs as over that
 * input (conv_quantizes_input).
 */
struct conv_quantization_params_t {
    conv_quant_t src_scale; ///< Input scale, per tensor (required)
    conv_quant_t wei_scale; ///< Filter scale, per tensor or per channel
    conv_quant_t dst_scale; ///< Output scale (required for a u8 or s8 output)
    conv_quant_t src_zp; ///< Input zero point, per tensor (0 when absent)
    conv_quant_t wei_zp; ///< Filter zero point: absent or zero
    conv_quant_t dst_zp; ///< Output zero point (0 when absent)
    /// The type (u8 or s8) an f32 input is quantized to; none otherwise.
    data_type_t src_dt = data_type_t::none;
};

/**
 * @brief Depthwise convolution parameters
 */
struct depthwise_params {
    // Grouped/Depthwise convolution settings
    uint32_t
            groups; ///< Number of groups for grouped convolution (1 = standard conv)
    bool is_depthwise; ///< True if depthwise convolution (groups == in_channels)
    uint32_t
            depth_multiplier; ///< Depth multiplier for depthwise (output_channels_per_group)

    /**
     * @brief Default constructor
     */
    depthwise_params() : groups(1), is_depthwise(false), depth_multiplier(1) {}
};

/**
 * @brief Convolution algorithm type
 */
enum class conv_algo_t {
    none = -1, /*!< No algorithm selected */
    dynamic_dispatch = 0, /*!< Dynamic dispatch - Not implemented */
    aocl_dlp_blocked = 1, /*!< Blocked AOCL - Not implemented */
    onednn_blocked = 2, /*!< Blocked OneDNN */
    aocl_dlp = 4, /*!< AOCL - Not implemented */
    onednn = 5, /*!< OneDNN */
    auto_tuner = 8, /*!< Auto Tuner - Not implemented */
    reference = 9, /*!< Reference implementation */
    native_direct = 10, /*!< Native direct convolution (conv_native) */
};

/**
 * @brief Conv parameters (strides, padding, dilations, grouped/depthwise settings)
 *
 * Represents all parameters needed for convolution computation:
 * - Strides: Step size for filter movement
 * - Padding: Zero-padding around input
 * - Dilations: Spacing between filter elements
 * - Grouped/Depthwise: Settings for grouped and depthwise convolutions
 */
struct conv_params {

    // Strides [stride_h, stride_w]
    uint32_t stride_h; ///< Stride along height dimension
    uint32_t stride_w; ///< Stride along width dimension

    // Padding [top, left, bottom, right]
    uint32_t pad_top; ///< Padding at top (height)
    uint32_t pad_left; ///< Padding at left (width)
    uint32_t pad_bottom; ///< Padding at bottom (height)
    uint32_t pad_right; ///< Padding at right (width)

    // Dilations [dilation_h, dilation_w]
    uint32_t dilation_h; ///< Dilation along height dimension
    uint32_t dilation_w; ///< Dilation along width dimension

    depthwise_params depthwise; ///< Depthwise convolution parameters

    // Data format (currently NHWC only)
    char data_format[8]; ///< Data format string ("NHWC")

    conv_dims_t dims; ///< Convolution dimensions
    conv_algo_t algo; ///< Convolution algorithm

    conv_data_types dtypes; ///< Data types

    std::vector<conv_postop> postop_;

    conv_weight_layout_t weight_layout; ///< The filter's layout (hwio)
    conv_quantization_params_t quant; ///< INT8 quantization (u8 or s8 input)
    int32_t num_threads; ///< Threads of the call (0: OpenMP's max threads)

    /**
     * @brief The call's weight cache mode, capped by ZENDNNL_CONV_WEIGHT_CACHE
     *
     * The lower of the two applies to a constant filter (is_weights_const):
     * 0 packs or reorders it for the call; 1 keeps its packed or reordered
     * copy out of place; 2 (the default) lets the native convolution rewrite
     * the filter's own buffer in place to its packed layout when
     * wei_buffer_capacity_bytes holds the layout, else keeps the copy out of
     * place. The buffer must then be writable and read by the library only:
     * pass 1 for a read-only buffer or one the framework also reads.
     */
    int32_t weight_cache_type;
    /**
     * @brief The bytes writable at the filter, for a rewrite in place
     *
     * 0 stands for the filter's own bytes, which no packed layout fits:
     * conv_native_packed_bytes() tells the bytes a buffer needs. They are
     * the call's own: a capacity that overlaps another filter's buffer is
     * undefined.
     */
    size_t wei_buffer_capacity_bytes;

    /**
     * @brief Default constructor
     */
    conv_params()
        : stride_h(1)
        , stride_w(1)
        , pad_top(0)
        , pad_left(0)
        , pad_bottom(0)
        , pad_right(0)
        , dilation_h(1)
        , dilation_w(1)
        , depthwise()
        , dims()
        , algo(conv_algo_t::none)
        , dtypes()
        , postop_()
        , weight_layout(conv_weight_layout_t::hwio)
        , quant()
        , num_threads(0)
        , weight_cache_type(2)
        , wei_buffer_capacity_bytes(0) {
        std::strncpy(data_format, "NHWC", 8);
    }
};

/**
 * @brief Whether a convolution of these data types is an INT8 one: a u8 or
 * s8 input over an s8 filter, which takes `conv_params::quant`.
 */
inline bool conv_is_int8(const conv_data_types &dt) {
    return (dt.input == data_type_t::u8 || dt.input == data_type_t::s8)
            && dt.filter == data_type_t::s8;
}

/**
 * @brief Whether the convolution quantizes an f32 input over an s8 filter to
 * `quant.src_dt` (u8 or s8) before running as an INT8 one.
 */
inline bool conv_quantizes_input(const conv_params &params) {
    const conv_data_types &dt = params.dtypes;
    const data_type_t to = params.quant.src_dt;
    return dt.input == data_type_t::f32 && dt.filter == data_type_t::s8
            && (to == data_type_t::u8 || to == data_type_t::s8);
}

} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // _LOWOHA_CONV_COMMON_HPP
