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

#include "lowoha_conv_utils.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include "common/bfloat16.hpp"
#include "common/config_params.hpp"
#include "common/op_config.hpp"
#include "common/zendnnl_global_block.hpp"
#include "lowoha_operators/common/omp_thread_control.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {

status_t validate_conv_inputs(const void *input, const void *filter,
        const void *output, conv_params &params) {
    const conv_dims_t &dims = params.dims;
    // Check for null pointers
    if (!input || !filter || !output) {
        log_error("Conv validation failed: null pointer(s) detected");
        return status_t::failure;
    }

    // Validate dimensions are non-zero
    if (dims.batch == 0 || dims.in_height == 0 || dims.in_width == 0
            || dims.in_channels == 0) {
        log_error("Conv validation failed: input dimensions contain zero");
        return status_t::failure;
    }

    if (dims.filter_height == 0 || dims.filter_width == 0
            || dims.out_channels == 0) {
        log_error("Conv validation failed: filter dimensions contain zero");
        return status_t::failure;
    }

    const uint64_t groups = params.depthwise.groups;
    if (groups == 0 || dims.in_channels % groups != 0
            || dims.out_channels % groups != 0) {
        log_error("Conv validation failed: groups (", groups,
                ") must be positive and divide the input (", dims.in_channels,
                ") and output (", dims.out_channels, ") channels");
        return status_t::failure;
    }

    // Validate strides are non-zero
    if (params.stride_h == 0 || params.stride_w == 0) {
        log_error("Conv validation failed: strides cannot be zero");
        return status_t::failure;
    }

    // Validate dilations are non-zero
    if (params.dilation_h == 0 || params.dilation_w == 0) {
        log_error("Conv validation failed: dilations cannot be zero");
        return status_t::failure;
    }

    // Validate output dimensions match expected values
    // Formula: output_size = floor((input_size + pad_before + pad_after - effective_filter_size) / stride) + 1
    // where effective_filter_size = dilation * (filter_size - 1) + 1
    uint64_t effective_filter_height
            = params.dilation_h * (dims.filter_height - 1) + 1;
    uint64_t effective_filter_width
            = params.dilation_w * (dims.filter_width - 1) + 1;

    uint64_t expected_out_height
            = (dims.in_height + params.pad_top + params.pad_bottom
                      - effective_filter_height + params.stride_h)
            / params.stride_h;
    uint64_t expected_out_width
            = (dims.in_width + params.pad_left + params.pad_right
                      - effective_filter_width + params.stride_w)
            / params.stride_w;

    if (dims.out_height != expected_out_height
            || dims.out_width != expected_out_width) {
        log_error("Conv validation failed: output dimensions mismatch. ",
                "Expected: [", expected_out_height, ", ", expected_out_width,
                "], Got: [", dims.out_height, ", ", dims.out_width, "]. ",
                "Input: [", dims.in_height, ", ", dims.in_width, "], ",
                "Filter: [", dims.filter_height, ", ", dims.filter_width, "], ",
                "Stride: [", params.stride_h, ", ", params.stride_w, "], ",
                "Padding: [", params.pad_top, ", ", params.pad_bottom, ", ",
                params.pad_left, ", ", params.pad_right, "], ", "Dilation: [",
                params.dilation_h, ", ", params.dilation_w, "]");
        return status_t::failure;
    }

    log_info("Conv input validation successful");
    return status_t::success;
}

status_t validate_depthwise_params(conv_params &params) {
    const conv_dims_t &dims = params.dims;
    const depthwise_params &dw = params.depthwise;

    if (!dw.is_depthwise) {
        log_error("DepthwiseConv validation: is_depthwise flag not set");
        return status_t::failure;
    }

    // Validate depth_multiplier
    if (dw.depth_multiplier == 0) {
        log_error(
                "DepthwiseConv validation failed: depth_multiplier cannot be "
                "zero");
        return status_t::failure;
    }

    // For depthwise convolution:
    // - groups must equal in_channels
    // - out_channels must equal in_channels * depth_multiplier

    uint64_t expected_groups = dims.in_channels;
    uint64_t expected_out_channels = dims.in_channels * dw.depth_multiplier;

    if (dw.groups != expected_groups) {
        log_error(
                "DepthwiseConv validation failed: groups must equal "
                "in_channels. ",
                "Expected groups: ", expected_groups, ", Got: ", dw.groups);
        return status_t::failure;
    }

    if (dims.out_channels != expected_out_channels) {
        log_error(
                "DepthwiseConv validation failed: out_channels must equal "
                "in_channels * depth_multiplier. ",
                "Expected out_channels: ", expected_out_channels,
                ", Got: ", dims.out_channels,
                " (in_channels=", dims.in_channels,
                ", depth_multiplier=", dw.depth_multiplier, ")");
        return status_t::failure;
    }

    log_info("DepthwiseConv validation successful: in_channels=",
            dims.in_channels, ", depth_multiplier=", dw.depth_multiplier,
            ", out_channels=", dims.out_channels, ", groups=", dw.groups);
    return status_t::success;
}

namespace {

bool float_type(data_type_t dt) {
    return dt == data_type_t::f32 || dt == data_type_t::bf16;
}

bool per_tensor(const conv_quant_t &q) {
    return q.dims.empty() || (q.dims.size() == 1 && q.dims[0] == 1);
}

} // namespace

float conv_scale_value(const conv_quant_t &q, int64_t i, float dflt) {
    if (q.buff == nullptr) { return dflt; }
    const int64_t at = per_tensor(q) ? 0 : i;
    if (q.dt == data_type_t::bf16) {
        return bfloat16_t::bf16_to_f32_val(
                static_cast<const int16_t *>(q.buff)[at]);
    }
    return static_cast<const float *>(q.buff)[at];
}

int32_t conv_zp_value(const conv_quant_t &q, int64_t i) {
    if (q.buff == nullptr) { return 0; }
    const int64_t at = per_tensor(q) ? 0 : i;
    switch (q.dt) {
        case data_type_t::u8: return static_cast<const uint8_t *>(q.buff)[at];
        case data_type_t::s8: return static_cast<const int8_t *>(q.buff)[at];
        default: return static_cast<const int32_t *>(q.buff)[at];
    }
}

bool conv_quant_per_channel(const conv_quant_t &q, uint64_t out_channels) {
    return q.buff != nullptr && q.dims.size() == 1
            && static_cast<uint64_t>(q.dims[0]) == out_channels
            && out_channels > 1;
}

/// Whether the first n values of scale s are finite and positive: the
/// convolution divides by its input and output scales.
static bool positive_scales(const conv_quant_t &s, int64_t n) {
    constexpr float kMax = std::numeric_limits<float>::max();
    if (s.dt == data_type_t::f32) {
        // Every call checks its per-channel scales: branch-free, in lanes.
        const auto *v = static_cast<const float *>(s.buff);
        int bad = 0;
// MSVC's default -openmp is OpenMP 2.0 and rejects `simd` (C7660); the loop is
// branch-free, so its auto-vectorizer handles it without the pragma.
#if !defined(_MSC_VER) || defined(__clang__)
#pragma omp simd reduction(| : bad)
#endif
        for (int64_t i = 0; i < n; ++i)
            bad |= static_cast<int>(!(v[i] > 0.0f))
                    | static_cast<int>(!(v[i] <= kMax));
        return bad == 0;
    }
    for (int64_t i = 0; i < n; ++i) {
        const float v = conv_scale_value(s, i);
        if (!(v > 0.0f && v <= kMax)) return false;
    }
    return true;
}

status_t validate_conv_types(const conv_params &params) {
    const conv_data_types &dt = params.dtypes;
    const conv_quantization_params_t &q = params.quant;
    const uint64_t OC = params.dims.out_channels;
    if (params.weight_layout == conv_weight_layout_t::native
            && params.algo != conv_algo_t::native_direct) {
        log_error(
                "Conv validation failed: a natively packed filter needs "
                "the native_direct algorithm");
        return status_t::failure;
    }
    if (params.weight_layout != conv_weight_layout_t::hwio
            && params.weight_layout != conv_weight_layout_t::oihw
            && params.weight_layout != conv_weight_layout_t::ohwi
            && (params.depthwise.groups != 1
                    || params.depthwise.is_depthwise)) {
        log_error(
                "Conv validation failed: grouped and depthwise filters "
                "take the hwio, oihw or ohwi layout");
        return status_t::failure;
    }
    const auto valid_scale = [OC](const conv_quant_t &s, bool channel_ok) {
        if (s.buff == nullptr) { return false; }
        if (s.dt != data_type_t::f32 && s.dt != data_type_t::bf16) {
            return false;
        }
        if (per_tensor(s)) return positive_scales(s, 1);
        return channel_ok && s.dims.size() == 1
                && static_cast<uint64_t>(s.dims[0]) == OC
                && positive_scales(s, static_cast<int64_t>(OC));
    };
    const auto valid_zp = [](const conv_quant_t &z) {
        return z.buff == nullptr
                || ((z.dt == data_type_t::s32 || z.dt == data_type_t::u8
                            || z.dt == data_type_t::s8)
                        && per_tensor(z));
    };
    const bool quantizes_input = conv_quantizes_input(params);
    if (q.src_dt != data_type_t::none && !quantizes_input) {
        log_error(
                "Conv validation failed: quant.src_dt (u8 or s8) takes an f32 "
                "input over an s8 filter");
        return status_t::failure;
    }
    if (conv_is_int8(dt) || quantizes_input) {
        if (dt.bias != data_type_t::none && !float_type(dt.bias)) {
            log_error(
                    "Conv validation failed: an INT8 convolution takes an "
                    "f32 or bf16 bias");
            return status_t::failure;
        }
        if (dt.output != data_type_t::u8 && dt.output != data_type_t::s8
                && !float_type(dt.output)) {
            log_error(
                    "Conv validation failed: an INT8 convolution writes "
                    "u8, s8, f32 or bf16");
            return status_t::failure;
        }
        if (!valid_scale(q.src_scale, false)
                || !valid_scale(q.wei_scale, true)) {
            log_error(
                    "Conv validation failed: an INT8 convolution needs an "
                    "f32 or bf16 input scale per tensor and filter scale per "
                    "tensor or per output channel, each finite and positive");
            return status_t::failure;
        }
        const bool quantized_dst
                = dt.output == data_type_t::u8 || dt.output == data_type_t::s8;
        if (quantized_dst && !valid_scale(q.dst_scale, false)) {
            log_error(
                    "Conv validation failed: a u8 or s8 output needs an "
                    "output scale per tensor, finite and positive");
            return status_t::failure;
        }
        if (!valid_zp(q.src_zp) || !valid_zp(q.dst_zp)) {
            log_error(
                    "Conv validation failed: zero points are s32, u8 or s8 "
                    "values per tensor");
            return status_t::failure;
        }
        if (quantizes_input) {
            const int32_t zp = conv_zp_value(q.src_zp);
            const bool s8 = q.src_dt == data_type_t::s8;
            if (zp < (s8 ? -128 : 0) || zp > (s8 ? 127 : 255)) {
                log_error(
                        "Conv validation failed: the input zero point is "
                        "outside quant.src_dt");
                return status_t::failure;
            }
        }
        // The reference sums (x - zp) * w exactly in 64 bits: a reduction
        // whose largest sum could pass them is refused.
        const conv_dims_t &d = params.dims;
        const uint64_t g
                = std::max<uint64_t>(params.depthwise.groups, uint64_t {1});
        const uint64_t k = static_cast<uint64_t>(d.filter_height)
                * d.filter_width * (d.in_channels / g);
        const data_type_t in = quantizes_input ? q.src_dt : dt.input;
        const int64_t zp = conv_zp_value(q.src_zp);
        const uint64_t term = ((in == data_type_t::s8 ? 128u : 255u)
                                      + static_cast<uint64_t>(std::llabs(zp)))
                * 128u;
        if (k > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())
                        / term) {
            log_error("Conv validation failed: an INT8 reduction of ", k,
                    " elements at input zero point ", zp,
                    " could pass the 64-bit sums");
            return status_t::failure;
        }
        const bool wei_zp_per_channel = q.wei_zp.dims.size() == 1
                && static_cast<uint64_t>(q.wei_zp.dims[0]) == OC;
        if (q.wei_zp.buff != nullptr
                && ((q.wei_zp.dt != data_type_t::s32
                            && q.wei_zp.dt != data_type_t::u8
                            && q.wei_zp.dt != data_type_t::s8)
                        || (!per_tensor(q.wei_zp) && !wei_zp_per_channel))) {
            log_error(
                    "Conv validation failed: a filter zero point is s32, u8 "
                    "or s8, per tensor or per output channel");
            return status_t::failure;
        }
        if (q.wei_zp.buff != nullptr) {
            const int64_t n = per_tensor(q.wei_zp) ? 1 : q.wei_zp.dims[0];
            for (int64_t i = 0; i < n; ++i) {
                if (conv_zp_value(q.wei_zp, i) != 0) {
                    log_error(
                            "Conv validation failed: the filter takes no "
                            "zero point other than zero");
                    return status_t::failure;
                }
            }
        }
    } else {
        if (!float_type(dt.input) || dt.filter != dt.input) {
            log_error(
                    "Conv validation failed: unsupported input / filter "
                    "data types");
            return status_t::failure;
        }
        if (!float_type(dt.output)) {
            log_error(
                    "Conv validation failed: a float convolution writes f32 "
                    "or bf16");
            return status_t::failure;
        }
        if (dt.bias != data_type_t::none && !float_type(dt.bias)) {
            log_error("Conv validation failed: the bias is f32 or bf16");
            return status_t::failure;
        }
    }
    for (const conv_postop &po : params.postop_) {
        switch (po.po_type) {
            case post_op_type_t::relu:
            case post_op_type_t::leaky_relu:
            case post_op_type_t::clip:
            case post_op_type_t::elu:
            case post_op_type_t::gelu_tanh:
            case post_op_type_t::gelu_erf:
            case post_op_type_t::swish:
            case post_op_type_t::sigmoid:
            case post_op_type_t::tanh:
            case post_op_type_t::hardswish:
            case post_op_type_t::hardsigmoid:
            case post_op_type_t::binary_add:
            case post_op_type_t::binary_mul:
            case post_op_type_t::sum: break;
            default:
                log_error("Conv validation failed: unsupported post-op type ",
                        static_cast<int>(po.po_type));
                return status_t::failure;
        }
        if ((po.po_type == post_op_type_t::hardswish
                    || po.po_type == post_op_type_t::hardsigmoid)
                && !(std::isfinite(po.alpha) && std::isfinite(po.beta))) {
            log_error(
                    "Conv validation failed: a hardswish or hardsigmoid "
                    "post-op takes a finite alpha and beta");
            return status_t::failure;
        }
        const bool binary = po.po_type == post_op_type_t::binary_add
                || po.po_type == post_op_type_t::binary_mul;
        if (binary && po.buff == nullptr) {
            log_error(
                    "Conv validation failed: a binary post-op needs its "
                    "buffer");
            return status_t::failure;
        }
        if (binary && !float_type(po.dtype) && po.dtype != data_type_t::u8
                && po.dtype != data_type_t::s8) {
            log_error(
                    "Conv validation failed: a binary operand is f32, bf16, "
                    "u8 or s8");
            return status_t::failure;
        }
        if (binary && !po.dims.empty()) {
            const conv_dims_t &d = params.dims;
            uint64_t n = 1;
            for (int64_t v : po.dims)
                n *= static_cast<uint64_t>(std::max<int64_t>(v, 0));
            if (n != d.batch * d.out_height * d.out_width * d.out_channels) {
                log_error(
                        "Conv validation failed: a binary operand covers the "
                        "whole output [N, H_out, W_out, C_out]");
                return status_t::failure;
            }
        }
    }
    return status_t::success;
}

const void *conv_quantize_input(
        const void *input, conv_params &params, uint8_t *dst) {
    const conv_dims_t &d = params.dims;
    const int64_t n = static_cast<int64_t>(
            d.batch * d.in_height * d.in_width * d.in_channels);
    const float inv = static_cast<float>(1.0
            / static_cast<double>(conv_scale_value(params.quant.src_scale, 0)));
    const int32_t zp = conv_zp_value(params.quant.src_zp);
    const bool sgn = params.quant.src_dt == data_type_t::s8;
    const float *x = static_cast<const float *>(input);
    const int threads = conv_threads(params);
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t i = 0; i < n; ++i)
        dst[i] = static_cast<uint8_t>(conv_quantize_value(x[i], inv, zp, sgn));
    params.dtypes.input = params.quant.src_dt;
    params.quant.src_dt = data_type_t::none;
    return dst;
}

conv_algo_t conv_configured_algo() {
    // The configuration is read when the library's global block is made,
    // which a caller's first log line or call need not have done yet.
    zendnnl::common::zendnnl_global_block_t::get();
    const int32_t algo = conv_config_t::instance().get_algo();
    switch (algo) {
        case 2: return conv_algo_t::onednn_blocked;
        case 5: return conv_algo_t::onednn;
        case 9: return conv_algo_t::reference;
        case 10: return conv_algo_t::native_direct;
        default: return conv_algo_t::none;
    }
}

conv_algo_t conv_default_algo() {
    const conv_algo_t algo = conv_configured_algo();
    return algo == conv_algo_t::none ? conv_algo_t::native_direct : algo;
}

data_type_t conv_operand_dt(const conv_params &params, const conv_postop &po) {
    if (po.dtype != data_type_t::none) return po.dtype;
    const bool int8
            = conv_is_int8(params.dtypes) || conv_quantizes_input(params);
    return int8 ? params.dtypes.output : params.dtypes.input;
}

int32_t conv_threads(const conv_params &params) {
    return params.num_threads > 0 ? params.num_threads
                                  : effective_num_threads();
}

int32_t conv_weight_cache_mode() {
    static const int32_t mode = []() {
        if (zendnnl::common::is_global_cache_off()) return 0;
        int32_t m = 2;
        if (const char *env = std::getenv("ZENDNNL_CONV_WEIGHT_CACHE")) {
            bool on = false;
            if (std::strcmp(env, "2") == 0)
                m = 2;
            else if (zendnnl::common::parse_cache_bool(env, on))
                m = on ? 1 : 0;
            else
                apilog_warning("Unrecognized ZENDNNL_CONV_WEIGHT_CACHE value '",
                        env,
                        "'; expected 0 (disabled), 1 (out of place) or 2 (in "
                        "place), or false/true, off/on or no/yes for 0/1. "
                        "Keeping the default, 2.");
        }
        return m;
    }();
    return mode;
}

bool conv_weight_cache_enabled() {
    return conv_weight_cache_mode() >= 1;
}

int32_t conv_effective_weight_cache_type(const conv_params &params) {
    return std::max(
            0, std::min(conv_weight_cache_mode(), params.weight_cache_type));
}

} // namespace conv
} // namespace lowoha
} // namespace zendnnl
