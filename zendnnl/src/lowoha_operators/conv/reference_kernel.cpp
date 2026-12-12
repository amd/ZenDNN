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

#include "reference_kernel.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include "common/bfloat16.hpp"
#include "common/logging.hpp"
namespace zendnnl {
namespace lowoha {
namespace conv {

using namespace zendnnl::common;

namespace {

/// Element i of a buffer of dt, as f32.
inline float load_as_f32(const void *buff, data_type_t dt, int64_t i) {
    switch (dt) {
        case data_type_t::bf16:
            return bfloat16_t::bf16_to_f32_val(
                    static_cast<const int16_t *>(buff)[i]);
        case data_type_t::u8:
            return static_cast<float>(static_cast<const uint8_t *>(buff)[i]);
        case data_type_t::s8:
            return static_cast<float>(static_cast<const int8_t *>(buff)[i]);
        case data_type_t::s32:
            return static_cast<float>(static_cast<const int32_t *>(buff)[i]);
        default: return static_cast<const float *>(buff)[i];
    }
}

/// y quantized to u8 or s8 as PyTorch's quantize_per_tensor quantizes it; a
/// NaN saturates to the type's largest value, as in the native kernels. The
/// zero point is added in f64: an s32 one past 2^24 has no exact f32.
template <typename Q>
inline Q requantize(float y, float inv_scale, int32_t zp) {
    const double q = static_cast<double>(std::nearbyint(y * inv_scale)) + zp;
    const double lo = std::numeric_limits<Q>::min();
    const double hi = std::numeric_limits<Q>::max();
    const double c = q <= hi ? q : hi; // NaN fails the comparison
    return static_cast<Q>(c >= lo ? c : lo);
}

/// The value a binary or sum operand of `po` adds or multiplies, element
/// idx of buff (dt): (v - zero_point) * scale.
inline float operand(
        const conv_postop &po, const void *buff, data_type_t dt, int64_t idx) {
    return (load_as_f32(buff, dt, idx) - static_cast<float>(po.zero_point))
            * po.scale;
}

/// max(0, min(1, alpha * x + beta)), the product rounded before the sum as
/// in the native epilogue (never contracted into one fused step); NaN gives
/// 0, as there.
inline float hard_sigmoid(float x, const conv_postop &po) {
    const volatile float m = po.alpha * x;
    const float t = m + po.beta;
    return t > 0.0f ? std::min(t, 1.0f) : 0.0f;
}

/// The post-op applied to val, the output element idx (old: the output as
/// it was before the call, of out_dt).
inline float apply_postop(float val, const conv_postop &po, int64_t idx,
        const void *old, data_type_t out_dt) {
    switch (po.po_type) {
        case post_op_type_t::relu: return std::max(0.0f, val);
        case post_op_type_t::leaky_relu:
            return val >= 0.0f ? val : val * po.alpha;
        case post_op_type_t::clip:
            return std::min(std::max(val, po.alpha), po.beta);
        case post_op_type_t::elu:
            return val >= 0.0f ? val : po.alpha * (std::exp(val) - 1.0f);
        case post_op_type_t::gelu_tanh: {
            const float x3 = val * val * val;
            const float inner = 0.7978845608f * (val + 0.044715f * x3);
            return 0.5f * val * (1.0f + std::tanh(inner));
        }
        case post_op_type_t::gelu_erf:
            return 0.5f * val * (1.0f + std::erf(val * 0.7071067812f));
        case post_op_type_t::swish:
            return val
                    / (1.0f
                            + std::exp(-(po.alpha == 0.0f ? 1.0f : po.alpha)
                                    * val));
        case post_op_type_t::sigmoid: return 1.0f / (1.0f + std::exp(-val));
        case post_op_type_t::tanh: return std::tanh(val);
        case post_op_type_t::hardswish: return val * hard_sigmoid(val, po);
        case post_op_type_t::hardsigmoid: return hard_sigmoid(val, po);
        case post_op_type_t::binary_add:
            return po.buff ? val + operand(po, po.buff, po.dtype, idx) : val;
        case post_op_type_t::binary_mul:
            return po.buff ? val * operand(po, po.buff, po.dtype, idx) : val;
        case post_op_type_t::sum: return val + operand(po, old, out_dt, idx);
        default: return val;
    }
}

/// Stores y as output element idx of out_dt; u8 and s8 are requantized.
inline void store(void *out, data_type_t out_dt, int64_t idx, float y,
        float inv_dst_scale, int32_t dst_zp) {
    switch (out_dt) {
        case data_type_t::u8:
            static_cast<uint8_t *>(out)[idx]
                    = requantize<uint8_t>(y, inv_dst_scale, dst_zp);
            break;
        case data_type_t::s8:
            static_cast<int8_t *>(out)[idx]
                    = requantize<int8_t>(y, inv_dst_scale, dst_zp);
            break;
        case data_type_t::bf16:
            static_cast<bfloat16_t *>(out)[idx] = bfloat16_t(y);
            break;
        default: static_cast<float *>(out)[idx] = y; break;
    }
}

/// Where a filter holds element (y, x, i) of output channel oc, i its input
/// channel within oc's group g: at g * group + (oc % (C_out / G)) * channel
/// + y * h + x * w + i * c.
struct filter_walk_t {
    int64_t group, channel, h, w, c;
};

/// The walk of params.weight_layout: hwio, oihw or ohwi, of
/// [G][KH][KW][C_in / G][C_out / G], [C_out][C_in / G][KH][KW] or
/// [C_out][KH][KW][C_in / G] (G = 1: a standard filter), or a depthwise hwio
/// filter, [KH][KW][C_in][multiplier].
filter_walk_t filter_walk(const conv_params &params) {
    const conv_dims_t &d = params.dims;
    const int64_t kh = d.filter_height, kw = d.filter_width;
    const int64_t groups = params.depthwise.groups;
    const int64_t icg = d.in_channels / groups;
    const int64_t ocg = d.out_channels / groups;
    switch (params.weight_layout) {
        case conv_weight_layout_t::oihw:
            return {ocg * icg * kh * kw, icg * kh * kw, kw, 1, kh * kw};
        case conv_weight_layout_t::ohwi:
            return {ocg * kh * kw * icg, kh * kw * icg, kw * icg, icg, 1};
        default:
            if (params.depthwise.is_depthwise) {
                const int64_t ic = d.in_channels;
                return {ocg, 1, kw * ic * ocg, ic * ocg, ocg};
            }
            return {kh * kw * icg * ocg, 1, kw * icg * ocg, icg * ocg, ocg};
    }
}

/**
 * @brief Reference 2D convolution over an input of TI and a filter of TW
 *
 * The filter is read in params.weight_layout (filter_walk). A float
 * convolution accumulates in f32; an INT8 one accumulates (x - src_zp) * w
 * exactly and scales once.
 */
template <typename TI, typename TW, bool Int8>
void conv2d_reference_impl(const TI *input, const TW *filter, const void *bias,
        void *output, const conv_params &params, const int num_threads) {
    const conv_dims_t &d = params.dims;
    const int64_t batch = d.batch, in_h = d.in_height, in_w = d.in_width;
    const int64_t in_c = d.in_channels, out_h = d.out_height;
    const int64_t out_w = d.out_width, out_c = d.out_channels;
    const int64_t kh = d.filter_height, kw = d.filter_width;
    const int64_t stride_h = params.stride_h, stride_w = params.stride_w;
    const int64_t pad_t = params.pad_top, pad_l = params.pad_left;
    const int64_t dilation_h = params.dilation_h;
    const int64_t dilation_w = params.dilation_w;
    const int64_t groups = params.depthwise.groups;
    const int64_t in_c_per_group = in_c / groups;
    const int64_t out_c_per_group = out_c / groups;
    const filter_walk_t walk = filter_walk(params);
    const conv_quantization_params_t &q = params.quant;
    const data_type_t out_dt = params.dtypes.output;
    const data_type_t bias_dt = params.dtypes.bias == data_type_t::none
            ? params.dtypes.input
            : params.dtypes.bias;
    const float src_scale = Int8 ? conv_scale_value(q.src_scale, 0) : 1.0f;
    const int32_t src_zp = Int8 ? conv_zp_value(q.src_zp) : 0;
    const bool quantized_dst
            = out_dt == data_type_t::u8 || out_dt == data_type_t::s8;
    const float inv_dst_scale = quantized_dst
            ? static_cast<float>(1.0 / conv_scale_value(q.dst_scale, 0))
            : 1.0f;
    const int32_t dst_zp = quantized_dst ? conv_zp_value(q.dst_zp) : 0;

    // Every output element is an item of the threads: a small output (the
    // last layers of a CNN at batch 1) has too few pixels to share alone.
    // MSVC's OpenMP takes no collapse clause: there, one loop over the
    // elements runs the same body.
#if defined(_MSC_VER) && !defined(__clang__)
    const int64_t total = batch * out_h * out_w * out_c;
#pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int64_t e = 0; e < total; ++e) {
        const int64_t oc = e % out_c, ow = e / out_c % out_w;
        const int64_t oh = e / (out_c * out_w) % out_h;
        const int64_t n = e / (out_c * out_w * out_h);
#else
#pragma omp parallel for collapse(4) schedule(static) num_threads(num_threads)
    for (int64_t n = 0; n < batch; ++n)
        for (int64_t oh = 0; oh < out_h; ++oh)
            for (int64_t ow = 0; ow < out_w; ++ow)
                for (int64_t oc = 0; oc < out_c; ++oc) {
#endif
        const int64_t group = oc / out_c_per_group;
        const TW *f = filter + group * walk.group
                + (oc % out_c_per_group) * walk.channel;
        float fsum = 0.0f;
        int64_t isum = 0;
        for (int64_t y = 0; y < kh; ++y) {
            const int64_t ih = oh * stride_h + y * dilation_h - pad_t;
            if (ih < 0 || ih >= in_h) continue;
            for (int64_t x = 0; x < kw; ++x) {
                const int64_t iw = ow * stride_w + x * dilation_w - pad_l;
                if (iw < 0 || iw >= in_w) continue;
                const TI *in = input + ((n * in_h + ih) * in_w + iw) * in_c
                        + group * in_c_per_group;
                const TW *fyx = f + y * walk.h + x * walk.w;
                for (int64_t i = 0; i < in_c_per_group; ++i) {
                    if constexpr (Int8) {
                        isum += (static_cast<int64_t>(in[i]) - src_zp)
                                * static_cast<int64_t>(fyx[i * walk.c]);
                    } else {
                        fsum += static_cast<float>(in[i])
                                * static_cast<float>(fyx[i * walk.c]);
                    }
                }
            }
        }
        float acc = fsum;
        if constexpr (Int8) {
            acc = static_cast<float>(isum)
                    * (src_scale * conv_scale_value(q.wei_scale, oc));
        }
        if (bias != nullptr) { acc += load_as_f32(bias, bias_dt, oc); }
        const int64_t out_idx = ((n * out_h + oh) * out_w + ow) * out_c + oc;
        for (const conv_postop &po : params.postop_) {
            acc = apply_postop(acc, po, out_idx, output, out_dt);
        }
        store(output, out_dt, out_idx, acc, inv_dst_scale, dst_zp);
    }
}

thread_local int32_t t_reference_threads = 0;

} // namespace

int32_t conv_reference_threads() {
    return t_reference_threads;
}

status_t conv_reference_wrapper(const void *input, const void *filter,
        const void *bias, void *output, const bool is_weights_const,
        conv_params &params) {
    (void)is_weights_const;
    const int32_t num_threads = conv_threads(params);
    t_reference_threads = num_threads;
    const conv_data_types &dt = params.dtypes;
    log_info("Conv2D Reference: Starting reference kernel execution");

    if (conv_is_int8(dt)) {
        if (dt.input == data_type_t::u8) {
            conv2d_reference_impl<uint8_t, int8_t, true>(
                    static_cast<const uint8_t *>(input),
                    static_cast<const int8_t *>(filter), bias, output, params,
                    num_threads);
        } else {
            conv2d_reference_impl<int8_t, int8_t, true>(
                    static_cast<const int8_t *>(input),
                    static_cast<const int8_t *>(filter), bias, output, params,
                    num_threads);
        }
        return status_t::success;
    }
    if (dt.input == data_type_t::f32) {
        conv2d_reference_impl<float, float, false>(
                static_cast<const float *>(input),
                static_cast<const float *>(filter), bias, output, params,
                num_threads);
        return status_t::success;
    }
    if (dt.input == data_type_t::bf16) {
        conv2d_reference_impl<bfloat16_t, bfloat16_t, false>(
                static_cast<const bfloat16_t *>(input),
                static_cast<const bfloat16_t *>(filter), bias, output, params,
                num_threads);
        return status_t::success;
    }
    log_error("Conv2D Reference: Unsupported data type");
    return status_t::failure;
}

} // namespace conv
} // namespace lowoha
} // namespace zendnnl
