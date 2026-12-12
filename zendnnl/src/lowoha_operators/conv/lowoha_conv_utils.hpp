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

#ifndef _LOWOHA_CONV_UTILS_HPP
#define _LOWOHA_CONV_UTILS_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include "common/logging.hpp"
#include "common/zendnnl_global.hpp"
#include "lowoha_conv_common.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {

using namespace zendnnl::common;

/**
 * @brief Validate Conv inputs
 *
 * @param input        Input tensor pointer
 * @param filter       Filter tensor pointer
 * @param output       Output tensor pointer
 * @param params       Convolution parameters
 * @return status_t::success if valid, status_t::failure otherwise
 */
status_t validate_conv_inputs(const void *input, const void *filter,
        const void *output, conv_params &params);

/**
 * @brief Validate DepthwiseConv2D specific constraints
 *
 * Validates that the convolution parameters are correct for depthwise:
 * - groups must equal in_channels
 * - out_channels must equal in_channels * depth_multiplier
 * - depth_multiplier must be >= 1
 *
 * @param params       Convolution parameters
 * @return status_t::success if valid, status_t::failure otherwise
 */
status_t validate_depthwise_params(conv_params &params);

/**
 * @brief Validate the data types, quantization, filter layout and post-ops
 *
 * A float convolution takes f32 or bf16 input and filter of the same type, an
 * output of either, and an f32 or input-typed bias; an INT8 one
 * (conv_is_int8) takes an s8 filter, an f32 or bf16 bias, a u8, s8, f32 or
 * bf16 output, an input scale and a filter scale per tensor or per output
 * channel, an output scale for a u8 or s8 output, and no filter zero point
 * other than zero. A binary post-op needs its buffer; the native layout needs
 * the native_direct algorithm.
 *
 * @param params       Convolution parameters
 * @return status_t::success if valid, status_t::failure otherwise
 */
status_t validate_conv_types(const conv_params &params);

/**
 * @brief Value i of a scale (f32 or bf16); dflt when absent
 */
float conv_scale_value(const conv_quant_t &q, int64_t i, float dflt = 1.0f);

/**
 * @brief Value i of a zero point (s32, u8 or s8); 0 when absent
 */
int32_t conv_zp_value(const conv_quant_t &q, int64_t i = 0);

/**
 * @brief Whether a quantization parameter holds one value per output channel
 */
bool conv_quant_per_channel(const conv_quant_t &q, uint64_t out_channels);

/**
 * @brief One f32 input value quantized as conv_quantizes_input does:
 * saturate(round_half_even(x * inv) + zp) to s8 with sgn, else u8, where inv
 * is 1 / src_scale rounded to f32; NaN takes the lower bound.
 */
inline int32_t conv_quantize_value(float x, float inv, int32_t zp, bool sgn) {
    float r = x * inv;
    r = r > -1024.0f ? r : -1024.0f;
    r = r < 1024.0f ? r : 1024.0f;
    const int32_t q = static_cast<int32_t>(std::nearbyint(r)) + zp;
    return std::clamp(q, sgn ? -128 : 0, sgn ? 127 : 255);
}

/**
 * @brief The f32 input of a call that quantizes it (conv_quantizes_input),
 * quantized into dst (N x H x W x C bytes) by the call's threads; params
 * then describe a u8 or s8 input (quant.src_dt).
 *
 * @return dst, the input to run the call on
 */
const void *conv_quantize_input(
        const void *input, conv_params &params, uint8_t *dst);

/**
 * @brief The algorithm ZENDNNL_CONV_ALGO (or the JSON config) selects for a
 * call that sets none; conv_algo_t::none when neither does
 */
conv_algo_t conv_configured_algo();

/**
 * @brief The algorithm a call that sets none runs on: the configured one
 * (conv_configured_algo), else the native direct convolution, which hands
 * the calls it declines to the reference
 */
conv_algo_t conv_default_algo();

/**
 * @brief The type of a binary post-op's operand: po.dtype, else the output's
 * in an INT8 convolution (or one that quantizes its input) and the input's in
 * a float one, the type conv_direct gives an operand of none
 */
data_type_t conv_operand_dt(const conv_params &params, const conv_postop &po);

/**
 * @brief The threads a call runs on: params.num_threads, else the calling
 * task's count (effective_num_threads), which a call nested in a parallel
 * region holds apart from the process's
 */
int32_t conv_threads(const conv_params &params);

/**
 * @brief The threads the calling thread's last reference call asked of
 * OpenMP (0 before its first)
 */
int32_t conv_reference_threads();

#if ZENDNNL_DEPENDS_ONEDNN
/**
 * @brief Calls the oneDNN convolution has run on the calling thread, and
 * calls of it the calling thread handed to the reference as calls oneDNN
 * does not take; a failure, handed to the reference too, counts in neither
 */
uint64_t conv_onednn_runs();
uint64_t conv_onednn_refusals();

/// The bytes of the calling thread's scratchpad for the oneDNN runs (0:
/// none, or freed).
size_t conv_onednn_thread_scratchpad_bytes();
#endif

/**
 * @brief ZENDNNL_CONV_WEIGHT_CACHE's mode, read once: 0 (disabled), 1 (a
 * constant filter's reordered or packed copy kept out of place) or 2 (the
 * default: as 1, and the native convolution may rewrite the filter's own
 * buffer in place to its packed layout); 0 under the global kill switch
 * (ZENDNNL_CACHE_OFF or JSON global_cache_off)
 */
int32_t conv_weight_cache_mode();

/**
 * @brief Whether a constant filter's reordered or packed copy may be kept
 * between calls: conv_weight_cache_mode() of 1 or 2
 */
bool conv_weight_cache_enabled();

/**
 * @brief The weight cache mode of a call: the lower of
 * conv_weight_cache_mode() and params.weight_cache_type, at least 0
 */
int32_t conv_effective_weight_cache_type(const conv_params &params);

} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // _LOWOHA_CONV_UTILS_HPP
