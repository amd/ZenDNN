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

#ifndef _LOWOHA_CONV_HPP
#define _LOWOHA_CONV_HPP

#include <cmath>
#include <cstring>
#include <string>
#include "common/zendnnl_api.hpp"
#include "lowoha_conv_utils.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {

/**
 * @brief Execute convolution with automatic kernel selection
 *
 * Performs: output = conv(input, filter) + bias + post-ops
 *
 * @param input            Input tensor [N, H, W, C] (NHWC format)
 * @param filter           Filter tensor of params.weight_layout: hwio
 *                         [KH, KW, C_in, C_out] (the default), oihw or ohwi;
 *                         grouped, hwio [G][KH][KW][C_in / G][C_out / G],
 *                         oihw [C_out][C_in / G][KH][KW] or ohwi
 *                         [C_out][KH][KW][C_in / G]; depthwise, hwio
 *                         [KH][KW][C_in][multiplier], or oihw and ohwi
 *                         [C_out][KH][KW]
 * @param bias             Optional bias [C_out]
 * @param output           Output tensor [N, H_out, W_out, C_out]
 * @param is_weights_const Flag indicating if weights are constant (enables
 *                         caching, at params.weight_cache_type capped by
 *                         ZENDNNL_CONV_WEIGHT_CACHE: at 2, a filter whose
 *                         buffer holds its packed layout,
 *                         params.wei_buffer_capacity_bytes, is rewritten in
 *                         place by the native direct convolution)
 * @param params           Convolution parameters; params.algo is left as the
 *                         caller set it (the API log names the algorithm the
 *                         call resolves, the profile line also the one that
 *                         ran: ran=9 for a call the native convolution or
 *                         oneDNN hands to the reference)
 *
 * @return status_t::success; status_t::failure for an invalid call or a
 *         failed kernel; status_t::unimplemented for a call over a natively
 *         packed filter (weight_layout native) that the native direct
 *         convolution declines, which no other algorithm can run
 */
ZENDNNL_API status_t conv_direct(const void *input, // [N, H, W, C]
        const void *filter, // [KH, KW, C_in, C_out]
        const void *bias, // [C_out] or nullptr
        void *output, // [N, H_out, W_out, C_out]
        const bool
                is_weights_const, // Enable weight caching for constant filters
        conv_params &params);

/**
 * @brief Bytes of the native packed filter of a convolution
 *
 * The filter conv_native_prepack writes for the convolution of params (its
 * data types and dims): a call of the same types and dims, with
 * `weight_layout` native and `algo` native_direct, reads it as its filter.
 * @return The bytes, or 0 for data types other than bf16 or u8 / s8 over s8
 */
ZENDNNL_API size_t conv_native_packed_bytes(const conv_params &params);

/**
 * @brief Packs a filter for the native direct convolution
 * @param filter The filter, of params.weight_layout (hwio, oihw or ohwi) and
 *               params.dtypes.filter
 * @param dst    conv_native_packed_bytes(params) bytes, preferably 64-byte
 *               aligned
 * @return status_t::success, or status_t::failure where
 *         conv_native_packed_bytes(params) is 0 or a buffer is null
 */
ZENDNNL_API status_t conv_native_prepack(
        const void *filter, void *dst, const conv_params &params);

/**
 * @brief The native direct convolution's plan of a convolution
 * @return Its [CONV.NATIVE] line, without running the convolution; the
 *         reason after "declined:" for a call the native convolution does not
 *         take; empty for data types or dims of no packed filter
 */
ZENDNNL_API std::string conv_native_plan_line(const conv_params &params);

/**
 * @brief Drops the native direct convolution's cached packed filters, and
 * the input buffers each thread keeps between calls
 *
 * A constant filter (`is_weights_const`) is packed once and found again by
 * its address, filter layout, data types and dims while 8 words of 8 bytes,
 * sampled evenly over the filter, hash as they did when it was packed. A
 * filter whose other bytes change at the same address keeps its old pack:
 * call this after changing a constant filter in place, or pass
 * is_weights_const = false for a filter that changes. A call running
 * meanwhile keeps the pack it took. Each calling thread keeps the largest
 * staged input and quantized f32 input it has used (one past 256 MiB until
 * its next call that needs less); a thread releases them at its next call
 * after this (or at its exit).
 */
ZENDNNL_API void clear_conv_native_weight_caches();

/**
 * @brief Drops the oneDNN convolution's reordered constant filters and its
 * primitives, and the raw filters rebuilt out of filters packed in place
 *
 * A constant filter (`is_weights_const`) is reordered once and found again
 * by its address and description: call this after changing one in place. A
 * call running meanwhile keeps what it took. The raw filter that the other
 * algorithms read for a constant filter whose buffer a native call packed
 * in place (weight cache mode 1 or 2) is rebuilt once and kept at its
 * address until this call, which oneDNN's reorder of it is keyed by: this
 * call waits for the calls still reading such a filter, then drops
 * oneDNN's reorders and frees the filters. oneDNN's runs also keep one
 * scratchpad per calling thread, as large as the largest a run on it took:
 * this call frees the calling thread's, and another thread's is freed when
 * that thread ends. The oneDNN part is a no-op when ZenDNNL is built
 * without oneDNN (`ZENDNNL_DEPENDS_ONEDNN=0`).
 */
ZENDNNL_API void clear_conv_onednn_weight_caches();

/**
 * @brief Kernel dispatcher - selects appropriate backend
 *
 * @param input            Input tensor data
 * @param filter           Filter tensor data
 * @param bias             Bias tensor data (optional)
 * @param output           Output tensor data
 * @param is_weights_const Flag indicating if weights are constant
 * @param params           Convolution parameters
 * @return status_t::success or status_t::failure
 */
status_t conv_kernel_wrapper(const void *input, const void *filter,
        const void *bias, void *output, const bool is_weights_const,
        conv_params &params);

} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // _LOWOHA_CONV_HPP
