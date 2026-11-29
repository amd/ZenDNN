/*******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 ******************************************************************************/

#ifndef _LOWOHA_POOLING_NATIVE_KERNEL_HPP
#define _LOWOHA_POOLING_NATIVE_KERNEL_HPP

#include "lowoha_operators/pooling/lowoha_pooling_common.hpp"
#include "lowoha_operators/pooling/lowoha_pooling_utils.hpp"

namespace zendnnl {
namespace lowoha {
namespace pooling {

/// Whether the native kernels take params: a u8 or s8 input and an output of
/// the same type, NHWC, on a CPU with AVX-512 (F, BW, VL and DQ).
bool pooling_native_supported(const pool_params &params);

/// Max or average pooling of u8 or s8 NHWC tensors. Max pooling takes the
/// largest value of the window's positions inside the input. Average pooling
/// treats the input and output as quantized with one scale and
/// params.zero_point, and the padding as real zero, as PyTorch's
/// quantize(avg_pool(dequantize(x))): each output is round_half_even((sum -
/// valid * zero_point) / count) + zero_point, saturated, sum and valid over
/// the window's positions inside the input, count those positions
/// (exclude_padding) or all of the window's (include_padding).
status_t pooling_native_wrapper(
        const void *input, void *output, const pool_params &params);

} // namespace pooling
} // namespace lowoha
} // namespace zendnnl

#endif // _LOWOHA_POOLING_NATIVE_KERNEL_HPP
