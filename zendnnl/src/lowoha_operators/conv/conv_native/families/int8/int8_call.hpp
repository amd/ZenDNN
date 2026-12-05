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

#ifndef LOWOHA_CONV_NATIVE_FAMILIES_INT8_CALL_HPP
#define LOWOHA_CONV_NATIVE_FAMILIES_INT8_CALL_HPP

#include "lowoha_operators/conv/conv_native/conv_native_call.hpp"
#include "lowoha_operators/conv/lowoha_conv_utils.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

/// An INT8 call's quantization: the input's scale and zero point, and the
/// weight scales (per tensor, or per output channel) the threads read.
inline void conv_int8_quantization(
        const conv_params &params, conv_exec_args_t &args) {
    const conv_quantization_params_t &q = params.quant;
    args.src_scale = conv_scale_value(q.src_scale, 0);
    args.src_zp = conv_zp_value(q.src_zp);
    args.ch.wei_scale = q.wei_scale.buff;
    args.ch.wei_scale_dt = q.wei_scale.dt;
    args.ch.wei_per_channel
            = conv_quant_per_channel(q.wei_scale, params.dims.out_channels);
}

/// An INT8 call's bias, its type not given: f32.
inline data_type_t conv_int8_bias_dt(const conv_params &) {
    return data_type_t::f32;
}

constexpr conv_family_call_t conv_int8_call() {
    return {conv_family_t::int8, &conv_int8_quantization, &conv_int8_bias_dt};
}

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_FAMILIES_INT8_CALL_HPP
