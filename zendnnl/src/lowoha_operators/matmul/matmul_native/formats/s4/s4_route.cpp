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

#include "lowoha_operators/matmul/matmul_native/formats/s4/s4_route.hpp"

#include "lowoha_operators/matmul/lowoha_common.hpp"
#include "lowoha_operators/matmul/lowoha_matmul_utils.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/native_int8_source_route.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

namespace {

/// The default route's kernels of a 4-bit weight's bf16 source, and of an s4
/// weight's s8 one.
bool nibble_default_kernel(data_type_t src, data_type_t dst, bool s8_source) {
    return (src == data_type_t::bf16 || (s8_source && src == data_type_t::s8))
            && (dst == data_type_t::f32 || dst == data_type_t::bf16);
}

/// Over a source the default route takes as a float, a 4-bit weight's f16
/// weight scales.
const char *f16_scales_gap(const native_route_call_t &call) {
    const auto &qp = call.params.quant_params;
    if (qp.wei_scale.buff != nullptr && qp.wei_scale.dt == data_type_t::f16)
        return "the default route does not compute W4A16 with f16 weight "
               "scales correctly";
    return nullptr;
}

} // namespace

bool native_s4_default_call(const matmul_params &params) {
    // GGML Q4 normalization remains an explicitly selected native path. The
    // automatic INT4 compute route is DA8W4 only.
    if (params.packing.pack_format_b != 0) return false;
    if (is_w4a8_config(params)) return true;
    // Static DA8W4 permits an omitted source scale. Selection must happen
    // before prepare_direct_call materializes its per-row ones.
    return params.dtypes.src == data_type_t::s8
            && params.dtypes.compute == data_type_t::s8
            && (params.dtypes.dst == data_type_t::bf16
                    || params.dtypes.dst == data_type_t::f32)
            && !params.dynamic_quant
            && params.quant_params.src_scale.buff == nullptr
            && params.quant_params.src_zp.buff == nullptr
            && params.quant_params.wei_zp.buff == nullptr
            && has_quant_scale_metadata(params.quant_params.wei_scale);
}

bool native_s4_default_kernel(data_type_t src, data_type_t dst) {
    return nibble_default_kernel(src, dst, true);
}

const char *native_s4_default_gap(
        const native_route_call_t &call, native_route_stage_t stage) {
    switch (stage) {
        case native_route_stage_t::float_source:
            if (const char *why = f16_scales_gap(call)) return why;
            if (call.params.quant_params.wei_zp.buff != nullptr)
                return "the default route does not compute W4A16 with a zero "
                       "point of its s4 weight correctly";
            return nullptr;
        case native_route_stage_t::int_source: {
            if (const char *why = native_int8_source_gap(call)) return why;
            const native_route_scales_t s = native_route_scales(call);
            if ((s.wei == data_type_t::f32 && s.src == data_type_t::bf16)
                    || (s.wei == data_type_t::bf16
                            && s.src == data_type_t::f32))
                return kNativeRouteScaleTypesGap;
            return nullptr;
        }
        case native_route_stage_t::no_aocl: return nullptr;
    }
    return nullptr;
}

bool native_u4_default_kernel(data_type_t src, data_type_t dst) {
    return nibble_default_kernel(src, dst, false);
}

const char *native_u4_default_gap(
        const native_route_call_t &call, native_route_stage_t stage) {
    return stage == native_route_stage_t::float_source ? f16_scales_gap(call)
                                                       : nullptr;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
