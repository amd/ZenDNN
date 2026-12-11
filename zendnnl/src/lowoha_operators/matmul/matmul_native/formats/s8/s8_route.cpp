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

#include "lowoha_operators/matmul/matmul_native/formats/s8/s8_route.hpp"

#include <cstdint>

#include "lowoha_operators/matmul/lowoha_common.hpp"
#include "lowoha_operators/matmul/lowoha_quant_layout.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/native_int8_source_route.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

bool native_s8_default_call(const matmul_params &params) {
    if (params.packing.pack_format_b != 0) return false;
    // The per-channel native epilogue reaches s32 through f32. Keep an
    // implicit raw call on the exact integer backend; an explicit native
    // selection remains authoritative.
    if (params.dtypes.dst == data_type_t::s32) return false;
    if (params.dtypes.src == data_type_t::u8
            || params.dtypes.src == data_type_t::s8)
        return true;
    return params.dynamic_quant
            && (params.dtypes.src == data_type_t::bf16
                    || params.dtypes.src == data_type_t::f32)
            && (params.dtypes.compute == data_type_t::s8
                    || params.dtypes.compute == data_type_t::u8);
}

bool native_s8_default_kernel(data_type_t src, data_type_t dst) {
    return src == data_type_t::u8 || src == data_type_t::s8
            || ((src == data_type_t::bf16 || src == data_type_t::f32)
                    && dst != data_type_t::s32 && dst != data_type_t::f16);
}

const char *native_s8_default_gap(
        const native_route_call_t &call, native_route_stage_t stage) {
    const matmul_params &params = call.params;
    const auto &qp = params.quant_params;
    switch (stage) {
        case native_route_stage_t::float_source:
            return "the default route does not compute W8A16 (an s8 weight "
                   "with a source it does not quantize) correctly";
        case native_route_stage_t::int_source: {
            if (const char *why = native_int8_source_gap(call)) return why;
            const data_type_t compute = params.dtypes.compute;
            if (qp.wei_zp.buff != nullptr
                    && (call.quantizes
                            || !quant_param_dims_are_per_tensor(
                                    qp.wei_zp.dims)))
                return "the default route does not compute a weight zero "
                       "point of more than one value, or over a source it "
                       "quantizes, correctly";
            if (call.alpha != 1.0f
                    && (qp.wei_zp.buff != nullptr || qp.src_zp.buff != nullptr
                            || (call.quantizes && compute == data_type_t::u8)))
                return "the default route does not compute zero points with "
                       "alpha correctly";
            const native_route_scales_t s = native_route_scales(call);
            if (s.wei == data_type_t::f16 || s.src == data_type_t::f16
                    || (s.wei == data_type_t::f32
                            && s.src == data_type_t::bf16))
                return kNativeRouteScaleTypesGap;
            return nullptr;
        }
        case native_route_stage_t::no_aocl: {
            if (qp.wei_scale.buff == nullptr) return nullptr;
            const int64_t w
                    = checked_quant_param_num_elements(qp.wei_scale.dims);
            const int64_t s
                    = qp.src_scale.buff != nullptr || params.dynamic_quant
                    ? checked_quant_param_num_elements(qp.src_scale.dims)
                    : 0;
            if (w > call.N && w % call.N == 0
                    && !(s > call.M && s % call.M == 0
                            && s / call.M == w / call.N))
                return "the default route of a build without AOCL-DLP does "
                       "not compute per-group weight scales without source "
                       "scales of the same groups";
            return nullptr;
        }
    }
    return nullptr;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
