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

#include "lowoha_operators/matmul/matmul_native/formats/native_int8_source_route.hpp"

#include "lowoha_operators/matmul/lowoha_common.hpp"
#include "lowoha_operators/matmul/lowoha_quant_layout.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

const char *native_int8_source_gap(const native_route_call_t &call) {
    const auto &qp = call.params.quant_params;
    const data_type_t compute = call.params.dtypes.compute;
    if (call.quantizes && qp.src_zp.buff != nullptr
            && compute == data_type_t::s8)
        return "the default route does not compute a source quantized to "
               "s8 with a source zero point correctly";
    if (call.quantizes && compute == data_type_t::u8
            && quant_param_tensor_or_batched_row_values(qp.src_zp.dims, call.M)
                    > 1)
        return "the default route does not compute a source quantized to "
               "u8 with a zero point per row correctly";
    return nullptr;
}

native_route_scales_t native_route_scales(const native_route_call_t &call) {
    const auto &qp = call.params.quant_params;
    native_route_scales_t s;
    s.wei = qp.wei_scale.buff != nullptr ? qp.wei_scale.dt : data_type_t::none;
    s.src = qp.src_scale.buff != nullptr || call.quantizes ? qp.src_scale.dt
                                                           : data_type_t::none;
    return s;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
