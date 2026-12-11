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

#ifndef MATMUL_NATIVE_FORMATS_S8_S8_ROUTE_HPP
#define MATMUL_NATIVE_FORMATS_S8_S8_ROUTE_HPP

#include "lowoha_operators/matmul/matmul_native/common/native_format_desc.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The process default of an s8 weight: a raw call over a u8 or s8 source,
/// or over a bf16 or f32 source it quantizes to s8 or u8, into a destination
/// other than s32.
bool native_s8_default_call(const matmul_params &params);

/// The default route's kernels of an s8 weight: a u8 or s8 source, or a bf16
/// or f32 one into a destination other than s32 and f16.
bool native_s8_default_kernel(data_type_t src, data_type_t dst);

/// What the default route computes wrongly over an s8 weight: at
/// float_source any call (W8A16); at int_source the source's zero points
/// (native_int8_source_gap, formats/native_int8_source_route.hpp), a weight
/// zero point of more than one value or over a source it quantizes, zero
/// points with alpha, and f16 scales or f32 weight scales over bf16 source
/// scales; at no_aocl, the reference kernel's, per-group weight scales
/// without source scales of the same groups.
const char *native_s8_default_gap(
        const native_route_call_t &call, native_route_stage_t stage);

/// The routes of an s8 weight besides the native BRGEMM.
inline constexpr native_weight_route_t kNativeS8Route = {data_type_t::s8,
        native_format_t::s8, true, true, &native_s8_default_call,
        &native_s8_default_kernel, &native_s8_default_gap};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_FORMATS_S8_S8_ROUTE_HPP
