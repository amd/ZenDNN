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

#ifndef MATMUL_NATIVE_FORMATS_S4_S4_ROUTE_HPP
#define MATMUL_NATIVE_FORMATS_S4_S4_ROUTE_HPP

#include "lowoha_operators/matmul/matmul_native/common/native_format_desc.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The process default of an s4 weight: a raw DA8W4 call, W4A8 by
/// is_w4a8_config or a static one over an s8 source without source scales,
/// source or weight zero points, with weight scales, into bf16 or f32.
bool native_s4_default_call(const matmul_params &params);

/// The default route's kernels of an s4 weight: a bf16 or s8 source into an
/// f32 or bf16 destination.
bool native_s4_default_kernel(data_type_t src, data_type_t dst);

/// What the default route computes wrongly over an s4 weight: at
/// float_source f16 weight scales and a weight zero point; at int_source the
/// source's zero points (native_int8_source_gap,
/// formats/native_int8_source_route.hpp) and f32 weight scales over bf16
/// source scales or bf16 ones over f32.
const char *native_s4_default_gap(
        const native_route_call_t &call, native_route_stage_t stage);

/// The default route's kernels of a u4 weight: a bf16 source into an f32 or
/// bf16 destination.
bool native_u4_default_kernel(data_type_t src, data_type_t dst);

/// What the default route computes wrongly over a u4 weight: at
/// float_source f16 weight scales.
const char *native_u4_default_gap(
        const native_route_call_t &call, native_route_stage_t stage);

/// The routes of an s4 weight besides the native BRGEMM.
inline constexpr native_weight_route_t kNativeS4Route = {data_type_t::s4,
        native_format_t::s4, true, true, &native_s4_default_call,
        &native_s4_default_kernel, &native_s4_default_gap};

/// The routes of a u4 weight, which no native compute family multiplies: its
/// nibbles keep the s4 layout (native_storage_weight_dtype) and its
/// instruction set, for a prepack the default route converts; no process
/// default.
inline constexpr native_weight_route_t kNativeU4Route
        = {data_type_t::u4, native_format_t::s4, true, false, nullptr,
                &native_u4_default_kernel, &native_u4_default_gap};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_FORMATS_S4_S4_ROUTE_HPP
