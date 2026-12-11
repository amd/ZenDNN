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

#ifndef MATMUL_NATIVE_FORMATS_NATIVE_INT8_SOURCE_ROUTE_HPP
#define MATMUL_NATIVE_FORMATS_NATIVE_INT8_SOURCE_ROUTE_HPP

#include "lowoha_operators/matmul/matmul_native/common/native_format_desc.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

// The rules of the default route over an INT8 source, which the gaps of the
// weight types over INT8 sources read (native_weight_route_t::default_gap of
// the s8 and the s4 modules).

/// What the default route computes wrongly over an INT8 source: a source it
/// quantizes to s8 with a source zero point, or to u8 with a zero point per
/// row; null otherwise.
const char *native_int8_source_gap(const native_route_call_t &call);

/// The types of the weight and the source scales the default route reads of
/// a call over an INT8 source: none where the call has none, the source
/// scale's where the route quantizes the source.
struct native_route_scales_t {
    data_type_t wei;
    data_type_t src;
};
native_route_scales_t native_route_scales(const native_route_call_t &call);

/// Why the default route computes scales of the types native_route_scales
/// gives wrongly, where a weight's gap says so.
inline constexpr const char *kNativeRouteScaleTypesGap
        = "the default route does not compute these weight and source "
          "scale types correctly";

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_FORMATS_NATIVE_INT8_SOURCE_ROUTE_HPP
