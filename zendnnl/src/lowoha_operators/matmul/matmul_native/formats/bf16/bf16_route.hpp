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

#ifndef MATMUL_NATIVE_FORMATS_BF16_BF16_ROUTE_HPP
#define MATMUL_NATIVE_FORMATS_BF16_BF16_ROUTE_HPP

#include "lowoha_operators/matmul/matmul_native/common/native_format_desc.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The process default of a bf16 weight: a call over a bf16 source.
bool native_bf16_default_call(const matmul_params &params);

/// The default route's kernels of a bf16 weight: a bf16 source into an f32 or
/// bf16 destination.
bool native_bf16_default_kernel(data_type_t src, data_type_t dst);

/// The routes of a bf16 weight besides the native BRGEMM.
inline constexpr native_weight_route_t kNativeBf16Route = {data_type_t::bf16,
        native_format_t::bf16, false, false, &native_bf16_default_call,
        &native_bf16_default_kernel, nullptr};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_FORMATS_BF16_BF16_ROUTE_HPP
