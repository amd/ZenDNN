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

#ifndef LOWOHA_CONV_NATIVE_FAMILIES_BF16_CALL_HPP
#define LOWOHA_CONV_NATIVE_FAMILIES_BF16_CALL_HPP

#include "lowoha_operators/conv/conv_native/conv_native_call.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

/// A BF16 call's bias, its type not given: the input's.
inline data_type_t conv_bf16_bias_dt(const conv_params &params) {
    return params.dtypes.input;
}

/// A BF16 call quantizes nothing.
constexpr conv_family_call_t conv_bf16_call() {
    return {conv_family_t::bf16, nullptr, &conv_bf16_bias_dt};
}

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_FAMILIES_BF16_CALL_HPP
