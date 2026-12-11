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

#ifndef MATMUL_NATIVE_FORMATS_F16_F16_FORMAT_HPP
#define MATMUL_NATIVE_FORMATS_F16_F16_FORMAT_HPP

#include "lowoha_operators/matmul/matmul_native/common/native_format_desc.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The f16 format: the weight as stored, a K value a word.
inline constexpr native_format_desc_t kNativeF16Format = {native_format_t::f16,
        "f16", data_type_t::f16, {16, 2, 1, 1, native_encode_t::copy, false},
        native_decode_t::none, 0,
        {{{~native_type_bit(data_type_t::f16),
                 "f16 weight with a non-f16 source"}},
                native_isa_t::base, false, 16, 0,
                {kMaxNativeF16K,
                        "an f16 weight of K whose steps of 16 exceed "
                        "int"},
                nullptr, kNativeNoLimit, nullptr, native_place_t::caller,
                nullptr, nullptr, nullptr, 0, false, 0},
        {true, true, native_prepack_t::none}};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_FORMATS_F16_F16_FORMAT_HPP
