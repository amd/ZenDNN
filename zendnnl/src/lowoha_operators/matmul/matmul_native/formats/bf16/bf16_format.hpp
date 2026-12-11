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

#ifndef MATMUL_NATIVE_FORMATS_BF16_BF16_FORMAT_HPP
#define MATMUL_NATIVE_FORMATS_BF16_BF16_FORMAT_HPP

#include "lowoha_operators/matmul/matmul_native/common/kernel_cache.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format_desc.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The bf16 format: the weight as stored, a K pair a word.
inline constexpr native_format_desc_t kNativeBf16Format = {
        native_format_t::bf16, "bf16", data_type_t::bf16,
        {16, VNNI_PAIR * 2, VNNI_PAIR, 1, native_encode_t::copy, false},
        native_decode_t::none, 0,
        {{{~native_type_bit(data_type_t::bf16),
                 "bf16 weight with a non-bf16 source"}},
                native_isa_t::avx512_bf16, false, 16, 0,
                {kMaxNativeBf16K,
                        "a bf16 weight of K past the bf16 kernels' "
                        "int offsets"},
                nullptr, kNativeNoLimit, nullptr, native_place_t::caller,
                nullptr, nullptr, nullptr, 0, false, 0},
        {true, true, native_prepack_t::bf16}};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_FORMATS_BF16_BF16_FORMAT_HPP
