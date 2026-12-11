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

#ifndef MATMUL_NATIVE_FORMATS_S8_S8_FORMAT_HPP
#define MATMUL_NATIVE_FORMATS_S8_S8_FORMAT_HPP

#include "lowoha_operators/matmul/matmul_native/common/kernel_cache.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format_desc.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The s8 format: the weight as stored, a K quad a word, then the column
/// sums of each block; its kernels apply no GGML affine term.
inline constexpr native_format_desc_t kNativeS8Format = {native_format_t::s8,
        "s8", data_type_t::s8,
        {8, INT8_VNNI_GRP, INT8_VNNI_GRP, 1, native_encode_t::copy, true},
        native_decode_t::byte_offset, 7,
        {{{~(native_type_bit(data_type_t::u8)
                   | native_type_bit(data_type_t::s8)),
                 "s8 weight with a source other than u8 / s8"}},
                native_isa_t::avx512_vnni, true, 8,
                native_grain_bit(native_grain_t::tensor)
                        | native_grain_bit(native_grain_t::channel)
                        | native_grain_bit(native_grain_t::group),
                kNativeNoLimit,
                "per-group weight scales over groups of other than "
                "whole K quads",
                kNativeNoLimit,
                "an s8 weight of K whose whole quads exceed int",
                native_place_t::caller, "weight zero points", nullptr, nullptr,
                kNativeFloatScales, false, 0},
        {false, false, native_prepack_t::u8s8}};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_FORMATS_S8_S8_FORMAT_HPP
