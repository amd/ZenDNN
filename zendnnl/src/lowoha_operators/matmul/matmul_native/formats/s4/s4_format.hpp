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

#ifndef MATMUL_NATIVE_FORMATS_S4_S4_FORMAT_HPP
#define MATMUL_NATIVE_FORMATS_S4_S4_FORMAT_HPP

#include <cstdint>
#include <limits>

#include "lowoha_operators/matmul/matmul_native/common/kernel_cache.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format_desc.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// Largest group of K values over which the int32 sum of an s8 source
/// times an s4 weight is exact: |sum| <= 128 * 8 * group.
inline constexpr int kMaxSafeInt4GroupK
        = std::numeric_limits<int32_t>::max() / (128 * 8);

/// The s4 format: two nibble planes of the weight plus 8, a K octet a word;
/// weight scales in groups along K only; its group kernels (the INT4 group
/// tile and GEMV) apply a GGML format's f32 offset per group.
inline constexpr native_format_desc_t kNativeS4Format = {native_format_t::s4,
        "s4", data_type_t::s4,
        {4, INT8_VNNI_GRP, 8, 2, native_encode_t::nibble_offset, false},
        native_decode_t::nibble_offset, 3,
        {{{native_type_bit(data_type_t::u8), "a u8 source with an s4 weight"},
                 {~native_type_bit(data_type_t::s8),
                         "s4 weight with a source other than s8"}},
                native_isa_t::avx512_vnni, true, 8,
                native_grain_bit(native_grain_t::group), kNativeNoLimit,
                "an s4 weight in groups of other than whole K quads",
                {kMaxSafeInt4GroupK,
                        "an s4 weight group above the int32 "
                        "accumulation bound"},
                "an s4 weight of K whose whole octets exceed int",
                native_place_t::caller, "an s4 weight with zero points",
                "an s4 weight with a source zero point",
                "an s4 weight with weight scales other than {G, N}",
                kNativeFloatScales, true,
                native_offset_bit(native_offset_t::group_f32)},
        {true, false, native_prepack_t::none}};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_FORMATS_S4_S4_FORMAT_HPP
