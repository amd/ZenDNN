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

#ifndef MATMUL_NATIVE_FORMATS_S4_S4_DECODE_HPP
#define MATMUL_NATIVE_FORMATS_S4_S4_DECODE_HPP

#include <immintrin.h>

#include "common/zendnnl_compat.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format_desc.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The low (High false) or the high nibble plane, each nibble a weight plus
/// 8 as the pack stored it.
template <>
struct native_decode<native_decode_t::nibble_offset> {
    /// The constant of plane, in bytes.
    static constexpr char kLow = 0x0F;
    template <bool High>
    ZENDNNL_INLINE_TARGET("avx512f,avx512bw")
    static __m512i plane(__m512i bits, __m512i low) {
        // No byte shift exists: the bits a 16-bit shift brings in from the
        // next byte are masked off.
        return High ? _mm512_and_si512(_mm512_srli_epi16(bits, 4), low)
                    : _mm512_and_si512(bits, low);
    }
};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_FORMATS_S4_S4_DECODE_HPP
