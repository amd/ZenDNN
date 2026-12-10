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

#ifndef MATMUL_NATIVE_FORMATS_S8_S8_DECODE_HPP
#define MATMUL_NATIVE_FORMATS_S8_S8_DECODE_HPP

#include <cstdint>

#include <immintrin.h>

#include "common/zendnnl_compat.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format_desc.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// Each byte the weight plus 128: the unsigned operand of a dot product with
/// an s8 source.
template <>
struct native_decode<native_decode_t::byte_offset> {
    /// The constant of bytes, in 32-bit lanes.
    static constexpr int32_t kFlip = static_cast<int32_t>(0x80808080u);
    ZENDNNL_INLINE_TARGET("avx512f")
    static __m512i bytes(__m512i bits, __m512i flip) {
        return _mm512_xor_si512(bits, flip);
    }
};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_FORMATS_S8_S8_DECODE_HPP
