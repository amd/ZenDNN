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

#ifndef MATMUL_NATIVE_COMMON_NATIVE_ENCODE_HPP
#define MATMUL_NATIVE_COMMON_NATIVE_ENCODE_HPP

#include <cstdint>

#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The pack's writing of a weight's elements into the layout's words of a
/// format of encode E (native_geometry_t::encode), the counterpart of the
/// kernels' native_decode<D>: a new encode adds its policy here and its
/// writer to the pack.
template <native_encode_t E>
struct native_encode;

/// The elements as the weight stores them, in words of k_per_word K values.
template <>
struct native_encode<native_encode_t::copy> {
    /// Bits a stored element adds to the weight's: none.
    static constexpr uint8_t kOffset = 0;
};

/// Two's-complement nibbles plus 8, in two planes: byte q of a word holds K
/// value q of the word in its low nibble and k_per_word / 2 + q in its high
/// nibble.  A zero byte of the weight is the layout's zero, 0x88.
template <>
struct native_encode<native_encode_t::nibble_offset> {
    /// The offset of a nibble, and of both nibbles of a byte.
    static constexpr uint8_t kOffset = 0x08;
    static constexpr uint8_t kByteOffset = kOffset | (kOffset << 4);
    /// The byte of the two's-complement nibbles lo (low plane) and hi (high
    /// plane), of which the low 4 bits count (a sign-extended nibble is
    /// the same nibble).
    static constexpr uint8_t byte(uint8_t lo, uint8_t hi) {
        return static_cast<uint8_t>(
                ((lo & 0x0F) ^ kOffset) | (((hi & 0x0F) ^ kOffset) << 4));
    }
};

/// The encode of format F's pack.
template <native_format_t F>
using native_encode_of = native_encode<native_format(F).geometry.encode>;

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_COMMON_NATIVE_ENCODE_HPP
