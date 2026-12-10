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

#ifndef MATMUL_NATIVE_BRGEMM_KERNEL_NATIVE_DECODE_HPP
#define MATMUL_NATIVE_BRGEMM_KERNEL_NATIVE_DECODE_HPP

#include <cassert>
#include <cstdint>

#include <immintrin.h>

#include "common/zendnnl_compat.hpp"
#include "lowoha_operators/matmul/matmul_native/common/avx512_math.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// 16 weight scales of type S (f32, bf16 or f16) at p as f32; exact.
template <native_scale_t S>
ZENDNNL_TARGET("avx512f")
inline __m512 native_scales_as_f32(const char *p) {
    static_assert(S == native_scale_t::f32 || S == native_scale_t::bf16
                    || S == native_scale_t::f16,
            "a scale type the loader decodes");
    if constexpr (S == native_scale_t::f32) {
        return _mm512_loadu_ps(reinterpret_cast<const float *>(p));
    } else {
        const __m256i h
                = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
        if constexpr (S == native_scale_t::bf16)
            return avx512_bf16_to_f32(h);
        else
            return _mm512_cvtph_ps(h);
    }
}

/// 16 weight scales of type s (bf16 or f16) in h as f32; exact.
ZENDNNL_INLINE_TARGET("avx512f")
inline __m512 native_halves_as_f32(__m256i h, native_scale_t s) {
    switch (s) {
        case native_scale_t::bf16: return avx512_bf16_to_f32(h);
        case native_scale_t::f32:
        case native_scale_t::f16:
        case native_scale_t::none: break;
    }
    assert(s == native_scale_t::f16);
    return _mm512_cvtph_ps(h);
}

/// native_scales_as_f32 of scale type s, which the call picks.
ZENDNNL_TARGET("avx512f")
inline __m512 native_scales_as_f32(const char *p, native_scale_t s) {
    switch (s) {
        case native_scale_t::f32:
            return native_scales_as_f32<native_scale_t::f32>(p);
        case native_scale_t::f16:
        case native_scale_t::bf16:
        case native_scale_t::none: break;
    }
    return native_halves_as_f32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)), s);
}

/// The decode of format F's kernels.
template <native_format_t F>
using native_decode_of = native_decode<native_format(F).decode>;

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

// The modules' decodes, defined after the scale loaders: the kernels'
// objects keep the order of their functions, and so their code keeps its
// placement, which alone moves the kernels' timing.
#include "lowoha_operators/matmul/matmul_native/formats/native_decodes.hpp"

#endif // MATMUL_NATIVE_BRGEMM_KERNEL_NATIVE_DECODE_HPP
