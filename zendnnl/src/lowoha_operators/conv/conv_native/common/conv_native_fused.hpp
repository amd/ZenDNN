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

#ifndef LOWOHA_CONV_NATIVE_FUSED_HPP
#define LOWOHA_CONV_NATIVE_FUSED_HPP

#include <cstdint>
#include <immintrin.h>
#include "common/data_types.hpp"
#include "common/zendnnl_compat.hpp"
#include "lowoha_operators/matmul/matmul_native/common/avx512_math.hpp"
#include <type_traits>

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

using zendnnl::common::data_type_t;

/// The epilogue chains the kernels finish in registers: an optional residual
/// (a binary_add operand, or with a sum post-op the output before the call),
/// entering as (r - res_zp) * res_scale; then an optional relu; then the
/// store, u8 and s8 requantized as saturate(round_half_even(y * inv_scale)
/// + zp).
///
/// The kernels take it folded (conv_fold_factors, conv_fold_chain):
/// inv_scale and the residual's zero point moved into the channels' scales
/// and bias, so that the chain is y + r * res_scale, relu, and
/// saturate(round_half_even(y) + zp) for u8 and s8.
struct conv_fused_epi_t {
    const void *res = nullptr;
    data_type_t res_dt = data_type_t::none;
    float res_scale = 1.0f;
    int32_t res_zp = 0;
    bool relu = false;
    void *dst = nullptr;
    data_type_t dst_dt = data_type_t::f32;
    float inv_scale = 1.0f;
    int32_t zp = 0;
    /// Whole 64-byte aligned rows of a bf16 output are streaming stores
    /// (conv_plan_t::stream), weakly ordered: every thread that writes them
    /// fences them (_mm_sfence) before the call returns.
    bool stream = false;
};

/// The factors folded into each channel's scale and bias: scale * inv and
/// (bias - shift) * inv.
inline void conv_fold_factors(
        const conv_fused_epi_t &f, float &inv, float &shift) {
    const bool q = f.dst_dt == data_type_t::u8 || f.dst_dt == data_type_t::s8;
    inv = q ? f.inv_scale : 1.0f;
    shift = f.res ? static_cast<float>(f.res_zp) * f.res_scale : 0.0f;
}

/// The chain of f once its factors are in the channels' scales and biases.
inline void conv_fold_chain(conv_fused_epi_t &f) {
    float inv, shift;
    conv_fold_factors(f, inv, shift);
    f.res_scale *= inv;
    f.res_zp = 0;
    f.inv_scale = 1.0f;
}

#define CONV_FUSED_TARGET "avx512f,avx512bw,avx512vl,avx512dq,fma"

/// Lanes of mask of element off of buff (dt), as f32.
ZENDNNL_INLINE_TARGET(CONV_FUSED_TARGET)
inline __m512 conv_load_f32(
        const void *buff, data_type_t dt, int64_t off, __mmask16 mask) {
    switch (dt) {
        case data_type_t::bf16:
            return matmul::native::avx512_bf16_to_f32(_mm256_maskz_loadu_epi16(
                    mask, static_cast<const uint16_t *>(buff) + off));
        case data_type_t::u8:
            return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(
                    mask, static_cast<const uint8_t *>(buff) + off)));
        case data_type_t::s8:
            return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_maskz_loadu_epi8(
                    mask, static_cast<const int8_t *>(buff) + off)));
        default:
            return _mm512_maskz_loadu_ps(
                    mask, static_cast<const float *>(buff) + off);
    }
}

/// The 16 bytes of v at dst that mask holds: a plain store when it holds
/// them all, which a masked store of every lane is slower than.
ZENDNNL_INLINE_TARGET(CONV_FUSED_TARGET)
inline void conv_store16(void *dst, __mmask16 mask, __m128i v) {
    if (mask == static_cast<__mmask16>(0xffff))
        _mm_storeu_si128(static_cast<__m128i *>(dst), v);
    else
        _mm_mask_storeu_epi8(dst, mask, v);
}

template <typename Q>
ZENDNNL_INLINE_TARGET(CONV_FUSED_TARGET)
inline void conv_store_quantized(
        Q *dst, __m512 y, float inv_scale, int32_t zp, __mmask16 mask) {
    constexpr float lo = std::is_signed<Q>::value ? -128.0f : 0.0f;
    constexpr float hi = std::is_signed<Q>::value ? 127.0f : 255.0f;
    __m512 q = _mm512_roundscale_ps(_mm512_mul_ps(y, _mm512_set1_ps(inv_scale)),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    q = _mm512_add_ps(q, _mm512_set1_ps(static_cast<float>(zp)));
    // min first: a NaN takes the upper bound, as in conv_fused_finish.
    q = _mm512_max_ps(_mm512_min_ps(q, _mm512_set1_ps(hi)), _mm512_set1_ps(lo));
    conv_store16(dst, mask, _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(q)));
}

/// Stores y as elements off .. off + 15 (lanes of mask) of dst (dt).
ZENDNNL_INLINE_TARGET(CONV_FUSED_TARGET)
inline void conv_store(void *dst, data_type_t dt, float inv_scale, int32_t zp,
        int64_t off, __m512 y, __mmask16 mask) {
    switch (dt) {
        case data_type_t::u8:
            conv_store_quantized(
                    static_cast<uint8_t *>(dst) + off, y, inv_scale, zp, mask);
            break;
        case data_type_t::s8:
            conv_store_quantized(
                    static_cast<int8_t *>(dst) + off, y, inv_scale, zp, mask);
            break;
        case data_type_t::bf16: {
            uint16_t *p = static_cast<uint16_t *>(dst) + off;
            const __m256i h = matmul::native::avx512_f32_to_bf16_rne(y);
            if (mask == static_cast<__mmask16>(0xffff))
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(p), h);
            else
                _mm256_mask_storeu_epi16(p, mask, h);
            break;
        }
        default: {
            float *p = static_cast<float *>(dst) + off;
            if (mask == static_cast<__mmask16>(0xffff))
                _mm512_storeu_ps(p, y);
            else
                _mm512_mask_storeu_ps(p, mask, y);
            break;
        }
    }
}

/// The folded chain of e (conv_fold_chain) over y, then its store at element
/// off of the output.
ZENDNNL_INLINE_TARGET(CONV_FUSED_TARGET)
inline void conv_fused_finish(
        const conv_fused_epi_t &e, int64_t off, __m512 y, __mmask16 mask) {
    if (e.res != nullptr)
        y = _mm512_fmadd_ps(conv_load_f32(e.res, e.res_dt, off, mask),
                _mm512_set1_ps(e.res_scale), y);
    if (e.relu) y = _mm512_max_ps(y, _mm512_setzero_ps());
    // Beyond 2^30 the conversion would wrap; any such value saturates.
    const __m512 big = _mm512_set1_ps(1073741824.0f);
    switch (e.dst_dt) {
        case data_type_t::u8: {
            __m512i q = _mm512_add_epi32(
                    _mm512_cvtps_epi32(_mm512_min_ps(y, big)),
                    _mm512_set1_epi32(e.zp));
            q = _mm512_max_epi32(q, _mm512_setzero_si512());
            conv_store16(static_cast<uint8_t *>(e.dst) + off, mask,
                    _mm512_cvtusepi32_epi8(q));
            break;
        }
        case data_type_t::s8: {
            y = _mm512_max_ps(_mm512_min_ps(y, big),
                    _mm512_sub_ps(_mm512_setzero_ps(), big));
            const __m512i q = _mm512_add_epi32(
                    _mm512_cvtps_epi32(y), _mm512_set1_epi32(e.zp));
            conv_store16(static_cast<int8_t *>(e.dst) + off, mask,
                    _mm512_cvtsepi32_epi8(q));
            break;
        }
        default: conv_store(e.dst, e.dst_dt, 1.0f, 0, off, y, mask); break;
    }
}

/// The mask of the first n (at most 16) lanes.
inline __mmask16 conv_lanes(int n) {
    return n >= 16 ? static_cast<__mmask16>(0xffff)
                   : static_cast<__mmask16>((1u << (n < 0 ? 0 : n)) - 1u);
}

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_FUSED_HPP
