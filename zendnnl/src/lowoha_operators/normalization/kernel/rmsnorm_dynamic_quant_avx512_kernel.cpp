/********************************************************************************
# * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# *
# * Licensed under the Apache License, Version 2.0 (the "License");
# * you may not use this file except in compliance with the License.
# * You may obtain a copy of the License at
# *
# *     http://www.apache.org/licenses/LICENSE-2.0
# *
# * Unless required by applicable law or agreed to in writing, software
# * distributed under the License is distributed on an "AS IS" BASIS,
# * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# * See the License for the specific language governing permissions and
# * limitations under the License.
# *******************************************************************************/

#include "rmsnorm_dynamic_quant_avx512_kernel.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <omp.h>

#include "avx512_utils.hpp"
#include "common/bfloat16.hpp"
#include "lowoha_operators/common/omp_thread_control.hpp"

namespace zendnnl {
namespace lowoha {
namespace normalization {

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("avx512f,avx512bw,avx512dq,avx512vl,avx512bf16,fma")
#endif

using avx512::load16;
using avx512::load16_mask;
using zendnnl::common::bfloat16_t;
using zendnnl::common::data_type_t;

namespace {

constexpr float kQuantScaleFloor = 1e-10f;
constexpr float kS8PositiveMax = 127.0f;

inline __m512 abs_ps(__m512 value) {
    const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
    return _mm512_castsi512_ps(
            _mm512_and_si512(_mm512_castps_si512(value), abs_mask));
}

inline __m512 update_finite_absmax(
        __m512 current, __m512 value, __m512 infinity) {
    const __m512 magnitude = abs_ps(value);
    const __mmask16 finite
            = _mm512_cmp_ps_mask(magnitude, infinity, _CMP_LT_OQ);
    return _mm512_mask_max_ps(current, finite, current, magnitude);
}

// x * gamma for one 16-lane block; x itself when the norm has no gamma.
inline __m512 apply_gamma(__m512 x, const void *gamma, uint64_t index,
        bool use_scale, data_type_t gamma_dt, __mmask16 mask = 0xffff) {
    if (!use_scale) return x;
    const size_t gamma_size
            = gamma_dt == data_type_t::f32 ? sizeof(float) : sizeof(uint16_t);
    const void *gptr = static_cast<const uint8_t *>(gamma) + index * gamma_size;
    const __m512 g = mask == 0xffff ? load16(gptr, gamma_dt)
                                    : load16_mask(gptr, mask, gamma_dt);
    return _mm512_mul_ps(x, g);
}

// One 16-lane block of the statistics pass. Adds the squares to `sum` and
// returns the values the norm is applied to.
//   RMSNorm:         the BF16 input.
//   FusedAddRMSNorm: input + residual. The sum is written back as the new BF16
//                    residual; the statistics use the FP32 sum and the norm
//                    uses the stored BF16 residual, as in the BF16-output
//                    kernel.
inline __m512 load_norm_source(const int16_t *input, int16_t *residual,
        uint64_t index, bool fused_add, __m512 &sum, __mmask16 mask = 0xffff) {
    const bool full = mask == 0xffff;
    const __m512 x = full ? load16(input + index, data_type_t::bf16)
                          : load16_mask(input + index, mask, data_type_t::bf16);
    if (!fused_add) {
        sum = _mm512_fmadd_ps(x, x, sum);
        return x;
    }
    const __m512 r = full
            ? load16(residual + index, data_type_t::bf16)
            : load16_mask(residual + index, mask, data_type_t::bf16);
    const __m512 updated = _mm512_add_ps(x, r);
    sum = _mm512_fmadd_ps(updated, updated, sum);
    const __m256i stored = (__m256i)_mm512_cvtneps_pbh(updated);
    if (full) {
        _mm256_storeu_si256(
                reinterpret_cast<__m256i *>(residual + index), stored);
    } else {
        _mm256_mask_storeu_epi16(residual + index, mask, stored);
    }
    return _mm512_castsi512_ps(
            _mm512_slli_epi32(_mm512_cvtepu16_epi32(stored), 16));
}

inline float make_symmetric_scale(float absmax) {
    absmax = std::max(absmax, kQuantScaleFloor);
    return std::max(absmax / kS8PositiveMax, kQuantScaleFloor);
}

inline void store_scale(
        void *scales, data_type_t scale_dt, int64_t row, float scale) {
    if (scale_dt == data_type_t::f32) {
        static_cast<float *>(scales)[row] = scale;
    } else {
        static_cast<int16_t *>(scales)[row]
                = bfloat16_t::f32_to_bf16_val(scale);
    }
}

inline void store_4x16_s8(
        int8_t *output, __m128i q0, __m128i q1, __m128i q2, __m128i q3) {
    __m512i packed = _mm512_castsi128_si512(q0);
    packed = _mm512_inserti32x4(packed, q1, 1);
    packed = _mm512_inserti32x4(packed, q2, 2);
    packed = _mm512_inserti32x4(packed, q3, 3);
    _mm512_storeu_si512(output, packed);
}

// Largest finite |(x * gamma) * inv_rms| of one row, element by element. Only
// used when the product of the row maximum and inv_rms is not finite.
float finite_absmax_by_element(const int16_t *source, const void *gamma,
        uint64_t norm_size, float inv_rms, bool use_scale,
        data_type_t gamma_dt) {
    const __m512 inv = _mm512_set1_ps(inv_rms);
    const __m512 infinity
            = _mm512_set1_ps(std::numeric_limits<float>::infinity());
    __m512 absmax = _mm512_setzero_ps();
    uint64_t i = 0;
    for (; i + 15 < norm_size; i += 16) {
        const __m512 x = load16(source + i, data_type_t::bf16);
        const __m512 y = _mm512_mul_ps(
                apply_gamma(x, gamma, i, use_scale, gamma_dt), inv);
        absmax = update_finite_absmax(absmax, y, infinity);
    }
    if (i < norm_size) {
        const __mmask16 mask
                = static_cast<__mmask16>((1U << (norm_size - i)) - 1);
        const __m512 x = load16_mask(source + i, mask, data_type_t::bf16);
        const __m512 y = _mm512_mul_ps(
                apply_gamma(x, gamma, i, use_scale, gamma_dt, mask), inv);
        absmax = update_finite_absmax(absmax, y, infinity);
    }
    return _mm512_reduce_max_ps(absmax);
}

// Two passes over the row; the normalized value stays in FP32 registers and is
// never rounded to BF16 or written to memory.
//
//   y_i = (x_i * gamma_i) * inv_rms
//   s   = max_i |y_i| / 127
//   q_i = nearbyint(y_i / s)
//
// inv_rms is a positive row constant and FP32 multiplication by it is
// monotonic, so max_i |y_i| equals (max_i |x_i * gamma_i|) * inv_rms exactly.
// The statistics pass therefore also reduces |x_i * gamma_i|, and the row
// scale is known before the single normalize-and-quantize pass.
void rms_norm_dynamic_quant_row(const int16_t *__restrict input,
        int8_t *__restrict output, int16_t *__restrict residual,
        const void *__restrict gamma, uint64_t norm_size, float inv_n,
        float epsilon, bool use_scale, data_type_t gamma_dt, bool fused_add,
        void *scales, data_type_t scale_dt, int64_t row_index) {
    const __m512 infinity
            = _mm512_set1_ps(std::numeric_limits<float>::infinity());
    __m512 sum0 = _mm512_setzero_ps();
    __m512 sum1 = _mm512_setzero_ps();
    __m512 sum2 = _mm512_setzero_ps();
    __m512 sum3 = _mm512_setzero_ps();
    __m512 max0 = _mm512_setzero_ps();
    __m512 max1 = _mm512_setzero_ps();
    __m512 max2 = _mm512_setzero_ps();
    __m512 max3 = _mm512_setzero_ps();

    // ---- Pass 1: residual update, sum of squares, max |x * gamma| ----
    uint64_t i = 0;
    const uint64_t vec64 = norm_size & ~63ULL;
    for (; i < vec64; i += 64) {
        const __m512 x0 = load_norm_source(input, residual, i, fused_add, sum0);
        const __m512 x1
                = load_norm_source(input, residual, i + 16, fused_add, sum1);
        const __m512 x2
                = load_norm_source(input, residual, i + 32, fused_add, sum2);
        const __m512 x3
                = load_norm_source(input, residual, i + 48, fused_add, sum3);
        max0 = update_finite_absmax(
                max0, apply_gamma(x0, gamma, i, use_scale, gamma_dt), infinity);
        max1 = update_finite_absmax(max1,
                apply_gamma(x1, gamma, i + 16, use_scale, gamma_dt), infinity);
        max2 = update_finite_absmax(max2,
                apply_gamma(x2, gamma, i + 32, use_scale, gamma_dt), infinity);
        max3 = update_finite_absmax(max3,
                apply_gamma(x3, gamma, i + 48, use_scale, gamma_dt), infinity);
    }
    for (; i + 15 < norm_size; i += 16) {
        const __m512 x = load_norm_source(input, residual, i, fused_add, sum0);
        max0 = update_finite_absmax(
                max0, apply_gamma(x, gamma, i, use_scale, gamma_dt), infinity);
    }
    if (i < norm_size) {
        const __mmask16 mask
                = static_cast<__mmask16>((1U << (norm_size - i)) - 1);
        const __m512 x
                = load_norm_source(input, residual, i, fused_add, sum0, mask);
        max0 = update_finite_absmax(max0,
                apply_gamma(x, gamma, i, use_scale, gamma_dt, mask), infinity);
    }

    sum0 = _mm512_add_ps(_mm512_add_ps(sum0, sum1), _mm512_add_ps(sum2, sum3));
    const float inv_rms
            = 1.0f / std::sqrt(_mm512_reduce_add_ps(sum0) * inv_n + epsilon);
    const int16_t *source = fused_add ? residual : input;

    max0 = _mm512_max_ps(_mm512_max_ps(max0, max1), _mm512_max_ps(max2, max3));
    float absmax = _mm512_reduce_max_ps(max0) * inv_rms;
    if (!std::isfinite(absmax)) {
        // inv_rms is not finite, or the largest element overflows FP32 once
        // normalized. Non-finite values must not set the scale.
        absmax = finite_absmax_by_element(
                source, gamma, norm_size, inv_rms, use_scale, gamma_dt);
    }
    const float quant_scale = make_symmetric_scale(absmax);

    // ---- Pass 2: normalize and quantize ----
    // VPMOVDB keeps the low byte: |y| <= absmax gives |q| <= 127, and a
    // non-finite y converts to INT32_MIN, whose low byte is zero.
    const __m512 inv = _mm512_set1_ps(inv_rms);
    const __m512 scale = _mm512_set1_ps(quant_scale);
    auto quantize = [&](uint64_t index, __mmask16 mask = 0xffff) {
        const __m512 x = mask == 0xffff
                ? load16(source + index, data_type_t::bf16)
                : load16_mask(source + index, mask, data_type_t::bf16);
        const __m512 y = _mm512_mul_ps(
                apply_gamma(x, gamma, index, use_scale, gamma_dt, mask), inv);
        return _mm512_cvtepi32_epi8(
                _mm512_cvtps_epi32(_mm512_div_ps(y, scale)));
    };
    i = 0;
    for (; i < vec64; i += 64) {
        const __m128i q0 = quantize(i);
        const __m128i q1 = quantize(i + 16);
        const __m128i q2 = quantize(i + 32);
        const __m128i q3 = quantize(i + 48);
        store_4x16_s8(output + i, q0, q1, q2, q3);
    }
    for (; i + 15 < norm_size; i += 16) {
        _mm_storeu_si128(reinterpret_cast<__m128i *>(output + i), quantize(i));
    }
    if (i < norm_size) {
        const __mmask16 mask
                = static_cast<__mmask16>((1U << (norm_size - i)) - 1);
        _mm_mask_storeu_epi8(output + i, mask, quantize(i, mask));
    }

    store_scale(scales, scale_dt, row_index, quant_scale);
}

} // namespace

status_t rms_norm_dynamic_quant_avx512(const void *input, void *output,
        void *residual, const void *gamma, norm_params &params) {
    const uint64_t norm_size = params.norm_size;
    const int64_t batch = static_cast<int64_t>(params.batch);
    const float inv_n = 1.0f / static_cast<float>(norm_size);
    const bool fused_add = params.norm_type == norm_type_t::FUSED_ADD_RMS_NORM;

    auto row_loop = [&](int64_t row) {
        const uint64_t offset = static_cast<uint64_t>(row) * norm_size;
        rms_norm_dynamic_quant_row(static_cast<const int16_t *>(input) + offset,
                static_cast<int8_t *>(output) + offset,
                fused_add ? static_cast<int16_t *>(residual) + offset : nullptr,
                gamma, norm_size, inv_n, params.epsilon, params.use_scale,
                params.gamma_dt, fused_add, params.quantized_output.scale,
                params.quantized_output.scale_dt, row);
    };

    if (batch <= 1) {
        for (int64_t row = 0; row < batch; ++row)
            row_loop(row);
    } else {
#pragma omp parallel for schedule(static) \
        num_threads(zendnnl::lowoha::effective_num_threads())
        for (int64_t row = 0; row < batch; ++row)
            row_loop(row);
    }
    return status_t::success;
}

} // namespace normalization
} // namespace lowoha
} // namespace zendnnl
