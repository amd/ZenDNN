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

#include "layernorm_dynamic_quant_avx512_kernel.hpp"

#include <algorithm>
#include <limits>
#include <omp.h>
#include <vector>

#include "avx512_utils.hpp"
#include "common/bfloat16.hpp"
#include "layernorm_avx512_kernel.hpp"
#include "lowoha_operators/common/omp_thread_control.hpp"
#include "lowoha_operators/matmul/group_matmul/common/group_matmul_act_avx512.hpp"

namespace zendnnl {
namespace lowoha {
namespace normalization {

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("avx512f,avx512bw,avx512dq,avx512vl,avx512bf16,fma")
#endif

using avx512::elem_size;
using avx512::load16;
using avx512::load16_mask;
using zendnnl::common::bfloat16_t;
using zendnnl::common::data_type_t;

namespace {

constexpr float kQuantScaleFloor = 1e-10f;

inline __m512 abs_ps(__m512 value) {
    return _mm512_castsi512_ps(_mm512_and_si512(
            _mm512_castps_si512(value), _mm512_set1_epi32(0x7fffffff)));
}

inline __m512 update_finite_absmax(
        __m512 current, __m512 value, __m512 infinity) {
    const __m512 magnitude = abs_ps(value);
    const __mmask16 finite
            = _mm512_cmp_ps_mask(magnitude, infinity, _CMP_LT_OQ);
    return _mm512_mask_max_ps(current, finite, current, magnitude);
}

inline float make_symmetric_scale(float absmax) {
    absmax = std::max(absmax, kQuantScaleFloor);
    return std::max(absmax / 127.0f, kQuantScaleFloor);
}

inline void store_quant_scale(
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

// Quantizes one row of FP32 or BF16 values with a known scale. VPMOVDB keeps
// the low byte: |value| <= absmax gives |q| <= 127, and a non-finite value
// converts to INT32_MIN, whose low byte is zero.
inline void quantize_row(const void *values, data_type_t values_dt,
        int8_t *output, uint64_t size, float quant_scale) {
    const __m512 scale = _mm512_set1_ps(quant_scale);
    const size_t step = elem_size(values_dt);
    const char *const base = static_cast<const char *>(values);
    auto quantize = [&](uint64_t index, __mmask16 mask = __mmask16(0xFFFF)) {
        const void *ptr = base + index * step;
        const __m512 value = mask == __mmask16(0xFFFF)
                ? load16(ptr, values_dt)
                : load16_mask(ptr, mask, values_dt);
        return _mm512_cvtepi32_epi8(
                _mm512_cvtps_epi32(_mm512_div_ps(value, scale)));
    };
    const uint64_t vec64 = size & ~63ULL;
    uint64_t i = 0;
    for (; i < vec64; i += 64) {
        const __m128i q0 = quantize(i);
        const __m128i q1 = quantize(i + 16);
        const __m128i q2 = quantize(i + 32);
        const __m128i q3 = quantize(i + 48);
        store_4x16_s8(output + i, q0, q1, q2, q3);
    }
    for (; i + 15 < size; i += 16) {
        _mm_storeu_si128(reinterpret_cast<__m128i *>(output + i), quantize(i));
    }
    if (i < size) {
        const __mmask16 mask = static_cast<__mmask16>((1U << (size - i)) - 1);
        _mm_mask_storeu_epi8(output + i, mask, quantize(i, mask));
    }
}

// FP32 LayerNorm of one 16-lane block; the value is not rounded to BF16.
inline __m512 layer_norm_block(const int16_t *input, const void *gamma,
        const void *beta, uint64_t index, __m512 mean, __m512 inv_std,
        const norm_params &params, __mmask16 mask = __mmask16(0xFFFF)) {
    const __m512 x = mask == __mmask16(0xFFFF)
            ? load16(input + index, data_type_t::bf16)
            : load16_mask(input + index, mask, data_type_t::bf16);
    __m512 normalized;
    if (params.use_scale) {
        const size_t gamma_size = elem_size(params.gamma_dt);
        const void *gamma_ptr
                = static_cast<const char *>(gamma) + index * gamma_size;
        const __m512 gamma_value = mask == __mmask16(0xFFFF)
                ? load16(gamma_ptr, params.gamma_dt)
                : load16_mask(gamma_ptr, mask, params.gamma_dt);
        const __m512 effective_gamma = _mm512_mul_ps(gamma_value, inv_std);
        const __m512 centered = _mm512_sub_ps(x, mean);
        if (params.use_shift) {
            const size_t beta_size = elem_size(params.beta_dt);
            const void *beta_ptr
                    = static_cast<const char *>(beta) + index * beta_size;
            const __m512 beta_value = mask == __mmask16(0xFFFF)
                    ? load16(beta_ptr, params.beta_dt)
                    : load16_mask(beta_ptr, mask, params.beta_dt);
            normalized = _mm512_fmadd_ps(centered, effective_gamma, beta_value);
        } else {
            normalized = _mm512_mul_ps(centered, effective_gamma);
        }
    } else {
        normalized = _mm512_mul_ps(_mm512_sub_ps(x, mean), inv_std);
        if (params.use_shift) {
            const size_t beta_size = elem_size(params.beta_dt);
            const void *beta_ptr
                    = static_cast<const char *>(beta) + index * beta_size;
            const __m512 beta_value = mask == __mmask16(0xFFFF)
                    ? load16(beta_ptr, params.beta_dt)
                    : load16_mask(beta_ptr, mask, params.beta_dt);
            normalized = _mm512_add_ps(normalized, beta_value);
        }
    }
    return normalized;
}

void layer_norm_dynamic_quant_row(const int16_t *__restrict input,
        int8_t *__restrict output, const void *__restrict gamma,
        const void *__restrict beta, uint64_t norm_size, float inv_n,
        const norm_params &params, int64_t row_index) {
    float mean_scalar = 0.0f;
    float inv_std_scalar = 0.0f;
    layer_norm_row_mean_inv_std_avx512(input, norm_size, inv_n, params.epsilon,
            data_type_t::bf16, mean_scalar, inv_std_scalar);
    const __m512 mean = _mm512_set1_ps(mean_scalar);
    const __m512 inv_std = _mm512_set1_ps(inv_std_scalar);

    // The row scale needs the whole row, so the FP32 values wait in one
    // per-thread row (4 bytes per value, reused across calls) until it is known.
    thread_local std::vector<float> normalized_scratch;
    if (normalized_scratch.size() < norm_size)
        normalized_scratch.resize(norm_size);
    float *const scratch = normalized_scratch.data();

    const __m512 infinity
            = _mm512_set1_ps(std::numeric_limits<float>::infinity());
    __m512 max0 = _mm512_setzero_ps();
    __m512 max1 = _mm512_setzero_ps();
    __m512 max2 = _mm512_setzero_ps();
    __m512 max3 = _mm512_setzero_ps();
    const uint64_t vec64 = norm_size & ~63ULL;
    uint64_t i = 0;
    for (; i < vec64; i += 64) {
        const __m512 v0 = layer_norm_block(
                input, gamma, beta, i, mean, inv_std, params);
        const __m512 v1 = layer_norm_block(
                input, gamma, beta, i + 16, mean, inv_std, params);
        const __m512 v2 = layer_norm_block(
                input, gamma, beta, i + 32, mean, inv_std, params);
        const __m512 v3 = layer_norm_block(
                input, gamma, beta, i + 48, mean, inv_std, params);
        _mm512_storeu_ps(scratch + i, v0);
        _mm512_storeu_ps(scratch + i + 16, v1);
        _mm512_storeu_ps(scratch + i + 32, v2);
        _mm512_storeu_ps(scratch + i + 48, v3);
        max0 = update_finite_absmax(max0, v0, infinity);
        max1 = update_finite_absmax(max1, v1, infinity);
        max2 = update_finite_absmax(max2, v2, infinity);
        max3 = update_finite_absmax(max3, v3, infinity);
    }
    for (; i + 15 < norm_size; i += 16) {
        const __m512 value = layer_norm_block(
                input, gamma, beta, i, mean, inv_std, params);
        _mm512_storeu_ps(scratch + i, value);
        max0 = update_finite_absmax(max0, value, infinity);
    }
    if (i < norm_size) {
        const __mmask16 mask
                = static_cast<__mmask16>((1U << (norm_size - i)) - 1);
        const __m512 value = layer_norm_block(
                input, gamma, beta, i, mean, inv_std, params, mask);
        _mm512_mask_storeu_ps(scratch + i, mask, value);
        // Lanes past the end of the row were loaded as zero. Without a gamma
        // they normalize to -mean * inv_std, which is not part of the row and
        // must not reach the row scale.
        max0 = update_finite_absmax(
                max0, _mm512_maskz_mov_ps(mask, value), infinity);
    }
    max0 = _mm512_max_ps(_mm512_max_ps(max0, max1), _mm512_max_ps(max2, max3));
    const float scale = make_symmetric_scale(_mm512_reduce_max_ps(max0));
    quantize_row(scratch, data_type_t::f32, output, norm_size, scale);
    store_quant_scale(params.quantized_output.scale,
            params.quantized_output.scale_dt, row_index, scale);
}

template <bool kSilu>
void gated_layer_norm_dynamic_quant_row(const int16_t *__restrict input,
        int8_t *__restrict output, const int16_t *__restrict gate,
        int8_t *__restrict gate_out, int8_t *__restrict src_out,
        const void *__restrict gamma, const void *__restrict beta, float inv_n,
        const norm_params &params, int64_t row_index) {
    const uint64_t norm_size = params.norm_size;
    float mean_scalar = 0.0f;
    float inv_std_scalar = 0.0f;
    layer_norm_row_mean_inv_std_avx512(input, norm_size, inv_n, params.epsilon,
            data_type_t::bf16, mean_scalar, inv_std_scalar);
    const __m512 mean = _mm512_set1_ps(mean_scalar);
    const __m512 inv_std = _mm512_set1_ps(inv_std_scalar);
    const __m512 infinity
            = _mm512_set1_ps(std::numeric_limits<float>::infinity());

    // FP32 rows for y and act(gate) wait here until the shared row scale is
    // known. The input copy needs no scratch: it is quantized from `input`.
    const size_t segments = 1 + (gate_out != nullptr);
    thread_local std::vector<float> gated_scratch;
    if (gated_scratch.size() < segments * norm_size)
        gated_scratch.resize(segments * norm_size);
    float *const y_scratch = gated_scratch.data();
    float *const gate_scratch = gate_out ? y_scratch + norm_size : nullptr;

    __m512 absmax = _mm512_setzero_ps();
    auto process_block = [&](uint64_t i, __mmask16 mask) {
        const bool full = mask == __mmask16(0xFFFF);
        const __m512 x = full ? load16(input + i, data_type_t::bf16)
                              : load16_mask(input + i, mask, data_type_t::bf16);
        __m512 normalized = _mm512_mul_ps(_mm512_sub_ps(x, mean), inv_std);
        if (params.use_scale) {
            const size_t gamma_size = elem_size(params.gamma_dt);
            const void *gamma_ptr
                    = static_cast<const char *>(gamma) + i * gamma_size;
            const __m512 gamma_value = full
                    ? load16(gamma_ptr, params.gamma_dt)
                    : load16_mask(gamma_ptr, mask, params.gamma_dt);
            normalized = _mm512_mul_ps(normalized, gamma_value);
        }
        if (params.use_shift) {
            const size_t beta_size = elem_size(params.beta_dt);
            const void *beta_ptr
                    = static_cast<const char *>(beta) + i * beta_size;
            const __m512 beta_value = full
                    ? load16(beta_ptr, params.beta_dt)
                    : load16_mask(beta_ptr, mask, params.beta_dt);
            normalized = _mm512_add_ps(normalized, beta_value);
        }
        __m512 gate_value = full
                ? load16(gate + i, data_type_t::bf16)
                : load16_mask(gate + i, mask, data_type_t::bf16);
        if constexpr (kSilu) {
            gate_value = zendnnl::lowoha::matmul::group_matmul_act_avx512::
                    silu_avx512(gate_value);
        }

        const __m512 y = _mm512_mul_ps(gate_value, normalized);
        if (full)
            _mm512_storeu_ps(y_scratch + i, y);
        else
            _mm512_mask_storeu_ps(y_scratch + i, mask, y);
        absmax = update_finite_absmax(absmax, y, infinity);

        if (gate_scratch) {
            if (full)
                _mm512_storeu_ps(gate_scratch + i, gate_value);
            else
                _mm512_mask_storeu_ps(gate_scratch + i, mask, gate_value);
            absmax = update_finite_absmax(absmax, gate_value, infinity);
        }
        if (src_out) absmax = update_finite_absmax(absmax, x, infinity);
    };

    uint64_t i = 0;
    for (; i + 16 <= norm_size; i += 16)
        process_block(i, __mmask16(0xFFFF));
    if (i < norm_size) {
        process_block(i, static_cast<__mmask16>((1U << (norm_size - i)) - 1));
    }

    const float scale = make_symmetric_scale(_mm512_reduce_max_ps(absmax));
    quantize_row(y_scratch, data_type_t::f32, output, norm_size, scale);
    if (gate_out) {
        quantize_row(
                gate_scratch, data_type_t::f32, gate_out, norm_size, scale);
    }
    if (src_out)
        quantize_row(input, data_type_t::bf16, src_out, norm_size, scale);
    store_quant_scale(params.quantized_output.scale,
            params.quantized_output.scale_dt, row_index, scale);
}

template <bool kSilu>
status_t gated_layer_norm_dynamic_quant_avx512(const void *input, void *output,
        const void *gamma, const void *beta, const norm_params &params) {
    const uint64_t norm_size = params.norm_size;
    const float inv_n = 1.0f / static_cast<float>(norm_size);
    const gated_norm_params &gp = params.gated;
    auto stride = [norm_size](uint64_t s) { return s ? s : norm_size; };
    const uint64_t src_stride = stride(params.src_stride);
    const uint64_t dst_stride = stride(params.dst_stride);
    const uint64_t gate_stride = stride(gp.gate_stride);
    const uint64_t gate_out_stride = stride(gp.gate_out_stride);
    const uint64_t src_out_stride = stride(gp.src_out_stride);
    const int64_t batch = static_cast<int64_t>(params.batch);

#pragma omp parallel for schedule(static) if (batch > 1) \
        num_threads(zendnnl::lowoha::effective_num_threads())
    for (int64_t b = 0; b < batch; ++b) {
        const uint64_t row = static_cast<uint64_t>(b);
        gated_layer_norm_dynamic_quant_row<kSilu>(
                static_cast<const int16_t *>(input) + row * src_stride,
                static_cast<int8_t *>(output) + row * dst_stride,
                static_cast<const int16_t *>(gp.gate) + row * gate_stride,
                gp.gate_out ? static_cast<int8_t *>(gp.gate_out)
                                + row * gate_out_stride
                            : nullptr,
                gp.src_out ? static_cast<int8_t *>(gp.src_out)
                                + row * src_out_stride
                           : nullptr,
                gamma, beta, inv_n, params, b);
    }
    return status_t::success;
}

} // namespace

status_t layer_norm_dynamic_quant_avx512(const void *input, void *output,
        const void *gamma, const void *beta, norm_params &params) {
    if (params.norm_type == norm_type_t::FUSED_GATED_LAYER_NORM) {
        return params.gated.gate_silu
                ? gated_layer_norm_dynamic_quant_avx512<true>(
                          input, output, gamma, beta, params)
                : gated_layer_norm_dynamic_quant_avx512<false>(
                          input, output, gamma, beta, params);
    }

    const uint64_t norm_size = params.norm_size;
    const int64_t batch = static_cast<int64_t>(params.batch);
    const float inv_n = 1.0f / static_cast<float>(norm_size);
    auto row_loop = [&](int64_t row) {
        const uint64_t offset = static_cast<uint64_t>(row) * norm_size;
        layer_norm_dynamic_quant_row(
                static_cast<const int16_t *>(input) + offset,
                static_cast<int8_t *>(output) + offset, gamma, beta, norm_size,
                inv_n, params, row);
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
