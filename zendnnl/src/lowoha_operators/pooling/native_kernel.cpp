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

#include "lowoha_operators/pooling/native_kernel.hpp"

#include <algorithm>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include "common/logging.hpp"
#include "common/zendnnl_compat.hpp"
#include "lowoha_operators/common/omp_thread_control.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"

namespace zendnnl {
namespace lowoha {
namespace pooling {

namespace {

#define POOL_NATIVE_TARGET "avx512f,avx512bw,avx512vl,avx512dq"

/// The mask of the first n (at most 64) bytes.
inline __mmask64 byte_lanes(int64_t n) {
    return n >= 64 ? ~__mmask64 {0} : ((__mmask64 {1} << n) - 1);
}

struct window_t {
    int64_t y0, y1, x0, x1; ///< input rows [y0, y1), columns [x0, x1)
};

/// The input positions of output (oh, ow)'s window inside the input: empty
/// (no area) for a window all in the padding.
inline window_t window_of(const pool_params &p, int64_t oh, int64_t ow) {
    const int64_t ih = static_cast<int64_t>(oh * p.stride_h) - p.pad_top;
    const int64_t iw = static_cast<int64_t>(ow * p.stride_w) - p.pad_left;
    const int64_t H = static_cast<int64_t>(p.dims.in_height);
    const int64_t W = static_cast<int64_t>(p.dims.in_width);
    const int64_t KH = static_cast<int64_t>(p.dims.kernel_height);
    const int64_t KW = static_cast<int64_t>(p.dims.kernel_width);
    const int64_t y0 = std::max<int64_t>(ih, 0);
    const int64_t x0 = std::max<int64_t>(iw, 0);
    return {y0, std::max(y0, std::min<int64_t>(ih + KH, H)), x0,
            std::max(x0, std::min<int64_t>(iw + KW, W))};
}

/// The largest value of each channel over the window (C channels from row
/// to out); a window with no input position gives the type's least value.
template <bool Signed>
ZENDNNL_TARGET(POOL_NATIVE_TARGET)
void max_window(const uint8_t *img, int64_t W, int64_t C, const window_t &w,
        uint8_t *out) {
    for (int64_t c0 = 0; c0 < C; c0 += 64) {
        const __mmask64 m = byte_lanes(C - c0);
        __m512i acc = Signed ? _mm512_set1_epi8(-128) : _mm512_setzero_si512();
        for (int64_t y = w.y0; y < w.y1; ++y) {
            const uint8_t *row = img + (y * W) * C + c0;
            for (int64_t x = w.x0; x < w.x1; ++x) {
                const __m512i v = _mm512_maskz_loadu_epi8(m, row + x * C);
                acc = Signed ? _mm512_max_epi8(acc, v)
                             : _mm512_max_epu8(acc, v);
            }
        }
        _mm512_mask_storeu_epi8(out + c0, m, acc);
    }
}

/// The largest count of a window whose int32 sums and float quotient round
/// as the header states: 255 * count < 2^24 and the quotient's error stays
/// below 1 / (2 * count), its least distance from a half.
constexpr int64_t kExactCount = 32768;
/// Positions over which an int32 sum of bytes cannot overflow
/// (255 * 2^23 < 2^31).
constexpr int64_t kFlushPositions = int64_t {1} << 23;

/// t += s, the 16 int32 lanes of each s[v] as the int64 lanes of t[2v] and
/// t[2v + 1]; s restarts at 0.
ZENDNNL_TARGET(POOL_NATIVE_TARGET)
inline void widen(__m512i s[4], __m512i t[8]) {
    for (int v = 0; v < 4; ++v) {
        t[2 * v] = _mm512_add_epi64(
                t[2 * v], _mm512_cvtepi32_epi64(_mm512_castsi512_si256(s[v])));
        t[2 * v + 1] = _mm512_add_epi64(t[2 * v + 1],
                _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(s[v], 1)));
        s[v] = _mm512_setzero_si512();
    }
}

/// The average of each channel over the window, of count positions, as the
/// header states: the window's positions inside the input enter as value -
/// zp, the padding as 0. Wide (count past kExactCount) sums into int64 and
/// divides in double.
template <bool Signed, bool Wide>
ZENDNNL_TARGET(POOL_NATIVE_TARGET)
void avg_window(const uint8_t *img, int64_t W, int64_t C, const window_t &w,
        int64_t count, int32_t zp, uint8_t *out) {
    const int64_t valid = (w.y1 - w.y0) * (w.x1 - w.x0);
    const __m512i zpi = _mm512_set1_epi32(zp);
    for (int64_t c0 = 0; c0 < C; c0 += 64) {
        const __mmask64 m = byte_lanes(C - c0);
        __m512i s[4] = {_mm512_setzero_si512(), _mm512_setzero_si512(),
                _mm512_setzero_si512(), _mm512_setzero_si512()};
        [[maybe_unused]] __m512i t[8];
        if constexpr (Wide)
            for (int v = 0; v < 8; ++v)
                t[v] = _mm512_setzero_si512();
        [[maybe_unused]] int64_t pending = 0;
        for (int64_t y = w.y0; y < w.y1; ++y) {
            const uint8_t *row = img + (y * W) * C + c0;
            for (int64_t x = w.x0; x < w.x1; ++x) {
                const __m512i v = _mm512_maskz_loadu_epi8(m, row + x * C);
                const __m128i q0 = _mm512_castsi512_si128(v);
                const __m128i q1 = _mm512_extracti32x4_epi32(v, 1);
                const __m128i q2 = _mm512_extracti32x4_epi32(v, 2);
                const __m128i q3 = _mm512_extracti32x4_epi32(v, 3);
                if constexpr (Signed) {
                    s[0] = _mm512_add_epi32(s[0], _mm512_cvtepi8_epi32(q0));
                    s[1] = _mm512_add_epi32(s[1], _mm512_cvtepi8_epi32(q1));
                    s[2] = _mm512_add_epi32(s[2], _mm512_cvtepi8_epi32(q2));
                    s[3] = _mm512_add_epi32(s[3], _mm512_cvtepi8_epi32(q3));
                } else {
                    s[0] = _mm512_add_epi32(s[0], _mm512_cvtepu8_epi32(q0));
                    s[1] = _mm512_add_epi32(s[1], _mm512_cvtepu8_epi32(q1));
                    s[2] = _mm512_add_epi32(s[2], _mm512_cvtepu8_epi32(q2));
                    s[3] = _mm512_add_epi32(s[3], _mm512_cvtepu8_epi32(q3));
                }
                if constexpr (Wide) {
                    if (++pending == kFlushPositions) {
                        widen(s, t);
                        pending = 0;
                    }
                }
            }
        }
        // round_half_even((sum - valid * zp) / count) + zp: the conversion
        // rounds to nearest even under the default rounding mode.
        __m512i q[4];
        if constexpr (Wide) {
            widen(s, t);
            const __m512d div = _mm512_set1_pd(static_cast<double>(count));
            const __m512d valid_zp
                    = _mm512_set1_pd(static_cast<double>(valid) * zp);
            for (int v = 0; v < 4; ++v) {
                const __m512d lo = _mm512_div_pd(
                        _mm512_sub_pd(_mm512_cvtepi64_pd(t[2 * v]), valid_zp),
                        div);
                const __m512d hi = _mm512_div_pd(
                        _mm512_sub_pd(
                                _mm512_cvtepi64_pd(t[2 * v + 1]), valid_zp),
                        div);
                q[v] = _mm512_add_epi32(
                        _mm512_inserti64x4(
                                _mm512_castsi256_si512(_mm512_cvtpd_epi32(lo)),
                                _mm512_cvtpd_epi32(hi), 1),
                        zpi);
            }
        } else {
            const __m512 div = _mm512_set1_ps(static_cast<float>(count));
            const __m512i valid_zp
                    = _mm512_set1_epi32(static_cast<int32_t>(valid) * zp);
            for (int v = 0; v < 4; ++v) {
                const __m512 mean = _mm512_div_ps(
                        _mm512_cvtepi32_ps(_mm512_sub_epi32(s[v], valid_zp)),
                        div);
                q[v] = _mm512_add_epi32(_mm512_cvtps_epi32(mean), zpi);
            }
        }
        const __m512i w0 = _mm512_packs_epi32(q[0], q[1]);
        const __m512i w1 = _mm512_packs_epi32(q[2], q[3]);
        const __m512i bytes = Signed ? _mm512_packs_epi16(w0, w1)
                                     : _mm512_packus_epi16(w0, w1);
        // The packs interleave 128-bit lanes: put each vector's 16 in order.
        const __m512i order = _mm512_setr_epi32(
                0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        _mm512_mask_storeu_epi8(
                out + c0, m, _mm512_permutexvar_epi32(order, bytes));
    }
}

template <bool Signed>
void pool_all(const uint8_t *in, uint8_t *out, const pool_params &p) {
    const int64_t N = static_cast<int64_t>(p.dims.batch);
    const int64_t H = static_cast<int64_t>(p.dims.in_height);
    const int64_t W = static_cast<int64_t>(p.dims.in_width);
    const int64_t C = static_cast<int64_t>(p.dims.channels);
    const int64_t OH = static_cast<int64_t>(p.dims.out_height);
    const int64_t OW = static_cast<int64_t>(p.dims.out_width);
    const int64_t K
            = static_cast<int64_t>(p.dims.kernel_height * p.dims.kernel_width);
    const bool include_pad = p.avg_mode == avg_pooling_mode_t::include_padding;
    const int threads
            = p.num_threads > 0 ? p.num_threads : effective_num_threads();
    // Every output pixel, NHWC, so that few rows (a global pooling) split
    // their pixels too.
    const int64_t pixels = N * OH * OW;
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t px = 0; px < pixels; ++px) {
        const int64_t r = px / OW, ow = px % OW;
        const int64_t n = r / OH, oh = r % OH;
        const uint8_t *img = in + n * H * W * C;
        uint8_t *dst = out + px * C;
        const window_t w = window_of(p, oh, ow);
        if (p.is_max_pooling) {
            max_window<Signed>(img, W, C, w, dst);
        } else {
            const int64_t count = include_pad
                    ? K
                    : std::max<int64_t>(1, (w.y1 - w.y0) * (w.x1 - w.x0));
            if (count <= kExactCount)
                avg_window<Signed, false>(
                        img, W, C, w, count, p.zero_point, dst);
            else
                avg_window<Signed, true>(
                        img, W, C, w, count, p.zero_point, dst);
        }
    }
}

} // namespace

bool pooling_native_supported(const pool_params &params) {
    const data_type_t src = params.dtypes.src;
    return (src == data_type_t::u8 || src == data_type_t::s8)
            && params.dtypes.dst == src
            && std::strncmp(params.data_format, "NHWC", 4) == 0
            && matmul::native::native_hw().base_isa;
}

status_t pooling_native_wrapper(
        const void *input, void *output, const pool_params &params) {
    if (!pooling_native_supported(params)) {
        log_error(
                "Pooling: the native kernels take u8 or s8 NHWC tensors of "
                "one type");
        return status_t::failure;
    }
    const auto *in = static_cast<const uint8_t *>(input);
    auto *out = static_cast<uint8_t *>(output);
    if (params.dtypes.src == data_type_t::s8)
        pool_all<true>(in, out, params);
    else
        pool_all<false>(in, out, params);
    return status_t::success;
}

} // namespace pooling
} // namespace lowoha
} // namespace zendnnl
