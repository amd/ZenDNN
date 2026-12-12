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

#include "lowoha_operators/conv/conv_native/kernel/conv_native_kernels.hpp"

#include <array>
#include <cstring>
#include <immintrin.h>
#include <utility>
#include "common/zendnnl_compat.hpp"
#include "lowoha_operators/conv/lowoha_conv_utils.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

namespace {

// Pins an accumulator in its register after each update: without it the
// scheduler hoists later rows' broadcasts and the large tiles spill their
// accumulators to the stack every K step.
#if defined(_MSC_VER) && !defined(__clang__)
#define CONV_ACC_BARRIER(acc)
#define CONV_UNROLL(n)
#else
#define CONV_ACC_BARRIER(acc) asm("" : "+v"(acc))
#define CONV_PRAGMA(text) _Pragma(#text)
#define CONV_UNROLL(n) CONV_PRAGMA(GCC unroll n)
#endif

/// Independent accumulator sets of a tile of mr rows by nv vectors over
/// which K splits, so that enough dot-product chains are in flight:
/// mr * nv * sets.
constexpr int kernel_sets(int mr, int nv) {
    return mr * nv <= 2 ? 4 : (mr * nv <= 4 ? 2 : 1);
}

/// The u8 or s8 store of a full 64-channel row: four vectors of int32
/// (zero point added) saturated and packed into one 64-byte store.
template <bool Signed>
ZENDNNL_INLINE_TARGET(CONV_FUSED_TARGET)
inline void store_packed64(void *dst, const __m512i (&q)[4]) {
    const __m512i w0 = _mm512_packs_epi32(q[0], q[1]);
    const __m512i w1 = _mm512_packs_epi32(q[2], q[3]);
    const __m512i bytes
            = Signed ? _mm512_packs_epi16(w0, w1) : _mm512_packus_epi16(w0, w1);
    // The packs work per 128-bit lane: lane i holds the i-th four values of
    // each of the four vectors; this puts each vector's 16 values in order.
    const __m512i order = _mm512_setr_epi32(
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    _mm512_storeu_si512(dst, _mm512_permutexvar_epi32(order, bytes));
}

/// The fused chain of a full, 64-byte aligned row of 64 u8 or s8 channels
/// at element off: as conv_fused_finish, one packed store.
ZENDNNL_INLINE_TARGET(CONV_FUSED_TARGET)
inline void finish_packed64(
        const conv_fused_epi_t &e, int64_t off, const __m512 (&y)[4]) {
    const __m512 big = _mm512_set1_ps(1073741824.0f);
    const __m512i zp = _mm512_set1_epi32(e.zp);
    const bool sgn = e.dst_dt == data_type_t::s8;
    __m512i q[4];
    CONV_UNROLL(4)
    for (int v = 0; v < 4; ++v) {
        __m512 r = y[v];
        if (e.res != nullptr)
            r = _mm512_fmadd_ps(conv_load_f32(e.res, e.res_dt, off + 16 * v,
                                        static_cast<__mmask16>(0xffff)),
                    _mm512_set1_ps(e.res_scale), r);
        if (e.relu) r = _mm512_max_ps(r, _mm512_setzero_ps());
        r = _mm512_min_ps(r, big);
        if (sgn) r = _mm512_max_ps(r, _mm512_sub_ps(_mm512_setzero_ps(), big));
        q[v] = _mm512_add_epi32(_mm512_cvtps_epi32(r), zp);
    }
    uint8_t *dst = static_cast<uint8_t *>(e.dst) + off;
    if (sgn)
        store_packed64<true>(dst, q);
    else
        store_packed64<false>(dst, q);
}

/// The fused chain of a whole row of NV vectors of a bf16 output at element
/// off, as conv_fused_finish converts them, in 64-byte stores: streaming
/// ones for stream (a 64-byte aligned row).
template <int NV>
ZENDNNL_INLINE_TARGET(CONV_FUSED_TARGET)
inline void finish_bf16_row(const conv_fused_epi_t &e, int64_t off,
        const __m512 (&y)[NV], bool stream) {
    uint16_t *dst = static_cast<uint16_t *>(e.dst) + off;
    CONV_UNROLL(2)
    for (int v = 0; v < NV; v += 2) {
        __m256i h[2];
        for (int k = 0; k < 2; ++k) {
            __m512 r = y[v + k];
            if (e.res != nullptr)
                r = _mm512_fmadd_ps(
                        conv_load_f32(e.res, e.res_dt, off + 16 * (v + k),
                                static_cast<__mmask16>(0xffff)),
                        _mm512_set1_ps(e.res_scale), r);
            if (e.relu) r = _mm512_max_ps(r, _mm512_setzero_ps());
            h[k] = matmul::native::avx512_f32_to_bf16_rne(r);
        }
        const __m512i bits
                = _mm512_inserti64x4(_mm512_castsi256_si512(h[0]), h[1], 1);
        if (stream)
            _mm512_stream_si512(
                    reinterpret_cast<__m512i *>(dst + 16 * v), bits);
        else
            _mm512_storeu_si512(dst + 16 * v, bits);
    }
}

/// Row m of a finished tile: its nv vectors through out.
template <int NV>
ZENDNNL_INLINE_TARGET(CONV_FUSED_TARGET)
inline void emit_row(const conv_tile_out_t &out, int m, const __m512 (&y)[NV]) {
    if (out.fused == nullptr) {
        CONV_UNROLL(4)
        for (int v = 0; v < NV; ++v)
            _mm512_storeu_ps(out.C + m * out.ldc + 16 * v, y[v]);
        return;
    }
    const int64_t px = out.pix != nullptr ? out.pix[m] : out.pix0 + m;
    if (px < 0) return;
    const int64_t off = px * out.ldd + out.col0;
    const conv_fused_epi_t &e = *out.fused;
    if constexpr (NV == 2 || NV == 4) {
        if (e.dst_dt == data_type_t::bf16 && out.ncols == 16 * NV) {
            const bool aligned
                    = (reinterpret_cast<uintptr_t>(
                               static_cast<const uint16_t *>(e.dst) + off)
                              & 63)
                    == 0;
            finish_bf16_row<NV>(e, off, y, e.stream && aligned);
            return;
        }
    }
    if constexpr (NV == 4) {
        const bool bytes
                = e.dst_dt == data_type_t::u8 || e.dst_dt == data_type_t::s8;
        if (bytes && out.ncols == 64
                && (reinterpret_cast<uintptr_t>(
                            static_cast<const uint8_t *>(e.dst) + off)
                           & 63)
                        == 0) {
            finish_packed64(e, off, y);
            return;
        }
    }
    CONV_UNROLL(4)
    for (int v = 0; v < NV; ++v)
        if (out.ncols > 16 * v)
            conv_fused_finish(
                    e, off + 16 * v, y[v], conv_lanes(out.ncols - 16 * v));
}

/// The int8 dot products of K quad q of one tap into acc: the vectors of
/// the tile's first block at b, of its second (nv 4) at b2.
template <int MR, int NV, bool Signed>
ZENDNNL_INLINE_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,fma")
inline void int8_quad(__m512i (&acc)[MR][NV], const uint8_t *a, size_t lda,
        const int8_t *b, const int8_t *b2, __m512i flip) {
    __m512i bv[NV];
    bv[0] = _mm512_loadu_si512(b);
    bv[1] = _mm512_loadu_si512(b + 64);
    if constexpr (NV == 4) {
        bv[2] = _mm512_loadu_si512(b2);
        bv[3] = _mm512_loadu_si512(b2 + 64);
    }
    CONV_UNROLL(12)
    for (int m = 0; m < MR; ++m) {
        int32_t quad;
        std::memcpy(&quad, a + m * lda, sizeof(quad));
        __m512i av = _mm512_set1_epi32(quad);
        if constexpr (Signed) av = _mm512_xor_si512(av, flip);
        CONV_UNROLL(4)
        for (int v = 0; v < NV; ++v) {
            acc[m][v] = _mm512_dpbusd_epi32(acc[m][v], av, bv[v]);
            CONV_ACC_BARRIER(acc[m][v]);
        }
    }
}

/// The finish of rows row0 .. row0 + MR - 1 of k's run from their int32
/// sums acc: y = f32(acc - zp * col_sum) * scale + bias, one FMA, through
/// k.out.
template <int MR, int NV>
ZENDNNL_INLINE_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,fma")
inline void int8_finish(
        const conv_int8_kargs_t &k, int row0, const __m512i (&acc)[MR][NV]) {
    const __m512i zp = _mm512_set1_epi32(k.zp);
    __m512i zcs[NV];
    __m512 scale[NV], bias[NV];
    CONV_UNROLL(4)
    for (int v = 0; v < NV; ++v) {
        const int32_t *cs = v < 2 ? k.col_sum : k.col_sum2;
        zcs[v] = _mm512_mullo_epi32(zp, _mm512_loadu_si512(cs + 16 * (v % 2)));
        scale[v] = _mm512_loadu_ps(k.scale + 16 * v);
        bias[v] = k.bias ? _mm512_loadu_ps(k.bias + 16 * v)
                         : _mm512_setzero_ps();
    }
    CONV_UNROLL(12)
    for (int m = 0; m < MR; ++m) {
        __m512 y[NV];
        CONV_UNROLL(4)
        for (int v = 0; v < NV; ++v)
            y[v] = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[m][v], zcs[v])),
                    scale[v], bias[v]);
        emit_row<NV>(k.out, row0 + m, y);
    }
}

/// Rows row0 .. row0 + MR - 1 of k's run.
template <int MR, int NV, bool Signed>
ZENDNNL_INLINE_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,fma")
inline void int8_tile(const conv_int8_kargs_t &k, int row0) {
    constexpr int kSets = kernel_sets(MR, NV);
    __m512i acc[kSets][MR][NV];
    CONV_UNROLL(4)
    for (int s = 0; s < kSets; ++s) {
        CONV_UNROLL(12)
        for (int m = 0; m < MR; ++m) {
            CONV_UNROLL(4)
            for (int v = 0; v < NV; ++v)
                acc[s][m][v] = _mm512_setzero_si512();
        }
    }
    const __m512i flip = _mm512_set1_epi32(static_cast<int>(0x80808080u));
    const size_t lda = static_cast<size_t>(k.lda);
    const int64_t b_second = k.b_second;
    const int k_quads = k.k_quads;
    const int k_main = k_quads - k_quads % kSets;
    const int ntaps = k.ntaps;
    const int64_t a_shift = k.a_shift + static_cast<int64_t>(row0) * k.lda;
    for (int t = 0; t < ntaps; ++t) {
        const uint8_t *a = k.a[t] + a_shift;
        const int8_t *b = k.b[t] + k.b_shift;
        const int8_t *b2 = b + b_second;
        int q = 0;
        for (; q < k_main; q += kSets) {
            CONV_UNROLL(4)
            for (int s = 0; s < kSets; ++s)
                int8_quad<MR, NV, Signed>(acc[s], a + (q + s) * 4, lda,
                        b + static_cast<size_t>(q + s) * 128,
                        b2 + static_cast<size_t>(q + s) * 128, flip);
        }
        for (; q < k_quads; ++q)
            int8_quad<MR, NV, Signed>(acc[0], a + q * 4, lda,
                    b + static_cast<size_t>(q) * 128,
                    b2 + static_cast<size_t>(q) * 128, flip);
    }
    CONV_UNROLL(4)
    for (int s = 1; s < kSets; ++s) {
        CONV_UNROLL(12)
        for (int m = 0; m < MR; ++m) {
            CONV_UNROLL(4)
            for (int v = 0; v < NV; ++v)
                acc[0][m][v] = _mm512_add_epi32(acc[0][m][v], acc[s][m][v]);
        }
    }
    int8_finish<MR, NV>(k, row0, acc[0]);
}

template <int MR, int NV, bool Signed>
ZENDNNL_TARGET_NOINLINE("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,fma")
void conv_int8_kernel(const conv_int8_kargs_t &k) {
    // ceil(m / MR) tiles: the first m - nt * (MR - 1) of MR rows, the rest
    // of MR - 1 (MR the run's conv_run_mr).
    const int nt = (k.m + MR - 1) / MR;
    const int tall = k.m - nt * (MR - 1);
    int row = 0;
    for (int i = 0; i < nt; ++i) {
        if (i < tall) {
            int8_tile<MR, NV, Signed>(k, row);
            row += MR;
        } else if constexpr (MR > 1) {
            int8_tile<MR - 1, NV, Signed>(k, row);
            row += MR - 1;
        }
    }
}

/// The bf16 dot products of K pair p of one tap into acc: the vectors of
/// the tile's first block at b, of its second (nv 4) at b2.
template <int MR, int NV>
ZENDNNL_INLINE_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")
inline void bf16_pair(__m512 (&acc)[MR][NV], const uint16_t *a, size_t lda,
        const uint16_t *b, const uint16_t *b2) {
    __m512bh bv[NV];
    bv[0] = (__m512bh)_mm512_loadu_si512(b);
    bv[1] = (__m512bh)_mm512_loadu_si512(b + 32);
    if constexpr (NV == 4) {
        bv[2] = (__m512bh)_mm512_loadu_si512(b2);
        bv[3] = (__m512bh)_mm512_loadu_si512(b2 + 32);
    }
    CONV_UNROLL(12)
    for (int m = 0; m < MR; ++m) {
        int32_t pair;
        std::memcpy(&pair, a + m * lda, sizeof(pair));
        const __m512bh av = (__m512bh)_mm512_set1_epi32(pair);
        CONV_UNROLL(4)
        for (int v = 0; v < NV; ++v) {
            acc[m][v] = _mm512_dpbf16_ps(acc[m][v], av, bv[v]);
            CONV_ACC_BARRIER(acc[m][v]);
        }
    }
}

/// The finish of rows row0 .. row0 + MR - 1 of k's run from their f32 sums
/// acc: y = acc + bias (bias optional), through k.out.
template <int MR, int NV>
ZENDNNL_INLINE_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")
inline void bf16_finish(
        const conv_bf16_kargs_t &k, int row0, const __m512 (&acc)[MR][NV]) {
    __m512 bias[NV];
    CONV_UNROLL(4)
    for (int v = 0; v < NV; ++v)
        bias[v] = k.bias ? _mm512_loadu_ps(k.bias + 16 * v)
                         : _mm512_setzero_ps();
    CONV_UNROLL(12)
    for (int m = 0; m < MR; ++m) {
        __m512 y[NV];
        CONV_UNROLL(4)
        for (int v = 0; v < NV; ++v)
            y[v] = k.bias ? _mm512_add_ps(acc[m][v], bias[v]) : acc[m][v];
        emit_row<NV>(k.out, row0 + m, y);
    }
}

/// Rows row0 .. row0 + MR - 1 of k's run.
template <int MR, int NV>
ZENDNNL_INLINE_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")
inline void bf16_tile(const conv_bf16_kargs_t &k, int row0) {
    constexpr int kSets = kernel_sets(MR, NV);
    __m512 acc[kSets][MR][NV];
    CONV_UNROLL(4)
    for (int s = 0; s < kSets; ++s) {
        CONV_UNROLL(12)
        for (int m = 0; m < MR; ++m) {
            CONV_UNROLL(4)
            for (int v = 0; v < NV; ++v)
                acc[s][m][v] = _mm512_setzero_ps();
        }
    }
    const size_t lda = static_cast<size_t>(k.lda);
    const int64_t b_second = k.b_second;
    const int k_pairs = k.k_pairs;
    const int k_main = k_pairs - k_pairs % kSets;
    const int ntaps = k.ntaps;
    const int64_t a_shift = k.a_shift + static_cast<int64_t>(row0) * k.lda;
    for (int t = 0; t < ntaps; ++t) {
        const uint16_t *a = k.a[t] + a_shift;
        const uint16_t *b = k.b[t] + k.b_shift;
        const uint16_t *b2 = b + b_second;
        int p = 0;
        for (; p < k_main; p += kSets) {
            CONV_UNROLL(4)
            for (int s = 0; s < kSets; ++s)
                bf16_pair<MR, NV>(acc[s], a + (p + s) * 2, lda,
                        b + static_cast<size_t>(p + s) * 64,
                        b2 + static_cast<size_t>(p + s) * 64);
        }
        for (; p < k_pairs; ++p)
            bf16_pair<MR, NV>(acc[0], a + p * 2, lda,
                    b + static_cast<size_t>(p) * 64,
                    b2 + static_cast<size_t>(p) * 64);
    }
    CONV_UNROLL(4)
    for (int s = 1; s < kSets; ++s) {
        CONV_UNROLL(12)
        for (int m = 0; m < MR; ++m) {
            CONV_UNROLL(4)
            for (int v = 0; v < NV; ++v)
                acc[0][m][v] = _mm512_add_ps(acc[0][m][v], acc[s][m][v]);
        }
    }
    bf16_finish<MR, NV>(k, row0, acc[0]);
}

template <int MR, int NV>
ZENDNNL_TARGET_NOINLINE("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")
void conv_bf16_kernel(const conv_bf16_kargs_t &k) {
    const int nt = (k.m + MR - 1) / MR;
    const int tall = k.m - nt * (MR - 1);
    int row = 0;
    for (int i = 0; i < nt; ++i) {
        if (i < tall) {
            bf16_tile<MR, NV>(k, row);
            row += MR;
        } else if constexpr (MR > 1) {
            bf16_tile<MR - 1, NV>(k, row);
            row += MR - 1;
        }
    }
}

/// The finish of k's run from int32 sums, row m's at rows + m * ld, as
/// int8_tile finishes its accumulators.
template <int NV>
ZENDNNL_TARGET_NOINLINE("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,fma")
void int8_finish_rows(
        const conv_int8_kargs_t &k, const int32_t *rows, int64_t ld) {
    for (int m = 0; m < k.m; ++m) {
        __m512i acc[1][NV];
        CONV_UNROLL(4)
        for (int v = 0; v < NV; ++v)
            acc[0][v] = _mm512_loadu_si512(rows + m * ld + 16 * v);
        int8_finish<1, NV>(k, m, acc);
    }
}

/// The finish of k's run from f32 sums, row m's at rows + m * ld, as
/// bf16_tile finishes its accumulators.
template <int NV>
ZENDNNL_TARGET_NOINLINE("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")
void bf16_finish_rows(
        const conv_bf16_kargs_t &k, const float *rows, int64_t ld) {
    for (int m = 0; m < k.m; ++m) {
        __m512 acc[1][NV];
        CONV_UNROLL(4)
        for (int v = 0; v < NV; ++v)
            acc[0][v] = _mm512_loadu_ps(rows + m * ld + 16 * v);
        bf16_finish<1, NV>(k, m, acc);
    }
}

template <int NV, bool Signed, int... I>
constexpr std::array<conv_int8_kernel_fn_t, sizeof...(I)> int8_table(
        std::integer_sequence<int, I...>) {
    return {&conv_int8_kernel<I + 1, NV, Signed>...};
}

template <int NV, int... I>
constexpr std::array<conv_bf16_kernel_fn_t, sizeof...(I)> bf16_table(
        std::integer_sequence<int, I...>) {
    return {&conv_bf16_kernel<I + 1, NV>...};
}

constexpr auto kInt8U8
        = int8_table<2, false>(std::make_integer_sequence<int, kConvMaxMr> {});
constexpr auto kInt8S8
        = int8_table<2, true>(std::make_integer_sequence<int, kConvMaxMr> {});
constexpr auto kInt8U8Wide = int8_table<4, false>(
        std::make_integer_sequence<int, kConvMaxMrWide> {});
constexpr auto kInt8S8Wide = int8_table<4, true>(
        std::make_integer_sequence<int, kConvMaxMrWide> {});
constexpr auto kBf16
        = bf16_table<2>(std::make_integer_sequence<int, kConvMaxMr> {});
constexpr auto kBf16Wide
        = bf16_table<4>(std::make_integer_sequence<int, kConvMaxMrWide> {});

/// 16 f32 values times inv, rounded half to even, plus zp: int32 within
/// [-1024 + zp, 1024 + zp], which the saturating packs take to the type, as
/// conv_quantize_value.
ZENDNNL_INLINE_TARGET(CONV_FUSED_TARGET)
inline __m512i quantize16(const float *x, __m512 inv, __m512i zp) {
    const __m512 lim = _mm512_set1_ps(1024.0f);
    __m512 r = _mm512_mul_ps(_mm512_loadu_ps(x), inv);
    // max first: a NaN takes the bound.
    r = _mm512_min_ps(
            _mm512_max_ps(r, _mm512_sub_ps(_mm512_setzero_ps(), lim)), lim);
    return _mm512_add_epi32(_mm512_cvtps_epi32(r), zp);
}

template <bool Signed>
ZENDNNL_INLINE_TARGET(CONV_FUSED_TARGET)
inline void quantize_rgb(const float *src, int64_t pixels, uint8_t *dst,
        float inv_f, int32_t zp_i) {
    const __m512 inv = _mm512_set1_ps(inv_f);
    const __m512i zp = _mm512_set1_epi32(zp_i);
    // Output vector j holds pixels 4j .. 4j + 3: lane 4i + c (c < 3) value
    // 12j + 3i + c of the 48, from vectors j0 = (12j) / 16 and j0 + 1; lanes
    // 4i + 3 the zero point.
    alignas(64) static constexpr int32_t kIdx[4][16] = {
            {0, 1, 2, 0, 3, 4, 5, 0, 6, 7, 8, 0, 9, 10, 11, 0},
            {12, 13, 14, 0, 15, 16, 17, 0, 18, 19, 20, 0, 21, 22, 23, 0},
            {8, 9, 10, 0, 11, 12, 13, 0, 14, 15, 16, 0, 17, 18, 19, 0},
            {4, 5, 6, 0, 7, 8, 9, 0, 10, 11, 12, 0, 13, 14, 15, 0}};
    constexpr int kSrc[4] = {0, 0, 1, 2};
    int64_t x = 0;
    for (; x + 16 <= pixels; x += 16) {
        const float *s = src + x * 3;
        const __m512i v[4] = {quantize16(s, inv, zp),
                quantize16(s + 16, inv, zp), quantize16(s + 32, inv, zp), zp};
        __m512i o[4];
        CONV_UNROLL(4)
        for (int j = 0; j < 4; ++j) {
            const __m512i idx = _mm512_load_si512(kIdx[j]);
            o[j] = _mm512_mask_blend_epi32(static_cast<__mmask16>(0x8888),
                    _mm512_permutex2var_epi32(v[kSrc[j]], idx, v[kSrc[j] + 1]),
                    zp);
        }
        store_packed64<Signed>(dst + x * 4, o);
    }
    for (; x < pixels; ++x) {
        for (int c = 0; c < 3; ++c)
            dst[x * 4 + c] = static_cast<uint8_t>(
                    conv_quantize_value(src[x * 3 + c], inv_f, zp_i, Signed));
        dst[x * 4 + 3] = static_cast<uint8_t>(zp_i);
    }
}

} // namespace

ZENDNNL_TARGET(CONV_FUSED_TARGET)
void conv_quantize_pixels(const float *src, int64_t pixels, int ic, int cp,
        uint8_t *dst, float inv, int32_t zp, bool sgn) {
    if (ic == 3 && cp == 4) {
        if (sgn)
            quantize_rgb<true>(src, pixels, dst, inv, zp);
        else
            quantize_rgb<false>(src, pixels, dst, inv, zp);
        return;
    }
    for (int64_t x = 0; x < pixels; ++x) {
        for (int c = 0; c < ic; ++c)
            dst[x * cp + c] = static_cast<uint8_t>(
                    conv_quantize_value(src[x * ic + c], inv, zp, sgn));
        for (int c = ic; c < cp; ++c)
            dst[x * cp + c] = static_cast<uint8_t>(zp);
    }
}

conv_int8_kernel_fn_t select_conv_int8_kernel(int mr, int nr, bool src_signed) {
    if (nr == 64) {
        if (mr < 1 || mr > kConvMaxMrWide) return nullptr;
        return (src_signed ? kInt8S8Wide : kInt8U8Wide)[mr - 1];
    }
    if (nr != 32 || mr < 1 || mr > kConvMaxMr) return nullptr;
    return (src_signed ? kInt8S8 : kInt8U8)[mr - 1];
}

conv_bf16_kernel_fn_t select_conv_bf16_kernel(int mr, int nr) {
    if (nr == 64) {
        if (mr < 1 || mr > kConvMaxMrWide) return nullptr;
        return kBf16Wide[mr - 1];
    }
    if (nr != 32 || mr < 1 || mr > kConvMaxMr) return nullptr;
    return kBf16[mr - 1];
}

bool conv_int8_finish_rows(const conv_int8_kargs_t &k, int nr,
        const int32_t *rows, int64_t ld_rows) {
    if (nr == 64)
        int8_finish_rows<4>(k, rows, ld_rows);
    else if (nr == 32)
        int8_finish_rows<2>(k, rows, ld_rows);
    else
        return false;
    return true;
}

bool conv_bf16_finish_rows(const conv_bf16_kargs_t &k, int nr,
        const float *rows, int64_t ld_rows) {
    if (nr == 64)
        bf16_finish_rows<4>(k, rows, ld_rows);
    else if (nr == 32)
        bf16_finish_rows<2>(k, rows, ld_rows);
    else
        return false;
    return true;
}

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl
