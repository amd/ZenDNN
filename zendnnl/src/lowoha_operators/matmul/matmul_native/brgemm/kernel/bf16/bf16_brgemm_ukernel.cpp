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

#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/bf16/bf16_brgemm_ukernel.hpp"
#include "common/zendnnl_compat.hpp"
#include "lowoha_operators/matmul/matmul_native/common/avx512_math.hpp"
#include "lowoha_operators/matmul/matmul_native/common/kernel_cache.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <utility>
#include <type_traits>

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

namespace {

/// Whether a kernel call is plain: nothing is added to its sums over K and
/// nothing applied to them but the store.
inline bool bf16_brgemm_plain(
        float beta, const float *bias, fused_postop_t fused_op) {
    return beta == 0.0f && bias == nullptr && fused_op == fused_postop_t::none;
}

/// The pair of A at a (two bf16, or one over a zero when the K left is odd)
/// as the 32 bits the kernels broadcast.
inline uint32_t bf16_a_pair(const uint16_t *a, bool odd) {
    if (odd) return static_cast<uint32_t>(a[0]);
    uint32_t pair;
    std::memcpy(&pair, a, sizeof(pair));
    return pair;
}

/// One K pair of one row: its pair of A against the NV runs of B, added to
/// the row's NV sums.
template <int NV>
ZENDNNL_INLINE_TARGET("avx512f,avx512bf16,fma")
inline void bf16_row_pair(
        __m512 (&row)[NV], uint32_t a_pair, const __m512bh (&bv)[NV]) {
    const __m512bh av = (__m512bh)_mm512_set1_epi32(static_cast<int>(a_pair));
    row[0] = _mm512_dpbf16_ps(row[0], av, bv[0]);
    if constexpr (NV > 1) row[1] = _mm512_dpbf16_ps(row[1], av, bv[1]);
}

/// The NV runs of B of one K pair.
template <int NV, typename Second>
ZENDNNL_INLINE_TARGET("avx512f,avx512bf16,fma")
inline void bf16_load_runs(
        __m512bh (&bv)[NV], const uint16_t *b_kp, Second second) {
    bv[0] = (__m512bh)_mm512_loadu_si512(b_kp);
    if constexpr (NV > 1) bv[1] = (__m512bh)_mm512_loadu_si512(b_kp + second);
}

/// The sums of the kernels over K, added to acc: MR rows of A (R their
/// indices, 0 .. MR - 1) by NV runs of 16 columns of B, K pair by K pair;
/// with Paired the second 16 columns of B start b_second elements after
/// B_vnni (else 16 * VNNI_PAIR).  Each sum is named by constant indices, so
/// a kernel that names them so everywhere keeps them in registers.
///
/// One pass over K, the form of nearly every call: the K pairs in the order
/// of the passes of BK, from offsets of the width of a pointer, which take
/// the fewest instructions before the loop.
template <int MR, int NV, bool Paired, int... R>
ZENDNNL_INLINE_TARGET("avx512f,avx512bf16,fma")
inline void bf16_brgemm_one_pass(const uint16_t *__restrict A, int lda,
        const uint16_t *__restrict B_vnni, int b_stride, size_t b_second, int K,
        __m512 (&acc)[MR][NV], std::integer_sequence<int, R...>) {
    static_assert(NV == 1 || NV == 2, "runs of the bf16 kernels");
    const std::conditional_t<Paired, size_t, int> second
            = Paired ? b_second : 16 * VNNI_PAIR;
    const ptrdiff_t row = lda, step = b_stride;
    const ptrdiff_t pairs = K / 2;
    for (ptrdiff_t kk = 0; kk < pairs; ++kk) {
        __m512bh bv[NV];
        bf16_load_runs<NV>(bv, B_vnni + kk * step, second);
        (bf16_row_pair<NV>(
                 acc[R], bf16_a_pair(A + R * row + 2 * kk, false), bv),
                ...);
    }
    if ((K & 1) != 0) {
        __m512bh bv[NV];
        bf16_load_runs<NV>(bv, B_vnni + pairs * step, second);
        (bf16_row_pair<NV>(
                 acc[R], bf16_a_pair(A + R * row + 2 * pairs, true), bv),
                ...);
    }
}

/// The same sums in K passes of BK (BK < K).
template <int MR, int NV, bool Paired, int... R>
ZENDNNL_INLINE_TARGET("avx512f,avx512bf16,fma")
inline void bf16_brgemm_k_passes(const uint16_t *__restrict A, int lda,
        const uint16_t *__restrict B_vnni, int b_stride, size_t b_second, int K,
        int BK, __m512 (&acc)[MR][NV], std::integer_sequence<int, R...>) {
    static_assert(NV == 1 || NV == 2, "runs of the bf16 kernels");
    const std::conditional_t<Paired, size_t, int> second
            = Paired ? b_second : 16 * VNNI_PAIR;
    for (int pc = 0; pc < K; pc += BK) {
        const int kb_orig = std::min(BK, K - pc);
        const uint16_t *a_off = A + pc;
        const uint16_t *b_off = B_vnni + (pc / 2) * b_stride;

        const int k_full_pairs = kb_orig / 2;
        const bool has_odd_tail = (kb_orig & 1) != 0;

        int kk = 0;
        for (; kk + 1 < k_full_pairs; kk += 2) {
            for (int u = 0; u < 2; ++u) {
                __m512bh bv[NV];
                bf16_load_runs<NV>(bv, b_off + (kk + u) * b_stride, second);
                (bf16_row_pair<NV>(acc[R],
                         bf16_a_pair(&a_off[R * lda + 2 * (kk + u)], false),
                         bv),
                        ...);
            }
        }
        for (; kk < k_full_pairs; ++kk) {
            __m512bh bv[NV];
            bf16_load_runs<NV>(bv, b_off + kk * b_stride, second);
            (bf16_row_pair<NV>(
                     acc[R], bf16_a_pair(&a_off[R * lda + 2 * kk], false), bv),
                    ...);
        }
        if (has_odd_tail) {
            __m512bh bv[NV];
            bf16_load_runs<NV>(bv, b_off + k_full_pairs * b_stride, second);
            (bf16_row_pair<NV>(acc[R],
                     bf16_a_pair(&a_off[R * lda + 2 * k_full_pairs], true), bv),
                    ...);
        }
    }
}

/// 16 sums of a plain call stored at c as bf16, with the bits the native
/// epilogue rounds them to (avx512_f32_to_bf16_rne), by VCVTNEPS2BF16: the
/// two differ only on a subnormal, which the instruction stores as zero, and
/// no sum of a plain call is one, as VDPBF16PS, which made each of them last,
/// gives a zero for a subnormal result.  With Masked only the columns keep
/// names.
template <bool Masked>
ZENDNNL_INLINE_TARGET("avx512f,avx512bf16,fma")
inline void bf16_store_bf16(__m512 val, uint16_t *c, __mmask16 keep) {
    const __m256i h = (__m256i)_mm512_cvtneps_pbh(val);
    if (Masked)
        _mm512_mask_cvtepi32_storeu_epi16(c, keep, _mm512_cvtepu16_epi32(h));
    else
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(c), h);
}

/// 16 sums of a plain call stored as f32 at c; with Masked only the columns
/// keep names.
template <bool Masked>
ZENDNNL_INLINE_TARGET("avx512f,avx512bf16,fma")
inline void bf16_store_f32(__m512 val, float *c, __mmask16 keep) {
    if (Masked)
        _mm512_mask_storeu_ps(c, keep, val);
    else
        _mm512_storeu_ps(c, val);
}

/// The NV sums of one row of a plain call stored at its columns of C_bf16.
template <int NV, bool Masked>
ZENDNNL_INLINE_TARGET("avx512f,avx512bf16,fma")
inline void bf16_store_row_bf16(
        const __m512 (&row)[NV], uint16_t *c, const __mmask16 (&keep)[NV]) {
    bf16_store_bf16<Masked>(row[0], c, keep[0]);
    if constexpr (NV > 1) bf16_store_bf16<Masked>(row[1], c + 16, keep[1]);
}

/// The NV sums of one row of a plain call stored as f32 at its columns of C.
template <int NV, bool Masked>
ZENDNNL_INLINE_TARGET("avx512f,avx512bf16,fma")
inline void bf16_store_row_f32(
        const __m512 (&row)[NV], float *c, const __mmask16 (&keep)[NV]) {
    bf16_store_f32<Masked>(row[0], c, keep[0]);
    if constexpr (NV > 1) bf16_store_f32<Masked>(row[1], c + 16, keep[1]);
}

/// The kernel of a call with beta 0, no bias and no post-op, the form of
/// every first K pass of a matmul without them: the sums, roundings and
/// stores of bf16_brgemm_body, with each sum named by constant indices from
/// its zero to its store, so that none is kept in memory between them (R:
/// the row indices 0 .. MR - 1).
template <int MR, int NV, bool Paired, bool Masked, bool OnePass, int... R>
ZENDNNL_INLINE_TARGET("avx512f,avx512bf16,fma")
inline void bf16_brgemm_plain_body(const uint16_t *__restrict A, int lda,
        const uint16_t *__restrict B_vnni, int b_stride, size_t b_second,
        float *__restrict C, int ldc, int K, int BK,
        uint16_t *__restrict C_bf16, int ldc_bf16, int cols,
        std::integer_sequence<int, R...> rows) {
    __mmask16 keep[NV];
    for (int v = 0; v < NV; ++v) {
        const int lim = cols - 16 * v;
        keep[v] = !Masked || lim >= 16 ? static_cast<__mmask16>(0xFFFF)
                : lim <= 0             ? static_cast<__mmask16>(0)
                           : static_cast<__mmask16>((1u << lim) - 1);
    }

    __m512 acc[MR][NV];
    ((acc[R][0] = _mm512_setzero_ps()), ...);
    if constexpr (NV > 1) ((acc[R][1] = _mm512_setzero_ps()), ...);

    if constexpr (OnePass)
        bf16_brgemm_one_pass<MR, NV, Paired>(
                A, lda, B_vnni, b_stride, b_second, K, acc, rows);
    else
        bf16_brgemm_k_passes<MR, NV, Paired>(
                A, lda, B_vnni, b_stride, b_second, K, BK, acc, rows);

    if (C_bf16) {
        const ptrdiff_t ld = ldc_bf16;
        (bf16_store_row_bf16<NV, Masked>(acc[R], C_bf16 + R * ld, keep), ...);
        return;
    }
    const ptrdiff_t ld = ldc;
    (bf16_store_row_f32<NV, Masked>(acc[R], C + R * ld, keep), ...);
}

/// Accumulator I of an MR x NV tile (row I / NV, vector I % NV) stored as
/// the generic store loop of bf16_brgemm_body stores it: plus the bias of its
/// columns, through Op, converted to bf16 when Bf16.  b holds the bias.
template <int NV, int I, bool Masked, bool Bias, bool Bf16, fused_postop_t Op,
        int MR>
ZENDNNL_INLINE_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")
inline void bf16_store_one(const __m512 (&acc)[MR][NV],
        const __mmask16 (&keep)[NV], const __m512 (&b)[NV], float *__restrict C,
        int ldc, uint16_t *__restrict C_bf16, int ldc_bf16) {
    constexpr int m = I / NV, v = I % NV;
    if (Masked && keep[v] == 0) return;
    __m512 val = acc[m][v];
    if constexpr (Bias) val = _mm512_add_ps(val, b[v]);
    if constexpr (Op != fused_postop_t::none) val = avx512_store_op(val, Op);
    if constexpr (Bf16) {
        const __m256i h = avx512_f32_to_bf16_rne(val);
        if (Masked)
            _mm512_mask_cvtepi32_storeu_epi16(C_bf16 + m * ldc_bf16 + v * 16,
                    keep[v], _mm512_cvtepu16_epi32(h));
        else
            _mm256_storeu_si256(
                    reinterpret_cast<__m256i *>(C_bf16 + m * ldc_bf16 + v * 16),
                    h);
    } else if (Masked) {
        _mm512_mask_storeu_ps(C + m * ldc + v * 16, keep[v], val);
    } else {
        _mm512_storeu_ps(C + m * ldc + v * 16, val);
    }
}

/// Accumulator I of the tile as bf16_store_one stores it to the bf16 dst, by
/// the conversion instruction (avx512_f32_to_bf16_cvt): its subnormal lanes
/// join subnormal.
template <int NV, int I, bool Masked, bool Bias, fused_postop_t Op, int MR>
ZENDNNL_INLINE_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")
inline void bf16_store_one_cvt(const __m512 (&acc)[MR][NV],
        const __mmask16 (&keep)[NV], const __m512 (&b)[NV],
        uint16_t *__restrict C_bf16, int ldc_bf16, __mmask16 &subnormal) {
    constexpr int m = I / NV, v = I % NV;
    if (Masked && keep[v] == 0) return;
    __m512 val = acc[m][v];
    if constexpr (Bias) val = _mm512_add_ps(val, b[v]);
    if constexpr (Op != fused_postop_t::none) val = avx512_store_op(val, Op);
    const __m256i h = avx512_f32_to_bf16_cvt(val, keep[v], subnormal);
    if (Masked)
        _mm256_mask_storeu_epi16(C_bf16 + m * ldc_bf16 + v * 16, keep[v], h);
    else
        _mm256_storeu_si256(
                reinterpret_cast<__m256i *>(C_bf16 + m * ldc_bf16 + v * 16), h);
}

/// Every accumulator of the tile stored by bf16_store_one, at indices known
/// at compile time, so that the accumulators are read where they lie.  A
/// bf16 dst takes the conversion instruction first; a tile with a subnormal
/// value is stored again by the integer rounding.
template <bool Masked, bool Bias, bool Bf16, fused_postop_t Op, int MR, int NV,
        int... I>
ZENDNNL_INLINE_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")
inline void bf16_store_all(const __m512 (&acc)[MR][NV],
        const __mmask16 (&keep)[NV], const float *__restrict bias,
        float *__restrict C, int ldc, uint16_t *__restrict C_bf16, int ldc_bf16,
        std::integer_sequence<int, I...>) {
    __m512 b[NV];
    for (int v = 0; v < NV; ++v)
        b[v] = !Bias     ? _mm512_setzero_ps()
                : Masked ? _mm512_maskz_loadu_ps(keep[v], bias + v * 16)
                         : _mm512_loadu_ps(bias + v * 16);
    if constexpr (Bf16) {
        __mmask16 subnormal = 0;
        (bf16_store_one_cvt<NV, I, Masked, Bias, Op>(
                 acc, keep, b, C_bf16, ldc_bf16, subnormal),
                ...);
        if (ZENDNNL_EXPECT(subnormal != 0, 0))
            (bf16_store_one<NV, I, Masked, Bias, true, Op>(
                     acc, keep, b, C, ldc, C_bf16, ldc_bf16),
                    ...);
    } else {
        (bf16_store_one<NV, I, Masked, Bias, false, Op>(
                 acc, keep, b, C, ldc, C_bf16, ldc_bf16),
                ...);
    }
}

/// The stores of the tile without a post-op or with relu, the bias and the
/// destination's type taken once per call.
template <int MR, int NV, bool Masked, fused_postop_t Op>
ZENDNNL_INLINE_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")
inline void bf16_store_tile(const __m512 (&acc)[MR][NV],
        const __mmask16 (&keep)[NV], const float *__restrict bias,
        float *__restrict C, int ldc, uint16_t *__restrict C_bf16,
        int ldc_bf16) {
    using seq = std::make_integer_sequence<int, MR * NV>;
    if (bias != nullptr) {
        if (C_bf16 != nullptr)
            bf16_store_all<Masked, true, true, Op>(
                    acc, keep, bias, C, ldc, C_bf16, ldc_bf16, seq {});
        else
            bf16_store_all<Masked, true, false, Op>(
                    acc, keep, bias, C, ldc, C_bf16, ldc_bf16, seq {});
    } else if (C_bf16 != nullptr) {
        bf16_store_all<Masked, false, true, Op>(
                acc, keep, bias, C, ldc, C_bf16, ldc_bf16, seq {});
    } else {
        bf16_store_all<Masked, false, false, Op>(
                acc, keep, bias, C, ldc, C_bf16, ldc_bf16, seq {});
    }
}

/// dst = acc, element by element at indices known at compile time.
template <int MR, int NV, int... I>
ZENDNNL_INLINE_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")
inline void bf16_copy_acc(const __m512 (&acc)[MR][NV], __m512 (&dst)[MR][NV],
        std::integer_sequence<int, I...>) {
    ((dst[I / NV][I % NV] = acc[I / NV][I % NV]), ...);
}

/// The kernel of bf16_brgemm_ukernel; with Paired the second 16 columns of
/// B start b_second elements after B_vnni (else 16 * VNNI_PAIR); with Masked
/// only the first cols columns of C, C_bf16 and the bias are read or stored;
/// with OnePass the call is one pass over K (BK >= K) and the kernel holds
/// the loop of that pass alone, not also the one of the passes of BK.
template <int MR, int NV, bool Paired, bool Masked = false,
        bool OnePass = false>
ZENDNNL_INLINE_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")
inline void bf16_brgemm_body(const uint16_t *__restrict A, int lda,
        const uint16_t *__restrict B_vnni, int b_stride, size_t b_second,
        float *__restrict C, int ldc, int K, int BK, float beta,
        const float *__restrict bias, fused_postop_t fused_op,
        uint16_t *__restrict C_bf16, int ldc_bf16, int cols = 16 * NV) {
    __mmask16 keep[NV];
#pragma GCC unroll 12
    for (int v = 0; v < NV; ++v) {
        const int lim = cols - 16 * v;
        keep[v] = !Masked || lim >= 16 ? static_cast<__mmask16>(0xFFFF)
                : lim <= 0             ? static_cast<__mmask16>(0)
                           : static_cast<__mmask16>((1u << lim) - 1);
    }
    __m512 acc[MR][NV];

    if (beta != 0.0f) {
        __m512 bv = _mm512_set1_ps(beta);
#pragma GCC unroll 12
        for (int m = 0; m < MR; ++m)
#pragma GCC unroll 12
            for (int v = 0; v < NV; ++v)
                acc[m][v] = _mm512_mul_ps(bv,
                        Masked ? _mm512_maskz_loadu_ps(
                                         keep[v], C + m * ldc + v * 16)
                               : _mm512_loadu_ps(C + m * ldc + v * 16));
    } else {
#pragma GCC unroll 12
        for (int m = 0; m < MR; ++m)
#pragma GCC unroll 12
            for (int v = 0; v < NV; ++v)
                acc[m][v] = _mm512_setzero_ps();
    }

    if (OnePass || BK >= K)
        bf16_brgemm_one_pass<MR, NV, Paired>(A, lda, B_vnni, b_stride, b_second,
                K, acc, std::make_integer_sequence<int, MR> {});
    else
        bf16_brgemm_k_passes<MR, NV, Paired>(A, lda, B_vnni, b_stride, b_second,
                K, BK, acc, std::make_integer_sequence<int, MR> {});

    if (fused_op == fused_postop_t::none) {
        bf16_store_tile<MR, NV, Masked, fused_postop_t::none>(
                acc, keep, bias, C, ldc, C_bf16, ldc_bf16);
        return;
    }
    if (fused_op == fused_postop_t::relu) {
        bf16_store_tile<MR, NV, Masked, fused_postop_t::relu>(
                acc, keep, bias, C, ldc, C_bf16, ldc_bf16);
        return;
    }
    // The loop below indexes its copy of the accumulators: indexed by loop
    // variables, acc itself would live in memory on every path.
    __m512 rows[MR][NV];
    bf16_copy_acc(acc, rows, std::make_integer_sequence<int, MR * NV> {});
    for (int m = 0; m < MR; ++m) {
        for (int v = 0; v < NV; ++v) {
            if (Masked && keep[v] == 0) continue;
            __m512 val = rows[m][v];
            if (bias)
                val = _mm512_add_ps(val,
                        Masked ? _mm512_maskz_loadu_ps(keep[v], bias + v * 16)
                               : _mm512_loadu_ps(bias + v * 16));
            if (fused_op != fused_postop_t::none)
                val = avx512_store_op(val, fused_op);
            if (C_bf16) {
                const __m256i h = avx512_f32_to_bf16_rne(val);
                if (Masked)
                    _mm512_mask_cvtepi32_storeu_epi16(
                            C_bf16 + m * ldc_bf16 + v * 16, keep[v],
                            _mm512_cvtepu16_epi32(h));
                else
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(
                                                C_bf16 + m * ldc_bf16 + v * 16),
                            h);
            } else if (Masked) {
                _mm512_mask_storeu_ps(C + m * ldc + v * 16, keep[v], val);
            } else {
                _mm512_storeu_ps(C + m * ldc + v * 16, val);
            }
        }
    }
}

// Each kernel is three functions of its own signature, the plain call of
// one K pass, the plain call of more passes and any other call, and an entry
// that goes on to one of them: a plain call sets up the frame of its few
// names only, not that of the sums bf16_brgemm_body keeps in memory.  The
// three keep the signature as written (ZENDNNL_TARGET_NOIPA): a caller whose
// every call is plain and one K pass takes the first from a table
// (bf16_brgemm_plain_table) and calls it as it calls the entry, and one
// whose every call is one K pass with a bias or a post-op takes the third
// with the loop of that pass alone (bf16_brgemm_general_table), which runs
// any call of one K pass the entry runs.

template <int MR, int NV, bool OnePass>
ZENDNNL_TARGET_NOIPA("avx512f,avx512bf16,fma")
void bf16_brgemm_plain_ukernel(const uint16_t *__restrict A, int lda,
        const uint16_t *__restrict B_vnni, int b_stride, float *__restrict C,
        int ldc, int K, int BK, float, const float *, fused_postop_t,
        uint16_t *__restrict C_bf16, int ldc_bf16) {
    bf16_brgemm_plain_body<MR, NV, false, false, OnePass>(A, lda, B_vnni,
            b_stride, 0, C, ldc, K, BK, C_bf16, ldc_bf16, 16 * NV,
            std::make_integer_sequence<int, MR> {});
}

template <int MR, int NV>
ZENDNNL_TARGET_NOIPA("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")
void bf16_brgemm_general_ukernel(const uint16_t *__restrict A, int lda,
        const uint16_t *__restrict B_vnni, int b_stride, float *__restrict C,
        int ldc, int K, int BK, float beta, const float *__restrict bias,
        fused_postop_t fused_op, uint16_t *__restrict C_bf16, int ldc_bf16) {
    bf16_brgemm_body<MR, NV, false>(A, lda, B_vnni, b_stride, 0, C, ldc, K, BK,
            beta, bias, fused_op, C_bf16, ldc_bf16);
}

/// bf16_brgemm_general_ukernel of a call of one K pass (BK >= K), which
/// holds the loop of that pass alone: the kernel of
/// bf16_brgemm_general_table.
template <int MR, int NV>
ZENDNNL_TARGET_NOIPA("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")
void bf16_brgemm_general_one_pass_ukernel(const uint16_t *__restrict A, int lda,
        const uint16_t *__restrict B_vnni, int b_stride, float *__restrict C,
        int ldc, int K, int, float beta, const float *__restrict bias,
        fused_postop_t fused_op, uint16_t *__restrict C_bf16, int ldc_bf16) {
    bf16_brgemm_body<MR, NV, false, false, true>(A, lda, B_vnni, b_stride, 0, C,
            ldc, K, K, beta, bias, fused_op, C_bf16, ldc_bf16);
}

} // namespace

template <int MR, int NV>
ZENDNNL_TARGET_NOINLINE("avx512f,avx512bf16,fma")
void bf16_brgemm_ukernel(const uint16_t *__restrict A, int lda,
        const uint16_t *__restrict B_vnni, int b_stride, float *__restrict C,
        int ldc, int K, int BK, float beta, const float *__restrict bias,
        fused_postop_t fused_op, uint16_t *__restrict C_bf16, int ldc_bf16) {
    if (bf16_brgemm_plain(beta, bias, fused_op)) {
        if (BK >= K)
            return bf16_brgemm_plain_ukernel<MR, NV, true>(A, lda, B_vnni,
                    b_stride, C, ldc, K, BK, beta, bias, fused_op, C_bf16,
                    ldc_bf16);
        return bf16_brgemm_plain_ukernel<MR, NV, false>(A, lda, B_vnni,
                b_stride, C, ldc, K, BK, beta, bias, fused_op, C_bf16,
                ldc_bf16);
    }
    return bf16_brgemm_general_ukernel<MR, NV>(A, lda, B_vnni, b_stride, C, ldc,
            K, BK, beta, bias, fused_op, C_bf16, ldc_bf16);
}

namespace {

template <int MR, int NV, bool OnePass>
ZENDNNL_TARGET_NOIPA("avx512f,avx512bf16,fma")
void bf16_brgemm_plain_masked_ukernel(const uint16_t *__restrict A, int lda,
        const uint16_t *__restrict B_vnni, int b_stride, float *__restrict C,
        int ldc, int K, int BK, float, const float *, fused_postop_t,
        uint16_t *__restrict C_bf16, int ldc_bf16, int cols) {
    bf16_brgemm_plain_body<MR, NV, false, true, OnePass>(A, lda, B_vnni,
            b_stride, 0, C, ldc, K, BK, C_bf16, ldc_bf16, cols,
            std::make_integer_sequence<int, MR> {});
}

template <int MR, int NV>
ZENDNNL_TARGET_NOIPA("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")
void bf16_brgemm_general_masked_ukernel(const uint16_t *__restrict A, int lda,
        const uint16_t *__restrict B_vnni, int b_stride, float *__restrict C,
        int ldc, int K, int BK, float beta, const float *__restrict bias,
        fused_postop_t fused_op, uint16_t *__restrict C_bf16, int ldc_bf16,
        int cols) {
    bf16_brgemm_body<MR, NV, false, true>(A, lda, B_vnni, b_stride, 0, C, ldc,
            K, BK, beta, bias, fused_op, C_bf16, ldc_bf16, cols);
}

/// bf16_brgemm_general_masked_ukernel of a call of one K pass (BK >= K): the
/// kernel of bf16_brgemm_general_masked_table.
template <int MR, int NV>
ZENDNNL_TARGET_NOIPA("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")
void bf16_brgemm_general_one_pass_masked_ukernel(const uint16_t *__restrict A,
        int lda, const uint16_t *__restrict B_vnni, int b_stride,
        float *__restrict C, int ldc, int K, int, float beta,
        const float *__restrict bias, fused_postop_t fused_op,
        uint16_t *__restrict C_bf16, int ldc_bf16, int cols) {
    bf16_brgemm_body<MR, NV, false, true, true>(A, lda, B_vnni, b_stride, 0, C,
            ldc, K, K, beta, bias, fused_op, C_bf16, ldc_bf16, cols);
}

template <int MR, int NV>
ZENDNNL_TARGET_NOINLINE("avx512f,avx512bf16,fma")
void bf16_brgemm_masked_ukernel(const uint16_t *__restrict A, int lda,
        const uint16_t *__restrict B_vnni, int b_stride, float *__restrict C,
        int ldc, int K, int BK, float beta, const float *__restrict bias,
        fused_postop_t fused_op, uint16_t *__restrict C_bf16, int ldc_bf16,
        int cols) {
    // At most 16 columns: the kernel of one run of 16 columns, which reads
    // the first run of B at the same stride and leaves out the sums of the
    // second run, none of which is stored.
    if constexpr (NV == 2) {
        if (cols <= 16)
            return bf16_brgemm_masked_ukernel<MR, 1>(A, lda, B_vnni, b_stride,
                    C, ldc, K, BK, beta, bias, fused_op, C_bf16, ldc_bf16,
                    cols);
    }
    if (bf16_brgemm_plain(beta, bias, fused_op)) {
        if (BK >= K)
            return bf16_brgemm_plain_masked_ukernel<MR, NV, true>(A, lda,
                    B_vnni, b_stride, C, ldc, K, BK, beta, bias, fused_op,
                    C_bf16, ldc_bf16, cols);
        return bf16_brgemm_plain_masked_ukernel<MR, NV, false>(A, lda, B_vnni,
                b_stride, C, ldc, K, BK, beta, bias, fused_op, C_bf16, ldc_bf16,
                cols);
    }
    return bf16_brgemm_general_masked_ukernel<MR, NV>(A, lda, B_vnni, b_stride,
            C, ldc, K, BK, beta, bias, fused_op, C_bf16, ldc_bf16, cols);
}

template <int NV, int... I>
constexpr std::array<bf16_brgemm_masked_fn_t, sizeof...(I) + 1>
make_masked_table(std::integer_sequence<int, I...>) {
    return {{nullptr, &bf16_brgemm_masked_ukernel<I + 1, NV>...}};
}

constexpr auto kMasked16
        = make_masked_table<1>(std::make_integer_sequence<int, 12> {});
constexpr auto kMasked32
        = make_masked_table<2>(std::make_integer_sequence<int, 12> {});

template <int MR, bool OnePass>
ZENDNNL_TARGET_NOIPA("avx512f,avx512bf16,fma")
void bf16_brgemm_plain_paired_ukernel(const uint16_t *__restrict A, int lda,
        const uint16_t *__restrict B_vnni, int b_stride, size_t b_second,
        float *__restrict C, int ldc, int K, int BK, float, const float *,
        fused_postop_t, uint16_t *__restrict C_bf16, int ldc_bf16) {
    bf16_brgemm_plain_body<MR, 2, true, false, OnePass>(A, lda, B_vnni,
            b_stride, b_second, C, ldc, K, BK, C_bf16, ldc_bf16, 32,
            std::make_integer_sequence<int, MR> {});
}

template <int MR>
ZENDNNL_TARGET_NOIPA("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")
void bf16_brgemm_general_paired_ukernel(const uint16_t *__restrict A, int lda,
        const uint16_t *__restrict B_vnni, int b_stride, size_t b_second,
        float *__restrict C, int ldc, int K, int BK, float beta,
        const float *__restrict bias, fused_postop_t fused_op,
        uint16_t *__restrict C_bf16, int ldc_bf16) {
    bf16_brgemm_body<MR, 2, true>(A, lda, B_vnni, b_stride, b_second, C, ldc, K,
            BK, beta, bias, fused_op, C_bf16, ldc_bf16);
}

template <int MR>
ZENDNNL_TARGET_NOINLINE("avx512f,avx512bf16,fma")
void bf16_brgemm_paired_ukernel(const uint16_t *__restrict A, int lda,
        const uint16_t *__restrict B_vnni, int b_stride, size_t b_second,
        float *__restrict C, int ldc, int K, int BK, float beta,
        const float *__restrict bias, fused_postop_t fused_op,
        uint16_t *__restrict C_bf16, int ldc_bf16) {
    if (bf16_brgemm_plain(beta, bias, fused_op)) {
        if (BK >= K)
            return bf16_brgemm_plain_paired_ukernel<MR, true>(A, lda, B_vnni,
                    b_stride, b_second, C, ldc, K, BK, beta, bias, fused_op,
                    C_bf16, ldc_bf16);
        return bf16_brgemm_plain_paired_ukernel<MR, false>(A, lda, B_vnni,
                b_stride, b_second, C, ldc, K, BK, beta, bias, fused_op, C_bf16,
                ldc_bf16);
    }
    return bf16_brgemm_general_paired_ukernel<MR>(A, lda, B_vnni, b_stride,
            b_second, C, ldc, K, BK, beta, bias, fused_op, C_bf16, ldc_bf16);
}

template <int... I>
constexpr std::array<bf16_brgemm_paired_fn_t, sizeof...(I) + 1>
make_paired_table(std::integer_sequence<int, I...>) {
    return {{nullptr, &bf16_brgemm_paired_ukernel<I + 1>...}};
}

constexpr auto kPaired
        = make_paired_table(std::make_integer_sequence<int, 12> {});

} // namespace

const bf16_brgemm_paired_fn_t *bf16_brgemm_paired_table() {
    return kPaired.data();
}

namespace {

template <int NV, int... I>
constexpr std::array<bf16_brgemm_fn_t, sizeof...(I) + 1> make_plain_table(
        std::integer_sequence<int, I...>) {
    return {{nullptr, &bf16_brgemm_plain_ukernel<I + 1, NV, true>...}};
}

constexpr auto kPlain16
        = make_plain_table<1>(std::make_integer_sequence<int, 6> {});
constexpr auto kPlain32
        = make_plain_table<2>(std::make_integer_sequence<int, 12> {});

template <int NV, int... I>
constexpr std::array<bf16_brgemm_masked_fn_t, sizeof...(I) + 1>
make_plain_masked_table(std::integer_sequence<int, I...>) {
    return {{nullptr, &bf16_brgemm_plain_masked_ukernel<I + 1, NV, true>...}};
}

constexpr auto kPlainMasked16
        = make_plain_masked_table<1>(std::make_integer_sequence<int, 12> {});
constexpr auto kPlainMasked32
        = make_plain_masked_table<2>(std::make_integer_sequence<int, 12> {});

template <int NV, int... I>
constexpr std::array<bf16_brgemm_fn_t, sizeof...(I) + 1> make_general_table(
        std::integer_sequence<int, I...>) {
    return {{nullptr, &bf16_brgemm_general_one_pass_ukernel<I + 1, NV>...}};
}

constexpr auto kGeneral16
        = make_general_table<1>(std::make_integer_sequence<int, 6> {});
constexpr auto kGeneral32
        = make_general_table<2>(std::make_integer_sequence<int, 12> {});

template <int NV, int... I>
constexpr std::array<bf16_brgemm_masked_fn_t, sizeof...(I) + 1>
make_general_masked_table(std::integer_sequence<int, I...>) {
    return {{nullptr,
            &bf16_brgemm_general_one_pass_masked_ukernel<I + 1, NV>...}};
}

constexpr auto kGeneralMasked16
        = make_general_masked_table<1>(std::make_integer_sequence<int, 12> {});
constexpr auto kGeneralMasked32
        = make_general_masked_table<2>(std::make_integer_sequence<int, 12> {});

} // namespace

const bf16_brgemm_fn_t *bf16_brgemm_plain_table(int NR) {
    return NR == 16 ? kPlain16.data() : NR == 32 ? kPlain32.data() : nullptr;
}

const bf16_brgemm_masked_fn_t *bf16_brgemm_plain_masked_table(
        int NR, int cols) {
    if (cols < 1 || cols > NR) return nullptr;
    // At most 16 columns: the kernels of one run, as the entries go on to.
    if (NR == 16 || (NR == 32 && cols <= 16)) return kPlainMasked16.data();
    return NR == 32 ? kPlainMasked32.data() : nullptr;
}

const bf16_brgemm_fn_t *bf16_brgemm_general_table(int NR) {
    return NR == 16    ? kGeneral16.data()
            : NR == 32 ? kGeneral32.data()
                       : nullptr;
}

const bf16_brgemm_masked_fn_t *bf16_brgemm_general_masked_table(
        int NR, int cols) {
    if (cols < 1 || cols > NR) return nullptr;
    // At most 16 columns: the kernels of one run, as the entries go on to.
    if (NR == 16 || (NR == 32 && cols <= 16)) return kGeneralMasked16.data();
    return NR == 32 ? kGeneralMasked32.data() : nullptr;
}

const bf16_brgemm_masked_fn_t *bf16_brgemm_masked_table(int NR) {
    return NR == 16 ? kMasked16.data() : NR == 32 ? kMasked32.data() : nullptr;
}

// ── Explicit instantiations ──────────────────────────────────────────────
// Live ZMM count = MR×NV (accumulators) + NV (b vectors) + 1 (a
// broadcast).  AVX-512 has 32 ZMM registers.
//
//   NV=2 (NR=32): register-pressure clean through MR≤12 (27 ZMM); this
//                 file instantiates MR ∈ {1..12}.  select_bf16_brgemm_kernel
//                 selects MR ∈ {1..6}, select_bf16_brgemm_tall_kernel
//                 MR ∈ {1..12}.
//   NV=1 (NR=16): register-pressure clean for practical MR values;
//                 this file currently instantiates/selects MR ∈ {1..6}.
// clang-format off
#define INST(MR, NV) \
    template void bf16_brgemm_ukernel<MR, NV>(const uint16_t *, int, \
            const uint16_t *, int, float *, int, int, int, float, \
            const float *, fused_postop_t, uint16_t *, int);

// NR=32 (NV=2): MR ∈ {1..12}
INST(1, 2)
INST(2, 2) INST(3, 2) INST(4, 2) INST(5, 2) INST(6, 2)
INST(7, 2) INST(8, 2) INST(9, 2) INST(10, 2) INST(11, 2) INST(12, 2)
        // NR=16 (NV=1): MR ∈ {1..6}
        INST(1, 1) INST(2, 1) INST(3, 1) INST(4, 1) INST(5, 1) INST(6, 1)
#undef INST
// clang-format on

ZENDNNL_TARGET("avx512f,avx512bf16,fma")
bf16_brgemm_fn_t select_bf16_brgemm_kernel(int MR, int NR) {
    switch (NR) {
        case 32:
            switch (MR) {
                case 1: return bf16_brgemm_ukernel<1, 2>;
                case 2: return bf16_brgemm_ukernel<2, 2>;
                case 3: return bf16_brgemm_ukernel<3, 2>;
                case 4: return bf16_brgemm_ukernel<4, 2>;
                case 5: return bf16_brgemm_ukernel<5, 2>;
                case 6: return bf16_brgemm_ukernel<6, 2>;
            }
            break;
        case 16:
            switch (MR) {
                case 1: return bf16_brgemm_ukernel<1, 1>;
                case 2: return bf16_brgemm_ukernel<2, 1>;
                case 3: return bf16_brgemm_ukernel<3, 1>;
                case 4: return bf16_brgemm_ukernel<4, 1>;
                case 5: return bf16_brgemm_ukernel<5, 1>;
                case 6: return bf16_brgemm_ukernel<6, 1>;
            }
            break;
    }
    return nullptr;
}

ZENDNNL_TARGET("avx512f,avx512bf16,fma")
bf16_brgemm_fn_t select_bf16_brgemm_tall_kernel(int MR, int NR) {
    if (NR == 32) {
        switch (MR) {
            case 7: return bf16_brgemm_ukernel<7, 2>;
            case 8: return bf16_brgemm_ukernel<8, 2>;
            case 9: return bf16_brgemm_ukernel<9, 2>;
            case 10: return bf16_brgemm_ukernel<10, 2>;
            case 11: return bf16_brgemm_ukernel<11, 2>;
            case 12: return bf16_brgemm_ukernel<12, 2>;
        }
    }
    return select_bf16_brgemm_kernel(MR, NR);
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
