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

#ifndef LOWOHA_CONV_NATIVE_KERNELS_HPP
#define LOWOHA_CONV_NATIVE_KERNELS_HPP

#include <cstddef>
#include <cstdint>
#include "lowoha_operators/conv/conv_native/common/conv_native_fused.hpp"
#include "lowoha_operators/conv/conv_native/kernel/conv_native_registry.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

/// Where a run's results go: with fused, row m through its chain to output
/// element (pix ? pix[m] : pix0 + m) * ldd + col0, columns below ncols (at
/// most the tile's 32 or 64; a row of pix -1 is not stored); without, all of
/// the tile's columns of every row to C, rows ldc apart (a run of one tile).
struct conv_tile_out_t {
    const conv_fused_epi_t *fused = nullptr;
    const int64_t *pix = nullptr;
    int64_t pix0 = 0;
    int64_t ldd = 0;
    int64_t col0 = 0;
    int ncols = 32;
    float *C = nullptr;
    int ldc = 0;
};

/// The tile height of a run of m rows in tiles of at most mr_max: a kernel
/// of that height takes the run in ceil(m / mr_max) tiles, the first of it
/// and the rest one row shorter.
inline int conv_run_mr(int m, int mr_max) {
    const int nt = (m + mr_max - 1) / mr_max;
    return (m + nt - 1) / nt;
}

/// A run of m rows (its tile height conv_run_mr of m) by NR columns (NR 32
/// or 64) of an INT8 convolution over a batch of filter taps: tap t
/// multiplies the rows of source from a[t] + a_shift, lda bytes apart,
/// k_quads K quads each, by the segment at b[t] + b_shift (32 columns, quads
/// 128 bytes apart) and, for NR 64, the segment b_second bytes after it (the
/// next block's), all summed in int32 registers. Then y[m][n] = f32(acc - zp
/// * col_sum[n]) * scale[n] + bias[n] (bias optional), one FMA, to out, the
/// second block's column sums at col_sum2. A signed source is read as a +
/// 128, which zp must include.
struct conv_int8_kargs_t {
    const uint8_t *const *a = nullptr;
    const int8_t *const *b = nullptr;
    int ntaps = 0;
    int m = 0;
    int64_t lda = 0;
    int64_t a_shift = 0;
    int64_t b_shift = 0;
    int k_quads = 0;
    int64_t b_second = 0;
    const int32_t *col_sum = nullptr;
    const int32_t *col_sum2 = nullptr;
    int32_t zp = 0;
    const float *scale = nullptr;
    const float *bias = nullptr;
    conv_tile_out_t out;
};

/// A run of m rows (its tile height conv_run_mr of m) by NR columns (NR 32
/// or 64) of a BF16 convolution over a batch of filter taps: tap t
/// multiplies the rows of source from a[t] + a_shift, lda elements apart,
/// k_pairs K pairs each, by the segment at b[t] + b_shift (pairs 64 elements
/// apart) and, for NR 64, the segment b_second elements after it, summed in
/// f32 registers; then y[m][n] = acc + bias[n] (bias optional), to out.
struct conv_bf16_kargs_t {
    const uint16_t *const *a = nullptr;
    const uint16_t *const *b = nullptr;
    int ntaps = 0;
    int m = 0;
    int64_t lda = 0;
    int64_t a_shift = 0;
    int64_t b_shift = 0;
    int k_pairs = 0;
    int64_t b_second = 0;
    const float *bias = nullptr;
    conv_tile_out_t out;
};

using conv_int8_kernel_fn_t = void (*)(const conv_int8_kargs_t &);
using conv_bf16_kernel_fn_t = void (*)(const conv_bf16_kargs_t &);

/// The INT8 kernel of runs in tiles of mr rows (and mr - 1) by nr columns
/// (mr 1 .. kConvMaxMr at nr 32, 1 .. kConvMaxMrWide at nr 64) over a u8
/// source, or an s8 one with src_signed; nullptr for any other.
conv_int8_kernel_fn_t select_conv_int8_kernel(int mr, int nr, bool src_signed);

/// The BF16 kernel of runs in tiles of mr rows by nr columns, as
/// select_conv_int8_kernel.
conv_bf16_kernel_fn_t select_conv_bf16_kernel(int mr, int nr);

/// The finish of k's run of k.m rows by nr columns (32 or 64) from int32
/// sums instead of its taps: row i's sums at rows + i * ld_rows, those an
/// INT8 kernel of the run sums over its taps (of u(a) * w, u(a) = a + 128
/// for a signed source), finished as the kernel finishes them, to the same
/// bits through k.out.  The kernels of every engine of the INT8 route leave
/// these rows (kConvRouteRows), so that the finish, and with it the result
/// bits, is the route's.  k's taps, a and b, are not read.  False, writing
/// nothing, for an nr other than 32 or 64, as the kernels' selection has
/// none.
bool conv_int8_finish_rows(const conv_int8_kargs_t &k, int nr,
        const int32_t *rows, int64_t ld_rows);

/// The finish of k's run of k.m rows by nr columns from f32 sums, row i's
/// at rows + i * ld_rows, as conv_int8_finish_rows: bias added, through
/// k.out, as the BF16 kernel finishes its sums; false, writing nothing,
/// for an nr other than 32 or 64.
bool conv_bf16_finish_rows(
        const conv_bf16_kargs_t &k, int nr, const float *rows, int64_t ld_rows);

/// pixels pixels of ic f32 channels from src, quantized as
/// quantize_per_tensor: saturate(round_half_even(x * inv) + zp) to s8 with
/// sgn, else u8; to dst as pixels of cp >= ic bytes, channels ic .. cp - 1
/// holding zp.
void conv_quantize_pixels(const float *src, int64_t pixels, int ic, int cp,
        uint8_t *dst, float inv, int32_t zp, bool sgn);

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_KERNELS_HPP
