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

#ifndef LOWOHA_CONV_NATIVE_FAMILIES_INT8_EXEC_HPP
#define LOWOHA_CONV_NATIVE_FAMILIES_INT8_EXEC_HPP

#include <cstdint>

#include "lowoha_operators/conv/conv_native/looper/conv_native_run.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/int8/native_int8_ukernel.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

/// The INT8 family's steps of the looper (looper/conv_native_looper.cpp):
/// a u8 or s8 input staged with its zero point in the padding, or an f32
/// input quantized as it is staged; tiles that take the column sums of
/// their taps and the weight scales; the convolution's batch-reduce kernels
/// and, per tap, the native BRGEMM's INT8 micro-kernel.
struct conv_int8_exec_t {
    static constexpr conv_family_t kFamily = conv_family_t::int8;
    static constexpr int64_t kElemBytes = 1;
    /// The tiles take the column sums of the taps they read.
    static constexpr bool kColSums = true;
    /// The per-channel factors hold the weight scales (channel_scales).
    static constexpr bool kScales = true;

    /// Rows [r0, r1) of p's staged input at stage, sih x siw pixels an
    /// image: the input's zero point in the padding and the channels past IC.
    /// Out of line: inlined into the looper's region, the staging loops cost
    /// the region's code around them.
    static ZENDNNL_NOINLINE void stage(const conv_problem_t &p,
            const conv_exec_args_t &a, void *stage, int64_t sih, int64_t siw,
            int64_t r0, int64_t r1) {
        if (a.src_f32)
            conv_stage_rows_f32(p, static_cast<const float *>(a.src),
                    static_cast<uint8_t *>(stage), sih, siw, a.src_zp,
                    a.src_inv_scale, r0, r1);
        else
            conv_stage_rows(p, static_cast<const uint8_t *>(a.src),
                    static_cast<uint8_t *>(stage), sih, siw,
                    static_cast<uint8_t>(a.src_zp), r0, r1);
    }

    /// The factors of the nch channels from c0, n of them below OC: the
    /// weight scales (wscale), and the scales of the kernels' finish, the
    /// weight scale times the source scale and the folded chain's inv.
    static void channel_scales(const conv_exec_args_t &a, int64_t c0, int64_t n,
            int64_t nch, float *wscale, float *scale) {
        const conv_channels_t &ch = a.ch;
        const bool per_c = ch.wei_per_channel;
        const size_t bytes = ch.wei_scale_dt == data_type_t::bf16 ? 2 : 4;
        conv_read_channels(ch.wei_scale == nullptr || !per_c
                        ? ch.wei_scale
                        : static_cast<const char *>(ch.wei_scale) + c0 * bytes,
                ch.wei_scale_dt, per_c, n, wscale);
        const float s = a.src_scale * ch.inv;
        for (int64_t c = 0; c < nch; ++c)
            scale[c] = wscale[c] * s;
    }

    /// A run of m pixels in tiles of mr rows by width columns on the
    /// convolution's batch-reduce kernel: tap t's source rows from as[t],
    /// lda bytes apart, its segment of block 0 at bs[t] (g's layout), the
    /// block's at b_bytes; the column sums of the taps (csum, and csum2 of
    /// the second block), the input's zero point plus 128 for an s8 input,
    /// the finish's scales and bias; through out.
    static ZENDNNL_ALWAYS_INLINE void run_brgemm(const void *const *as,
            const void *const *bs, int ntaps, int m, int mr, int64_t lda,
            int width, int64_t b_bytes, const conv_pack_geom_t &g,
            const int32_t *csum, const int32_t *csum2, int32_t zp,
            const float *scale, const float *bias, bool src_signed,
            const conv_tile_out_t &out) {
        conv_int8_kargs_t k;
        k.a = reinterpret_cast<const uint8_t *const *>(as);
        k.b = reinterpret_cast<const int8_t *const *>(bs);
        k.ntaps = ntaps;
        k.m = m;
        k.lda = lda;
        k.b_shift = b_bytes;
        k.k_quads = static_cast<int>(g.k_groups);
        k.b_second = g.block_bytes;
        k.col_sum = csum;
        k.col_sum2 = csum2;
        k.zp = zp;
        k.scale = scale;
        k.bias = bias;
        k.out = out;
        select_conv_int8_kernel(mr, width, src_signed)(k);
    }

    /// A tile of m pixels by 32 columns into ctile, tap by tap on the native
    /// BRGEMM's INT8 micro-kernel, the partial sums in ptile between taps:
    /// each row's zero point and source scale (zps, sscales), the weight
    /// scales, the column sums and the bias of the tile.
    static ZENDNNL_ALWAYS_INLINE void run_per_tap(const void *const *as,
            const void *const *bs, int ntaps, int m, int64_t lda,
            int64_t b_bytes, const conv_pack_geom_t &g, const int32_t *csum,
            const int32_t *zps, const float *sscales, const float *wscale,
            const float *bias, bool src_signed, float *ctile, int32_t *ptile) {
        matmul::native::native_int8_ukernel_args_t k;
        k.lda = static_cast<int>(lda);
        k.b_second = 64;
        k.b_stride = static_cast<int>(kConvGroupBytes);
        k.k_quads = static_cast<int>(g.k_groups);
        k.col_sum = csum;
        k.zp = zps;
        k.src_scale = sscales;
        k.wei_scale = wscale;
        k.bias = bias;
        k.C = ctile;
        k.ldc = kConvBlockN;
        k.partial = ntaps > 1 ? ptile : nullptr;
        const auto fn = matmul::native::select_native_int8_ukernel(
                matmul::native::native_format_t::s8, m, 2, src_signed);
        for (int t = 0; t < ntaps; ++t) {
            k.A = static_cast<const uint8_t *>(as[t]);
            k.B = static_cast<const int8_t *>(bs[t]) + b_bytes;
            k.first_pass = t == 0;
            k.last_pass = t == ntaps - 1;
            fn(k);
        }
    }
};

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_FAMILIES_INT8_EXEC_HPP
