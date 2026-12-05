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

#ifndef LOWOHA_CONV_NATIVE_FAMILIES_BF16_EXEC_HPP
#define LOWOHA_CONV_NATIVE_FAMILIES_BF16_EXEC_HPP

#include <cstdint>

#include "lowoha_operators/conv/conv_native/looper/conv_native_run.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/bf16/bf16_brgemm_ukernel.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

/// The BF16 family's steps of the looper (looper/conv_native_looper.cpp): a
/// bf16 input staged with zeros in the padding; tiles of f32 sums without
/// column sums or weight scales; the convolution's batch-reduce kernels and,
/// per tap, the native BRGEMM's BF16 kernel.
struct conv_bf16_exec_t {
    static constexpr conv_family_t kFamily = conv_family_t::bf16;
    static constexpr int64_t kElemBytes = 2;
    static constexpr bool kColSums = false;
    static constexpr bool kScales = false;

    /// Rows [r0, r1) of p's staged input at stage, sih x siw pixels an
    /// image: zeros in the padding and the channels past IC.  Out of line:
    /// inlined into the looper's region, the staging loops cost the region's
    /// code around them.
    static ZENDNNL_NOINLINE void stage(const conv_problem_t &p,
            const conv_exec_args_t &a, void *stage, int64_t sih, int64_t siw,
            int64_t r0, int64_t r1) {
        conv_stage_rows(p, static_cast<const uint16_t *>(a.src),
                static_cast<uint16_t *>(stage), sih, siw, uint16_t {0}, r0, r1);
    }

    /// A run of m pixels in tiles of mr rows by width columns on the
    /// convolution's batch-reduce kernel: tap t's source rows from as[t],
    /// lda elements apart, its segment of block 0 at bs[t] (g's layout), the
    /// block's at b_bytes; the bias; through out.  The INT8 steps' column
    /// sums, zero point, scales and source sign are not read.
    static ZENDNNL_ALWAYS_INLINE void run_brgemm(const void *const *as,
            const void *const *bs, int ntaps, int m, int mr, int64_t lda,
            int width, int64_t b_bytes, const conv_pack_geom_t &g,
            const int32_t *, const int32_t *, int32_t, const float *,
            const float *bias, bool, const conv_tile_out_t &out) {
        conv_bf16_kargs_t k;
        k.a = reinterpret_cast<const uint16_t *const *>(as);
        k.b = reinterpret_cast<const uint16_t *const *>(bs);
        k.ntaps = ntaps;
        k.m = m;
        k.lda = lda;
        k.b_shift = b_bytes / 2;
        k.k_pairs = static_cast<int>(g.k_groups);
        k.b_second = g.block_bytes / 2;
        k.bias = bias;
        k.out = out;
        select_conv_bf16_kernel(mr, width)(k);
    }

    /// A tile of m pixels by 32 columns into ctile, tap by tap on the native
    /// BRGEMM's BF16 kernel, each tap's sums added to the previous ones', the
    /// bias with the last.
    static ZENDNNL_ALWAYS_INLINE void run_per_tap(const void *const *as,
            const void *const *bs, int ntaps, int m, int64_t lda,
            int64_t b_bytes, const conv_pack_geom_t &g, const int32_t *,
            const int32_t *, const float *, const float *, const float *bias,
            bool, float *ctile, int32_t *) {
        const auto fn = matmul::native::select_bf16_brgemm_tall_kernel(m, 32);
        const int K = static_cast<int>(g.k_tap);
        for (int t = 0; t < ntaps; ++t)
            fn(static_cast<const uint16_t *>(as[t]), static_cast<int>(lda),
                    static_cast<const uint16_t *>(bs[t]) + b_bytes / 2,
                    static_cast<int>(kConvBlockN * 2), ctile, kConvBlockN, K, K,
                    t == 0 ? 0.0f : 1.0f, t == ntaps - 1 ? bias : nullptr,
                    matmul::native::fused_postop_t::none, nullptr, 0);
    }
};

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_FAMILIES_BF16_EXEC_HPP
