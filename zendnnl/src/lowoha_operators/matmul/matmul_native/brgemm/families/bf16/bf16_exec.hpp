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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_BF16_BF16_EXEC_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_BF16_BF16_EXEC_HPP

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>

#include "common/zendnnl_compat.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/bf16/bf16_traits.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/bf16/bf16_brgemm_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/gemv/native_gemv_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_exec.hpp"
#include "lowoha_operators/matmul/matmul_native/common/avx512_math.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The BF16 operands; paired, for a call whose tiles pair gated halves, the
/// kernels of a slab whose second 16 columns lie in the up run.
struct native_bf16_operands_t
    : native_row_operands_t<uint16_t, bf16_brgemm_fn_t> {
    const bf16_brgemm_paired_fn_t *paired = nullptr;
    /// One-pass tiles of full columns stored by the kernels
    /// (native_epilogue_t::direct), with the bias as f32: the call's f32
    /// bias, its bf16 bias widened into bias_f32, or null for none.
    bool direct = false;
    const float *direct_bias = nullptr;
    std::unique_ptr<float[]> bias_f32;
    /// With direct, the masked kernels of the plan's tile width (16 or 32
    /// columns, else null): a tile of fewer columns than nr is stored by them
    /// too.
    const bf16_brgemm_masked_fn_t *masked = nullptr;
    /// Where every kernel call of the call has one form, kern holds the
    /// kernels of that form, not the entries that go on to them: the plain
    /// kernels (bf16_brgemm_plain_table) or the general ones
    /// (bf16_brgemm_general_table).  masked_last then holds the masked
    /// kernels of the same form for a tile of last_cols columns, the last
    /// of a weight of padded columns.
    const bf16_brgemm_masked_fn_t *masked_last = nullptr;
    int last_cols = 0;
};

/// The BF16 source rows (native_prepare_source_rows), the kernels of the
/// plan's rows per call, with paired tiles also the paired kernels, and the
/// destination (native_take_f32_dst) unless its rows of one kernel call lie
/// past the bf16 kernels' int offsets.  A call on the GEMV kernels (gemv),
/// which apply the epilogue themselves, takes no direct store.  A call of
/// one K pass whose kernels add no bias and apply no post-op takes the plain
/// kernels themselves (bf16_brgemm_plain_table), and one whose kernels
/// store its tiles with a bias or a post-op the general ones
/// (bf16_brgemm_general_table).
ZENDNNL_ALWAYS_INLINE inline status_t native_bf16_prepare(
        const native_execute_call_t &c, const native_plan_t &p, int threads,
        const native_epilogue_t &ep, bool gemv, native_bf16_operands_t &op) {
    const status_t st = native_prepare_source_rows(c, p, threads, op);
    if (st != status_t::success) return st;
    const native_kernel_registry_t &kernels = native_kernel_registry();
    if (!kernels.covers(native_kernel_kind_t::bf16, p.mr, p.nr)) {
        error_handling::log_error("native BRGEMM: no bf16 kernels for 1 .. ",
                p.mr, " rows at nr ", p.nr);
        return status_t::failure;
    }
    op.kern = kernels.table<native_kernel_kind_t::bf16>(p.nr);
    if (ep.paired) op.paired = bf16_brgemm_paired_table();
    // The bf16 kernels offset the rows of their calls, up to the plan's mr,
    // as m * ldc in an int: a dst whose rows lie further apart keeps the
    // tiles' scratch, whose rows are nr apart.
    const bool rows_fit = static_cast<int64_t>(p.mr - 1) * c.desc.ldc
            <= std::numeric_limits<int32_t>::max();
    if (rows_fit) native_take_f32_dst(c, ep, op);
    if (rows_fit && ep.direct && !ep.paired && !gemv && p.kc >= c.desc.K) {
        op.direct_bias = ep.bias;
        if (ep.bias_raw != nullptr) {
            op.bias_f32.reset(new (std::nothrow) float[ep.N]);
            if (op.bias_f32)
                avx512_widen_bf16(static_cast<const uint16_t *>(ep.bias_raw),
                        op.bias_f32.get(), ep.N);
            op.direct_bias = op.bias_f32.get();
        }
        op.direct = ep.bias_raw == nullptr || op.bias_f32 != nullptr;
        if (op.direct) op.masked = bf16_brgemm_masked_table(p.nr);
    }
    // One K pass whose kernels add no bias and apply no post-op: every
    // kernel call is plain (beta 0 in the only pass), and calls the plain
    // kernel itself.  The entry it would go through reads the arguments of
    // the call that lie on the stack and writes them back for the kernel it
    // goes on to, between the pushes and pops of five registers; the two
    // entries of a masked call of 16 columns or fewer were 14% of the time
    // of the shares of 49152x(64x9@9x1) (bf16, 32 threads).
    const bool plain = !gemv && p.kc >= c.desc.K
            && (!op.direct
                    || (op.direct_bias == nullptr
                            && ep.direct_op == fused_postop_t::none));
    // The kernels store the tiles of the call with a bias or a post-op, in
    // its one K pass: no kernel call of its tiles is plain, and each calls
    // the general kernel of one pass itself.  The entry goes on to a kernel
    // that also holds the loop of the passes of BK: a call of 12 rows by 32
    // columns with a bias took 14% less time on the kernel of one pass than
    // through the entry at K 8, 10% at K 32, 6% at K 64 and 2% at K 256.
    const bool general = !gemv && op.direct && !plain;
    if (plain || general) {
        const bf16_brgemm_fn_t *table = plain ? bf16_brgemm_plain_table(p.nr)
                                              : bf16_brgemm_general_table(p.nr);
        if (table != nullptr && p.mr <= (p.nr == 16 ? 6 : 12)) {
            op.kern = table;
            // The masked kernels store the one tile of fewer columns, the
            // last: those of the call's form and of its column count.
            const int last = c.desc.N % p.nr;
            if (op.masked != nullptr && last != 0 && p.mr <= 12) {
                op.masked_last = plain
                        ? bf16_brgemm_plain_masked_table(p.nr, last)
                        : bf16_brgemm_general_masked_table(p.nr, last);
                if (op.masked_last != nullptr) op.last_cols = last;
            }
        }
    }
    return status_t::success;
}

template <>
struct native_block_traits<native_route_t::bf16> {
    using operands_t = native_bf16_operands_t;
    using b_t = uint16_t;
    static constexpr bool direct_store = true;
    static constexpr bool tail_from_sums = false;
    static const uint16_t *column(const native_weight_view_t &w, int c) {
        return reinterpret_cast<const uint16_t *>(w.layout_column(c));
    }
    struct calls_t {
        const operands_t &op;
        int b_stride;
        void operator()(int mr, const uint16_t *a, const uint16_t *b, float *c,
                int ldc, int kl, float beta) const {
            op.kern[mr](a, op.lda, b, b_stride, c, ldc, kl, kl, beta, nullptr,
                    fused_postop_t::none, nullptr, 0);
        }
        /// Runs apart: the paired kernel, which reads the second where it
        /// lies.
        void paired(int mr, const uint16_t *a, const uint16_t *const *run, int,
                bool whole, float *c, int ldc, int kl, float beta) const {
            if (whole) return (*this)(mr, a, run[0], c, ldc, kl, beta);
            op.paired[mr](a, op.lda, run[0], b_stride,
                    static_cast<size_t>(run[1] - run[0]), c, ldc, kl, kl, beta,
                    nullptr, fused_postop_t::none, nullptr, 0);
        }
    };
    static calls_t calls(
            const operands_t &op, const native_weight_view_t &, int b_stride) {
        return {op, b_stride};
    }
};

/// The BF16 GEMV kernel of an M = 1 call over the blocks cols, which the
/// core's GEMV driver runs on the call's source row.
ZENDNNL_ALWAYS_INLINE inline native_bf16_gemv_fn_t native_bf16_gemv_kernel(
        const native_gemv_cols_t &cols) {
    return select_native_bf16_gemv(cols.nb, cols.runs);
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_BF16_BF16_EXEC_HPP
