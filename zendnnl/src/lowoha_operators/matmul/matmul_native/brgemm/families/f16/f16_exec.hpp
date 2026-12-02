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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_F16_F16_EXEC_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_F16_F16_EXEC_HPP

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "common/zendnnl_compat.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/f16/f16_sources.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/f16/native_f16_ph_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/f16/native_f16_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/gemv/native_gemv_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_exec.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The F16 operands: A the call's source rows widened to f32 into widened.
struct native_f16_operands_t
    : native_block_operands_t<float, native_f16_ukernel_fn_t> {
    native_f16_source_lease_t widened;
};

/// The F16_PH operands: A the call's f16 source rows.
using native_f16_ph_operands_t
        = native_block_operands_t<uint16_t, native_f16_ph_ukernel_fn_t>;

/// dst[m][k], rows ld apart, = element (m, k) of the f16 source widened to
/// f32 (native_widen_f16_block): in blocks of at most side rows, one block
/// per thread, on threads threads when threads and M are above 1 and M * K
/// is at least par_min and kF16WidenParMin (f16_exec.cpp), else on the
/// calling thread.
void native_widen_f16_rows(const uint16_t *src, int lda, bool trans, int M,
        int K, float *dst, int ld, int side, int threads, int64_t par_min);

/// The kernels and the destination (native_take_block_kernels), then the F16
/// source rows widened to f32 once for the call (transposed for a transposed
/// source) into a buffer of the call (native_f16_source_lease_t) on threads
/// threads, rows K apart, or K + 16 when K floats are a multiple of 4 KiB
/// (rows that far apart map to one L1 set).
ZENDNNL_ALWAYS_INLINE inline status_t native_f16_prepare(
        const native_execute_call_t &c, const native_plan_t &p, int threads,
        const native_epilogue_t &ep, native_f16_operands_t &op) {
    const GemmDescriptor &desc = c.desc;
    const int M = desc.M, K = desc.K;
    if (!native_take_block_kernels<native_kernel_kind_t::f16>(c, p, ep, op)) {
        error_handling::log_error("native BRGEMM: no f16 kernels for 1 .. ",
                p.mr, " rows at nr ", p.nr);
        return status_t::failure;
    }
    const int ld = K % 1024 == 0 ? K + 16 : K;
    const size_t bytes = static_cast<size_t>(M) * ld * sizeof(float);
    float *rows = op.widened.take(bytes);
    if (rows == nullptr) {
        error_handling::log_error(
                "native BRGEMM: no buffer for the widened f16 source (", bytes,
                " bytes)");
        return status_t::failure;
    }
    native_widen_f16_rows(static_cast<const uint16_t *>(c.src), desc.lda,
            desc.transA, M, K, rows, ld, p.copy_block, threads, p.copy_par_min);
    op.A = rows;
    op.lda = ld;
    return status_t::success;
}

/// The F16 source rows as the call holds them (native_prepare_source_rows),
/// then the F16_PH kernels and the destination (native_take_block_kernels).
ZENDNNL_ALWAYS_INLINE inline status_t native_f16_ph_prepare(
        const native_execute_call_t &c, const native_plan_t &p, int threads,
        const native_epilogue_t &ep, native_f16_ph_operands_t &op) {
    const status_t st = native_prepare_source_rows(c, p, threads, op);
    if (st != status_t::success) return st;
    if (!native_take_block_kernels<native_kernel_kind_t::f16_ph>(
                c, p, ep, op)) {
        error_handling::log_error("native BRGEMM: no f16_ph kernels for 1 .. ",
                p.mr, " rows at nr ", p.nr);
        return status_t::failure;
    }
    return status_t::success;
}

/// From the widened source rows.
template <>
struct native_block_traits<native_route_t::f16>
    : native_block_route_traits<native_f16_operands_t, float, uint16_t> {};

/// From the call's f16 source rows: the plan's K passes are whole blocks of
/// the kernels' f16 accumulation, so each block covers the same K whatever
/// the plan.  A call of 64 columns (a tile of 64, or each slab of a tile of
/// 128) reads its second 32 columns from the next pack block, or in a paired
/// tile from the block of its third run (the up block).
template <>
struct native_block_traits<native_route_t::f16_ph>
    : native_block_route_traits<native_f16_ph_operands_t, uint16_t, uint16_t> {
    struct calls_t {
        const operands_t &op;
        int b_stride;
        size_t b_next;
        void operator()(int mr, const uint16_t *a, const uint16_t *b, float *c,
                int ldc, int kl, float beta) const {
            op.kern[mr](a, op.lda, b, b_stride, b_next, c, ldc, kl, beta);
        }
        /// Runs apart: the kernels of 16 columns, a run at a time.
        void paired(int mr, const uint16_t *a, const uint16_t *const *run,
                int runs, bool whole, float *c, int ldc, int kl,
                float beta) const {
            if (whole) {
                op.kern[mr](a, op.lda, run[0], b_stride,
                        runs == 4 ? static_cast<size_t>(run[2] - run[0])
                                  : b_next,
                        c, ldc, kl, beta);
                return;
            }
            for (int r = 0; r < runs; ++r)
                op.runs[mr](a, op.lda, run[r], b_stride, b_next, c + 16 * r,
                        ldc, kl, beta);
        }
    };
    static calls_t calls(
            const operands_t &op, const native_weight_view_t &w, int b_stride) {
        return {op, b_stride, w.block_bytes / sizeof(uint16_t)};
    }
};

/// The F16 GEMV kernel of an M = 1 call over the blocks cols, which the
/// core's GEMV driver runs on the call's widened source row.  The kernels
/// read whole blocks: cols.runs is false (float_gemv in run_tiles).
ZENDNNL_ALWAYS_INLINE inline native_f16_gemv_fn_t native_f16_gemv_kernel(
        const native_gemv_cols_t &cols) {
    assert(!cols.runs);
    return select_native_f16_gemv(cols.nb);
}

/// The F16_PH GEMV kernel of an M = 1 call over the blocks cols, which the
/// core's GEMV driver runs on the call's f16 source row.  The kernels read
/// whole blocks: cols.runs is false (float_gemv in run_tiles).
ZENDNNL_ALWAYS_INLINE inline native_f16_ph_gemv_fn_t native_f16_ph_gemv_kernel(
        const native_gemv_cols_t &cols) {
    assert(!cols.runs);
    return select_native_f16_ph_gemv(cols.nb);
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_F16_F16_EXEC_HPP
