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

#ifndef MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_EXEC_HPP
#define MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_EXEC_HPP

#include <cstddef>
#include <cstdint>
#include <memory>

#include "common/error_status.hpp"
#include "common/zendnnl_compat.hpp"
#include "common/zendnnl_global.hpp"
#include "lowoha_operators/matmul/lowoha_common.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/native_kernel_registry.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/common/gemm_descriptor.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_epilogue.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_utils.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_weight_view.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

using zendnnl::error_handling::status_t;

/// A call of native_brgemm_execute and what its stages share.
struct native_execute_call_t {
    const GemmDescriptor &desc;
    const native_weight_ref_t &weight;
    const void *src;
    void *dst;
    const void *bias;
    const matmul_params &params;
    bool bf16;
    bool int8;
    bool f32;
    bool f16;
};

/// The source rows of a float call, elements of T, and the kernels of its
/// plan; with dst set (an epilogue left with only the store to an f32 dst),
/// the kernels accumulate into the destination itself, rows ldc apart.
template <typename T, typename Kernel>
struct native_row_operands_t {
    const T *A = nullptr;
    int lda = 0;
    /// Kernels by row count, 1 .. the plan's mr.
    const Kernel *kern = nullptr;
    /// The copy of a transposed source, when A points to it.
    std::unique_ptr<T, native_aligned_free_t> rows;
    float *dst = nullptr;
    int ldc = 0;
};

/// The operands of an FP32, F16 or F16_PH call: runs, for a call whose tiles
/// pair gated halves, the kernels of 16 columns by row count, which take the
/// runs of a slab whose runs lie apart one by one.
template <typename T, typename Kernel>
struct native_block_operands_t : native_row_operands_t<T, Kernel> {
    const Kernel *runs = nullptr;
};

/// The tiles of float route R, a specialization in the module of R's
/// family: its operands (operands_t), the element of its layout's words
/// (b_t), column(w, c), weight column c at K group 0, and calls(op, w,
/// b_stride), its kernel calls: call(mr, a, b, c, ldc, kl, beta) runs the
/// kernel of mr rows over the slab whose K pass starts at b, and
/// call.paired(mr, a, run, runs, whole, c, ldc, kl, beta) the slab of a
/// paired tile whose runs of 16 columns start at run[0 .. runs), on the
/// slab's kernel when whole (each two runs from the first are one block's 32
/// columns).  direct_store: the route's kernels store a row call of a
/// one-pass tile of full columns themselves, and its masked kernels one of
/// fewer, with the epilogue's bias and post-op (operands_t::direct,
/// direct_bias and masked, the kernels of the BF16 signature; masked_last,
/// the masked kernels of a tile of last_cols columns where every kernel
/// call has one form, plain or not).  tail_from_sums: where the kernels write an f32
/// destination themselves, in one K pass, the last tile of a weight of
/// padded columns is computed into the accumulators, by the kernels of 16
/// columns (operands_t::runs) when it has no more, and its columns stored
/// from there as they are, with no epilogue.
template <native_route_t R>
struct native_block_traits;

/// The tiles of a float route whose slabs lie inside one block, over
/// operands Op whose source rows hold A and whose kernels take a K pass of
/// words B as (a, lda, b, b_stride, c, ldc, kl, kl, beta).
template <typename Op, typename A, typename B>
struct native_block_route_traits {
    using operands_t = Op;
    using b_t = B;
    static constexpr bool direct_store = false;
    static constexpr bool tail_from_sums = false;
    static const B *column(const native_weight_view_t &w, int c) {
        return reinterpret_cast<const B *>(w.block(c / w.pack_nr))
                + c % w.pack_nr;
    }
    struct calls_t {
        const Op &op;
        int b_stride;
        void operator()(int mr, const A *a, const B *b, float *c, int ldc,
                int kl, float beta) const {
            op.kern[mr](a, op.lda, b, b_stride, c, ldc, kl, kl, beta);
        }
        /// Runs apart: the kernels of 16 columns, a run at a time.
        void paired(int mr, const A *a, const B *const *run, int runs,
                bool whole, float *c, int ldc, int kl, float beta) const {
            if (whole) return (*this)(mr, a, run[0], c, ldc, kl, beta);
            for (int r = 0; r < runs; ++r)
                op.runs[mr](a, op.lda, run[r], b_stride, c + 16 * r, ldc, kl,
                        kl, beta);
        }
    };
    static calls_t calls(
            const Op &op, const native_weight_view_t &, int b_stride) {
        return {op, b_stride};
    }
};

/// dst[m][k] = src[k * lda + m] for a transposed bf16, f16 or f32 source, in
/// side x side blocks, on threads threads when M * K >= par_min.  Out of
/// line: its loop would otherwise sit in run_tiles, which every call enters.
void native_copy_transposed(const uint16_t *src, int lda, int M, int K,
        uint16_t *dst, int side, int threads, int64_t par_min);
void native_copy_transposed(const float *src, int lda, int M, int K, float *dst,
        int side, int threads, int64_t par_min);

/// The source rows of a BF16, FP32 or F16_PH call, a transposed source
/// copied once into rows K apart on threads threads.
template <typename T, typename Kernel>
ZENDNNL_ALWAYS_INLINE inline status_t native_prepare_source_rows(
        const native_execute_call_t &c, const native_plan_t &p, int threads,
        native_row_operands_t<T, Kernel> &op) {
    const GemmDescriptor &desc = c.desc;
    const int M = desc.M, K = desc.K;
    op.A = static_cast<const T *>(c.src);
    op.lda = desc.lda;
    if (desc.transA) {
        const size_t bytes = static_cast<size_t>(M) * K * sizeof(T);
        op.rows.reset(static_cast<T *>(
                zendnnl_aligned_alloc(64, (bytes + 63) & ~size_t {63})));
        if (!op.rows) {
            error_handling::log_error(
                    "native BRGEMM: no buffer for the transposed source (",
                    bytes, " bytes)");
            return status_t::failure;
        }
        native_copy_transposed(op.A, desc.lda, M, K, op.rows.get(),
                p.copy_block, threads, p.copy_par_min);
        op.A = op.rows.get();
        op.lda = K;
    }
    return status_t::success;
}

/// When the epilogue is left with only the store to an f32 dst, the
/// destination the kernels of a float call accumulate into.
template <typename T, typename Kernel>
ZENDNNL_ALWAYS_INLINE inline void native_take_f32_dst(
        const native_execute_call_t &c, const native_epilogue_t &ep,
        native_row_operands_t<T, Kernel> &op) {
    if (ep.store_only && c.desc.dst_dt == data_type_t::f32) {
        op.dst = static_cast<float *>(c.dst);
        op.ldc = c.desc.ldc;
    }
}

/// The kernels of an FP32, F16 or F16_PH call (Kind) of the plan's rows per
/// call, with paired tiles also those of 16 columns (false when the registry
/// lacks them), and the destination (native_take_f32_dst).
template <native_kernel_kind_t Kind, typename T, typename Kernel>
ZENDNNL_ALWAYS_INLINE inline bool native_take_block_kernels(
        const native_execute_call_t &c, const native_plan_t &p,
        const native_epilogue_t &ep, native_block_operands_t<T, Kernel> &op) {
    const native_kernel_registry_t &kernels = native_kernel_registry();
    if (!kernels.covers(Kind, p.mr, p.nr)
            || (ep.paired && !kernels.covers(Kind, p.mr, 16)))
        return false;
    op.kern = kernels.table<Kind>(p.nr);
    if (ep.paired) op.runs = kernels.table<Kind>(16);
    native_take_f32_dst(c, ep, op);
    return true;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_EXEC_HPP
