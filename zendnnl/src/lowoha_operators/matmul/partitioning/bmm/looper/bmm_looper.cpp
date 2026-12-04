/*******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 ******************************************************************************/

#include "lowoha_operators/matmul/partitioning/bmm/looper/bmm_looper.hpp"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include "common/zendnnl_compat.hpp"
#include "lowoha_operators/common/omp_thread_control.hpp"
#include "lowoha_operators/matmul/backends/aocl/aocl_kernel.hpp"
#include "lowoha_operators/matmul/backends/onednn/onednn_kernel.hpp"
#include "lowoha_operators/matmul/backends/reference/reference_kernel.hpp"
#include "lowoha_operators/matmul/group_matmul/custom_kernel/pack.hpp"
#include "lowoha_operators/matmul/lowoha_matmul.hpp"
#include "lowoha_operators/matmul/lowoha_matmul_utils.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_brgemm_looper.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_bmm_pack_arena.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_pack.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_weight_cache.hpp"
#include "lowoha_operators/matmul/matmul_native/native_matmul.hpp"
#include "lowoha_operators/matmul/partitioning/bmm/kernel/bmm_kernel.hpp"
#include "lowoha_operators/matmul/partitioning/bmm/planner/bmm_planner.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace bmm {

// ─── Parallel loop implementations ─────────────────────────────────────────

// Linearize the (batch, m_block) iteration space into a 1-D range and
// distribute it with zendnnl_parallel_for.  Each chunk of work items is
// mapped back to (batch_idx, m_start, m_len) coordinates before invoking
// the tile callback.  Preferred for large workloads where the chunked
// task-based scheduler gives better load balance than static partitioning.
static void run_parallel_zendnnl(const void *src, const void *weight, void *dst,
        const BmmConfig &config, matmul_batch_params_t &batch_params,
        int M_block, const bmm_tile_callback_t &callback) {

    apilog_info("Using zendnnl_parallel_for");

    int64_t total_m_blocks = (config.M + M_block - 1) / M_block;
    int64_t total_work_items
            = static_cast<int64_t>(config.batch_count) * total_m_blocks;

    zendnnl_parallel_for(
            0, total_work_items, 1, [&](int64_t start_idx, int64_t end_idx) {
        for (int64_t work_idx = start_idx; work_idx < end_idx; ++work_idx) {
            int b = static_cast<int>(work_idx / total_m_blocks);
            int m_block_idx = static_cast<int>(work_idx % total_m_blocks);
            int m_start = m_block_idx * M_block;
            int m_len = std::min(M_block, config.M - m_start);

            const uint8_t *src_ptr = static_cast<const uint8_t *>(src)
                    + get_batch_index(b, batch_params.Batch_A)
                            * config.src_batch_stride_bytes;
            const uint8_t *weight_ptr = static_cast<const uint8_t *>(weight)
                    + get_batch_index(b, batch_params.Batch_B)
                            * config.weight_batch_stride_bytes;
            uint8_t *dst_ptr = static_cast<uint8_t *>(dst)
                    + b * config.dst_batch_stride_bytes;

            callback(b, m_start, m_len, src_ptr, weight_ptr, dst_ptr);
        }
    });
}

// Use OpenMP collapse(2) over (batch, m_start) to statically partition
// tiles across threads.  Lower scheduling overhead than zendnnl_parallel_for,
// so this is preferred for small workloads (MFLOPs <= threshold) where the
// per-tile cost is small and dynamic scheduling would dominate runtime.
static void run_parallel_omp(const void *src, const void *weight, void *dst,
        const BmmConfig &config, matmul_batch_params_t &batch_params,
        int M_block, const bmm_tile_callback_t &callback) {

    apilog_info("Using OpenMP parallel for");

    // MSVC's OpenMP rejects collapsing this nest (non-unit-stride inner loop,
    // C7720); parallelise the outer (batch) loop only there. Same results, just a
    // coarser decomposition when batch_count is small.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma omp parallel for
#else
#pragma omp parallel for collapse(2)
#endif
    for (int b = 0; b < config.batch_count; ++b) {
        for (int m_start = 0; m_start < config.M; m_start += M_block) {
            int m_len = std::min(M_block, config.M - m_start);

            const uint8_t *src_ptr = static_cast<const uint8_t *>(src)
                    + get_batch_index(b, batch_params.Batch_A)
                            * config.src_batch_stride_bytes;
            const uint8_t *weight_ptr = static_cast<const uint8_t *>(weight)
                    + get_batch_index(b, batch_params.Batch_B)
                            * config.weight_batch_stride_bytes;
            uint8_t *dst_ptr = static_cast<uint8_t *>(dst)
                    + b * config.dst_batch_stride_bytes;

            callback(b, m_start, m_len, src_ptr, weight_ptr, dst_ptr);
        }
    }
}

// Tiles of this call share one weight: an M-split, Batch_B == 1, or a
// zero weight stride.
static bool bmm_tiles_share_weight(const BmmConfig &config, const BmmPlan &plan,
        const matmul_batch_params_t &batch_params) {
    const bool m_split = plan.M_block > 0 && plan.M_block < config.M;
    const bool broadcast_b
            = batch_params.Batch_B == 1 && config.batch_count > 1;
    const bool aliased_b
            = config.weight_batch_stride_bytes == 0 && config.batch_count > 1;
    return m_split || broadcast_b || aliased_b;
}

// s8 weight whose source zero-point makes run_dlp sum raw columns.
// bf16 and f32 sources ignore that buffer.
static bool bmm_src_zp_sums_weights(const matmul_params &params) {
    return params.dtypes.wei == data_type_t::s8
            && params.quant_params.src_zp.buff != nullptr
            && params.dtypes.src != data_type_t::bf16
            && params.dtypes.src != data_type_t::f32;
}

// ─── Multi-thread partitioned execution ─────────────────────────────────────

static void execute_partitioned(const void *src, const void *weight, void *dst,
        const void *bias, BmmConfig &config,
        matmul_batch_params_t &batch_params, matmul_params &params, char layout,
        char trans_input, char trans_weight, bool transA, float alpha,
        float beta, int lda, int ldb, int ldc, size_t src_type_size,
        size_t out_type_size, bool is_weights_const) {

    BmmPlan plan = plan_bmm(config);

    BmmKernelContext ctx;
    ctx.layout = layout;
    ctx.trans_input = trans_input;
    ctx.trans_weight = trans_weight;
    ctx.transA = transA;
    ctx.M = config.M;
    ctx.N = config.N;
    ctx.K = config.K;
    ctx.alpha = alpha;
    ctx.beta = beta;
    ctx.lda = lda;
    ctx.ldb = ldb;
    ctx.ldc = ldc;
    ctx.src_type_size = src_type_size;
    ctx.out_type_size = out_type_size;
    ctx.kernel = config.kernel;
    ctx.bias = bias;
    ctx.is_weights_const = is_weights_const;
    ctx.force_shared_wei_out_of_place
            = bmm_tiles_share_weight(config, plan, batch_params)
            && bmm_src_zp_sums_weights(params);

    auto process_tile
            = [&](int batch_idx, int m_start, int m_len, const uint8_t *src_ptr,
                      const uint8_t *weight_ptr, uint8_t *dst_ptr) {
        bmm_tile_execute(batch_idx, m_start, m_len, src_ptr, weight_ptr,
                dst_ptr, ctx, params, batch_params);
    };

    apilog_info(
            "Executing BMM LOWOHA kernel with parallel partitioning, algo: ",
            static_cast<int>(config.kernel));

    scoped_active_levels active_levels_guard(1);

    if (plan.use_zendnnl_parallel) {
        run_parallel_zendnnl(src, weight, dst, config, batch_params,
                plan.M_block, process_tile);
    } else {
        run_parallel_omp(src, weight, dst, config, batch_params, plan.M_block,
                process_tile);
    }

    return;
}

// ─── BMM entry point ────────────────────────────────────────────────────────

void bmm_execute(const char layout, const bool transA, const bool transB,
        const int M, const int N, const int K, const float alpha,
        const void *src, const int lda, const void *weight, const int ldb,
        const void *bias, const float beta, void *dst, const int ldc,
        const bool is_weights_const, matmul_batch_params_t &batch_params,
        const size_t src_type_size, const size_t weight_type_size,
        const size_t out_type_size, const int num_threads,
        matmul_algo_t &kernel, matmul_params &params) {

    const int batch_count
            = std::max(batch_params.Batch_A, batch_params.Batch_B);
    const char trans_input = transA ? 't' : 'n';
    const char trans_weight = transB ? 't' : 'n';

    size_t src_batch_stride_elems
            = (batch_params.batch_stride_src != static_cast<size_t>(-1))
            ? batch_params.batch_stride_src
            : (transA ? K * lda : M * lda);
    size_t weight_batch_stride_elems
            = (batch_params.batch_stride_wei != static_cast<size_t>(-1))
            ? batch_params.batch_stride_wei
            : (transB ? N * ldb : K * ldb);
    size_t dst_batch_stride_elems
            = (batch_params.batch_stride_dst != static_cast<size_t>(-1))
            ? batch_params.batch_stride_dst
            : static_cast<size_t>(M) * ldc;

    size_t src_batch_stride_bytes = src_batch_stride_elems * src_type_size;
    size_t weight_batch_stride_bytes
            = weight_batch_stride_elems * weight_type_size;
    size_t dst_batch_stride_bytes = dst_batch_stride_elems * out_type_size;

    // ── Path 1: Batched SGEMM ──
    if (kernel == matmul_algo_t::batched_sgemm) {
        apilog_info("Executing BMM LOWOHA kernel with batch SGEMM, algo: ",
                static_cast<int>(kernel));
#if !ZENDNNL_DEPENDS_AOCLDLP
        // Batched SGEMM is AOCL-backed; compute via the reference kernel instead.
        kernel = matmul_algo_t::reference;
        reference_matmul_execute(layout, transA, transB, M, N, K, alpha, src,
                lda, weight, ldb, bias, beta, dst, ldc, is_weights_const,
                batch_params, params);
        return;
#else
        matmul_batch_gemm_wrapper(layout, trans_input, trans_weight, M, N, K,
                alpha, src, lda, weight, ldb, beta, dst, ldc, params.dtypes,
                batch_count, batch_params.Batch_A, batch_params.Batch_B,
                params.mem_format_a, params.mem_format_b,
                src_batch_stride_bytes, weight_batch_stride_bytes,
                dst_batch_stride_bytes, params, bias, num_threads,
                is_weights_const);
        return;
#endif
    }

    // ── Path 2: oneDNN ──
#if ZENDNNL_DEPENDS_ONEDNN
    if (kernel == matmul_algo_t::onednn
            || kernel == matmul_algo_t::onednn_blocked) {
        apilog_info("Executing BMM LOWOHA kernel with oneDNN, algo: ",
                static_cast<int>(kernel));

        matmul_onednn_wrapper(trans_input, trans_weight, M, N, K, alpha, src,
                lda, weight, ldb, beta, dst, ldc, params, batch_params, bias,
                kernel, is_weights_const, src_batch_stride_elems,
                weight_batch_stride_elems, dst_batch_stride_elems);
        return;
    }
#endif

    // ── Path 3: Multi-thread partitioned ──
    if (num_threads > 1) {
        BmmConfig config;
        config.M = M;
        config.N = N;
        config.K = K;
        config.batch_count = batch_count;
        config.num_threads = num_threads;
        config.kernel = kernel;
        config.src_batch_stride_bytes = src_batch_stride_bytes;
        config.weight_batch_stride_bytes = weight_batch_stride_bytes;
        config.dst_batch_stride_bytes = dst_batch_stride_bytes;

        execute_partitioned(src, weight, dst, bias, config, batch_params,
                params, layout, trans_input, trans_weight, transA, alpha, beta,
                lda, ldb, ldc, src_type_size, out_type_size, is_weights_const);

        kernel = config.kernel;
    }
    // ── Path 4: Single-thread fallback ──
    else {
        apilog_info(
                "Executing BMM LOWOHA kernel without zendnnl-partitioner, "
                "algo: ",
                static_cast<int>(kernel));

        BmmKernelContext ctx;
        ctx.layout = layout;
        ctx.trans_input = trans_input;
        ctx.trans_weight = trans_weight;
        ctx.transA = transA;
        ctx.M = M;
        ctx.N = N;
        ctx.K = K;
        ctx.alpha = alpha;
        ctx.beta = beta;
        ctx.lda = lda;
        ctx.ldb = ldb;
        ctx.ldc = ldc;
        ctx.src_type_size = src_type_size;
        ctx.out_type_size = out_type_size;
        ctx.kernel = kernel;
        ctx.bias = bias;
        ctx.is_weights_const = is_weights_const;

        for (int b = 0; b < batch_count; ++b) {
            const uint8_t *src_ptr = static_cast<const uint8_t *>(src)
                    + get_batch_index(b, batch_params.Batch_A)
                            * src_batch_stride_bytes;
            const uint8_t *weight_ptr = static_cast<const uint8_t *>(weight)
                    + get_batch_index(b, batch_params.Batch_B)
                            * weight_batch_stride_bytes;
            uint8_t *dst_ptr
                    = static_cast<uint8_t *>(dst) + b * dst_batch_stride_bytes;

            bmm_tile_execute(b, 0, M, src_ptr, weight_ptr, dst_ptr, ctx, params,
                    batch_params);
        }
    }
    return;
}

// ─── The native BRGEMM as the kernel of the tiles ──────────────────────────

namespace {

/// Where in a page of kPackPage bytes a pack of a batched call starts
/// (native_call_packs_t).  The kernel calls of a tile read the pack block by
/// block, and a block that is a whole number of pages (32 bf16 columns by a
/// K that is a multiple of 64) starts every kernel call at the same place
/// in a page.  A thread whose stack held the arguments of its kernel calls
/// on both sides of a page boundary ran such a tile up to 16% slower where
/// the blocks started in the last 11 cache lines of a page, and 6% slower
/// where they started on its first.  From here a block of a page, of half
/// or of a quarter of one starts 128 to 3200 bytes into a page.
constexpr size_t kPackPage = 4096;
constexpr size_t kPackLead = 128;

/// The bytes from one pack of a batched call to the next
/// (native_call_packs_t): whole pages over the lead and a pack of bytes
/// bytes, 0 past the size of an address.
inline size_t native_pack_slot_bytes(size_t bytes) {
    if (bytes == 0
            || bytes > std::numeric_limits<size_t>::max() - kPackLead
                            - kPackPage)
        return 0;
    return (bytes + kPackLead + kPackPage - 1) & ~(kPackPage - 1);
}

/// The packs of a batched call, in one lease of the pack arena of the
/// batched calls, which the pool takes back when the call ends and hands to
/// a later call: each kPackLead bytes into a page, slot bytes
/// (native_pack_slot_bytes) from the one before.  They are the packs of the
/// weights of the batch, or one for each thread of the call, which packs
/// the weight of the matrix it is on there, apart from every other
/// thread's.
struct native_call_packs_t {
    native::native_bmm_pack_arena_t lease;
    uint8_t *first = nullptr;
    size_t slot = 0;

    /// Leases count packs, slot_bytes apart; false without memory.  For a
    /// count of at most (the size of an address - kPackPage) / slot_bytes.
    bool acquire(size_t slot_bytes, size_t count) {
        lease = native::acquire_native_bmm_pack_arena(
                slot_bytes * count + kPackPage);
        if (!lease) return false;
        const uintptr_t page
                = (reinterpret_cast<uintptr_t>(lease.data()) + kPackPage - 1)
                & ~static_cast<uintptr_t>(kPackPage - 1);
        first = reinterpret_cast<uint8_t *>(page) + kPackLead;
        slot = slot_bytes;
        return true;
    }
    uint8_t *at(size_t i) const { return first + i * slot; }
};

/// Where the share of a thread may begin or end: row r of the rows of the
/// batch (matrices of M rows one after the other), moved off the second and
/// the last row of its matrix, and in a matrix of fewer than four rows to
/// its first row, so that a matrix a share cuts is cut into tiles of two or
/// more rows.  The same r gives the same edge to the two shares it parts.
inline int64_t native_row_edge(int64_t r, int64_t rows, int M) {
    if (r >= rows) return rows;
    const int64_t m = r % M;
    if (M < 4) return r - m;
    if (m == 1) return r - 1;
    if (m == M - 1) return r + 1;
    return r;
}

/// The multiply-adds of a share at least: about a fifth of a million, below
/// which the threads of a call cost more than they compute.
constexpr int64_t kShareWork = 200000;

/// What a row costs beside its N x K multiply-adds, in multiply-adds: its
/// kernel calls.  A row of 9 multiply-adds on the raw-weight kernel of one
/// column takes the time of about a thousand in the K loop of a full tile,
/// so that a grain of multiply-adds alone left a call of such rows on a
/// tenth of the threads its time pays for.
constexpr int64_t kRowWork = 1000;

/// The rows a thread takes at least (the grain of the shares): those of
/// kShareWork multiply-adds, a row counted as its own and kRowWork.  Two at
/// least, so that a share cuts a matrix into tiles of two rows or more; one
/// for matrices of one row, which no share cuts (native_row_edge), so that
/// a batch of at most one such matrix per thread runs one on each.
inline int64_t native_share_rows(int M, int N, int K) {
    const int64_t per_row = static_cast<int64_t>(N) * K + kRowWork;
    return std::max<int64_t>(
            M == 1 ? 1 : 2, (kShareWork + per_row - 1) / per_row);
}

/// Whether the layout rule gives the K x N weights of the call the native
/// layout; status and reason are the rule's when it does not.
bool native_rule_takes(const matmul_params &params, int K, int N,
        status_t &status, const char *&reason) {
    const native::native_layout_decision_t layout_rule
            = native::decide_native_layout(
                    native::native_layout_query_for(params, K, N, N, false));
    if (layout_rule.native) return true;
    status = layout_rule.isa ? status_t::isa_unsupported
                             : status_t::unimplemented;
    reason = layout_rule.reason;
    return false;
}

/// Whether the native BRGEMM runs a tile of m_len rows of the call: every
/// check of a call on a weight in the native layout, up to its work.  For a
/// call native_rule_takes.
bool native_runs_tile(char layout, bool transA, int m_len, int M, int N, int K,
        float alpha, const void *src, int lda, const void *weight,
        const void *bias, float beta, void *dst, int ldc,
        const matmul_params &params, status_t &status, const char *&reason) {
    matmul_params tile_params = params;
    bmm_native_tile_params(tile_params, 0, 0, m_len, M, N);
    status = status_t::success;
    reason = nullptr;
    // The checks read no byte of the weight.
    const bool taken = native::native_layout_check(layout, transA, false, m_len,
            N, K, alpha, src, lda, weight, N, bias, beta, dst, ldc,
            /*is_weights_const=*/true, /*batch_count=*/1, /*num_threads=*/1,
            matmul_gated_act_t::none, tile_params, status, reason);
    if (!taken) status = status_t::unimplemented;
    if (status != status_t::success && reason == nullptr)
        reason = "a tile the native BRGEMM does not run";
    return status == status_t::success;
}

} // namespace

bool bmm_native_execute(const char layout, const bool transA, const bool transB,
        const int M, const int N, const int K, const float alpha,
        const void *src, const int lda, const void *weight, const int ldb,
        const void *bias, const float beta, void *dst, const int ldc,
        const matmul_batch_params_t &batch_params, const int num_threads,
        const matmul_params &params, const void *packed,
        const size_t packed_stride, status_t &status, const char *&reason,
        bool &raw_execution) {
    status = status_t::unimplemented;
    reason = nullptr;
    raw_execution = false;
    const data_type_t wei_dt = params.dtypes.wei;
    if (params.dynamic_quant) {
        reason = "a batched call that quantizes its source";
        return false;
    }
    // The tiles pack bf16, f32, f16 and s8 weights: an s4 weight stays on
    // the kernel the batched call had.
    if (native::native_format_of(wei_dt) == nullptr
            || wei_dt == data_type_t::s4) {
        reason = "a batched call on a weight of a type the tiles of the "
                 "native BRGEMM do not pack";
        return false;
    }
    if (packed == nullptr
            && (params.mem_format_b != 'n'
                    || params.packing.pack_format_b != 0)) {
        reason = "a batched call on a reordered or packed weight";
        return false;
    }
    const int batch_count
            = std::max(batch_params.Batch_A, batch_params.Batch_B);
    if (!bmm_native_reads_operands(params, batch_count, M, N)) {
        reason = "a batched call with a binary operand that is no scalar, row "
                 "or matrix of the batch";
        return false;
    }

    const size_t src_type_size = size_of(params.dtypes.src);
    const size_t weight_type_size = size_of(wei_dt);
    const size_t out_type_size = size_of(params.dtypes.dst);
    const size_t unset = static_cast<size_t>(-1);

    // The strides of the batch, in bytes: the call takes no plan of BMM
    // tiles, so nothing else of the config is set or read.
    BmmConfig config;
    const auto to_bytes
            = [&](size_t elements, size_t element_size, size_t &bytes) {
        if (elements > std::numeric_limits<size_t>::max() / element_size)
            return false;
        bytes = elements * element_size;
        return true;
    };
    const size_t src_stride = batch_params.batch_stride_src != unset
            ? batch_params.batch_stride_src
            : static_cast<size_t>(transA ? K : M) * lda;
    const size_t wei_stride = batch_params.batch_stride_wei != unset
            ? batch_params.batch_stride_wei
            : static_cast<size_t>(transB ? N : K) * ldb;
    const size_t dst_stride = batch_params.batch_stride_dst != unset
            ? batch_params.batch_stride_dst
            : static_cast<size_t>(M) * ldc;
    if (!to_bytes(src_stride, src_type_size, config.src_batch_stride_bytes)
            || !to_bytes(wei_stride, weight_type_size,
                    config.weight_batch_stride_bytes)
            || !to_bytes(
                    dst_stride, out_type_size, config.dst_batch_stride_bytes)) {
        status = status_t::failure;
        reason = "a batch stride past the size of an address";
        return true;
    }

    // A raw pack and an in-place backend rewrite never overlap.  The guard
    // is free of a lock for caller-prepacked weights, which are only read.
    // It is held until the last raw read of the call: the pack of the whole
    // batch, or the end of the tiles where the threads pack the weights of
    // their matrices or their kernels read them.
    weight_raw_read_guard raw_read_guard(packed == nullptr);
    // The raw weights of the batch: one, or one per batch.
    const int matrices = packed == nullptr && batch_params.Batch_B > 1
                    && config.weight_batch_stride_bytes != 0
            ? batch_params.Batch_B
            : 1;
    const uint8_t *raw = static_cast<const uint8_t *>(weight);
    if (packed == nullptr) {
        const bool any_images = any_weights_rewritten_in_place()
                || custom_kernel::any_weight_packed_in_place()
                || native::native_any_weight_packed_in_place();
        if (any_images) {
            const size_t raw_bytes = native::native_raw_weight_bytes(
                    wei_dt, K, N, ldb, transB);
            if (raw_bytes == 0) {
                status = status_t::failure;
                reason = "a raw batched weight past the size of an address";
                return true;
            }
            for (int b = 0; b < matrices; ++b) {
                const void *w = raw
                        + static_cast<size_t>(b)
                                * config.weight_batch_stride_bytes;
                if (weights_rewritten_in_place(w)
                        || custom_kernel::weight_packed_in_place(w)) {
                    status = status_t::failure;
                    reason = "a raw batched weight another backend rewrote in "
                             "place";
                    return true;
                }
                native::native_image_check_t image;
                if (native::native_weight_find_image(
                            w, raw_bytes, image, false, raw_bytes)) {
                    apilog_error(
                            "matmul_direct: a batched call cannot read a raw "
                            "weight: ",
                            native::native_image_refusal(image),
                            "; the image recorded at ", image.record, ", ",
                            image.record_bytes,
                            " bytes; no other route reads a buffer it rewrote; "
                            "ALGO 3/6 takes no fallback route");
                    status = status_t::failure;
                    // Empty means the complete, record-specific diagnostic is
                    // already above; nullptr remains available for an
                    // otherwise unclassified tile failure.
                    reason = "";
                    return true;
                }
            }
        }
    }

    // The tiles: each thread takes an equal share of the batch x M rows
    // (native_row_edge), a tile per matrix it reaches into.  A one-row tile
    // runs on other kernels than a longer one, and no share cuts one off a
    // longer matrix: the tiles are of M rows, or of two or more of them.
    const int64_t rows = static_cast<int64_t>(batch_count) * M;
    const int64_t grain = native_share_rows(M, N, K);
    const bool threaded = num_threads > 1 && rows > grain;
    // The threads of the shares: the caller's, one for each share of the
    // grain's rows at most, and one inside a region of the caller.  The one
    // number sizes the region of the shares below and the packs its threads
    // write (thread_slots), so that every thread of the region has its own.
    const int64_t shares = (rows + grain - 1) / grain;
    const int team = !threaded
            ? 1
            : static_cast<int>(std::min<int64_t>(
                      omp_in_parallel() ? 1 : omp_get_max_threads(), shares));
    const void *checked = packed != nullptr ? packed : weight;
    if (!native_rule_takes(params, K, N, status, reason)) return false;

    // The plain calls whose kernels read the raw weights of the batch where
    // they lie (bmm_native_raw_tile): of one row, or of a narrow N.
    const bool plain = (layout == 'r' || layout == 'R') && !transA && !transB
            && alpha == 1.0f && beta == 0.0f && bias == nullptr
            && params.postop_.empty();
    const bool raw_bf16 = packed == nullptr && plain
            && params.dtypes.src == data_type_t::bf16
            && wei_dt == data_type_t::bf16
            && (params.dtypes.dst == data_type_t::bf16
                    || params.dtypes.dst == data_type_t::f32)
            && (M == 1 || N <= 8);
    const bool raw_f32 = packed == nullptr && plain
            && params.dtypes.src == data_type_t::f32
            && wei_dt == data_type_t::f32
            && params.dtypes.dst == data_type_t::f32
            && (M == 1 || N <= 8 || (K <= 256 && N <= 32));
    const bool raw_plain = raw_bf16 || raw_f32;

    // The params of a tile, where every tile has the same.
    const bool params_vary = bmm_native_tile_params_vary(params, M, N);
    matmul_params same_params;
    if (!params_vary) {
        same_params = params;
        bmm_native_tile_params(same_params, 0, 0, M, M, N);
    }
    // Where every tile takes the same params, a thread prepares one call of
    // M rows and runs its tiles on it (native_matrix_tiles_t), a matrix or
    // some of its rows at a time.  The calling thread prepares its own
    // here, which checks the call as a tile's check does and reads no byte
    // of the weight.  The tiles of any other call are calls of their own,
    // checked here at both their sizes, as are the tiles of a bf16 call on
    // the raw-weight kernels, which run on no prepared call.
    native::native_matrix_tiles_t first;
    const bool prepared_tiles = !params_vary && !raw_bf16
            && native::native_layout_prepare(first, layout, transA, M, N, K,
                    alpha, src, lda, checked, bias, beta, dst, ldc,
                    same_params);
    if (!prepared_tiles) {
        if (!native_runs_tile(layout, transA, M, M, N, K, alpha, src, lda,
                    checked, bias, beta, dst, ldc, params, status, reason))
            return false;
        if (threaded && M >= 4
                && !native_runs_tile(layout, transA, 2, M, N, K, alpha, src,
                        lda, checked, bias, beta, dst, ldc, params, status,
                        reason))
            return false;
    }

    // What reads the raw weights of the batch where they lie, so that the
    // call packs none: the kernels of a prepared f32 call that only stores
    // its sums (native_matrix_tiles_t::reads_raw), given rows of N values
    // or more, for one of the plain calls above or a call of more rows than
    // one share (a smaller call packs its weights); else the raw-weight
    // kernels of those plain calls.  The prepared call is asked last: it
    // makes the block of its last columns when it is.
    const bool raw_rows = prepared_tiles && packed == nullptr && !transB
            && wei_dt == data_type_t::f32 && ldb >= N
            && (raw_f32 || rows > grain) && first.reads_raw();
    const bool raw_kernels = raw_plain && !raw_rows;
    const bool reads_raw = raw_kernels || raw_rows;
    // The plain calls above, which the line of the call names layout=raw.
    // Any other call, the f32 one that reads its raw weights by the kernels
    // of its prepared call among them, is a call on the native tiles.
    raw_execution = raw_plain;

    // The weight of each batch in the native layout: the prepacks of the
    // call, or packs in the call's lease of the pack arena.  One pack every
    // batch shares, and the packs of a few large weights, which the threads
    // of the call write part by part, are made here, before the tiles.  Of
    // any other batch of weights each thread packs the weight of the matrix
    // it is on, in a pack of its own, once for the rows of that matrix in
    // its share.
    native_call_packs_t packs;
    const uint8_t *tile_packed = static_cast<const uint8_t *>(packed);
    size_t tile_stride = packed_stride;
    size_t slot_bytes = 0;
    int thread_slots = 0;
    // The threads of the region that packed the weights of the batch
    // before the tiles, 0 without one.
    int pack_team = 0;
    // The tiles read weights the call was given raw: packs of them, or with
    // raw_rows the weights themselves.
    const bool from_raw = packed == nullptr && !raw_kernels;
    bool whole_packs = false;
    if (from_raw) {
        // The tile checks took K and N: the layout holds the weight.
        const size_t one = native::native_packed_bytes(
                wei_dt, K, N, native::kNativeLayoutPackNr);
        slot_bytes = native_pack_slot_bytes(one);
        const int pack_parts = native::native_pack_part_count(
                wei_dt, K, N, native::kNativeLayoutPackNr, transB);
        constexpr size_t kCooperativePackBytes = size_t {1} << 20;
        const bool cooperative = matrices < num_threads
                && one >= kCooperativePackBytes && pack_parts > 1;
        whole_packs = !raw_rows
                && (matrices == 1
                        || (cooperative && num_threads > 1
                                && !omp_in_parallel()));
        // A call that reads its raw weights leases none.
        const size_t count = whole_packs ? static_cast<size_t>(matrices)
                : raw_rows               ? 0
                                         : static_cast<size_t>(team);
        if (slot_bytes == 0
                || count > (std::numeric_limits<size_t>::max() - kPackPage)
                                / slot_bytes) {
            status = status_t::unimplemented;
            reason = "a batch of weights past the size of a buffer";
            return false;
        }
        if (pack_parts <= 0) {
            status = status_t::unimplemented;
            reason = "a weight the native layout is not packed from";
            return false;
        }
        if (count != 0 && !packs.acquire(slot_bytes, count)) {
            status = status_t::unimplemented;
            reason = "no memory for the native layout of the batch";
            return false;
        }
        if (whole_packs) {
            // The pack below is a region of the caller's team where it has
            // parts for it: of the weights of a few large matrices, or of
            // one weight in several parts (native_pack_weight).
            if (num_threads > 1 && !omp_in_parallel()
                    && (matrices > 1 || pack_parts > 1))
                pack_team = num_threads;
            std::atomic<int> pack_status {static_cast<int>(status_t::success)};
            const auto packed_as = [&](status_t st) {
                if (st == status_t::success) return;
                int none = static_cast<int>(status_t::success);
                pack_status.compare_exchange_strong(none, static_cast<int>(st));
            };
            if (matrices > 1) {
                // A few large matrices split into independent matrix/part
                // work, at the width of the tile team.
                const int64_t pack_work
                        = static_cast<int64_t>(matrices) * pack_parts;
#pragma omp parallel for num_threads(num_threads) schedule(static)
                for (int64_t i = 0; i < pack_work; ++i) {
                    const int b = static_cast<int>(i / pack_parts);
                    const int part = static_cast<int>(i % pack_parts);
                    packed_as(native::native_pack_weight_part(wei_dt,
                            raw
                                    + static_cast<size_t>(b)
                                            * config.weight_batch_stride_bytes,
                            K, N, ldb, native::kNativeLayoutPackNr, transB,
                            packs.at(static_cast<size_t>(b)), part));
                }
            } else {
                packed_as(native::native_pack_weight(wei_dt, raw, K, N, ldb,
                        native::kNativeLayoutPackNr, transB, packs.at(0),
                        omp_in_parallel() ? 1 : num_threads));
            }
            if (pack_status.load() != static_cast<int>(status_t::success)) {
                status = status_t::unimplemented;
                reason = "a weight the native layout is not packed from";
                return false;
            }
            tile_packed = packs.first;
            tile_stride = matrices > 1 ? packs.slot : 0;
        } else if (!raw_rows) {
            thread_slots = team;
            // What native_pack_weight turns away it turns away of every
            // weight of the batch, an ldb below the row length: said here,
            // by the pack itself, before a tile runs.
            if (ldb < (transB ? K : N)
                    && native::native_pack_weight(wei_dt, raw, K, N, ldb,
                               native::kNativeLayoutPackNr, transB, packs.at(0),
                               1)
                            != status_t::success) {
                status = status_t::unimplemented;
                reason = "a weight the native layout is not packed from";
                return false;
            }
        }
    }
    // No thread reads a raw weight after the packs of the whole batch.
    if (packed != nullptr || whole_packs) raw_read_guard.release();

    std::atomic<int> tile_status {static_cast<int>(status_t::success)};
    BmmKernelContext ctx;
    ctx.layout = layout;
    ctx.trans_input = transA ? 't' : 'n';
    ctx.trans_weight = 'n';
    ctx.transA = transA;
    ctx.M = M;
    ctx.N = N;
    ctx.K = K;
    ctx.alpha = alpha;
    ctx.beta = beta;
    ctx.lda = lda;
    ctx.ldb = raw_plain ? ldb : N;
    ctx.ldc = ldc;
    ctx.src_type_size = src_type_size;
    ctx.out_type_size = out_type_size;
    ctx.kernel = matmul_algo_t::native_brgemm_blocked;
    ctx.bias = bias;
    ctx.is_weights_const = true;
    ctx.native_raw_dt = raw_plain ? wei_dt : data_type_t::none;
    ctx.native_raw_dst_dt = params.dtypes.dst;
    ctx.native_status = &tile_status;

    const auto fail = [&](status_t st) {
        int none = static_cast<int>(status_t::success);
        tile_status.compare_exchange_strong(none, static_cast<int>(st));
    };
    // The tiles of the rows r0 .. r1 of the batch, on the thread that calls
    // it: thread tid of the region of the shares, 0 without one.
    const auto run_rows_of = [&](int tid, int64_t r0, int64_t r1) {
        // Thread 0 of the region is the thread of the call, which prepared
        // first: that prepared call is its own, and no other thread's.
        const bool calling_thread = tid == 0;
        r0 = native_row_edge(r0, rows, M);
        r1 = native_row_edge(r1, rows, M);
        if (r0 >= r1) return;
        // The pack of the weight the thread is on, made when a tile reads
        // it: of weight wb, or nullptr without memory or a pack.  It lies in
        // the thread's place in the lease of the call; a thread of a call
        // that reads its raw weights, when its own prepared call does not,
        // leases one.
        native_call_packs_t own_packs;
        uint8_t *pack = nullptr;
        int held = -1;
        const auto packed_of = [&](int wb) -> const uint8_t * {
            if (!from_raw || whole_packs)
                return tile_packed + static_cast<size_t>(wb) * tile_stride;
            if (pack == nullptr) {
                if (thread_slots > 0) {
                    // One pack for each thread of the region (team).
                    if (tid < 0 || tid >= thread_slots) return nullptr;
                    pack = packs.at(static_cast<size_t>(tid));
                } else {
                    if (!own_packs.acquire(slot_bytes, 1)) return nullptr;
                    pack = own_packs.at(0);
                }
            }
            if (held != wb) {
                if (native::native_pack_weight(wei_dt,
                            raw
                                    + static_cast<size_t>(wb)
                                            * config.weight_batch_stride_bytes,
                            K, N, ldb, native::kNativeLayoutPackNr, transB,
                            pack, 1)
                        != status_t::success)
                    return nullptr;
                held = wb;
            }
            return pack;
        };
        // The prepared call of the thread: the calling thread's is ready,
        // any other prepares its own at its first matrix.
        native::native_matrix_tiles_t own_tiles;
        native::native_matrix_tiles_t &tiles
                = calling_thread ? first : own_tiles;
        bool prepared = !prepared_tiles || calling_thread;
        // The params of a tile that runs as a call of its own, where every
        // tile takes the same: a copy the call may write, made at the first
        // such tile.
        std::optional<matmul_params> tile_params;
        while (r0 < r1) {
            const int b = static_cast<int>(r0 / M);
            const int m0 = static_cast<int>(r0 % M);
            const int len
                    = static_cast<int>(std::min<int64_t>(M - m0, r1 - r0));
            const int wb = get_batch_index(b, batch_params.Batch_B);
            const uint8_t *raw_of_batch = reads_raw ? raw
                            + static_cast<size_t>(wb)
                                    * config.weight_batch_stride_bytes
                                                    : nullptr;
            const uint8_t *src_ptr = static_cast<const uint8_t *>(src)
                    + static_cast<size_t>(
                              get_batch_index(b, batch_params.Batch_A))
                            * config.src_batch_stride_bytes;
            uint8_t *dst_ptr = static_cast<uint8_t *>(dst)
                    + static_cast<size_t>(b) * config.dst_batch_stride_bytes;
            r0 += len;
            if (raw_kernels) {
                bmm_native_raw_tile(
                        m0, len, src_ptr, raw_of_batch, dst_ptr, ctx);
                continue;
            }
            if (!prepared) {
                // The check of the call reads no byte of the weight.
                prepared = true;
                (void)native::native_layout_prepare(tiles, layout, transA, M, N,
                        K, alpha, src_ptr, lda, checked, bias, beta, dst_ptr,
                        ldc, same_params);
            }
            if (raw_rows && tiles.reads_raw()) {
                if (tiles.run_rows_raw(
                            src_ptr, raw_of_batch, ldb, dst_ptr, m0, len)
                        != status_t::success)
                    fail(status_t::failure);
                continue;
            }
            if (raw_rows && raw_plain) {
                // The same sums, by the raw-weight kernels.
                bmm_native_raw_tile(
                        m0, len, src_ptr, raw_of_batch, dst_ptr, ctx);
                continue;
            }
            const uint8_t *of_batch = packed_of(wb);
            if (of_batch == nullptr) return fail(status_t::failure);
            if (tiles.ready()) {
                if (tiles.run_rows(src_ptr, of_batch, dst_ptr, m0, len)
                        != status_t::success)
                    fail(status_t::failure);
                continue;
            }
            if (!params_vary && !tile_params) tile_params.emplace(same_params);
            bmm_native_tile(b, m0, len, src_ptr, of_batch, dst_ptr, ctx, params,
                    tile_params ? &*tile_params : nullptr);
        }
    };
    // The share of thread tid.  No exception leaves it, so none leaves the
    // region or the call (the copy of a tile's params allocates): a share
    // that throws fails the call, as a tile that fails does.
    const auto run_share = [&](int tid, int64_t r0, int64_t r1) {
        try {
            run_rows_of(tid, r0, r1);
        } catch (...) { fail(status_t::failure); }
    };
    apilog_info(
            "Executing BMM LOWOHA kernel with the native BRGEMM as the "
            "kernel of its tiles, rows per thread at least ",
            grain);
    if (threaded) {
        // One region for the shares, of the team that packed the weights
        // where one did, else of the threads of the shares (team): a region
        // of the threads of the shares alone after that pack, where those
        // are fewer, would make the runtime resize its team for it, and
        // again for the pack of the next call.  Each of the first workers
        // threads takes the rows of its place, an equal count each.
        scoped_active_levels active_levels_guard(1);
#pragma omp parallel num_threads(pack_team > 1 ? pack_team : team)
        {
            const int64_t workers
                    = std::min<int64_t>(omp_get_num_threads(), shares);
            const int64_t chunk = (rows + workers - 1) / workers;
            const int tid = omp_get_thread_num();
            const int64_t r0 = tid * chunk;
            if (r0 < rows) run_share(tid, r0, std::min(rows, r0 + chunk));
        }
    } else {
        run_share(0, 0, rows);
    }
    status = static_cast<status_t>(tile_status.load());
    return true;
}

} // namespace bmm
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
