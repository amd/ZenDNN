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
#include <limits>
#include <memory>
#include "common/zendnnl_compat.hpp"
#include "lowoha_operators/common/omp_thread_control.hpp"
#include "lowoha_operators/matmul/backends/aocl/aocl_kernel.hpp"
#include "lowoha_operators/matmul/backends/onednn/onednn_kernel.hpp"
#include "lowoha_operators/matmul/backends/reference/reference_kernel.hpp"
#include "lowoha_operators/matmul/group_matmul/custom_kernel/pack.hpp"
#include "lowoha_operators/matmul/lowoha_matmul.hpp"
#include "lowoha_operators/matmul/lowoha_matmul_utils.hpp"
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

/// Whether the native BRGEMM runs a tile of m_len rows of the call: every
/// check of a call on a weight in the native layout, up to its work.
bool native_runs_tile(char layout, bool transA, int m_len, int M, int N, int K,
        float alpha, const void *src, int lda, const void *weight,
        const void *bias, float beta, void *dst, int ldc,
        const matmul_params &params, status_t &status, const char *&reason) {
    const native::native_layout_decision_t layout_rule
            = native::decide_native_layout(
                    native::native_layout_query_for(params, K, N, N, false));
    if (!layout_rule.native) {
        status = layout_rule.isa ? status_t::isa_unsupported
                                 : status_t::unimplemented;
        reason = layout_rule.reason;
        return false;
    }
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

    BmmConfig config;
    config.M = M;
    config.N = N;
    config.K = K;
    config.batch_count = batch_count;
    config.num_threads = num_threads;
    config.kernel = matmul_algo_t::native_brgemm_blocked;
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
    weight_raw_read_guard raw_read_guard(packed == nullptr);
    if (packed == nullptr) {
        const int matrices = batch_params.Batch_B > 1
                        && config.weight_batch_stride_bytes != 0
                ? batch_params.Batch_B
                : 1;
        const uint8_t *raw = static_cast<const uint8_t *>(weight);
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

    // The tiles of the plan: whole blocks of M_block rows, and the rows
    // left.  A one-row tile runs on other kernels than a longer one.
    BmmPlan plan;
    plan.M_block = M;
    if (num_threads > 1) plan = plan_bmm(config);
    const int M_block = std::min(std::max(plan.M_block, 1), M);
    const int last = M % M_block;
    const void *checked = packed != nullptr ? packed : weight;
    if (!native_runs_tile(layout, transA, M_block, M, N, K, alpha, src, lda,
                checked, bias, beta, dst, ldc, params, status, reason))
        return false;
    if (last != 0
            && !native_runs_tile(layout, transA, last, M, N, K, alpha, src, lda,
                    checked, bias, beta, dst, ldc, params, status, reason))
        return false;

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
    raw_execution = raw_plain;

    // The weight of each batch in the native layout.
    native::native_bmm_pack_arena_t own;
    const uint8_t *tile_packed = static_cast<const uint8_t *>(packed);
    size_t tile_stride = packed_stride;
    if (packed == nullptr && !raw_plain) {
        const int matrices = batch_params.Batch_B > 1
                        && config.weight_batch_stride_bytes != 0
                ? batch_params.Batch_B
                : 1;
        // The tile checks took K and N: the layout holds the weight.
        const size_t one = native::native_packed_bytes(
                wei_dt, K, N, native::kNativeLayoutPackNr);
        if (one == 0
                || static_cast<size_t>(matrices)
                        > std::numeric_limits<size_t>::max() / one) {
            status = status_t::unimplemented;
            reason = "a batch of weights past the size of a buffer";
            return false;
        }
        own = native::acquire_native_bmm_pack_arena(
                one * static_cast<size_t>(matrices));
        if (!own) {
            status = status_t::unimplemented;
            reason = "no memory for the native layout of the batch";
            return false;
        }
        uint8_t *out = static_cast<uint8_t *>(own.data());
        const uint8_t *raw = static_cast<const uint8_t *>(weight);
        std::atomic<int> pack_status {static_cast<int>(status_t::success)};
        const auto pack_one = [&](int b, int threads) {
            const status_t st = native::native_pack_weight(wei_dt,
                    raw
                            + static_cast<size_t>(b)
                                    * config.weight_batch_stride_bytes,
                    K, N, ldb, native::kNativeLayoutPackNr, transB,
                    out + static_cast<size_t>(b) * one, threads);
            if (st != status_t::success) {
                int none = static_cast<int>(status_t::success);
                pack_status.compare_exchange_strong(none, static_cast<int>(st));
            }
        };
        const int pack_parts = native::native_pack_part_count(
                wei_dt, K, N, native::kNativeLayoutPackNr, transB);
        if (pack_parts <= 0) {
            status = status_t::unimplemented;
            reason = "a weight the native layout is not packed from";
            return false;
        }
        const int64_t pack_work = static_cast<int64_t>(matrices) * pack_parts;
        constexpr size_t kCooperativePackBytes = size_t {1} << 20;
        const bool cooperative = matrices < num_threads
                && one >= kCooperativePackBytes && pack_parts > 1;
        // Keep the tile-team width. A few large matrices split into independent
        // matrix/part work; numerous or small matrices retain matrix ownership
        // and its cache locality.
        if (matrices > 1 && num_threads > 1 && !omp_in_parallel()) {
#pragma omp parallel for num_threads(num_threads) schedule(static)
            for (int64_t i = 0; i < (cooperative ? pack_work : matrices); ++i) {
                if (!cooperative) {
                    pack_one(static_cast<int>(i), 1);
                } else {
                    const int b = static_cast<int>(i / pack_parts);
                    const int part = static_cast<int>(i % pack_parts);
                    const status_t st = native::native_pack_weight_part(wei_dt,
                            raw
                                    + static_cast<size_t>(b)
                                            * config.weight_batch_stride_bytes,
                            K, N, ldb, native::kNativeLayoutPackNr, transB,
                            out + static_cast<size_t>(b) * one, part);
                    if (st != status_t::success) {
                        int none = static_cast<int>(status_t::success);
                        pack_status.compare_exchange_strong(
                                none, static_cast<int>(st));
                    }
                }
            }
        } else {
            for (int b = 0; b < matrices; ++b)
                pack_one(b, omp_in_parallel() ? 1 : num_threads);
        }
        if (pack_status.load() != static_cast<int>(status_t::success)) {
            status = status_t::unimplemented;
            reason = "a weight the native layout is not packed from";
            return false;
        }
        tile_packed = out;
        tile_stride = matrices > 1 ? one : 0;
    }
    if (!raw_plain) raw_read_guard.release();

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
    ctx.native_packed = tile_packed;
    ctx.native_packed_stride = tile_stride;
    ctx.native_raw_dt = raw_plain ? wei_dt : data_type_t::none;
    ctx.native_raw_dst_dt = params.dtypes.dst;
    ctx.native_status = &tile_status;

    // The tiles read their params and copy what they change.
    matmul_params tile_params = params;
    matmul_batch_params_t tile_batch = batch_params;
    apilog_info(
            "Executing BMM LOWOHA kernel with the native BRGEMM as the "
            "kernel of its tiles, M_block=",
            M_block);
    if (num_threads > 1) {
        const auto process_tile
                = [&](int batch_idx, int m_start, int m_len,
                          const uint8_t *src_ptr, const uint8_t *weight_ptr,
                          uint8_t *dst_ptr) {
            bmm_tile_execute(batch_idx, m_start, m_len, src_ptr, weight_ptr,
                    dst_ptr, ctx, tile_params, tile_batch);
        };
        scoped_active_levels active_levels_guard(1);
        if (plan.use_zendnnl_parallel) {
            run_parallel_zendnnl(src, weight, dst, config, tile_batch, M_block,
                    process_tile);
        } else {
            run_parallel_omp(src, weight, dst, config, tile_batch, M_block,
                    process_tile);
        }
    } else {
        for (int b = 0; b < batch_count; ++b) {
            const uint8_t *src_ptr = static_cast<const uint8_t *>(src)
                    + get_batch_index(b, batch_params.Batch_A)
                            * config.src_batch_stride_bytes;
            const uint8_t *weight_ptr = static_cast<const uint8_t *>(weight)
                    + get_batch_index(b, batch_params.Batch_B)
                            * config.weight_batch_stride_bytes;
            uint8_t *dst_ptr = static_cast<uint8_t *>(dst)
                    + static_cast<size_t>(b) * config.dst_batch_stride_bytes;
            bmm_tile_execute(b, 0, M, src_ptr, weight_ptr, dst_ptr, ctx,
                    tile_params, tile_batch);
        }
    }
    status = static_cast<status_t>(tile_status.load());
    return true;
}

} // namespace bmm
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
