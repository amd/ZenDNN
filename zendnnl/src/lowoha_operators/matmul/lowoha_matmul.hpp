/********************************************************************************
# * Copyright (c) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# *
# * Licensed under the Apache License, Version 2.0 (the "License");
# * you may not use this file except in compliance with the License.
# * You may obtain a copy of the License at
# *
# *     http://www.apache.org/licenses/LICENSE-2.0
# *
# * Unless required by applicable law or agreed to in writing, software
# * distributed under the License is distributed on an "AS IS" BASIS,
# * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# * See the License for the specific language governing permissions and
# * limitations under the License.
# *******************************************************************************/

#ifndef _LOWOHA_MATMUL_HPP
#define _LOWOHA_MATMUL_HPP

#include <cmath>
#include <cstring>
#include <vector>

#include "common/zendnnl_api.hpp"
#include "lowoha_operators/matmul/group_matmul/group_matmul_direct.hpp"
#include "lowoha_operators/matmul/lowoha_common.hpp"
#include "lowoha_operators/matmul/routed_moe/routed_moe.hpp"
#include "operators/matmul/matmul_context.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {

/**
 * @brief Entry function for different backends supported by ZenDNNL
 */
void matmul_kernel_wrapper(char layout, char transA, char transB, int M, int N,
        int K, float alpha, const void *A, int lda, const void *B, int ldb,
        float beta, void *C, int ldc, matmul_data_types &dtypes,
        zendnnl::common::matmul_algo_t &kernel, char mem_format_a,
        char mem_format_b, matmul_params &lowoha_param,
        matmul_batch_params_t &batch_params, const void *bias,
        bool is_weights_const);

/**
 * @brief Execute single Matrix Multiplication (Matmul) for batch_count == 1
 *
 * This function handles all single matrix multiplication scenarios including:
 * - Auto-tuner based kernel selection
 * - Native BRGEMM routing
 * - Standard matmul kernel execution
 */
void matmul_execute(const char layout, const bool transA, const bool transB,
        const int M, const int N, const int K, const float alpha,
        const void *src, const int lda, const void *weight, const int ldb,
        const void *bias, const float beta, void *dst, const int ldc,
        const bool is_weights_const, const size_t src_type_size,
        const size_t out_type_size, const int num_threads,
        matmul_algo_t &kernel, matmul_params &params,
        matmul_batch_params_t &batch_params, unsigned int auto_version);

/**
 * @brief Execute matrix multiplication with automatic kernel selection and optimization
 *
 * This function performs C = alpha * op(A) * op(B) + beta * C + fused post-ops.
 *
 * @param layout           Memory layout ('r' for row-major, 'c' for column-major)
 * @param transA           Whether to transpose matrix A
 * @param transB           Whether to transpose matrix B
 * @param M                Number of rows in A and C
 * @param N                Number of columns in B and C
 * @param K                Number of columns in A and rows in B
 * @param alpha            Scaling factor for A*B
 * @param src              Pointer to matrix A data
 * @param lda              Leading dimension of A
 * @param weight           Pointer to matrix B data
 * @param ldb              Leading dimension of B
 * @param bias             Optional bias vector (can be nullptr)
 * @param beta             Scaling factor for existing C values
 * @param dst              Pointer to matrix C data
 * @param ldc              Leading dimension of C
 * @param is_weights_const Whether the weights are constant (enables caching)
 * @param batch_params  Batch sizes and optional batch strides (read-only).
 * @param params        Matmul configuration (read-only). The library
 *     builds an internal working copy for reorder dispatch, kernel
 *     selection, and post-op normalization so the caller's struct can be
 *     reused across calls without reset.
 * @param gated_act     Optional gated activation applied in-place after GEMM:
 *     dst[:, 0:N/2] = act(gate) * up. Uses the same contract as
 *     @c group_matmul_direct; nullptr or @c act==none disables it. An active
 *     gated activation is supported only for a single batch and is dispatched
 *     through the one-op grouped path, or the native BRGEMM when the call
 *     asks for it. @c gelu_tanh_and_mul runs only on the native BRGEMM: on
 *     any other route the call returns @c status_t::unimplemented. See
 *     @c matmul_gated_act_params.
 *
 * @note Thread safety: This entry point does not mutate the @c matmul_params or
 *       @c matmul_batch_params_t objects themselves. Callers may share them
 *       concurrently only if any writable buffers referenced by them (e.g.,
 *       @c quant_params.src_scale.buff / @c quant_params.src_zp.buff) are
 *       thread-local, or left nullptr so the library allocates per-call scratch.
 *
 * @note native_brgemm_blocked uses the native kernels with persistent weight
 *       packing; process-wide selection may use weight cache mode 2 in place.
 *       native_brgemm uses the same kernels but always packs transiently.
 *       With both selectors unset, supported single BF16, F32, F16, INT8 and
 *       DA8W4 calls default to native_brgemm_blocked; A16W4 keeps its
 *       main-flow kernel.
 *       As the algorithm a call names, both serve only a single matrix: a
 *       batched call that names one takes its kernel from the batched
 *       route. A safe refusal on raw weights may go to the normal fallback.
 *       A native prepack fails closed unless it is A16W4 WOQ, which uses the
 *       existing native-to-AOCL adapter. Native BMM selection is otherwise
 *       terminal.
 *
 * @note The tiles of a batched call without @c lowoha_algo run on the
 *       native BRGEMM by default (ZENDNNL_BMM_ALGO defaults to 3), or under
 *       explicit ZENDNNL_BMM_ALGO=3 or 6. The batched layer partitions the
 *       call as for any kernel, and each of its Batch_B weights is packed
 *       into the native layout once for the call (nothing is cached, no
 *       buffer of the caller is written, under either ID). The result has
 *       the bits of one native BRGEMM call per
 *       matrix, and the tiles take every form a single call on the native
 *       BRGEMM takes (an f16 destination or bias on a CPU without
 *       AVX512-FP16 included). A call that quantizes the bf16 / f32
 *       source of an s8 weight has the source of its batch quantized once,
 *       as for any kernel, and its tiles run on the quantized rows, over raw
 *       or native-prepacked weights. A call whose tiles the native BRGEMM
 *       do not run returns their status with dst untouched. A batched call on native
 *       prepacks
 *       (@c mem_format_b 'r' with a native @c lowoha_algo, or without
 *       @c lowoha_algo under ZENDNNL_MATMUL_ALGO=3: a reorder_direct
 *       prepack of the native layout for each weight of the batch,
 *       batch_stride_wei elements apart, or one the batch shares) runs its
 *       tiles over them where they lie in a process that names a native
 *       algorithm for its single or its batched calls
 *       (ZENDNNL_MATMUL_ALGO or ZENDNNL_BMM_ALGO of 3 or 6), whatever the
 *       other names. With BMM explicitly set to a non-native algorithm,
 *       such a call keeps the route it had: a prepack the batch shares is
 *       converted for AOCL-DLP and several prepacks are refused.
 *
 * @warning A weight buffer rewritten in place by process-wide
 *       native_brgemm_blocked may thereafter be read only by matmul_direct
 *       routes that perform the native image checks. Do not pass that buffer
 *       to the Tensor Operator API, group_matmul_direct, backend entry points,
 *       or any other API/route that bypasses those checks: it can interpret
 *       the packed image as a raw weight. Replace or restore the weight before
 *       changing routes.
 *
 * @return status_t::success on successful execution; otherwise an error
 *         status: status_t::isa_unsupported on a CPU without the instruction
 *         set the call needs (AVX512-FP16 for f16 data, or the native
 *         BRGEMM's above), status_t::unimplemented for a call the selected
 *         kernel does not implement, status_t::failure for any other error.
 */

ZENDNNL_API status_t matmul_direct(const char layout, const bool transA,
        const bool transB, const int M, const int N, const int K,
        const float alpha, const void *src, const int lda, const void *weight,
        const int ldb, const void *bias, const float beta, void *dst,
        const int ldc, const bool is_weights_const,
        const matmul_batch_params_t &batch_params, const matmul_params &params,
        const matmul_gated_act_params *gated_act = nullptr);

/**
 * @brief The error status matmul_direct returns for a call because the
 *        native BRGEMM takes it and does not serve it, without running it.
 *
 * For a call that passes matmul_direct's input checks and that the native
 * BRGEMM takes (one that asks for it, or on a buffer it rewrote in place):
 * the status matmul_direct returns for it when the native BRGEMM does not
 * serve it, with @p reason (when not null) naming why, as its error line
 * does.  success for any other call.  Takes the arguments of
 * matmul_direct.  Writes none of the caller's buffers: a bf16 / f32 source
 * it quantizes goes into buffers of its own, with its scales and zero
 * points.
 */
status_t native_brgemm_refusal(const char layout, const bool transA,
        const bool transB, const int M, const int N, const int K,
        const float alpha, const void *src, const int lda, const void *weight,
        const int ldb, const void *bias, const float beta, void *dst,
        const int ldc, const bool is_weights_const,
        const matmul_batch_params_t &batch_params, const matmul_params &params,
        const matmul_gated_act_params *gated_act = nullptr,
        const char **reason = nullptr);

/**
 * @brief Execute group matmul operations (e.g. MoE experts)
 *
 * This function performs multiple independent matrix multiplications in sequence.
 * Each operation computes: C[i] = alpha[i] * op(A[i]) * op(B[i]) + beta[i] * C[i] + fused post-ops
 *
 * @param layout           Vector of memory layouts ('r' for row-major, 'c' for column-major)
 * @param transA           Vector of transpose flags for matrix A
 * @param transB           Vector of transpose flags for matrix B
 * @param M                Vector of row counts for A and C
 * @param N                Vector of column counts for B and C
 * @param K                Vector of column counts for A and row counts for B
 * @param alpha            Vector of scaling factors for A*B
 * @param src              Vector of pointers to matrix A data
 * @param lda              Vector of leading dimensions for A
 * @param weight           Vector of pointers to matrix B data
 * @param ldb              Vector of leading dimensions for B
 * @param bias             Vector of optional bias pointers (can contain nullptr)
 * @param beta             Vector of scaling factors for existing C values
 * @param dst              Vector of pointers to matrix C data
 * @param ldc              Vector of leading dimensions for C
 * @param is_weights_const Vector of flags indicating if weights are constant (enables caching)
 * @param params           Vector of per-expert configuration (read-only at the
 *                         API boundary). `group_matmul_direct` copies into
 *                         internal `exec_params` before reorder dispatch and
 *                         kernel execution so the same vector can be reused
 *                         across calls. For MoE workloads the caller may also set the optional
 *                         prepack-extras hint on `params[0]`:
 *                           - `params[0].active_matmul` = number of firing experts
 *                             (must satisfy `active_matmul <= M.size()`).
 *                           - `params[0].total_matmul`  = total expert weight slots
 *                             carried in the call (`>= active_matmul`; `0` means
 *                             "no prepack-extras tail").
 *                         Two input-side sizing patterns are both accepted:
 *                           (a) Compact:  `M.size() == active_matmul`  — input
 *                               vectors carry only the firing experts.
 *                           (b) Padded:   `M.size() == total_matmul`  with
 *                               `M[active_matmul..total_matmul) == 0` placeholders
 *                               — the dispatcher skips the zero-M slots.
 *                         Weight-side sizing depends on whether the caller
 *                         supplies a prepack-extras tail:
 *                           (i)  No tail (`total_matmul == 0` OR
 *                                `total_matmul == active_matmul`): all per-
 *                                expert vectors — weight-side
 *                                (`weight`, `K`, `N`, `ldb`, `transB`,
 *                                `is_weights_const`) and the rest (alpha,
 *                                bias, beta, ldc, params, ...) — need only
 *                                be `>= active_matmul`.
 *                           (ii) With tail (`total_matmul > active_matmul`,
 *                                the rotating-experts MoE case): the six
 *                                weight-side prepack vectors above must be
 *                                `>= total_matmul` so the prepack module
 *                                can warm every advertised expert without
 *                                silent truncation.  All other vectors still
 *                                need only `>= active_matmul`.  Sizes
 *                                shorter than `total_matmul` on the six
 *                                weight-side vectors are rejected by the
 *                                dispatcher up front (no silent
 *                                under-warming).
 *                         The dispatcher always computes only the first
 *                         `active_matmul` GEMMs.  When
 *                         `ZENDNNL_GRP_MATMUL_PREPACK=1` (the default), it
 *                         eagerly pre-warms the weight cache for ALL
 *                         `total_matmul` experts so any future firing hits
 *                         a warm cache.  Leave both fields at `0` for the
 *                         legacy contract: every per-expert vector must be
 *                         exactly `num_ops = M.size()` long and every
 *                         supplied weight fires.  See
 *                         `docs/operator/low_overhead_operator/lowoha_group_matmul_operator.md`
 *                         (Framework prepack-extras contract) for a worked
 *                         example.
 * @param moe_postop       Optional MoE weighted-reduce over pre-gathered expert rows;
 *                         nullptr disables (default). Parallel mode only; see
 *                         group_matmul_moe_postop_params.
 * @param gated_act        Optional gated activation applied in-place after GEMM
 *                         and before moe_postop: dst[:, 0:dim] = act(gate) * up
 *                         where dim = N/2. Requires N even and dst dtype
 *                         f32, bf16, or f16. nullptr disables (default).
 *                         Parallel mode only;
 *                         see grp_matmul_gated_act_params.
 * @param fused_moe        Optional fused MoE parameters describing the full
 *                         Op1 (gate+up) → activation → Op2 (down_proj) block
 *                         in a single call. V1 executes this flow as two
 *                         passes for every GRP_ALGO: Pass 1 runs Op1 plus
 *                         the gated activation via the parallel dispatcher
 *                         (honoring ZENDNNL_GRP_MATMUL_ALGO), Pass 2 runs
 *                         Op2 via the same dispatcher. When moe_postop is
 *                         also provided, the weighted reduce runs afterward
 *                         in its own pass. Under an N-tile flat parallel
 *                         request (see ZENDNNL_GRP_MATMUL_ALGO), a call of two
 *                         or more operations of the requested phase runs Op1,
 *                         the activation, Op2 and the reduce in one parallel
 *                         region instead, or fails as below.
 *                         nullptr disables (default).
 *
 * @note Process-wide native BRGEMM modes apply to matmul_direct only, so
 *       grouped operations run on their normal backend. A native
 *       per-operation algorithm is likewise treated as unset.
 *
 * @return status_t::success if all operations succeed, status_t::failure if
 *         any operation fails. Under an N-tile flat parallel request, a
 *         grouped call (any call but a sequential chain) of the requested
 *         phase that N-tile flat parallel cannot serve returns
 *         status_t::unimplemented, with the
 *         reason in the API log, before writing anything; and one for which an
 *         allocation fails returns status_t::memory_bad_size or
 *         status_t::memory_bad_storage, after which the next call packs again.
 */
ZENDNNL_API status_t group_matmul_direct(const std::vector<char> &layout,
        const std::vector<bool> &transA, const std::vector<bool> &transB,
        const std::vector<int> &M, const std::vector<int> &N,
        const std::vector<int> &K, const std::vector<float> &alpha,
        const std::vector<const void *> &src, const std::vector<int> &lda,
        const std::vector<const void *> &weight, const std::vector<int> &ldb,
        const std::vector<const void *> &bias, const std::vector<float> &beta,
        const std::vector<void *> &dst, const std::vector<int> &ldc,
        const std::vector<bool> &is_weights_const,
        const std::vector<matmul_params> &params,
        const group_matmul_moe_postop_params *moe_postop = nullptr,
        const grp_matmul_gated_act_params *gated_act = nullptr,
        const grp_matmul_fused_moe_params *fused_moe = nullptr);

/**
 * @brief Clear AOCL DLP matmul weight caches and their shared GGML sources.
 *
 * Grp_matmul/CK layouts are cleared first because they may be pointer-keyed
 * derivatives of the same GGML normalization.  AOCL's typed LRUs, symquant,
 * WOQ, W4A8 and zero-point compensation follow, then the shared GGML unpack
 * allocation.  The next GGML call rebuilds from the caller's immutable pack.
 * Native layouts are not cleared.  This API remains a no-op in a build
 * without AOCL-DLP.
 *
 * At weight cache mode 2 this also drops grouped/AOCL in-place records, but
 * cannot restore caller-owned buffers they rewrote.  Free/replace those
 * buffers, or reload their raw weights, before reuse.
 *
 * @note Call only during a quiescent window: no in-flight matmul/group_matmul
 *       and no thread holding cached weight pointers. Not safe inside an OMP
 *       parallel region.
 */
ZENDNNL_API void clear_matmul_aocl_weight_caches();

/**
 * @brief Clear the calling thread's AOCL DLP post-op metadata cache.
 *
 * The cache is per-thread and keyed by weight pointer. After this call,
 * subsequent AOCL post-op setup on this thread rebuilds metadata until
 * the cache is repopulated.
 *
 * No-op when ZenDNNL is built without AOCL-DLP (`ZENDNNL_DEPENDS_AOCLDLP=0`).
 *
 * @note Same quiescent-window contract as @ref clear_matmul_aocl_weight_caches.
 *       Only the calling thread is cleared.
 */
ZENDNNL_API void clear_matmul_aocl_postop_metadata_cache();

/**
 * @brief Clear oneDNN blocked matmul weight cache.
 *
 * No-op when ZenDNNL is built without oneDNN (`ZENDNNL_DEPENDS_ONEDNN=0`).
 *
 * @note Same quiescent-window contract as @ref clear_matmul_aocl_weight_caches.
 */
ZENDNNL_API void clear_matmul_onednn_weight_caches();

/**
 * @brief Clear native weight caches and their shared GGML sources.
 *
 * Drops native layouts, native BMM pack arenas, native-derived AOCL fallback
 * prepacks, widened F16 sources and staged rows, then the shared GGML
 * allocation.  The latter is recreated from its immutable pack.  Ordinary
 * grp_matmul/CK and AOCL layouts are not cleared.
 *
 * At weight cache mode 2 this cannot restore caller-owned buffers that native
 * rewrote.  Free/replace those buffers, or reload their raw weights, before
 * reuse.
 *
 * @note Same quiescent-window contract as @ref clear_matmul_aocl_weight_caches.
 */
ZENDNNL_API void clear_matmul_native_weight_caches();

/**
 * @brief Clear grp_matmul packed weight caches.
 *
 * Drops the process-wide, pointer-keyed pack arenas used by
 * @c matmul_algo_t::moe_custom_kernel: BF16, DQ-INT8, FP16, and W4A8
 * (S4). Also drops the N-tile f32 weight-scale memo that the INT8
 * custom-kernel path keys by scale-buffer pointer.
 *
 * Under @c ZENDNNL_MATMUL_WEIGHT_CACHE=2, eligible BF16, FP16, and
 * capacity-qualified INT8 calls store an in-place sentinel so a later call
 * reuses the caller's buffer as the packed weight. Clearing removes that
 * sentinel, so the next call repacks from the bytes currently in the buffer.
 * Call this after
 * replacing or freeing those weights, in the same quiescent window as
 * the other clears — not between inferences that still rely on an
 * in-place pack already written into the buffer.
 *
 * Also drops the prepack fingerprint and AUTO mixed-in-place warm
 * latches, so the next @ref group_matmul_direct repacks instead of
 * treating the cleared arenas as already warm. SwiGLU-OAI depends on
 * that re-warm: its ALGO 3 path records a fingerprint for both the
 * custom-kernel pack and the AOCL per-tile reorder.
 *
 * Also drops every N-tile flat parallel pack, made for routed or grouped calls,
 * and every routed layer's N-tile flat parallel state, as
 * @ref group_matmul_routed_moe_flush_weight_cache does.
 *
 * Does not clear the routed fast executor's packed weights
 * (@ref group_matmul_routed_moe_flush_weight_cache).
 *
 * @note Same quiescent-window contract as @ref clear_matmul_aocl_weight_caches.
 */
ZENDNNL_API void clear_grp_matmul_weight_caches();

/**
 * @brief Clear AOCL, oneDNN, native, grp_matmul, and shared GGML unpack
 *        weight caches, plus the calling thread's AOCL post-op metadata cache.
 *
 * Preferred entry point when releasing cached reordered weights on
 * model unload, swap, or heap-address reuse. Covers the caches used by
 * @ref matmul_direct and the custom-kernel packs used by
 * @ref group_matmul_direct (including fused FFN / MoE paths that
 * dispatch @c matmul_algo_t::moe_custom_kernel).
 * Dependent native, grp_matmul, AOCL, and oneDNN layouts are released before
 * the GGML raw buffers they may use as pointer-keyed sources.
 *
 * Under @c ZENDNNL_MATMUL_WEIGHT_CACHE=2 this also removes in-place
 * sentinels. Call only after replacing or releasing those weights; reusing
 * an already-packed buffer after this call would repack the packed bytes.
 *
 * Also drops the prepack fingerprint, and every N-tile flat parallel pack and
 * routed layer state, via @ref clear_grp_matmul_weight_caches. Does not clear
 * the routed fast executor's packed weights
 * (@ref group_matmul_routed_moe_flush_weight_cache).
 *
 * @note Same quiescent-window contract as @ref clear_matmul_aocl_weight_caches.
 */
ZENDNNL_API void clear_matmul_weight_caches();

} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif
