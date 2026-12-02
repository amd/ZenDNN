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

#ifndef MATMUL_BMM_LOOPER_HPP
#define MATMUL_BMM_LOOPER_HPP

#include "lowoha_operators/matmul/lowoha_common.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace bmm {

/// BMM entry point (restructured).
///
/// Owns: planning (via plan_bmm), parallelization strategy selection,
///       batch-stride computation, OMP / zendnnl_parallel_for regions,
///       batch × M-block tile loops, specialized dispatch to
///       batched_sgemm and oneDNN backends.
/// Calls: bmm_tile_execute from kernel/ for each work item.
///
/// This is the batched-matmul execution entry point.
void bmm_execute(const char layout, const bool transA, const bool transB,
        const int M, const int N, const int K, const float alpha,
        const void *src, const int lda, const void *weight, const int ldb,
        const void *bias, const float beta, void *dst, const int ldc,
        const bool is_weights_const, matmul_batch_params_t &batch_params,
        const size_t src_type_size, const size_t weight_type_size,
        const size_t out_type_size, const int num_threads,
        matmul_algo_t &kernel, matmul_params &params);

/// A batched call with the native BRGEMM as the kernel of its tiles.
///
/// The layer is the one of bmm_execute: the planner blocks M, and the
/// parallel loops run the batch x M-block tiles.  Each tile is a call of the
/// native BRGEMM on the calling thread (bmm_tile_execute), over the weight
/// of its batch in the native layout (native_pack_weight), which every tile
/// of the batch reads where it lies.
///
/// packed null: weight holds the Batch_B raw matrices of the call ([K, N]
/// ldb apart, [N, K] with transB), batch_stride_wei elements apart (by
/// default a matrix apart).  Each is packed into the native layout once for
/// the call, into a bounded reusable scratch arena, except eligible plain
/// BF16/F32 decode or narrow-N calls whose kernels read the raw weight.
/// No weight layout is cached and no caller buffer is written.
/// packed not null: the matrices already in the native layout (native
/// prepacks), packed_stride bytes apart (one shared matrix when 0), read
/// where they lie; weight is not read.
///
/// Returns false when the native BRGEMM does not run the tiles of the call,
/// with status what it turns them away with (unimplemented, isa_unsupported,
/// or failure) and reason naming why, as a string literal: the call
/// quantizes its source (matmul_direct quantizes the batch first and passes
/// the quantized rows), its weight is of a type the tiles do not pack or is
/// reordered or packed, a binary operand is no scalar, row or matrix of the
/// batch, or the native BRGEMM does not serve a tile's form
/// (native_layout_check).  dst and the weight are then untouched.
/// Returns true when the tiles ran, with status success, or the status of
/// the first tile that failed (dst is then partly written).
///
/// For a row-major or column-major call of batch_count > 1 that
/// matmul_direct's checks took, with num_threads the threads of its
/// parallel regions.
bool bmm_native_execute(const char layout, const bool transA, const bool transB,
        const int M, const int N, const int K, const float alpha,
        const void *src, const int lda, const void *weight, const int ldb,
        const void *bias, const float beta, void *dst, const int ldc,
        const matmul_batch_params_t &batch_params, const int num_threads,
        const matmul_params &params, const void *packed,
        const size_t packed_stride, status_t &status, const char *&reason,
        bool &raw_execution);

} // namespace bmm
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_BMM_LOOPER_HPP
