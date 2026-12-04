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

#ifndef MATMUL_BMM_KERNEL_HPP
#define MATMUL_BMM_KERNEL_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include "lowoha_operators/matmul/lowoha_common.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace bmm {

/// Callback signature for the parallel tile loops in the looper.
///
/// The looper computes per-batch source/weight/dst pointers and passes them
/// together with the (batch, m_start, m_len) coordinates.  The kernel module
/// provides the default implementation via bmm_tile_execute().
using bmm_tile_callback_t = std::function<void(int batch_idx, int m_start,
        int m_len, const uint8_t *src_ptr, const uint8_t *weight_ptr,
        uint8_t *dst_ptr)>;

/// Invariant context shared across all tiles within a single BMM invocation.
///
/// Filled once by the looper and passed by const-reference to every
/// bmm_tile_execute() call.  Analogous to the captured closure state of
/// the original process_tile lambda, but explicit so the kernel module
/// has no implicit dependency on the looper's stack frame.
struct BmmKernelContext {
    char layout;
    char trans_input;
    char trans_weight;
    bool transA;
    /// Rows of each batch.
    int M = 0;
    int N;
    int K;
    float alpha;
    float beta;
    int lda;
    int ldb;
    int ldc;
    size_t src_type_size;
    size_t out_type_size;
    matmul_algo_t kernel;
    const void *bias;
    bool is_weights_const;
    /// Shared tiles that sum raw B columns. Forces out-of-place, because
    /// clearing the capacity still allows WC=2 when the blocked image
    /// equals k*n. False on the single-thread path.
    bool force_shared_wei_out_of_place = false;
    /// The plain raw-weight kernels of bmm_native_raw_tile: the type of the
    /// raw weights (bf16 or f32) and of the destination.  none for a call
    /// whose tiles read the native layout.
    data_type_t native_raw_dt = data_type_t::none;
    data_type_t native_raw_dst_dt = data_type_t::none;
    /// Where a tile of bmm_native_execute that the native BRGEMM does not
    /// run leaves its status, as an int: the first such status stays.
    std::atomic<int> *native_status = nullptr;
};

/// Whether the tiles of a batched call of M rows on the native BRGEMM read
/// the binary post-op operands of params: each a scalar, a row of N values,
/// or a matrix of M rows of N values for the call or for each batch (dims
/// {M, N}, {1, M, N} or {batch, M, N}), the rows leading_dim values apart
/// (N when not set).
bool bmm_native_reads_operands(
        const matmul_params &params, int batch_count, int M, int N);

/// Makes params, those of a batched call of M rows, the params of its tile
/// (batch_idx, m_start, m_len) as a call of the native BRGEMM on a weight in
/// the native layout (a native prepack: mem_format_b 'r' with lowoha_algo
/// native_brgemm), on the calling thread.  A matrix operand of a binary
/// post-op becomes the m_len rows of the tile in its batch, and a source
/// scale of a value per row (or per row and group) those of the tile's
/// rows, in two dimensions (that of a batched source the call quantized has
/// three, {1, M, G}).
/// For params bmm_native_reads_operands takes.
void bmm_native_tile_params(matmul_params &params, int batch_idx, int m_start,
        int m_len, int M, int N);

/// Whether the params of the tiles of a batched call of M rows on the native
/// BRGEMM differ from tile to tile (bmm_native_tile_params): a binary
/// operand that is a matrix (of the call or of each batch), or a source
/// scale or zero point of a value per row.  When they do not, the params of
/// one tile are those of every tile.
/// For params bmm_native_reads_operands takes.
bool bmm_native_tile_params_vary(const matmul_params &params, int M, int N);

/// The rows m_start .. m_start + m_len of one matrix of a plain batched
/// call on the raw-weight kernels (ctx.native_raw_dt, ctx.native_raw_dst_dt):
/// from src_ptr into dst_ptr (the batch's source and destination), on the
/// raw [K, N] weight of the batch at raw_weight, ctx.ldb apart, which it
/// reads where it lies.  A row is the same sums whatever rows run with it.
/// For a row-major call without transposes, alpha 1, beta 0, no bias and no
/// post-op, of bf16 operands into bf16 or f32, or of f32 operands.
void bmm_native_raw_tile(int m_start, int m_len, const uint8_t *src_ptr,
        const uint8_t *raw_weight, uint8_t *dst_ptr,
        const BmmKernelContext &ctx);

/// One tile of a batched call on the native BRGEMM: the rows m_start ..
/// m_start + m_len of batch batch_idx as a call of the native BRGEMM on the
/// calling thread, from src_ptr into dst_ptr (the batch's source and
/// destination), on the weight of the batch in the native layout at packed,
/// which it reads where it lies.  tile_params: the params of the tile where
/// they do not vary (bmm_native_tile_params_vary), a copy of the calling
/// thread's that the call may write; nullptr to make them of params, the
/// params of the batched call, for this tile.  A tile the native BRGEMM
/// does not run leaves its status in ctx.native_status.
void bmm_native_tile(int batch_idx, int m_start, int m_len,
        const uint8_t *src_ptr, const uint8_t *packed, uint8_t *dst_ptr,
        const BmmKernelContext &ctx, const matmul_params &params,
        matmul_params *tile_params);

/// Execute a single BMM tile: compute A/C sub-matrix pointers, apply
/// per-batch and per-row post-op offsets, then dispatch to the selected
/// backend (oneDNN, AOCL DLP, or reference).
///
/// This is the BMM equivalent of a GEMM microkernel call: it processes
/// one (batch_idx, m_start, m_len) work item with no threading or
/// tiling decisions.
///
/// @param batch_idx  Batch index (used for 3-D post-op offset)
/// @param m_start    Starting row within the batch
/// @param m_len      Number of rows in this tile
/// @param src_ptr    Batch-offset source pointer
/// @param weight_ptr Batch-offset weight pointer
/// @param dst_ptr    Batch-offset destination pointer
/// @param ctx        Invariant context for the full BMM invocation
/// @param params     Matmul params (post-ops will be copied and offset)
/// @param batch_params Batch parameters (Batch_A, Batch_B)
void bmm_tile_execute(int batch_idx, int m_start, int m_len,
        const uint8_t *src_ptr, const uint8_t *weight_ptr, uint8_t *dst_ptr,
        const BmmKernelContext &ctx, matmul_params &params,
        matmul_batch_params_t &batch_params);

} // namespace bmm
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_BMM_KERNEL_HPP
