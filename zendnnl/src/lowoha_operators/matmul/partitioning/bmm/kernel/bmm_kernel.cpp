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

#include "lowoha_operators/matmul/partitioning/bmm/kernel/bmm_kernel.hpp"

#include <immintrin.h>

#include "common/bfloat16.hpp"
#include "common/zendnnl_compat.hpp"
#include "lowoha_operators/matmul/backends/aocl/aocl_kernel.hpp"
#include "lowoha_operators/matmul/backends/onednn/onednn_kernel.hpp"
#include "lowoha_operators/matmul/backends/reference/reference_kernel.hpp"
#include "lowoha_operators/matmul/lowoha_matmul_utils.hpp"
#include "lowoha_operators/matmul/matmul_native/native_matmul.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace bmm {

namespace {

/// One value per row, or per row and group ({M, 1}, {M, G}, or the batched
/// {1, M, G}), becomes the quantization data of the tile's rows. Returns the
/// number of values per row, 0 when q is not sliced.
int64_t slice_src_quant(matmul_quantization_params_t::matmul_quant_t &q,
        int m_start, int m_len, int M) {
    const int64_t count = checked_quant_param_num_elements(q.dims);
    if (q.buff != nullptr && m_len < M && count >= M && count % M == 0) {
        const int64_t per_row = count / M;
        q.buff = static_cast<const uint8_t *>(q.buff)
                + static_cast<size_t>(m_start * per_row) * size_of(q.dt);
        q.dims = {m_len, per_row};
        return per_row;
    }
    return 0;
}

void slice_src_scale(
        matmul_params &tile_params, int m_start, int m_len, int M, int N) {
    auto &qp = tile_params.quant_params;
    const int64_t per_row = slice_src_quant(qp.src_scale, m_start, m_len, M);
    if (m_len == 1 && per_row == 1 && qp.wei_scale.buff != nullptr
            && checked_quant_param_num_elements(qp.wei_scale.dims) == N)
        qp.wei_scale.dims = {1, N};
}

/// The native BRGEMM reads source quantization in at most two dimensions: a
/// batched {1, M, G} loses its leading broadcast dimension.
void drop_src_quant_batch_dim(matmul_quantization_params_t::matmul_quant_t &q) {
    auto &dims = q.dims;
    if (dims.size() == 3 && dims[0] == 1) dims.erase(dims.begin());
}

enum class operand_shape_t : uint8_t { invalid, scalar, row, matrix };

/// Only the binary shapes documented for native BMM. A matrix may be shared
/// ({M,N}) or batch-prefixed ({1,M,N}/{B,M,N}); rows and scalars are shared.
operand_shape_t operand_shape(
        const matmul_post_op &po, int batch_count, int M, int N) {
    const auto &d = po.dims;
    if (d.empty() || (d.size() == 1 && d[0] == 1))
        return operand_shape_t::scalar;
    if (d.size() == 2 && d[0] == 1 && d[1] == N) return operand_shape_t::row;
    if (d.size() == 2 && d[0] == M && d[1] == N) return operand_shape_t::matrix;
    if (d.size() == 3 && (batch_count <= 0 || d[0] == 1 || d[0] == batch_count)
            && d[1] == M && d[2] == N)
        return operand_shape_t::matrix;
    return operand_shape_t::invalid;
}

inline __mmask16 lanes_mask(int n) {
    return n >= 16 ? static_cast<__mmask16>(0xFFFF)
                   : static_cast<__mmask16>((1u << n) - 1u);
}

ZENDNNL_TARGET("avx512f,avx512bw,avx512vl,avx512bf16,fma")
void raw_bf16_n1(const uint16_t *A, const uint16_t *B, void *dst, int rows,
        int K, int lda, int ldc, data_type_t dst_dt) {
    using zendnnl::common::bfloat16_t;
    constexpr int kMr = 8;
    for (int m0 = 0; m0 < rows; m0 += kMr) {
        const int mr = std::min(kMr, rows - m0);
        __m512 acc[kMr];
        for (int m = 0; m < mr; ++m)
            acc[m] = _mm512_setzero_ps();
        for (int k = 0; k < K; k += 32) {
            const int left = std::min(32, K - k);
            const __mmask32 mask = left == 32
                    ? static_cast<__mmask32>(~uint32_t {0})
                    : static_cast<__mmask32>((uint32_t {1} << left) - 1);
            const __m512bh w = (__m512bh)_mm512_maskz_loadu_epi16(mask, B + k);
            for (int m = 0; m < mr; ++m) {
                const __m512bh a = (__m512bh)_mm512_maskz_loadu_epi16(
                        mask, A + static_cast<size_t>(m0 + m) * lda + k);
                acc[m] = _mm512_dpbf16_ps(acc[m], a, w);
            }
        }
        for (int m = 0; m < mr; ++m) {
            const float value = _mm512_reduce_add_ps(acc[m]);
            if (dst_dt == data_type_t::f32)
                static_cast<float *>(dst)[static_cast<size_t>(m0 + m) * ldc]
                        = value;
            else
                static_cast<bfloat16_t *>(
                        dst)[static_cast<size_t>(m0 + m) * ldc]
                        = value;
        }
    }
}

ZENDNNL_TARGET("avx512f,avx512bw,avx512vl,avx512bf16,fma")
void raw_bf16_tile(const void *src, const void *weight, void *dst, int rows,
        int N, int K, int lda, int ldb, int ldc, data_type_t dst_dt) {
    using zendnnl::common::bfloat16_t;
    const uint16_t *A = static_cast<const uint16_t *>(src);
    const uint16_t *B = static_cast<const uint16_t *>(weight);
    if (N == 1 && ldb == 1) {
        raw_bf16_n1(A, B, dst, rows, K, lda, ldc, dst_dt);
        return;
    }
    constexpr int kMr = 8;
    for (int m0 = 0; m0 < rows; m0 += kMr) {
        const int mr = std::min(kMr, rows - m0);
        for (int n0 = 0; n0 < N; n0 += 16) {
            const int cols = std::min(16, N - n0);
            const __mmask16 mask = lanes_mask(cols);
            __m512 acc[kMr];
            for (int m = 0; m < mr; ++m)
                acc[m] = _mm512_setzero_ps();
            for (int k = 0; k < K; k += 2) {
                const __m256i w0 = _mm256_maskz_loadu_epi16(
                        mask, B + static_cast<size_t>(k) * ldb + n0);
                const __m256i w1 = k + 1 < K
                        ? _mm256_maskz_loadu_epi16(mask,
                                  B + static_cast<size_t>(k + 1) * ldb + n0)
                        : _mm256_setzero_si256();
                const __m512i wp = _mm512_or_si512(_mm512_cvtepu16_epi32(w0),
                        _mm512_slli_epi32(_mm512_cvtepu16_epi32(w1), 16));
                for (int m = 0; m < mr; ++m) {
                    const size_t at = static_cast<size_t>(m0 + m) * lda + k;
                    const uint32_t ap = static_cast<uint32_t>(A[at])
                            | (static_cast<uint32_t>(k + 1 < K ? A[at + 1] : 0)
                                    << 16);
                    acc[m] = _mm512_dpbf16_ps(acc[m],
                            (__m512bh)_mm512_set1_epi32(ap), (__m512bh)wp);
                }
            }
            for (int m = 0; m < mr; ++m) {
                if (dst_dt == data_type_t::f32) {
                    _mm512_mask_storeu_ps(static_cast<float *>(dst)
                                    + static_cast<size_t>(m0 + m) * ldc + n0,
                            mask, acc[m]);
                } else {
                    alignas(64) float values[16];
                    _mm512_store_ps(values, acc[m]);
                    bfloat16_t *out = static_cast<bfloat16_t *>(dst)
                            + static_cast<size_t>(m0 + m) * ldc + n0;
                    for (int n = 0; n < cols; ++n)
                        out[n] = values[n];
                }
            }
        }
    }
}

ZENDNNL_TARGET("avx512f,fma")
void raw_f32_tile(const void *src, const void *weight, void *dst, int rows,
        int N, int K, int lda, int ldb, int ldc) {
    const float *A = static_cast<const float *>(src);
    const float *B = static_cast<const float *>(weight);
    float *C = static_cast<float *>(dst);
    for (int m = 0; m < rows; ++m)
        for (int n0 = 0; n0 < N; n0 += 16) {
            const int cols = std::min(16, N - n0);
            const __mmask16 mask = lanes_mask(cols);
            __m512 acc = _mm512_setzero_ps();
            for (int k = 0; k < K; ++k)
                acc = _mm512_fmadd_ps(
                        _mm512_set1_ps(A[static_cast<size_t>(m) * lda + k]),
                        _mm512_maskz_loadu_ps(
                                mask, B + static_cast<size_t>(k) * ldb + n0),
                        acc);
            _mm512_mask_storeu_ps(
                    C + static_cast<size_t>(m) * ldc + n0, mask, acc);
        }
}

} // namespace

void bmm_native_raw_tile(int m_start, int m_len, const uint8_t *src_ptr,
        const uint8_t *raw_weight, uint8_t *dst_ptr,
        const BmmKernelContext &ctx) {
    const void *A = get_matrix_block(
            src_ptr, m_start, 0, ctx.lda, false, ctx.src_type_size);
    void *C = get_output_block(dst_ptr, m_start, 0, ctx.ldc, ctx.out_type_size);
    if (ctx.native_raw_dt == data_type_t::bf16)
        raw_bf16_tile(A, raw_weight, C, m_len, ctx.N, ctx.K, ctx.lda, ctx.ldb,
                ctx.ldc, ctx.native_raw_dst_dt);
    else
        raw_f32_tile(A, raw_weight, C, m_len, ctx.N, ctx.K, ctx.lda, ctx.ldb,
                ctx.ldc);
}

bool bmm_native_tile_params_vary(const matmul_params &params, int M, int N) {
    for (const matmul_post_op &po : params.postop_) {
        if (!zendnnl::common::is_binary_post_op(po.po_type)
                || po.buff == nullptr)
            continue;
        // The rows of the tile, in its batch.
        if (operand_shape(po, 0, M, N) == operand_shape_t::matrix) return true;
    }
    // slice_src_quant: a value per row, or per row and group.
    const auto per_row
            = [M](const matmul_quantization_params_t::matmul_quant_t &q) {
        if (q.buff == nullptr || M <= 1) return false;
        const int64_t count = checked_quant_param_num_elements(q.dims);
        return count >= M && count % M == 0;
    };
    const auto &qp = params.quant_params;
    return per_row(qp.src_scale) || per_row(qp.src_zp);
}

void bmm_native_tile(int batch_idx, int m_start, int m_len,
        const uint8_t *src_ptr, const uint8_t *packed, uint8_t *dst_ptr,
        const BmmKernelContext &ctx, const matmul_params &params,
        matmul_params *tile_params) {
    const void *A = get_matrix_block(
            src_ptr, m_start, 0, ctx.lda, ctx.transA, ctx.src_type_size);
    void *C = get_output_block(dst_ptr, m_start, 0, ctx.ldc, ctx.out_type_size);
    status_t status = status_t::success;
    bool taken;
    if (tile_params != nullptr) {
        // The native layout is the weight's own: no ldb, no transB.
        taken = native::native_layout_matmul(ctx.layout, ctx.transA, false,
                m_len, ctx.N, ctx.K, ctx.alpha, A, ctx.lda, packed, ctx.N,
                ctx.bias, ctx.beta, C, ctx.ldc, /*is_weights_const=*/true,
                /*batch_count=*/1, /*num_threads=*/1, matmul_gated_act_t::none,
                *tile_params, nullptr, status, nullptr, /*quiet=*/true);
    } else {
        matmul_params own = params;
        bmm_native_tile_params(own, batch_idx, m_start, m_len, ctx.M, ctx.N);
        taken = native::native_layout_matmul(ctx.layout, ctx.transA, false,
                m_len, ctx.N, ctx.K, ctx.alpha, A, ctx.lda, packed, ctx.N,
                ctx.bias, ctx.beta, C, ctx.ldc, /*is_weights_const=*/true,
                /*batch_count=*/1, /*num_threads=*/1, matmul_gated_act_t::none,
                own, nullptr, status, nullptr, /*quiet=*/true);
    }
    if (!taken) status = status_t::unimplemented;
    if (status != status_t::success && ctx.native_status != nullptr) {
        int none = static_cast<int>(status_t::success);
        ctx.native_status->compare_exchange_strong(
                none, static_cast<int>(status));
    }
}

bool bmm_native_reads_operands(
        const matmul_params &params, int batch_count, int M, int N) {
    for (const matmul_post_op &po : params.postop_) {
        if (!zendnnl::common::is_binary_post_op(po.po_type)) continue;
        if (po.buff == nullptr) return false;
        const operand_shape_t shape = operand_shape(po, batch_count, M, N);
        if (shape == operand_shape_t::invalid) return false;
        if (shape == operand_shape_t::matrix && po.leading_dim > 0
                && po.leading_dim < N)
            return false;
    }
    return true;
}

void bmm_native_tile_params(matmul_params &params, int batch_idx, int m_start,
        int m_len, int M, int N) {
    for (matmul_post_op &po : params.postop_) {
        if (!zendnnl::common::is_binary_post_op(po.po_type)
                || po.buff == nullptr)
            continue;
        const operand_shape_t shape = operand_shape(po, 0, M, N);
        const size_t element_size = zendnnl::common::size_of(po.dtype);
        size_t offset = 0;
        if (shape == operand_shape_t::matrix) {
            const int64_t ld = po.leading_dim > 0 ? po.leading_dim : N;
            if (po.dims.size() == 3 && po.dims[0] != 1)
                offset += static_cast<size_t>(batch_idx) * M
                        * static_cast<size_t>(ld) * element_size;
            offset += static_cast<size_t>(m_start) * static_cast<size_t>(ld)
                    * element_size;
            po.dims = {m_len, N};
        } else if (shape == operand_shape_t::row) {
            po.dims = {1, N};
        } else if (shape == operand_shape_t::scalar) {
            po.dims = {1};
        }
        po.buff = static_cast<uint8_t *>(po.buff) + offset;
    }
    auto &qp = params.quant_params;
    slice_src_scale(params, m_start, m_len, M, N);
    (void)slice_src_quant(qp.src_zp, m_start, m_len, M);
    drop_src_quant_batch_dim(qp.src_scale);
    drop_src_quant_batch_dim(qp.src_zp);
    // The tile reads a native prepack of its own: the buffer of the call's
    // weight, and its capacity, are not the tile's.
    params.mem_format_b = 'r';
    params.reorder_format.format = packed_format::native_brgemm;
    params.lowoha_algo = matmul_algo_t::native_brgemm_blocked;
    params.wei_buffer_capacity_bytes = 0;
    params.num_threads = 1;
}

void bmm_tile_execute(int batch_idx, int m_start, int m_len,
        const uint8_t *src_ptr, const uint8_t *weight_ptr, uint8_t *dst_ptr,
        const BmmKernelContext &ctx, matmul_params &params,
        matmul_batch_params_t &batch_params) {

    const void *A = get_matrix_block(
            src_ptr, m_start, 0, ctx.lda, ctx.transA, ctx.src_type_size);
    void *C = get_output_block(dst_ptr, m_start, 0, ctx.ldc, ctx.out_type_size);

    matmul_params tile_params = params;
    // Shared tiles sum raw columns before the weight-cache lock. Force
    // out-of-place: clearing the capacity still allows WC=2 when the
    // blocked image equals k*n.  A caller that disabled caching keeps 0.
    if (ctx.force_shared_wei_out_of_place) {
        tile_params.wei_buffer_capacity_bytes = 0;
        tile_params.weight_cache_type
                = std::min<int32_t>(tile_params.weight_cache_type, 1);
    }
    apply_bmm_postop_offsets(tile_params, batch_idx, m_start, ctx.N);

    slice_src_scale(tile_params, m_start, m_len, ctx.M, ctx.N);

    matmul_algo_t tile_kernel = ctx.kernel;

#if ZENDNNL_DEPENDS_ONEDNN
    if (tile_kernel == matmul_algo_t::onednn
            || tile_kernel == matmul_algo_t::onednn_blocked) {
        log_info("Using onednn kernel");
        matmul_onednn_wrapper(ctx.trans_input, ctx.trans_weight, m_len, ctx.N,
                ctx.K, ctx.alpha, A, ctx.lda, weight_ptr, ctx.ldb, ctx.beta, C,
                ctx.ldc, tile_params, batch_params, ctx.bias, tile_kernel,
                ctx.is_weights_const);
        return;
    }
#endif
#if !ZENDNNL_DEPENDS_AOCLDLP
    log_info("Using reference kernel");
    // src_ptr/weight_ptr/dst_ptr are already batch-scoped; A/C are further
    // M-tiled. reference_matmul_execute must not re-walk all batches.
    matmul_batch_params_t tile_batch_params;
    reference_matmul_execute(ctx.layout, ctx.transA, ctx.trans_weight == 't',
            m_len, ctx.N, ctx.K, ctx.alpha, A, ctx.lda, weight_ptr, ctx.ldb,
            ctx.bias, ctx.beta, C, ctx.ldc, ctx.is_weights_const,
            tile_batch_params, tile_params);
    return;
#else
    log_info("Using AOCL DLP kernel");
    run_dlp(ctx.layout, ctx.trans_input, ctx.trans_weight, m_len, ctx.N, ctx.K,
            ctx.alpha, ctx.beta, ctx.lda, ctx.ldb, ctx.ldc,
            tile_params.mem_format_a, tile_params.mem_format_b, A, weight_ptr,
            C, tile_params.dtypes, tile_params, ctx.bias, tile_kernel,
            ctx.is_weights_const);
    return;
#endif
}

} // namespace bmm
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
