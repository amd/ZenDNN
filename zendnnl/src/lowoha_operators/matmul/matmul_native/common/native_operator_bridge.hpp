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

#ifndef MATMUL_NATIVE_COMMON_NATIVE_OPERATOR_BRIDGE_HPP
#define MATMUL_NATIVE_COMMON_NATIVE_OPERATOR_BRIDGE_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/error_status.hpp"
#include "lowoha_operators/matmul/lowoha_common.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_utils.hpp"

/// What the native BRGEMM uses of the rest of the matmul operator: the AOCL
/// reorder and prepack API, the reorder quantization of a source, the custom
/// kernel's record of the buffers it packed in place, and the log text of
/// lowoha_matmul_utils.hpp.  The .cpp is the only native file that includes
/// their headers.

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

using zendnnl::error_handling::status_t;

// ── Weights held as an AOCL prepack ─────────────────────────────────────

/// The weight is an AOCL prepack: mem_format_b 'r' with lowoha_algo
/// aocl_dlp_blocked, or unset outside process-wide native_brgemm_blocked.
bool aocl_prepacked_weight(const matmul_params &params);

/// The weight is the native layout a reorder_direct prepack with algo
/// native_brgemm wrote: mem_format_b 'r' with lowoha_algo native_brgemm, or
/// unset under process-wide native_brgemm_blocked.
bool native_prepacked_weight(const matmul_params &params);

/// The aocl_dlp_blocked prepack of the call's weight has an inverse: a bf16
/// weight, or a static u8 x s8 one, prepacked without a DLP M hint.
bool aocl_prepack_unreorderable(const matmul_params &params);

/// Unreorders an aocl_dlp_blocked prepack of a K x N weight into raw, which
/// then holds the plain weight with rows ldb elements apart.
status_t aocl_prepack_unreorder(const void *aocl_packed, int K, int N, int ldb,
        bool transB, bool int8_u8s8, int num_threads,
        std::unique_ptr<void, native_aligned_free_t> &raw);

/// Bytes of the aocl_dlp_blocked prepack of a K x N weight.
size_t aocl_prepack_bytes(int K, int N, int ldb, bool transB, bool int8_u8s8);

/// Bytes of the aocl_dlp_blocked prepack of a K x N weight of wei for a src
/// source and weight scale groups of group values along K (0: one group),
/// with the column sums the prepack of a u8 source carries after its image;
/// 0 when no prepack of that format is made.
size_t aocl_prepack_bytes(data_type_t src, data_type_t wei, int group, int K,
        int N, int ldb, bool transB);

// ── Buffers the custom kernel packed in place ───────────────────────────

/// A custom-kernel pack rewrote the buffer at weight in place: its reader is
/// that route.
bool custom_kernel_packed_in_place(const void *weight);

// ── Source quantization ─────────────────────────────────────────────────

/// The quantized rows, scales and zero points the reorder quantization
/// allocated for a call; freed with it.
struct native_quant_buffers_t {
    void *rows = nullptr;
    void *scales = nullptr;
    void *zero_points = nullptr;

    native_quant_buffers_t() = default;
    ~native_quant_buffers_t();
    native_quant_buffers_t(const native_quant_buffers_t &) = delete;
    native_quant_buffers_t &operator=(const native_quant_buffers_t &) = delete;
    native_quant_buffers_t(native_quant_buffers_t &&o) noexcept;
    native_quant_buffers_t &operator=(native_quant_buffers_t &&o) noexcept;
};

/// Quantizes the M x K source rows (rows_ld elements apart; with transA the
/// source stored transposed, K rows of M elements rows_ld apart) of a call
/// with params by matmul's reorder quantization on num_threads threads (it
/// sets the nthreads ICV for the quantizer's call), whose buffers then belong
/// to buffers.  quantized and quantized_lda are the rows it yields, in the
/// source's layout (the source rows when it does not quantize them), and q
/// the parameters that describe them: dtypes.src their type,
/// quant_params.src_scale and src_zp their scales and zero points, [M][G]
/// either way.  q is the calling thread's, valid until its next call.
/// Returns the quantization's status.
status_t reorder_quantize_source(const matmul_params &params, const void *rows,
        int rows_ld, int M, int K, int num_threads,
        native_quant_buffers_t &buffers, const void *&quantized,
        int &quantized_lda, const matmul_params *&q, bool transA = false);

/// The buffers reorder_quantize_source allocates for the source it
/// quantizes, allocated as it allocates them: row_bytes for the quantized
/// rows and, each unless 0, scale_bytes for their scales and zp_bytes for
/// their zero points, which then belong to buffers.  False, buffers as they
/// were, without memory for them.
bool allocate_quant_buffers(size_t row_bytes, size_t scale_bytes,
        size_t zp_bytes, native_quant_buffers_t &buffers);

/// reorder_quantize_source quantizes the source of a call with params, of
/// contiguous rows quantized to s8 with a scale per row or per group of a
/// row, or to u8 with a scale and a zero point per row, on reorder_direct's
/// fused per-token and per-group kernels: a bf16 / f32 source the
/// quantization takes (is_dynamic_quant_config) to s8 or u8, where
/// reorder_native_isa_available holds, with ZENDNNL_DYNAMIC_QUANT_ALGO
/// unset, 0 or 1.
bool row_kernels_quantize(const matmul_params &params);

/// The per-token kernels' quantization of the rows rows of K values of
/// src_dt (bf16 or f32) at src, K apart, into s8 rows K apart at dst, the
/// f32 scale of row m at scale[m]: a row at a time on the calling thread,
/// which opens no parallel region.
void quantize_rows_per_token(const void *src, data_type_t src_dt, int rows,
        int K, int8_t *dst, float *scale);

/// As quantize_rows_per_token, asymmetric: into u8 rows, with the s32 zero
/// point of row m at zp[m].
void quantize_rows_per_token_u8(const void *src, data_type_t src_dt, int rows,
        int K, uint8_t *dst, float *scale, int32_t *zp);

/// The per-group kernels' quantization of groups g0 .. g1 of such rows in
/// groups groups of K / groups values (groups > 1, dividing K; group g of
/// row m is m * groups + g), src, dst and scale those of row 0, the f32
/// scale of group u at scale[u]: on the calling thread, which opens no
/// parallel region.
void quantize_groups(const void *src, data_type_t src_dt, int K, int groups,
        int64_t g0, int64_t g1, int8_t *dst, float *scale);

// ── Log text ────────────────────────────────────────────────────────────

/// The post-ops of a call as matmul_direct logs them: their names, and the
/// data types of their tensors.
std::string post_op_names_text(const matmul_params &params);
std::string post_op_dtypes_text(const matmul_params &params);

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_COMMON_NATIVE_OPERATOR_BRIDGE_HPP
