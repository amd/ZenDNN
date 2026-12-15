/*******************************************************************************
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

#ifndef LOWOHA_MATMUL_UTILS_HPP
#define LOWOHA_MATMUL_UTILS_HPP

#include <cmath>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <omp.h>
#include <utility>
#include "lowoha_operators/matmul/group_matmul/custom_kernel/w4_format.hpp"
#include "lowoha_operators/matmul/lowoha_common.hpp"
#include "lowoha_operators/matmul/lowoha_matmul.hpp"
#include "lowoha_operators/matmul/lowoha_quant_layout.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {

/**
 * @brief Get global mutex for thread-safe lowoha operations
 * @return Reference to the lowoha mutex
 */
std::mutex &get_lowoha_mutex();

inline bool is_prepacked_weight(const matmul_params &params) noexcept {
    return params.mem_format_b == 'r';
}

inline bool has_valid_prepacked_format(const matmul_params &params) noexcept {
    return !is_prepacked_weight(params) || params.reorder_format.valid();
}

/// Resolve the physical bytes exactly as reorder_direct did. `any` is a
/// producer/consumer input tag, so it follows initialized environment and the
/// effective source/weight default; a MatMul-only lowoha_algo must not
/// reinterpret an already produced buffer. Callers overriding that policy pass
/// the same concrete tag to both APIs, after which format/algo compatibility is
/// enforced below.
packed_format prepacked_weight_format(const matmul_params &params) noexcept;

inline bool is_aocl_prepacked_weight(const matmul_params &params) noexcept {
    return is_prepacked_weight(params) && params.reorder_format.valid()
            && prepacked_weight_format(params) == packed_format::aocl_dlp;
}

/// A weight in the native BRGEMM layout. Automatic provenance resolves every
/// supported contract except A16W4 WOQ to native when its ISA is available;
/// explicit tags remain authoritative.
inline bool is_native_prepacked_weight(const matmul_params &params) noexcept {
    return is_prepacked_weight(params) && params.reorder_format.valid()
            && prepacked_weight_format(params) == packed_format::native_brgemm;
}

inline bool is_custom_kernel_prepacked_weight(
        const matmul_params &params) noexcept {
    return is_prepacked_weight(params) && params.reorder_format.valid()
            && is_moe_custom_kernel_format(prepacked_weight_format(params));
}

inline bool is_split_halves_custom_kernel_prepacked_weight(
        const matmul_params &params) noexcept {
    return is_prepacked_weight(params) && params.reorder_format.valid()
            && prepacked_weight_format(params)
            == packed_format::moe_custom_kernel_split_halves;
}

inline bool is_foreign_prepacked_weight(const matmul_params &params) noexcept {
    return is_prepacked_weight(params) && !params.reorder_format.valid();
}

inline bool prepacked_format_algo_compatible(
        const matmul_params &params) noexcept {
    if (!is_prepacked_weight(params)
            || params.lowoha_algo == matmul_algo_t::none)
        return true;
    return is_format_directed_matmul_algo(params.lowoha_algo)
            && packed_format_matches_matmul_algo(
                    prepacked_weight_format(params), params.lowoha_algo);
}

/// Required bytes for the resolved caller-prepacked format, or zero when the
/// descriptor/geometry cannot represent the weight.
size_t prepacked_weight_required_bytes(
        const matmul_params &params, int K, int N, int ldb, bool transB);

inline int64_t divup(int64_t x, int64_t y) {
    return (x + y - 1) / y;
}

template <class F>
inline void zendnnl_parallel_for(const int64_t begin, const int64_t end,
        const int64_t grain_size, const F &f) {

    if (begin >= end) { return; }
    std::atomic_flag err_flag = ATOMIC_FLAG_INIT;
    std::exception_ptr eptr;
    // choose number of tasks based on grain size and number of threads
    int64_t num_threads = omp_in_parallel() ? 1 : omp_get_max_threads();
    if (grain_size > 0) {
        num_threads = std::min(num_threads, divup((end - begin), grain_size));
    }

#pragma omp parallel num_threads(num_threads)
    {
        int64_t num_threads = omp_get_num_threads();
        int64_t tid = omp_get_thread_num();
        int64_t chunk_size = divup((end - begin), num_threads);
        int64_t begin_tid = begin + tid * chunk_size;
        if (begin_tid < end) {
            try {
                f(begin_tid, std::min(end, chunk_size + begin_tid));
            } catch (...) {
                if (!err_flag.test_and_set()) {
                    eptr = std::current_exception();
                }
            }
        }
    }
    if (eptr) { std::rethrow_exception(eptr); }
}

// The element offsets below are computed in size_t: row_start * lda as ints
// overflows for a tile that starts inside a matrix of rows far apart.
inline const void *get_matrix_block(const void *base, int row_start,
        int col_start, int lda, bool trans, size_t type_size) {
    if (trans) {
        // Accessing column-major layout when transposed
        return static_cast<const uint8_t *>(base)
                + (static_cast<size_t>(col_start) * static_cast<size_t>(lda)
                          + static_cast<size_t>(row_start))
                * type_size;
    } else {
        return static_cast<const uint8_t *>(base)
                + (static_cast<size_t>(row_start) * static_cast<size_t>(lda)
                          + static_cast<size_t>(col_start))
                * type_size;
    }
}

inline void *get_output_block(
        void *base, int row_start, int col_start, int ldc, size_t type_size) {
    return static_cast<uint8_t *>(base)
            + (static_cast<size_t>(row_start) * static_cast<size_t>(ldc)
                      + static_cast<size_t>(col_start))
            * type_size;
}

inline int get_batch_index(int b, int batch_size) {
    return (batch_size == 1) ? 0 : (b % batch_size);
}

/**
 * @brief Check if post-op tensor has batch dimension (3D)
 *
 * A post-op is considered 3D if it has 3 dimensions and the batch dimension > 1.
 * This is used to determine if batch-specific offsets need to be applied during BMM.
 *
 * @param po The post-op to check
 * @return true if the post-op has a non-trivial batch dimension
 */
inline bool is_3d_postop(const matmul_post_op &po) {
    return po.dims.size() >= 3 && po.dims[0] > 1;
}

/**
 * @brief Calculate the batch stride for a 3D post-op tensor
 *
 * For a 3D tensor with dims [Batch, M, N], the batch stride is M * N elements.
 * This function returns the stride in bytes.
 *
 * @param po The post-op containing dimension and type information
 * @return The batch stride in bytes, or 0 if not a 3D tensor
 */
size_t get_postop_batch_stride(const matmul_post_op &po);

/**
 * @brief Apply batch and row offsets to post-op buffers for BMM
 *
 * This function modifies post-op buffer pointers to account for:
 * 1. Batch offset: For 3D post-ops, offset by batch_idx * batch_stride
 * 2. Row offset: For partitioned execution, offset by m_start * N
 *
 * @param params The matmul_params to modify (post-op buffers will be updated)
 * @param batch_idx The current batch index
 * @param m_start The starting row index for partitioned execution
 * @param N The number of columns in the output matrix
 */
void apply_bmm_postop_offsets(
        matmul_params &params, int batch_idx, int m_start, int N);

/**
* @brief Validates the parameters of a call on s4 weights for the W4A8 path.
*
* @param native The call asks for either native BRGEMM mode, which also takes
*        f16 weight and source scales.
* @return status_t::failure for s4-weight parameters the W4A8 path does not
*         take, status_t::success otherwise
*/
status_t validate_w4a8_inputs(
        const matmul_params &params, int M, int N, int K, bool native = false);

/**
 * @brief Validates an f4_e2m1 (MXFP4) matmul against its whole contract.
 *
 * Called for every `dtypes.wei == f4_e2m1` call, in place of the INT8 / W4A8 /
 * WOQ rules.  Accepts: bf16 or f32 src with dynamic_quant, or s8 src with its
 * scale; an f32/bf16 source scale per token `{M, 1}` or per block
 * `{M, K/32}`; f8_e8m0 `{K/32, N}` weight scales; bf16 or f32 dst; s8
 * compute; no zero points, destination quantization, post-ops,
 * caller-prepacked or GGML-packed weights, or batching; constant weights.
 */
status_t validate_mxfp4_inputs(const matmul_params &params, int M, int N, int K,
        int Batch_A, int Batch_B, bool is_weights_const);

/**
* @brief Validates input parameters for matrix multiplication direct operation.
*
* This function performs comprehensive validation of all input parameters to ensure
* they are valid and compatible for matrix multiplication. It checks for null pointers,
* valid dimensions, supported data types, and parameter consistency.
*
* @param src Pointer to the source matrix A data
* @param weight Pointer to the weight matrix B data
* @param dst Pointer to the destination matrix C data
* @param M Number of rows in matrix A and output matrix C
* @param N Number of columns in matrix B and output matrix C
* @param K Number of columns in matrix A and rows in matrix B
* @param Batch_A Number of batches for matrix A
* @param Batch_B Number of batches for matrix B
* @param params Const reference to matmul_params containing operation configuration
* @param is_weights_const Boolean indicating if weights are constant
* @return status_t::success if all validations pass; status_t::unimplemented
*         for prepacked s8 weights with an s8 source and a non-zero source
*         zero point; status_t::failure for any other input it rejects
*/
status_t validate_matmul_direct_inputs(const void *src, const void *weight,
        const void *dst, const int M, const int N, const int K,
        const int Batch_A, const int Batch_B, const matmul_params &params,
        const bool is_weights_const);

/**
* @brief Whether matmul_direct checks a call with the rules of the native
*        BRGEMM: a call that asks for it (native_brgemm_requested), and a
*        batched call the tiles of which the native BRGEMM is selected to
*        run, on native prepacks (native_bmm_prepacks_selected) or on raw
*        weights of a type the tiles pack (native_bmm_selected).  A batched
*        call is then a loop of single calls on the native BRGEMM, and takes
*        what a single call takes. Native BMM selection is terminal: a call
*        the tiles do not run returns their status.
*/
bool native_rules_apply(
        const matmul_params &params, const int Batch_A, const int Batch_B);

/**
* @brief validate_matmul_direct_inputs with the rules of the native BRGEMM
*        (native), or with those of the other routes, whatever the call asks
*        for; the overload above takes the native BRGEMM's for a call
*        native_rules_apply names.
*/
status_t validate_matmul_direct_inputs(const void *src, const void *weight,
        const void *dst, const int M, const int N, const int K,
        const int Batch_A, const int Batch_B, const matmul_params &params,
        const bool is_weights_const, const bool native);

/**
* @brief Gives an omitted static W4A8 source scale its oneDNN default of 1.
*
* On static W4A8 (s8 source, s4 weights, s8 compute, no zero-point, f32 or
* bf16 output) with no source scale, the source scale becomes {M,1} ones of
* the weight scale's type: f32 or bf16, or f16 when native is true. Raw and
* prepacked weights alike. A weight scale that validate_w4a8_inputs rejects
* leaves the call as given. The source scale points at one placeholder
* value, enough to validate the call; materialize_quant_defaults then fills
* the {M,1} ones, so a call that fails validation allocates almost nothing.
*
* @param hold Owns the ones; it must outlive every use of params.
* @param native The call is validated as the native BRGEMM.
* @return true when params changed.
*/
bool apply_quant_defaults(matmul_params &params, int M, int N, int K,
        std::vector<uint8_t> &hold, bool native = false);

/// Fills the source scale apply_quant_defaults set up with its {M,1} ones.
void materialize_quant_defaults(
        matmul_params &params, std::vector<uint8_t> &hold);

inline bool quant_scale_dtype_supported(data_type_t dt) noexcept {
    return dt == data_type_t::f32 || dt == data_type_t::bf16;
}

inline bool read_positive_per_tensor_scale(
        const matmul_quantization_params_t::matmul_quant_t &q,
        float &value) noexcept {
    if (!quant_param_is_per_tensor(q) || !quant_scale_dtype_supported(q.dt))
        return false;
    value = q.dt == data_type_t::f32
            ? *static_cast<const float *>(q.buff)
            : static_cast<float>(
                      *static_cast<const zendnnl::common::bfloat16_t *>(
                              q.buff));
    return std::isfinite(value) && value > 0.0f;
}

inline bool valid_positive_per_tensor_scale(
        const matmul_quantization_params_t::matmul_quant_t &q) noexcept {
    float value = 0.0f;
    return read_positive_per_tensor_scale(q, value);
}

inline bool read_u8_per_tensor_zero_point(
        const matmul_quantization_params_t::matmul_quant_t &q,
        int32_t &value) noexcept {
    if (!quant_param_is_per_tensor(q) || q.dt != data_type_t::s32) return false;
    value = *static_cast<const int32_t *>(q.buff);
    return value >= 0 && value <= 255;
}

inline bool valid_u8_per_tensor_zero_point(
        const matmul_quantization_params_t::matmul_quant_t &q) noexcept {
    int32_t value = 0;
    return read_u8_per_tensor_zero_point(q, value);
}

inline bool is_static_u8s8_quant_config(const matmul_params &params) noexcept {
    return !params.dynamic_quant && params.dtypes.src == data_type_t::u8
            && params.dtypes.wei == data_type_t::s8
            && (params.dtypes.compute == data_type_t::none
                    || params.dtypes.compute == data_type_t::u8);
}

inline bool static_u8s8_quant_supported(
        const matmul_params &params, int N) noexcept {
    if (!is_static_u8s8_quant_config(params)) return false;
    const auto &q = params.quant_params;
    const bool weight_scale_supported
            = valid_positive_per_tensor_scale(q.wei_scale)
            || (quant_param_is_per_channel(q.wei_scale, N)
                    && quant_scale_dtype_supported(q.wei_scale.dt));
    if (!valid_positive_per_tensor_scale(q.src_scale)
            || !valid_u8_per_tensor_zero_point(q.src_zp)
            || !weight_scale_supported || q.wei_zp.buff != nullptr) {
        return false;
    }
    if (params.dtypes.dst == data_type_t::u8) {
        return valid_positive_per_tensor_scale(q.dst_scale)
                && valid_u8_per_tensor_zero_point(q.dst_zp);
    }
    return (params.dtypes.dst == data_type_t::bf16
                   || params.dtypes.dst == data_type_t::f32)
            && q.dst_scale.buff == nullptr && q.dst_zp.buff == nullptr;
}

/**
 * @brief Detects a symmetric-quantization INT8 configuration.
 *
 * Returns true when @p params describes the AOCL-DLP sym_quant kernel
 * path: s8 source, s8 weight, no source zero-point, a per-token or
 * per-group source scale (more than one scale element), and an f32 or
 * bf16 destination.  Mirrors the inline definitions used by
 * `kernel_select` and the AOCL backend.  Used by the validator and the
 * LOWOHA dispatcher to gate features (e.g. post-ops) that the classic
 * AOCL-DLP sym_quant kernel does not support.
 *
 * @param params Matmul parameters.
 * @return true if the config matches the sym_quant path; false otherwise.
 */
inline bool is_sym_quant_config(const matmul_params &params) {
    // Cheapest short-circuit first: src/wei dtype.  Non-s8 sources skip
    // every subsequent check (the vast majority of matmul calls).
    if (params.dtypes.src != data_type_t::s8
            || params.dtypes.wei != data_type_t::s8) {
        return false;
    }
    if (params.quant_params.src_zp.buff) { return false; }
    if (params.dtypes.dst != data_type_t::f32
            && params.dtypes.dst != data_type_t::bf16) {
        return false;
    }
    return checked_quant_param_num_elements(params.quant_params.src_scale.dims)
            > 1;
}

/**
 * @brief The post-ops the AOCL-DLP chain takes ("none" adds nothing).
 *
 * A call on the AOCL-DLP route with another runs on the reference kernel;
 * pooling runs on none.
 */
inline bool aocl_dlp_maps_post_op(post_op_type_t type) noexcept {
    switch (type) {
        case post_op_type_t::none:
        case post_op_type_t::relu:
        case post_op_type_t::leaky_relu:
        case post_op_type_t::gelu_tanh:
        case post_op_type_t::gelu_erf:
        case post_op_type_t::sigmoid:
        case post_op_type_t::swish:
        case post_op_type_t::tanh:
        case post_op_type_t::clip:
        case post_op_type_t::mish:
        case post_op_type_t::binary_add:
        case post_op_type_t::binary_mul:
        case post_op_type_t::sum: return true;
        default: return false;
    }
}

/**
 * @brief Detects a dynamic-quantization INT8 configuration.
 *
 * Returns true when @p params describes the dynamic-quantization path
 * that `reorder_quantization_wrapper` will pick up: `dynamic_quant`
 * flag set, an s8 (or GGML-packed) weight, bf16/f32 source, and an s8/u8
 * compute dtype.
 *
 * @param params Matmul parameters.
 * @return true if the config will be dynamic-quantized; false otherwise.
 */
inline bool is_dynamic_quant_config(const matmul_params &params) {
    // Cheapest short-circuit: the dynamic_quant flag is unset for the
    // vast majority of matmul calls.
    if (!params.dynamic_quant) { return false; }
    // GGML Q4_0 is s4 both before unpack (pack_format_b == 1) and after
    // (packed nibbles, pack_format_b cleared).  The source is still f32/bf16
    // and must be quantized to s8 before the s8×s4 GEMM.  Demanding an s8
    // weight here would skip that quant. W4A8 (bf16/f32 destination) is also
    // s4; reorder_quantization_wrapper prefers is_w4a8_config for that shape,
    // and admitting it here as well does not change that branch.
    if (params.dtypes.wei != data_type_t::s8
            && params.dtypes.wei != data_type_t::s4
            && params.packing.pack_format_b != 1) {
        return false;
    }
    if (params.dtypes.src != data_type_t::bf16
            && params.dtypes.src != data_type_t::f32) {
        return false;
    }
    return params.dtypes.compute == data_type_t::s8
            || params.dtypes.compute == data_type_t::u8;
}

inline bool has_quant_scale_metadata(
        const matmul_quantization_params_t::matmul_quant_t &scale) {
    return scale.buff != nullptr && !scale.dims.empty()
            && scale.dt != data_type_t::none;
}

/**
 * @brief W4A8: s4 weights, bf16/f32 output, s8 compute, symmetric.
 *        Dynamic entry: bf16/f32 src + dynamic_quant. Static entry:
 *        pre-quantized s8 src with populated src/wei scale buffers
 *        (dynamic_quant=false).
 */
/// Q4_K after unpack: selector 1 and an f32 or bf16 {G, N} offset in wei_zp
/// whose shape matches the weight scale.  The unpack stores f32 so a small
/// minimum is not rounded away.  Before unpack the offset buffer is null.
inline bool is_q4k_offset(const matmul_params &params) {
    if (params.packing.ggml_type != 1) { return false; }
    const auto &zp = params.quant_params.wei_zp;
    const auto &ws = params.quant_params.wei_scale;
    return zp.buff != nullptr
            && (zp.dt == data_type_t::f32 || zp.dt == data_type_t::bf16)
            && zp.dims.size() == 2 && ws.dims.size() == 2 && zp.dims[0] > 1
            && zp.dims[0] == ws.dims[0] && zp.dims[1] == ws.dims[1];
}

inline bool is_w4a8_config(const matmul_params &params) {
    if (params.dtypes.wei != data_type_t::s4) { return false; }
    if (params.dtypes.dst != data_type_t::bf16
            && params.dtypes.dst != data_type_t::f32) {
        return false;
    }
    if (params.dtypes.compute != data_type_t::s8) { return false; }
    if (params.quant_params.src_zp.buff) { return false; }
    // Q4_K stores its per-group offset in wei_zp.  Any other weight
    // zero-point is not the symmetric W4A8 contract.
    if (params.quant_params.wei_zp.buff && !is_q4k_offset(params)) {
        return false;
    }
    // Runtime/pre-quantized path: source is already quantized to s8.
    if (params.dtypes.src == data_type_t::s8) {
        return !params.dynamic_quant
                && has_quant_scale_metadata(params.quant_params.src_scale)
                && has_quant_scale_metadata(params.quant_params.wei_scale);
    }
    // Entry path: floating-point source with dynamic quant enabled.
    if (!params.dynamic_quant) { return false; }
    if (params.dtypes.src == data_type_t::bf16
            || params.dtypes.src == data_type_t::f32) {
        return !params.quant_params.src_scale.dims.empty()
                && params.quant_params.src_scale.dt != data_type_t::none
                && !params.quant_params.wei_scale.dims.empty()
                && params.quant_params.wei_scale.dt != data_type_t::none;
    }
    return false;
}

/// OCP MX block size: one f8_e8m0 scale per 32 consecutive K elements.
inline constexpr int kMxfp4BlockSize = custom_kernel::w4_scale_block(
        data_type_t::f4_e2m1, data_type_t::f8_e8m0);

/// The bias dtypes MXFP4's custom-kernel epilogue adds.
inline bool mxfp4_bias_dtype_supported(data_type_t dt) noexcept {
    return dt == data_type_t::none || dt == data_type_t::f32
            || dt == data_type_t::bf16 || dt == data_type_t::f16;
}

/// A `wei_global_scale` a format can read: one f32 in a non-null buffer.
inline bool is_wei_global_scale_valid(
        const matmul_quantization_params_t::matmul_quant_t &g) noexcept {
    return g.buff != nullptr && g.dt == data_type_t::f32
            && (g.dims.empty() || (g.dims.size() == 1 && g.dims[0] == 1));
}

/// As above, and finite.  Reads the value, so only for an operation that
/// runs: an idle one may carry a stale descriptor.
inline bool is_wei_global_scale_finite(
        const matmul_quantization_params_t::matmul_quant_t &g) noexcept {
    return is_wei_global_scale_valid(g)
            && std::isfinite(*static_cast<const float *>(g.buff));
}

/**
 * @brief MXFP4 or NVFP4: f4_e2m1 weights with the format's one-byte
 *        `{K/block, N}` scales (f8_e8m0 per 32, or f8_e4m3 per 16 plus an f32
 *        `wei_global_scale`), bf16 or f32 output, s8 compute, symmetric, no
 *        destination quantization.  Same two entries as W4A8: bf16 or f32 src
 *        with dynamic_quant, or pre-quantized s8 src with its scale buffer;
 *        the source scale is f32 or bf16.
 *
 * Only the custom kernel serves f4_e2m1.  Route on `dtypes.wei == f4_e2m1`
 * rather than on this predicate, so a malformed call fails instead of
 * reaching a backend that would read the codes as something else.
 */
inline bool is_e2m1_config(const matmul_params &params) {
    const auto &qp = params.quant_params;
    if (params.dtypes.wei != data_type_t::f4_e2m1
            || (params.dtypes.dst != data_type_t::bf16
                    && params.dtypes.dst != data_type_t::f32)
            || params.dtypes.compute != data_type_t::s8
            || !mxfp4_bias_dtype_supported(params.dtypes.bias)) {
        return false;
    }
    if (qp.wei_zp.buff || qp.src_zp.buff || qp.dst_scale.buff
            || qp.dst_zp.buff) {
        return false;
    }
    if (!has_quant_scale_metadata(qp.wei_scale)
            || custom_kernel::w4_format_entry(
                       data_type_t::f4_e2m1, qp.wei_scale.dt)
                    == nullptr
            || !quant_scale_dtype_supported(qp.src_scale.dt)) {
        return false;
    }
    if (custom_kernel::w4_takes_global_scale(
                data_type_t::f4_e2m1, qp.wei_scale.dt)
            && !is_wei_global_scale_valid(qp.wei_global_scale)) {
        return false;
    }
    if (params.dtypes.src == data_type_t::s8) {
        return !params.dynamic_quant && has_quant_scale_metadata(qp.src_scale);
    }
    return params.dynamic_quant
            && (params.dtypes.src == data_type_t::bf16
                    || params.dtypes.src == data_type_t::f32)
            && !qp.src_scale.dims.empty();
}

/**
 * @brief The one-byte block scales of a four-bit weight whose format fixes
 *        its block width, with their row stride, when the descriptor is
 *        exactly `{K/block, N}`.
 *
 * The one definition of a valid block-scale descriptor.  The validator, the
 * grouped admission, the runtime pack and the prepack warm all read scales
 * through it, so none of them packs from a buffer the others would refuse.
 */
inline bool w4_block_scale_view(const matmul_params &params, int K, int N,
        const uint8_t *&buf, int &ld) noexcept {
    const auto &ws = params.quant_params.wei_scale;
    const int block = custom_kernel::w4_scale_block(params.dtypes.wei, ws.dt);
    if (block <= 0 || ws.buff == nullptr || K <= 0 || N <= 0 || K % block != 0
            || ws.dims.size() != 2 || ws.dims[0] != K / block
            || ws.dims[1] != static_cast<int64_t>(N)) {
        return false;
    }
    buf = static_cast<const uint8_t *>(ws.buff);
    ld = N;
    return true;
}

/**
 * @brief False when `params` uses an MX type outside its role.
 *
 * f4_e2m1 is only ever `dtypes.wei`, and f8_e8m0 and f8_e4m3 only the
 * `wei_scale` of an f4_e2m1 weight.  The custom kernel is their one reader
 * and no other backend has a kernel for them, so both LOWOHA entries check
 * this outside the diagnostic gate.  `wei_global_scale` is refused on every
 * format that does not read it (`w4_takes_global_scale`), rather than
 * silently dropped.
 */
inline bool mx_types_in_role(const matmul_params &params) noexcept {
    using zendnnl::common::is_mx_type;
    const auto &d = params.dtypes;
    const auto &q = params.quant_params;
    if (is_mx_type(d.src) || is_mx_type(d.dst) || is_mx_type(d.bias)
            || is_mx_type(d.compute)
            || (is_mx_type(d.wei) && d.wei != data_type_t::f4_e2m1)) {
        return false;
    }
    if (is_mx_type(q.src_scale.dt) || is_mx_type(q.src_zp.dt)
            || is_mx_type(q.wei_zp.dt) || is_mx_type(q.dst_scale.dt)
            || is_mx_type(q.dst_zp.dt)
            || q.wei_scale.dt == data_type_t::f4_e2m1) {
        return false;
    }
    if (is_mx_type(q.wei_scale.dt) && d.wei != data_type_t::f4_e2m1) {
        return false;
    }
    if ((q.wei_global_scale.buff != nullptr
                || q.wei_global_scale.dt != data_type_t::none)
            && !custom_kernel::w4_takes_global_scale(d.wei, q.wei_scale.dt)) {
        return false;
    }
    for (const auto &po : params.postop_) {
        if (is_mx_type(po.dtype)) return false;
    }
    return true;
}

/**
 * @brief W4A8, MXFP4 or NVFP4: four-bit weights, s8 compute, per-group
 *        weight scales.
 *
 * For what they share and no backend owns: dynamic source quantization,
 * nibble-packed weight slicing, the custom kernel's W4 family.  Backend
 * choice must test `is_w4a8_config` or `is_e2m1_config` itself.
 */
inline bool is_w4_int8_config(const matmul_params &params) {
    return is_w4a8_config(params) || is_e2m1_config(params);
}

inline int effective_postop_leading_dim(
        const matmul_post_op &postop, int N) noexcept {
    return postop.leading_dim == -1 ? N : postop.leading_dim;
}

inline bool int8_ck_binary_postops_supported(
        const matmul_params &params, int M, int N) noexcept {
    if (params.postop_.size() != 2 || M <= 0 || N <= 0) return false;
    const auto valid
            = [&](const matmul_post_op &postop, post_op_type_t expected_type) {
        return postop.po_type == expected_type && postop.buff != nullptr
                && postop.dtype == data_type_t::f32 && postop.dims.size() == 2
                && postop.dims[0] == static_cast<int64_t>(M)
                && postop.dims[1] == static_cast<int64_t>(N)
                && effective_postop_leading_dim(postop, N) >= N;
    };
    return valid(params.postop_[0], post_op_type_t::binary_mul)
            && valid(params.postop_[1], post_op_type_t::binary_add);
}

inline bool int8_ck_postops_supported(
        const matmul_params &params, int M, int N) noexcept {
    if (params.postop_.empty()) return true;
    if (params.postop_.size() == 1) {
        const auto &postop = params.postop_[0];
        return postop.buff == nullptr
                && (postop.po_type == post_op_type_t::relu
                        || postop.po_type == post_op_type_t::sigmoid);
    }
    return int8_ck_binary_postops_supported(params, M, N);
}

/**
 * @brief Convert post-op names to a comma-separated string.
 *
 * This function takes a matmul_params structure and converts all post-op types
 * to a comma-separated string representation.
 *
 * @param params The matmul_params structure containing post-op information.
 * @return A string containing comma-separated post-op names, or "none" if no post-ops.
 */
std::string post_op_names_to_string(const matmul_params &params);

/**
 * @brief Convert matmul_algo_t enum to string representation.
 *
 * This function converts a matmul_algo_t enum value to its string representation.
 *
 * @param kernel The matmul_algo_t enum value to convert.
 * @return A const char* pointer to the string representation of the kernel type.
 */
const char *kernel_to_string(matmul_algo_t kernel);

/**
 * @brief Get post-op data types as a comma-separated string for binary_add/binary_mul.
 *
 * This function extracts data types from post-ops that are binary_add or binary_mul
 * and returns them as a comma-separated string.
 *
 * @param params The matmul_params structure containing post-op information.
 * @return A string containing comma-separated data types, or empty string if none.
 */
std::string post_op_data_types_to_string(const matmul_params &params);

inline bool may_i_use_dlp_partition(
        int batch_count, int M, int N, int num_threads, data_type_t dtype);

inline matmul_algo_t select_algo_by_heuristics_bf16_bmm(
        int BS, int M, int N, int K, int num_threads);

inline matmul_algo_t select_algo_by_heuristics_bf16_mm(int M, int N, int K);

/**
* @brief Selects the optimal matrix multiplication kernel algorithm.
*
* This function analyzes the matrix multiplication parameters and system characteristics
* to select the most appropriate kernel algorithm for optimal performance. It considers
* factors such as matrix dimensions, batch sizes, data types, available hardware features,
* and library dependencies.
*
* @param params Reference to matmul_params containing matrix multiplication configuration
* @param Batch_A Number of batches for matrix A (input tensor)
* @param Batch_B Number of batches for matrix B (weight tensor)
* @param batch_count Total number of batch operations to perform
* @param M Number of rows in matrix A and output matrix C
* @param N Number of columns in matrix B and output matrix C
* @param K Number of columns in matrix A and rows in matrix B
* @param num_threads Number of available threads for parallel execution
* @param bias Pointer to bias data; nullptr if no bias is used
* @param is_weights_const Indicates if the weights are constant
* @param beta The call's beta, which decides whether oneDNN takes a sum
*        post-op (onednn_takes_sum)
* @return matmul_algo_t The selected kernel algorithm
*/
matmul_algo_t kernel_select(matmul_params &params, int Batch_A, int Batch_B,
        int batch_count, int M, int N, int K, int num_threads, const void *bias,
        const bool is_weights_const, float beta = 0.0f);

/**
 * @brief Get the auto-tuner version number
 *
 * This function returns the version of the auto-tuner implementation currently in use.
 * The version number can be used to select between different auto-tuning strategies.
 *
 * @return unsigned int The auto-tuner version number
 */
unsigned int get_auto_tuner_ver();

/**
 * @brief Check whether the optional 2D matmul partitioner is enabled.
 *
 * @param kernel Selected backend. The partitioner preserves explicit backend
 *        selection and does not force a backend.
 */
bool should_use_mm_partitioner(const matmul_algo_t &kernel);

} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_MATMUL_UTILS_HPP
