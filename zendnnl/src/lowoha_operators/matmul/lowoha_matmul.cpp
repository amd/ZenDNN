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

#include <atomic>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include "common/bfloat16.hpp"
#include "common/float16.hpp"
#include "common/zendnnl_compat.hpp"
#include "ggml_weight_unpack.hpp"
#include "lowoha_matmul_utils.hpp"
#include "lowoha_operators/common/omp_thread_control.hpp"
#include "lowoha_operators/common/operator_instrumentation.hpp"
#include "lowoha_operators/matmul/auto_tuner/auto_tuner.hpp"
#include "lowoha_operators/matmul/backends/aocl/aocl_kernel.hpp"
#include "lowoha_operators/matmul/unreorder_cache.hpp"
#include <type_traits>
#if ZENDNNL_DEPENDS_AOCLDLP
#include "lowoha_operators/matmul/backends/aocl/aocl_postop.hpp"
#endif
#include "lowoha_operators/matmul/backends/onednn/onednn_kernel.hpp"
#include "lowoha_operators/matmul/backends/reference/reference_kernel.hpp"
#include "lowoha_operators/matmul/group_matmul/custom_kernel/pack.hpp"
#include "lowoha_operators/matmul/group_matmul/executors/n_tile/group_matmul_n_tile.hpp"
#include "lowoha_operators/matmul/group_matmul/group_matmul_direct.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/ntile_flat_parallel.hpp"
#include "lowoha_operators/matmul/group_matmul/prepack/prepack.hpp"
#include "lowoha_operators/matmul/group_matmul/single_expert/single_expert_route.hpp"
#include "lowoha_operators/matmul/matmul_native/common/kernel_cache.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_pack.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_weight_cache.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/ggml/native_ggml_formats.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/native_weight_routes.hpp"
#include "lowoha_operators/matmul/quantization/reorder_quantization.hpp"
#include "matmul_native/native_matmul.hpp"
#include "partitioning/bmm/looper/bmm_looper.hpp"
#include "partitioning/matmul/matmul_partitioner.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {

using namespace zendnnl::ops;
using zendnnl::common::size_of;

void matmul_kernel_wrapper(char layout, char transA, char transB, int M, int N,
        int K, float alpha, const void *A, int lda, const void *B, int ldb,
        float beta, void *C, int ldc, matmul_data_types &dtypes,
        zendnnl::common::matmul_algo_t &kernel, char mem_format_a,
        char mem_format_b, matmul_params &lowoha_param,
        matmul_batch_params_t &batch_params, const void *bias,
        bool is_weights_const) {
#if ZENDNNL_DEPENDS_ONEDNN
    if (kernel == matmul_algo_t::onednn
            || kernel == matmul_algo_t::onednn_blocked) {
        log_info("Using onednn kernel");
        matmul_onednn_wrapper(transA, transB, M, N, K, alpha, A, lda, B, ldb,
                beta, C, ldc, lowoha_param, batch_params, bias, kernel,
                is_weights_const);
        return;
    }
#endif

#if !ZENDNNL_DEPENDS_AOCLDLP
    log_info("Using reference kernel (AOCL-DLP fallback unavailable, was ",
            kernel_to_string(kernel), ")");
    kernel = matmul_algo_t::reference;
    reference_matmul_execute(layout, transA == 't', transB == 't', M, N, K,
            alpha, A, lda, B, ldb, bias, beta, C, ldc, is_weights_const,
            batch_params, lowoha_param);
    return;
#else
    log_info("Using AOCL DLP kernel");
    run_dlp(layout, transA, transB, M, N, K, alpha, beta, lda, ldb, ldc,
            mem_format_a, mem_format_b, A, B, C, dtypes, lowoha_param, bias,
            kernel, is_weights_const);
    return;
#endif
}

void matmul_execute(const char layout, const bool transA, const bool transB,
        const int M, const int N, const int K, const float alpha,
        const void *src, const int lda, const void *weight, const int ldb,
        const void *bias, const float beta, void *dst, const int ldc,
        const bool is_weights_const, const size_t src_type_size,
        const size_t out_type_size, const int num_threads,
        matmul_algo_t &kernel, matmul_params &params,
        matmul_batch_params_t &batch_params, unsigned int auto_version) {

    const char trans_input = transA ? 't' : 'n';
    const char trans_weight = transB ? 't' : 'n';

    // Auto-tuner kernel selection for single batch.
    if (kernel == matmul_algo_t::auto_tuner) {
        if (auto_version == 1) {
            kernel = auto_compute_matmul_v1(layout, trans_input, trans_weight,
                    M, N, K, alpha, src, lda, weight, ldb, beta, dst, ldc,
                    params.dtypes, kernel, params.mem_format_a,
                    params.mem_format_b, params, batch_params, bias,
                    is_weights_const, num_threads);
        } else {
            kernel = auto_compute_matmul_v2(layout, trans_input, trans_weight,
                    M, N, K, alpha, src, lda, weight, ldb, beta, dst, ldc,
                    params.dtypes, kernel, params.mem_format_a,
                    params.mem_format_b, params, batch_params, bias,
                    is_weights_const, num_threads);
        }
        return;
    }

    if (should_use_mm_partitioner(kernel)) {
        matmul_partition_config_t part_config;
        part_config.M = M;
        part_config.N = N;
        part_config.K = K;
        part_config.num_threads = num_threads;
        part_config.kernel = kernel;
        part_config.src_type_size = src_type_size;
        part_config.out_type_size = out_type_size;
        part_config.lda = lda;
        part_config.ldb = ldb;
        part_config.ldc = ldc;
        part_config.transA = transA;
        part_config.transB = transB;
        part_config.dtypes = params.dtypes;

        execute_partitioned_matmul(layout, trans_input, trans_weight, src,
                weight, dst, bias, part_config, params, batch_params,
                is_weights_const, alpha, beta);
        kernel = part_config.kernel;
        return;
    }

#if ZENDNNL_DEPENDS_ONEDNN
    if (kernel == matmul_algo_t::onednn
            || kernel == matmul_algo_t::onednn_blocked) {
        apilog_info("Executing matmul LOWOHA kernel with oneDNN, algo: ",
                static_cast<int>(kernel));

        matmul_onednn_wrapper(trans_input, trans_weight, M, N, K, alpha, src,
                lda, weight, ldb, beta, dst, ldc, params, batch_params, bias,
                kernel, is_weights_const);
        return;
    }

#endif

    apilog_info(
            "Executing matmul LOWOHA kernel without zendnnl-partitioner, "
            "algo: ",
            static_cast<int>(kernel));
    matmul_kernel_wrapper(layout, trans_input, trans_weight, M, N, K, alpha,
            src, lda, weight, ldb, beta, dst, ldc, params.dtypes, kernel,
            params.mem_format_a, params.mem_format_b, params, batch_params,
            bias, is_weights_const);
}

// The kernel runs a call off AOCL-DLP: the reference kernel, or oneDNN in a
// build that has it (every other kernel passes the calls it does not serve
// to AOCL-DLP).
static constexpr bool runs_off_aocl_dlp(matmul_algo_t kernel) noexcept {
    return kernel == matmul_algo_t::reference
            || (ZENDNNL_DEPENDS_ONEDNN
                    && (kernel == matmul_algo_t::onednn
                            || kernel == matmul_algo_t::onednn_blocked));
}

namespace {

struct aligned_free_t {
    void operator()(float *p) const noexcept { zendnnl_aligned_free(p); }
};
using sum_addend_t = std::unique_ptr<float, aligned_free_t>;

// scale * (c - zero_point) of the batch_count M x N matrices of dst, rows ldc
// and matrices batch_stride apart, into rows of N values.
template <typename T>
void fill_sum_addend(const T *dst, int M, int N, int ldc, size_t batch_stride,
        int batch_count, float scale, float zero_point, float *addend) {
    const int64_t rows = static_cast<int64_t>(batch_count) * M;
    const bool parallel = !omp_in_parallel() && rows * N >= (int64_t {1} << 16);
#pragma omp parallel for num_threads(effective_num_threads()) if (parallel)
    for (int64_t r = 0; r < rows; ++r) {
        const T *from = dst + (r / M) * static_cast<int64_t>(batch_stride)
                + (r % M) * ldc;
        float *to = addend + r * N;
        if constexpr (std::is_same_v<T, float>) {
            if (scale == 1.0f && zero_point == 0.0f) {
                std::memcpy(to, from, static_cast<size_t>(N) * sizeof(float));
                continue;
            }
        }
        for (int j = 0; j < N; ++j)
            to[j] = scale * (static_cast<float>(from[j]) - zero_point);
    }
}

// AOCL-DLP takes the sum post-op of params as a binary_add of addend, an F32
// copy of what it adds taken before anything writes dst: [M, N], or
// [batch_count, M, N] for a batched call, which each tile offsets as it does
// any operand of that shape.  Fails with dst untouched when there is no
// memory for the copy.
status_t lower_sum_to_binary_add(matmul_params &params, const void *dst, int M,
        int N, int ldc, int batch_count,
        const matmul_batch_params_t &batch_params, sum_addend_t &addend) {
    const auto po = std::find_if(params.postop_.begin(), params.postop_.end(),
            [](const matmul_post_op &p) {
        return p.po_type == post_op_type_t::sum;
    });
    if (po == params.postop_.end()) { return status_t::success; }
    const size_t batch_stride
            = batch_params.batch_stride_dst != static_cast<size_t>(-1)
            ? batch_params.batch_stride_dst
            : static_cast<size_t>(M) * ldc;
    const size_t m = static_cast<size_t>(M), n = static_cast<size_t>(N),
                 batches = static_cast<size_t>(batch_count);
    // zendnnl_aligned_alloc rounds the byte count up to a multiple of 64.
    constexpr size_t kMaxCount
            = (std::numeric_limits<size_t>::max() - 63) / sizeof(float);
    if (m != 0 && n != 0
            && (n > kMaxCount / m || batches > kMaxCount / (m * n))) {
        log_error("matmul_direct: the copy of dst a sum post-op adds, ",
                batch_count, " x ", M, " x ", N, " values, overflows size_t");
        return status_t::failure;
    }
    const size_t count = batches * m * n;
    addend.reset(static_cast<float *>(zendnnl_aligned_alloc(
            64, std::max<size_t>(count, 1) * sizeof(float))));
    if (!addend) {
        log_error("matmul_direct: no memory for the ", count * sizeof(float),
                " byte copy of dst a sum post-op adds");
        return status_t::failure;
    }
    const float scale = po->alpha_or_default();
    const float zp = po->beta;
    float *to = addend.get();
    switch (params.dtypes.dst) {
        case data_type_t::f32:
            fill_sum_addend(static_cast<const float *>(dst), M, N, ldc,
                    batch_stride, batch_count, scale, zp, to);
            break;
        case data_type_t::bf16:
            fill_sum_addend(
                    static_cast<const zendnnl::common::bfloat16_t *>(dst), M, N,
                    ldc, batch_stride, batch_count, scale, zp, to);
            break;
        case data_type_t::f16:
            fill_sum_addend(
                    static_cast<const zendnnl::common::float16_t *>(dst), M, N,
                    ldc, batch_stride, batch_count, scale, zp, to);
            break;
        case data_type_t::s32:
            fill_sum_addend(static_cast<const int32_t *>(dst), M, N, ldc,
                    batch_stride, batch_count, scale, zp, to);
            break;
        case data_type_t::s8:
            fill_sum_addend(static_cast<const int8_t *>(dst), M, N, ldc,
                    batch_stride, batch_count, scale, zp, to);
            break;
        case data_type_t::u8:
            fill_sum_addend(static_cast<const uint8_t *>(dst), M, N, ldc,
                    batch_stride, batch_count, scale, zp, to);
            break;
        default:
            log_error("matmul_direct: a sum post-op does not read a ",
                    dtype_info(params.dtypes.dst), " destination");
            return status_t::unimplemented;
    }
    po->po_type = post_op_type_t::binary_add;
    po->buff = to;
    po->dtype = data_type_t::f32;
    po->leading_dim = N;
    po->dims = batch_count > 1 ? std::vector<int64_t> {batch_count, M, N}
                               : std::vector<int64_t> {M, N};
    po->alpha = 1.0f;
    po->beta = 0.0f;
    return status_t::success;
}

} // namespace

// What the reference kernel does not serve of a call it takes for a post-op
// the AOCL-DLP chain does not take, or nullptr: it reads row-major operands
// as given (not a weight AOCL-DLP prepacked, nor the GGML unpack it rewrites
// in place), applies per-group weight scales of an integer weight per group
// only with a source scale of the same groups, needs a source scale for a
// bf16 / f32 source with s8 weights, and reads a binary operand as one value
// per column ({1, N}) or as rows of N values.  caller is the call's params as
// given, params the call's copy.
static const char *reference_declines(char layout, int M, int N,
        const matmul_params &params, const matmul_params &caller) {
    if (layout != 'r' && layout != 'R') { return "a column-major call"; }
    if (params.mem_format_b == 'r') { return "AOCL-prepacked weights"; }
    if (caller.packing.pack_format_b == 1) { return "GGML packed weights"; }
    const auto &qp = params.quant_params;
    const data_type_t src = params.dtypes.src;
    const data_type_t wei = params.dtypes.wei;
    if (wei == data_type_t::s8
            && (src == data_type_t::bf16 || src == data_type_t::f32)
            && qp.src_scale.buff == nullptr) {
        return "a bf16 / f32 source with s8 weights and no source scale";
    }
    const auto count = [](const std::vector<int64_t> &dims) {
        int64_t n = 1;
        for (const int64_t d : dims)
            n *= d;
        return n;
    };
    const bool int_weight = wei == data_type_t::s8
            || (wei == data_type_t::s4 && src != data_type_t::bf16
                    && !is_w4a8_config(params));
    if (int_weight && qp.wei_scale.buff != nullptr) {
        const int64_t wei_count = count(qp.wei_scale.dims);
        const int64_t src_count
                = qp.src_scale.buff != nullptr ? count(qp.src_scale.dims) : 0;
        if (wei_count > N && wei_count % N == 0
                && !(src_count > M && src_count % M == 0
                        && src_count / M == wei_count / N)) {
            return "per-group weight scales without a source scale of the "
                   "same groups";
        }
    }
    for (const auto &po : params.postop_) {
        if (zendnnl::common::is_binary_post_op(po.po_type)
                && !(po.dims.size() == 2 && po.dims[0] == 1)
                && po.leading_dim != N) {
            return "a binary operand whose rows are not N values apart";
        }
    }
    return nullptr;
}

// A gated activation with a post-op the AOCL-DLP chain does not take
// (pooling among them), which has no defined place against the activation:
// logged, the call fails before a kernel writes dst.
static bool aocl_dlp_refuses_gated_post_ops(bool unmapped_post_op) {
#if ZENDNNL_DEPENDS_AOCLDLP
    if (!unmapped_post_op) { return false; }
    log_error(
            "matmul_direct: a gated activation takes only post-ops the "
            "AOCL-DLP chain applies, not elu, square, abs, sqrt, exp, log, "
            "hardswish, hardsigmoid, binary_sub, binary_div, softmax or "
            "pooling");
    return true;
#else
    (void)unmapped_post_op;
    return false;
#endif
}

// A weight scale AOCL-DLP cannot apply (aocl_dlp_applies_wei_scale) on a call
// that reaches it: logged when report, the call fails before a kernel writes
// dst.
static bool aocl_dlp_refuses_wei_scale(const matmul_params &params,
        data_type_t src, int M, int N, int K, bool report = true) {
#if ZENDNNL_DEPENDS_AOCLDLP
    if (aocl_dlp_applies_wei_scale(params, src, M, N, K)) { return false; }
    if (report)
        log_error(
                "matmul_direct: AOCL-DLP has no kernel for a weight scale of ",
                get_num_elements(params.quant_params.wei_scale.dims),
                " values with a ", dtype_info(src), " source and a ",
                dtype_info(params.dtypes.dst), " destination");
    return true;
#else
    (void)report;
    return false;
#endif
}

// A weight-scale type AOCL-DLP does not read (aocl_dlp_applies_wei_scale_type)
// on a call that reaches it: logged when report, the call fails before a
// kernel writes dst.
static bool aocl_dlp_refuses_wei_scale_type(const matmul_params &params,
        data_type_t src, int M, int N, bool report) {
#if ZENDNNL_DEPENDS_AOCLDLP
    if (aocl_dlp_applies_wei_scale_type(params, src, M, N)) { return false; }
    if (report)
        log_error(
                "matmul_direct: AOCL-DLP's sym-quant kernel reads f32 weight "
                "scales or ones of the source scale's type, not ",
                dtype_info(params.quant_params.wei_scale.dt), " with ",
                dtype_info(params.quant_params.src_scale.dt), " source scales");
    return true;
#else
    (void)params;
    (void)src;
    (void)M;
    (void)N;
    (void)report;
    return false;
#endif
}

// An alpha or beta AOCL-DLP does not take (aocl_dlp_takes_alpha_beta) or,
// with applied, does not apply (aocl_dlp_applies_alpha_beta) on a call that
// reaches it: logged when report, the call fails before a kernel writes dst.
static bool aocl_dlp_refuses_alpha_beta(const matmul_params &params,
        data_type_t src, int M, int N, float alpha, float beta, bool applied,
        bool report = true) {
#if ZENDNNL_DEPENDS_AOCLDLP
    if (applied ? aocl_dlp_applies_alpha_beta(params, src, M, N, alpha, beta)
                : aocl_dlp_takes_alpha_beta(params, src, alpha, beta)) {
        return false;
    }
    if (report)
        log_error("matmul_direct: AOCL-DLP has no kernel for alpha=", alpha,
                ", beta=", beta, " with a ", dtype_info(src), " source, a ",
                dtype_info(params.dtypes.wei), " weight and a ",
                dtype_info(params.dtypes.dst), " destination");
    return true;
#else
    (void)params;
    (void)src;
    (void)M;
    (void)N;
    (void)alpha;
    (void)beta;
    (void)applied;
    (void)report;
    return false;
#endif
}

static bool to_group_gated_act(
        matmul_gated_act_t act, grp_matmul_gated_act_t &group_act) noexcept {
    switch (act) {
        case matmul_gated_act_t::none:
            group_act = grp_matmul_gated_act_t::none;
            return true;
        case matmul_gated_act_t::silu_and_mul:
            group_act = grp_matmul_gated_act_t::silu_and_mul;
            return true;
        case matmul_gated_act_t::gelu_and_mul:
            group_act = grp_matmul_gated_act_t::gelu_and_mul;
            return true;
        case matmul_gated_act_t::swiglu_oai_mul:
            group_act = grp_matmul_gated_act_t::swiglu_oai_mul;
            return true;
        case matmul_gated_act_t::gelu_tanh_and_mul: return false;
    }
    return false;
}

namespace {

/// The working state of a matmul_direct call after its input checks.
struct direct_call_t {
    explicit direct_call_t(const matmul_params &p) : params(p) {}
    /// The call's copy of params: reorder, kernel_select, and post-op
    /// normalization mutate effective execution state only; caller params
    /// are left unchanged so the same struct can be reused across
    /// iterations.
    matmul_params params;
    std::vector<uint8_t> quant_hold; ///< buffers of the defaulted scale
    bool quant_defaults = false; ///< apply_quant_defaults changed params
    grp_matmul_gated_act_params group_gated_act;
    bool has_gated_act = false; ///< a gated_act argument was given
    bool run_gated_act = false; ///< and it is an activation
    /// The activation has no group form: only the native BRGEMM runs it.
    bool native_only_act = false;
    int batch_count = 1;
    /// A post-op the AOCL-DLP chain does not take (aocl_dlp_maps_post_op).
    bool aocl_unmapped_post_op = false;
    bool pooling_post_op = false; ///< and one of them is pooling
    bool sum_post_op = false; ///< a sum post-op
    /// An f16 operand on a CPU without AVX512-FP16 admitted for the native
    /// BRGEMM alone (native_takes_f16).
    bool f16_isa_deferred = false;
};

/// For a call with an f16 operand on a CPU without AVX512-FP16: whether the
/// call is the native BRGEMM's to check (native_rules_apply: it asks for it,
/// or it is a batched call whose tiles the native BRGEMM is selected to
/// run), which widens and rounds f16 values with AVX-512 F and checks that
/// ISA itself; call notes it.
ZENDNNL_ALWAYS_INLINE inline bool native_takes_f16(const matmul_params &params,
        const matmul_batch_params_t &batch_params, direct_call_t &call) {
    call.f16_isa_deferred = native_rules_apply(
            params, batch_params.Batch_A, batch_params.Batch_B);
    return call.f16_isa_deferred;
}

/// Several packed S4 weight matrices, read at the default batch stride, run
/// past the buffer; a zero stride shares one matrix and is safe. matmul_direct
/// rejects such a W4A8 call.
inline bool w4a8_weight_batch_unsafe(
        const matmul_batch_params_t &batch_params) {
    return batch_params.Batch_B > 1 && batch_params.batch_stride_wei != 0;
}

/// matmul_direct's checks of a call and its normalization of call.params,
/// the call's copy of params: the status it returns before any route runs,
/// success when the call goes on.  Inlined into its callers: matmul_direct
/// runs it on every call, whatever route the call takes.
ZENDNNL_ALWAYS_INLINE inline status_t prepare_direct_call(const int M,
        const int N, const int K, const void *src, const void *weight,
        void *dst, const bool is_weights_const,
        const matmul_batch_params_t &batch_params, const matmul_params &params,
        const matmul_gated_act_params *gated_act, direct_call_t &call) {
    if (params.mem_format_b == 'r') {
        if (!params.reorder_format.valid()) {
            log_error(
                    "matmul_direct: packed weights require a valid format "
                    "tag (format=",
                    packed_format_name(params.reorder_format.format), ")");
            return status_t::failure;
        }
        if (!prepacked_format_algo_compatible(params)) {
            log_error("matmul_direct: packed format ",
                    packed_format_name(prepacked_weight_format(params)),
                    " does not match explicit matmul_algo=",
                    static_cast<int32_t>(params.lowoha_algo),
                    "; supported pairs are aocl_dlp/aocl_dlp_blocked, "
                    "native_brgemm/native_brgemm_blocked, and "
                    "moe_custom_kernel/moe_custom_kernel");
            return status_t::failure;
        }
        if (params.packing.pack_format_b != 0) {
            log_error(
                    "matmul_direct: reorder_format and GGML pack_format_b "
                    "cannot describe the same weight");
            return status_t::failure;
        }
        const packed_format format = prepacked_weight_format(params);
        if (format == packed_format::native_brgemm) {
            const data_type_t storage_dt
                    = native::native_storage_weight_dtype(params.dtypes.wei);
            if (K <= 0 || N <= 0
                    || !native::native_layout_fits(
                            storage_dt, K, N, native::kNativeLayoutPackNr)) {
                log_error(
                        "matmul_direct: native packed-weight provenance is "
                        "incompatible with weight dtype/geometry");
                return status_t::failure;
            }
        }
        if (params.wei_buffer_capacity_bytes != 0) {
            const size_t required
                    = prepacked_weight_required_bytes(params, K, N, N, false);
            if (required == 0 || params.wei_buffer_capacity_bytes < required) {
                log_error(
                        "matmul_direct: packed-weight buffer is "
                        "too small or incompatible (declared=",
                        params.wei_buffer_capacity_bytes,
                        ", required=", required, ")");
                return status_t::failure;
            }
        }
    }

    // The MX types have one reader, the custom kernel, and only in their
    // roles; every other backend would read them as a wider type.  Outside
    // the diagnostic gate.
    if (!mx_types_in_role(params)) {
        log_error(
                "matmul_direct: f4_e2m1 is accepted only as the weight type "
                "and f8_e8m0 and f8_e4m3 only as the weight scale of an "
                "f4_e2m1 weight; only NVFP4 takes a wei_global_scale");
        return status_t::failure;
    }

    // F16 ISA check must always run — not gated behind diagnostics.
    // Prevents undefined behavior on platforms without AVX512-FP16 support.
    // Covers every F16-bearing operand: src / wei / dst, bias, and any binary
    // post-op buffer. Anything else slips through to a kernel that touches
    // F16 storage and produces wrong results on non-FP16 hardware.  A call
    // that asks for the native BRGEMM takes its requirement instead, and
    // MXFP4's custom kernel widens an f16 bias with AVX-512F alone.
    const bool is_f16 = (params.dtypes.src == data_type_t::f16
            || params.dtypes.wei == data_type_t::f16
            || params.dtypes.dst == data_type_t::f16
            || (params.dtypes.bias == data_type_t::f16
                    && params.dtypes.wei != data_type_t::f4_e2m1));
    if (is_f16 && !zendnnl_platform_info().get_avx512_f16_status()
            && !native_takes_f16(params, batch_params, call)) {
        apilog_warning(
                "F16 data type is not supported on this platform "
                "(requires AVX512-FP16).");
        return status_t::isa_unsupported;
    }

    // Validate inputs unless ZENDNNL_DIAGNOSTICS_ENABLE=0 is set (the gate
    // defaults to enabled). In production hot paths where the variable is
    // explicitly disabled, this resolves to a single predicted-taken branch,
    // skipping the full validation path (null-pointer checks, dimension
    // checks, and quantization-parameter validation).
    // Judges the call with oneDNN's default source scale applied, whatever
    // ZENDNNL_DIAGNOSTICS_ENABLE says. A null pointer or a non-positive
    // Batch_A leaves the call as given. The M ones are built only after
    // validation, and not for a call matmul_direct rejects for its weight
    // batch, so a rejected call allocates nothing. An allocation failure
    // fails the call.
    call.quant_defaults = params.dtypes.wei == data_type_t::s4
            && params.dtypes.src == data_type_t::s8
            && params.quant_params.src_scale.buff == nullptr && src != nullptr
            && weight != nullptr && dst != nullptr && batch_params.Batch_A > 0
            && apply_quant_defaults(call.params, M, N, K, call.quant_hold,
                    native::native_brgemm_requested(params,
                            std::max(batch_params.Batch_A,
                                    batch_params.Batch_B)));
    const matmul_params &params_to_validate
            = call.quant_defaults ? call.params : params;
    status_t status = zendnnl::common::op_instrumentation::validate([&]() {
        return validate_matmul_direct_inputs(src, weight, dst, M, N, K,
                batch_params.Batch_A, batch_params.Batch_B, params_to_validate,
                is_weights_const);
    });
    if (status != status_t::success) { return status; }
    if (call.quant_defaults && !w4a8_weight_batch_unsafe(batch_params)) {
        try {
            materialize_quant_defaults(call.params, call.quant_hold);
        } catch (const std::bad_alloc &) {
            log_error(
                    "matmul_direct: out of memory building default quant "
                    "scales");
            return status_t::failure;
        }
    }

    // Defaults N for binary post-ops when leading_dim is -1. Mutates the
    // call's copy only. Must always execute regardless of
    // ZENDNNL_DIAGNOSTICS_ENABLE.
    // Notes a sum post-op, and the post-ops the AOCL-DLP chain does not take.
    for (auto &po : call.params.postop_) {
        if (po.po_type == post_op_type_t::sum) {
            // The kernels hold one copy of the dst a sum post-op adds.
            if (call.sum_post_op) {
                log_error(
                        "matmul_direct: a call takes at most one sum post-op");
                return status_t::failure;
            }
            call.sum_post_op = true;
        }
        if (!aocl_dlp_maps_post_op(po.po_type)) {
            call.aocl_unmapped_post_op = true;
            call.pooling_post_op |= po.po_type == post_op_type_t::pooling;
        }
        // Materialize operation-specific defaults on the per-call copy.
        // In particular, an omitted Swish/ELU alpha or sum scale becomes 1
        // while an explicitly supplied zero remains zero.
        po.apply_alpha_default();
        if (zendnnl::common::is_binary_post_op(po.po_type)) {
            if (po.leading_dim == -1) { po.leading_dim = N; }
            if (po.dtype == data_type_t::f16
                    && !zendnnl_platform_info().get_avx512_f16_status()
                    && !native_takes_f16(params, batch_params, call)) {
                apilog_warning(
                        "F16 binary post-op tensor is not supported on this "
                        "platform "
                        "(requires AVX512-FP16).");
                return status_t::isa_unsupported;
            }
        } else if (po.po_type == post_op_type_t::clip) {
            // matmul_post_op encodes clip bounds as (alpha = lower, beta = upper).
            if (po.alpha > po.beta) {
                log_info("Clip post-op: alpha (", po.alpha, ") > beta (",
                        po.beta, "), swapping to keep lower <= upper.");
                std::swap(po.alpha, po.beta);
            }
        }
    }

    call.batch_count = std::max(batch_params.Batch_A, batch_params.Batch_B);
    if (gated_act != nullptr) {
        call.native_only_act
                = gated_act->act == matmul_gated_act_t::gelu_tanh_and_mul;
        if (!call.native_only_act
                && !to_group_gated_act(
                        gated_act->act, call.group_gated_act.act)) {
            log_error("matmul_direct: unsupported gated activation value ",
                    static_cast<int>(gated_act->act));
            return status_t::failure;
        }
        call.has_gated_act = true;
    }
    call.run_gated_act = call.has_gated_act
            && (call.native_only_act
                    || call.group_gated_act.act
                            != grp_matmul_gated_act_t::none);
    if (call.run_gated_act && call.batch_count != 1) {
        log_error(
                "matmul_direct: gated activation is supported only for a "
                "single batch");
        return status_t::failure;
    }
    return status_t::success;
}

/// For a call that runs on a route other than the native BRGEMM: an
/// infinite bound of a clip post-op becomes the largest finite value on its
/// side, of f32, or of int32 for an integer destination, whose kernels read
/// the bounds as int32 values.  The clip then keeps every f32 result, and
/// every integer result but one: the upper bound of an integer destination
/// is 2147483520, the largest float below 2^31, so an s32 result above it
/// (one of the 127 values below INT32_MAX) is clipped to it.
inline void bound_infinite_clips(matmul_params &params) {
    const data_type_t dst = params.dtypes.dst;
    const bool int_dst = dst == data_type_t::s32 || dst == data_type_t::s8
            || dst == data_type_t::u8;
    // 2147483520 is the largest float below 2^31.
    const float top
            = int_dst ? 2147483520.0f : std::numeric_limits<float>::max();
    const float bottom
            = int_dst ? -2147483648.0f : std::numeric_limits<float>::lowest();
    for (matmul_post_op &po : params.postop_) {
        if (po.po_type != post_op_type_t::clip) continue;
        if (std::isinf(po.alpha)) po.alpha = po.alpha > 0 ? top : bottom;
        if (std::isinf(po.beta)) po.beta = po.beta > 0 ? top : bottom;
    }
}

/// Points q at held, a copy of the elements its dims name; a null buffer,
/// or dims that name no element, stay as they are.
void point_at_copy(matmul_quantization_params_t::matmul_quant_t &q,
        std::vector<uint8_t> &held) {
    const int64_t n = checked_quant_param_num_elements(q.dims);
    const size_t bytes = n > 0 ? static_cast<size_t>(n) * size_of(q.dt) : 0;
    if (q.buff == nullptr || bytes == 0) return;
    const uint8_t *from = static_cast<const uint8_t *>(q.buff);
    held.assign(from, from + bytes);
    q.buff = held.data();
}

/// The fields of the line a call logs at the info level of the API log, up
/// to its kernel.
std::string direct_call_text(int M, int N, int K, float alpha, float beta,
        int lda, int ldb, int ldc, bool transA, bool transB, const void *bias,
        bool is_weights_const, const matmul_batch_params_t &batch_params,
        const matmul_params &params) {
    std::ostringstream ss;
    const std::string dtypes = post_op_data_types_to_string(params);
    ss << "LOWOHA matmul_direct: M=" << M << ", N=" << N << ", K=" << K
       << ", alpha=" << alpha << ", beta=" << beta << ", lda=" << lda
       << ", ldb=" << ldb << ", ldc=" << ldc
       << ", transA=" << (transA ? "true" : "false")
       << ", transB=" << (transB ? "true" : "false")
       << ", input_dtype=" << dtype_info(params.dtypes.src)
       << ", weight_dtype=" << dtype_info(params.dtypes.wei)
       << ", output_dtype=" << dtype_info(params.dtypes.dst)
       << ", bias_dtype=" << dtype_info(params.dtypes.bias)
       << ", bias=" << (bias != nullptr ? "true" : "false")
       << ", is_weights_const=" << (is_weights_const ? "true" : "false")
       << ", post_op=[" << post_op_names_to_string(params) << "]"
       << ", post_op_dtype=[" << (dtypes.empty() ? "none" : dtypes) << "]"
       << ", Batch_A=" << batch_params.Batch_A
       << ", Batch_B=" << batch_params.Batch_B
       << ", plugin_op=" << params.plugin_op
       << ", dynamic_quant=" << (params.dynamic_quant ? "true" : "false");
    return ss.str();
}

/// The line of a batched call whose tiles ran on the native BRGEMM, with the
/// fields of a single call's (native_layout_matmul): weight_cache is 0 for
/// weights packed for the call, prepacked for native prepacks read where
/// they lie.
void log_native_batched(int M, int N, int K, float alpha, float beta, int lda,
        int ldb, int ldc, bool transA, bool transB, const void *bias,
        const void *weight, bool is_weights_const,
        const matmul_batch_params_t &batch_params, const matmul_params &params,
        const char *weight_cache, bool raw_layout,
        zendnnl::profile::profiler_t *profiler) {
    if (!apilog_info_enabled() && profiler == nullptr) return;
    std::ostringstream ss;
    ss << direct_call_text(M, N, K, alpha, beta, lda, ldb, ldc, transA, transB,
            bias, is_weights_const, batch_params, params)
       << ", kernel=" << kernel_to_string(native::native_bmm_algo())
       << ", layout=";
    if (raw_layout)
        ss << "raw";
    else
        ss << "native_nr" << native::kNativeLayoutPackNr;
    ss << ", weight_cache=" << weight_cache << ", gated_act=none";
    const std::string line = ss.str();
    if (apilog_info_enabled()) apilog_info(line);
    if (profiler != nullptr) {
        profilelog_verbose(line, ", weight_address=", weight,
                ", time=", profiler->tbp_elapsedtime(),
                profiler->get_res_str());
    }
}

/// One terminal native-BMM error. An empty reason means the preflight already
/// logged a record-specific diagnostic; nullptr is an unclassified tile error.
void log_native_bmm_failure(const char *what, const char *reason) {
    if (reason != nullptr && reason[0] == '\0') return;
    log_error("matmul_direct: ", what, " (",
            reason != nullptr ? reason : "tile execution failed",
            "); ALGO 3/6 takes no fallback route");
}

/// A batched call on native prepacks (is_native_prepacked_weight): the
/// tiles of the batched layer run on the native BRGEMM over the prepack of
/// each matrix where it lies (bmm_native_execute), as a single call on such
/// a prepack does.  The matrices of the batch are each a native prepack of
/// the call's K x N weight, batch_stride_wei elements apart (one shared
/// prepack for Batch_B of 1 or a stride of 0).  True when the call ends
/// here, with status its status: the tiles ran, or the batch names several
/// prepacks without a valid stride/capacity (failure, with nothing read or
/// written).  False when the tiles do not run the call.
ZENDNNL_NOINLINE bool batched_on_native_prepacks(const char layout,
        const bool transA, const bool transB, const int M, const int N,
        const int K, const float alpha, const void *src, const int lda,
        const void *weight, const int ldb, const void *bias, const float beta,
        void *dst, const int ldc, const bool is_weights_const,
        const matmul_batch_params_t &batch_params,
        const matmul_batch_params_t &log_batch_params,
        const matmul_params &exec_params, const matmul_params &params,
        const int num_threads, const int32_t omp_mt,
        zendnnl::profile::profiler_t *profiler, status_t &status) {
    status = status_t::unimplemented;
    size_t stride = 0;
    const size_t one = native::native_packed_bytes(
            exec_params.dtypes.wei, K, N, native::kNativeLayoutPackNr);
    if (one == 0) {
        log_error("matmul_direct: native-prepacked BMM layout size overflow");
        status = status_t::failure;
        return true;
    }
    if (batch_params.Batch_B > 1) {
        if (batch_params.batch_stride_wei == static_cast<size_t>(-1)) {
            log_error(
                    "matmul_direct: a batch of native prepacks needs "
                    "batch_stride_wei, the elements from one prepack to the "
                    "next");
            status = status_t::failure;
            return true;
        }
        const size_t elem = size_of(exec_params.dtypes.wei);
        if (elem == 0
                || batch_params.batch_stride_wei
                        > std::numeric_limits<size_t>::max() / elem) {
            log_error(
                    "matmul_direct: native-prepacked BMM weight stride "
                    "overflows bytes");
            status = status_t::failure;
            return true;
        }
        stride = batch_params.batch_stride_wei * elem;
        if (stride != 0 && stride < one) {
            log_error(
                    "matmul_direct: native-prepacked BMM weight stride is "
                    "smaller than one native layout");
            status = status_t::failure;
            return true;
        }
    }
    size_t required = one;
    if (batch_params.Batch_B > 1 && stride != 0) {
        const size_t gaps = static_cast<size_t>(batch_params.Batch_B - 1);
        if (gaps > (std::numeric_limits<size_t>::max() - one) / stride) {
            log_error(
                    "matmul_direct: native-prepacked BMM weight span "
                    "overflows bytes");
            status = status_t::failure;
            return true;
        }
        required += gaps * stride;
    }
    if (exec_params.wei_buffer_capacity_bytes != 0
            && exec_params.wei_buffer_capacity_bytes < required) {
        log_error(
                "matmul_direct: native-prepacked BMM weight buffer is smaller "
                "than the batch span");
        status = status_t::failure;
        return true;
    }
    const char *why = nullptr;
    bool ran = false;
    bool raw_execution = false;
    {
        const thread_guard tg(num_threads, omp_mt);
        // The native layout is the weight's own: no ldb, no transB.
        ran = bmm::bmm_native_execute(layout, transA, false, M, N, K, alpha,
                src, lda, weight, N, bias, beta, dst, ldc, batch_params,
                num_threads, exec_params, weight, stride, status, why,
                raw_execution);
    }
    if (!ran) { return false; }
    if (status != status_t::success) {
        log_native_bmm_failure(
                "native BMM did not serve a native-prepacked call", why);
        return true;
    }
    if (profiler != nullptr) { profiler->tbp_stop(); }
    log_native_batched(M, N, K, alpha, beta, lda, ldb, ldc, transA, transB,
            bias, weight, is_weights_const, log_batch_params, params,
            "prepacked", raw_execution, profiler);
    return true;
}

/// The one GGML validation and normalization path shared by execution and its
/// native preflight.  It changes only the call's params copy and redirects
/// weight to library-owned storage; the caller's packed bytes stay read-only.
status_t unpack_ggml_for_matmul(const void *&weight, int N, int K, int ldb,
        bool transB, matmul_params &params, bool is_weights_const,
        int Batch_B) {
    const status_t valid = zendnnl::common::op_instrumentation::validate([&]() {
        return validate_ggml_packed_inputs(
                params, is_weights_const, Batch_B, transB);
    });
    if (valid != status_t::success) return valid;
    if (!ggml_packed_gemm_supported(params)) {
        log_error(
                "GGML packed weights require sym-quant per-group int8: "
                "an s8 source, or an f32/bf16 source with dynamic_quant, "
                "and a non-scalar source scale");
        return status_t::failure;
    }
    return unpack_ggml_weights_and_cache(
            weight, N, K, ldb, transB ? 't' : 'n', params, is_weights_const);
}

} // namespace

status_t native_brgemm_refusal(const char layout, const bool transA,
        const bool transB, const int M, const int N, const int K,
        const float alpha, const void *src, const int lda, const void *weight,
        const int ldb, const void *bias, const float beta, void *dst,
        const int ldc, const bool is_weights_const,
        const matmul_batch_params_t &batch_params, const matmul_params &params,
        const matmul_gated_act_params *gated_act, const char **reason) {
    direct_call_t call(params);
    if (prepare_direct_call(M, N, K, src, weight, dst, is_weights_const,
                batch_params, params, gated_act, call)
                    != status_t::success
            || params.dtypes.wei == data_type_t::f4_e2m1
            || !native::native_brgemm_selected(call.params))
        return status_t::success;
    const void *exec_weight = weight;
    const matmul_algo_t requested_algo = native::native_brgemm_requested_algo(
            call.params, call.batch_count);
    const bool unpack_first = call.batch_count == 1
            && native::native_ggml_dense_native(call.params)
            && requested_algo == matmul_algo_t::native_brgemm_blocked;
    if (unpack_first) {
        const status_t unpacked = unpack_ggml_for_matmul(exec_weight, N, K, ldb,
                transB, call.params, is_weights_const, batch_params.Batch_B);
        // Let execution report malformed GGML input through its normal
        // validation path; a refusal must always carry a native reason.
        if (unpacked != status_t::success) return status_t::success;
    }
    // A dynamic quantization writes the scales and zero points it makes
    // into the buffers of the call's params: the check writes into copies.
    std::vector<uint8_t> scale_copy, zp_copy;
    if (call.params.dynamic_quant) {
        point_at_copy(call.params.quant_params.src_scale, scale_copy);
        point_at_copy(call.params.quant_params.src_zp, zp_copy);
    }
    const int32_t num_threads = resolve_num_threads(
            call.params.num_threads, thread_guard::max_threads());
    status_t status = status_t::success;
    const char *why = nullptr;
    const bool native_checked = native::native_layout_check(layout, transA,
            transB, M, N, K, alpha, src, lda, exec_weight, ldb, bias, beta, dst,
            ldc, is_weights_const, call.batch_count, num_threads,
            call.run_gated_act ? gated_act->act : matmul_gated_act_t::none,
            call.params, status, why);
    if (!native_checked) return status_t::success;
    if (reason != nullptr) *reason = why;
    return status;
}

status_t matmul_direct(const char layout, const bool transA, const bool transB,
        const int M, const int N, const int K, const float alpha,
        const void *src, const int lda, const void *weight, const int ldb,
        const void *bias, const float beta, void *dst, const int ldc,
        const bool is_weights_const, const matmul_batch_params_t &batch_params,
        const matmul_params &params, const matmul_gated_act_params *gated_act) {
    // Profiler overhead in production (ZENDNNL_ENABLE_PROFILER unset):
    //  - profiler_t constructor: eliminated by dead store elimination at -O3
    //    when profiler is never used.
    //  - is_profile_enabled(): negligible (cached static const bool, shared
    //    across all translation units via inline linkage).
    //  - if (is_profile) branch: negligible (always false, branch predictor
    //    learns not-taken quickly).
    profiler_t profiler;
    bool is_profile = is_profile_enabled();
    if (is_profile) { profiler.tbp_start(); }

    direct_call_t call(params);
    const status_t checked = prepare_direct_call(M, N, K, src, weight, dst,
            is_weights_const, batch_params, params, gated_act, call);
    if (checked != status_t::success) { return checked; }
    // Not in validation, which the native BRGEMM's refusal shares.
    if (w4a8_weight_batch_unsafe(batch_params) && is_w4a8_config(call.params)
            && params.packing.pack_format_b != 1) {
        log_error(
                "matmul_direct: W4A8 with Batch_B > 1 needs batch_stride_wei "
                "= 0 (one shared weight)");
        return status_t::failure;
    }

    // MXFP4 has one backend, the custom kernel, reached through the one-op
    // grouped route below (`group_matmul/selection/mxfp4_route.hpp`).
    // Decided on the data type, outside the diagnostic gate, so no f4_e2m1
    // call reaches the native BRGEMM or kernel_select.  The scalar
    // ZENDNNL_MATMUL_ALGO chooses among backends none of which reads
    // f4_e2m1, so it does not apply; an explicit per-call algorithm does.
    const bool mxfp4 = params.dtypes.wei == data_type_t::f4_e2m1;
    if (mxfp4
            && (validate_mxfp4_inputs(params, M, N, K, batch_params.Batch_A,
                        batch_params.Batch_B, is_weights_const)
                            != status_t::success
                    || (layout != 'r' && layout != 'R')
                    || (params.lowoha_algo != matmul_algo_t::none
                            && params.lowoha_algo
                                    != matmul_algo_t::moe_custom_kernel))) {
        log_error(
                "matmul_direct: MXFP4 runs only on the custom kernel, which "
                "needs the MXFP4 contract (see validate_mxfp4_inputs), a "
                "single row-major batch and no per-call algorithm other than "
                "moe_custom_kernel");
        return status_t::failure;
    }
    matmul_params &exec_params = call.params;
    matmul_batch_params_t exec_batch_params = batch_params;
    const void *exec_weight = weight;
    std::shared_ptr<void> native_aocl_weight;

    size_t src_type_size = size_of(exec_params.dtypes.src);
    const size_t weight_type_size = size_of(exec_params.dtypes.wei);
    const size_t out_type_size = size_of(exec_params.dtypes.dst);

    const int batch_count = call.batch_count;
    // With no process algorithm, supported dtype families implicitly default
    // to native BRGEMM, while an explicit per-call choice may still select
    // AOCL/oneDNN on the same raw tensor. Keep the explicit non-native reader
    // out of place and hold the shared raw-read lock for its whole call. A
    // concurrent backend may build an out-of-place layout, but cannot publish
    // an in-place image until this reader has finished.
    const matmul_algo_t process_algo = static_cast<matmul_algo_t>(
            matmul_config_t::instance().get_algo());
    const bool explicit_non_native_raw_default = batch_count == 1
            && exec_params.mem_format_b == 'n'
            && process_algo == matmul_algo_t::none
            && exec_params.lowoha_algo != matmul_algo_t::none
            && !native::is_native_brgemm_algo(exec_params.lowoha_algo)
            && exec_params.packing.pack_format_b == 0
            && native::is_default_native_matmul(exec_params);
    if (explicit_non_native_raw_default
            && effective_weight_cache_type(exec_params.weight_cache_type)
                    == 2) {
        exec_params.weight_cache_type = 1;
        apilog_verbose(
                "[MATMUL DEFAULT-NATIVE SHARED RAW] capped weight cache at 1 "
                "so "
                "implicit native and explicit non-native calls can reuse the "
                "same raw weight safely");
    }
    weight_raw_read_guard explicit_backend_raw_read(
            explicit_non_native_raw_default);
    if (explicit_non_native_raw_default) {
        const size_t raw_bytes = native::native_raw_weight_bytes(
                exec_params.dtypes.wei, K, N, ldb, transB);
        const size_t owned
                = std::max(raw_bytes, exec_params.wei_buffer_capacity_bytes);
        if (native::native_weight_packed_in_place(weight, owned)) {
            log_error("matmul_direct: explicit non-native ",
                    dtype_info(exec_params.dtypes.wei),
                    " call cannot read a raw weight after the implicit native "
                    "route rewrote it in place");
            return status_t::failure;
        }
    }
    const grp_matmul_gated_act_params &group_gated_act = call.group_gated_act;
    const grp_matmul_gated_act_params *group_gated_act_ptr
            = call.has_gated_act ? &call.group_gated_act : nullptr;
    const bool run_gated_act = call.run_gated_act;
    const int32_t omp_mt = thread_guard::max_threads();
    const int32_t num_threads
            = resolve_num_threads(exec_params.num_threads, omp_mt);
    const bool native_prepacked_bmm = batch_count > 1 && !mxfp4
            && !run_gated_act && is_native_prepacked_weight(exec_params)
            && native::native_format_of(exec_params.dtypes.wei) != nullptr
            && exec_params.dtypes.wei != data_type_t::s4
            && (!exec_params.dynamic_quant
                    || exec_params.dtypes.wei == data_type_t::s8)
            && native::native_base_isa();
    const bool named_native_raw_bmm = batch_count > 1
            && native::is_native_brgemm_algo(exec_params.lowoha_algo)
            && exec_params.mem_format_b == 'n'
            && exec_params.packing.pack_format_b == 0
            && native::native_bmm_environment_selected();
    const bool native_raw_bmm = batch_count > 1 && !mxfp4 && !run_gated_act
            && !is_native_prepacked_weight(exec_params)
            && exec_params.mem_format_b == 'n'
            && exec_params.packing.pack_format_b == 0
            && (native::native_bmm_selected(exec_params)
                    || named_native_raw_bmm);
    const bool native_bmm_terminal = native_prepacked_bmm || native_raw_bmm;
    const bool native_bmm_after_quant = native_bmm_terminal
            && exec_params.dtypes.wei == data_type_t::s8
            && exec_params.packing.pack_format_b == 0
            && is_dynamic_quant_config(exec_params);
    // A single native call may hand a safe refusal to its default route.
    // Native BMM selection is terminal below: it never falls back to AOCL.

    // One normalization path serves selected blocked-native GGML formats the
    // native BRGEMM serves (native_ggml_dense_native) and the existing
    // group/scalar route.  Only an effective ALGO 3 request normalizes before
    // native inspection; ALGO 6 and non-native overrides retain their old
    // packed-weight refusal followed by the normal unpack.
    bool ggml_unpacked = false;
    const auto unpack_ggml = [&]() -> status_t {
        const status_t unpacked = unpack_ggml_for_matmul(exec_weight, N, K, ldb,
                transB, exec_params, is_weights_const,
                exec_batch_params.Batch_B);
        if (unpacked == status_t::success) ggml_unpacked = true;
        return unpacked;
    };
    const matmul_algo_t requested_native_algo
            = native::native_brgemm_requested_algo(exec_params, batch_count);
    // A call the native BRGEMM hands back takes the default route over the
    // unpacked weight while it holds no image (native_ggml_unpacked).
    if (batch_count == 1 && native::native_ggml_dense_native(exec_params)
            && requested_native_algo == matmul_algo_t::native_brgemm_blocked) {
        const status_t unpacked = unpack_ggml();
        if (unpacked != status_t::success) return unpacked;
    }
    // A selected native route that sees the original pack of such a GGML
    // format may hand it back.  Its actual downstream reader uses the
    // normalized allocation, so defer the raw hold and cache-mode cap until
    // that allocation exists.
    const bool defer_ggml_hold = native::native_ggml_dense_native(exec_params)
            && native::native_brgemm_selected(exec_params);

    // The native BRGEMM takes the calls that ask for it: it serves them or
    // hands safe refusals back for AOCL-DLP fallback (native_layout_matmul).
    // Those and the calls it only inspects continue below as without it.
    // MXFP4 is never among them: its one backend is the custom kernel.
    native::native_weight_raw_hold_t handed_back_weight;
    const bool native_selected = native::native_brgemm_selected(exec_params);
    // A call of a process-wide native mode that does not select the native
    // BRGEMM reads a GGML pack only in its unpack, which holds the pack's
    // blocks while it reads them; with one hold per thread, the call holds
    // the unpacked weight instead, once that exists.
    const bool hold_unpacked = matmul_config_t::is_native_brgemm_algo()
            && !native_selected && exec_params.packing.pack_format_b == 1;
    if (matmul_config_t::is_native_brgemm_algo() && !native_selected) {
        // A non-native prepack or explicitly selected backend still shares
        // this process with in-place native packing. Hold/check its complete
        // weight span before another reader can consume it.
        if (!hold_unpacked) {
            const status_t held = native::native_hold_handed_back_weight(
                    handed_back_weight, layout, weight, K, N, ldb, transB,
                    exec_params, &exec_batch_params);
            if (held != status_t::success) return held;
        }
        exec_params.weight_cache_type
                = std::min<int32_t>(exec_params.weight_cache_type, 1);
    }
    // An MXFP4 call the native BRGEMM is selected for but never serves runs
    // on the custom kernel through the grouped dispatcher, holding its weight
    // until it returns as a call handed back does.
    if (mxfp4 && native_selected && matmul_config_t::is_native_brgemm_algo()) {
        const status_t held = native::native_hold_handed_back_weight(
                handed_back_weight, layout, weight, K, N, ldb, transB,
                exec_params, &exec_batch_params);
        if (held != status_t::success) return held;
        exec_params.weight_cache_type
                = std::min<int32_t>(exec_params.weight_cache_type, 1);
    }
    // A batched call on native prepacks runs its tiles on the native BRGEMM
    // over them in a process that names a native algorithm for its single or
    // its batched calls (native_bmm_prepacks_selected), whatever the other
    // names.  Dynamic source quantization delays this call until the batch
    // has been quantized once.
    if (native_prepacked_bmm && !native_bmm_after_quant) {
        status_t tiles_status = status_t::success;
        if (batched_on_native_prepacks(layout, transA, transB, M, N, K, alpha,
                    src, lda, weight, ldb, bias, beta, dst, ldc,
                    is_weights_const, exec_batch_params, batch_params,
                    exec_params, params, num_threads, omp_mt,
                    is_profile ? &profiler : nullptr, tiles_status)) {
            return tiles_status;
        }
        log_error(
                "matmul_direct: native BMM did not serve a native-prepacked "
                "call; ALGO 3/6 takes no fallback route");
        return tiles_status == status_t::success ? status_t::unimplemented
                                                 : tiles_status;
    }
    if (!mxfp4 && native_selected && !native_bmm_terminal) {
        const bool native_requested
                = native::native_brgemm_requested(exec_params, batch_count);
        const bool native_prepacked = is_native_prepacked_weight(exec_params);
        status_t native_status = status_t::success;
        if (native::native_layout_matmul(layout, transA, transB, M, N, K, alpha,
                    src, lda, exec_weight, ldb, bias, beta, dst, ldc,
                    is_weights_const, batch_count, num_threads,
                    run_gated_act ? gated_act->act : matmul_gated_act_t::none,
                    exec_params, is_profile ? &profiler : nullptr,
                    native_status, &exec_batch_params)) {
            return native_status;
        }
        // The other routes read f16 operands only with AVX512-FP16.  The
        // tiles of a batched call on raw weights run below, on the native
        // BRGEMM (native_tiles): the check waits for them.
        const bool raw_tiles_pending = batch_count > 1 && !run_gated_act
                && !native_prepacked
                && native::native_bmm_selected(exec_params);
        if (call.f16_isa_deferred && !raw_tiles_pending) {
            apilog_warning(
                    "F16 data type is not supported on this platform "
                    "(requires AVX512-FP16).");
            return status_t::isa_unsupported;
        }
        if (native_requested || native_prepacked) {
            const bool native_prepacked_woq = native_prepacked
                    && exec_params.dtypes.src == data_type_t::bf16
                    && (exec_params.dtypes.wei == data_type_t::s4
                            || exec_params.dtypes.wei == data_type_t::u4)
                    && !exec_params.dynamic_quant;
            // A native-packed buffer has one reader. The only direct-MatMul
            // exception is A16W4 WOQ, which derives an AOCL-DLP reader. Every
            // other declined native prepack fails closed; raw weights may
            // still continue through their normal route.
            if (native_prepacked && !native_prepacked_woq) {
                log_error(
                        "matmul_direct: native-prepacked weights were not "
                        "served by native BRGEMM; only A16W4 WOQ may adapt "
                        "to AOCL-DLP");
                return native_status == status_t::success
                        ? status_t::unimplemented
                        : native_status;
            }
            if (native_prepacked && exec_batch_params.Batch_B > 1
                    && exec_batch_params.batch_stride_wei != 0) {
                log_error(
                        "matmul_direct: native-prepacked BMM supports only one "
                        "shared weight (Batch_B=1 or batch_stride_wei=0)");
                return status_t::unimplemented;
            }
            if (native_prepacked) {
                const status_t converted = get_or_cache_native_aocl_weight(
                        weight, K, N, ldb, transB, num_threads, exec_params,
                        is_weights_const, native_aocl_weight);
                if (converted != status_t::success) return converted;
                exec_weight = native_aocl_weight.get();
                exec_params.mem_format_b = 'r';
                exec_params.reorder_format.format = packed_format::aocl_dlp;
                exec_params.wei_buffer_capacity_bytes = 0;
                // The derived cache owns this pointer. Do not let AOCL retain
                // a separate pointer-keyed sentinel beyond the shared lease.
                exec_params.weight_cache_type = 0;
            }
            // A normalized GGML weight retains the packed call's fallback
            // contract rather than being treated as a caller-provided raw
            // weight.
            const bool ggml_fallback
                    = exec_params.packing.pack_format_b == 1 || ggml_unpacked;
            // A raw BMM must retain its normal ZENDNNL_BMM_ALGO selection.
            // AOCL-prepacked fallback weights need the blocked reader.
            if (!ggml_fallback) {
                exec_params.lowoha_algo
                        = batch_count > 1 && exec_params.mem_format_b == 'n'
                        ? matmul_algo_t::none
                        : matmul_algo_t::aocl_dlp_blocked;
            }
            // Native accepts an infinite side as an open clip bound.  The
            // fallback backends take the existing finite representation, so
            // normalize their copy before applying their validation rules.
            bound_infinite_clips(exec_params);
            // A call without lowoha_algo runs on the default route, through its
            // checks: those of a single call took what only the native BRGEMM
            // serves.  Its weight stays raw (weight cache mode 1 at most), as a
            // later call on the buffer may read it on the native BRGEMM, and the
            // call holds the bytes it reads of it (every matrix of a batched
            // call) against an in-place rewrite by a concurrent native call
            // until it returns.
            const matmul_params &params_to_validate = ggml_fallback
                    ? (call.quant_defaults ? call.params : params)
                    : exec_params;
            const status_t status
                    = zendnnl::common::op_instrumentation::validate([&]() {
                return validate_matmul_direct_inputs(src, exec_weight, dst, M,
                        N, K, batch_params.Batch_A, batch_params.Batch_B,
                        params_to_validate, is_weights_const, false);
            });
            if (status != status_t::success) { return status; }
            if (!native_prepacked && !defer_ggml_hold) {
                // exec_weight is the caller's weight, or a library-owned GGML
                // normalization.
                const status_t held = native::native_hold_handed_back_weight(
                        handed_back_weight, layout, exec_weight, K, N, ldb,
                        transB, exec_params, &exec_batch_params);
                if (held != status_t::success) { return held; }
            }
            exec_params.weight_cache_type
                    = std::min<int32_t>(exec_params.weight_cache_type, 1);
        } else if (matmul_config_t::is_native_brgemm_algo()
                && !native_requested) {
            // A process-wide native mode inspects every non-requested call for
            // an in-place image. It keeps its original backend while holding
            // all weight bytes that backend will read.
            if (!defer_ggml_hold) {
                const status_t held = native::native_hold_handed_back_weight(
                        handed_back_weight, layout, exec_weight, K, N, ldb,
                        transB, exec_params, &exec_batch_params);
                if (held != status_t::success) return held;
            }
            exec_params.weight_cache_type
                    = std::min<int32_t>(exec_params.weight_cache_type, 1);
        }
    }
    // Native BMM selection is terminal: a supported call runs on the native
    // tiles, and any refusal is returned with dst untouched.  AOCL-DLP is a
    // BMM backend only when it was selected, never a fallback from ALGO 3/6.
    if (native_raw_bmm && !native_bmm_after_quant) {
        status_t tiles_status = status_t::success;
        const char *why = nullptr;
        bool ran = false;
        bool raw_execution = false;
        {
            const thread_guard tg(num_threads, omp_mt);
            ran = bmm::bmm_native_execute(layout, transA, transB, M, N, K,
                    alpha, src, lda, weight, ldb, bias, beta, dst, ldc,
                    exec_batch_params, num_threads, exec_params, nullptr, 0,
                    tiles_status, why, raw_execution);
        }
        if (ran) {
            if (tiles_status != status_t::success) {
                log_native_bmm_failure(
                        "native BMM did not serve the call", why);
                return tiles_status;
            }
            if (is_profile) { profiler.tbp_stop(); }
            log_native_batched(M, N, K, alpha, beta, lda, ldb, ldc, transA,
                    transB, bias, weight, is_weights_const, batch_params,
                    params, "0", raw_execution,
                    is_profile ? &profiler : nullptr);
            return tiles_status;
        }
        log_error("matmul_direct: native BMM did not serve the call (",
                why != nullptr ? why : "unimplemented",
                "); ALGO 3/6 takes no fallback route");
        return tiles_status == status_t::success ? status_t::unimplemented
                                                 : tiles_status;
    }
    if (call.native_only_act) {
        log_error(
                "matmul_direct: gelu_tanh_and_mul runs only on the native "
                "BRGEMM (native_brgemm_blocked or native_brgemm)");
        return status_t::unimplemented;
    }
    // A delayed dynamic native BMM keeps infinite clip bounds for the native
    // epilogue.  Calls that can continue to another route take that route's
    // finite representation now.
    if (!native_bmm_after_quant) bound_infinite_clips(exec_params);

    if (exec_params.packing.pack_format_b == 1) {
        const status_t unpacked = unpack_ggml();
        if (unpacked != status_t::success) return unpacked;
    }
    if ((defer_ggml_hold || hold_unpacked) && ggml_unpacked) {
        const status_t held = native::native_hold_handed_back_weight(
                handed_back_weight, layout, exec_weight, K, N, ldb, transB,
                exec_params, &exec_batch_params);
        if (held != status_t::success) return held;
        exec_params.weight_cache_type
                = std::min<int32_t>(exec_params.weight_cache_type, 1);
    }

    // AOCL records a reorder refusal against the buffer it was asked to
    // reorder. After unpack that is exec_weight, not the caller's packed
    // pointer. Snapshot here so a miss on the materialized buffer fails this
    // call instead of returning success or falling through to scalar.
    const uint64_t scalar_mutated_conflicts_before
            = aocl_mutated_source_conflict_count(exec_weight);
    auto scalar_mutation_conflict = [&]() {
        return aocl_mutated_source_conflict_count(exec_weight)
                != scalar_mutated_conflicts_before;
    };

    // Wide-N projections and gated activations run as a one-op group.  Wide-N
    // calls use this route to reach the single-expert custom kernel.  Gated
    // activation has no equivalent in the normal matmul_direct continuation,
    // so an active request always enters the grouped path and propagates its
    // status, as does every MXFP4 call, which has no other backend. Routed
    // INT8, W4A8 and MXFP4 calls are quantized by group_matmul_direct's own
    // pre-pass. GGML weights have already been unpacked above.
    if (run_gated_act || mxfp4
            || single_matmul_group_routable(layout, M, N, K, num_threads,
                    batch_count, transA, transB, alpha, beta, bias, ldb,
                    is_weights_const, exec_params)) {
        // The group route runs per-group weight scales, alpha and beta on
        // AOCL-DLP, over the source its pre-pass quantizes, and the post-ops
        // of a gated activation there.
        const data_type_t grp_src_dt = is_dynamic_quant_config(exec_params)
                ? exec_params.dtypes.compute
                : exec_params.dtypes.src;
        if (aocl_dlp_refuses_wei_scale(exec_params, grp_src_dt, M, N, K)
                || aocl_dlp_refuses_alpha_beta(
                        exec_params, grp_src_dt, M, N, alpha, beta, false)
                || (run_gated_act
                        && aocl_dlp_refuses_gated_post_ops(
                                call.aocl_unmapped_post_op))) {
            return status_t::unimplemented;
        }
        matmul_params grp_param = exec_params;
        grp_param.num_threads = num_threads;
        const bool aocl_prepacked = is_aocl_prepacked_weight(exec_params);
        const std::vector<char> grp_layout {layout};
        const std::vector<bool> grp_trans_a {transA};
        const std::vector<bool> grp_trans_b {transB};
        const std::vector<int> grp_m {M};
        const std::vector<int> grp_n {N};
        const std::vector<int> grp_k {K};
        const std::vector<float> grp_alpha {alpha};
        const std::vector<const void *> grp_src {src};
        const std::vector<int> grp_lda {lda};
        // Preserve the caller's weight representation through AUTO. AOCL
        // consumes its blocked buffer directly; only a selected CK path may
        // unreorder it into a CK-local raw lease.
        const std::vector<const void *> grp_weight {exec_weight};
        const std::vector<int> grp_ldb {ldb};
        const std::vector<const void *> grp_bias {bias};
        const std::vector<float> grp_beta {beta};
        const std::vector<void *> grp_dst {dst};
        const std::vector<int> grp_ldc {ldc};
        const std::vector<bool> grp_weights_const {is_weights_const};
        const std::vector<matmul_params> grp_params {grp_param};

        const status_t grp_status = group_matmul_direct_from_matmul(grp_layout,
                grp_trans_a, grp_trans_b, grp_m, grp_n, grp_k, grp_alpha,
                grp_src, grp_lda, grp_weight, grp_ldb, grp_bias, grp_beta,
                grp_dst, grp_ldc, grp_weights_const, grp_params,
                group_gated_act_ptr);
        if (grp_status == status_t::success) {
            if (scalar_mutation_conflict()) {
                if (is_profile) { profiler.tbp_stop(); }
                log_error(
                        "matmul_direct: grouped scalar route refused a reorder "
                        "from an in-place-mutated weight; failing the call");
                return status_t::failure;
            }
            if (is_profile) { profiler.tbp_stop(); }
            apilog_info(
                    "LOWOHA matmul_direct: routed to group_matmul_direct "
                    "(num_ops=1, act=",
                    static_cast<int>(run_gated_act
                                    ? group_gated_act.act
                                    : grp_matmul_gated_act_t::none),
                    "), M=", M, ", K=", K, ", N=", N,
                    ", source=", (aocl_prepacked ? "aocl_prepacked" : "raw"));
            if (is_profile) {
                profilelog_verbose(
                        direct_call_text(M, N, K, alpha, beta, lda, ldb, ldc,
                                transA, transB, bias, is_weights_const,
                                batch_params, params),
                        ", kernel=group_matmul, weight_address=",
                        static_cast<const void *>(weight),
                        ", time=", profiler.tbp_elapsedtime(),
                        profiler.get_res_str());
            }
            return status_t::success;
        }
        if (scalar_mutation_conflict()) {
            if (is_profile) { profiler.tbp_stop(); }
            log_error(
                    "matmul_direct: grouped scalar route hit a mutated-weight "
                    "cache conflict; refusing standard scalar fallback");
            return status_t::failure;
        }
        if (run_gated_act || mxfp4) {
            if (is_profile) { profiler.tbp_stop(); }
            log_error("matmul_direct: group_matmul_direct could not execute ",
                    mxfp4 ? "the MXFP4 call on the custom kernel"
                          : "the requested gated activation");
            return grp_status;
        }
        log_info(
                "group_matmul_direct route declined; continuing on the "
                "standard single-matmul path");
    }

    // Q4_K's offset is applied only by the grouped s4 kernel.  Scalar AOCL
    // would return success and drop that term.
    if (exec_params.packing.ggml_type == 1) {
        if (is_profile) { profiler.tbp_stop(); }
        log_error(
                "matmul_direct: Q4_K requires the grouped s4 kernel; "
                "refusing the scalar path");
        return status_t::failure;
    }

    if (is_foreign_prepacked_weight(exec_params)) {
        log_error(
                "matmul_direct: pre-reordered weight has unsupported backend "
                "provenance; only AOCL-DLP and custom-kernel packed layouts "
                "are accepted");
        return status_t::failure;
    }

    // The current call may be prompt-shaped, under-threaded, or carry an
    // execution-only option that prevents grouped routing while a later call
    // reusing the SAME raw weight is decode-eligible. Do not let this scalar
    // AOCL fallback consume WC=2 and destroy the raw bytes that future CK
    // packing needs. The candidate predicate intentionally ignores those
    // per-call fields and only identifies a CK-compatible weight family.
    if (custom_kernel_cross_phase_weight_candidate(exec_params)) {
        exec_params.weight_cache_type
                = std::min<int32_t>(exec_params.weight_cache_type, 1);
        apilog_verbose(
                "[MATMUL.CK CROSS_PHASE] scalar fallback capped at WC=1 "
                "to preserve raw weight for a future grouped CK call");
    }

    // A custom-kernel image -- a CK-VNNI caller-prepacked weight, or one a
    // grouped call packed in place -- has no scalar consumer. The grouped
    // route above is the only legal hand-off; if it did not engage, fail
    // closed before kernel_select reads the image as the weight.
    if (is_custom_kernel_prepacked_weight(exec_params)
            || custom_kernel::weight_packed_in_place(weight)) {
        log_error(
                "matmul_direct: CK-packed weight requires the grouped "
                "custom-kernel route; no scalar fallback can consume it");
        return status_t::failure;
    }

    // Reorder quant mutates exec_params / exec_batch_params and may redirect
    // exec_src to an internal contiguous buffer (quant_buffers).
    const void *exec_src = src;
    int reordered_lda = lda;
    reorder_quant_buffers_t quant_buffers;
    const bool scalar_dynamic_w4a8 = exec_params.packing.pack_format_b == 0
            && exec_params.dynamic_quant && is_w4a8_config(exec_params);
    if (reorder_quantization_wrapper(exec_src, lda, reordered_lda,
                src_type_size, exec_params, exec_batch_params, transA, M, K,
                num_threads, quant_buffers)
            != status_t::success) {
        return status_t::failure;
    }
    // The scalar reorder has materialized the dynamic BF16/F32 source as S8.
    // From this point onward it is the same representation as
    // caller-prequantized W4A8 and must not retain the entry-state dynamic flag.
    const bool w4a8_source_reordered = scalar_dynamic_w4a8 && exec_src != src
            && exec_params.dtypes.src == data_type_t::s8;
    if (w4a8_source_reordered) { exec_params.dynamic_quant = false; }

    // The tiles of a batched call that quantized its source: the batch is
    // quantized once, as for any kernel, and each tile is a call of the
    // native BRGEMM on its quantized rows, with the scales and zero points
    // the quantization made.
    if (native_bmm_after_quant) {
        if (exec_src == src) {
            log_error(
                    "matmul_direct: native dynamic BMM source was not "
                    "quantized; ALGO 3/6 takes no fallback route");
            return status_t::unimplemented;
        }
        matmul_params tile_params = exec_params;
        tile_params.dynamic_quant = false;
        status_t tiles_status = status_t::success;
        if (native_prepacked_bmm) {
            if (batched_on_native_prepacks(layout, transA, transB, M, N, K,
                        alpha, exec_src, reordered_lda, weight, ldb, bias, beta,
                        dst, ldc, is_weights_const, exec_batch_params,
                        batch_params, tile_params, params, num_threads, omp_mt,
                        is_profile ? &profiler : nullptr, tiles_status)) {
                return tiles_status;
            }
            log_error(
                    "matmul_direct: native dynamic BMM did not serve its "
                    "native prepacks; ALGO 3/6 takes no fallback route");
            return tiles_status == status_t::success ? status_t::unimplemented
                                                     : tiles_status;
        }
        const char *why = nullptr;
        bool ran = false;
        bool raw_execution = false;
        {
            const thread_guard tg(num_threads, omp_mt);
            ran = bmm::bmm_native_execute(layout, transA, transB, M, N, K,
                    alpha, exec_src, reordered_lda, weight, ldb, bias, beta,
                    dst, ldc, exec_batch_params, num_threads, tile_params,
                    nullptr, 0, tiles_status, why, raw_execution);
        }
        if (ran) {
            if (tiles_status != status_t::success) {
                log_native_bmm_failure(
                        "native dynamic BMM did not serve the call", why);
                return tiles_status;
            }
            if (is_profile) { profiler.tbp_stop(); }
            log_native_batched(M, N, K, alpha, beta, lda, ldb, ldc, transA,
                    transB, bias, weight, is_weights_const, batch_params,
                    params, "0", raw_execution,
                    is_profile ? &profiler : nullptr);
            return tiles_status;
        }
        log_error("matmul_direct: native dynamic BMM did not serve the call (",
                why != nullptr ? why : "unimplemented",
                "); ALGO 3/6 takes no fallback route");
        return tiles_status == status_t::success ? status_t::unimplemented
                                                 : tiles_status;
    }

    matmul_algo_t kernel = kernel_select(exec_params, exec_batch_params.Batch_A,
            exec_batch_params.Batch_B, batch_count, M, N, K, num_threads, bias,
            is_weights_const, beta);
    if (call.sum_post_op && layout != 'r' && layout != 'R') {
        log_error("matmul_direct: a sum post-op takes a row-major call");
        return status_t::unimplemented;
    }
    if ((kernel == matmul_algo_t::onednn
                || kernel == matmul_algo_t::onednn_blocked)
            && !onednn_takes_sum(exec_params, beta)) {
        log_error(
                "matmul_direct: oneDNN takes a sum zero point only over an "
                "s8 / u8 source, and with a nonzero beta a sum post-op only "
                "first in the chain, without a zero point, with a finite beta "
                "plus scale, and not into an s32 / s8 / u8 dst of an s8 / u8 "
                "source");
        return status_t::unimplemented;
    }
    // The auto tuner runs each call on one of its candidates: with every
    // candidate off AOCL-DLP the call is not AOCL-DLP's, and a call AOCL-DLP
    // refuses runs on the first candidate off AOCL-DLP, or fails without one.
    bool on_aocl_dlp = !runs_off_aocl_dlp(kernel);
    matmul_algo_t off_aocl_dlp = matmul_algo_t::none;
    if (kernel == matmul_algo_t::auto_tuner) {
        const std::vector<matmul_algo_t> &candidates = get_algo_candidates();
        const auto off = std::find_if(
                candidates.begin(), candidates.end(), runs_off_aocl_dlp);
        if (off != candidates.end()) { off_aocl_dlp = *off; }
        on_aocl_dlp = !std::all_of(
                candidates.begin(), candidates.end(), runs_off_aocl_dlp);
    }
    // A call with a post-op the AOCL-DLP chain does not take runs on the
    // reference kernel, which applies it; pooling runs on no kernel.
    if (ZENDNNL_DEPENDS_AOCLDLP && on_aocl_dlp && call.aocl_unmapped_post_op) {
        if (call.pooling_post_op) {
            log_error("matmul_direct: no kernel applies a pooling post-op");
            return status_t::unimplemented;
        }
        const char *declined
                = reference_declines(layout, M, N, exec_params, params);
        if (declined != nullptr) {
            log_error(
                    "matmul_direct: the AOCL-DLP chain does not apply elu, "
                    "square, abs, sqrt, exp, log, hardswish, hardsigmoid, "
                    "binary_sub, binary_div or softmax, and "
                    "the reference kernel does not serve ",
                    declined);
            return status_t::unimplemented;
        }
        log_info(
                "matmul_direct: the AOCL-DLP chain does not apply elu, "
                "square, abs, sqrt, exp, log, hardswish, hardsigmoid, "
                "binary_sub, binary_div or softmax; the call "
                "runs on the reference kernel");
        kernel = matmul_algo_t::reference;
        on_aocl_dlp = false;
    }
    const bool report = off_aocl_dlp == matmul_algo_t::none;
    if (on_aocl_dlp
            && (aocl_dlp_refuses_wei_scale(
                        exec_params, exec_params.dtypes.src, M, N, K, report)
                    || aocl_dlp_refuses_wei_scale_type(
                            exec_params, exec_params.dtypes.src, M, N, report)
                    || aocl_dlp_refuses_alpha_beta(exec_params,
                            exec_params.dtypes.src, M, N, alpha, beta, true,
                            report))) {
        if (report) { return status_t::unimplemented; }
        log_info(
                "matmul_direct: the auto tuner runs a call AOCL-DLP does not "
                "serve on ",
                kernel_to_string(off_aocl_dlp));
        kernel = off_aocl_dlp;
    }
    matmul_algo_t api_log_kernel = kernel;
    static unsigned int auto_version = get_auto_tuner_ver();

    // TODO: Add memory unreordering logic
    // Unreorder if oneDNN is used
    // Implement the necessary logic for memory reordering here
    // if (params.mem_format_b) {}
    if (kernel == matmul_algo_t::reference && exec_params.mem_format_b == 'r') {
        log_error(
                "Reference kernel does not support AOCL-reordered weights "
                "(mem_format_b='r')");
        return status_t::unimplemented;
    }

    // Dispatch to reference, BMM, or single matmul based on kernel / batch_count
    thread_guard tg(num_threads, omp_mt);
    const int exec_lda = (exec_params.dynamic_quant || w4a8_source_reordered)
            ? reordered_lda
            : lda;

    sum_addend_t sum_addend;
    if (call.sum_post_op
            && (kernel == matmul_algo_t::aocl_dlp
                    || kernel == matmul_algo_t::aocl_dlp_blocked)) {
        const status_t lowered = lower_sum_to_binary_add(exec_params, dst, M, N,
                ldc, batch_count, exec_batch_params, sum_addend);
        if (lowered != status_t::success) {
            if (is_profile) { profiler.tbp_stop(); }
            return lowered;
        }
    }

    if (kernel == matmul_algo_t::reference) {
        const status_t ref_status = reference_matmul_execute(layout, transA,
                transB, M, N, K, alpha, exec_src, exec_lda, exec_weight, ldb,
                bias, beta, dst, ldc, is_weights_const, exec_batch_params,
                exec_params);
        if (ref_status != status_t::success) {
            if (is_profile) { profiler.tbp_stop(); }
            return ref_status;
        }
    } else if (batch_count > 1) {
        // Batch Matrix Multiplication (BMM)
        bmm::bmm_execute(layout, transA, transB, M, N, K, alpha, exec_src,
                exec_lda, exec_weight, ldb, bias, beta, dst, ldc,
                is_weights_const, exec_batch_params, src_type_size,
                weight_type_size, out_type_size, num_threads, kernel,
                exec_params);
    } else {
        // Single Matrix Multiplication (Matmul)
        matmul_execute(layout, transA, transB, M, N, K, alpha, exec_src,
                exec_lda, exec_weight, ldb, bias, beta, dst, ldc,
                is_weights_const, src_type_size, out_type_size, num_threads,
                kernel, exec_params, exec_batch_params, auto_version);
    }

    if (scalar_mutation_conflict()) {
        if (is_profile) { profiler.tbp_stop(); }
        log_error(
                "matmul_direct: scalar AOCL reorder was refused because the "
                "weight was already mutated under a different cache key");
        return status_t::failure;
    }

    if (is_profile) { profiler.tbp_stop(); }

    if (apilog_info_enabled() || is_profile) {
        const std::string text
                = direct_call_text(M, N, K, alpha, beta, lda, ldb, ldc, transA,
                        transB, bias, is_weights_const, batch_params, params);
        if (api_log_kernel == matmul_algo_t::auto_tuner) {
            apilog_info(text, ", kernel=", kernel_to_string(api_log_kernel),
                    ", auto_tuner version=", auto_version);
        } else {
            apilog_info(text, ", kernel=", kernel_to_string(api_log_kernel));
        }
        if (is_profile) {
            profilelog_verbose(text, ", kernel=", kernel_to_string(kernel),
                    ", weight_address=", static_cast<const void *>(weight),
                    ", time=", profiler.tbp_elapsedtime(),
                    profiler.get_res_str());
        }
    }

    return status_t::success;
}

namespace {

void clear_native_weight_caches_only() {
    // N-tile flat parallel's packs read native images in place and GGML
    // unpacks, which the clears below forget and free.
    ntile_flat_parallel::flush();
    zendnnl::lowoha::matmul::clear_native_aocl_weight_cache();
    zendnnl::lowoha::matmul::native::clear_all_weight_caches();
}

void clear_grp_weight_caches_only() {
    clear_aocl_ck_weight_cache();
    custom_kernel::clear_custom_kernel_pack_cache_bf16();
    custom_kernel::clear_custom_kernel_pack_cache_int8();
    custom_kernel::clear_custom_kernel_pack_cache_f16();
    custom_kernel::clear_custom_kernel_pack_cache_w4();
    group_matmul_prepack::clear_fingerprint_cache_for_test();
    clear_weight_scale_f32_cache();
    ntile_flat_parallel::flush();
}

void clear_ggml_weight_dependencies_only() {
    clear_native_weight_caches_only();
    clear_grp_weight_caches_only();
    zendnnl::lowoha::matmul::clear_aocl_matmul_weight_caches();
}

} // namespace

ZENDNNL_API void clear_matmul_aocl_weight_caches() {
#if ZENDNNL_DEPENDS_AOCLDLP
    clear_grp_weight_caches_only();
    zendnnl::lowoha::matmul::clear_aocl_matmul_weight_caches();
    clear_ggml_weight_unpack_cache();
#endif
}

ZENDNNL_API void clear_matmul_aocl_postop_metadata_cache() {
#if ZENDNNL_DEPENDS_AOCLDLP
    zendnnl::lowoha::matmul::clear_aocl_postop_metadata_cache();
#endif
}

ZENDNNL_API void clear_matmul_native_weight_caches() {
    clear_native_weight_caches_only();
    clear_ggml_weight_unpack_cache();
}

ZENDNNL_API void clear_matmul_onednn_weight_caches() {
#if ZENDNNL_DEPENDS_ONEDNN
    zendnnl::lowoha::matmul::clear_onednn_matmul_weight_cache();
#endif
}

ZENDNNL_API void clear_grp_matmul_weight_caches() {
    clear_grp_weight_caches_only();
}

ZENDNNL_API void clear_matmul_weight_caches() {
    clear_ggml_weight_dependencies_only();
    clear_matmul_aocl_postop_metadata_cache();
    clear_matmul_onednn_weight_caches();
    clear_ggml_weight_unpack_cache();
}

} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
