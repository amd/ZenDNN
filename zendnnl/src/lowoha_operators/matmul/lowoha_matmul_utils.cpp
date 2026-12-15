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

#include "lowoha_matmul_utils.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <string>
#include "common/zendnnl_global.hpp"
#include "lowoha_operators/matmul/group_matmul/custom_kernel/dispatch.hpp"
#include "lowoha_operators/matmul/group_matmul/custom_kernel/pack.hpp"
#include "lowoha_operators/matmul/lowoha_common.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_pack.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/ggml/native_ggml_formats.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/native_weight_routes.hpp"
#include "lowoha_operators/matmul/matmul_native/native_matmul.hpp"
#include "lowoha_operators/reorder/lowoha_reorder.hpp"
#include "lowoha_operators/reorder/prepack/lowoha_prepack.hpp"
#if ZENDNNL_DEPENDS_AOCLDLP
#include "aocl_dlp.h"
#endif

namespace zendnnl {
namespace lowoha {
namespace matmul {

namespace {
thread_local bool tls_grp_auto_track_inplace_mutation = false;
} // namespace

bool is_grp_auto_mutation_tracking_active() {
    return tls_grp_auto_track_inplace_mutation;
}

void set_grp_auto_mutation_tracking(bool enable) {
    tls_grp_auto_track_inplace_mutation = enable;
}

rewritten_weights_t &rewritten_weights() {
    static auto *registry = new rewritten_weights_t;
    return *registry;
}

// Global mutex for thread-safe lowoha operations (cache, auto-tuner map, etc.)
std::mutex &get_lowoha_mutex() {
    static std::mutex lowoha_mutex;
    return lowoha_mutex;
}

packed_format prepacked_weight_format(const matmul_params &params) noexcept {
    const auto configured_algo = static_cast<matmul_algo_t>(
            matmul_config_t::instance().get_algo());
    return native::resolve_runtime_packed_format(params.reorder_format,
            params.dtypes.wei, prepacked_effective_src_dtype(params),
            configured_algo);
}

size_t prepacked_weight_required_bytes(
        const matmul_params &params, int K, int N, int ldb, bool transB) {
    if (!is_prepacked_weight(params) || !params.reorder_format.valid() || K <= 0
            || N <= 0 || ldb <= 0)
        return 0;
    const packed_format format = prepacked_weight_format(params);
    if (format == packed_format::native_brgemm) {
        const data_type_t storage_dt
                = native::native_storage_weight_dtype(params.dtypes.wei);
        if (!native::native_layout_fits(
                    storage_dt, K, N, native::kNativeLayoutPackNr))
            return 0;
        return native::native_packed_bytes(
                storage_dt, K, N, native::kNativeLayoutPackNr);
    }
    if (is_moe_custom_kernel_format(format)) {
        const int pack_nr = custom_kernel::plan_pack_nr(K, N);
        if ((pack_nr != custom_kernel::kNRMin
                    && pack_nr != custom_kernel::kNRMax)
                || N % pack_nr != 0)
            return 0;
        if (params.dtypes.wei == data_type_t::bf16)
            return custom_kernel::packed_weight_size_bf16(K, N, pack_nr);
        if (params.dtypes.wei == data_type_t::f16)
            return custom_kernel::packed_weight_size_f16(K, N, pack_nr);
        if (params.dtypes.wei == data_type_t::s8)
            return custom_kernel::packed_weight_size_int8(K, N, pack_nr);
        return 0;
    }
    if (format != packed_format::aocl_dlp) return 0;

    data_type_t effective_src = params.dtypes.src;
    if (params.dynamic_quant
            && (effective_src == data_type_t::bf16
                    || effective_src == data_type_t::f32)
            && (params.dtypes.compute == data_type_t::s8
                    || params.dtypes.compute == data_type_t::u8)) {
        effective_src = params.dtypes.compute;
    }
    reorder::reorder_params_t rp;
    rp.is_prepack = true;
    rp.num_threads = params.num_threads;
    rp.prepack.format_tag.format = packed_format::aocl_dlp;
    rp.prepack.wei_dtype = params.dtypes.wei;
    rp.prepack.src_dtype = effective_src;
    rp.prepack.K = K;
    rp.prepack.N = N;
    rp.prepack.ldb = ldb;
    rp.prepack.transposed = transB;
    const std::vector<int64_t> &scale_dims = params.quant_params.wei_scale.dims;
    const bool symmetric_pack_family
            = (params.dtypes.wei == data_type_t::s8
                      && (effective_src == data_type_t::bf16
                              || effective_src == data_type_t::s8))
            || (params.dtypes.wei == data_type_t::s4
                    && effective_src == data_type_t::s8);
    if (symmetric_pack_family && scale_dims.size() == 2 && scale_dims[0] > 0
            && scale_dims[1] == N && K % scale_dims[0] == 0) {
        rp.prepack.sym_group_size = static_cast<int>(K / scale_dims[0]);
    }
    return reorder::weight_prepack_size(rp);
}

size_t get_postop_batch_stride(const matmul_post_op &po) {
    if (po.dims.size() < 3 || po.dims[0] <= 1) {
        return 0; // Not a 3D tensor or batch dimension is 1 (broadcast)
    }
    // Assuming dims layout is [Batch, M, N] with row-major storage
    size_t element_size = zendnnl::common::size_of(po.dtype);
    return po.dims[1] * po.dims[2] * element_size;
}

void apply_bmm_postop_offsets(
        matmul_params &params, int batch_idx, int m_start, int N) {
    for (auto &po : params.postop_) {
        if (zendnnl::common::is_binary_post_op(po.po_type)
                && po.buff != nullptr) {

            size_t element_size = zendnnl::common::size_of(po.dtype);
            size_t total_offset = 0;

            // Add batch offset for 3D post-ops
            if (is_3d_postop(po)) {
                total_offset += batch_idx * get_postop_batch_stride(po);
            }

            // Add row offset for partitioned execution
            total_offset += static_cast<size_t>(m_start) * N * element_size;

            po.buff = static_cast<uint8_t *>(po.buff) + total_offset;
        }
    }
}

namespace {

// Why a W4A8 weight scale is not accepted, or nullptr. f16 only on native.
const char *w4a8_wei_scale_error(
        const matmul_quantization_params_t::matmul_quant_t &wei_scale, int N,
        int K, bool native) {
    if (!wei_scale.buff) { return "W4A8 requires quant_params.wei_scale.buff"; }
    if (wei_scale.dt != data_type_t::f32 && wei_scale.dt != data_type_t::bf16
            && !(native && wei_scale.dt == data_type_t::f16)) {
        return native ? "W4A8 weight scale supports only f32, bf16 or f16 data "
                        "type"
                      : "W4A8 weight scale supports only f32 or bf16 data type";
    }
    if (wei_scale.dims.size() != 2) {
        return "W4A8 requires weight scale dims {G,N}";
    }
    if (wei_scale.dims[0] <= 0 || wei_scale.dims[1] != N) {
        return "W4A8 requires weight scale dims {G,N} with G > 0 and N "
               "matching the matmul N";
    }
    if (!quant_groups_divide(K, wei_scale.dims[0])) {
        return "W4A8 requires K divisible by the weight group count";
    }
    if (!quant_groups_are_whole_quads(K, wei_scale.dims[0])) {
        return "W4A8 requires K/G to be a multiple of 4";
    }
    return nullptr;
}

} // namespace

status_t validate_w4a8_inputs(
        const matmul_params &params, int M, int N, int K, bool native) {
    // GGML packed weights (pack_format_b == 1) are exempt from the native W4A8
    // contract: a GGML Q4_0 weight arrives as s4 with a pre-quantized s8 source
    // and carries its scales inside the packed blob, so the checks below (which
    // require an explicit {G,N} wei_scale) do not apply.  Such a weight is
    // validated by validate_ggml_packed_inputs and unpacked to raw s8 (Q8_0)
    // or compact signed s4 (Q4) before the sym-quant reorder.
    if (params.packing.pack_format_b == 1) { return status_t::success; }

    if (params.dtypes.wei == data_type_t::s4
            && params.dtypes.src == data_type_t::u8
            && (params.quant_params.src_scale.buff || params.dynamic_quant)) {
        log_error(
                "S4 weights do not support u8 source; W4A8 accepts bf16/f32 "
                "src with dynamic_quant=true or pre-quantized s8 src with "
                "dynamic_quant=false");
        return status_t::failure;
    }

    const bool w4a8_dynamic_entry = params.dynamic_quant
            && params.dtypes.wei == data_type_t::s4
            && (params.dtypes.src == data_type_t::bf16
                    || params.dtypes.src == data_type_t::f32);

    const bool w4a8_static_entry = !params.dynamic_quant
            && params.dtypes.wei == data_type_t::s4
            && params.dtypes.src == data_type_t::s8;

    if (params.dtypes.wei == data_type_t::s4
            && params.dtypes.src == data_type_t::s8 && params.dynamic_quant) {
        log_error(
                "W4A8 with pre-quantized s8 source requires "
                "dynamic_quant=false");
        return status_t::failure;
    }

    if (!w4a8_dynamic_entry && !w4a8_static_entry) { return status_t::success; }

    if (params.dtypes.compute != data_type_t::s8) {
        log_error("W4A8 requires s8 compute dtype");
        return status_t::failure;
    }

    if (params.dtypes.dst != data_type_t::bf16
            && params.dtypes.dst != data_type_t::f32) {
        log_error("W4A8 requires bf16 or f32 output");
        return status_t::failure;
    }

    if (params.quant_params.src_zp.buff
            || (params.quant_params.wei_zp.buff && !is_q4k_offset(params))) {
        log_error("W4A8 supports symmetric quantization only");
        return status_t::failure;
    }

    const auto &wei_scale = params.quant_params.wei_scale;
    if (const char *why = w4a8_wei_scale_error(wei_scale, N, K, native)) {
        log_error(why, " (N=", N, ", K=", K, ")");
        return status_t::failure;
    }
    const int64_t G = wei_scale.dims[0];

    const auto &src_scale = params.quant_params.src_scale;
    if (w4a8_static_entry && !src_scale.buff) {
        log_error("W4A8 static path requires quant_params.src_scale.buff");
        return status_t::failure;
    }
    if (src_scale.dt != data_type_t::f32 && src_scale.dt != data_type_t::bf16
            && !(native && src_scale.dt == data_type_t::f16)) {
        log_error(native ? "W4A8 source scale supports only f32, bf16 or f16 "
                           "data type"
                         : "W4A8 source scale supports only f32 or bf16 data "
                           "type");
        return status_t::failure;
    }
    if (src_scale.dims.size() != 2) {
        log_error("W4A8 requires source scale dims {M,1} or {M,G}");
        return status_t::failure;
    }

    // Reject per-tensor {1,1} src scale except M==1; sym-quant needs per-row scales.
    const int64_t src_rows = src_scale.dims[0];
    const int64_t src_cols = src_scale.dims[1];
    const bool is_per_token_src = quant_param_is_per_token(src_scale, M);
    const bool is_per_group_src = quant_param_is_per_group_src(src_scale, M, G);
    if (!is_per_token_src && !is_per_group_src) {
        log_error(
                "W4A8 requires per-token {M,1} or per-group {M,G} source "
                "scale dims; per-tensor scales are not supported (rows=",
                src_rows, ", cols=", src_cols, ", M=", M, ", G=", G, ")");
        return status_t::failure;
    }

    return status_t::success;
}

status_t validate_mxfp4_inputs(const matmul_params &params, int M, int N, int K,
        int Batch_A, int Batch_B, bool is_weights_const) {
    const auto &qp = params.quant_params;
    const custom_kernel::W4FormatEntry *fmt = custom_kernel::w4_format_entry(
            data_type_t::f4_e2m1, qp.wei_scale.dt);
    const char *label = custom_kernel::w4_e2m1_label(qp.wei_scale.dt);
    const bool dynamic_entry = params.dynamic_quant
            && (params.dtypes.src == data_type_t::bf16
                    || params.dtypes.src == data_type_t::f32);
    const bool static_entry
            = !params.dynamic_quant && params.dtypes.src == data_type_t::s8;
    if (!dynamic_entry && !static_entry) {
        log_error(label,
                " accepts bf16 or f32 src with dynamic_quant=true or "
                "pre-quantized s8 src with dynamic_quant=false (got src=",
                dtype_info(params.dtypes.src),
                ", dynamic_quant=", params.dynamic_quant, ")");
        return status_t::failure;
    }
    if (params.dtypes.compute != data_type_t::s8) {
        log_error(label, " requires s8 compute dtype");
        return status_t::failure;
    }
    if (params.dtypes.dst != data_type_t::bf16
            && params.dtypes.dst != data_type_t::f32) {
        log_error(label, " requires bf16 or f32 output");
        return status_t::failure;
    }
    if (!mxfp4_bias_dtype_supported(params.dtypes.bias)) {
        log_error(label, " takes a none, f32, bf16 or f16 bias (got ",
                dtype_info(params.dtypes.bias), ")");
        return status_t::failure;
    }
    if (qp.wei_zp.buff || qp.src_zp.buff || qp.dst_scale.buff
            || qp.dst_zp.buff) {
        log_error(label,
                " is symmetric with a bf16 or f32 output: no zero points "
                "and no destination quantization");
        return status_t::failure;
    }

    const uint8_t *scales = nullptr;
    int scale_ld = 0;
    if (fmt == nullptr
            || !w4_block_scale_view(params, K, N, scales, scale_ld)) {
        log_error(
                "f4_e2m1 weights need f8_e8m0 scales {K/32, N} (MXFP4) or "
                "f8_e4m3 scales {K/16, N} (NVFP4), with K a multiple of the "
                "block (got ",
                qp.wei_scale.buff ? dtype_info(qp.wei_scale.dt) : "none",
                ", K=", K, ", N=", N, ")");
        return status_t::failure;
    }
    if (fmt->global_scale && !is_wei_global_scale_finite(qp.wei_global_scale)) {
        log_error(label,
                " requires one finite f32 wei_global_scale (dims {} or {1}) "
                "per weight");
        return status_t::failure;
    }

    const auto &src_scale = qp.src_scale;
    if (static_entry && !src_scale.buff) {
        log_error(label, " with an s8 source requires quant_params.src_scale");
        return status_t::failure;
    }
    const int64_t blocks = K / fmt->scale_block;
    if (!quant_scale_dtype_supported(src_scale.dt)
            || !(quant_param_is_per_token(src_scale, M)
                    || quant_param_is_per_group_src(src_scale, M, blocks))) {
        log_error(label,
                " requires an f32 or bf16 source scale per token {M,1} or "
                "per block {M,K/",
                fmt->scale_block, "} (M=", M, ", blocks=", blocks, ")");
        return status_t::failure;
    }

    if (!params.postop_.empty()) {
        log_error(label, " does not support post-ops");
        return status_t::failure;
    }
    if (params.packing.pack_format_b != 0 || params.mem_format_b != 'n') {
        log_error(label,
                " weights must be raw f4_e2m1 codes: no caller "
                "reorder (mem_format_b='n') and no GGML packing");
        return status_t::failure;
    }
    if (Batch_A != 1 || Batch_B != 1) {
        log_error(label, " does not support batched matmul (Batch_A=", Batch_A,
                ", Batch_B=", Batch_B, ")");
        return status_t::failure;
    }
    if (!is_weights_const) {
        log_error(label, " requires constant weights (is_weights_const=true)");
        return status_t::failure;
    }
    return status_t::success;
}

bool native_rules_apply(
        const matmul_params &params, const int Batch_A, const int Batch_B) {
    const int batch_count = std::max(Batch_A, Batch_B);
    if (native::native_brgemm_requested(params, batch_count)) return true;
    if (batch_count <= 1) return false;
    if (is_native_prepacked_weight(params))
        return native::native_bmm_prepacks_selected();
    // The tiles pack raw bf16, f32, f16 and s8 weights (bmm_native_execute).
    const data_type_t wei = params.dtypes.wei;
    return native::native_bmm_selected(params) && params.mem_format_b == 'n'
            && params.packing.pack_format_b == 0
            && (wei == data_type_t::bf16 || wei == data_type_t::f32
                    || wei == data_type_t::f16 || wei == data_type_t::s8);
}

status_t validate_matmul_direct_inputs(const void *src, const void *weight,
        const void *dst, const int M, const int N, const int K,
        const int Batch_A, const int Batch_B, const matmul_params &params,
        const bool is_weights_const) {
    return validate_matmul_direct_inputs(src, weight, dst, M, N, K, Batch_A,
            Batch_B, params, is_weights_const,
            native_rules_apply(params, Batch_A, Batch_B));
}

status_t validate_matmul_direct_inputs(const void *src, const void *weight,
        const void *dst, const int M, const int N, const int K,
        const int Batch_A, const int Batch_B, const matmul_params &params,
        const bool is_weights_const, const bool native) {
    // Check for null pointers
    if (!src || !weight || !dst) {
        log_error("Null pointer input to matmul_direct: src=",
                static_cast<const void *>(src),
                ", weight=", static_cast<const void *>(weight),
                ", dst=", static_cast<const void *>(dst));
        return status_t::failure;
    }

    // Validate matrix dimensions and batch sizes
    if (M <= 0 || N <= 0 || K <= 0) {
        log_error("Invalid matrix dimensions: M=", M, ", N=", N, ", K=", K);
        return status_t::failure;
    }

    if (Batch_A <= 0 || Batch_B <= 0) {
        log_error("Invalid batch sizes: Batch_A=", Batch_A,
                ", Batch_B=", Batch_B);
        return status_t::failure;
    }

    // MXFP4 is a closed contract, checked whole; the rules below are written
    // for other weight types and would half-apply to it.
    if (params.dtypes.wei == data_type_t::f4_e2m1) {
        return validate_mxfp4_inputs(
                params, M, N, K, Batch_A, Batch_B, is_weights_const);
    }

    const bool is_w4a8 = is_w4a8_config(params);

    // INT8 quantization: s8 weights.  GGML packed weights (pack_format_b == 1)
    // are also an int8 sym-quant path — Q8_0 arrives as s8, while Q4_0 remains
    // compact signed s4 — and carry a per-group source scale, so treat them as
    // INT8 here to admit their src/wei quant params through the gates below.
    const bool is_int8 = params.dtypes.wei == data_type_t::s8
            || params.packing.pack_format_b == 1;

    // The native BRGEMM also takes f16 weight and source scales for W4A8.
    if (validate_w4a8_inputs(params, M, N, K, native) != status_t::success) {
        return status_t::failure;
    }

    // WOQ: static bf16 activations + s4/u4 weights (no dynamic_quant).
    const bool is_woq = (params.dtypes.src == data_type_t::bf16)
            && (params.dtypes.wei == data_type_t::s4
                    || params.dtypes.wei == data_type_t::u4)
            && !params.dynamic_quant;

    // WOQ and INT8 require constant weights for weight reordering/caching
    if (is_woq && !is_weights_const) {
        log_error("WOQ requires constant weights (is_weights_const=true)");
        return status_t::failure;
    }
    if (is_woq) {
        const auto validate_woq_shape
                = [&](const matmul_quantization_params_t::matmul_quant_t &q,
                          const char *name) -> int64_t {
            if (q.buff == nullptr) {
                log_error("WOQ requires ", name, ".buff");
                return -1;
            }
            if (quant_param_dims_are_per_tensor(q.dims)
                    || quant_param_is_per_channel(q, N))
                return 1;
            if (quant_param_dims_are_per_group_wei(q.dims, N)) {
                const int64_t groups = q.dims[0];
                if (!quant_groups_divide(K, groups)) {
                    log_error("WOQ ", name, " group count ", groups,
                            " must divide K=", K);
                    return -1;
                }
                const int64_t group_size = K / groups;
                if (group_size != K && (group_size % 2) != 0) {
                    log_error("WOQ ", name, " group size ", group_size,
                            " must be even");
                    return -1;
                }
                return groups;
            }
            log_error("WOQ ", name,
                    " dims must be per-tensor, {N}, {1,N}, or {G>1,N}");
            return -1;
        };

        const auto &scale = params.quant_params.wei_scale;
        if (scale.dt != data_type_t::f32 && scale.dt != data_type_t::bf16) {
            log_error("WOQ weight scale supports only f32 or bf16");
            return status_t::failure;
        }
        const int64_t scale_groups = validate_woq_shape(scale, "weight scale");
        if (scale_groups < 0) return status_t::failure;

        const auto &zp = params.quant_params.wei_zp;
        if (native && params.dtypes.wei == data_type_t::s4
                && zp.buff != nullptr) {
            log_error("WOQ s4 weights do not support a weight zero point");
            return status_t::failure;
        }
        if (params.dtypes.wei == data_type_t::u4) {
            if (zp.buff == nullptr) {
                log_error("Weights quant zero is mandatory for u4 weights");
                return status_t::failure;
            }
            if (zp.dt != data_type_t::bf16 && zp.dt != data_type_t::s8) {
                log_error(
                        "Weights quant zero supports only bf16 or s8 data type "
                        "(mandatory) for u4 weights");
                return status_t::failure;
            }
            const int64_t zp_groups
                    = validate_woq_shape(zp, "weight zero point");
            if (zp_groups < 0) return status_t::failure;
            if (zp_groups > 1 && zp_groups != scale_groups) {
                log_error(
                        "WOQ per-group zero point count must match the "
                        "weight scale group count");
                return status_t::failure;
            }
        }
    }

    // Src/dst quant params: INT8 or W4A8 only.
    if ((params.quant_params.src_scale.buff
                || params.quant_params.dst_scale.buff
                || params.quant_params.src_zp.buff
                || params.quant_params.dst_zp.buff)
            && !is_int8 && !is_w4a8) {
        log_error(
                "Source/destination quantization params are only supported for "
                "INT8 (u8/s8 src + s8 weights) or W4A8 (s8/bf16 src + s4 wei)");
        return status_t::failure;
    }

    // TODO: Expand support for different granularities
    // Helper to validate per-tensor granularity for quant params
    auto validate_per_tensor
            = [](const void *buff, const std::vector<int64_t> &dims,
                      const char *param_name) -> bool {
        if (!buff) { return true; }

        if (!quant_param_dims_are_per_tensor(dims)) {
            log_error(param_name, " supports only per-tensor");
            return false;
        }
        return true;
    };

    const bool native_per_row_zp = native
            && params.quant_params.src_zp.buff != nullptr
            && quant_param_tensor_or_batched_row_values(
                       params.quant_params.src_zp.dims, M)
                    == M
            && (params.dtypes.src == data_type_t::u8
                    || (params.dynamic_quant
                            && params.dtypes.compute == data_type_t::u8));
    if (!is_w4a8 && params.quant_params.src_scale.buff) {
        const int64_t nelems = checked_quant_param_num_elements(
                params.quant_params.src_scale.dims);
        if (nelems < 0) {
            log_error("Source quant scale has invalid or overflowing dims");
            return status_t::failure;
        }
        if (nelems != 1) {
            bool is_supported_src = (params.dtypes.src == data_type_t::s8
                    || params.dtypes.src == data_type_t::bf16
                    || params.dtypes.src == data_type_t::f32
                    || (native && params.dtypes.src == data_type_t::u8));
            const bool is_symmetric = !params.quant_params.src_zp.buff;
            // The native BRGEMM also stores u8 / s8 / s32, which are not GGML
            // packed.
            const bool native_int_dst
                    = native && params.packing.pack_format_b != 1;
            bool is_supported_dst = (params.dtypes.dst == data_type_t::f32
                    || params.dtypes.dst == data_type_t::bf16
                    || (native_int_dst
                            && (params.dtypes.dst == data_type_t::u8
                                    || params.dtypes.dst == data_type_t::s8
                                    || params.dtypes.dst == data_type_t::s32)));
            const int64_t src_groups = quant_count_src_groups(nelems, M, K);
            bool is_per_token = (src_groups == 1);
            bool is_per_group = (src_groups > 1);
            if (!(is_supported_src && (is_symmetric || native_per_row_zp)
                        && is_supported_dst
                        && (is_per_token || is_per_group))) {
                log_error(
                        "Source quant scale: per-token/per-group requires "
                        "s8/bf16/f32 src, "
                        "symmetric quantization, and ",
                        native_int_dst ? "f32/bf16/u8/s8/s32" : "f32/bf16",
                        " output");
                return status_t::failure;
            }
            const int64_t wei_scale_nelems = params.quant_params.wei_scale.buff
                    ? checked_quant_param_num_elements(
                              params.quant_params.wei_scale.dims)
                    : 0;
            if (wei_scale_nelems < 0) {
                log_error("Weight quant scale has invalid or overflowing dims");
                return status_t::failure;
            }
            // GGML-packed weights (pack_format_b == 1) carry per-group fp16
            // scales interleaved inside the packed buffer; the matching
            // params.quant_params.wei_scale.{buff,dt,dims} is populated later
            // by unpack_ggml_weights_and_cache, after this validator runs. The
            // dim cross-check below only applies when the caller is responsible
            // for supplying a separate weight scale buffer.
            const bool wei_scale_supplied_externally
                    = (params.packing.pack_format_b != 1);
            if (wei_scale_supplied_externally && is_per_token) {
                // Pairing (matches group-matmul):
                //   per-token src + per-channel wei {N}  -> accepted
                //   per-token src + per-group wei {G,N}  -> accepted
                //     (src scale is N-independent; B-side group size is
                //     taken from wei {G,N} by sym_quant_group_size)
                const bool has_per_channel_wei = quant_count_is_per_axis(
                        static_cast<size_t>(wei_scale_nelems), N);
                const bool has_per_group_wei
                        = has_per_group_wei_scale(params.quant_params, N);
                if (!has_per_channel_wei && !has_per_group_wei) {
                    log_error(
                            "Per-token source scale requires per-channel "
                            "{N} or per-group {G,N} weight scale "
                            "(got ",
                            wei_scale_nelems, " elements, N=", N, ")");
                    return status_t::failure;
                }
            }
            if (wei_scale_supplied_externally && is_per_group) {
                int64_t expected_wei_nelems
                        = src_groups * static_cast<int64_t>(N);
                if (wei_scale_nelems != expected_wei_nelems) {
                    log_error(
                            "Per-group source scale requires per-group weight "
                            "scale "
                            "(expected ",
                            expected_wei_nelems, " elements, got ",
                            wei_scale_nelems, ")");
                    return status_t::failure;
                }
            }
        }
    }
    const bool valid_src_zp = params.quant_params.src_zp.buff == nullptr
            || quant_param_dims_are_per_tensor(params.quant_params.src_zp.dims)
            || native_per_row_zp;
    if (!valid_src_zp)
        log_error(
                "Source quant zero supports only per-tensor, or native "
                "per-row {M,1}/{1,M,1}");
    if (!valid_src_zp
            || !validate_per_tensor(params.quant_params.dst_scale.buff,
                    params.quant_params.dst_scale.dims,
                    "Destination quant scale")
            || !validate_per_tensor(params.quant_params.dst_zp.buff,
                    params.quant_params.dst_zp.dims,
                    "Destination quant zero")) {
        return status_t::failure;
    }

    // Only u8-source static-quant prepacks carry the appended column sums.
    // Reject asymmetric s8-source prepacks because blocked weights cannot be
    // reduced as a plain matrix to recover the missing compensation.
    if (is_int8 && is_aocl_prepacked_weight(params)
            && params.dtypes.src == data_type_t::s8
            && params.quant_params.src_zp.buff) {
        const int32_t src_zp = zendnnl::memory::read_and_cast<int32_t>(
                params.quant_params.src_zp.buff, params.quant_params.src_zp.dt);
        if (src_zp != 0) {
            log_error(
                    "Prepacked s8 weights with an s8 source and non-zero "
                    "source zero-point are unsupported; use a u8 source, "
                    "symmetric s8 source, or non-prepacked weights.");
            return status_t::unimplemented;
        }
    }

    // Weight quant params: WOQ, INT8, or W4A8.
    if ((params.quant_params.wei_scale.buff || params.quant_params.wei_zp.buff)
            && !is_woq && !is_int8 && !is_w4a8) {
        log_error(
                "Weight quantization params are only supported for WOQ (BF16 "
                "src + S4 weights), INT8, or W4A8 (s8/bf16 src + s4 wei)");
        return status_t::failure;
    }
    if (params.dtypes.wei == data_type_t::u4) {
        if (!params.quant_params.wei_zp.buff) {
            log_error("Weights quant zero is mandatory for u4 weights");
            return status_t::failure;
        }
        if (params.quant_params.wei_zp.dt != data_type_t::bf16
                && params.quant_params.wei_zp.dt != data_type_t::s8) {
            log_error(
                    "Weights quant zero supports only bf16 or s8 data type "
                    "(mandatory) for u4 weights");
            return status_t::failure;
        }
    }

    // Validate data types
    const bool is_f32_src = (params.dtypes.src == data_type_t::f32);
    const bool is_bf16_src = (params.dtypes.src == data_type_t::bf16);
    const bool is_u8_src = (params.dtypes.src == data_type_t::u8);
    const bool is_s8_src = (params.dtypes.src == data_type_t::s8);
    const bool is_f16_src = (params.dtypes.src == data_type_t::f16);
    const bool is_f32_out = (params.dtypes.dst == data_type_t::f32);
    const bool is_bf16_out = (params.dtypes.dst == data_type_t::bf16);
    const bool is_u8_out = (params.dtypes.dst == data_type_t::u8);
    const bool is_s8_out = (params.dtypes.dst == data_type_t::s8);
    const bool is_s32_out = (params.dtypes.dst == data_type_t::s32);
    const bool is_f16_out = (params.dtypes.dst == data_type_t::f16);

    if ((!is_f32_src && !is_bf16_src && !is_u8_src && !is_s8_src
                && !is_f16_src)) {
        log_error("Unsupported source data type: ",
                dtype_info(params.dtypes.src));
        return status_t::failure;
    }

    if ((!is_f32_out && !is_bf16_out && !is_u8_out && !is_s8_out && !is_s32_out
                && !is_f16_out)) {
        log_error("Unsupported destination data type: ",
                dtype_info(params.dtypes.dst));
        return status_t::failure;
    }
    if (is_f32_src && (is_bf16_out || is_f16_out)) {
        log_error(
                "Unsupported GEMM configuration: F32 source with BF16/F16 "
                "destination");
        return status_t::failure;
    }

    // The native BRGEMM also rounds a bf16 x bf16 call's results to f16.
    if (is_bf16_src && is_f16_out
            && !(native && params.dtypes.wei == data_type_t::bf16
                    && !params.dynamic_quant)) {
        log_error(
                "Unsupported GEMM configuration: BF16 source with F16 "
                "destination");
        return status_t::failure;
    }

    if (is_f16_src && is_bf16_out) {
        log_error(
                "Unsupported GEMM configuration: F16 source with BF16 "
                "destination");
        return status_t::failure;
    }

    // Validate batch broadcasting compatibility
    if (std::max(Batch_A, Batch_B) % std::min(Batch_A, Batch_B) != 0) {
        log_error(
                "Broadcasting is not compatible with given batch sizes: "
                "Batch_A=",
                Batch_A, ", Batch_B=", Batch_B);
        return status_t::failure;
    }

    // Reject mish on AOCL INT8 sym_quant / dynamic-quant / W4A8 paths.
    bool dlp_int8_path_checked = false;
    bool dlp_int8_path = false;
    int sum_count = 0;
    for (size_t i = 0; i < params.postop_.size(); ++i) {
        auto &po = params.postop_[i];
        if (po.po_type == post_op_type_t::clip) {
            // Where the native BRGEMM is selected, for the process or by the
            // call, an infinite bound leaves that side open (oneDNN's clip
            // of a one-sided clamp) and only a NaN names no bound.  Every
            // other call is held to finite bounds, as before.
            const float lower = po.alpha_or_default();
            const int batch_count = std::max(Batch_A, Batch_B);
            const bool open_side
                    = (batch_count == 1
                              && native::native_brgemm_selected(params))
                    || (batch_count > 1 && native::native_bmm_selected(params));
            const bool no_bound = open_side
                    ? std::isnan(lower) || std::isnan(po.beta)
                    : !std::isfinite(lower) || !std::isfinite(po.beta);
            if (no_bound) {
                log_error("Clip post-op[", i,
                        "]: alpha (lower) and beta (upper) ",
                        open_side ? "must not be NaN" : "must be finite",
                        ", got alpha=", lower, ", beta=", po.beta);
                return status_t::failure;
            }
        } else if (po.po_type == post_op_type_t::hardswish
                || po.po_type == post_op_type_t::hardsigmoid) {
            const float a = po.alpha_or_default();
            const float b = po.beta_or_default();
            if (!std::isfinite(a) || !std::isfinite(b)) {
                log_error(po.po_type == post_op_type_t::hardswish
                                ? "Hardswish"
                                : "Hardsigmoid",
                        " post-op[", i,
                        "]: alpha and beta must be finite, got alpha=", a,
                        ", beta=", b);
                return status_t::failure;
            }
        }
        // The AOCL-DLP classic sym_quant kernel rejects mish and silently
        // drops it, producing wrong results.  Reject upfront so callers see
        // a clear failure instead of a corrupted output.  Dynamic
        // quantization (`params.dynamic_quant`) converts the source to s8/u8
        // and lands on the same kernel, so it falls in the same bucket.  So do
        // GGML packed weights: a Q4_0 weight is still s4 here, so
        // is_sym_quant_config does not recognise it yet, but the unpack keeps
        // packed s4 and the call runs on the s8×s4 sym_quant kernel.  The
        // blocked native BRGEMM applies mish on the single calls of the GGML
        // formats it serves (native_ggml_dense_native), under its own checks
        // (native): those of a call it hands back are the default route's.
        else if (po.po_type == post_op_type_t::mish) {
            if (!dlp_int8_path_checked) {
                const int batch_count = std::max(Batch_A, Batch_B);
                const bool native_ggml = native && batch_count == 1
                        && native::native_ggml_dense_native(params)
                        && native::native_brgemm_requested_algo(
                                   params, batch_count)
                                == matmul_algo_t::native_brgemm_blocked;
                dlp_int8_path = !((native && params.packing.pack_format_b != 1)
                                        || native_ggml)
                        && (is_sym_quant_config(params)
                                || is_dynamic_quant_config(params) || is_w4a8
                                || params.packing.pack_format_b == 1);
                dlp_int8_path_checked = true;
            }
            if (dlp_int8_path) {
                log_error("Post-op[", i,
                        "]: mish is not supported on AOCL INT8 "
                        "sym_quant / dynamic_quant / W4A8 / GGML packed paths");
                return status_t::failure;
            }
        } else if (native && is_woq && po.po_type == post_op_type_t::binary_mul
                && po.dtype == data_type_t::bf16) {
            // AOCL maps a row-broadcast {1, N} binary_mul to SCALE and
            // currently misreads a BF16 scale-factor buffer. Reject it while
            // validating a selected-native call before fallback; ordinary
            // AOCL validation remains unchanged.
            const bool is_row_bcast
                    = (po.dims.size() == 2 && po.dims[0] == 1
                              && po.dims[1] == static_cast<int64_t>(N))
                    || (po.dims.size() == 1
                            && po.dims[0] == static_cast<int64_t>(N));
            // At M=1 the operand is a dense 1xN matrix, not a SCALE.
            if (is_row_bcast && M != 1) {
                log_error("Post-op[", i,
                        "]: WOQ AOCL DLP does not support bf16 "
                        "row-broadcast binary_mul {1,N}; use f32 for the "
                        "binary_mul tensor");
                return status_t::failure;
            }
        } else if (po.po_type == post_op_type_t::sum) {
            if (++sum_count > 1) {
                log_error("Post-op[", i,
                        "]: a call takes at most one sum post-op");
                return status_t::failure;
            }
            if (po.buff != nullptr) {
                log_error("Post-op[", i,
                        "]: sum reads dst and takes no buffer (use "
                        "binary_add to add a tensor)");
                return status_t::failure;
            }
            if (po.dtype != data_type_t::none
                    && po.dtype != params.dtypes.dst) {
                log_error("Post-op[", i, "]: sum reads dst as ",
                        dtype_info(params.dtypes.dst), ", not ",
                        dtype_info(po.dtype));
                return status_t::failure;
            }
            const float scale = po.alpha_or_default();
            if (!std::isfinite(scale)) {
                log_error("Post-op[", i,
                        "]: sum scale (alpha) must be finite, got ", scale);
                return status_t::failure;
            }
            // A zero point is an int32 value; 2^31 is the first float past
            // that range.
            if (!(po.beta >= -2147483648.0f && po.beta < 2147483648.0f)
                    || std::trunc(po.beta) != po.beta) {
                log_error("Post-op[", i,
                        "]: sum zero point (beta) must be an int32 value, got ",
                        po.beta);
                return status_t::failure;
            }
            if (po.beta != 0.0f && params.dtypes.dst != data_type_t::s8
                    && params.dtypes.dst != data_type_t::u8) {
                log_error("Post-op[", i,
                        "]: a sum zero point (beta) takes an s8 / u8 "
                        "destination, not ",
                        dtype_info(params.dtypes.dst));
                return status_t::failure;
            }
        }
    }
    return status_t::success;
}

namespace {

// Points scale at count ones of dt (f32, bf16 or f16), held by hold.
void fill_unit_scale(matmul_quantization_params_t::matmul_quant_t &scale,
        data_type_t dt, int64_t count, std::vector<uint8_t> &hold) {
    const size_t elem_size = size_of(dt);
    const uint32_t one_f32 = 0x3F800000u;
    const uint16_t one_16bit = dt == data_type_t::bf16 ? 0x3F80 : 0x3C00;
    const void *one = elem_size == 4 ? static_cast<const void *>(&one_f32)
                                     : static_cast<const void *>(&one_16bit);
    hold.resize(static_cast<size_t>(count) * elem_size);
    for (int64_t i = 0; i < count; ++i)
        std::memcpy(hold.data() + static_cast<size_t>(i) * elem_size, one,
                elem_size);
    scale.buff = hold.data();
    scale.dt = dt;
}

} // namespace

bool apply_quant_defaults(matmul_params &params, int M, int N, int K,
        std::vector<uint8_t> &hold, bool native) {
    auto &quant = params.quant_params;
    // Static W4A8 only, with no zero-point; dynamic and GGML calls are not.
    if (M <= 0 || N <= 0 || K <= 0 || params.dynamic_quant
            || params.packing.pack_format_b == 1
            || params.dtypes.src != data_type_t::s8
            || params.dtypes.wei != data_type_t::s4
            || params.dtypes.compute != data_type_t::s8
            || (params.dtypes.dst != data_type_t::f32
                    && params.dtypes.dst != data_type_t::bf16)
            || quant.src_scale.buff || quant.src_zp.buff || quant.wei_zp.buff) {
        return false;
    }
    // A call whose weight scale validate_w4a8_inputs rejects stays as given.
    const auto &wei_scale = quant.wei_scale;
    if (w4a8_wei_scale_error(wei_scale, N, K, native)) { return false; }
    // One placeholder value: validation reads the metadata, not the values.
    fill_unit_scale(quant.src_scale, wei_scale.dt, 1, hold);
    quant.src_scale.dims = {M, 1};
    return true;
}

void materialize_quant_defaults(
        matmul_params &params, std::vector<uint8_t> &hold) {
    auto &scale = params.quant_params.src_scale;
    fill_unit_scale(scale, scale.dt, scale.dims[0], hold);
}

// Helper function to convert post_op_type_t to string
inline const char *post_op_type_to_string(post_op_type_t type) {
    switch (type) {
        case post_op_type_t::none: return "none";
        case post_op_type_t::relu: return "relu";
        case post_op_type_t::leaky_relu: return "leaky_relu";
        case post_op_type_t::gelu_tanh: return "gelu_tanh";
        case post_op_type_t::gelu_erf: return "gelu_erf";
        case post_op_type_t::sigmoid: return "sigmoid";
        case post_op_type_t::swish: return "swish";
        case post_op_type_t::tanh: return "tanh";
        case post_op_type_t::clip: return "clip";
        case post_op_type_t::binary_add: return "binary_add";
        case post_op_type_t::binary_mul: return "binary_mul";
        case post_op_type_t::mish: return "mish";
        case post_op_type_t::sum: return "sum";
        case post_op_type_t::hardswish: return "hardswish";
        case post_op_type_t::hardsigmoid: return "hardsigmoid";
        case post_op_type_t::binary_sub: return "binary_sub";
        case post_op_type_t::binary_div: return "binary_div";
        default: return "unknown";
    }
}

std::string post_op_names_to_string(const matmul_params &params) {
    std::ostringstream post_op_names;
    if (params.postop_.empty()) {
        post_op_names << "none";
    } else {
        for (size_t i = 0; i < params.postop_.size(); ++i) {
            if (i > 0) { post_op_names << ","; }
            post_op_names << post_op_type_to_string(params.postop_[i].po_type);
        }
    }
    return post_op_names.str();
}

const char *kernel_to_string(matmul_algo_t kernel) {
    switch (kernel) {
        case matmul_algo_t::aocl_dlp: return "aocl_dlp";
        case matmul_algo_t::aocl_dlp_blocked: return "aocl_dlp_blocked";
        case matmul_algo_t::onednn: return "onednn";
        case matmul_algo_t::onednn_blocked: return "onednn_blocked";
        case matmul_algo_t::native_brgemm_blocked:
            return "native_brgemm_blocked";
        case matmul_algo_t::native_brgemm: return "native_brgemm";
        case matmul_algo_t::batched_sgemm: return "batched_sgemm";
        case matmul_algo_t::dynamic_dispatch: return "dynamic_dispatch";
        case matmul_algo_t::reference: return "reference";
        case matmul_algo_t::auto_tuner: return "auto_tuner";
        case matmul_algo_t::moe_custom_kernel: return "moe_custom_kernel";
        default: return "none";
    }
}

std::string post_op_data_types_to_string(const matmul_params &params) {
    std::ostringstream post_op_dtypes;
    bool first = true;
    for (const auto &po : params.postop_) {
        if (zendnnl::common::is_binary_post_op(po.po_type)) {
            if (!first) { post_op_dtypes << ","; }
            post_op_dtypes << dtype_info(po.dtype);
            first = false;
        }
    }
    return post_op_dtypes.str();
}

inline bool may_i_use_dlp_partition(
        int batch_count, int M, int N, int num_threads, data_type_t dtype) {

    // Set thresholds based on thread count and data type (powers of 2 only)
    int M_threshold = 0, N_threshold = 0, work_threshold = 0;

    /*DLP performs better when M and N are large and thread count is moderate to high.
   It uses internal tiling and cache-aware scheduling,
   where each 8-core cluster shares a 32MB L3 cache. Manual OpenMP partitioning
   can disrupt DLP's optimized workload distribution, leading to contention.
   Delegating to DLP ensures better throughput and efficient hardware utilization.*/
    // TODO: Tune it more based on heuristics (threshold relies on problem size and data type)
    if (num_threads <= 16) {
        M_threshold = 512;
        N_threshold = 256;
        work_threshold = 128;
    } else if (num_threads <= 32) {
        M_threshold = 1024;
        N_threshold = 512;
        work_threshold = 256;
    } else {
        M_threshold = 2048;
        N_threshold = 1024;
        work_threshold = 512;
    }
    // Estimate effective workload per thread
    int work_per_thread = (batch_count * M) / num_threads;

    // Allow DLP if batch size is small and M is reasonably large
    bool small_batch_override = (batch_count <= 8 && M >= 1024);

    return ((M >= M_threshold && N >= N_threshold
                    && work_per_thread >= work_threshold)
            || small_batch_override);
}

// TODO: Further tune the heuristics based on num_threads and other params
inline matmul_algo_t select_algo_by_heuristics_woq_int4_mm(
        int M, int N, int K, int num_threads) {
    // For Higher thread count(i.e >128) AOCL S4 Kernels gives optimal performance
    if (num_threads > 128) {
        return matmul_algo_t::aocl_dlp_blocked;
    } else {
        // If M <= 16 AOCL S4 Kernel gives Optimal Performance.
        // If M >= 128, N and K >=1024 AOCL BLIS kernels with ZenDNN weight conversion
        // gives optimal performance.
        // This is based on heuristic with different models and difference BS
        if (M <= 16) {
            // AOCL S4 Kernel
            return matmul_algo_t::aocl_dlp_blocked;
        } else if (M >= 128 && N >= 1024 && K >= 1024) {
            // AOCL BF16 Kernel with ZenDNN Weight Conversion
            return matmul_algo_t::aocl_dlp;
        } else if (M == 32) {
            if (N <= K) {
                // TODO: Implement Blocked BRGEMM BF16 with ZenDNN Weight Conversion
                return matmul_algo_t::aocl_dlp;
            } else {
                // AOCL S4 Kernel
                return matmul_algo_t::aocl_dlp_blocked;
            }
        } else {
            // AOCL BF16 Kernel with ZenDNN Weight Conversion
            // TODO: Implement Blocked BRGEMM BF16 with ZenDNN Weight Conversion for N > K case
            return matmul_algo_t::aocl_dlp;
        }
    }
}

/* ML-generated heuristics using decision tree with instance-weighted training, cross-validation, and pruning.
   Optimized via grid search on stratified train-test split.*/
inline matmul_algo_t select_algo_by_heuristics_bf16_mm(int M, int N, int K) {
    if (K <= 864) {
        if (N <= 136) {
            if (K <= 448) {
                return matmul_algo_t::aocl_dlp_blocked;
            } else {
                if (K <= 640) {
                    if (N <= 37) {
                        return matmul_algo_t::onednn_blocked;
                    } else {
                        return matmul_algo_t::aocl_dlp_blocked;
                    }
                } else {
                    return matmul_algo_t::aocl_dlp_blocked;
                }
            }
        } else {
            if (N <= 884) {
                if (N <= 544) {
                    if (N <= 248) {
                        return matmul_algo_t::onednn_blocked;
                    } else {
                        return matmul_algo_t::aocl_dlp_blocked;
                    }
                } else {
                    // TODO: Consider adding K-based threshold check here (e.g., K <= 216)
                    // if different kernels are needed for different K ranges in the future
                    return matmul_algo_t::onednn_blocked;
                }
            } else {
                if (K <= 384) {
                    if (K <= 160) {
                        return matmul_algo_t::onednn_blocked;
                    } else {
                        return matmul_algo_t::aocl_dlp_blocked;
                    }
                } else {
                    if (K <= 576) {
                        return matmul_algo_t::onednn_blocked;
                    } else {
                        return matmul_algo_t::aocl_dlp_blocked;
                    }
                }
            }
        }
    } else {
        if (K <= 5120) {
            if (K <= 1152) {
                if (N <= 1012) {
                    return matmul_algo_t::aocl_dlp_blocked;
                } else {
                    if (N <= 1152) {
                        return matmul_algo_t::onednn_blocked;
                    } else {
                        return matmul_algo_t::aocl_dlp_blocked;
                    }
                }
            } else {
                if (K <= 1792) {
                    if (N <= 67122) {
                        return matmul_algo_t::onednn_blocked;
                    } else {
                        return matmul_algo_t::aocl_dlp_blocked;
                    }
                } else {
                    // TODO: Consider adding K-based threshold check here (e.g., K <= 2816)
                    // if different kernels are needed for different K ranges in the future
                    return matmul_algo_t::aocl_dlp_blocked;
                }
            }
        } else {
            return matmul_algo_t::aocl_dlp_blocked;
        }
    }
}

unsigned int get_auto_tuner_ver() {
    char *auto_tuner_version_env = std::getenv("ZENDNNL_AUTO_TUNER_TYPE");
    if (auto_tuner_version_env) {
        unsigned int version = std::stoi(auto_tuner_version_env);
        // Current support is with two versions.
        if (version == 0 || version > 2) { return 1; }
        return version;
    }
    // return version 1 as default
    return 1;
}

matmul_algo_t kernel_select(matmul_params &params, int Batch_A, int Batch_B,
        int batch_count, int M, int N, int K, int num_threads, const void *bias,
        const bool is_weights_const, float beta) {

    matmul_config_t &matmul_config = matmul_config_t::instance();
    int32_t algo;
    if (batch_count > 1) {
        // Get BMM algo for batched matrix multiplication
        algo = params.lowoha_algo == matmul_algo_t::none
                ? (matmul_config.get_bmm_algo()
                                          == static_cast<int>(
                                                  matmul_algo_t::none)
                                  ? static_cast<int>(matmul_algo_t::aocl_dlp)
                                  : matmul_config.get_bmm_algo())
                : static_cast<int>(params.lowoha_algo);
    } else {
        // Get regular matmul algo for single matrix multiplication.  The
        // native BRGEMM runs its calls before kernel selection: a call it
        // hands back takes the kernel of the algorithm unset.
        algo = params.lowoha_algo == matmul_algo_t::none
                ? matmul_config.get_algo()
                : static_cast<int>(params.lowoha_algo);
        if (native::is_native_brgemm_algo(static_cast<matmul_algo_t>(algo))) {
            algo = static_cast<int>(matmul_algo_t::none);
        }
    }

    // Default to AOCL DLP blocked kernel
    matmul_algo_t kernel = (algo == static_cast<int>(matmul_algo_t::none))
            ? matmul_algo_t::aocl_dlp_blocked
            : static_cast<matmul_algo_t>(algo);

    // The native BRGEMM runs the tiles of a batched call before kernel
    // selection (bmm_native_execute). A batched call it does not run, under
    // a native ID of the BMM configuration, follows the normal BMM fallback
    // backend.
    if (batch_count > 1 && native::is_native_brgemm_algo(kernel)) {
#if ZENDNNL_DEPENDS_AOCLDLP
        kernel = matmul_algo_t::aocl_dlp;
#else
        kernel = matmul_algo_t::reference;
#endif
        log_info(
                "Native BRGEMM does not run this batched call; switching "
                "to ",
                kernel_to_string(kernel));
    }

    // An explicit physical format wins over dynamic dispatch, auto tuning and
    // oneDNN selection. AOCL-prepacked bytes are consumable only by the
    // blocked AOCL reader.
    //
    // When AOCL-DLP is unavailable, keep selecting aocl_dlp_blocked here to
    // avoid matmul_direct's mem_format_b=='r' guard. In this configuration the
    // prepack API falls back to a dense row-major buffer, and the compute path
    // will later fall back to the reference kernel.
    // CK-VNNI and foreign backend packs are rejected at the matmul boundary.
    if (is_aocl_prepacked_weight(params)) {
        params.lowoha_algo = matmul_algo_t::aocl_dlp_blocked;
        return matmul_algo_t::aocl_dlp_blocked;
    }

    const bool force_reference = (kernel == matmul_algo_t::reference);

    // In-place weight caching is controlled only by
    // ZENDNNL_MATMUL_WEIGHT_CACHE / matmul_config::weight_cache. Mode 2
    // reuses the user's weight buffer as the reorder destination, so it
    // can only be honored when a single backend ever reorders that buffer.
    // The auto_tuner and dynamic_dispatch (decision-tree) paths can each
    // pick either OneDNN or AOCL for the same buffer across calls; doing
    // in-place reorders under those paths would corrupt the buffer for the
    // other backend. Preserve the user-selected dispatch algorithm and
    // instead downgrade the cache mode to out-of-place (mode 1) so both
    // backends can safely cache reordered copies. The downgrade mutates
    // the process-wide config and persists for the rest of the run -- this
    // is intentional, since once we cross-dispatched once, switching back
    // to mode 2 mid-run would corrupt any buffer the other backend
    // already populated out-of-place.
    if (matmul_config.get_weight_cache() == 2
            && (kernel == matmul_algo_t::auto_tuner
                    || kernel == matmul_algo_t::dynamic_dispatch)) {
        log_info(
                "weight_cache_type=2 is incompatible with "
                "auto_tuner/dynamic_dispatch; downgrading cache mode to "
                "out-of-place (weight_cache_type=1) for the rest of the "
                "process; kernel selection unchanged");
        matmul_config.downgrade_weight_cache(1);
    }

    bool is_woq = (params.dtypes.src == data_type_t::bf16)
            && (params.dtypes.wei == data_type_t::s4
                    || params.dtypes.wei == data_type_t::u4)
            && !params.dynamic_quant;
    bool is_w4a8 = is_w4a8_config(params);
    bool is_f16 = (params.dtypes.src == data_type_t::f16)
            && (params.dtypes.wei == data_type_t::f16)
            && (params.dtypes.dst == data_type_t::f16
                    || params.dtypes.dst == data_type_t::f32);

    if (force_reference) {
        params.lowoha_algo = matmul_algo_t::reference;
        return matmul_algo_t::reference;
    }

    // TODO: Fallback to reference/supported kernel
    if (kernel == matmul_algo_t::auto_tuner
            && (Batch_A != 1 || Batch_B != 1 || !is_weights_const)) {
        kernel = matmul_algo_t::dynamic_dispatch;
    }
    if ((kernel == matmul_algo_t::onednn
                || kernel == matmul_algo_t::onednn_blocked)
            && (Batch_A != 1 && Batch_B != 1 && Batch_A != Batch_B)) {
        log_info("OneDNN kernel is not supported for the given batch sizes");
        kernel = matmul_algo_t::aocl_dlp;
    }

    const bool dispatched = kernel == matmul_algo_t::dynamic_dispatch;
    if (kernel == matmul_algo_t::dynamic_dispatch) {
        if (batch_count > 1) {
            kernel = matmul_algo_t::aocl_dlp;
        } else if (is_woq) {
            kernel = select_algo_by_heuristics_woq_int4_mm(
                    M, N, K, num_threads);
        } else if (!is_weights_const && M >= 4096 && M <= 8192 && K == 1024
                && N == 1024) {
            // Preserve this large nonconstant-weight shape's historical
            // AOCL-DLP fast route rather than sending it through blocked
            // dispatch.
            kernel = matmul_algo_t::aocl_dlp;
        } else {
            // The native BRGEMM runs only the calls that ask for it, so the
            // decode shapes (M <= 8) take AOCL-DLP blocked.
            if (params.dtypes.wei == data_type_t::bf16 && M > 8) {
                kernel = select_algo_by_heuristics_bf16_mm(M, N, K);
            } else {
                kernel = matmul_algo_t::aocl_dlp_blocked;
            }
        }
    }

    // Force aocl_dlp or aocl_dlp_blocked for WOQ (Weight-Only Quantization) cases
    if (is_woq && kernel != matmul_algo_t::aocl_dlp
            && kernel != matmul_algo_t::aocl_dlp_blocked) {
#if ZENDNNL_DEPENDS_AOCLDLP
        kernel = matmul_algo_t::aocl_dlp_blocked;
#else
        kernel = matmul_algo_t::reference;
#endif
        log_info("WOQ detected, switching to ", kernel_to_string(kernel),
                " kernel");
    }
    // W4A8: AOCL DLP only.
    if (is_w4a8 && kernel != matmul_algo_t::aocl_dlp
            && kernel != matmul_algo_t::aocl_dlp_blocked) {
        kernel = matmul_algo_t::aocl_dlp_blocked;
        log_info("W4A8 detected, switching to AOCL DLP blocked kernel");
    }

    size_t src_scale_nelems = 1;
    for (auto d : params.quant_params.src_scale.dims) {
        src_scale_nelems *= static_cast<size_t>(d);
    }
    const bool is_bf16_f32_per_token_sym = params.dtypes.wei == data_type_t::s8
            && (params.dtypes.src == data_type_t::bf16
                    || params.dtypes.src == data_type_t::f32)
            && !params.quant_params.src_zp.buff && src_scale_nelems > 1
            && src_scale_nelems == static_cast<size_t>(M)
            && (params.dtypes.dst == data_type_t::f32
                    || params.dtypes.dst == data_type_t::bf16);

    const bool is_s8_sym_quant = params.dtypes.wei == data_type_t::s8
            && !params.quant_params.src_zp.buff && src_scale_nelems > 1
            && (params.dtypes.dst == data_type_t::f32
                    || params.dtypes.dst == data_type_t::bf16)
            && (params.dtypes.src == data_type_t::s8
                    || is_bf16_f32_per_token_sym);
    // Packed GGML Q4_0 is s8 x s4. oneDNN has no per-group primitive for it,
    // so an explicit oneDNN selection takes the same AOCL path as s8.
    const bool is_s4_sym_quant = params.dtypes.wei == data_type_t::s4
            && params.dtypes.src == data_type_t::s8
            && !params.quant_params.src_zp.buff && src_scale_nelems > 1
            && (params.dtypes.dst == data_type_t::f32
                    || params.dtypes.dst == data_type_t::bf16);
    const bool is_sym_quant = is_s8_sym_quant || is_s4_sym_quant;

    if (is_sym_quant && kernel != matmul_algo_t::aocl_dlp_blocked) {
        kernel = matmul_algo_t::aocl_dlp_blocked;
    }

    const bool non_f32_quant_scale_src = params.quant_params.src_scale.buff
            && params.quant_params.src_scale.dt != data_type_t::f32;
    const bool is_int8_quant_matmul = params.dtypes.wei == data_type_t::s8
            && params.quant_params.src_scale.buff;
    if (is_int8_quant_matmul && non_f32_quant_scale_src
            && (kernel != matmul_algo_t::aocl_dlp
                    && kernel != matmul_algo_t::aocl_dlp_blocked)) {
        kernel = matmul_algo_t::aocl_dlp_blocked;
    }

    const bool is_non_qunat_int8
            = (params.dtypes.src == data_type_t::bf16
                      || params.dtypes.src == data_type_t::f32)
            && (params.dtypes.wei == data_type_t::s8)
            && !is_bf16_f32_per_token_sym;

    if (is_non_qunat_int8 && kernel != matmul_algo_t::aocl_dlp_blocked) {
        log_info("Non-quantized INT8 detected, switching to aocl_dlp kernel");
        kernel = matmul_algo_t::aocl_dlp;
    }

    // TODO: Remove this workaround once OneDNN fixes the GEMV M=1 + beta!=0 case.
    if (M == 1
            && (kernel == matmul_algo_t::onednn
                    || kernel == matmul_algo_t::onednn_blocked)
            && params.dtypes.src == data_type_t::f32) {
        log_info("M=1 and src is F32, switching to aocl_dlp_blocked kernel");
        kernel = matmul_algo_t::aocl_dlp_blocked;
    }

    // F16 kernel selection
    if (is_f16) {
        bool is_onednn_algo = (kernel == matmul_algo_t::onednn
                || kernel == matmul_algo_t::onednn_blocked);
        bool is_aocl_algo = (kernel == matmul_algo_t::aocl_dlp
                || kernel == matmul_algo_t::aocl_dlp_blocked);
        // batched_sgemm dispatches to aocl_batch_gemm_f16f16f16of16/of32.
        // DLP's F16 batch GEMM does NOT support bias or post-ops, so this
        // path is only valid when there is no bias and no post-op.
        bool f16_batched_sgemm_eligible
                = (batch_count > 1 && kernel == matmul_algo_t::batched_sgemm
                        && bias == nullptr && params.postop_.empty());
        if (!is_onednn_algo && !is_aocl_algo && !f16_batched_sgemm_eligible) {
            log_info("Switching to aocl_dlp_blocked kernel for F16 GEMM");
            // The bias-free batches without post-ops on the same weight stay
            // on the batched SGEMM, which reads it raw, so this call keeps it
            // raw (weight cache mode 1 at most).
            if (kernel == matmul_algo_t::batched_sgemm) {
                params.weight_cache_type
                        = std::min<int32_t>(params.weight_cache_type, 1);
            }
            kernel = matmul_algo_t::aocl_dlp_blocked;
        }
    }

    // Blocked kernels require constant weights for weight caching/reordering.
    // Fall back to non-blocked variant when weights are not constant.
    if (!is_weights_const && kernel == matmul_algo_t::onednn_blocked) {
        log_info(
                "onednn_blocked requires constant weights, falling back to "
                "onednn");
        kernel = matmul_algo_t::onednn;
    }

    if ((!ZENDNNL_DEPENDS_ONEDNN
                && (kernel == matmul_algo_t::onednn
                        || kernel == matmul_algo_t::onednn_blocked))
            || !is_valid_matmul_algo(static_cast<int32_t>(kernel))) {
#if ZENDNNL_DEPENDS_AOCLDLP
        kernel = matmul_algo_t::aocl_dlp;
#else
        kernel = matmul_algo_t::reference;
#endif
    }
    // Of the kernels left, AOCL-DLP and oneDNN apply a sum post-op; the
    // batched SGEMM, one chain over every matrix of the batch, does not.
    // oneDNN takes it only as onednn_takes_sum says: the dispatch heuristics
    // leave the others to AOCL-DLP, and matmul_direct refuses them when the
    // call asks for oneDNN.  The calls without a sum on the same weight stay
    // on the kernel they asked for, which may read the weight raw, so the
    // moved call keeps it raw (weight cache mode 1 at most).
    const bool on_onednn = kernel == matmul_algo_t::onednn
            || kernel == matmul_algo_t::onednn_blocked;
    if (kernel != matmul_algo_t::aocl_dlp
            && kernel != matmul_algo_t::aocl_dlp_blocked
            && (!on_onednn || (dispatched && !onednn_takes_sum(params, beta)))
            && has_sum_post_op(params)) {
        kernel = batch_count > 1 ? matmul_algo_t::aocl_dlp
                                 : matmul_algo_t::aocl_dlp_blocked;
        params.weight_cache_type
                = std::min<int32_t>(params.weight_cache_type, 1);
        log_info("A sum post-op runs on AOCL-DLP, switching to ",
                kernel_to_string(kernel), " kernel");
    }
#if !ZENDNNL_DEPENDS_AOCLDLP
    if (kernel == matmul_algo_t::aocl_dlp
            || kernel == matmul_algo_t::aocl_dlp_blocked
            || kernel == matmul_algo_t::batched_sgemm) {
        kernel = matmul_algo_t::reference;
        log_info("AOCL-DLP unavailable, falling back to reference kernel");
    }
#endif
    params.lowoha_algo = kernel;

    // aocl_dlp / aocl_dlp_blocked use native F16 accumulation for F16 GEMM.
    // batched_sgemm dispatches to aocl_batch_gemm_f16f16f16of16/of32 which also
    // accumulate in native F16, so the reference kernel must match that behavior
    // when validating any of these paths.
    bool is_aocl_f16_accum = (kernel == matmul_algo_t::aocl_dlp
            || kernel == matmul_algo_t::aocl_dlp_blocked
            || kernel == matmul_algo_t::batched_sgemm);
    matmul_config.set_accum_type((is_aocl_f16_accum && is_f16)
                    ? data_type_t::f16
                    : data_type_t::f32);

    return kernel;
}

bool should_use_mm_partitioner(const matmul_algo_t &) {
    return matmul_config_t::instance().get_mm_partitioner_enabled();
}

} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
