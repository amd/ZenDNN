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
 *******************************************************************************/

#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/api/api_common.hpp"

#include "lowoha_operators/matmul/ggml_weight_unpack.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/formats/formats.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/pack/scales.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/pack/store.hpp"
#include "lowoha_operators/matmul/lowoha_common.hpp"
#include "lowoha_operators/matmul/lowoha_matmul_utils.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace ntile_flat_parallel {
namespace detail {

bool u8_src_pays(const nr32::format_desc &f, const api_kind api) {
    if (!f.u8_src) return false;
    const int pin = test_api::s_ntile_flat_parallel_u8_src_override.load(
            std::memory_order_relaxed);
    if (pin >= 0) return pin != 0;
    return u8_src(f, api);
}

nr32::plan_budget budget_for(const nr32::format_desc &f, const api_kind api) {
    return {l2_budget_bytes(f, api), plan_knobs_for(f, api).subtile_rows};
}

const char *weight_layout(const matmul_params &p, bool &prepacked) {
    prepacked = false;
    if (p.packing.pack_format_b != 0) return "ggml_packed_weights";
    if (p.mem_format_b == 'n') return nullptr;
    if (is_native_prepacked_weight(p)) {
        prepacked = true;
        return nullptr;
    }
    if (is_custom_kernel_prepacked_weight(p))
        return "custom_kernel_prepacked_weights";
    if (is_aocl_prepacked_weight(p)) return "aocl_prepacked_weights";
    return "prepacked_weights";
}

const char *ggml_layout(const matmul_params &p, const int K, const int N,
        const bool trans, const int ldb) {
    const data_type_t wei = p.dtypes.wei;
    // The selector names Q4_K whatever the weight type, which the unpack
    // would otherwise read by the type's own block format.
    if (p.packing.ggml_type == kGgmlTypeQ4_K) return "ggml_q4_k_weights";
    // A descriptor of a reordered weight and a GGML pack names two layouts.
    if (p.mem_format_b != 'n') return "mixed_weight_layouts";
    if (wei != data_type_t::s8 && wei != data_type_t::s4)
        return "unsupported_types";
    if (!trans || ldb != K || K % kGgmlGroup != 0) return "ggml_weight_layout";
    if (p.packing.is_superblock && (wei != data_type_t::s4 || N % 8 != 0))
        return "ggml_weight_layout";
    return nullptr;
}

bool same_ggml(const matmul_params &p, const nr32::weight_desc &desc) {
    return ggml_packs(p) && p.mem_format_b == 'n'
            && p.dtypes.wei == desc.fmt->wei
            && p.packing.ggml_type != kGgmlTypeQ4_K
            && p.packing.is_superblock == desc.ggml_superblock;
}

bool dst_affine_of(const matmul_quantization_params_t::matmul_quant_t &scale,
        const matmul_quantization_params_t::matmul_quant_t &zp,
        dst_affine &out) {
    out = dst_affine {};
    if (scale.buff == nullptr) return zp.buff == nullptr;
    if (!scale_type(scale.dt) || element_count(scale.dims) != 1) return false;
    out.scale = scale_at(scale.buff, scale.dt, 0);
    if (zp.buff == nullptr) return true;
    if (zp.dt != data_type_t::s32 || element_count(zp.dims) != 1) return false;
    out.zp = static_cast<float>(*static_cast<const int32_t *>(zp.buff));
    return true;
}

void affine_bias_row(const void *bias, const data_type_t dt, const int e,
        const int n, const dst_affine &d, float *out) {
    const size_t at = static_cast<size_t>(e) * static_cast<size_t>(n);
    switch (bias != nullptr ? dt : data_type_t::none) {
        case data_type_t::bf16: {
            const auto *b = static_cast<const int16_t *>(bias) + at;
            for (int c = 0; c < n; ++c)
                out[c] = bfloat16_t::bf16_to_f32_val(b[c]) * d.scale + d.zp;
            break;
        }
        case data_type_t::f16: {
            const auto *b = static_cast<const uint16_t *>(bias) + at;
            for (int c = 0; c < n; ++c)
                out[c] = float16_t::f16_to_f32_val(b[c]) * d.scale + d.zp;
            break;
        }
        case data_type_t::f32: {
            const auto *b = static_cast<const float *>(bias) + at;
            for (int c = 0; c < n; ++c)
                out[c] = b[c] * d.scale + d.zp;
            break;
        }
        default:
            for (int c = 0; c < n; ++c)
                out[c] = d.zp;
    }
}

bool native_images_guarded() {
    return zendnnl::common::matmul_config_t::get_native_brgemm_algo()
            == matmul_algo_t::native_brgemm_blocked;
}

status_t decline(const char *reason) {
    apilog_error(
            "[GRP_MATMUL.NTILE_FLAT_PARALLEL] cannot serve the call: reason=",
            reason);
    return status_t::unimplemented;
}

status_t refuse(const char *reason) {
    if (reason == kOutOfMemory) {
        apilog_error(
                "[GRP_MATMUL.NTILE_FLAT_PARALLEL] cannot serve the call: "
                "reason=",
                reason);
        return status_t::memory_bad_storage;
    }
    return decline(reason);
}

} // namespace detail
} // namespace ntile_flat_parallel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
