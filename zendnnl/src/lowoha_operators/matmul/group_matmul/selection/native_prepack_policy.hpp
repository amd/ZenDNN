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

#ifndef ZENDNNL_GROUP_MATMUL_NATIVE_PREPACK_POLICY_HPP
#define ZENDNNL_GROUP_MATMUL_NATIVE_PREPACK_POLICY_HPP

#include <vector>

#include "lowoha_operators/matmul/group_matmul/custom_kernel/ck_enable.hpp"
#include "lowoha_operators/matmul/group_matmul/custom_kernel/dispatch.hpp"
#include "lowoha_operators/matmul/group_matmul/custom_kernel/pack.hpp"
#include "lowoha_operators/matmul/group_matmul/custom_kernel/ukernel/f16_microkernel.hpp"
#include "lowoha_operators/matmul/group_matmul/custom_kernel/ukernel/int8_microkernel.hpp"
#include "lowoha_operators/matmul/lowoha_matmul_utils.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {

/// Whether every active expert of a call containing native-prepacked weights
/// can execute on the custom kernel. Calls without native provenance are
/// unaffected and return true.
inline bool grouped_native_ck_eligible(const std::vector<bool> &transA,
        const std::vector<bool> &transB, const std::vector<int> &M,
        const std::vector<int> &N, const std::vector<int> &K,
        const std::vector<float> &alpha, const std::vector<int> &ldb,
        const std::vector<const void *> &bias, const std::vector<float> &beta,
        const std::vector<int> &ldc, const std::vector<bool> &is_weights_const,
        const std::vector<matmul_params> &params,
        grp_matmul_gated_act_t fused_act, data_type_t act_dtype,
        bool custom_kernel_enabled, bool assume_tight_destination = false) {
    size_t rep = params.size();
    bool has_native = false;
    for (size_t i = 0; i < M.size() && i < params.size(); ++i) {
        if (M[i] <= 0) continue;
        if (rep == params.size()) rep = i;
        has_native = has_native || is_native_prepacked_weight(params[i]);
    }
    if (!has_native) return true;
    if (!custom_kernel_enabled || rep >= params.size()) return false;

    const auto &d = params[rep].dtypes;
    const custom_kernel::KernelVariant variant = grp_matmul_ck_weight_variant(
            d.src, d.wei, d.dst, params[rep].dynamic_quant, d.compute,
            is_static_u8s8_quant_config(params[rep]),
            is_aocl_prepacked_weight(params[rep]), K[rep], N[rep],
            params[rep].quant_params.wei_scale.dt);
    if (variant == custom_kernel::KernelVariant::kUnsupported) return false;

    const bool gated = fused_act != grp_matmul_gated_act_t::none;
    const bool split_act = fused_act == grp_matmul_gated_act_t::silu_and_mul
            || fused_act == grp_matmul_gated_act_t::gelu_and_mul;
    auto &config = matmul_config_t::instance();
    for (size_t i = 0; i < M.size() && i < params.size(); ++i) {
        if (M[i] <= 0) continue;
        const bool tight = assume_tight_destination
                || (i < ldc.size() && i < N.size() && ldc[i] == N[i] / 2);
        const auto &expert_d = params[i].dtypes;
        const custom_kernel::KernelVariant expert_variant
                = grp_matmul_ck_weight_variant(expert_d.src, expert_d.wei,
                        expert_d.dst, params[i].dynamic_quant, expert_d.compute,
                        is_static_u8s8_quant_config(params[i]),
                        is_aocl_prepacked_weight(params[i]), K[i], N[i],
                        params[i].quant_params.wei_scale.dt);
        if (expert_variant != variant || expert_d.src != d.src
                || expert_d.wei != d.wei || expert_d.dst != d.dst
                || params[i].dynamic_quant != params[rep].dynamic_quant
                || expert_d.compute != d.compute || transA[i]
                || alpha[i] != 1.0f || beta[i] != 0.0f || !is_weights_const[i]
                || ldb[i] < (transB[i] ? K[i] : N[i]) || (gated && !tight)
                || (split_act && bias[i] != nullptr)
                || (gated && act_dtype != data_type_t::bf16
                        && act_dtype != data_type_t::f16)) {
            return false;
        }
        if (is_aocl_prepacked_weight(params[i])) {
            const bool cacheable
                    = effective_weight_cache_type(params[i].weight_cache_type)
                            != 0
                    && config.get_lru_cache_capacity() != 0;
            if (!cacheable) return false;
            const bool uses_m_hint = d.wei == data_type_t::bf16
                    || (d.src == data_type_t::u8 && d.wei == data_type_t::s8
                            && !params[i].dynamic_quant);
            if (uses_m_hint && config.get_dlp_m_hint() > 0) return false;
        }
    }
    return true;
}

} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // ZENDNNL_GROUP_MATMUL_NATIVE_PREPACK_POLICY_HPP
