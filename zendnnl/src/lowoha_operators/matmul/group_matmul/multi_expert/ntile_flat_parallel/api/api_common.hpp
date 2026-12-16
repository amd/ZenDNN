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

/// What both API fronts share: how a call is declined, and the settings,
/// epilogue and bias kind a call's types give.

#ifndef ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_API_API_COMMON_HPP
#define ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_API_API_COMMON_HPP

#include <cstdint>
#include <vector>

#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/ntile_flat_parallel.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/ntile_flat_parallel_config.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/tile/nr32_tile.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace ntile_flat_parallel {
namespace detail {

/// Whether layers of format `f` for `api` run the kernels that read
/// source bytes XOR-ed with 0x80, which skip that XOR on every broadcast:
/// for a format that has them (DA8W8's s8), on the machines where that
/// outweighs flipping each row once (the machine view's rule), unless the
/// config says otherwise.  W4A8 layers keep the s8-source kernels, whose
/// decode is the faster.
bool u8_src_pays(const nr32::format_desc &f, const api_kind api);

/// The budget plans of format `f` for `api` size their subtiles by.
nr32::plan_budget budget_for(const nr32::format_desc &f, const api_kind api);

inline nr32::epilogue epilogue_of(const grp_matmul_gated_act_t act) {
    switch (act) {
        case grp_matmul_gated_act_t::swiglu_oai_mul:
            return nr32::epilogue::swiglu_pairs;
        case grp_matmul_gated_act_t::silu_and_mul:
            return nr32::epilogue::silu_split;
        case grp_matmul_gated_act_t::gelu_and_mul:
            return nr32::epilogue::gelu_split;
        default: return nr32::epilogue::plain;
    }
}

inline nr32::bias_kind bias_kind_of(const data_type_t dt) {
    switch (dt) {
        case data_type_t::bf16: return nr32::bias_kind::bf16;
        case data_type_t::f16: return nr32::bias_kind::f16;
        case data_type_t::f32: return nr32::bias_kind::f32;
        default: return nr32::bias_kind::none;
    }
}

/// Null when `p`'s weight is one N-tile flat parallel reads, raw or the
/// caller's native BRGEMM pack (`prepacked`); else why not: another
/// library's pack (the custom kernel's, AOCL-DLP's, GGML's).
const char *weight_layout(const matmul_params &p, bool &prepacked);

/// Weights per scale of a GGML pack's unpack, along K, and the scales' type.
inline constexpr int kGgmlGroup = 32;
inline constexpr data_type_t kGgmlScaleType = data_type_t::bf16;

/// Whether `p` names GGML packs (`pack_format_b` 1), which N-tile flat
/// parallel reads as their unpack holds them (`nr32::weight_desc::ggml`).
inline bool ggml_packs(const matmul_params &p) {
    return p.packing.pack_format_b == 1;
}

/// The dims of the scales of a GGML pack of K x N weights: `{K / 32, N}`,
/// in the calling thread's vector, which the next call overwrites.
inline const std::vector<int64_t> &ggml_scale_dims(const int K, const int N) {
    thread_local std::vector<int64_t> dims(2);
    dims[0] = K / kGgmlGroup;
    dims[1] = N;
    return dims;
}

/// Null when N-tile flat parallel reads `p`'s GGML packs of K x N weights
/// with `trans` and `ldb`: Q8_0 of s8 weights or Q4_0 of s4 ones, the s4
/// plain or in superblocks of 8 rows (N a multiple of 8), `[N, K]` rows K
/// apart, K a multiple of 32; else why not (Q4_K: `ggml_q4_k_weights`; a
/// descriptor of a reordered weight too: `mixed_weight_layouts`).
const char *ggml_layout(
        const matmul_params &p, int K, int N, bool trans, int ldb);

/// Whether `p` names GGML packs of the block format of `desc`'s, GGML packs
/// of `p`'s weight type, and no reordered weight.
bool same_ggml(const matmul_params &p, const nr32::weight_desc &desc);

/// Whether N-tile flat parallel takes the destination scale `scale` and zero
/// point `zp` of a projection: none, or one f32, bf16 or f16 scale with no
/// zero point or one s32 zero point (not a zero point alone); `out` then
/// holds their values.
bool dst_affine_of(const matmul_quantization_params_t::matmul_quant_t &scale,
        const matmul_quantization_params_t::matmul_quant_t &zp,
        dst_affine &out);

/// Row `e` of `n` values of `bias` (`[E, n]` of bf16, f16 or f32 `dt`, or
/// none) under destination scale and zero point `d`, into `out`: as f32,
/// `bias * d.scale + d.zp`, which the kernels add to rows whose source
/// scales carry `d.scale`.
void affine_bias_row(const void *bias, data_type_t dt, int e, int n,
        const dst_affine &d, float *out);

/// Whether every matmul API call checks a weight for a native image before
/// it reads the weight raw: under the process-wide blocked native BRGEMM
/// (ZENDNNL_MATMUL_ALGO=3), the only mode in which the native weight cache
/// writes images in place itself.  N-tile flat parallel writes them only
/// then.
bool native_images_guarded();

status_t decline(const char *reason);

/// The status of a call N-tile flat parallel fails for `reason`:
/// `memory_bad_storage` when an allocation failed, else `unimplemented`.
status_t refuse(const char *reason);

} // namespace detail
} // namespace ntile_flat_parallel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_API_API_COMMON_HPP
