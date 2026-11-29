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

#ifndef LOWOHA_CONV_NATIVE_LOOPER_HPP
#define LOWOHA_CONV_NATIVE_LOOPER_HPP

#include <cstdint>
#include "lowoha_operators/conv/conv_native/common/conv_native_epilogue.hpp"
#include "lowoha_operators/conv/conv_native/common/conv_native_pack.hpp"
#include "lowoha_operators/conv/conv_native/planner/conv_native_planner.hpp"
#include "lowoha_operators/conv/lowoha_conv_common.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

/// The per-channel factors of a call, which each thread computes for its own
/// blocks of output channels (so no thread writes what the others read):
/// int8 y = acc * src_scale * wei_scale[c] * inv + (bias[c] - shift) * inv,
/// bf16 y = acc + (bias[c] - shift) * inv. inv and shift fold the chain the
/// kernels finish (conv_fold_factors; 1 and 0 without one).
struct conv_channels_t {
    const void *wei_scale = nullptr; ///< f32 or bf16; nullptr: 1
    data_type_t wei_scale_dt = data_type_t::f32;
    bool wei_per_channel = false;
    const void *bias = nullptr; ///< f32 or bf16, per channel; nullptr: 0
    data_type_t bias_dt = data_type_t::f32;
    /// The kernels take a bias: with one, or a chain that folds a shift in.
    bool kernel_bias = false;
    float inv = 1.0f;
    float shift = 0.0f;
};

/// What a native convolution reads besides its problem and plan.
struct conv_exec_args_t {
    const void *src = nullptr; ///< [N, IH, IW, IC]
    conv_packed_view_t w;
    conv_channels_t ch;
    float src_scale = 1.0f;
    /// int8: the input's zero point, within its type's range.
    int32_t src_zp = 0;
    /// int8, staged: src is f32, quantized as it is staged to u8 (s8 with
    /// p.src_signed), as quantize_per_tensor of 1 / src_inv_scale and src_zp.
    bool src_f32 = false;
    float src_inv_scale = 1.0f;
    /// The chain the brgemm kernels finish in registers, its factors in ch
    /// (conv_fold_chain); nullptr runs epi after each tile.
    const conv_fused_epi_t *fused = nullptr;
    const conv_epilogue_t *epi = nullptr;
};

/// Runs p by plan: every output pixel and channel, through the epilogue.
status_t conv_native_execute(const conv_problem_t &p, const conv_plan_t &plan,
        const conv_exec_args_t &a);

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_LOOPER_HPP
