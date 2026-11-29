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

#ifndef LOWOHA_CONV_NATIVE_EPILOGUE_HPP
#define LOWOHA_CONV_NATIVE_EPILOGUE_HPP

#include <cstdint>
#include <vector>
#include "common/data_types.hpp"
#include "lowoha_operators/conv/conv_native/common/conv_native_fused.hpp"
#include "lowoha_operators/conv/lowoha_conv_common.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

/// One post-op of the epilogue, as conv_postop has it: a binary operand is
/// an [N, OH, OW, OC] tensor of dt, entering as (v - zp) * scale; a sum
/// operand is the output before the call, of the output's type.
struct conv_epi_op_t {
    post_op_type_t type = post_op_type_t::none;
    float alpha = 0.0f;
    float beta = 0.0f;
    const void *buff = nullptr;
    data_type_t dt = data_type_t::none;
    float scale = 1.0f;
    int32_t zp = 0;
};

/// What follows the accumulation of a tile, its bias and scales applied: the
/// post-ops in order, then the store, u8 and s8 requantized as
/// saturate(round_half_even(y * inv_scale) + zp).
struct conv_epilogue_t {
    std::vector<conv_epi_op_t> ops;
    void *dst = nullptr;
    data_type_t dst_dt = data_type_t::f32;
    int64_t ld = 0; ///< Elements between output pixels (OC)
    float inv_scale = 1.0f;
    int32_t zp = 0;
};

/// Whether the epilogue applies post-op type: the eltwise ops of the
/// reference, binary_add, binary_mul and sum.
bool conv_epilogue_takes(post_op_type_t type);

/// The chain of e as the kernels finish it in registers, when its post-ops
/// are an optional binary_add or sum, then an optional relu; false for any
/// other chain, which takes conv_epilogue_tile.
bool conv_fuse_epilogue(const conv_epilogue_t &e, conv_fused_epi_t &f);

/// Takes the mr x ncols f32 tile c (rows ldc apart) through e and stores it
/// at output pixels pix[0 .. mr), channels oc0 .. oc0 + ncols;
/// a row of pixel -1 is not stored.
void conv_epilogue_tile(const conv_epilogue_t &e, const float *c, int ldc,
        int mr, const int64_t *pix, int64_t oc0, int ncols);

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_EPILOGUE_HPP
