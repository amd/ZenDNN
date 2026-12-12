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

#ifndef MATMUL_NATIVE_FORMATS_GGML_Q4_K_Q4_K_FORMAT_HPP
#define MATMUL_NATIVE_FORMATS_GGML_Q4_K_Q4_K_FORMAT_HPP

#include "lowoha_operators/matmul/ggml_weight_unpack.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format_desc.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// GGML Q4_K, plain or in superblocks of 8 rows: blocks of 256 values of K in
/// 8 groups of 32 (fp16 d and dmin, 12 bytes of 6-bit group scales and mins,
/// 128 bytes of nibbles), unpacked to signed nibbles of the s4 format (q - 8)
/// with an f32 weight scale S and an f32 offset M' per group, the weight
/// being S * (q - 8) - M'; the native BRGEMM serves its single calls.
inline constexpr native_ggml_desc_t kNativeQ4_KFormat = {native_ggml_t::q4_k,
        "q4_k", native_format_t::s4, kGgmlTypeQ4_K,
        {256, 144, 32, native_scale_t::f32, native_offset_t::group_f32}, true};

static_assert(static_cast<int>(native_ggml_t::q4_k) == 3,
        "tuning files hold the id of Q4_K (the rule feature ggml)");

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_FORMATS_GGML_Q4_K_Q4_K_FORMAT_HPP
