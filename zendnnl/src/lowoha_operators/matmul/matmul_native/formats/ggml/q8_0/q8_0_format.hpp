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

#ifndef MATMUL_NATIVE_FORMATS_GGML_Q8_0_Q8_0_FORMAT_HPP
#define MATMUL_NATIVE_FORMATS_GGML_Q8_0_Q8_0_FORMAT_HPP

#include "lowoha_operators/matmul/ggml_weight_unpack.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format_desc.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// GGML Q8_0: blocks of 32 values of K (an fp16 scale and 32 bytes of
/// values), unpacked to the s8 format with one bf16 weight scale per block;
/// its single calls unpack on the default route.
inline constexpr native_ggml_desc_t kNativeQ8_0Format = {native_ggml_t::q8_0,
        "q8_0", native_format_t::s8, kGgmlTypeQ8_0,
        {32, 34, 32, native_scale_t::bf16, native_offset_t::none}, false};

static_assert(static_cast<int>(native_ggml_t::q8_0) == 2,
        "tuning files hold the id of Q8_0 (the rule feature ggml)");

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_FORMATS_GGML_Q8_0_Q8_0_FORMAT_HPP
