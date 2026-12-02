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

#ifndef MATMUL_NATIVE_FAMILIES_NATIVE_BF16_KEY_DOCS_HPP
#define MATMUL_NATIVE_FAMILIES_NATIVE_BF16_KEY_DOCS_HPP

#include "lowoha_operators/matmul/matmul_native/brgemm/families/bf16/bf16_keys.hpp"
#include "matmul_native/native_key_docs.hpp"

namespace native_brgemm_test {
namespace key_docs {

using zendnnl::lowoha::matmul::native::native_bf16_params_t;
using zendnnl::lowoha::matmul::native::native_kernel_kind_t;

/// The docs of the bf16 table's keys (kNativeBf16Keys), in its order.
inline constexpr key_doc_t kNativeBf16KeyDocs[] = {
        {"bf16_narrow_n", family_bit(native_kernel_kind_t::bf16), true, false,
                "1", &part_value<&hp_t::bf16, &native_bf16_params_t::narrow_n>},
        {"bf16_narrow_n_min_m", family_bit(native_kernel_kind_t::bf16), true,
                false, "1024",
                &part_value<&hp_t::bf16,
                        &native_bf16_params_t::narrow_n_min_m>},
        {"bf16_traversal", family_bit(native_kernel_kind_t::bf16), true, false,
                "1",
                &part_value<&hp_t::bf16, &native_bf16_params_t::traversal>},
        {"bf16_superblock", family_bit(native_kernel_kind_t::bf16), true, false,
                "1",
                &part_value<&hp_t::bf16, &native_bf16_params_t::superblock>},
        {"sb_kib", family_bit(native_kernel_kind_t::bf16), true, false, "16384",
                &part_value<&hp_t::bf16, &native_bf16_params_t::sb_kib>},
};

} // namespace key_docs
} // namespace native_brgemm_test

#endif // MATMUL_NATIVE_FAMILIES_NATIVE_BF16_KEY_DOCS_HPP
