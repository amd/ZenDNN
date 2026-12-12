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

#ifndef MATMUL_NATIVE_FAMILIES_NATIVE_Q4_0_KEY_DOCS_HPP
#define MATMUL_NATIVE_FAMILIES_NATIVE_Q4_0_KEY_DOCS_HPP

#include "lowoha_operators/matmul/matmul_native/brgemm/families/ggml/q4_0/q4_0_keys.hpp"
#include "matmul_native/native_key_docs.hpp"

namespace native_brgemm_test {
namespace key_docs {

using zendnnl::lowoha::matmul::native::native_kernel_kind_t;
using zendnnl::lowoha::matmul::native::native_q4_0_params_t;

/// The docs of the q4_0 table's keys (kNativeQ4_0Keys), in its order.
inline constexpr key_doc_t kNativeQ4_0KeyDocs[] = {
        {"q4_0_l1_pct", family_bit(native_kernel_kind_t::int4), true, false,
                "thread_l2",
                &part_value<&hp_t::q4_0, &native_q4_0_params_t::l1_pct>},
        {"cm_q4_0_min_m", family_bit(native_kernel_kind_t::int4), true, false,
                "48",
                &part_value<&hp_t::q4_0, &native_q4_0_params_t::cm_min_m>},
};

} // namespace key_docs
} // namespace native_brgemm_test

#endif // MATMUL_NATIVE_FAMILIES_NATIVE_Q4_0_KEY_DOCS_HPP
