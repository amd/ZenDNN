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

#ifndef MATMUL_NATIVE_FAMILIES_NATIVE_INT4_KEY_DOCS_HPP
#define MATMUL_NATIVE_FAMILIES_NATIVE_INT4_KEY_DOCS_HPP

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int4/int4_keys.hpp"
#include "matmul_native/native_key_docs.hpp"

namespace native_brgemm_test {
namespace key_docs {

using zendnnl::lowoha::matmul::native::native_int4_params_t;
using zendnnl::lowoha::matmul::native::native_kernel_kind_t;

/// The docs of the int4 table's keys (kNativeInt4Keys), in its order.
inline constexpr key_doc_t kNativeInt4KeyDocs[] = {
        {"int4_l1_pct", family_bit(native_kernel_kind_t::int4), true, false,
                "thread_l2",
                &part_value<&hp_t::int4, &native_int4_params_t::l1_pct>},
        {"cm_int4_min_m", family_bit(native_kernel_kind_t::int4), true, false,
                "48",
                &part_value<&hp_t::int4, &native_int4_params_t::cm_min_m>},
};

} // namespace key_docs
} // namespace native_brgemm_test

#endif // MATMUL_NATIVE_FAMILIES_NATIVE_INT4_KEY_DOCS_HPP
