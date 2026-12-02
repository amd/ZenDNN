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

#ifndef MATMUL_NATIVE_FAMILIES_NATIVE_F16_KEY_DOCS_HPP
#define MATMUL_NATIVE_FAMILIES_NATIVE_F16_KEY_DOCS_HPP

#include "lowoha_operators/matmul/matmul_native/brgemm/families/f16/f16_keys.hpp"
#include "matmul_native/native_key_docs.hpp"

namespace native_brgemm_test {
namespace key_docs {

using zendnnl::lowoha::matmul::native::native_f16_params_t;
using zendnnl::lowoha::matmul::native::native_kernel_kind_t;

/// The docs of the f16 table's keys (kNativeF16Keys), in its order: the
/// families of the F16 module, whose F16_PH plans read the key (an f16
/// weight takes F16_PH where the registry has it).
inline constexpr key_doc_t kNativeF16KeyDocs[] = {
        {"f16_wide_min_m",
                family_bit(native_kernel_kind_t::f16)
                        | family_bit(native_kernel_kind_t::f16_ph),
                true, false, "192",
                &part_value<&hp_t::f16, &native_f16_params_t::wide_min_m>},
};

} // namespace key_docs
} // namespace native_brgemm_test

#endif // MATMUL_NATIVE_FAMILIES_NATIVE_F16_KEY_DOCS_HPP
