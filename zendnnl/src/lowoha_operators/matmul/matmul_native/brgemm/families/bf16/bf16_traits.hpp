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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_BF16_BF16_TRAITS_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_BF16_BF16_TRAITS_HPP

#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_exec_traits.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// BF16 row groups of any team and column count, in the partition and in
/// the planner.
template <>
struct native_family_exec_traits<native_kernel_kind_t::bf16> {
    static constexpr bool row_groups_any_shape = true;
};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_BF16_BF16_TRAITS_HPP
