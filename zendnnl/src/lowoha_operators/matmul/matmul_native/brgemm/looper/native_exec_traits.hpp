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

#ifndef MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_EXEC_TRAITS_HPP
#define MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_EXEC_TRAITS_HPP

#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// What the core takes from a family of kernels at compile time,
/// specialized for every kind: by a family that sets a member in its module
/// (families/<type>/<type>_traits.hpp), by native_family_traits.hpp from
/// native_family_exec_defaults for the others, so a TU that reads the
/// traits of a kind whose specialization it does not see fails to build.
/// row_groups_any_shape: the partition's row groups take any team and any
/// column count, which the planner reads too (native_row_groups_any_shape).
template <native_kernel_kind_t K>
struct native_family_exec_traits;

/// The traits of a family that sets none.
struct native_family_exec_defaults {
    static constexpr bool row_groups_any_shape = false;
};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_EXEC_TRAITS_HPP
