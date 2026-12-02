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

#ifndef MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_FAMILY_TRAITS_HPP
#define MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_FAMILY_TRAITS_HPP

#include <cstddef>
#include <iterator>
#include <utility>

#include "lowoha_operators/matmul/matmul_native/brgemm/families/bf16/bf16_traits.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_exec_traits.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"

// Every family's native_family_exec_traits, without the families' execution
// code: the partition and the planner read them.  The fold below runs over
// the kinds by their index in kNativeFamilies, never reading its entries.

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

template <>
struct native_family_exec_traits<native_kernel_kind_t::int8>
    : native_family_exec_defaults {};
template <>
struct native_family_exec_traits<native_kernel_kind_t::f32>
    : native_family_exec_defaults {};
template <>
struct native_family_exec_traits<native_kernel_kind_t::int4>
    : native_family_exec_defaults {};
template <>
struct native_family_exec_traits<native_kernel_kind_t::f16>
    : native_family_exec_defaults {};
template <>
struct native_family_exec_traits<native_kernel_kind_t::f16_ph>
    : native_family_exec_defaults {};

template <size_t... I>
constexpr bool native_row_groups_any_shape_of(
        native_kernel_kind_t kind, std::index_sequence<I...>) {
    return ((kind == static_cast<native_kernel_kind_t>(I)
                    && native_family_exec_traits<static_cast<
                            native_kernel_kind_t>(I)>::row_groups_any_shape)
            || ...);
}

/// The partition's row groups of a plan of family kind take any team and
/// any column count (native_family_exec_traits<kind>): a compare of kind
/// with the families that set it, no table read on the path of a call.
constexpr bool native_row_groups_any_shape(native_kernel_kind_t kind) {
    return native_row_groups_any_shape_of(
            kind, std::make_index_sequence<std::size(kNativeFamilies)> {});
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_FAMILY_TRAITS_HPP
