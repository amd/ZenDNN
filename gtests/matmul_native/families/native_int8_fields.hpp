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

#ifndef MATMUL_NATIVE_FAMILIES_NATIVE_INT8_FIELDS_HPP
#define MATMUL_NATIVE_FAMILIES_NATIVE_INT8_FIELDS_HPP

#include <sstream>
#include <string>
#include <tuple>

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_plan_fields.hpp"

namespace native_brgemm_test {

/// The INT8 tile's fields of a plan that the planner sets (every member of
/// native_int8_plan_t but paired_wider, which native_paired_plan sets), as
/// one tuple: a further field joins it here, and every test that compares
/// or prints the INT8 fields takes it.
inline auto int8_planned_fields(
        const zendnnl::lowoha::matmul::native::native_int8_plan_t &f) {
    return std::tie(f.rows_nv1, f.rows_nv2, f.cw_mask, f.wide_rows, f.src_u8,
            f.pass_budget, f.pass_quads, f.direct_store, f.bias_in_dequant,
            f.scheme, f.dq);
}

/// Whether the INT8 tile's fields the planner sets are equal.
inline bool same_int8_fields(
        const zendnnl::lowoha::matmul::native::native_int8_plan_t &a,
        const zendnnl::lowoha::matmul::native::native_int8_plan_t &b) {
    return int8_planned_fields(a) == int8_planned_fields(b);
}

/// The values of the INT8 tile's fields the planner sets, in the order of
/// int8_planned_fields.
inline std::string int8_fields_text(
        const zendnnl::lowoha::matmul::native::native_int8_plan_t &f) {
    std::ostringstream os;
    std::apply([&os](const auto &...v) {
        ((os << ' ' << static_cast<long long>(v)), ...);
    }, int8_planned_fields(f));
    return os.str();
}

} // namespace native_brgemm_test

#endif // MATMUL_NATIVE_FAMILIES_NATIVE_INT8_FIELDS_HPP
