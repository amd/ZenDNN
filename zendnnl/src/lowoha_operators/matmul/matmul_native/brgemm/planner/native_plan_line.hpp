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

#ifndef MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_PLAN_LINE_HPP
#define MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_PLAN_LINE_HPP

#include <string>

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_int8_scheme.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// What a call that ran gives the family fields of its
/// [MATMUL.NATIVE_BRGEMM] line besides its plan.
struct native_plan_line_t {
    int K = 0; ///< the call's
    data_type_t wei_dt = data_type_t::none;
    /// The call's INT8 decision, of an s8 or s4 weight.
    native_int8_decision_t decision;
    bool direct = false; ///< the INT8 kernels store the destination
    bool bias_in_dequant = false; ///< the INT8 dequantization takes the bias
    /// The call quantizes a bf16 / f32 source, and where it did
    /// (native_int8_dq_t).
    bool quantizes = false;
    native_int8_dq_t dq = native_int8_dq_t::separate;
};

/// Room for the text of one snprintf of a plan-line hook; the longest names a
/// weight format, a group size, an order and a 64-bit budget.
inline constexpr int kNativePlanLineFieldChars = 128;

/// The plan-line fields of the family of plan q's kernels after mb (its K
/// pass: native_family_plan_t::plan_line_pass); "" for none.
std::string native_plan_line_pass_fields(
        const native_plan_line_t &l, const native_plan_t &q);

/// The plan-line fields of the family of plan q's kernels after the
/// traversal and superblocks (its tile: native_family_plan_t::
/// plan_line_tile); "" for none.
std::string native_plan_line_tile_fields(
        const native_plan_line_t &l, const native_plan_t &q);

/// The plan-line fields of the K pass of a plan of rows calls: kc.
void native_rows_plan_line_pass(
        const native_plan_line_t &l, const native_plan_t &q, std::string &out);

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_PLAN_LINE_HPP
