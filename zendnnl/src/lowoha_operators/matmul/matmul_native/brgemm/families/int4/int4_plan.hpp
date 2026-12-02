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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_INT4_INT4_PLAN_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_INT4_INT4_PLAN_HPP

#include <string>

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_family_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_plan_line.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The batches of the groups of an s4 plan (int4_l1_pct), and the copy of
/// the INT8 source.
void native_int4_fields(const native_plan_ctx_t &c, native_plan_t &q);

/// The cost model's plan for an s4 plan: M blocks of a single row block
/// whose slice does not divide its column tiles over the threads
/// (cm_int4_min_m), then the K passes of one group over K.
native_plan_t native_int4_model_plan(
        const native_plan_ctx_t &ctx, const native_plan_t &q);

/// The plan-line fields of an s4 plan: native_int8_plan_line_head, then the
/// weight's format, its group size, the order of the group finish and the
/// pass budget.
void native_int4_plan_line_tile(
        const native_plan_line_t &l, const native_plan_t &q, std::string &out);

/// native_int8_tile_misfit of a plan of the INT4 kernels.
const char *native_int4_validate(
        const native_plan_t &q, const native_problem_t &p);

/// The INT4 row of the family table, on the INT8 tile's.
constexpr native_family_plan_t native_int4_family_plan() {
    native_family_plan_t f
            = native_int8_tile_family_plan(native_kernel_kind_t::int4);
    f.fields = &native_int4_fields;
    f.model_plan = &native_int4_model_plan;
    f.validate = &native_int4_validate;
    f.plan_line_tile = &native_int4_plan_line_tile;
    return f;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_INT4_INT4_PLAN_HPP
