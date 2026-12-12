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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_GGML_Q4_K_Q4_K_PLAN_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_GGML_Q4_K_Q4_K_PLAN_HPP

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_family_plan.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The batches of the groups of a Q4_K plan (q4_k_l1_pct), and the copy of
/// the INT8 source.
void native_q4_k_fields(const native_plan_ctx_t &c, native_plan_t &q);

/// The cost model's plan for a Q4_K plan: M blocks of a single row block
/// whose slice does not divide its column tiles over the threads
/// (cm_q4_k_min_m), then the K passes of one group over K.
native_plan_t native_q4_k_model_plan(
        const native_plan_ctx_t &ctx, const native_plan_t &q);

/// native_int8_tile_misfit of a plan of the INT4 kernels for a Q4_K weight.
const char *native_q4_k_validate(
        const native_plan_t &q, const native_problem_t &p);

/// The Q4_K row of the family table, on the INT8 tile's and the INT4
/// kernels; the plan line takes the INT4 kernels' row's fields.
constexpr native_family_plan_t native_q4_k_family_plan() {
    native_family_plan_t f
            = native_int8_tile_family_plan(native_kernel_kind_t::int4);
    f.name = "q4_k";
    f.fields = &native_q4_k_fields;
    f.model_plan = &native_q4_k_model_plan;
    f.validate = &native_q4_k_validate;
    return f;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_GGML_Q4_K_Q4_K_PLAN_HPP
