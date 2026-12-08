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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_BF16_BF16_PLAN_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_BF16_BF16_PLAN_HPP

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_family_plan.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The K passes of a BF16 plan: those of the rows calls, the L1 pass only up
/// to decode_m rows: a larger call's few-row blocks come from the makespan
/// rule and keep a single pass (and the direct store) instead of the L1
/// passes.
void native_bf16_k_passes(const native_plan_ctx_t &c, native_plan_t &q);

/// The terms of the automatic schedule of a BF16 plan: those of the rows
/// calls, and a small weight.
native_schedule_terms_t native_bf16_schedule_terms(
        const native_plan_ctx_t &c, const native_plan_t &q);

/// The BF16 rules of the automatic schedule after the blocks rule: the
/// blocks of a mid-sized slice, the row groups of a team that is not a
/// multiple of the domain, the blocks of a vocabulary projection; whether
/// the plan takes the narrow blocks.
bool native_bf16_schedule(const native_plan_ctx_t &c, native_plan_t &q,
        const native_auto_schedule_t &s);

/// The traversal and the superblocks of a BF16 slice.
void native_bf16_shape(
        const native_plan_ctx_t &c, native_plan_t &q, bool narrow_blocks);

/// The plan of BF16 tiles of 64 or 128 columns in place of q (the narrow-N
/// rule).
bool native_bf16_refine(const native_plan_ctx_t &c, native_plan_t &q);

/// The cost model's plan for a BF16 plan: native_rows_model_plan with the K
/// bound of the M blocks of long weight streams; with fewer column tiles than
/// threads, the rows per call of the short-rows rule.
native_plan_t native_bf16_model_plan(
        const native_plan_ctx_t &ctx, const native_plan_t &q);

/// The BF16 row of the family table.
constexpr native_family_plan_t native_bf16_family_plan() {
    native_family_plan_t f = native_rows_family_plan(native_kernel_kind_t::bf16,
            true,
            {"no BF16 kernel for every row count 1 .. mr at nr",
                    "kc is below K and not an even number of at least 2",
                    nullptr});
    f.k_passes = &native_bf16_k_passes;
    f.schedule_terms = &native_bf16_schedule_terms;
    f.schedule = &native_bf16_schedule;
    f.domain_groups_by_rules = true;
    f.shape = &native_bf16_shape;
    f.refine = &native_bf16_refine;
    f.model_plan = &native_bf16_model_plan;
    return f;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_BF16_BF16_PLAN_HPP
