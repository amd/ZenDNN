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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_F16_F16_PLAN_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_F16_F16_PLAN_HPP

#include <string>

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_family_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_plan_line.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The widest tile of an F16_PH plan without a pinned nr: one packed block,
/// or two where N is whole slabs and the auto rule or f16_wide_min_m allows.
/// The two-block tile shares each source broadcast.
int native_f16_ph_tile_cols(const native_plan_ctx_t &c);

/// Takes back the wide tiles of the automatic rule from a plan whose grid
/// the makespan rule, the schedule or a pin left unbalanced or illegal:
/// the call is planned again with narrow tiles (f16_wide_min_m above any M).
bool native_f16_ph_narrow_tiles(const native_plan_ctx_t &c,
        const native_plan_t &q, heuristic_params_t &narrow);

/// The plan-line fields of the K pass of an F16 or F16_PH plan: kc and the
/// kernels, the widening F16 ones or F16_PH.
void native_f16_plan_line_pass(
        const native_plan_line_t &l, const native_plan_t &q, std::string &out);

/// Whether the build has the F16_PH GEMV kernels
/// (ZENDNNL_NATIVE_F16_PH_KERNELS builds them with the F16_PH tiles or not at
/// all).
bool native_f16_ph_gemv_kernels();

/// The F16 row of the family table (the widening F16 kernels).
constexpr native_family_plan_t native_f16_family_plan() {
    native_family_plan_t f
            = native_rows_family_plan(native_kernel_kind_t::f16, false,
                    {"no F16 kernel for every row count 1 .. mr at nr",
                            "kc is below 1", nullptr});
    f.plan_line_pass = &native_f16_plan_line_pass;
    return f;
}

/// The F16_PH row of the family table.
constexpr native_family_plan_t native_f16_ph_family_plan() {
    native_family_plan_t f
            = native_rows_family_plan(native_kernel_kind_t::f16_ph, true,
                    {"no F16_PH kernel for every row count 1 .. mr at nr",
                            "kc is below 1",
                            "kc is below K and not a whole number of F16_PH "
                            "blocks"});
    f.tile_cols = &native_f16_ph_tile_cols;
    f.narrow_tiles = &native_f16_ph_narrow_tiles;
    f.gemv_kernels = &native_f16_ph_gemv_kernels;
    f.plan_line_pass = &native_f16_plan_line_pass;
    return f;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_F16_F16_PLAN_HPP
