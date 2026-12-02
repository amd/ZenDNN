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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_F32_F32_PLAN_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_F32_F32_PLAN_HPP

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_family_plan.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The FP32 row of the family table: the core's row of rows calls with
/// alias rows.
constexpr native_family_plan_t native_f32_family_plan() {
    return native_rows_family_plan(native_kernel_kind_t::f32, true,
            {"no FP32 kernel for every row count 1 .. mr at nr",
                    "kc is below 1", nullptr});
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_F32_F32_PLAN_HPP
