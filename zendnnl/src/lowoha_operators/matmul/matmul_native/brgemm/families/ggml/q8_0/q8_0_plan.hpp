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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_GGML_Q8_0_Q8_0_PLAN_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_GGML_Q8_0_Q8_0_PLAN_HPP

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_family_plan.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The Q8_0 row of the family table, on the INT8 tile and the INT8 kernels:
/// the hooks of the INT8 row, which plan an s8 weight's per-group and
/// per-channel calls; the plan line takes the INT8 kernels' row's fields.
/// The family has no keys yet.
constexpr native_family_plan_t native_q8_0_family_plan() {
    native_family_plan_t f = native_int8_family_plan();
    f.name = "q8_0";
    f.plan_line_tile = nullptr;
    return f;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_GGML_Q8_0_Q8_0_PLAN_HPP
