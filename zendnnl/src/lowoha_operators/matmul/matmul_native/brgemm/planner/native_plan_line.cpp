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

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_plan_line.hpp"

#include <cstdio>

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_family_plan.hpp"

#include "lowoha_operators/matmul/matmul_native/common/native_numerics.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

std::string native_plan_line_pass_fields(
        const native_plan_line_t &l, const native_plan_t &q) {
    std::string out;
    const native_family_plan_t &fam = native_kernel_family_plan(q.kind);
    if (fam.plan_line_pass != nullptr) fam.plan_line_pass(l, q, out);
    return out;
}

std::string native_plan_line_tile_fields(
        const native_plan_line_t &l, const native_plan_t &q) {
    std::string out;
    const native_family_plan_t &fam = native_kernel_family_plan(q.kind);
    if (fam.plan_line_tile != nullptr) fam.plan_line_tile(l, q, out);
    return out;
}

void native_rows_plan_line_pass(
        const native_plan_line_t &, const native_plan_t &q, std::string &out) {
    char text[kNativePlanLineFieldChars];
    std::snprintf(text, sizeof(text), " kc=%d", q.kc);
    out += text;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
