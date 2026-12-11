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

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int4/int4_plan.hpp"

#include <algorithm>
#include <cstdio>
#include <string>

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_s4_plan.hpp"

#include "lowoha_operators/matmul/matmul_native/common/native_numerics.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

void native_int4_fields(const native_plan_ctx_t &c, native_plan_t &q) {
    native_int8_s4_fields(c, q, c.hp.int4.l1_pct);
}

native_plan_t native_int4_model_plan(
        const native_plan_ctx_t &ctx, const native_plan_t &q) {
    return native_int8_s4_model_plan(ctx, q, ctx.hp.int4.cm_min_m);
}

const char *native_int4_validate(
        const native_plan_t &q, const native_problem_t &p) {
    return native_int8_tile_misfit(q, p,
            "no INT4 kernel for the rows per call at an allowed width (the "
            "kernels of one group over K, or the group kernels)");
}

void native_int4_plan_line_tile(
        const native_plan_line_t &l, const native_plan_t &q, std::string &out) {
    native_int8_plan_line_head(l, q, out);
    char text[kNativePlanLineFieldChars];
    std::snprintf(text, sizeof(text), " wei=%s gs=%d order=%s pass_budget=%lld",
            native_format(l.wei_dt).name, l.K / std::max(1, l.decision.groups),
            l.decision.order == native_int8_order_t::fused ? "fused"
                                                           : "reference",
            static_cast<long long>(q.int8.pass_budget));
    out += text;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
