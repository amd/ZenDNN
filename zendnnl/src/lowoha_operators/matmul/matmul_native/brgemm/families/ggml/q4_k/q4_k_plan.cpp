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

#include "lowoha_operators/matmul/matmul_native/brgemm/families/ggml/q4_k/q4_k_plan.hpp"

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_s4_plan.hpp"

#include "lowoha_operators/matmul/matmul_native/common/native_numerics.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

void native_q4_k_fields(const native_plan_ctx_t &c, native_plan_t &q) {
    native_int8_s4_fields(c, q, c.hp.q4_k.l1_pct);
}

native_plan_t native_q4_k_model_plan(
        const native_plan_ctx_t &ctx, const native_plan_t &q) {
    return native_int8_s4_model_plan(ctx, q, ctx.hp.q4_k.cm_min_m);
}

const char *native_q4_k_validate(
        const native_plan_t &q, const native_problem_t &p) {
    return native_int8_tile_misfit(q, p,
            "no INT4 kernel for the rows per call at an allowed width (the "
            "kernels of one group over K, or the group kernels)");
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
