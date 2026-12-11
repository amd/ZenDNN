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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_S4_PLAN_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_S4_PLAN_HPP

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_family_plan.hpp"

// The rules of the INT8 tile over a weight stored as s4 (the INT4 kernels),
// which each family that plans such a weight (int4, and the GGML formats
// stored as s4) calls with the values of its own keys.

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The batches of the groups of an s4 plan and the copy of the INT8 source:
/// up to decode_m rows, the share of L1 the batches take is l1_pct, or at -1
/// 50 where the weight fits the L2 caches of the plan's threads and the
/// source rows of its row block fit one L2, else 125 (int4_l1_pct of int4).
void native_int8_s4_fields(
        const native_plan_ctx_t &c, native_plan_t &q, int l1_pct);

/// The cost model's plan for an s4 plan: the M blocks of a single row block
/// of cm_min_m rows or more whose slice does not divide its column tiles over
/// the threads (0: no such rule; cm_int4_min_m of int4), then the K passes of
/// one group over K.
native_plan_t native_int8_s4_model_plan(
        const native_plan_ctx_t &ctx, const native_plan_t &q, int cm_min_m);

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_S4_PLAN_HPP
