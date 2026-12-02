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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_INT4_INT4_TILE_PLAN_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_INT4_INT4_TILE_PLAN_HPP

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// Quads per K pass of the one group (group_quads quads) of an s4 tile cw
/// columns wide and rows tall, max_mr rows per call: the whole group while
/// the tile takes one row call or the group's slab and one call's source
/// rows fit the pass budget of the plan; else equal passes of whole octets
/// within it, so every row call after the first reads a pass's slab again.
int native_int4_pass_quads(
        const native_plan_t &p, int group_quads, int cw, int rows, int max_mr);

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_INT4_INT4_TILE_PLAN_HPP
