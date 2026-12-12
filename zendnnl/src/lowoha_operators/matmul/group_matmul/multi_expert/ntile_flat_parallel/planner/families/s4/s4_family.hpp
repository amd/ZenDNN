/*******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *******************************************************************************/

/// The s4 planner family: W4A8, per-group s4 weights over s8 rows, on the
/// same dot products as s8, whose row it starts from.

#ifndef ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_FAMILIES_S4_HPP
#define ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_FAMILIES_S4_HPP

#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/families/s8/s8_family.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace ntile_flat_parallel {
namespace planner {

constexpr gmm_family_t s4_family() {
    gmm_family_t f = s8_family();
    f.name = "s4";
    f.builds_on = "s8";
    return f;
}

} // namespace planner
} // namespace ntile_flat_parallel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_FAMILIES_S4_HPP
