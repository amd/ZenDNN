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

/// The small types the planner, its settings and the fronts share.

#ifndef ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_GMM_TYPES_HPP
#define ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_GMM_TYPES_HPP

#include <cstdint>

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace ntile_flat_parallel {

/// The API a call came through.
enum class api_kind : uint8_t { routed, grouped };

/// Which units a decode call's threads take first: `automatic` runs each
/// thread's own units first when the team spans several L3 domains, `queue`
/// takes queue order, `own` always runs its own units first.
enum class unit_order : uint8_t { automatic, queue, own };

/// A setting with a machine-derived default.
enum class switch3 : uint8_t { automatic, off, on };

} // namespace ntile_flat_parallel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_GMM_TYPES_HPP
