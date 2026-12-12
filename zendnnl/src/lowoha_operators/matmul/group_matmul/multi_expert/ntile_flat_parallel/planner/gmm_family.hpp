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

/// Planner families: the rules a format's plans take where they differ from
/// the core planner's.  Each format of formats/formats.hpp has one family, in
/// planner/families/<family>/, listed in the same order by
/// planner/families/gmm_families.hpp.  A family is a row of hooks at the core
/// planner's decision points; a null hook takes the core rule below, so a new
/// family plans as the core does until it sets a hook.  A family that builds
/// on another starts from that family's row and overrides what differs.
///
/// Values belong in settings (ntile_flat_parallel_config.hpp), which a
/// config clause or a tuning entry scopes to a dtype; a hook is for a rule
/// that differs by dtype.  Hooks run while a call is planned, never per unit
/// or per tile.

#ifndef ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_GMM_FAMILY_HPP
#define ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_GMM_FAMILY_HPP

#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/gmm_plan.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/gmm_problem.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace ntile_flat_parallel {
namespace planner {

/// What a hook reads: the call's problem and call plan, and its weights'
/// bytes per element.
struct gmm_family_ctx {
    const gmm_problem_t &p;
    const gmm_call_plan_t &c;
    float wei_bytes;
};

struct gmm_family_t {
    /// The family's name: its format's name.
    const char *name;
    /// The family whose row this one starts from, or null.
    const char *builds_on;
    /// A group of `rows` rows' cost in the queue's balance, which splits the
    /// call's units between groups in proportion to it.
    double (*group_cost)(const gmm_family_ctx &, int rows);
    /// The L2 bytes one weight column of `K` elements takes in a sweep chunk.
    double (*chunk_col_bytes)(const gmm_family_ctx &, int K);
};

/// The core rules a null hook takes.

/// The weight streamed against the rows computed: rows + cost_wei_mult *
/// weight bytes per element.
inline double core_group_cost(const gmm_family_ctx &x, const int rows) {
    return x.c.cost_wei_mult * x.wei_bytes + rows;
}

/// A column's weights and its 4-byte scale or sum.
inline double core_chunk_col_bytes(const gmm_family_ctx &x, const int K) {
    return K * x.wei_bytes + 4.0;
}

inline double group_cost(
        const gmm_family_t &f, const gmm_family_ctx &x, const int rows) {
    return f.group_cost != nullptr ? f.group_cost(x, rows)
                                   : core_group_cost(x, rows);
}

inline double chunk_col_bytes(
        const gmm_family_t &f, const gmm_family_ctx &x, const int K) {
    return f.chunk_col_bytes != nullptr ? f.chunk_col_bytes(x, K)
                                        : core_chunk_col_bytes(x, K);
}

} // namespace planner
} // namespace ntile_flat_parallel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_GMM_FAMILY_HPP
