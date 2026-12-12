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

/// The planner's output for a call: the call plan, which holds every value
/// the call's unit queue and its threads read (its settings resolved and the
/// machine's facts), and the queue it plans.  The engine runs a queue and
/// reads nothing else: no setting, no machine fact.

#ifndef ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_GMM_PLAN_HPP
#define ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_GMM_PLAN_HPP

#include <algorithm>
#include <cstdint>

#include "lowoha_operators/matmul/group_matmul/common/grp_matmul_constants.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/gmm_types.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace ntile_flat_parallel {
namespace planner {

/// The machine facts a plan reads: group matmul's machine view at run time
/// (planner::runtime_machine), any values in a plan dump or a test.
struct gmm_machine_t {
    /// Cores of one L3 domain; 0 when unknown.
    int l3_cores = 0;
};

/// What planning a call's unit queue reads.
struct gmm_call_plan_t {
    /// The call's phase, which sets its units per thread and their order.
    bool prompt = false;
    /// Its units sweep runs of blocks against L2-sized column chunks: when
    /// its busiest expert has more than `sweep_rows` rows.
    bool sweep = false;
    /// The units the queue aims for over the call.
    int target = 0;
    /// The threads the call asks for.
    int threads = 0;
    /// A group's cost: rows + cost_wei_mult * weight bytes per element.
    double cost_wei_mult = 16.0;
    /// A sweep chunk's columns: their weights fit `l2_budget` bytes beside
    /// `chunk_rows` source rows.
    int chunk_rows = kDecodeMaxM;
    int64_t l2_budget = 0;
    /// A sweeping queue alternates its heaviest and lightest units.
    bool heavy_light = true;
    unit_order order = unit_order::automatic;
    /// Cores of one L3 domain (0: unknown): when a decode call's threads run
    /// their own units first, and which threads a shared unit's helpers
    /// prefer.
    int l3_cores = 0;
    /// A call that does not sweep shares its units' columns when their
    /// weights come to `share_mib` MiB per thread, in at most `share_chunks`
    /// chunks of at least `share_min_steps` kernel calls.
    double share_mib = 4.0;
    int share_chunks = 4;
    int share_min_steps = 2;
    /// The settings the tuning file's entry and a config clause gave, and
    /// the entry's id (the plan line's `source=` and `cfg=`).
    uint32_t from_file = 0;
    uint32_t from_env = 0;
    const char *file_entry = nullptr;
};

/// A call's unit queue and how its units sweep their columns.
struct queue_t {
    bool prompt = false;
    bool sweep = false;
    int n13 = 0; // W13 units, ahead of the W2 units
    int n_units = 0;
    int num_runs = 0;
    int chunk13 = 0;
    int chunk2 = 0;
    unit_order order = unit_order::automatic;
    /// Its units run in chunks of their columns, at most `share_chunks` a
    /// unit of at least `share_min_steps` kernel calls each, which the
    /// threads left without units take from the units still running.
    bool shared = false;
    int share_chunks = 1;
    int share_min_steps = 2;
    /// Cores of one L3 domain, from the call plan.
    int l3_cores = 0;
    /// The test pin of own units first (-1 none), read once when planned: every
    /// thread of the call decides the same.
    int own_pin = -1;
};

/// The columns of each chunk of a shared unit of `width` columns cut into at
/// most `chunks`: whole kernel calls of `step` columns, at least `min_steps`
/// but the last, which may be fewer.  A unit of `min_steps` kernel calls or
/// fewer is one chunk.
inline int share_cols(const int width, const int step, const int chunks,
        const int min_steps = 2) {
    const int part = ((width + chunks - 1) / chunks + step - 1) / step * step;
    return std::min(width, std::max(min_steps * step, part));
}

} // namespace planner
} // namespace ntile_flat_parallel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_GMM_PLAN_HPP
