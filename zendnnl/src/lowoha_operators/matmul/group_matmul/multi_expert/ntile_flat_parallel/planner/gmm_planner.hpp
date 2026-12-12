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

/// N-tile flat parallel's planner: a call's problem, settings and machine
/// facts in, its call plan and unit queue out.  How a call is cut, ordered
/// and shared is decided here, by the core rules below and the format's
/// family hooks (planner/families/), from the values the call plan holds; the
/// engine runs the queue, deciding only which thread takes which unit.
/// Planning is pure: the same problem, settings and machine facts
/// give the same plan, so a plan dump or a test can plan without running.

#ifndef ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_GMM_PLANNER_HPP
#define ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_GMM_PLANNER_HPP

#include <cstddef>
#include <cstdint>
#include <string>

#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/engine/scratch.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/ntile_flat_parallel_config.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/gmm_plan.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/gmm_problem.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/tile/nr32_tile.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace ntile_flat_parallel {
namespace planner {

/// The machine facts of this machine, from group matmul's machine view.
gmm_machine_t runtime_machine();

/// The call plan of `p` with settings `s` on machine `m`; `l2_budget` is the
/// L2 bytes its weights' plans were sized with.
gmm_call_plan_t plan_call(const gmm_problem_t &p, const call_settings &s,
        int64_t l2_budget, const gmm_machine_t &m);

/// Plans the unit queue of a call `p` of `n` experts whose `rows[e]` rows
/// start at `S.offset[e]`: each expert's rows in blocks of at most
/// kDecodeMaxM rows, so an expert of a decode call is one block and one run.
/// A sweeping call's units (by default a prompt call's) each cover a run of
/// an expert's blocks and sweep them against one L2-sized chunk of columns at
/// a time, so a unit streams each of its weights once.  A W2 unit waits only
/// for its runs' W13 units.  The unit queue: every W13 unit, then (with `p2`)
/// every W2 unit, heaviest group first, with a sweeping call's taking turns
/// from both ends of each projection's units.  A call that does not sweep
/// shares its units when its weights come to the call plan's `share_mib` MiB
/// per thread.  `K13` and `K2` are the projections' K, `es` their source
/// bytes per element and `wei_bytes` their weight bytes per element.  Writes
/// the queue's blocks, groups, runs and units into `S`; the engine's
/// `prepare_queue` sets up the state its threads share.
queue_t plan_queue(detail::scratch_t &S, const int *rows, int n,
        const gmm_problem_t &p, const gmm_call_plan_t &c,
        const nr32::tile_plan &p13, int K13, const nr32::tile_plan *p2, int K2,
        size_t es, float wei_bytes);

/// Whether a decode call's team of `team` threads runs each thread's own
/// units first: when it has more threads than one L3 has cores, so that it
/// spans several L3s as far as the team size shows, where a call repeated
/// with the same plan then finds each unit's weights in the L3 that read
/// them last.  A smaller team takes units in queue order, which stays
/// balanced when one of its cores runs slow; the rule reads only the team
/// size, so a small team spread over several L3s takes queue order, and a
/// team of SMT threads on one L3 with more threads than its cores, its own
/// units; `test_api::s_ntile_flat_parallel_own_units_override`, read once when
/// the queue is planned (`queue_t::own_pin`), pins the rule.
/// A prompt call takes queue order.  The queue's `order` replaces both.  The
/// engine asks with the team its region has.
bool own_units_first(int team, const queue_t &q);

/// The threads of a team of `team` that share an L3, taking the team's
/// threads as bound to the cores in order, as vLLM and `OMP_PROC_BIND` bind
/// them: one L3 domain's `l3_cores` cores, at most the team.  Only the order
/// a shared queue's threads help in reads it.
int l3_team_size(int team, int l3_cores);

/// The plan line of a call: its problem, the queue it planned and where its
/// settings came from, as `[GRP_MATMUL.NTILE_FLAT_PARALLEL.PLAN]` logs it
/// at verbose level.
std::string plan_line(const gmm_problem_t &p, const gmm_call_plan_t &c,
        const queue_t &q, const call_knobs &k);

} // namespace planner
} // namespace ntile_flat_parallel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_GMM_PLANNER_HPP
