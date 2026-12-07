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

#ifndef MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_PASSES_HPP
#define MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_PASSES_HPP

#include <cstdint>
#include <limits>

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_family_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"

// The K passes of the rules: the L1 pass, the passes by the weight's fit.
// Planning code only.

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// Whether a tile of mb rows of q takes the L1 pass: one of 2 * rows ..
/// l1_pass_max_mb rows, or the single row block of a plan of at most
/// decode_m rows.
bool native_l1_pass_rows(
        const native_plan_t &q, const heuristic_params_t &hp, int rows, int mb);

/// K steps of one K pass of the single row block of mb rows by the weight's
/// fit, or 0 for a pass of the l1_pct share of L1: a weight that fits three
/// quarters of an L3 domain, or no L3.  A weight that fits the L3 of the
/// domains of a team of team threads (dt to a domain) takes passes whose mb
/// source rows of esz bytes an element take a quarter of L2; a larger one
/// passes of a B slab of slab_cols columns of an eighth of L2.
int64_t native_fit_pass_k(const native_problem_t &p, const UarchParams &uarch,
        int team, int dt, int mb, int esz, int slab_cols);

/// Whether the L1 pass of l1 K steps (native_fit_pass_k gave fit 0) of the tile
/// of q, or the equal passes of equal K steps it would take, are below
/// kTallPassWords for its single row block: the block keeps all of K.
bool native_short_tall_pass(const native_problem_t &p, const native_plan_t &q,
        const heuristic_params_t &hp, int64_t fit, int64_t l1, int64_t equal);

/// The L2 caches the workers of the plan q use, one a physical core they
/// run on, whose SMT siblings share its L2.  The workers are the first
/// q.threads threads of the team of team threads: where hp gives the cores
/// of the team's places (heuristic_params_t::place_cores), those of the
/// places the workers are bound to (native_places_threads_cores); else
/// those of the cores the team runs on (native_machine_t::physical_cores)
/// native_team_threads_cores gives them.
int native_plan_l2_caches(const native_plan_t &q, const native_machine_t &m,
        int team, const heuristic_params_t &hp);

/// Whether the tile of q is a decode block of the rule of l1_pct -1: the
/// single row block of at most l1_pass_max_mb rows and of more than two
/// calls of the tallest kernels, whose later calls read each pass's slab
/// again, of a weight of several K values a word (BF16 pairs, INT8 quads).
bool native_decode_pass_block(const native_problem_t &p, const native_plan_t &q,
        const heuristic_params_t &hp);

/// The form of the rule at l1_pct -1 of an L1 pass (native_l1_pass_pct).
enum class native_l1_rule_t : uint8_t {
    /// The passes of the families of rows calls: a weight that does not fit
    /// the L2 caches of the plan's threads takes kL1StreamPct in a block of
    /// more than kStreamPassCalls calls of the tallest kernels where the L3
    /// domain is not wide; one that fits them takes kL1FitPct where the
    /// slabs of the busiest L2 fit it.
    rows_stream,
    /// The INT8 pass: a weight that fits the L2 caches of the plan's threads
    /// takes kL1FitPct whatever the slabs of the busiest L2.
    int8_fit,
};

/// The l1_pct share of the L1 pass of the tile of q, whose B slab takes
/// slab_cols columns, or by the rule at -1 of its form (kL1FitPct,
/// kL1StreamPct, kL1SharePct).
int native_l1_pass_pct(const native_plan_ctx_t &c, const native_plan_t &q,
        int slab_cols, native_l1_rule_t rule);

/// The L1 pass of native_rows_k_passes, as a family sets it.
struct native_rows_passes_t {
    /// A call of more rows keeps the passes of the L2 rule.
    int l1_max_m = std::numeric_limits<int>::max();
    /// The block takes the L1 pass whatever l1_pass, l1_max_m and its rows.
    bool l1_always = false;
    /// The share of L1 of the pass where the l1_pct key is at its rule (-1
    /// or 0); 0: native_l1_pass_pct.
    int l1_pct = 0;
};

/// The K passes of a plan of rows calls without a pinned kc, from kc K: of
/// the bf16_l2_pct share of L2 for one B slab (kc_split), and the L1 pass of
/// a block of a few row calls (o).
void native_rows_k_passes(const native_plan_ctx_t &c, native_plan_t &q,
        const native_rows_passes_t &o);

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_PASSES_HPP
