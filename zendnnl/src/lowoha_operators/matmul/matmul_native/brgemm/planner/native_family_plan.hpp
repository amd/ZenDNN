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

#ifndef MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_FAMILY_PLAN_HPP
#define MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_FAMILY_PLAN_HPP

#include <string>

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_machine.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_plan_line.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"

// The planner's family hooks: planning code only (the planner, its family
// modules and the cost model), never a TU of the looper or the kernels.

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// Rows per call of the tallest kernels; also the INT8 tile's per-row stack
/// arrays.
inline constexpr int kNativeMaxCallRows = 12;

/// Columns of one pack block (kNativeLayoutPackNr): the widest tile the
/// narrowing and the makespan grid start from.  A kernel call may cover
/// more: an F16_PH call covers a slab of two blocks.
inline constexpr int kNativeMaxCallCols = 32;

/// The core's rules a parameter set turns on; a module reads its own
/// switches in its part of heuristic_params_t.
struct native_rule_switches_t {
    bool makespan = false;
    bool l1_pass = false;
    bool traffic = false;
    bool alias = false;
    bool blocks = false;
};

/// Why validate_native_plan turns away a plan of a family of rows calls.
struct native_rows_reasons_t {
    /// No kernel of the family for every row count 1 .. mr at nr.
    const char *no_kernel = nullptr;
    /// A K pass below K of other than whole K steps of the kernels.
    const char *kc = nullptr;
    /// A K pass below K of other than whole blocks, for a family whose
    /// kernels accumulate blocks (native_family_desc_t::k_block); null for
    /// another.
    const char *k_block = nullptr;
};

struct native_family_plan_t;
struct native_tile_inputs_t;
struct native_tile_terms_t;

/// The inputs of one plan of the rules, and what the rules derive from them
/// before their first step.
struct native_plan_ctx_t {
    const native_problem_t &p;
    const UarchParams &uarch;
    const heuristic_params_t &hp;
    native_machine_t machine;
    native_route_t route; ///< p.route()
    const native_route_desc_t &rd;
    /// The row of the route's family (native_family_plan).
    const native_family_plan_t &fam;
    /// A route of the INT8 tile (of the channel or the group class).
    bool int8;
    /// Bytes of a source element (of a weight element too, but for an s4
    /// weight).
    int esz;
    double wei_esz; ///< bytes of a weight element
    int threads; ///< the requested team, at most threads_cap
    native_rule_switches_t on;
    /// The units of a tile's bytes per element of K the makespan weighs up to
    /// decode_m rows; 0 above, where it weighs the multiply-adds.
    int bytes;
    int dt; ///< threads of one L3 domain (native_plan_domain_threads)
    /// The rules give row groups of any team, the last group taking the
    /// threads left (native_row_groups_any_shape of the route's family);
    /// false: groups that divide the team, the column tiles and the domain.
    bool any_team;
};

native_plan_ctx_t native_plan_ctx(const native_problem_t &p,
        const UarchParams &uarch, const heuristic_params_t &hp);

/// When the blocks rule of the automatic schedule replaces the schedule of
/// a plan: slab_over_l2, a plan whose B slab over all of K exceeds the
/// bf16_l2_pct share of L2; slice, the slice of a plan.
enum class native_blocks_when_t : uint8_t { slab_over_l2, slice };

/// What the automatic schedule takes from a family before its L3 rules.
struct native_schedule_terms_t {
    /// A weight that keeps the slice under the traffic rule and the narrow
    /// blocks.
    bool small_weight = false;
    int blocks_min_m = 0; ///< the rows from which the blocks rule applies
    native_blocks_when_t blocks_when = native_blocks_when_t::slab_over_l2;
};

/// What the automatic schedule derived before a family's rules of it: the
/// l3_pct share of an L3 domain, the domains of the team, the bytes of a
/// full domain's share of the source rows, and the family's terms.
struct native_auto_schedule_t {
    int64_t l3_share = 0;
    int domains = 0;
    int64_t share_bytes = 0;
    native_schedule_terms_t terms;
};

/// What a family adds to the core's planning steps: a row per family of
/// kernels on its engine, then a row per GGML format on the kernels of its
/// storage format.  A null member takes the core's step.
struct native_family_plan_t {
    native_kernel_kind_t kind;
    native_engine_t engine;
    /// The name of the family of a GGML format, its descriptor's; nullptr for
    /// a family of kernels, which kNativeFamilies names.
    const char *name;
    /// The tile width from which a call of the rules takes tall_rows rows;
    /// 0: tile_rows at every width.
    int tall_cols;
    /// Source rows K elements apart, a multiple of 4 KiB, share an L1 set
    /// in its calls (bf16_alias).
    bool alias_rows;
    /// The family's schedule rules weigh the row groups of an L3 domain's
    /// threads (native_domain_col_groups) they give any team, whose column
    /// tiles a group may split unevenly, and its idle rule takes only groups
    /// that divide the team, the column tiles and the domain; otherwise the
    /// domain's groups divide the column tiles and the idle rule takes any
    /// count up to those.
    bool domain_groups_by_rules;
    /// Why validate_native_plan turns away a plan of the family's rows
    /// calls; none for a family of the INT8 tile, whose validate gives its
    /// reasons.
    native_rows_reasons_t rows_reasons;
    /// The widest tile of a plan without a pinned nr; null: the pack width,
    /// at most kNativeMaxCallCols.
    int (*tile_cols)(const native_plan_ctx_t &c);
    /// Whether the rules' plan q, whose tiles the family's tile_cols chose
    /// by its automatic rule, gives them up: true, with narrow the
    /// parameters of the call that plan it again without them; null or
    /// false: q stands.  The rule decides before the makespan rule, the
    /// schedule and the pins shape the grid, so this sees the plan that runs
    /// (native_rules_plan).
    bool (*narrow_tiles)(const native_plan_ctx_t &c, const native_plan_t &q,
            heuristic_params_t &narrow);
    /// The K passes of a plan of rows calls without a pinned kc, from kc K;
    /// null: native_rows_k_passes at every M.
    void (*k_passes)(const native_plan_ctx_t &c, native_plan_t &q);
    /// The terms of the automatic schedule; null: native_rows_schedule_terms.
    native_schedule_terms_t (*schedule_terms)(
            const native_plan_ctx_t &c, const native_plan_t &q);
    /// The family's rules of the automatic schedule after its blocks rule;
    /// whether the plan takes the blocks schedule after every other rule
    /// (the narrow blocks); null: native_narrow_blocks.
    bool (*schedule)(const native_plan_ctx_t &c, native_plan_t &q,
            const native_auto_schedule_t &s);
    /// The traversal and the superblocks of the plan, after traversal takes
    /// the traversal key; null: neither changes.
    void (*shape)(
            const native_plan_ctx_t &c, native_plan_t &q, bool narrow_blocks);
    /// The family's fields of the plan, after the fields every plan carries;
    /// null: none.
    void (*fields)(const native_plan_ctx_t &c, native_plan_t &q);
    /// true with q replaced by the plan the rules return; null or false:
    /// the rules keep q.
    bool (*refine)(const native_plan_ctx_t &c, native_plan_t &q);
    /// The family's plan for the rules' plan q at every cost_model; null:
    /// native_cost_model_plan.  A family that sets it and keeps the cost
    /// model's choice calls native_cost_model_plan itself.
    native_plan_t (*tile_plan)(
            const native_plan_ctx_t &c, const native_plan_t &q);
    /// The cost model's choice among the rules' variants of plan q; null:
    /// native_rows_model_plan with native_rows_model_t's defaults.
    native_plan_t (*model_plan)(
            const native_plan_ctx_t &ctx, const native_plan_t &q);
    /// The first rule of the family's fields that plan q for p breaks, or
    /// nullptr; null: none.
    const char *(*validate)(const native_plan_t &q, const native_problem_t &p);
    /// Whether the build has the GEMV kernels of the family; null: it has.
    bool (*gemv_kernels)();
    /// The cost model's terms of the family's tile of plan q; false: the
    /// model does not price q.  null: native_rows_tile_terms.
    bool (*tile_terms)(const native_plan_t &q, const native_problem_t &p,
            const UarchParams &uarch, const heuristic_params_t &hp,
            const native_tile_inputs_t &in, native_tile_terms_t &t);
    /// Appends the family's plan-line fields after mb (its K pass); null:
    /// none.
    void (*plan_line_pass)(const native_plan_line_t &l, const native_plan_t &q,
            std::string &out);
    /// Appends the family's plan-line fields after the traversal and
    /// superblocks (its tile); null: none.
    void (*plan_line_tile)(const native_plan_line_t &l, const native_plan_t &q,
            std::string &out);
};

/// The row of a family of rows calls on the core's steps: tall_rows from
/// kNativeMaxCallCols columns, alias_rows, the reasons of its validation,
/// the plan-line kc.  A module's row of rows calls starts from it in the
/// module's header.
constexpr native_family_plan_t native_rows_family_plan(
        native_kernel_kind_t kind, bool alias_rows,
        native_rows_reasons_t reasons) {
    native_family_plan_t f {};
    f.kind = kind;
    f.engine = native_engine_t::vec;
    f.tall_cols = kNativeMaxCallCols;
    f.alias_rows = alias_rows;
    f.rows_reasons = reasons;
    f.plan_line_pass = &native_rows_plan_line_pass;
    return f;
}

/// The row of the family of the kernels of kind, which a GGML format's row
/// takes the plan line of (native_plan_line.cpp).  A planning step takes the
/// row of its problem (native_family_plan), the GGML format's for a GGML
/// problem.
const native_family_plan_t &native_kernel_family_plan(
        native_kernel_kind_t kind);

/// The row of the family that plans p on the kernels of kind, the family of
/// p's route: the row of p's GGML format (native_problem_t::ggml), which
/// plans every route of its storage format, else kind's.
const native_family_plan_t &native_family_plan(
        const native_problem_t &p, native_kernel_kind_t kind);

/// Percent more output elements, and bytes read, the busiest workers of a
/// route the cost model does not price may take under the rules' row groups
/// of any team than under the groups that divide the team
/// (native_rules_plan).
inline constexpr int kNativeUnpricedGroupsPct = 2;

/// The plan of the rules for p with the parameters hp, its makespan rule
/// weighing slices in the traversal key's order; a slice the family's shape
/// walks in the other order (BF16's n_inner) takes the grid weighed in that
/// order where that grid keeps it such a slice and gives its busiest worker,
/// in that order, min_gain_pct percent less work.  On a route the cost model
/// does not price, with the column groups and the schedule automatic, the
/// rules' row groups of any team stand only against the plan of the groups
/// that divide the team, the column tiles and the domain of the same
/// schedule, or, neither of the blocks schedule, of busiest workers
/// (native_partition_load: the output elements, and the bytes of the source
/// rows and weight columns read) at most kNativeUnpricedGroupsPct percent
/// lighter; else the plan takes those groups.  A family whose tile_cols
/// decides by an automatic rule may take that rule back for the plan that
/// results (narrow_tiles): the call is then planned again with the
/// parameters it gives.
native_plan_t native_rules_plan(const native_problem_t &p,
        const UarchParams &uarch, const heuristic_params_t &hp);

/// The widest tile of a plan without a pinned nr (native_family_plan_t::
/// tile_cols).
int native_widest_tile(const native_plan_ctx_t &c);

/// The blocks schedule of the plan: units of unit_tiles column tiles (nb,
/// the config's unit_tiles, else a rule's unit_tiles above 0, else
/// kBlocksTiles; at most the tiles whose accumulators fit the bf16_l2_pct
/// share of L2 under the K passes of a plan of rows calls), the domain's
/// threads taking them from one counter.
void native_take_blocks(
        const native_plan_ctx_t &c, native_plan_t &q, int unit_tiles = 0);

/// The terms of the automatic schedule of a plan of rows calls: no small
/// weight, the blocks rule from bf16_blocks_min_m rows for a B slab over the
/// bf16_l2_pct share of L2.
native_schedule_terms_t native_rows_schedule_terms(
        const native_plan_ctx_t &c, const native_plan_t &q);

/// Whether a plan of rows calls takes the blocks schedule after every other
/// rule: a slice of 32-column tiles with at most two column tiles per domain
/// (the narrow blocks).
bool native_narrow_blocks(const native_plan_ctx_t &c, const native_plan_t &q,
        const native_auto_schedule_t &s);

/// The variants native_rows_model_plan weighs, as a family sets them.
struct native_rows_model_t {
    /// The M blocks of a long weight stream of a team that fills each L3
    /// domain it spans need a K above cm_block_k where one core streams
    /// slower than its share of the domain's link (BF16).
    bool block_k_bound = false;
    /// The variant of cm_short_rows rows per call; false: the rules' rows
    /// per call in every variant.
    bool short_rows = true;
};

/// The cost model's plan for the rules' plan q of a route of rows (BF16,
/// FP32, F16 or F16_PH tiles), of the variants m names.
native_plan_t native_rows_model_plan(const native_plan_ctx_t &ctx,
        const native_plan_t &q, const native_rows_model_t &m);

/// With cost_model, the cost model's choice for the rules' plan q (the
/// family's model_plan, null: native_rows_model_plan with the defaults of
/// native_rows_model_t); q at cost_model 0.
native_plan_t native_cost_model_plan(
        const native_plan_ctx_t &c, const native_plan_t &q);

/// Whether two row groups of first and threads - first threads, of whole
/// units of unit rows in proportion to their threads as native_partition_t
/// takes them, each take more than cm_short_rows rows, and the larger rows
/// a thread at most cm_group_rows_pct percent of M / threads.
bool native_row_groups_split(
        int M, int unit, int first, int threads, const heuristic_params_t &hp);

/// Rows per call of the INT8 kernels of route at nv vectors (1 or 2): the
/// route table's rows of an INT8 route; a float route has no INT8 kernels,
/// and its plan carries kNativeMaxCallRows, unread.
int native_route_max_mr(native_route_t route, int nv);

/// Bytes of an element of the call's destination.
int native_dst_elem_bytes(const native_problem_t &p);

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_FAMILY_PLAN_HPP
