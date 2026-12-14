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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_PLAN_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_PLAN_HPP

#include <string>

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_family_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_plan_line.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The widest tile of an INT8 plan without a pinned nr: of a per-channel
/// plan from int8_wide_min_m rows (at -1 from 32 rows on a machine of
/// int8_wide_dot, a call of at most l1_pass_max_mb rows only where its
/// threads take the wide tiles evenly, none elsewhere; 0: none) tiles of
/// kNativeInt8WideCols
/// columns, whose calls take two pack blocks under one broadcast of each
/// source quad: a plain call (not a gated one, whose tiles pair its halves)
/// over blocks of kNativeMaxCallCols columns and an N of whole such tiles,
/// whose int8_cw allows calls of a whole block.  Else the pack width
/// (native_pack_tile_cols).
int native_int8_tile_cols(const native_plan_ctx_t &c);

/// The terms of the automatic schedule of a plan of the INT8 tile (the INT8
/// and INT4 kernels): the blocks rule replaces its slice from
/// int8_blocks_min_m rows, at -1 from kInt8BlocksMinM rows where the tile's B
/// slab over all of K fills L1 and an L3 domain holds at most
/// kNativeWideDomainCores cores, and from half as many rows more otherwise.
native_schedule_terms_t native_int8_schedule_terms(
        const native_plan_ctx_t &c, const native_plan_t &q);

/// The INT8 tile's fields every plan of the rules carries, which the core
/// sets before the family's fields (a plan of rows calls does not read
/// them): the rows per call of the route's kernels at most int8_mr, the
/// widths, the pass budget of the int8_l2_pct share of L2, the pinned K
/// pass, the direct store, the bias placement, the scheme, and where the
/// call quantizes a source it quantizes with a quantizer of the region
/// (kNativeSrcQuants; int8_dq_fuse and int8_dq_fuse_max_m; -1: in the tile
/// region from 2 rows
/// to kInt8DqFuseMaxM, a share of the source each, on every INT8 route).
void native_int8_plan_defaults(const native_plan_ctx_t &c, native_plan_t &q);

/// The fields of the per-channel tile, the INT8 L1 pass of a per-channel
/// plan, and the copy of the INT8 source.  The fields: the rows of the wide
/// calls of a plan of tiles of kNativeInt8WideCols columns or more
/// (native_int8_tile_cols, or a pinned nr), int8_mr at most the kernels' 6;
/// the u8 view of an s8 source (int8_u8_src; at -1 on a machine of
/// int8_wide_dot from 64 rows, where the call's products per thread pay
/// for the rewrite).  The L1 pass of a single row block of more than
/// l1_pass_max_mb rows applies on an L3 domain that is not wide by the
/// weight's fit.
void native_int8_fields(const native_plan_ctx_t &c, native_plan_t &q);

/// The cost model's plan for the rules' INT8 plan q that the model prices
/// (native_plan_cost_int8), of a single row block of tiles of 32 columns or
/// more and at least as many column tiles as threads: q, unless two row
/// groups of half an even team that divide the column tiles, or of the
/// larger and the smaller half of an odd team, under the core's bounds on
/// the split, the slice's balance, the slab and the weights, are modeled
/// more than cm_gain_pct percent faster.  Where one core streams slower than its share of the
/// domain's link and cm_int8_l1_pct is set, the slice of a block of three
/// calls then takes tile_rows rows per call and the INT8 L1 pass at
/// cm_int8_l1_pct percent of L1 while the slab and those rows over all of K
/// fit the int8_l2_pct share of L2.  An int8_mr below 12, int8_kc, mb and
/// the schedule pin what they set.
native_plan_t native_int8_model_plan(
        const native_plan_ctx_t &ctx, const native_plan_t &q);

/// The first rule of the INT8 tile's fields that plan q for p breaks, or
/// nullptr: no_kernel where no kernel of the call's scheme serves the rows
/// per call at an allowed width; wide calls or the u8 view of an s8 source
/// outside a per-channel plan; wide calls of rows the kernels of
/// kNativeInt8WideCols columns do not have.
const char *native_int8_tile_misfit(const native_plan_t &q,
        const native_problem_t &p, const char *no_kernel);

/// The cost model's terms of a tile of the INT8 tile (the INT8 and INT4
/// kernels): its call width, pass width and rows per call (false below one
/// row), the int8_l2_pct share of L2, the accumulator sets of the INT8
/// kernels; on the channel class the K passes of each tile's rows
/// (native_int8_pass_quads), on the group class the groups over K and the
/// fit of the group's slab and call rows in L1.
bool native_int8_tile_terms(const native_plan_t &q, const native_problem_t &p,
        const UarchParams &uarch, const heuristic_params_t &hp,
        const native_tile_inputs_t &in, native_tile_terms_t &t);

/// The plan-line fields of the INT8 tile every scheme writes: the rows per
/// call at each width, the widths, where a call that quantizes its source
/// did (int8_dq), and of a scheme other than per-channel the scheme and the
/// direct store.
void native_int8_plan_line_head(
        const native_plan_line_t &l, const native_plan_t &q, std::string &out);

/// The plan-line fields of a plan of the INT8 kernels: native_int8_plan_line_
/// head, and of a per-channel call the rows of its wide calls (int8_wide),
/// the u8 view of an s8 source (int8_src=u8), where the plan has it, then its
/// K pass, direct store and bias placement.
void native_int8_plan_line_tile(
        const native_plan_line_t &l, const native_plan_t &q, std::string &out);

/// native_int8_tile_misfit of a plan of the INT8 kernels.
const char *native_int8_validate(
        const native_plan_t &q, const native_problem_t &p);

/// The row of a family of the INT8 tile (the INT8 and INT4 kernels): its
/// schedule terms and cost terms.
constexpr native_family_plan_t native_int8_tile_family_plan(
        native_kernel_kind_t kind) {
    native_family_plan_t f {};
    f.kind = kind;
    f.engine = native_engine_t::vec;
    f.schedule_terms = &native_int8_schedule_terms;
    f.tile_terms = &native_int8_tile_terms;
    return f;
}

/// The INT8 row of the family table.
constexpr native_family_plan_t native_int8_family_plan() {
    native_family_plan_t f
            = native_int8_tile_family_plan(native_kernel_kind_t::int8);
    f.tile_cols = &native_int8_tile_cols;
    f.fields = &native_int8_fields;
    f.model_plan = &native_int8_model_plan;
    f.validate = &native_int8_validate;
    f.plan_line_tile = &native_int8_plan_line_tile;
    return f;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_PLAN_HPP
