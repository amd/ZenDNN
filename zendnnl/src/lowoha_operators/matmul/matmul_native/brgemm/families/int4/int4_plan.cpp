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

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int4/int4_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int4/int4_tile_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_tile_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_passes.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_utils.hpp"

#include "lowoha_operators/matmul/matmul_native/common/native_numerics.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

namespace {

/// int4_l1_pct of the built-in rule where the weight fits the L2 of the
/// plan's threads and the source rows of its row block fit one L2.  The
/// group span keeps whole a slab of up to twice the budget: at half of L1
/// only a slab that fits L1 runs whole, and every batch takes at most half
/// of it.
constexpr int kInt4FitL1Pct = 50;

/// int4_l1_pct of the built-in rule otherwise.  A thread whose share of the
/// weight exceeds its L2 is paced by the weight stream, whose bursts the
/// batches would cut; source rows of a row block that exceed L2 are read
/// again from L3 by each of a thread's column tiles, in runs of one batch's
/// K, which smaller batches cut short.  A slab of up to 2.5 L1 runs whole
/// from L2.
constexpr int kInt4StreamL1Pct = 125;

/// The share of L1 the batches of the s4 plan q's groups take in a plan of at
/// most decode_m rows: int4_l1_pct, or at -1 kInt4FitL1Pct where the weight of
/// N x K elements of wei_elem bytes fits the L2 caches of q's workers of a
/// team of team threads on the machine m (native_plan_l2_caches) and the
/// source rows of its row block (q.mb rows of K elements of src_elem bytes)
/// fit one L2, else kInt4StreamL1Pct.
int int4_batch_l1_pct(const native_plan_t &q, int N, int K, int src_elem,
        double wei_elem, const UarchParams &uarch, const native_machine_t &m,
        int team, const heuristic_params_t &hp) {
    if (hp.int4.l1_pct >= 0) return hp.int4.l1_pct;
    const int64_t l2 = uarch.l2_bytes;
    const int64_t weight
            = static_cast<int64_t>(static_cast<double>(N) * K * wei_elem);
    const int64_t rows = static_cast<int64_t>(q.mb) * K * src_elem;
    return weight <= l2 * native_plan_l2_caches(q, m, team, hp) && rows <= l2
            ? kInt4FitL1Pct
            : kInt4StreamL1Pct;
}

/// Row blocks the cost model weighs for a single s4 row block: 2 to this.
constexpr int kInt4RowBlocks = 4;

/// The cost model's plan for the rules' s4 plan q of a single row block of
/// cm_int4_min_m rows or more, of tiles of 32 columns or more, whose slice
/// does not divide its column tiles over the threads: q, unless M blocks of
/// ceil(M / b) rows, b 2 to kInt4RowBlocks, each of at least tile_rows
/// rows, are modeled more than cm_gain_pct percent faster; then the
/// fastest, the fewer blocks on a tie.  The row blocks deal the tiles of
/// the slice more evenly.  mb, col_groups and the schedule pin what they
/// set.  The model's tile is that of the format's per-group route: the
/// plans of a weight of one group are weighed at its rows per call, and keep
/// their own.
native_plan_t int4_model_plan(const native_problem_t &p,
        const UarchParams &uarch, const heuristic_params_t &hp,
        const native_plan_t &q) {
    if (hp.int4.cm_min_m <= 0 || p.M < hp.int4.cm_min_m || hp.mb != 0
            || hp.col_groups >= 0 || hp.schedule != native_schedule_t::automatic
            || q.nr < kNativeMaxCallCols || q.m_blocks != 1 || q.col_groups != 0
            || q.unit_tiles != 0 || q.n_tiles < q.threads
            || q.n_tiles % q.threads == 0)
        return q;
    const native_route_t group
            = native_int8_route(p.format(), native_int8_scheme_t::per_group);
    const auto cost = [&](native_plan_t c) {
        c.int8.rows_nv1
                = std::min(c.int8.rows_nv1, native_route_max_mr(group, 1));
        c.int8.rows_nv2
                = std::min(c.int8.rows_nv2, native_route_max_mr(group, 2));
        return native_plan_cost(c, p, uarch, hp).cycles;
    };
    const double base = cost(q);
    if (!(base > 0)) return q;
    native_plan_t best = q;
    double bound = base * (100 - std::clamp(hp.cm_gain_pct, 0, 100)) / 100.0;
    for (int b = 2; b <= kInt4RowBlocks; ++b) {
        heuristic_params_t v = hp;
        v.mb = ceil_div(p.M, b);
        if (v.mb < hp.tile_rows) break;
        const native_plan_t c = native_rules_plan(p, uarch, v);
        if (c.m_blocks < 2 || validate_native_plan(c, p) != nullptr) continue;
        const double cycles = cost(c);
        if (cycles < bound) {
            best = c;
            bound = cycles;
        }
    }
    return best;
}

/// The cost model's pass budget for the s4 plan q of one group over K whose
/// row blocks take K passes at its budget (the int4_l1_pct share of L1,
/// native_int4_pass_quads at its pass width): the int8_l2_pct share of L2,
/// one pass where the group's slab fits it.  Passes of the L1 share add row
/// calls that cost more than they save once the weight is in cache, which
/// the model cannot tell from a weight streamed from memory.
native_plan_t int4_group_passes(const native_problem_t &p,
        const UarchParams &uarch, const heuristic_params_t &hp,
        const native_plan_t &q) {
    if (!p.int4_one_group()) return q;
    const int cw = native_int8_col_width(q, q.nr);
    const int rows = native_int8_call_rows(q, cw / 16);
    const int quads = ceil_div(p.K, 4);
    if (rows < 1
            || native_int4_pass_quads(
                       q, quads, native_int8_pass_cols(q), q.mb, rows)
                    >= quads)
        return q;
    native_plan_t one = q;
    one.int8.pass_budget = std::max(q.int8.pass_budget,
            static_cast<int64_t>(uarch.l2_bytes) * hp.int8.l2_pct / 100);
    return one;
}

} // namespace

void native_int4_fields(const native_plan_ctx_t &c, native_plan_t &q) {
    const native_problem_t &p = c.p;
    const UarchParams &uarch = c.uarch;
    const heuristic_params_t &hp = c.hp;
    // The later row calls of an s4 tile read each batch of its groups again:
    // in a plan of at most decode_m rows, batches of the int4_l1_pct share of
    // L1 (int4_batch_l1_pct).
    const int l1_pct = p.M <= hp.decode_m
            ? int4_batch_l1_pct(q, p.N, p.K, c.esz, c.wei_esz, uarch, c.machine,
                      p.threads, hp)
            : 0;
    if (l1_pct > 0)
        q.int8.pass_budget = std::min(q.int8.pass_budget,
                static_cast<int64_t>(uarch.l1d_bytes) * l1_pct / 100);
    q.copy_par_min = hp.int8.copy_par_min;
}

native_plan_t native_int4_model_plan(
        const native_plan_ctx_t &ctx, const native_plan_t &q) {
    return int4_group_passes(ctx.p, ctx.uarch, ctx.hp,
            int4_model_plan(ctx.p, ctx.uarch, ctx.hp, q));
}

const char *native_int4_validate(
        const native_plan_t &q, const native_problem_t &p) {
    return native_int8_tile_misfit(q, p,
            "no INT4 kernel for the rows per call at an allowed width (the "
            "kernels of one group over K, or the group kernels)");
}

void native_int4_plan_line_tile(
        const native_plan_line_t &l, const native_plan_t &q, std::string &out) {
    native_int8_plan_line_head(l, q, out);
    char text[kNativePlanLineFieldChars];
    std::snprintf(text, sizeof(text), " wei=%s gs=%d order=%s pass_budget=%lld",
            native_format(l.wei_dt).name, l.K / std::max(1, l.decision.groups),
            l.decision.order == native_int8_order_t::fused ? "fused"
                                                           : "reference",
            static_cast<long long>(q.int8.pass_budget));
    out += text;
}

int native_int4_pass_quads(
        const native_plan_t &p, int group_quads, int cw, int rows, int max_mr) {
    // A K quad is 2 bytes of each s4 weight column and 4 of each source row.
    const int64_t quad_bytes = int64_t {2} * cw + int64_t {4} * max_mr;
    const int64_t budget = p.int8.pass_budget;
    if (rows <= max_mr || group_quads * quad_bytes <= budget)
        return group_quads;
    const int64_t per = std::max<int64_t>(2, budget / quad_bytes);
    const int64_t passes = (group_quads + per - 1) / per;
    const int64_t quads = (group_quads + passes - 1) / passes;
    return static_cast<int>(
            std::min<int64_t>(group_quads, (quads + 1) & ~int64_t {1}));
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
