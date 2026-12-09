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

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_tile_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/native_kernel_registry.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_family_traits.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_grid.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_passes.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_utils.hpp"

#include "lowoha_operators/matmul/matmul_native/common/native_numerics.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

namespace {

/// The rows from which an INT8 plan at int8_blocks_min_m -1 takes the blocks
/// schedule where the tile's B slab over all of K fills L1 and an L3 domain
/// holds at most kNativeWideDomainCores cores; half as many rows more
/// otherwise.
constexpr int kInt8BlocksMinM = 2048;

/// The widths of an INT8 width mask, widest first.
const char *cw_text(uint8_t mask) {
    static const char *const kText[] = {"-", "16", "32", "32/16"};
    return kText[mask & kNativeInt8CwAll];
}

} // namespace

native_schedule_terms_t native_int8_schedule_terms(
        const native_plan_ctx_t &c, const native_plan_t &q) {
    const heuristic_params_t &hp = c.hp;
    const int64_t slab_bytes = static_cast<int64_t>(
            static_cast<double>(q.nr) * c.p.K * c.wei_esz);
    native_schedule_terms_t t;
    t.blocks_min_m = hp.int8.blocks_min_m > 0 ? hp.int8.blocks_min_m
            : slab_bytes >= static_cast<int64_t>(c.uarch.l1d_bytes)
                    && !c.machine.wide_domain
            ? kInt8BlocksMinM
            : kInt8BlocksMinM + kInt8BlocksMinM / 2;
    t.blocks_when = native_blocks_when_t::slice;
    return t;
}

void native_int8_plan_defaults(const native_plan_ctx_t &c, native_plan_t &q) {
    const heuristic_params_t &hp = c.hp;
    q.int8.rows_nv1 = std::min(hp.int8.mr, native_route_max_mr(c.route, 1));
    q.int8.rows_nv2 = std::min(hp.int8.mr, native_route_max_mr(c.route, 2));
    q.int8.cw_mask = hp.int8.cw_mask;
    q.int8.pass_budget
            = static_cast<int64_t>(c.uarch.l2_bytes) * hp.int8.l2_pct / 100;
    q.int8.pass_quads
            = hp.int8.kc > 0 ? std::min(hp.int8.kc / 4, ceil_div(c.p.K, 4)) : 0;
    q.int8.direct_store = hp.int8.direct_store;
    q.int8.bias_in_dequant = hp.int8.bias_in_dequant;
    q.int8.scheme = c.p.int8_scheme;
}

void native_int8_fields(const native_plan_ctx_t &c, native_plan_t &q) {
    const native_problem_t &p = c.p;
    const UarchParams &uarch = c.uarch;
    const heuristic_params_t &hp = c.hp;
    const int K = p.K;
    const int esz = c.esz;
    const int dt = c.dt;
    // The INT8 form of the L1 pass, at the tile's pass width and rows per
    // call; equal passes in whole quads, a taller single row block's only
    // where an L3 domain holds at most kNativeWideDomainCores cores.  Only the
    // per-channel tile reads it.
    if (c.rd.cls == native_route_class_t::channel && hp.int8.kc == 0
            && c.on.l1_pass && q.nr > 0) {
        const int cw = native_int8_col_width(q, q.nr);
        const int rows = native_int8_call_rows(q, cw / 16);
        if (native_l1_pass_rows(q, hp, rows, q.mb)
                && (q.mb <= hp.l1_pass_max_mb || !c.machine.wide_domain)) {
            const int pass_cols = native_int8_pass_cols(q);
            const int64_t per_k = static_cast<int64_t>(pass_cols) + rows;
            const int64_t fit = q.mb > hp.l1_pass_max_mb
                    ? native_fit_pass_k(
                              p, uarch, q.threads, dt, q.mb, esz, pass_cols)
                    : 0;
            const int pct = native_l1_pass_pct(
                    c, q, pass_cols, native_l1_rule_t::int8_fit);
            const int64_t l1 = fit > 0
                    ? fit
                    : static_cast<int64_t>(uarch.l1d_bytes) * pct / 100 / per_k;
            const int64_t pass
                    = std::max<int64_t>(hp.min_pass_k,
                              std::min(l1, q.int8.pass_budget / per_k))
                    / 4;
            const int64_t k_quads = (static_cast<int64_t>(K) + 3) / 4;
            if (pass >= 1 && pass < k_quads) {
                const int64_t passes = (k_quads + pass - 1) / pass;
                const int64_t equal = (k_quads + passes - 1) / passes;
                if (!native_short_tall_pass(p, q, hp, fit, l1, 4 * equal))
                    q.int8.pass_quads = static_cast<int>(equal);
            }
        }
    }
    q.copy_par_min = hp.int8.copy_par_min;
}

native_plan_t native_int8_model_plan(
        const native_plan_ctx_t &ctx, const native_plan_t &q) {
    const native_problem_t &p = ctx.p;
    const UarchParams &uarch = ctx.uarch;
    const heuristic_params_t &hp = ctx.hp;
    if (!native_plan_cost_int8(p) || q.nr < kNativeMaxCallCols
            || q.n_tiles < q.threads)
        return q;
    const int cw = native_int8_col_width(q, q.nr);
    const int rows = native_int8_call_rows(q, cw / 16);
    if (rows < 1 || hp.int8.mr < kNativeMaxCallRows || q.m_blocks != 1)
        return q;
    // Two row groups of half an even team each where they divide the column
    // tiles; of a family of row groups of any team, of the larger and the
    // smaller half of an odd team, where they read no more bytes in any L3
    // domain than the slice.
    const int g = ceil_div(q.threads, 2);
    const int64_t l3_share
            = static_cast<int64_t>(uarch.l3_domain_bytes) * hp.l3_pct / 100;
    const bool halves = q.threads % 2 == 0
            ? q.n_tiles % g == 0
            : (native_row_groups_any_shape(q.kind)
                      && native_groups_traffic_holds(q, g, 0, p.M, p.K, ctx.esz,
                              ctx.wei_esz, ctx.dt, l3_share));
    const bool row_groups = hp.col_groups < 0
            && hp.schedule == native_schedule_t::automatic && q.col_groups == 0
            && q.unit_tiles == 0 && q.threads >= 2 && halves
            && native_row_groups_split(p.M, q.row_unit, g, q.threads, hp)
            && native_plan_slice_skewed(q, hp)
            && static_cast<int64_t>(q.nr) * p.K * 100
                    <= static_cast<int64_t>(uarch.l2_bytes)
                            * hp.cm_group_slab_pct
            && native_plan_groups_fit_l3(p, q, uarch, hp);
    if (row_groups) {
        const double base = native_plan_cost(q, p, uarch, hp).cycles;
        heuristic_params_t v = hp;
        v.col_groups = g;
        const native_plan_t c = native_rules_plan(p, uarch, v);
        if (base > 0 && validate_native_plan(c, p) == nullptr
                && native_plan_cost(c, p, uarch, hp).cycles < base
                                * (100 - std::clamp(hp.cm_gain_pct, 0, 100))
                                / 100.0)
            return c;
    }
    const int call_rows = std::min(hp.tile_rows, kNativeMaxCallRows);
    if (hp.int8.cm_l1_pct > 0 && q.col_groups == 0 && q.unit_tiles == 0
            && hp.int8.kc == 0 && hp.mb == 0 && ceil_div(q.mb, rows) == 3
            && call_rows < rows && native_plan_core_streams(uarch, hp)
            && (static_cast<int64_t>(q.nr) + call_rows) * p.K * 100
                    <= static_cast<int64_t>(uarch.l2_bytes) * hp.int8.l2_pct) {
        heuristic_params_t v = hp;
        v.int8.mr = call_rows;
        v.l1_pct = hp.int8.cm_l1_pct;
        v.col_groups = 0;
        const native_plan_t r = native_rules_plan(p, uarch, v);
        if (r.int8.pass_quads > 0 && validate_native_plan(r, p) == nullptr)
            return r;
    }
    return q;
}

const char *native_int8_tile_misfit(const native_plan_t &q,
        const native_problem_t &p, const char *no_kernel) {
    const native_kernel_registry_t &kernels = native_kernel_registry();
    const native_route_desc_t &rd = native_route(p.route());
    if ((q.int8.cw_mask & kNativeInt8Cw16) == 0)
        return "int8_cw does not allow 16";
    for (const int nv : {1, 2}) {
        const int width = 16 * nv;
        const uint8_t bit = nv == 2 ? kNativeInt8Cw32 : kNativeInt8Cw16;
        if (width > q.nr || (q.int8.cw_mask & bit) == 0) continue;
        const int rows = native_int8_call_rows(q, nv);
        // A format of group scales only takes per-group calls.
        const bool served
                = ((native_type_bit(p.wei_dt) & kNativeGroupedTypes) == 0
                          || p.int8_scheme == native_int8_scheme_t::per_group)
                && kernels.covers(
                        rd.family, rows, width, native_route_scheme(rd));
        if (rows < 1 || rows > kNativeMaxCallRows || !served) return no_kernel;
    }
    if (q.int8.pass_quads < 0 || q.int8.pass_budget < 0)
        return "int8_pass_quads or int8_pass_budget is negative";
    return nullptr;
}

const char *native_int8_validate(
        const native_plan_t &q, const native_problem_t &p) {
    return native_int8_tile_misfit(q, p,
            "no INT8 kernel of the call's scheme for the rows per call at an "
            "allowed width");
}

void native_int8_plan_line_head(
        const native_plan_line_t &l, const native_plan_t &q, std::string &out) {
    char text[kNativePlanLineFieldChars];
    std::snprintf(text, sizeof(text), " int8_rows=%d/%d int8_cw=%s",
            q.int8.rows_nv1, q.int8.rows_nv2, cw_text(q.int8.cw_mask));
    out += text;
    if (l.decision.scheme == native_int8_scheme_t::per_channel) return;
    std::snprintf(text, sizeof(text), " int8_scheme=%s direct=%d",
            native_int8_scheme_name(l.decision.scheme), l.direct ? 1 : 0);
    out += text;
}

void native_int8_plan_line_tile(
        const native_plan_line_t &l, const native_plan_t &q, std::string &out) {
    native_int8_plan_line_head(l, q, out);
    if (l.decision.scheme != native_int8_scheme_t::per_channel) return;
    // "rule" or an int: a sign, up to 10 digits and the NUL.
    constexpr int kPassChars = std::numeric_limits<int>::digits10 + 3;
    char pass[kPassChars] = "rule";
    if (q.int8.pass_quads > 0)
        std::snprintf(pass, sizeof(pass), "%d", q.int8.pass_quads);
    char text[kNativePlanLineFieldChars];
    std::snprintf(text, sizeof(text), " int8_pass=%s direct=%d dequant_bias=%d",
            pass, l.direct ? 1 : 0, l.bias_in_dequant ? 1 : 0);
    out += text;
}

int native_int8_pass_quads(
        const native_plan_t &p, int k_quads, int cw, int rows, int max_mr) {
    if (p.int8.pass_quads > 0) return std::min(p.int8.pass_quads, k_quads);
    // All of K, unless the tile takes more than one row call and the B slab
    // plus one row call's A rows exceed the budget; then equal passes that
    // fit, so every row call reads a pass's slab from L2.
    const int64_t quad_bytes = static_cast<int64_t>(4) * (cw + max_mr);
    const int64_t budget = p.int8.pass_budget;
    if (rows <= max_mr || k_quads * quad_bytes <= budget) return k_quads;
    const int64_t per = std::max<int64_t>(1, budget / quad_bytes);
    const int64_t passes = (k_quads + per - 1) / per;
    return static_cast<int>((k_quads + passes - 1) / passes);
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
