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
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_uarch.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/int8/native_int8_ukernel.hpp"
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

/// The rows from which the per-channel INT8 plans take wide calls at
/// int8_wide_min_m -1 on a machine of int8_wide_dot: below 32 rows, the
/// calls of 32 columns ran as fast or faster.
constexpr int kInt8WideMinM = 32;

/// The share of the busiest worker with wide tiles over its share with
/// tiles of 32 columns, as kInt8WideUnevenNum / kInt8WideUnevenDen, up to
/// which that rule takes the wide tiles of a call of at most l1_pass_max_mb
/// rows: one row block, whose workers take whole column tiles, and one that
/// takes no K passes its later calls request (native_int8_fields).  Past an
/// eighth more (44, 72, 80 or 104 wide tiles on 32 threads) the wide calls
/// ran as fast as the calls of 32 columns or slower there, with the weights
/// in memory and in the cache; counts within it (560 wide tiles) and calls
/// of more rows ran faster wide.
constexpr int kInt8WideUnevenNum = 9;
constexpr int kInt8WideUnevenDen = 8;

/// The rows from which the per-channel tiles read an s8 source as u8 at
/// int8_u8_src -1 on such a machine: from there the rewrite of the source
/// cost less than the flips of the broadcasts, in wide calls and in calls
/// of 32 columns.  From 24 to 63 rows the view ran 1 to 4 percent faster
/// from most paths a build was launched from and 8 to 26 percent slower
/// from others, on the calls of the widest weights.
constexpr int kInt8U8SrcMinM = 64;

/// The products of the call (M * N * K) per thread from which they do.  The
/// rewrite is one more pass over the source, on the team where the source
/// is that large: a time that does not shrink with N, where the flips it
/// saves are one per broadcast, N / 32 or N / 64 of them a source quad.
/// Below this bound the rewrite cost more than the flips where the weights
/// lay in the cache (up to a third of the time of a call of a few columns);
/// from it the view ran as fast or faster both there and with the weights
/// in memory.
constexpr int64_t kInt8U8SrcMinWork = int64_t {30} << 20;

/// The most rows of a call whose tile region quantizes its source at
/// int8_dq_fuse_max_m -1.  On 32 and 64 threads the shared quantization
/// (int8_dq_fuse 2) ran as fast as the separate pass or faster at every M
/// up to 512, with the weights in the cache and streamed from memory, most
/// at the fewest rows, its gain shrinking with M; above this bound the
/// calls of a prefill keep the separate pass.
constexpr int kInt8DqFuseMaxM = 256;

/// Where the calls of the context's problem quantize a source the call
/// quantizes per token (native_int8_plan_t::dq): in their tile region for
/// a bf16 / f32 source the call quantizes, not transposed, of 2 to
/// int8_dq_fuse_max_m rows (-1: kInt8DqFuseMaxM), on the per-channel s8
/// route or a route of the s4 kernels, of a weight of no GGML format; by
/// int8_dq_fuse, at -1 a share of the rows each (shared).  Each worker
/// quantizing the whole source (worker, int8_dq_fuse 1) beat the shares
/// only for the smallest sources, by a few percent with the weights
/// streamed from memory, and lost from a few rows on.
native_int8_dq_t dq_mode(const native_plan_ctx_t &c) {
    const native_problem_t &p = c.p;
    const native_int8_params_t &hp = c.hp.int8;
    const int max_m = hp.dq_fuse_max_m < 0 ? kInt8DqFuseMaxM : hp.dq_fuse_max_m;
    const bool route = c.route == native_route_t::s8_channel
            || c.route == native_route_t::s4_group
            || c.route == native_route_t::s4_one_group;
    if (!route || !p.dynamic_quant || p.trans_a || p.ggml != native_ggml_t::none
            || p.M < 2 || p.M > max_m || hp.dq_fuse == 0)
        return native_int8_dq_t::separate;
    return hp.dq_fuse == 1 ? native_int8_dq_t::worker
                           : native_int8_dq_t::shared;
}

/// The rows from which the per-channel INT8 plans of the context's call take
/// tiles of kNativeInt8WideCols columns and wide calls (native_int8_tile_
/// cols), or 0 for none.
int wide_min_m(const native_plan_ctx_t &c) {
    const native_problem_t &p = c.p;
    if (c.rd.cls != native_route_class_t::channel
            || p.epilogue == native_epilogue_class_t::gated
            || p.pack_nr != kNativeMaxCallCols || p.N % kNativeInt8WideCols != 0
            || (c.hp.int8.cw_mask & kNativeInt8Cw32) == 0
            || native_int8_ukernel_max_mr(kNativeInt8WideNv) < 1)
        return 0;
    if (c.hp.int8.wide_min_m >= 0) return c.hp.int8.wide_min_m;
    return native_int8_wide_dot(c.machine.flags) ? kInt8WideMinM : 0;
}

/// Whether threads workers that take whole column tiles take the columns of
/// N in tiles of kNativeInt8WideCols columns about as evenly as in tiles of
/// half as many: the busiest takes ceil(tiles / threads) tiles of either,
/// at most kInt8WideUnevenNum / kInt8WideUnevenDen times the columns.
bool wide_tiles_even(int N, int threads) {
    const int64_t wide = N / kNativeInt8WideCols;
    const int64_t workers = std::max(1, threads);
    const int64_t most_wide = (wide + workers - 1) / workers;
    const int64_t most_narrow = (2 * wide + workers - 1) / workers;
    return 2 * most_wide * kInt8WideUnevenDen
            <= most_narrow * kInt8WideUnevenNum;
}

/// Whether the per-channel INT8 plans of the context's call take those
/// tiles: from wide_min_m rows; by the rule (int8_wide_min_m -1) a call of
/// at most l1_pass_max_mb rows only where the call's threads take the wide
/// tiles of its N evenly.
bool wide_tiles(const native_plan_ctx_t &c) {
    const int min_m = wide_min_m(c);
    if (min_m <= 0 || c.p.M < min_m) return false;
    return c.hp.int8.wide_min_m >= 0 || c.p.M > c.hp.l1_pass_max_mb
            || wide_tiles_even(c.p.N, c.threads);
}

/// The widths of an INT8 width mask, widest first.
const char *cw_text(uint8_t mask) {
    static const char *const kText[] = {"-", "16", "32", "32/16"};
    return kText[mask & kNativeInt8CwAll];
}

} // namespace

int native_int8_tile_cols(const native_plan_ctx_t &c) {
    return wide_tiles(c) ? kNativeInt8WideCols : native_pack_tile_cols(c);
}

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
    q.int8.dq = dq_mode(c);
}

void native_int8_fields(const native_plan_ctx_t &c, native_plan_t &q) {
    const native_problem_t &p = c.p;
    const UarchParams &uarch = c.uarch;
    const heuristic_params_t &hp = c.hp;
    const int K = p.K;
    const int esz = c.esz;
    const int dt = c.dt;
    const bool channel = c.rd.cls == native_route_class_t::channel;
    // The calls of the tiles of kNativeInt8WideCols columns or more of a
    // plan of wide calls take the rows of the kernels of that width.
    q.int8.wide_rows = q.nr >= kNativeInt8WideCols && wide_tiles(c)
            ? static_cast<uint8_t>(std::min(hp.int8.mr,
                      native_int8_ukernel_max_mr(kNativeInt8WideNv)))
            : uint8_t {0};
    // The per-channel tiles read an s8 source as u8: by the rule on a
    // machine of wide dots alone, by the key on any.
    if (channel) {
        const bool wide_dot = native_int8_wide_dot(c.machine.flags);
        // M * N * K >= kInt8U8SrcMinWork * threads, with no product an
        // int64 cannot hold.
        const int64_t per_k = (kInt8U8SrcMinWork * std::max(1, c.threads)
                                      + std::max(1, K) - 1)
                / std::max(1, K);
        const bool pays = static_cast<int64_t>(p.M) * p.N >= per_k;
        q.int8.src_u8 = hp.int8.u8_src > 0
                || (hp.int8.u8_src < 0 && p.M >= kInt8U8SrcMinM && wide_dot
                        && pays);
    }
    // The INT8 form of the L1 pass, at the tile's pass width and rows per
    // call; equal passes in whole quads, a taller single row block's only
    // where an L3 domain holds at most kNativeWideDomainCores cores.  Only
    // the per-channel tile reads it.
    if (channel && hp.int8.kc == 0 && c.on.l1_pass && q.nr > 0) {
        const int cw = native_int8_wide_col_width(q, q.nr);
        const int rows = native_int8_wide_call_rows(q, cw / 16);
        const bool tall = q.mb > hp.l1_pass_max_mb;
        if (native_l1_pass_rows(q, hp, rows, q.mb)
                && (!tall || !c.machine.wide_domain)) {
            const int pass_cols = native_int8_pass_cols(q);
            const int64_t per_k = static_cast<int64_t>(pass_cols) + rows;
            const int64_t fit = tall ? native_fit_pass_k(p, uarch, q.threads,
                                               dt, q.mb, esz, pass_cols)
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
    const int cw = native_int8_wide_col_width(q, q.nr);
    const int rows = native_int8_wide_call_rows(q, cw / 16);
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
    // Wide calls and the u8 view of an s8 source are the per-channel tile's,
    // on the kernels of kNativeInt8WideNv vectors.
    if ((q.int8.wide_rows > 0 || q.int8.src_u8)
            && rd.cls != native_route_class_t::channel)
        return "wide calls or the u8 source view outside a per-channel plan";
    if (q.int8.wide_rows > 0
            && (select_native_int8_ukernel(
                        rd.format, q.int8.wide_rows, kNativeInt8WideNv, false)
                            == nullptr
                    || select_native_int8_ukernel(rd.format, q.int8.wide_rows,
                               kNativeInt8WideNv, true)
                            == nullptr))
        return "no INT8 kernel of 64 columns for the rows of a wide call";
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
    // Where a call that quantizes its source did: the call's mode, the
    // plan's (native_int8_plan_t::dq) unless the tile region could not.
    if (l.quantizes) {
        out += " int8_dq=";
        out += native_int8_dq_name(l.dq);
    }
    if (l.decision.scheme == native_int8_scheme_t::per_channel) return;
    std::snprintf(text, sizeof(text), " int8_scheme=%s direct=%d",
            native_int8_scheme_name(l.decision.scheme), l.direct ? 1 : 0);
    out += text;
}

void native_int8_plan_line_tile(
        const native_plan_line_t &l, const native_plan_t &q, std::string &out) {
    native_int8_plan_line_head(l, q, out);
    if (l.decision.scheme != native_int8_scheme_t::per_channel) return;
    // A plan of wide calls names their rows; one whose tiles read an s8
    // source as u8 says so: the tiles' fields, as the K pass, also of a call
    // on the GEMV kernels.
    char field[kNativePlanLineFieldChars];
    if (q.int8.wide_rows > 0) {
        std::snprintf(field, sizeof(field), " int8_wide=%d", q.int8.wide_rows);
        out += field;
    }
    if (q.int8.src_u8) out += " int8_src=u8";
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
