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

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <new>
#include <numeric>
#include <utility>
#include <vector>

#include <omp.h>

#include "common/hash_utils.hpp"
#include "common/zendnnl_global.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/gemv/native_gemv_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/native_kernel_registry.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_family_traits.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_family_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_grid.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_machine.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_passes.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_file.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_pack.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_utils.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/ggml/native_ggml_formats.hpp"

#include "lowoha_operators/matmul/matmul_native/common/native_numerics.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

using zendnnl::common::hash_combine;
using zendnnl::common::post_op_type_t;
using zendnnl::error_handling::apilog_verbose;
using zendnnl::error_handling::apilog_verbose_enabled;
using zendnnl::error_handling::apilog_warning;

namespace {

/// Column tiles per unit of the blocks schedule without a pin.
constexpr int kBlocksTiles = 1;

/// The parameters of the built-in plan.
constexpr heuristic_params_t kBuiltInParams {};

/// Slots a lookup or an insert of the plan cache probes.
constexpr size_t kCacheWindow = 16;

/// Entries a planner warns about when it drops them; the drops after these
/// get one line, then none.
constexpr uint32_t kMaxDropWarnings = 16;
static_assert((kNativePlanCacheSlots & (kNativePlanCacheSlots - 1)) == 0,
        "the slot index is a mask of the hash");

/// The first slot of p's probe window.
size_t cache_slot(const native_problem_t &p) {
    uint64_t h = hash_native_problem(p);
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ull;
    h ^= h >> 33;
    return static_cast<size_t>(h) & (kNativePlanCacheSlots - 1);
}

/// The source layers, lowest precedence first.
constexpr native_plan_source_t kLayers[] = {native_plan_source_t::rules,
        native_plan_source_t::table, native_plan_source_t::override};
constexpr int kLayerCount = 3;

/// Bytes of a source element of the call (of a weight element too, but for
/// an s4 weight): the L1, L2 and L3 rules weigh rows and slabs by it.
int elem_bytes(const native_problem_t &p) {
    return native_format(p.wei_dt).contract.src_bits / 8;
}

/// Bytes of a weight element: elem_bytes, half a byte for an s4 weight.
double wei_elem_bytes(const native_problem_t &p) {
    return native_format(p.wei_dt).geometry.elem_bits / 8.0;
}

/// The units of the bytes the makespan weighs per element of K: a column of
/// weight and a row of source count one each, but over an s4 weight, whose
/// column takes half the bytes of a source row, two for a row.
int row_byte_units(const native_problem_t &p) {
    const native_format_desc_t &f = native_format(p.wei_dt);
    return f.contract.src_bits / f.geometry.elem_bits;
}

const char *dtype_name(const native_problem_t &p) {
    return p.ggml != native_ggml_t::none ? native_ggml(p.ggml).name
                                         : native_format(p.wei_dt).name;
}

const char *source_name(native_plan_source_t s) {
    switch (s) {
        case native_plan_source_t::rules: return "rules";
        case native_plan_source_t::table: return "table";
        case native_plan_source_t::override: return "override";
        default: return "heuristic";
    }
}

bool has_layer(const native_plan_t &plan, native_plan_source_t layer) {
    return (plan.sources & (1u << static_cast<unsigned>(layer))) != 0;
}

void keep_layer(native_plan_t &plan, native_plan_source_t layer,
        const native_config_entry_t *entry) {
    plan.sources = static_cast<uint8_t>(
            plan.sources | (1u << static_cast<unsigned>(layer)));
    switch (layer) {
        case native_plan_source_t::rules: plan.rules_entry = entry; break;
        case native_plan_source_t::table: plan.table_entry = entry; break;
        default: plan.override_entry = entry; break;
    }
}

} // namespace

native_route_t native_problem_t::route() const {
    const native_format_desc_t &f = native_format(wei_dt);
    if (f.quantized()) {
        const bool one_group
                = (native_type_bit(wei_dt) & kNativeGroupedTypes) != 0
                && (wei_group_size == 0 || wei_group_size >= K);
        return native_int8_route(f.id,
                one_group ? native_int8_scheme_t::per_channel : int8_scheme);
    }
    const native_kernel_registry_t &kernels = native_kernel_registry();
    native_route_t route = native_route_t::bf16;
    bool first = true;
    for (const native_route_desc_t &r : kNativeRoutes) {
        if (r.format != f.id
                || (kNativeHasAccelFamilies && native_route_base(r.id) != r.id))
            continue;
        if (first || kernels.has(r.family)) route = r.id;
        first = false;
    }
    return route;
}

bool native_problem_t::operator==(const native_problem_t &o) const {
    return M == o.M && N == o.N && K == o.K && pack_nr == o.pack_nr
            && threads == o.threads && src_dt == o.src_dt && wei_dt == o.wei_dt
            && dst_dt == o.dst_dt && trans_a == o.trans_a
            && dynamic_quant == o.dynamic_quant && has_bias == o.has_bias
            && epilogue == o.epilogue && int8_scheme == o.int8_scheme
            && wei_group_size == o.wei_group_size
            && wei_scale_bytes == o.wei_scale_bytes && valid_n == o.valid_n
            && ggml == o.ggml;
}

size_t hash_native_problem(const native_problem_t &p) noexcept {
    size_t h = 0;
    h = hash_combine(h, p.M);
    h = hash_combine(h, p.N);
    h = hash_combine(h, p.K);
    h = hash_combine(h, p.pack_nr);
    h = hash_combine(h, p.threads);
    h = hash_combine(h, static_cast<int>(p.src_dt));
    h = hash_combine(h, static_cast<int>(p.wei_dt));
    h = hash_combine(h, static_cast<int>(p.dst_dt));
    const unsigned flags = (p.trans_a ? 1u : 0u) | (p.dynamic_quant ? 2u : 0u)
            | (p.has_bias ? 4u : 0u) | (static_cast<unsigned>(p.epilogue) << 3)
            | (static_cast<unsigned>(p.int8_scheme) << 5)
            | (static_cast<unsigned>(p.ggml) << 6);
    h = hash_combine(h, flags);
    // Zero but for a padded N: the other problems hash as before.
    if (p.valid_n != 0) h = hash_combine(h, p.valid_n);
    // Zero but for an s4 weight: the other problems hash as before.
    if (p.wei_group_size == 0 && p.wei_scale_bytes == 0) return h;
    h = hash_combine(h, p.wei_group_size);
    return hash_combine(h, p.wei_scale_bytes);
}

native_problem_t make_native_problem(const GemmDescriptor &desc,
        const matmul_params &params, const void *bias, int pack_nr,
        const native_int8_decision_t &decision) {
    native_problem_t p;
    p.M = desc.M;
    // The tiles of a weight of N not a multiple of its blocks run on its
    // padded width.
    p.N = desc.N % kNativeLayoutPackNr == 0 ? desc.N
                                            : native_padded_n(desc.N, pack_nr);
    p.valid_n = p.N == desc.N ? 0 : desc.N;
    p.K = desc.K;
    p.pack_nr = pack_nr;
    p.threads = omp_in_parallel() ? 1 : std::max(1, desc.num_threads);
    p.src_dt = desc.src_dt;
    p.wei_dt = desc.wei_dt;
    p.dst_dt = desc.dst_dt;
    p.trans_a = desc.transA;
    const bool int8
            = (native_type_bit(desc.wei_dt) & kNativeQuantizedTypes) != 0;
    p.dynamic_quant = int8 && params.dynamic_quant
            && (desc.src_dt == data_type_t::bf16
                    || desc.src_dt == data_type_t::f32);
    p.has_bias = bias != nullptr;
    const native_int8_decision_t int8_decision
            = int8 ? decision : native_int8_decision_t {};
    p.int8_scheme = int8_decision.scheme;
    if ((native_type_bit(desc.wei_dt) & kNativeGroupedTypes) != 0
            && int8_decision.groups > 0) {
        p.wei_group_size = desc.K / int8_decision.groups;
        p.wei_scale_bytes = static_cast<int>(native_scale_bytes(
                native_scale_of(params.quant_params.wei_scale.dt)));
    }
    p.ggml = int8 ? native_ggml_of(params, desc.wei_dt) : native_ggml_t::none;

    bool postops = desc.alpha != 1.0f || desc.beta != 0.0f
            || (int8 && params.quant_params.dst_scale.buff != nullptr);
    for (const auto &po : params.postop_) {
        if (po.po_type != post_op_type_t::none) postops = true;
    }
    if (desc.gated_act != matmul_gated_act_t::none)
        p.epilogue = native_epilogue_class_t::gated;
    else if (postops)
        p.epilogue = native_epilogue_class_t::postops;
    else if (bias != nullptr && !int8_decision.bias_in_dequant)
        p.epilogue = native_epilogue_class_t::bias;
    else
        p.epilogue = native_epilogue_class_t::store;
    return p;
}

namespace {

/// The core's rules a parameter set turns on.
native_rule_switches_t rule_switches(const heuristic_params_t &hp) {
    native_rule_switches_t r;
    r.makespan = hp.makespan != 0;
    r.l1_pass = hp.l1_pass != 0;
    r.traffic = hp.traffic_groups != 0;
    r.alias = hp.bf16_alias != 0;
    r.blocks = hp.blocks != 0;
    return r;
}

/// The rules' plan and the family's plan for it (native_family_plan_t::
/// tile_plan).
native_plan_t tile_plan(const native_problem_t &p, const UarchParams &uarch,
        const heuristic_params_t &hp) {
    const native_plan_t q = native_rules_plan(p, uarch, hp);
    if (hp.cost_model == 0
            && native_family_plan(p, q.kind).tile_plan == nullptr)
        return q;
    const native_plan_ctx_t c = native_plan_ctx(p, uarch, hp);
    return c.fam.tile_plan != nullptr ? c.fam.tile_plan(c, q)
                                      : native_cost_model_plan(c, q);
}

/// The fields of an M = 1 call of plan q: the layouts it runs on the calling
/// thread; on the GEMV kernels of its route unless gemv is off, but a plan
/// of a family whose GEMV kernels the build lacks stays on the tiles
/// (native_family_plan_t::gemv_kernels: F16_PH's, which
/// ZENDNNL_NATIVE_F16_PH_KERNELS builds with its tiles or not at all), with
/// the gemv_blocks pin at most the route's blocks.
void m1_fields(const native_problem_t &p, const heuristic_params_t &hp,
        native_plan_t &q) {
    if (p.M != 1) return;
    q.gemv_one_thread_pct = hp.gemv_one_thread_pct;
    const native_route_desc_t &rd = native_route(q.route);
    const native_family_plan_t &fam = native_family_plan(p, rd.family);
    if (!hp.gemv || (fam.gemv_kernels != nullptr && !fam.gemv_kernels()))
        return;
    q.gemv = true;
    q.gemv_blocks = std::min(hp.gemv_blocks,
            rd.cls == native_route_class_t::rows ? kNativeGemvMaxBlocks
                                                 : kNativeGemvMaxIntBlocks);
}

} // namespace

int native_route_max_mr(native_route_t route, int nv) {
    const native_route_desc_t &r = native_route(route);
    return r.cls == native_route_class_t::rows ? kNativeMaxCallRows
                                               : native_route_rows(r, nv);
}

int native_dst_elem_bytes(const native_problem_t &p) {
    switch (p.dst_dt) {
        case data_type_t::f32:
        case data_type_t::s32: return 4;
        case data_type_t::u8:
        case data_type_t::s8: return 1;
        default: return 2;
    }
}

native_plan_ctx_t native_plan_ctx(const native_problem_t &p,
        const UarchParams &uarch, const heuristic_params_t &hp) {
    const native_route_t route = p.route();
    const native_route_desc_t &rd = native_route(route);
    return native_plan_ctx_t {p, uarch, hp, native_machine(uarch), route, rd,
            native_family_plan(p, rd.family),
            rd.cls != native_route_class_t::rows, elem_bytes(p),
            wei_elem_bytes(p),
            hp.threads_cap > 0 ? std::min(p.threads, hp.threads_cap)
                               : p.threads,
            rule_switches(hp), p.M <= hp.decode_m ? row_byte_units(p) : 0,
            native_plan_domain_threads(uarch, hp),
            native_row_groups_any_shape(rd.family)};
}

void native_take_blocks(
        const native_plan_ctx_t &c, native_plan_t &q, int unit_tiles) {
    const heuristic_params_t &hp = c.hp;
    q.col_groups = 0;
    q.sb_blocks = 0;
    const int tiles = hp.nb > 0 ? std::max(1, hp.nb / std::max(1, q.nr))
            : hp.unit_tiles > 0 ? hp.unit_tiles
            : unit_tiles > 0    ? unit_tiles
                                : kBlocksTiles;
    q.unit_tiles = std::min(std::max(1, q.n_tiles), tiles);
    // The K passes of rows calls keep the accumulators of every tile of a
    // unit, in the worker's scratch, which is kept for the thread's
    // lifetime: the unit takes at most the tiles whose accumulators fit
    // the bf16_l2_pct share of L2 that sizes the K pass, and at least
    // one.
    if (!c.int8 && q.kc < c.p.K && q.unit_tiles > 1) {
        const int64_t tile_bytes = static_cast<int64_t>(q.mb) * q.nr
                * static_cast<int64_t>(sizeof(float));
        const int64_t share
                = static_cast<int64_t>(c.uarch.l2_bytes) * hp.bf16_l2_pct / 100;
        q.unit_tiles = static_cast<int>(std::max<int64_t>(1,
                std::min<int64_t>(q.unit_tiles,
                        share / std::max<int64_t>(1, tile_bytes))));
    }
    q.domain_threads = std::max(1, c.dt);
}

native_schedule_terms_t native_rows_schedule_terms(
        const native_plan_ctx_t &c, const native_plan_t &) {
    native_schedule_terms_t t;
    t.blocks_min_m = c.hp.bf16_blocks_min_m;
    t.blocks_when = native_blocks_when_t::slab_over_l2;
    return t;
}

bool native_narrow_blocks(const native_plan_ctx_t &c, const native_plan_t &q,
        const native_auto_schedule_t &s) {
    const heuristic_params_t &hp = c.hp;
    // A slice of rows calls of 32-column tiles with at most two column
    // tiles per domain: the threads of every domain share column tiles
    // over all the rows, so every domain reads the whole source.  Under
    // the same bounds it takes the blocks schedule, unless the family's
    // refine replaces the plan (BF16's narrow N); a small weight of the
    // family's schedule terms keeps the slice, unless the config names the
    // blocks' units (unit_tiles or nb).
    return c.on.blocks && !c.int8
            && (!s.terms.small_weight || hp.unit_tiles > 0 || hp.nb > 0)
            && s.domains > 1 && c.p.M >= hp.bf16_blocks_min_m
            && q.unit_tiles == 0 && q.col_groups == 0
            && q.nr == kNativeMaxCallCols && q.n_tiles <= 2 * s.domains
            && s.share_bytes <= s.l3_share;
}

namespace {

/// A plan of the rules up to the family's shape, and whether the narrowing
/// gives it the blocks schedule after the family's refine.
struct shaped_plan_t {
    native_plan_t q;
    bool narrow_blocks = false;
};

/// any, the row groups a rule gives of any team, where they read in every
/// L3 domain at most the bytes of divides, the groups the same rule gives
/// that divide the team, the column tiles and the domain
/// (native_groups_traffic_holds); else divides.
int traffic_bounded_groups(const native_plan_ctx_t &c, const native_plan_t &q,
        int any, int divides, int64_t l3_share) {
    return native_groups_traffic_holds(q, any, divides, c.p.M, c.p.K, c.esz,
                   c.wei_esz, c.dt, l3_share)
            ? any
            : divides;
}

/// The plan of the rules for the problem of c up to the family's shape,
/// whose makespan rule weighs the slices of its grids, and the idle of the
/// slice, in the traversal order.
shaped_plan_t shaped_plan(
        const native_plan_ctx_t &c, native_traversal_t order) {
    const native_problem_t &p = c.p;
    const UarchParams &uarch = c.uarch;
    const heuristic_params_t &hp = c.hp;
    const int M = p.M, N = p.N, K = p.K;
    // Every family of rows calls takes these rules with its own element
    // size; tiles of several slabs come only from a family's refine.
    const native_route_t route = c.route;
    const bool int8 = c.int8;
    const int esz = c.esz;
    const double wei_esz = c.wei_esz;
    const int threads = c.threads;
    const native_rule_switches_t &on = c.on;
    const int bytes = c.bytes;
    // Every division below has a positive divisor for any input, so a pin
    // that cannot serve the problem reaches validate_native_plan.
    native_plan_t q;
    q.kind = c.rd.family;
    q.route = route;
    const int k_block = native_family(q.kind).k_block;
    q.nr = hp.nr > 0 ? hp.nr : native_widest_tile(c);
    q.mb = std::max(1, std::min(M, hp.mb > 0 ? hp.mb : hp.block_rows));
    auto count = [&q, M, N]() {
        q.m_blocks = ceil_div(M, q.mb);
        q.n_tiles = q.nr > 0 ? N / q.nr : 0;
        return q.tiles();
    };
    // Every thread needs a tile: narrow the tiles first (one row block streams
    // each B slab once), then split the rows.
    // A pinned mr of rows calls stops at the narrowest width with its kernels.
    const auto narrower_has_mr = [&]() {
        return hp.mr == 0 || int8
                || native_kernel_registry().covers(q.kind, hp.mr, q.nr / 2);
    };
    if (hp.nr > 0)
        count();
    else
        while (count() < threads && q.m_blocks == 1 && q.nr > hp.min_tile_cols
                && narrower_has_mr())
            q.nr /= 2;
    q.mr = native_call_rows(hp, q.nr, c.fam.tall_cols);
    if (hp.mb == 0 && hp.row_split && count() < threads && q.n_tiles > 0
            && q.mr > 0 && q.mb > q.mr) {
        const int blocks = ceil_div(threads, q.n_tiles);
        q.mb = std::max(q.mr, ceil_div(ceil_div(M, blocks), q.mr) * q.mr);
        count();
    }
    if (on.makespan) {
        const native_grid_t g
                = native_makespan_grid(c, native_grid_of(q), order);
        q.nr = g.nr;
        q.mr = g.mr;
        q.mb = g.mb;
        count();
    }
    // Source rows K elements apart, a multiple of 4 KiB: the rows of one
    // call map to one L1 set, so a block of more than bf16_alias_mr rows
    // takes at most bf16_alias_mr rows per call (a block of 9 to 12 rows
    // then takes two calls).  A row-major source counts as rows K apart (the
    // problem carries no row stride).  The widened rows of an f16 source
    // the F16 kernels read are never a multiple of 4 KiB apart.
    constexpr int kAliasBytes = 4096;
    if (c.fam.alias_rows && on.alias && hp.mr == 0
            && K % (kAliasBytes / esz) == 0 && M > hp.decode_m && q.nr >= 32
            && q.mb > hp.bf16_alias_mr)
        q.mr = std::min(q.mr, hp.bf16_alias_mr);
    q.threads = static_cast<int>(native_retained_threads(
            q.tiles(), threads, hp.min_tiles_per_thread));

    const int dt = c.dt;
    // Row tiles of a block stream the same B slab; a slab over the
    // bf16_l2_pct share of L2 is split along K.
    q.kc = K;
    if (hp.kc > 0) {
        q.kc = std::min(hp.kc, K);
    } else if (!int8 && q.nr > 0 && q.mb > q.mr) {
        if (c.fam.k_passes != nullptr)
            c.fam.k_passes(c, q);
        else
            native_rows_k_passes(c, q, native_rows_passes_t {});
    }
    // Kernels that accumulate blocks of k_block steps from the start of each
    // call's K (F16_PH's) take K passes of whole blocks, which keep every
    // block at the same K whatever the plan.
    if (k_block > 0 && q.kc < K)
        q.kc = std::max(k_block, q.kc / k_block * k_block);

    // Unless every thread takes whole columns, the slices of the tile order
    // start at different row blocks.  When the source and the B slabs of one
    // L3 domain's threads (domain_threads adjacent threads) exceed the l3_pct
    // share of its L3, the source is then read from memory once per starting
    // row block.  There the threads of each domain take the same rows
    // instead: col_groups equal column ranges times threads / col_groups row
    // ranges.
    q.row_unit = hp.row_unit;
    bool narrow_blocks = false;
    if (hp.col_groups >= 0) {
        q.col_groups = hp.col_groups;
    } else if (hp.schedule == native_schedule_t::row_groups) {
        q.col_groups = native_domain_col_groups(
                q, dt, c.any_team, c.fam.domain_groups_by_rules);
    } else if (hp.schedule == native_schedule_t::blocks) {
        native_take_blocks(c, q);
    } else if (hp.schedule == native_schedule_t::automatic) {
        native_auto_schedule_t s;
        s.l3_share
                = static_cast<int64_t>(uarch.l3_domain_bytes) * hp.l3_pct / 100;
        if (on.makespan && q.n_tiles > 0) {
            const int64_t slice
                    = native_slice_makespan(native_grid_of(q), M, q.threads,
                            bytes, std::numeric_limits<int64_t>::max(), order);
            const double team
                    = static_cast<double>(threads) * static_cast<double>(slice);
            const double used
                    = static_cast<double>(native_grid_work(q, M, bytes));
            if (slice > 0 && 100.0 * (team - used) > hp.idle_pct * team) {
                const int64_t bound = native_gain_bound(slice, hp.min_gain_pct);
                const int divides = native_idle_col_groups(
                        q, M, std::max(1, dt), bytes, bound, false);
                q.col_groups = c.any_team && !c.fam.domain_groups_by_rules
                        ? traffic_bounded_groups(c, q,
                                  native_idle_col_groups(q, M, std::max(1, dt),
                                          bytes, bound, true),
                                  divides, s.l3_share)
                        : divides;
            }
        }
        // The L3 rules below need an L3 (l3_share above 0); a weight of the
        // family's terms keeps the slice under them.
        s.terms = c.fam.schedule_terms != nullptr
                ? c.fam.schedule_terms(c, q)
                : native_rows_schedule_terms(c, q);
        if (q.col_groups == 0 && on.traffic) {
            if (dt > 1 && s.l3_share > 0 && !s.terms.small_weight) {
                q.col_groups = native_traffic_col_groups(q, M, N, K, esz,
                        wei_esz, dt, s.l3_share, c.any_team,
                        c.fam.domain_groups_by_rules);
                if (c.any_team && !c.fam.domain_groups_by_rules)
                    q.col_groups = traffic_bounded_groups(c, q, q.col_groups,
                            native_traffic_col_groups(q, M, N, K, esz, wei_esz,
                                    dt, s.l3_share, false, false),
                            s.l3_share);
            }
        } else if (q.col_groups == 0) {
            const int64_t domain_bytes = static_cast<int64_t>(M) * K * esz
                    + static_cast<int64_t>(
                            static_cast<double>(dt) * q.nr * K * wei_esz);
            if (q.m_blocks > 1 && q.n_tiles % q.threads != 0 && dt > 1
                    && s.l3_share > 0 && domain_bytes > s.l3_share) {
                const int divides
                        = native_domain_col_groups(q, dt, false, false);
                q.col_groups = c.any_team
                        ? traffic_bounded_groups(c, q,
                                  native_domain_col_groups(q, dt, true,
                                          c.fam.domain_groups_by_rules),
                                  divides, s.l3_share)
                        : divides;
            }
        }
        // Under the blocks schedule the workers of each L3 domain take the
        // units of the domain's share of the row blocks from one counter, so
        // the domain reads only those source rows.  When they fit the l3_pct
        // share of its L3, it replaces the schedule of a plan from the
        // family's blocks_min_m rows: of a plan of rows calls whose B slab
        // over all of K exceeds the bf16_l2_pct share of L2, of the slice of
        // an INT8 plan (native_schedule_terms_t).  The deal gives each domain
        // the rows of its workers' share in whole row units, so a full
        // domain's share is about M * de / threads rows.
        s.domains = ceil_div(q.threads, std::max(1, dt));
        const int de = std::min(std::max(1, dt), q.threads);
        s.share_bytes = (static_cast<int64_t>(M) * de + q.threads - 1)
                / q.threads * K * esz;
        const int64_t slab_bytes
                = static_cast<int64_t>(static_cast<double>(q.nr) * K * wei_esz);
        if (on.blocks && s.domains > 1 && M >= s.terms.blocks_min_m
                && (s.terms.blocks_when == native_blocks_when_t::slab_over_l2
                                ? slab_bytes * 100
                                        > static_cast<int64_t>(uarch.l2_bytes)
                                                * hp.bf16_l2_pct
                                : q.col_groups == 0)
                && s.share_bytes <= s.l3_share)
            native_take_blocks(c, q);
        narrow_blocks = c.fam.schedule != nullptr
                ? c.fam.schedule(c, q, s)
                : native_narrow_blocks(c, q, s);
    }
    q.traversal = hp.traversal;
    if (c.fam.shape != nullptr) c.fam.shape(c, q, narrow_blocks);
    return {q, narrow_blocks};
}

bool walks_slice_in(const native_plan_t &q, native_traversal_t order) {
    return q.traversal == order && q.col_groups == 0 && q.unit_tiles == 0;
}

/// The busiest worker's work in the makespan rule's units when the team of
/// c takes the tiles of q's grid in slices of the order.
int64_t slice_work(const native_plan_ctx_t &c, const native_plan_t &q,
        native_traversal_t order) {
    return native_slice_makespan(native_grid_of(q), c.p.M,
            std::max(1, c.threads), c.bytes,
            std::numeric_limits<int64_t>::max(), order);
}

/// The plan of the rules for the problem of c.
native_plan_t rules_plan(const native_plan_ctx_t &c) {
    const native_problem_t &p = c.p;
    const heuristic_params_t &hp = c.hp;
    shaped_plan_t s = shaped_plan(c, hp.traversal);
    // A slice the family's shape walks in another order than the traversal
    // key takes the grid weighed in that order where that grid keeps it such
    // a slice and gives its busiest worker, in that order, min_gain_pct
    // percent less work.
    const native_traversal_t walk = s.q.traversal;
    if (c.on.makespan && walk != hp.traversal && walks_slice_in(s.q, walk)) {
        shaped_plan_t t = shaped_plan(c, walk);
        if (walks_slice_in(t.q, walk)
                && slice_work(c, t.q, walk) < native_gain_bound(
                           slice_work(c, s.q, walk), hp.min_gain_pct))
            s = t;
    }
    native_plan_t &q = s.q;
    q.scratch_floats = native_plan_scratch_floats(q, p);
    native_int8_plan_defaults(c, q);
    q.copy_block = hp.copy_block;
    q.copy_par_min = hp.bf16_copy_par_min;
    if (c.fam.fields != nullptr) c.fam.fields(c, q);
    if (c.fam.refine != nullptr && c.fam.refine(c, q)) return q;
    if (s.narrow_blocks) {
        native_take_blocks(c, q);
        q.scratch_floats = native_plan_scratch_floats(q, p);
    }
    return q;
}

/// Whether q, of the rules' row groups of any team, stands against r, of the
/// groups that divide the team, the column tiles and the domain, for the
/// problem of c: the same schedule, or, neither of the blocks schedule,
/// busiest workers of at most kNativeUnpricedGroupsPct percent more output
/// elements and bytes read.
bool any_team_groups_hold(const native_plan_ctx_t &c, const native_plan_t &q,
        const native_plan_t &r) {
    if (q.col_groups == r.col_groups && q.unit_tiles == r.unit_tiles)
        return true;
    const native_partition_load_t a
            = native_partition_load(q, c.p.M, c.esz, c.wei_esz);
    const native_partition_load_t b
            = native_partition_load(r, c.p.M, c.esz, c.wei_esz);
    return a.work >= 0 && b.work >= 0
            && a.work * 100 <= b.work * (100 + kNativeUnpricedGroupsPct)
            && a.reads * 100 <= b.reads * (100 + kNativeUnpricedGroupsPct);
}

/// The rules' plan for p with the parameters hp, before a family takes back
/// the tiles of its automatic rule (native_rules_plan).
native_plan_t native_rules_plan_of(const native_problem_t &p,
        const UarchParams &uarch, const heuristic_params_t &hp) {
    const native_plan_ctx_t c = native_plan_ctx(p, uarch, hp);
    const native_plan_t q = rules_plan(c);
    if (c.rd.priced || !c.any_team || hp.col_groups >= 0
            || hp.schedule != native_schedule_t::automatic)
        return q;
    native_plan_ctx_t d = c;
    d.any_team = false;
    const native_plan_t r = rules_plan(d);
    return any_team_groups_hold(c, q, r) ? q : r;
}

} // namespace

native_plan_t native_rules_plan(const native_problem_t &p,
        const UarchParams &uarch, const heuristic_params_t &hp) {
    const native_plan_t q = native_rules_plan_of(p, uarch, hp);
    if (native_family_plan(p, q.kind).narrow_tiles == nullptr) return q;
    const native_plan_ctx_t c = native_plan_ctx(p, uarch, hp);
    heuristic_params_t narrow;
    return c.fam.narrow_tiles != nullptr && c.fam.narrow_tiles(c, q, narrow)
            ? native_rules_plan_of(p, uarch, narrow)
            : q;
}

bool native_row_groups_split(
        int M, int unit, int first, int threads, const heuristic_params_t &hp) {
    unit = std::max(1, unit);
    const int64_t a = first, b = threads - first;
    if (a < 1 || b < 1) return false;
    const int64_t rows
            = std::min<int64_t>(M, ceil_div(M, unit) * a / threads * unit);
    const int64_t rest = M - rows;
    return std::min(rows, rest) > hp.cm_short_rows
            && std::max(rows * threads * b, rest * threads * a) * 100
            <= static_cast<int64_t>(M) * hp.cm_group_rows_pct * a * b;
}

/// The cost model's plan for the rules' BF16 or F16 plan q of tiles of 32
/// columns or more and at least as many column tiles as threads: q, unless a
/// variant of the rules or a pair of variants is modeled more than cm_gain_pct
/// percent faster; then the fastest, the earlier on a tie.  The variants vary
/// only what hp leaves to the rules: cm_short_rows rows per call, and two row
/// groups of half an even team each that divide the column tiles (of the larger
/// and the smaller half of an odd team where the family's row groups take any
/// team and they read, in every L3 domain, at most the bytes of the slice,
/// native_groups_traffic_holds) for a single row block whose slice leaves its
/// busiest worker cm_group_skew_pct percent of the mean column tiles or more,
/// whose column tile's slab over all of K fits cm_group_slab_pct percent of L2
/// and whose weights fit cm_group_l3_pct percent of the L3 of the domains the
/// team spans; row groups of cm_short_rows rows per call split the rows by
/// those calls unless row_unit pins another unit.  A single row block of a long
/// weight stream then takes M blocks of tile_rows rows, or, where one core
/// streams slower than its share of the domain's link, the long K pass (below),
/// at the rules' rows per call and row unit, weighing full L3 domains where the
/// block would keep a K pass shorter than K; there the M blocks of a plan whose
/// team fills each L3 domain it spans need a K above cm_block_k where the
/// family sets block_k_bound (BF16).  The chosen row groups take either only
/// where that unit splits the rows within the bounds above.  Fewer column tiles
/// than threads are left to the narrowing, the narrow-N and the blocks rules.
/// A family leaves out the cm_short_rows variant (short_rows).
native_plan_t native_rows_model_plan(const native_plan_ctx_t &ctx,
        const native_plan_t &q, const native_rows_model_t &m) {
    const native_problem_t &p = ctx.p;
    const UarchParams &uarch = ctx.uarch;
    const heuristic_params_t &hp = ctx.hp;
    const native_route_desc_t &rd = ctx.rd;
    if (rd.cls != native_route_class_t::rows || !rd.priced
            || q.nr < kNativeMaxCallCols || q.mr < 1 || q.n_tiles < q.threads)
        return q;
    const int wei_esz = native_format(p.wei_dt).geometry.elem_bits / 8;
    // Shorter calls change only blocks taller than them, and past one row
    // block they gain only through the price of taller calls.  Two row
    // groups take whole row units each (units of cm_short_rows rows for
    // groups of such calls unless row_unit pins another), and each must
    // have more than cm_short_rows rows: a shorter group streams the weights
    // both groups read at the rate of one core.
    const bool short_rows = m.short_rows && hp.mr == 0
            && hp.cm_short_rows < hp.tall_rows && q.mr > hp.cm_short_rows
            && q.mb > hp.cm_short_rows
            && (q.m_blocks == 1 || native_plan_tall_pct(uarch, hp) > 0);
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
    const bool split_rows
            = native_row_groups_split(p.M, q.row_unit, g, q.threads, hp);
    // row_unit has no auto value: a unit other than the built-in one is the
    // pin.
    const int short_unit = hp.row_unit != heuristic_params_t {}.row_unit
            ? hp.row_unit
            : hp.cm_short_rows;
    const bool split_short = short_rows
            && native_row_groups_split(p.M, short_unit, g, q.threads, hp);
    const bool row_groups = hp.col_groups < 0
            && hp.schedule == native_schedule_t::automatic && q.col_groups == 0
            && q.unit_tiles == 0 && q.m_blocks == 1 && q.threads >= 2 && halves
            && (split_rows || split_short) && native_plan_slice_skewed(q, hp)
            && static_cast<int64_t>(q.nr) * p.K * wei_esz * 100
                    <= static_cast<int64_t>(uarch.l2_bytes)
                            * hp.cm_group_slab_pct
            && native_plan_groups_fit_l3(p, q, uarch, hp);
    // A single row block of cm_pass_calls calls or more at the rules' rows
    // per call may take a K pass of cm_pass_kib KiB of slab.
    const int64_t pass_k = (static_cast<int64_t>(hp.cm_pass_kib) * 1024
                                   / (static_cast<int64_t>(q.nr) * wei_esz))
            & ~int64_t {1};
    const bool long_pass = hp.kc == 0 && q.m_blocks == 1
            && ceil_div(q.mb, q.mr) >= hp.cm_pass_calls && pass_k >= 2
            && pass_k > q.kc && pass_k < p.K;
    // A single row block of more than two calls whose source rows and slab
    // over all of K fit the bf16_l2_pct share of L2 may take M blocks of
    // tile_rows rows; where one core streams slower than its share of the
    // domain's link, with block_k_bound a plan whose team fills each L3
    // domain it spans only over a K above cm_block_k.
    const bool block_k = m.block_k_bound && native_plan_core_streams(uarch, hp)
            && native_team_fills_domains(q.threads, ctx.dt);
    const bool short_blocks = hp.mb == 0 && hp.kc == 0 && q.m_blocks == 1
            && p.M > 2 * q.mr && hp.tile_rows < q.mr
            && (static_cast<int64_t>(p.M) + q.nr) * p.K * wei_esz * 100
                    <= static_cast<int64_t>(uarch.l2_bytes) * hp.bf16_l2_pct
            && (p.K > hp.cm_block_k || !block_k);
    if (!short_rows && !row_groups && !long_pass && !short_blocks) return q;
    const double base = native_plan_cost(q, p, uarch, hp).cycles;
    if (!(base > 0)) return q;
    native_plan_t best = q;
    double bound = base * (100 - std::clamp(hp.cm_gain_pct, 0, 100)) / 100.0;
    const auto consider = [&](const native_plan_t &c) {
        if (validate_native_plan(c, p) != nullptr) return false;
        const double cycles = native_plan_cost(c, p, uarch, hp).cycles;
        if (!(cycles < bound)) return false;
        best = c;
        bound = cycles;
        return true;
    };
    heuristic_params_t rows = hp;
    rows.tall_rows = hp.cm_short_rows;
    if (short_rows) consider(native_rules_plan(p, uarch, rows));
    bool took_groups = false;
    if (row_groups) {
        heuristic_params_t groups = hp;
        groups.col_groups = g;
        if (split_rows)
            took_groups = consider(native_rules_plan(p, uarch, groups));
        if (split_short) {
            groups.tall_rows = hp.cm_short_rows;
            groups.row_unit = short_unit;
            if (consider(native_rules_plan(p, uarch, groups)))
                took_groups = true;
        }
    }
    // The busiest worker of a long weight stream decides how the block
    // takes K.  Where one core streams slower than its share of the
    // domain's link, one that computes longer than it streams, over more
    // than cm_drift_kib KiB of weights, runs out of step with the others
    // (its stream runs ahead of its calls) and takes the long pass, which
    // saves calls.  One of the slice that streams longer than it computes,
    // over more than cm_block_kib KiB, takes M blocks of tile_rows rows:
    // each tile streams its slab once over all of K, and the later blocks
    // re-read it from L2.  The block keeps best's schedule (its column
    // groups, or the blocks schedule and its unit tiles) at the rules' rows
    // per call and row unit; row groups whose rows that unit does not split
    // within the bounds above keep best.  The busiest worker's core and
    // stream are those of full L3 domains where the block would keep a K
    // pass shorter than K (the long pass, or best's own passes), and those
    // of the threads of its domain where best streams all of K in one pass.
    const bool drift = long_pass && native_plan_core_streams(uarch, hp);
    if ((drift || short_blocks) && (!took_groups || split_rows)) {
        const native_plan_cost_t full
                = native_plan_cost(best, p, uarch, hp, true);
        const native_plan_cost_t c
                = best.kc < p.K ? full : native_plan_cost(best, p, uarch, hp);
        heuristic_params_t r = hp;
        if (best.unit_tiles > 0) {
            r.schedule = native_schedule_t::blocks;
            r.unit_tiles = best.unit_tiles;
            r.nb = 0;
        } else {
            r.col_groups = best.col_groups;
        }
        if (drift && full.core > full.stream
                && full.stream_kib > hp.cm_drift_kib)
            r.kc = static_cast<int>(pass_k);
        else if (short_blocks && best.col_groups == 0 && best.unit_tiles == 0
                && c.core <= c.stream && c.stream_kib > hp.cm_block_kib)
            r.mb = hp.tile_rows;
        else
            return best;
        const native_plan_t s = native_rules_plan(p, uarch, r);
        if (validate_native_plan(s, p) == nullptr) return s;
    }
    return best;
}

native_plan_t native_cost_model_plan(
        const native_plan_ctx_t &c, const native_plan_t &q) {
    if (c.hp.cost_model == 0) return q;
    return c.fam.model_plan != nullptr
            ? c.fam.model_plan(c, q)
            : native_rows_model_plan(c, q, native_rows_model_t {});
}

native_plan_t heuristic_plan(const native_problem_t &p,
        const UarchParams &uarch, const heuristic_params_t &hp) {
    const int dt = native_team_domain_threads(p.threads, uarch);
    heuristic_params_t shared;
    if (dt > 0) {
        shared = hp;
        if (hp.domain_threads <= 0) shared.domain_threads = dt;
        shared.shared_cores = true;
    }
    const heuristic_params_t &params = dt > 0 ? shared : hp;
    native_plan_t q = tile_plan(p, uarch, params);
    m1_fields(p, params, q);
    return q;
}

const char *validate_native_plan(
        const native_plan_t &plan, const native_problem_t &p) {
    const native_plan_t &q = plan;
    const bool narrow = (q.nr == 16 || q.nr == 32) && q.nr <= p.pack_nr
            && p.pack_nr % q.nr == 0;
    // A slab of two blocks of kNativeMaxCallCols (F16_PH's) is a tile of its
    // own.
    const int slab = native_slab_cols(q.kind);
    const bool wide_slab = slab > kNativeMaxCallCols
            && p.pack_nr == kNativeMaxCallCols && q.nr == slab;
    if (!narrow && !wide_slab
            && !native_slab_tile_width(q.kind, q.nr, p.pack_nr))
        return "nr is not 16 or 32 dividing pack_nr, for F16_PH two blocks, "
               "or 64 or 128 of slabs of the kernels' widest call";
    if (q.mb < 1 || q.mb > p.M || q.m_blocks != ceil_div(p.M, q.mb)
            || q.n_tiles < 1 || p.N % q.nr != 0 || q.n_tiles != p.N / q.nr)
        return "the tile grid does not match M, N, mb and nr";
    const native_kernel_registry_t &kernels = native_kernel_registry();
    // The rows per call of a vec plan are its kernels', of an accel plan its
    // grid's (native_accel_plan_misfit).
    const bool accel
            = kNativeHasAccelFamilies && q.engine.id == native_engine_t::accel;
    if (q.mr < 1 || (!accel && q.mr > kNativeMaxCallRows))
        return "mr is outside 1 .. 12";
    // A plan runs on its family's engine: the vector engine without a grid
    // of accumulators, the accel engine on a machine that offers it, with
    // a grid of at least one accumulator each way.
    const native_plan_engine_t &engine = q.engine;
    if (engine.id != native_family_engine(q.kind).engine)
        return "the engine is not that of the family of the kernels";
    if (engine.id == native_engine_t::vec
                    ? engine.tile_mt != 0 || engine.tile_nt != 0
                    : !native_engine_offered(engine.id, native_hw())
                            || engine.tile_mt < 1 || engine.tile_nt < 1)
        return "a vec plan has a grid of accumulators, or the machine does "
               "not offer the accel engine or the plan has no grid";
    if constexpr (kNativeHasAccelFamilies) {
        if (accel) {
            const char *why = native_accel_plan_misfit(
                    q, p, native_hw().accel, kernels.all());
            if (why != nullptr) return why;
        }
    }
    // A float plan runs a family of its format's routes, with a kernel for
    // every row count up to mr at nr, over K passes of whole K steps of its
    // kernels and of whole blocks of a family that accumulates blocks.
    const native_kernel_kind_t route_family = native_route(p.route()).family;
    if (!p.int8()) {
        const native_kernel_kind_t kind
                = native_family_takes(q.kind, p.format()) ? q.kind
                                                          : route_family;
        const native_family_desc_t &fam = native_family(kind);
        const native_rows_reasons_t &why
                = native_family_plan(p, kind).rows_reasons;
        if (kind != q.kind || (!accel && !kernels.covers(kind, q.mr, q.nr)))
            return why.no_kernel;
        if (q.kc < p.K && (q.kc < fam.k_step || q.kc % fam.k_step != 0))
            return why.kc;
        if (fam.k_block > 0 && q.kc < p.K && q.kc % fam.k_block != 0)
            return why.k_block;
    }
    if (q.threads < 1 || q.threads > p.threads)
        return "threads is outside 1 .. the requested team";
    if (q.col_groups < 0 || q.col_groups > std::min(q.threads, q.n_tiles)
            || (!native_row_groups_any_shape(q.kind) && q.col_groups > 0
                    && (q.threads % q.col_groups != 0
                            || q.n_tiles % q.col_groups != 0)))
        return "col_groups is outside 0 .. min(threads, n_tiles), or does not "
               "divide threads and n_tiles in a family without row groups of "
               "any team";
    if (q.unit_tiles < 0 || q.unit_tiles > q.n_tiles || q.domain_threads < 1
            || (q.unit_tiles > 0 && q.col_groups != 0))
        return "unit_tiles is outside 0 .. n_tiles, domain_threads is below "
               "1, or the blocks schedule has col_groups";
    if (q.row_unit < 1 || q.copy_block < 1 || q.copy_par_min < 0)
        return "row_unit, copy_block or copy_par_min is out of range";
    const native_family_plan_t &fam = native_family_plan(p, route_family);
    if (fam.validate != nullptr) {
        const char *why = fam.validate(q, p);
        if (why != nullptr) return why;
    }
    if (q.scratch_floats != native_plan_scratch_floats(q, p))
        return "scratch_floats does not match the tile";
    return nullptr;
}

size_t native_plan_scratch_floats(
        const native_plan_t &plan, const native_problem_t &p) {
    const bool passes = !p.int8();
    if (passes && plan.kc >= p.K) return static_cast<size_t>(plan.mr) * plan.nr;
    // The K passes of rows calls keep the accumulators of every tile of a unit.
    const int tiles = passes ? std::max(1, plan.unit_tiles) : 1;
    return static_cast<size_t>(plan.mb) * plan.nr * tiles;
}

struct native_planner_t::cache_entry_t {
    native_problem_t problem;
    native_plan_t plan;
};

native_planner_t::native_planner_t(const UarchParams &uarch,
        std::unique_ptr<const native_config_source_t> override_source,
        std::unique_ptr<const native_config_source_t> table_source,
        std::unique_ptr<const native_config_source_t> rules_source,
        const native_accel_terms_t &accel, const native_hw_t *team_hw)
    : uarch_(uarch)
    , override_(std::move(override_source))
    , table_(std::move(table_source))
    , rules_(std::move(rules_source))
    , accel_(accel)
    , team_hw_(team_hw) {
    cache_ = std::make_unique<std::atomic<const cache_entry_t *>[]>(
            kNativePlanCacheSlots);
    for (size_t i = 0; i < kNativePlanCacheSlots; ++i)
        cache_[i].store(nullptr, std::memory_order_relaxed);
}

native_planner_t::~native_planner_t() {
    if (cache_ == nullptr) return;
    for (size_t i = 0; i < kNativePlanCacheSlots; ++i)
        delete cache_[i].load(std::memory_order_relaxed);
}

native_plan_t native_planner_t::plan(const native_problem_t &p) const noexcept {
    if (p.M > kNativePlanCacheMaxM) return resolve(p);
    // Slots only ever go from empty to an immutable entry, and an insert takes
    // the first empty slot of the window: p is before any empty slot.
    const size_t first = cache_slot(p);
    for (size_t j = 0; j < kCacheWindow; ++j) {
        const cache_entry_t *e
                = cache_[(first + j) & (kNativePlanCacheSlots - 1)].load(
                        std::memory_order_acquire);
        if (e == nullptr) break;
        if (e->problem == p) return e->plan;
    }
    const native_plan_t q = resolve(p);
    remember(p, q);
    return q;
}

void native_planner_t::remember(
        const native_problem_t &p, const native_plan_t &plan) const noexcept {
    // Allocated only once an empty slot is seen: a full window costs no
    // allocation.
    cache_entry_t *mine = nullptr;
    const size_t first = cache_slot(p);
    for (size_t j = 0; j < kCacheWindow; ++j) {
        std::atomic<const cache_entry_t *> &slot
                = cache_[(first + j) & (kNativePlanCacheSlots - 1)];
        const cache_entry_t *cur = slot.load(std::memory_order_acquire);
        if (cur == nullptr) {
            if (mine == nullptr) {
                mine = new (std::nothrow) cache_entry_t {p, plan};
                if (mine == nullptr) return;
            }
            if (slot.compare_exchange_strong(cur, mine,
                        std::memory_order_acq_rel, std::memory_order_acquire))
                return;
        }
        // Taken, by now or before: by p (a racing insert) or another problem.
        if (cur->problem == p) break;
    }
    delete mine;
}

bool native_planner_t::has_sources() const noexcept {
    return override_ != nullptr || table_ != nullptr || rules_ != nullptr;
}

native_plan_t native_planner_t::resolve(
        const native_problem_t &p) const noexcept {
    const UarchParams uarch = team_hw_ != nullptr
            ? native_team_uarch(uarch_, *team_hw_, p.threads)
            : uarch_;
    heuristic_params_t base = kBuiltInParams;
    if (team_hw_ != nullptr) {
        const std::vector<int> &places
                = native_hw_place_cores(*team_hw_, p.threads);
        base.place_cores = places.empty() ? nullptr : places.data();
        base.places = static_cast<int>(places.size());
    }
    if (!has_sources()) return heuristic_plan(p, uarch, base);
    // The checks and the warnings of the layers allocate; a call that finds
    // no memory for them gets the built-in plan.
    try {
        return resolve_layers(p, uarch, base);
    } catch (...) { return heuristic_plan(p, uarch, base); }
}

native_plan_t native_planner_t::resolve_layers(const native_problem_t &p,
        const UarchParams &uarch, const heuristic_params_t &base) const {
    const native_config_entry_t *const found[kLayerCount]
            = {rules_ != nullptr ? rules_->lookup(p) : nullptr,
                    table_ != nullptr ? table_->lookup(p) : nullptr,
                    override_ != nullptr ? override_->lookup(p) : nullptr};
    // Each layer without the keys the problem's INT8 scheme does not apply;
    // a layer left with no key is not applied.
    const native_config_entry_t *entries[kLayerCount] = {};
    native_config_t configs[kLayerCount];
    const bool scoped
            = p.int8() && p.int8_scheme != native_int8_scheme_t::per_channel;
    for (int i = 0; i < kLayerCount; ++i) {
        const native_config_entry_t *e = found[i];
        if (e == nullptr) continue;
        configs[i] = scoped
                ? native_config_for_scheme(e->config, p.int8_scheme, nullptr)
                : e->config;
        const bool dropped = scoped && !(configs[i] == e->config);
        if (dropped && !e->scope_noted.exchange(true, std::memory_order_relaxed)
                && apilog_verbose_enabled()) {
            std::string names;
            native_config_for_scheme(e->config, p.int8_scheme, &names);
            apilog_verbose("native BRGEMM: ", e->label, " sets ", names,
                    ", which an INT8 call of scheme ",
                    native_int8_scheme_name(p.int8_scheme), " does not apply");
        }
        if (!dropped || !configs[i].empty()) entries[i] = e;
    }
    bool keep[kLayerCount] = {};
    native_config_t merged;
    for (int i = 0; i < kLayerCount; ++i) {
        if (entries[i] == nullptr) continue;
        merge_native_config(merged, configs[i]);
        keep[i] = true;
    }
    if (!keep[0] && !keep[1] && !keep[2]) return heuristic_plan(p, uarch, base);

    // The plan of a merged config, or nullptr with why set.
    std::string bad;
    const auto legal = [&](const native_config_t &cfg, native_plan_t &out) {
        if (!check_native_config(cfg, bad)) return bad.c_str();
        out = heuristic_plan(p, uarch, apply_native_config(base, cfg));
        return validate_native_plan(out, p);
    };
    native_plan_t plan;
    if (legal(merged, plan) != nullptr) {
        // Rebuild from the highest layer down: each layer stays only if the
        // plan with it under the layers kept above it is legal, so a lower
        // layer never removes a higher one.  No layer kept: the heuristic
        // plan, which is always legal.
        plan = heuristic_plan(p, uarch, base);
        native_config_t kept;
        for (int i = kLayerCount - 1; i >= 0; --i) {
            keep[i] = false;
            const native_config_entry_t *e = entries[i];
            if (e == nullptr) continue;
            native_config_t trial = configs[i];
            merge_native_config(trial, kept);
            native_plan_t next;
            const char *why = legal(trial, next);
            if (why == nullptr) {
                kept = trial;
                plan = next;
                keep[i] = true;
            } else if (!e->warned.exchange(true, std::memory_order_relaxed)) {
                const uint32_t n = drop_warnings_.fetch_add(
                        1, std::memory_order_relaxed);
                if (n < kMaxDropWarnings) {
                    // A layer legal alone conflicts with the layers kept
                    // above it.
                    const std::string reason = why;
                    native_plan_t alone;
                    const bool conflict = !kept.empty()
                            && legal(configs[i], alone) == nullptr;
                    apilog_warning("native BRGEMM: ", e->label,
                            conflict ? " conflicts with a higher layer"
                                     : " gives an illegal plan",
                            " for M=", p.M, " N=", p.N, " K=", p.K,
                            " threads=", p.threads, " ", dtype_name(p), ": ",
                            reason, "; dropped");
                } else if (n == kMaxDropWarnings) {
                    apilog_warning(
                            "native BRGEMM: more entries are dropped "
                            "for some calls; the drops are no longer "
                            "logged");
                }
            }
        }
    }
    for (int i = 0; i < kLayerCount; ++i) {
        if (keep[i]) keep_layer(plan, kLayers[i], entries[i]);
    }
    return plan;
}

namespace {

/// Warns once of a refused ZENDNNL_MATMUL_NATIVE_UARCH.
void warn_machine_model() {
    const std::string &why = native_uarch_refusal();
    if (why.empty()) return;
    char text[256];
    std::snprintf(text, sizeof(text),
            "native BRGEMM: ZENDNNL_MATMUL_NATIVE_UARCH ignored: %s",
            why.c_str());
    apilog_warning(text);
}

/// Warns once where nothing describes the L3: the plans take the cores the
/// process runs on as one L3 domain.
void warn_assumed_domain() {
    if (!native_plan_domain_assumed(native_hw())) return;
    char text[224];
    std::snprintf(text, sizeof(text),
            "native BRGEMM: no L3 domain described; the plans take the %d "
            "cores the process runs on as one L3 domain sharing one L3 of the "
            "size the CPU reports (domain_threads sets another)",
            native_plan_uarch(native_hw()).l3_domain_cores);
    apilog_warning(text);
}

} // namespace

const native_planner_t &native_planner() {
    // Never destroyed: calls may still plan while static objects are
    // destroyed.
    static const native_planner_t *const planner = [] {
        warn_machine_model();
        warn_assumed_domain();
        return make_native_planner(std::getenv("ZENDNNL_MATMUL_NATIVE_CONFIG"),
                std::getenv("ZENDNNL_MATMUL_NATIVE_TUNING_FILE"))
                .release();
    }();
    return *planner;
}

std::unique_ptr<native_planner_t> make_native_planner(
        const char *config, const char *tuning_file) {
    std::unique_ptr<native_config_source_t> override_source;
    if (config != nullptr && *config != '\0')
        override_source = make_native_override_source(config);
    native_tuning_sources_t file;
    if (tuning_file != nullptr && *tuning_file != '\0')
        file = load_native_tuning_file(tuning_file, native_hw());
    const UarchParams uarch = file.uarch.empty()
            ? native_plan_uarch()
            : native_model_uarch(native_plan_uarch(native_hw()), file.uarch,
                      native_uarch_text());
    const native_accel_terms_t accel = file.uarch.empty()
            ? native_plan_accel()
            : native_model_accel(file.uarch, native_uarch_text());
    return std::make_unique<native_planner_t>(uarch, std::move(override_source),
            std::move(file.table), std::move(file.rules), accel, &native_hw());
}

UarchParams native_model_uarch(UarchParams base, std::string_view file_items,
        std::string_view variable_items) {
    std::string why;
    if (apply_native_uarch(base, file_items, why))
        base.dot_source = native_dot_source_t::file;
    if (!variable_items.empty()) apply_native_uarch(base, variable_items, why);
    return base;
}

native_accel_terms_t native_model_accel(
        std::string_view file_items, std::string_view variable_items) {
    native_accel_terms_t accel;
    UarchParams scratch;
    std::string why;
    apply_native_uarch(scratch, accel, file_items, why);
    if (!variable_items.empty())
        apply_native_uarch(scratch, accel, variable_items, why);
    return accel;
}

std::string native_plan_source_names(const native_plan_t &plan) {
    std::string names;
    for (int i = kLayerCount - 1; i >= 0; --i) {
        if (!has_layer(plan, kLayers[i])) continue;
        if (!names.empty()) names += '+';
        names += source_name(kLayers[i]);
    }
    return names.empty() ? source_name(native_plan_source_t::heuristic) : names;
}

native_config_t native_plan_config(const native_plan_t &plan) {
    native_config_t cfg;
    for (const native_config_entry_t *e :
            {plan.rules_entry, plan.table_entry, plan.override_entry}) {
        if (e != nullptr) merge_native_config(cfg, e->config);
    }
    if (plan.int8.scheme != native_int8_scheme_t::per_channel)
        cfg = native_config_for_scheme(cfg, plan.int8.scheme, nullptr);
    return cfg;
}

std::string native_plan_config_text(const native_plan_t &plan) {
    const std::string text = format_native_config(native_plan_config(plan));
    return text.empty() ? "-" : text;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
