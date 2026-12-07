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

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_passes.hpp"

#include <algorithm>
#include <cstdint>

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_family_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_machine.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_utils.hpp"

#include "lowoha_operators/matmul/matmul_native/common/native_numerics.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

namespace {

/// Words of K (the weight's K values a word) an L1 pass of the single row
/// block of more than l1_pass_max_mb rows takes at least; a shorter pass
/// re-reads the block's accumulators more often than it saves of the slab.
constexpr int64_t kTallPassWords = 192;

/// Percents of L1 of the L1 pass by the rule (l1_pct -1) in a decode block
/// (native_decode_pass_block): a weight whose share of each L2 cache of the
/// plan's workers (native_plan_l2_caches) fits that L2 (an INT8 weight) or an
/// eighth of it (a BF16 one: the column tiles of the busiest L2), of a tile
/// whose B slab over all of K exceeds L1; a BF16 weight that does not fit those
/// L2 caches, in a block of more than kStreamPassCalls calls of the tallest
/// kernels, where an L3 domain holds at most kNativeWideDomainCores cores.
/// Every other block of the L1 pass takes kL1SharePct.
constexpr int kL1FitPct = 75;
constexpr int kL1StreamPct = 150;
constexpr int kL1SharePct = 100;
constexpr int kStreamPassCalls = 4;

} // namespace

bool native_l1_pass_rows(const native_plan_t &q, const heuristic_params_t &hp,
        int rows, int mb) {
    return rows > 0 && 2 * rows <= mb
            && (mb <= hp.l1_pass_max_mb
                    || (q.m_blocks == 1 && mb <= hp.decode_m));
}

int64_t native_fit_pass_k(const native_problem_t &p, const UarchParams &uarch,
        int team, int dt, int mb, int esz, int slab_cols) {
    const int64_t domain = static_cast<int64_t>(uarch.l3_domain_bytes);
    const int bits = native_format(p.wei_dt).geometry.elem_bits;
    const int64_t weight_bits = static_cast<int64_t>(p.N) * p.K * bits;
    if (domain <= 0 || weight_bits <= 6 * domain) return 0;
    const int64_t l2 = static_cast<int64_t>(uarch.l2_bytes);
    if (weight_bits <= 8 * domain * ceil_div(team, std::max(1, dt)))
        return l2 / 4 / (static_cast<int64_t>(mb) * esz);
    return l2 / (static_cast<int64_t>(slab_cols) * bits);
}

bool native_short_tall_pass(const native_problem_t &p, const native_plan_t &q,
        const heuristic_params_t &hp, int64_t fit, int64_t l1, int64_t equal) {
    return fit == 0 && q.mb > hp.l1_pass_max_mb
            && std::min(l1, equal)
            < kTallPassWords * native_format(p.wei_dt).geometry.k_per_word;
}

int native_plan_l2_caches(const native_plan_t &q, const native_machine_t &m,
        int team, const heuristic_params_t &hp) {
    return hp.place_cores != nullptr && hp.places > 0
            ? native_places_threads_cores(
                      q.threads, team, hp.place_cores, hp.places)
            : native_team_threads_cores(q.threads, team, m.physical_cores);
}

bool native_decode_pass_block(const native_problem_t &p, const native_plan_t &q,
        const heuristic_params_t &hp) {
    return hp.l1_pct <= 0 && q.m_blocks == 1 && q.mb <= hp.l1_pass_max_mb
            && q.mb > 2 * kNativeMaxCallRows
            && native_format(p.wei_dt).geometry.k_per_word > 1;
}

int native_l1_pass_pct(const native_plan_ctx_t &c, const native_plan_t &q,
        int slab_cols, native_l1_rule_t rule) {
    const native_problem_t &p = c.p;
    const UarchParams &uarch = c.uarch;
    const heuristic_params_t &hp = c.hp;
    if (hp.l1_pct > 0) return hp.l1_pct;
    if (!native_decode_pass_block(p, q, hp)) return kL1SharePct;
    const int bits = native_format(p.wei_dt).geometry.elem_bits;
    const int64_t weight_bits = static_cast<int64_t>(p.N) * p.K * bits;
    const int l2_caches
            = std::max(1, native_plan_l2_caches(q, c.machine, p.threads, hp));
    const int64_t l2_bits = 8 * static_cast<int64_t>(uarch.l2_bytes);
    if (weight_bits > l2_bits * l2_caches)
        return rule == native_l1_rule_t::rows_stream
                        && q.mb > kStreamPassCalls * kNativeMaxCallRows
                        && !c.machine.wide_domain
                ? kL1StreamPct
                : kL1SharePct;
    const int64_t slab_bits = static_cast<int64_t>(slab_cols) * p.K * bits;
    const bool slab_over_l1
            = slab_bits > 8 * static_cast<int64_t>(uarch.l1d_bytes);
    const int64_t cache_bits
            = static_cast<int64_t>(ceil_div(q.n_tiles, l2_caches)) * slab_bits;
    const bool fits
            = rule == native_l1_rule_t::int8_fit || 8 * cache_bits <= l2_bits;
    return slab_over_l1 && fits ? kL1FitPct : kL1SharePct;
}

void native_rows_k_passes(const native_plan_ctx_t &c, native_plan_t &q,
        const native_rows_passes_t &o) {
    const native_problem_t &p = c.p;
    const UarchParams &uarch = c.uarch;
    const heuristic_params_t &hp = c.hp;
    const int M = p.M, K = p.K;
    const int esz = c.esz;
    const int dt = c.dt;
    const int kc = static_cast<int>(static_cast<int64_t>(uarch.l2_bytes)
            * hp.bf16_l2_pct / 100 / (q.nr * esz));
    if (kc < K) q.kc = std::max(std::max(2, hp.min_pass_k), kc & ~1);
    if (hp.kc_split == native_kc_split_t::equal && q.kc < K)
        q.kc = (ceil_div(K, ceil_div(K, q.kc)) + 1) & ~1;
    // A block of a few row calls reads each pass's B slab from L1 after its
    // first call when the slab and one call's A rows fit the l1_pct share
    // of L1 (native_l1_pass_pct), a taller single row block by the weight's
    // fit (native_fit_pass_k); the passes are equal.  A call of more than
    // l1_max_m rows keeps the passes of the L2 rule.
    if (o.l1_always
            || (c.on.l1_pass && M <= o.l1_max_m
                    && native_l1_pass_rows(q, hp, q.mr, q.mb))) {
        const int64_t fit = q.mb > hp.l1_pass_max_mb
                ? native_fit_pass_k(p, uarch, q.threads, dt, q.mb, esz, q.nr)
                : 0;
        const int pct = o.l1_pct > 0 && hp.l1_pct <= 0
                ? o.l1_pct
                : native_l1_pass_pct(c, q, q.nr, native_l1_rule_t::rows_stream);
        const int64_t l1 = fit > 0 ? fit
                                   : static_cast<int64_t>(uarch.l1d_bytes) * pct
                        / 100 / ((q.nr + q.mr) * static_cast<int64_t>(esz));
        const int64_t pass = std::max<int64_t>(std::max(2, hp.min_pass_k),
                                     std::min<int64_t>(kc, l1))
                & ~int64_t {1};
        if (pass < K) {
            const int64_t passes = (K + pass - 1) / pass;
            const int64_t equal
                    = ((K + passes - 1) / passes + 1) & ~int64_t {1};
            if (!native_short_tall_pass(p, q, hp, fit, l1, equal))
                q.kc = static_cast<int>(equal);
        }
    }
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
