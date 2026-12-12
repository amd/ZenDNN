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

#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/gmm_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "lowoha_operators/matmul/group_matmul/common/grp_matmul_machine.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/formats/formats.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/ntile_flat_parallel.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/families/gmm_families.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace ntile_flat_parallel {
namespace planner {

namespace {

using detail::block_group_t;
using detail::row_run_t;
using detail::unit_t;

/// A group's cost in the queue's balance, by its family.
struct cost_fn {
    const gmm_family_t &f;
    const gmm_family_ctx &x;
    double operator()(const int rows) const { return group_cost(f, x, rows); }
};

/// About `target` pieces of `groups` over the call, `g`'s share in proportion
/// to its cost, at most `room`.
int group_pieces(const block_group_t &g, const double total,
        const cost_fn &cost, const int target, const int room) {
    return std::clamp(
            static_cast<int>(std::lround(target * cost(g.rows) / total)), 1,
            room);
}

double groups_cost(
        const std::vector<block_group_t> &groups, const cost_fn &cost) {
    double total = 0.0;
    for (const block_group_t &g : groups)
        total += cost(g.rows);
    return total;
}

/// Cuts each group into runs of whole blocks: with `split_rows`, as many as
/// keep the source rows and the weights its units read about equal (each unit
/// reads its rows' source and its columns' weights, so sqrt(pieces * rows / N)
/// runs balance the two), else one.
void plan_runs(std::vector<row_run_t> &runs, std::vector<block_group_t> &groups,
        const int N, const int pack_nr, const cost_fn &cost, const int target,
        const bool split_rows) {
    const int col_blocks = N / pack_nr;
    const double total = groups_cost(groups, cost);
    runs.clear();
    for (block_group_t &g : groups) {
        int cuts = 1;
        if (split_rows) {
            const int pieces = group_pieces(
                    g, total, cost, target, col_blocks * g.blocks);
            cuts = std::clamp(
                    static_cast<int>(std::lround(std::sqrt(
                            static_cast<double>(pieces) * g.rows / N))),
                    1, g.blocks);
        }
        g.run = static_cast<int>(runs.size());
        g.runs = cuts;
        for (int q = 0; q < cuts; ++q) {
            const int r0 = g.block + g.blocks * q / cuts;
            const int r1 = g.block + g.blocks * (q + 1) / cuts;
            runs.push_back({r0, r1 - r0});
        }
    }
}

/// Appends, group by group in the order of `groups`, each group's `N` columns
/// cut into whole `pack_nr` blocks and crossed with runs of its row runs,
/// about `target` units over the call in proportion to each group's cost.
/// With `merge_runs`, a unit covers as many of the group's row runs as keep
/// its source rows and weights balanced for this projection's `N` (the row
/// runs were cut for the W13 projection), else one.
void plan_units(std::vector<unit_t> &out,
        const std::vector<block_group_t> &groups, const int N,
        const int pack_nr, const cost_fn &cost, const int target,
        const bool merge_runs) {
    const int col_blocks = N / pack_nr;
    const double total = groups_cost(groups, cost);
    for (const block_group_t &g : groups) {
        int cuts = g.runs;
        if (merge_runs) {
            const int pieces
                    = group_pieces(g, total, cost, target, col_blocks * g.runs);
            cuts = std::clamp(
                    static_cast<int>(std::lround(std::sqrt(
                            static_cast<double>(pieces) * g.rows / N))),
                    1, g.runs);
        }
        const int pieces
                = group_pieces(g, total, cost, target, col_blocks * cuts);
        const int col_cuts
                = std::clamp((pieces + cuts - 1) / cuts, 1, col_blocks);
        for (int p = 0; p < col_cuts; ++p) {
            const int b0 = col_blocks * p / col_cuts;
            const int b1 = col_blocks * (p + 1) / col_cuts;
            for (int q = 0; q < cuts; ++q) {
                const int r0 = g.runs * q / cuts;
                const int r1 = g.runs * (q + 1) / cuts;
                out.push_back({g.run + r0, r1 - r0, b0 * pack_nr,
                        (b1 - b0) * pack_nr});
            }
        }
    }
}

/// Reorders `n` units planned heaviest group first to take turns from the two
/// ends of the plan, so the heaviest groups' units, which keep the cores busy,
/// run beside the lightest groups', which mostly stream weights.
void take_turns(unit_t *units, const int n, std::vector<unit_t> &planned) {
    planned.assign(units, units + n);
    for (int k = 0; k < n; ++k)
        units[k] = planned[k % 2 == 0 ? k / 2 : n - 1 - k / 2];
}

/// The widest run of whole `step` columns of `col_bytes` L2 bytes each that
/// fits `l2_budget` bytes beside `chunk_rows` rows of `K` elements of `es`
/// bytes.
int l2_chunk_cols(const int K, const size_t es, const int step,
        const int64_t l2_budget, const int chunk_rows, const double col_bytes) {
    const double room = static_cast<double>(l2_budget)
            - static_cast<double>(chunk_rows) * K * es;
    const int cols = static_cast<int>(room / col_bytes);
    return std::max(cols / step * step, step);
}

const char *act_name(const nr32::epilogue ep) {
    switch (ep) {
        case nr32::epilogue::swiglu_pairs: return "swiglu_oai";
        case nr32::epilogue::silu_split: return "silu";
        case nr32::epilogue::gelu_split: return "gelu";
        default: return "none";
    }
}

} // namespace

gmm_machine_t runtime_machine() {
    gmm_machine_t m;
    m.l3_cores = grp_machine::machine().l3_domain_cores;
    return m;
}

gmm_call_plan_t plan_call(const gmm_problem_t &p, const call_settings &s,
        const int64_t l2_budget, const gmm_machine_t &m) {
    const call_knobs &k = s.k;
    gmm_call_plan_t c;
    c.prompt = p.phase == grp_matmul_phase::prompt;
    c.sweep = p.max_rows > k.sweep_rows;
    c.threads = p.threads;
    c.target = (c.prompt ? k.prompt_units : k.units) * p.threads;
    c.cost_wei_mult = k.cost_wei_mult;
    c.chunk_rows = k.chunk_rows;
    c.l2_budget = l2_budget;
    c.heavy_light = k.heavy_light;
    c.order = k.order;
    c.l3_cores = m.l3_cores;
    c.share_mib = k.share_mib;
    c.share_chunks = k.share_chunks;
    c.share_min_steps = k.share_min_steps;
    c.from_file = s.from_file;
    c.from_env = s.from_env;
    c.file_entry = s.file_entry;
    return c;
}

queue_t plan_queue(detail::scratch_t &S, const int *rows, const int n,
        const gmm_problem_t &p, const gmm_call_plan_t &c,
        const nr32::tile_plan &p13, const int K13, const nr32::tile_plan *p2,
        const int K2, const size_t es, const float wei_bytes) {
    const gmm_family_t &fam = family_of(p.format);
    const gmm_family_ctx x {p, c, wei_bytes};
    const cost_fn cost {fam, x};
    const bool sweep = c.sweep;
    S.blocks.clear();
    S.groups.clear();
    for (int e = 0; e < n; ++e) {
        const int first = static_cast<int>(S.blocks.size());
        for (int r = 0; r < rows[e]; r += kDecodeMaxM) {
            S.blocks.push_back(
                    {e, S.offset[e] + r, std::min(kDecodeMaxM, rows[e] - r)});
            if (!sweep) {
                S.groups.push_back({static_cast<int>(S.blocks.size()) - 1, 1,
                        S.blocks.back().rows});
            }
        }
        if (sweep && rows[e] > 0) {
            S.groups.push_back({first,
                    static_cast<int>(S.blocks.size()) - first, rows[e]});
        }
    }
    std::stable_sort(S.groups.begin(), S.groups.end(),
            [](const block_group_t &a, const block_group_t &b) {
        return a.rows > b.rows;
    });
    const int target = c.target;
    queue_t q;
    q.prompt = c.prompt;
    q.sweep = sweep;
    q.order = c.order;
    q.l3_cores = c.l3_cores;
    q.own_pin = test_api::s_ntile_flat_parallel_own_units_override.load(
            std::memory_order_relaxed);
    q.share_min_steps = c.share_min_steps;
    q.chunk13 = sweep ? l2_chunk_cols(K13, es, p13.step, c.l2_budget,
                                c.chunk_rows, chunk_col_bytes(fam, x, K13))
                      : p13.cols;
    plan_runs(S.runs, S.groups, p13.cols, p13.step, cost, target, sweep);
    q.num_runs = static_cast<int>(S.runs.size());
    S.queue.clear();
    plan_units(S.queue, S.groups, p13.cols, p13.step, cost, target,
            /*merge_runs=*/false);
    q.n13 = static_cast<int>(S.queue.size());
    if (p2 != nullptr) {
        q.chunk2 = sweep ? l2_chunk_cols(K2, es, p2->step, c.l2_budget,
                                   c.chunk_rows, chunk_col_bytes(fam, x, K2))
                         : p2->cols;
        plan_units(S.queue, S.groups, p2->cols, p2->step, cost, target, sweep);
    }
    q.n_units = static_cast<int>(S.queue.size());
    if (sweep && c.heavy_light) {
        take_turns(S.queue.data(), q.n13, S.planned);
        take_turns(S.queue.data() + q.n13, q.n_units - q.n13, S.planned);
    }
    // Sharing pays where the threads stream enough weights that when each
    // ends its units varies by more than the chunks cost.
    if (!sweep && c.share_chunks > 1) {
        double weight_bytes = 0.0;
        for (int u = 0; u < q.n_units; ++u) {
            weight_bytes += static_cast<double>(S.queue[u].width)
                    * (u < q.n13 ? K13 : K2) * wei_bytes;
        }
        q.shared = weight_bytes >= c.share_mib * (1 << 20) * c.threads;
    }
    if (q.shared) q.share_chunks = c.share_chunks;
    return q;
}

bool own_units_first(const int team, const queue_t &q) {
    if (q.order != unit_order::automatic) return q.order == unit_order::own;
    if (q.prompt) return false;
    if (q.own_pin >= 0) return q.own_pin != 0;
    return q.l3_cores <= 0 || team > q.l3_cores;
}

int l3_team_size(const int team, const int l3_cores) {
    return l3_cores <= 0 || l3_cores > team ? team : l3_cores;
}

std::string plan_line(const gmm_problem_t &p, const gmm_call_plan_t &c,
        const queue_t &q, const call_knobs &k) {
    const bool known = p.format >= 0 && p.format < nr32::kFormatCount;
    std::string source;
    if (c.file_entry != nullptr) source = std::string("file:") + c.file_entry;
    if (c.from_env != 0) source += source.empty() ? "env" : "+env";
    if (source.empty()) source = "builtin";
    char buf[640];
    std::snprintf(buf, sizeof(buf),
            "[GRP_MATMUL.NTILE_FLAT_PARALLEL.PLAN] api=%s fmt=%s family=%s "
            "act=%s phase=%s E=%d active=%d topk=%d tokens=%d rows=%d "
            "max_rows=%d threads=%d h=%d i=%d units=%d n13=%d runs=%d "
            "sweep=%d chunk13=%d chunk2=%d order=%s shared=%d "
            "share_chunks=%d source=%s cfg=",
            p.api == api_kind::routed ? "routed" : "grouped",
            known ? nr32::kFormats[p.format].name : "?",
            family_of(p.format).name, act_name(p.ep),
            p.phase == grp_matmul_phase::prompt ? "prompt" : "decode",
            p.experts, p.active, p.topk, p.tokens, p.rows, p.max_rows,
            p.threads, p.k13, intermediate(p), q.n_units, q.n13, q.num_runs,
            q.sweep ? 1 : 0, q.chunk13, q.chunk2,
            own_units_first(c.threads, q) ? "own" : "queue", q.shared ? 1 : 0,
            q.share_chunks, source.c_str());
    return buf + describe_call_settings(k, c.from_file | c.from_env);
}

} // namespace planner
} // namespace ntile_flat_parallel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
