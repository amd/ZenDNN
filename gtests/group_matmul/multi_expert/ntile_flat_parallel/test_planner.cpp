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

/// N-tile flat parallel's planner: at the built-in settings it plans every
/// call as the scheduler did before the planner took its decisions (a copy
/// of that scheduler is the reference here), its settings move the plans they
/// name, shape filters select their calls, and the plan line and the family
/// table say what they should.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>
#ifndef _WIN32
#include <sys/stat.h>
#endif

#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/engine/schedule.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/engine/scratch.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/formats/formats.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/ntile_flat_parallel.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/ntile_flat_parallel_config.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/families/gmm_families.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/gmm_planner.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/gmm_problem.hpp"
#include "nlohmann/json.hpp"

namespace {

namespace mm = zendnnl::lowoha::matmul;
namespace nfp = zendnnl::lowoha::matmul::ntile_flat_parallel;
namespace pl = zendnnl::lowoha::matmul::ntile_flat_parallel::planner;
namespace dt = zendnnl::lowoha::matmul::ntile_flat_parallel::detail;
using mm::grp_matmul_phase;
using mm::kDecodeMaxM;

// The reference: the unit queue as the scheduler planned it before the
// planner (engine/schedule.cpp at main 3c8a33fcb), verbatim but for names.
namespace ref {

struct queue_t {
    bool prompt = false;
    bool sweep = false;
    int n13 = 0;
    int n_units = 0;
    int num_runs = 0;
    int chunk13 = 0;
    int chunk2 = 0;
    nfp::unit_order order = nfp::unit_order::automatic;
    bool shared = false;
    int share_chunks = 1;
};

int share_cols(const int width, const int step, const int chunks) {
    const int part = ((width + chunks - 1) / chunks + step - 1) / step * step;
    return std::min(width, std::max(2 * step, part));
}

int group_pieces(const dt::block_group_t &g, const double total,
        const float wei_bytes, const int target, const int room) {
    const double cost = 16.0 * wei_bytes + g.rows;
    return std::clamp(
            static_cast<int>(std::lround(target * cost / total)), 1, room);
}

double groups_cost(
        const std::vector<dt::block_group_t> &groups, const float wei_bytes) {
    double total = 0.0;
    for (const dt::block_group_t &g : groups)
        total += 16.0 * wei_bytes + g.rows;
    return total;
}

void plan_runs(std::vector<dt::row_run_t> &runs,
        std::vector<dt::block_group_t> &groups, const int N, const int pack_nr,
        const float wei_bytes, const int target, const bool split_rows) {
    const int col_blocks = N / pack_nr;
    const double total = groups_cost(groups, wei_bytes);
    runs.clear();
    for (dt::block_group_t &g : groups) {
        int cuts = 1;
        if (split_rows) {
            const int pieces = group_pieces(
                    g, total, wei_bytes, target, col_blocks * g.blocks);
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

void plan_units(std::vector<dt::unit_t> &out,
        const std::vector<dt::block_group_t> &groups, const int N,
        const int pack_nr, const float wei_bytes, const int target,
        const bool merge_runs) {
    const int col_blocks = N / pack_nr;
    const double total = groups_cost(groups, wei_bytes);
    for (const dt::block_group_t &g : groups) {
        int cuts = g.runs;
        if (merge_runs) {
            const int pieces = group_pieces(
                    g, total, wei_bytes, target, col_blocks * g.runs);
            cuts = std::clamp(
                    static_cast<int>(std::lround(std::sqrt(
                            static_cast<double>(pieces) * g.rows / N))),
                    1, g.runs);
        }
        const int pieces
                = group_pieces(g, total, wei_bytes, target, col_blocks * cuts);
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

void take_turns(dt::unit_t *units, const int n, std::vector<dt::unit_t> &tmp) {
    tmp.assign(units, units + n);
    for (int k = 0; k < n; ++k)
        units[k] = tmp[k % 2 == 0 ? k / 2 : n - 1 - k / 2];
}

int l2_chunk_cols(const int K, const size_t es, const float wei_bytes,
        const int step, const int64_t l2_budget) {
    const double room = static_cast<double>(l2_budget)
            - static_cast<double>(kDecodeMaxM) * K * es;
    const int cols = static_cast<int>(room / (K * wei_bytes + 4.0));
    return std::max(cols / step * step, step);
}

/// The units, runs and blocks, and the left counts and shared chunks a
/// queue starts with.
struct planned_t {
    queue_t q;
    std::vector<dt::row_block_t> blocks;
    std::vector<dt::block_group_t> groups;
    std::vector<dt::row_run_t> runs;
    std::vector<dt::unit_t> queue;
    std::vector<int> left;
    std::vector<int> chunks;
};

planned_t plan_queue(const int *rows, const int *offset, const int n,
        const nfp::nr32::tile_plan &p13, const int K13,
        const nfp::nr32::tile_plan *p2, const int K2, const size_t es,
        const float wei_bytes, const int num_threads,
        const grp_matmul_phase phase, const nfp::call_knobs &k,
        const int64_t l2_budget) {
    planned_t out;
    std::vector<dt::unit_t> tmp;
    const bool prompt = phase == grp_matmul_phase::prompt;
    const bool sweep = *std::max_element(rows, rows + n) > k.sweep_rows;
    for (int e = 0; e < n; ++e) {
        const int first = static_cast<int>(out.blocks.size());
        for (int r = 0; r < rows[e]; r += kDecodeMaxM) {
            out.blocks.push_back(
                    {e, offset[e] + r, std::min(kDecodeMaxM, rows[e] - r)});
            if (!sweep) {
                out.groups.push_back({static_cast<int>(out.blocks.size()) - 1,
                        1, out.blocks.back().rows});
            }
        }
        if (sweep && rows[e] > 0) {
            out.groups.push_back({first,
                    static_cast<int>(out.blocks.size()) - first, rows[e]});
        }
    }
    std::stable_sort(out.groups.begin(), out.groups.end(),
            [](const dt::block_group_t &a, const dt::block_group_t &b) {
        return a.rows > b.rows;
    });
    const int target = (prompt ? k.prompt_units : k.units) * num_threads;
    queue_t &q = out.q;
    q.prompt = prompt;
    q.sweep = sweep;
    q.order = k.order;
    q.chunk13 = sweep ? l2_chunk_cols(K13, es, wei_bytes, p13.step, l2_budget)
                      : p13.cols;
    plan_runs(
            out.runs, out.groups, p13.cols, p13.step, wei_bytes, target, sweep);
    q.num_runs = static_cast<int>(out.runs.size());
    plan_units(out.queue, out.groups, p13.cols, p13.step, wei_bytes, target,
            false);
    q.n13 = static_cast<int>(out.queue.size());
    if (p2 != nullptr) {
        q.chunk2 = sweep ? l2_chunk_cols(K2, es, wei_bytes, p2->step, l2_budget)
                         : p2->cols;
        plan_units(out.queue, out.groups, p2->cols, p2->step, wei_bytes, target,
                sweep);
    }
    q.n_units = static_cast<int>(out.queue.size());
    if (sweep && k.heavy_light) {
        take_turns(out.queue.data(), q.n13, tmp);
        take_turns(out.queue.data() + q.n13, q.n_units - q.n13, tmp);
    }
    out.left.assign(static_cast<size_t>(q.num_runs), 0);
    for (int u = 0; u < q.n13; ++u)
        ++out.left[out.queue[u].run];
    if (!sweep && k.share_chunks > 1) {
        double weight_bytes = 0.0;
        for (int u = 0; u < q.n_units; ++u) {
            weight_bytes += static_cast<double>(out.queue[u].width)
                    * (u < q.n13 ? K13 : K2) * wei_bytes;
        }
        q.shared = weight_bytes >= k.share_mib * (1 << 20) * num_threads;
    }
    if (q.shared) {
        q.share_chunks = k.share_chunks;
        for (int u = 0; u < q.n_units; ++u) {
            const int width = out.queue[u].width;
            const int cols = share_cols(
                    width, u < q.n13 ? p13.step : p2->step, q.share_chunks);
            out.chunks.push_back((width + cols - 1) / cols);
        }
    }
    return out;
}

bool own_units_first(const int team, const bool prompt,
        const nfp::unit_order order, const int l3_cores) {
    if (order != nfp::unit_order::automatic)
        return order == nfp::unit_order::own;
    if (prompt) return false;
    return l3_cores <= 0 || team > l3_cores;
}

int l3_team_size(const int team, const int cores) {
    return cores <= 0 || cores > team ? team : cores;
}

} // namespace ref

/// Settings `k`, of which a config clause gave `env`.
nfp::call_settings settings_of(
        const nfp::call_knobs &k, const uint32_t env = 0) {
    nfp::call_settings s;
    s.k = k;
    s.from_env = env;
    return s;
}

/// One random call: its experts' rows, its projections and its settings.
struct draw_t {
    std::vector<int> rows, offset;
    nfp::nr32::tile_plan p13, p2;
    bool fused = true;
    int K13 = 0, K2 = 0;
    size_t es = 2;
    float wei_bytes = 2.0f;
    int threads = 1;
    int format = 0;
    nfp::call_knobs k;
    int64_t l2_budget = 0;
    int l3_cores = 0;
};

template <typename T>
T pick(std::mt19937_64 &g, std::initializer_list<T> values) {
    std::uniform_int_distribution<size_t> d(0, values.size() - 1);
    return *(values.begin() + d(g));
}

int uniform(std::mt19937_64 &g, const int lo, const int hi) {
    return std::uniform_int_distribution<int>(lo, hi)(g);
}

draw_t draw(std::mt19937_64 &g) {
    draw_t d;
    const int n = uniform(g, 0, 3) == 0
            ? uniform(g, 1, 256)
            : pick(g, {1, 2, 3, 8, 16, 32, 64, 72, 128, 256});
    d.rows.assign(static_cast<size_t>(n), 0);
    const int kind = uniform(g, 0, 4);
    for (int &r : d.rows) {
        switch (kind) {
            case 0: r = uniform(g, 0, 3) == 0 ? uniform(g, 0, 16) : 0; break;
            case 1: r = uniform(g, 0, 64); break;
            case 2: r = uniform(g, 0, 4096); break;
            case 3: r = pick(g, {0, 1, 63, 64, 65, 128, 129}); break;
            default: r = uniform(g, 0, 300); break;
        }
    }
    if (*std::max_element(d.rows.begin(), d.rows.end()) == 0)
        d.rows[static_cast<size_t>(uniform(g, 0, n - 1))] = uniform(g, 1, 8);
    d.offset.assign(static_cast<size_t>(n) + 1, 0);
    for (int e = 0; e < n; ++e)
        d.offset[e + 1] = d.offset[e] + d.rows[e];
    d.p13.step = pick(g, {32, 64});
    d.p13.cols = d.p13.step * uniform(g, 1, 448);
    d.p2.step = 32;
    d.p2.cols = 32 * uniform(g, 1, 224);
    d.fused = uniform(g, 0, 4) != 0;
    d.K13 = pick(g, {512, 704, 768, 1408, 1536, 2048, 2816, 4096, 7168});
    d.K2 = pick(g, {512, 704, 768, 1408, 1792, 4096, 14336});
    d.format = uniform(g, 0, nfp::nr32::kFormatCount - 1);
    d.es = d.format >= 2 ? 1 : 2;
    d.wei_bytes = nfp::nr32::kFormats[d.format].elem_bits / 8.0f;
    d.threads = uniform(g, 0, 2) == 0 ? uniform(g, 1, 256)
                                      : pick(g, {1, 8, 16, 31, 32, 64, 128});
    if (uniform(g, 0, 3) != 0) {
        d.k.units = uniform(g, 1, 8);
        d.k.prompt_units = uniform(g, 1, 16);
        d.k.sweep_rows = pick(g, {1, 8, 32, 64, 65, 128, 1 << 20});
        d.k.order = static_cast<nfp::unit_order>(uniform(g, 0, 2));
        d.k.heavy_light = uniform(g, 0, 1) != 0;
        d.k.share_mib = pick(g, {0.0, 0.5, 4.0, 64.0});
        d.k.share_chunks = uniform(g, 1, 16);
    }
    d.l2_budget = pick<int64_t>(g, {64 << 10, 256 << 10, 819200, 2 << 20});
    d.l3_cores = pick(g, {0, 8, 16, 32});
    return d;
}

pl::gmm_problem_t problem_of(const draw_t &d) {
    pl::gmm_problem_t p;
    p.format = d.format;
    p.fused = d.fused;
    p.experts = static_cast<int>(d.rows.size());
    p.k13 = d.K13;
    p.n13 = d.p13.cols;
    p.k2 = d.fused ? d.K2 : 0;
    p.n2 = d.fused ? d.p2.cols : 0;
    p.threads = d.threads;
    pl::set_rows(p, d.rows.data(), static_cast<int>(d.rows.size()));
    p.tokens = p.rows;
    return p;
}

TEST(NTileFlatParallelPlanner, PlansAsTheSchedulerDidAtTheBuiltInSettings) {
    std::mt19937_64 g(20261210);
    dt::scratch_t S;
    constexpr int kCases = 30000;
    for (int c = 0; c < kCases; ++c) {
        const draw_t d = draw(g);
        const int n = static_cast<int>(d.rows.size());
        const nfp::nr32::tile_plan *p2 = d.fused ? &d.p2 : nullptr;
        const pl::gmm_problem_t p = problem_of(d);
        const ref::planned_t want = ref::plan_queue(d.rows.data(),
                d.offset.data(), n, d.p13, d.K13, p2, d.K2, d.es, d.wei_bytes,
                d.threads, p.phase, d.k, d.l2_budget);

        S.offset = d.offset;
        pl::gmm_machine_t m;
        m.l3_cores = d.l3_cores;
        const pl::gmm_call_plan_t cp
                = pl::plan_call(p, settings_of(d.k), d.l2_budget, m);
        const nfp::planner::queue_t q = pl::plan_queue(S, d.rows.data(), n, p,
                cp, d.p13, d.K13, p2, d.K2, d.es, d.wei_bytes);
        dt::prepare_queue(S, q, d.p13, p2);

        SCOPED_TRACE("case " + std::to_string(c));
        ASSERT_EQ(q.prompt, want.q.prompt);
        ASSERT_EQ(q.sweep, want.q.sweep);
        ASSERT_EQ(q.n13, want.q.n13);
        ASSERT_EQ(q.n_units, want.q.n_units);
        ASSERT_EQ(q.num_runs, want.q.num_runs);
        ASSERT_EQ(q.chunk13, want.q.chunk13);
        ASSERT_EQ(q.chunk2, want.q.chunk2);
        ASSERT_EQ(q.order, want.q.order);
        ASSERT_EQ(q.shared, want.q.shared);
        ASSERT_EQ(q.share_chunks, want.q.share_chunks);
        ASSERT_EQ(S.blocks.size(), want.blocks.size());
        for (size_t i = 0; i < want.blocks.size(); ++i) {
            ASSERT_EQ(S.blocks[i].e, want.blocks[i].e);
            ASSERT_EQ(S.blocks[i].row, want.blocks[i].row);
            ASSERT_EQ(S.blocks[i].rows, want.blocks[i].rows);
        }
        ASSERT_EQ(S.groups.size(), want.groups.size());
        for (size_t i = 0; i < want.groups.size(); ++i) {
            ASSERT_EQ(S.groups[i].block, want.groups[i].block);
            ASSERT_EQ(S.groups[i].blocks, want.groups[i].blocks);
            ASSERT_EQ(S.groups[i].rows, want.groups[i].rows);
            ASSERT_EQ(S.groups[i].run, want.groups[i].run);
            ASSERT_EQ(S.groups[i].runs, want.groups[i].runs);
        }
        ASSERT_EQ(S.runs.size(), want.runs.size());
        for (size_t i = 0; i < want.runs.size(); ++i) {
            ASSERT_EQ(S.runs[i].block, want.runs[i].block);
            ASSERT_EQ(S.runs[i].blocks, want.runs[i].blocks);
        }
        ASSERT_EQ(static_cast<int>(want.queue.size()), q.n_units);
        for (int u = 0; u < q.n_units; ++u) {
            ASSERT_EQ(S.queue[u].run, want.queue[u].run) << "unit " << u;
            ASSERT_EQ(S.queue[u].runs, want.queue[u].runs) << "unit " << u;
            ASSERT_EQ(S.queue[u].col, want.queue[u].col) << "unit " << u;
            ASSERT_EQ(S.queue[u].width, want.queue[u].width) << "unit " << u;
        }
        for (int r = 0; r < q.num_runs; ++r)
            ASSERT_EQ(S.left[r].load(), want.left[r]) << "run " << r;
        if (q.shared) {
            for (int u = 0; u < q.n_units; ++u) {
                ASSERT_EQ(S.progress[u].chunks_left.load(), want.chunks[u])
                        << "unit " << u;
            }
        }
        for (const int team : {1, d.threads / 2 + 1, d.threads}) {
            ASSERT_EQ(pl::own_units_first(team, q),
                    ref::own_units_first(
                            team, want.q.prompt, want.q.order, d.l3_cores));
            ASSERT_EQ(pl::l3_team_size(team, q.l3_cores),
                    ref::l3_team_size(team, d.l3_cores));
        }
    }
}

/// The plan of `d` with settings `k`.
nfp::planner::queue_t plan_with(
        dt::scratch_t &S, const draw_t &d, const nfp::call_knobs &k) {
    const pl::gmm_problem_t p = problem_of(d);
    S.offset = d.offset;
    const pl::gmm_call_plan_t cp = pl::plan_call(
            p, settings_of(k), d.l2_budget, pl::gmm_machine_t {});
    return pl::plan_queue(S, d.rows.data(), static_cast<int>(d.rows.size()), p,
            cp, d.p13, d.K13, d.fused ? &d.p2 : nullptr, d.K2, d.es,
            d.wei_bytes);
}

/// A prompt call over 16 experts of uneven rows on 32 threads.
draw_t prompt_draw() {
    draw_t d;
    for (int e = 0; e < 16; ++e)
        d.rows.push_back(64 + 97 * e);
    d.offset.assign(17, 0);
    for (int e = 0; e < 16; ++e)
        d.offset[e + 1] = d.offset[e] + d.rows[e];
    d.p13.step = 64;
    d.p13.cols = 64 * 44;
    d.p2.step = 32;
    d.p2.cols = 32 * 88;
    d.K13 = 2816;
    d.K2 = 1408;
    d.threads = 32;
    d.l2_budget = 2 << 20;
    return d;
}

TEST(NTileFlatParallelPlanner, NewSettingsMoveTheirPlans) {
    dt::scratch_t S;
    const draw_t d = prompt_draw();
    const nfp::call_knobs base;
    const nfp::planner::queue_t q0 = plan_with(S, d, base);
    const std::vector<dt::unit_t> units0(S.queue.begin(), S.queue.end());
    ASSERT_TRUE(q0.sweep);

    // More source rows reserved leave narrower sweep chunks.
    nfp::call_knobs rows = base;
    rows.chunk_rows = 1024;
    const nfp::planner::queue_t q1 = plan_with(S, d, rows);
    EXPECT_LT(q1.chunk13, q0.chunk13);

    // Without the weight term a group's units follow its rows alone.
    nfp::call_knobs flat = base;
    flat.cost_wei_mult = 1e5;
    plan_with(S, d, flat);
    const std::vector<dt::unit_t> units1(S.queue.begin(), S.queue.end());
    bool moved = units1.size() != units0.size();
    for (size_t i = 0; !moved && i < units0.size(); ++i)
        moved = units1[i].width != units0[i].width
                || units1[i].col != units0[i].col;
    EXPECT_TRUE(moved);

    // A shared unit's chunks take at least `share_min_steps` steps.
    EXPECT_EQ(pl::share_cols(64 * 8, 64, 8, 2), 128);
    EXPECT_EQ(pl::share_cols(64 * 8, 64, 8, 1), 64);
    EXPECT_EQ(pl::share_cols(64 * 8, 64, 8, 4), 256);
}

/// A routed decode call of `experts` experts of `hidden` and `inter` with
/// `tokens` tokens on 32 threads, its busiest expert of `max_rows` rows.
pl::gmm_problem_t routed_problem(const int experts, const int hidden,
        const int inter, const int tokens, const int max_rows) {
    pl::gmm_problem_t p;
    p.format = 2;
    p.api = nfp::api_kind::routed;
    p.ep = nfp::nr32::epilogue::silu_split;
    p.fused = true;
    p.experts = experts;
    p.k13 = hidden;
    p.n13 = 2 * inter;
    p.k2 = inter;
    p.n2 = hidden;
    p.threads = 32;
    p.tokens = tokens;
    p.topk = 8;
    p.rows = tokens * 8;
    p.max_rows = max_rows;
    p.active = std::min(experts, p.rows);
    p.phase = mm::classify_grp_matmul_phase(max_rows);
    return p;
}

TEST(NTileFlatParallelPlanner, ShapeFiltersSelectTheirCalls) {
    mm::test_api::set_ntile_flat_parallel_config(
            "e=128,h=2816:units=3;i=1408-2048,tokens=1-8:share_chunks=8;"
            "act=gelu:units=5;max_rows=65-100000:prompt_units=9;"
            "dtype=s8:sweep_rows=32");
    EXPECT_TRUE(mm::test_api::ntile_flat_parallel_config_warnings().empty());
    nfp::setting_mask set = 0;

    // gemma-4's shapes take the first clause, its eight tokens the second.
    const pl::gmm_problem_t gemma = routed_problem(128, 2816, 704, 8, 6);
    const nfp::call_knobs a = nfp::call_knobs_for(gemma, &set);
    EXPECT_EQ(a.units, 3);
    EXPECT_EQ(a.share_chunks, 4);
    EXPECT_EQ(a.sweep_rows, 32);
    EXPECT_NE(set, 0u);

    const pl::gmm_problem_t qwen = routed_problem(128, 2048, 1408, 8, 7);
    const nfp::call_knobs b = nfp::call_knobs_for(qwen, &set);
    EXPECT_EQ(b.units, 2);
    EXPECT_EQ(b.share_chunks, 8);
    EXPECT_EQ(nfp::describe_call_settings(b, set),
            "sweep_rows=32,share_chunks=8");

    pl::gmm_problem_t gelu = qwen;
    gelu.ep = nfp::nr32::epilogue::gelu_split;
    gelu.tokens = 32;
    EXPECT_EQ(nfp::call_knobs_for(gelu, &set).units, 5);

    const pl::gmm_problem_t prompt = routed_problem(128, 2048, 1408, 512, 300);
    EXPECT_EQ(nfp::call_knobs_for(prompt, &set).prompt_units, 9);

    // Without a problem a shape clause selects no call.
    EXPECT_EQ(nfp::call_knobs_for(grp_matmul_phase::decode,
                      nfp::nr32::kFormats[2], nfp::api_kind::routed)
                      .units,
            2);
    EXPECT_EQ(nfp::call_knobs_for(grp_matmul_phase::decode,
                      nfp::nr32::kFormats[2], nfp::api_kind::routed)
                      .sweep_rows,
            32);

    // Plan settings and limits take no shape filter; bad ranges drop.
    mm::test_api::set_ntile_flat_parallel_config(
            "e=8:subtile_rows=8;topk=2:gather_rows=8;e=9-3:units=4;"
            "tokens=x:units=4;threads=1-2-3:units=4;act=relu:units=4;"
            "e=4,e=8:units=4");
    EXPECT_EQ(mm::test_api::ntile_flat_parallel_config_warnings().size(), 7u);
    mm::test_api::set_ntile_flat_parallel_config(nullptr);
}

TEST(NTileFlatParallelPlanner, PlanLineSaysThePlanAndItsSource) {
    dt::scratch_t S;
    const draw_t d = prompt_draw();
    nfp::call_knobs k;
    k.units = 3;
    const pl::gmm_problem_t p = problem_of(d);
    S.offset = d.offset;
    const pl::gmm_call_plan_t cp = pl::plan_call(
            p, settings_of(k, 1u), d.l2_budget, pl::gmm_machine_t {});
    const nfp::planner::queue_t q
            = pl::plan_queue(S, d.rows.data(), static_cast<int>(d.rows.size()),
                    p, cp, d.p13, d.K13, &d.p2, d.K2, d.es, d.wei_bytes);
    const std::string line = pl::plan_line(p, cp, q, k);
    EXPECT_EQ(line.rfind("[GRP_MATMUL.NTILE_FLAT_PARALLEL.PLAN] api=routed "
                         "fmt=bf16 family=bf16 act=none phase=prompt E=16 ",
                      0),
            0u)
            << line;
    EXPECT_NE(line.find(" units=" + std::to_string(q.n_units) + " "),
            std::string::npos)
            << line;
    EXPECT_NE(line.find(" sweep=1 "), std::string::npos) << line;
    EXPECT_NE(line.find(" source=env cfg=units=3"), std::string::npos) << line;

    const pl::gmm_call_plan_t builtin = pl::plan_call(
            p, settings_of(nfp::call_knobs {}), d.l2_budget, {});
    EXPECT_NE(pl::plan_line(p, builtin, q, nfp::call_knobs {})
                      .find(" source=builtin cfg=-"),
            std::string::npos);
}

TEST(NTileFlatParallelPlanner, SettingDocsListEverySettingOnce) {
    const std::vector<nfp::setting_doc> &docs = nfp::setting_docs();
    ASSERT_EQ(docs.size(), 18u);
    for (size_t i = 0; i < docs.size(); ++i) {
        for (size_t j = i + 1; j < docs.size(); ++j)
            EXPECT_STRNE(docs[i].name, docs[j].name);
        EXPECT_FALSE(docs[i].changes_bits) << docs[i].name;
        EXPECT_NE(docs[i].meaning, nullptr);
        EXPECT_NE(docs[i].builtin, nullptr);
    }
    // The built-in values are those the settings structs start with.
    const nfp::call_knobs k;
    EXPECT_EQ(k.share_min_steps, 2);
    EXPECT_EQ(k.cost_wei_mult, 16.0);
    EXPECT_EQ(k.chunk_rows, kDecodeMaxM);
    const std::vector<std::string> &filters = nfp::config_filters();
    EXPECT_EQ(filters.size(), 12u);
}

TEST(NTileFlatParallelPlanner, FamiliesFollowTheFormats) {
    ASSERT_EQ(pl::kFamilyCount, nfp::nr32::kFormatCount);
    for (int i = 0; i < pl::kFamilyCount; ++i)
        EXPECT_STREQ(pl::family_of(i).name, nfp::nr32::kFormats[i].name);
    EXPECT_STREQ(pl::family_of(1).builds_on, "bf16");
    EXPECT_STREQ(pl::family_of(3).builds_on, "s8");
    // Every hook is the core rule today.
    for (const pl::gmm_family_t &f : pl::kFamilies) {
        EXPECT_EQ(f.group_cost, nullptr) << f.name;
        EXPECT_EQ(f.chunk_col_bytes, nullptr) << f.name;
    }
}

/// A file of the test's temp directory holding `text`, named `name` and a
/// random suffix (tests may run side by side), removed when it goes.
struct temp_file {
    std::string path;
    temp_file(const std::string &name, const std::string &text)
        : path(::testing::TempDir() + name + "."
                  + std::to_string(std::random_device {}())) {
        std::ofstream(path) << text;
    }
    ~temp_file() { std::remove(path.c_str()); }
};

/// Reads the environment's tuning file and config again when it goes, as a
/// test that `ASSERT`s out must.
struct tuning_restore {
    ~tuning_restore() { mm::test_api::set_ntile_flat_parallel_config(nullptr); }
};

TEST(NTileFlatParallelPlanner, TuningEntriesApplyWholeThenTheConfig) {
    const tuning_restore restore;
    const temp_file file("gmm_tuning.json", R"({
  "format": "zendnnl-grp-matmul-ntile-flat-parallel-tuning",
  "version": 1,
  "hardware": {"cores": {"min": 1}},
  "entries": [
    {"id": "gemma-decode",
     "match": {"dtype": "s8", "phase": "decode", "e": 128, "h": 2816},
     "config": {"units": 4, "share_chunks": 8, "unit_order": "queue"}},
    {"id": "s8", "match": {"dtype": "s8"},
     "config": {"units": 5, "subtile_rows": 8}},
    {"id": "bad", "match": {"dtype": "s8", "e": "x"}, "config": {"units": 3}},
    {"id": "limit", "config": {"gather_rows": 8}},
    {"id": "tokens", "match": {"tokens": {"min": 1, "max": 8}},
     "config": {"heavy_light": false}}
  ]})");
    mm::test_api::set_ntile_flat_parallel_tuning("units=3", file.path.c_str());
    EXPECT_EQ(mm::test_api::ntile_flat_parallel_config_warnings().size(), 2u);

    // gemma-4's shape takes its entry whole, then the config's units.
    const nfp::call_settings g
            = nfp::call_settings_for(routed_problem(128, 2816, 704, 8, 6));
    EXPECT_EQ(g.k.units, 3);
    EXPECT_EQ(g.k.share_chunks, 8);
    EXPECT_EQ(g.k.order, nfp::unit_order::queue);
    ASSERT_NE(g.file_entry, nullptr);
    EXPECT_STREQ(g.file_entry, "gemma-decode");
    EXPECT_EQ(nfp::describe_call_settings(g.k, g.from_file | g.from_env),
            "units=3,unit_order=queue,share_chunks=8");
    EXPECT_NE(g.from_env, 0u);

    // Another s8 shape takes the next entry that holds.
    const nfp::call_settings q
            = nfp::call_settings_for(routed_problem(128, 2048, 1408, 8, 7));
    ASSERT_NE(q.file_entry, nullptr);
    EXPECT_STREQ(q.file_entry, "s8");
    EXPECT_EQ(q.k.units, 3);
    EXPECT_EQ(q.k.share_chunks, 4);

    // A bf16 call of eight tokens takes the tokens entry.
    pl::gmm_problem_t bf16 = routed_problem(128, 2048, 1408, 8, 7);
    bf16.format = 0;
    const nfp::call_settings b = nfp::call_settings_for(bf16);
    ASSERT_NE(b.file_entry, nullptr);
    EXPECT_STREQ(b.file_entry, "tokens");
    EXPECT_FALSE(b.k.heavy_light);
    bf16.tokens = 64;
    EXPECT_EQ(nfp::call_settings_for(bf16).file_entry, nullptr);

    // Calls no shape filter selects take the first entry without one, and
    // plans of s8 its plan setting.
    EXPECT_EQ(nfp::call_knobs_for(grp_matmul_phase::decode,
                      nfp::nr32::kFormats[2], nfp::api_kind::routed)
                      .units,
            3);
    EXPECT_EQ(nfp::plan_knobs_for(nfp::nr32::kFormats[2], nfp::api_kind::routed)
                      .subtile_rows,
            8);
    EXPECT_EQ(nfp::plan_knobs_for(nfp::nr32::kFormats[0], nfp::api_kind::routed)
                      .subtile_rows,
            16);

    // The plan line names the entry.
    dt::scratch_t S;
    const draw_t d = prompt_draw();
    const pl::gmm_problem_t p = problem_of(d);
    S.offset = d.offset;
    const pl::gmm_call_plan_t cp
            = pl::plan_call(p, g, d.l2_budget, pl::gmm_machine_t {});
    const nfp::planner::queue_t qq
            = pl::plan_queue(S, d.rows.data(), static_cast<int>(d.rows.size()),
                    p, cp, d.p13, d.K13, &d.p2, d.K2, d.es, d.wei_bytes);
    EXPECT_NE(pl::plan_line(p, cp, qq, g.k)
                      .find(" source=file:gemma-decode+env "),
            std::string::npos);
}

// Each file gives one warning and no entry, and none blocks the first call.
TEST(NTileFlatParallelPlanner,
        TuningFilesForOtherMachinesOrFormatsGiveNothing) {
    const tuning_restore restore;
    const std::string head
            = R"({"format": "zendnnl-grp-matmul-ntile-flat-parallel-tuning",
  "version": 1, )";
    const std::string entry
            = R"("entries": [{"id": "a", "config": {"units": 7}}]})";
    const temp_file other("gmm_other.json",
            head + R"("hardware": {"l2_kib": 1, "isa": ["avx512f"]}, )"
                    + entry);
    const temp_file version("gmm_version.json",
            R"({"format": "zendnnl-grp-matmul-ntile-flat-parallel-tuning",
  "version": 4294967297, )"
                    + entry);
    const temp_file bad_isa("gmm_isa.json",
            head + R"("hardware": {"isa": ["avx512f", 3]}, )" + entry);
    const temp_file misspelled(
            "gmm_key.json", head + R"("hardwre": {"l2_kib": 1}, )" + entry);
    const temp_file entry_key("gmm_entry_key.json",
            head + R"("entries": [{"id": "a", "mtch": {"dtype": "s8"}, "config": {"units": 7}}]})");
    const temp_file bad_id("gmm_id.json",
            head + R"("entries": [{"id": "has space", "config": {"units": 7}}]})");
    const temp_file deep("gmm_deep.json",
            head + "\"meta\": " + std::string(200, '[') + std::string(200, ']')
                    + ", " + entry);
    const temp_file broken("gmm_broken.json", "{not json");
    // Keys that would write settings or filters of their own into the clause.
    const temp_file config_key("gmm_config_key.json",
            head + R"("entries": [{"id": "a", "config": {"units=7,share_mib": 0}}]})");
    const temp_file match_key("gmm_match_key.json",
            head + R"("entries": [{"id": "a", "match": {"e=1:units": 7}, "config": {"units": 7}}]})");
    // Ranges that would hold for every machine.
    const temp_file empty_range("gmm_empty_range.json",
            head + R"("hardware": {"cores": {}}, )" + entry);
    const temp_file loose_range("gmm_loose_range.json",
            head + R"("hardware": {"cores": {"mn": 100000}}, )" + entry);
    std::vector<std::string> paths = {other.path, version.path, bad_isa.path,
            misspelled.path, entry_key.path, bad_id.path, deep.path,
            broken.path, config_key.path, match_key.path, empty_range.path,
            loose_range.path, ::testing::TempDir() + "gmm_missing.json",
            ::testing::TempDir()};
#ifndef _WIN32
    const std::string fifo = ::testing::TempDir() + "gmm_fifo."
            + std::to_string(std::random_device {}());
    ASSERT_EQ(mkfifo(fifo.c_str(), 0600), 0);
    paths.push_back(fifo);
#endif
    for (const std::string &path : paths) {
        mm::test_api::set_ntile_flat_parallel_tuning(nullptr, path.c_str());
        EXPECT_EQ(
                mm::test_api::ntile_flat_parallel_config_warnings().size(), 1u)
                << path;
        EXPECT_EQ(nfp::call_knobs_for(grp_matmul_phase::decode,
                          nfp::nr32::kFormats[0], nfp::api_kind::routed)
                          .units,
                2)
                << path;
    }
#ifndef _WIN32
    std::remove(fifo.c_str());
#endif
}

// A later entry whose id an earlier entry has is dropped, so the plan line's
// source=file:<id> names one entry.
TEST(NTileFlatParallelPlanner, ALaterEntryWithATakenIdIsDropped) {
    const tuning_restore restore;
    const temp_file file("gmm_dup.json",
            R"({"format": "zendnnl-grp-matmul-ntile-flat-parallel-tuning",
  "version": 1, "entries": [
    {"id": "a", "match": {"phase": "decode"}, "config": {"units": 3}},
    {"id": "a", "config": {"units": 7}}]})");
    mm::test_api::set_ntile_flat_parallel_tuning(nullptr, file.path.c_str());
    EXPECT_EQ(mm::test_api::ntile_flat_parallel_config_warnings().size(), 1u);
    EXPECT_EQ(nfp::call_knobs_for(grp_matmul_phase::decode,
                      nfp::nr32::kFormats[0], nfp::api_kind::routed)
                      .units,
            3);
    EXPECT_EQ(nfp::call_knobs_for(grp_matmul_phase::prompt,
                      nfp::nr32::kFormats[0], nfp::api_kind::routed)
                      .units,
            2);
}

// A tuner writes the schema's built-ins back as they are: each must parse.
TEST(NTileFlatParallelSchema, BuiltinsParse) {
    const tuning_restore restore;
    for (const auto &s : nfp::setting_docs()) {
        const std::string text = std::string(s.name) + "=" + s.builtin;
        mm::test_api::set_ntile_flat_parallel_config(text.c_str());
        EXPECT_TRUE(mm::test_api::ntile_flat_parallel_config_warnings().empty())
                << text;
    }
    mm::test_api::set_ntile_flat_parallel_config("l2_frac=auto");
    EXPECT_EQ(nfp::plan_knobs_for(nfp::nr32::kFormats[0], nfp::api_kind::routed)
                      .l2_frac,
            0.0);
}

TEST(NTileFlatParallelSchema, SchemaDump) {
    const std::string text = nfp::schema_json();
    std::printf(
            "BEGIN NTILE_FLAT_PARALLEL SCHEMA\n%s\nEND NTILE_FLAT_PARALLEL "
            "SCHEMA\n",
            text.c_str());
    const nlohmann::json j = nlohmann::json::parse(text);
    EXPECT_EQ(j["format"], "zendnnl-grp-matmul-ntile-flat-parallel-schema");
    EXPECT_EQ(j["settings"].size(), nfp::setting_docs().size());
    EXPECT_EQ(j["filters"].size(), nfp::config_filters().size());
    EXPECT_EQ(
            j["formats"].size(), static_cast<size_t>(nfp::nr32::kFormatCount));
    EXPECT_EQ(j["families"].size(), static_cast<size_t>(pl::kFamilyCount));
    EXPECT_EQ(j["tuning_file"]["format"],
            "zendnnl-grp-matmul-ntile-flat-parallel-tuning");
    EXPECT_TRUE(j["machine"].contains("l2_kib"));
    EXPECT_EQ(j["plan_line"]["signature"].size(), 9u);
}

} // namespace
