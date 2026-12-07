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

// The cost model of the native BRGEMM plan (native_cost_model.hpp) and the
// decisions it takes over in the built-in plan, on two cache hierarchies of
// 48 KiB L1d and 1 MiB L2: L3 domains of 8 cores and 32 MiB, and of 32
// cores and 128 MiB (a 32-thread team in one domain, a 64-thread team over
// two).  A BF16 tile of 32 columns takes 8 rows per call where 12 rows leave
// a short last call (on the 8-thread domains while the workers' weight
// streams are short), and above decode_m where taller calls cost more (the
// 32-thread domains); two row groups of half the team take a single row
// block where the team's threads share one L3 domain, never where a column
// group's threads span domains, and only where they balance a slice of
// whole tiles, split the rows evenly, and a column tile's slab over K fits
// L2 and the call's weights fit L3.  Where one core streams slower than its
// share of its domain's link (the 32-thread domains; not the 16-thread
// domains of 32 MiB, where the two rates tie), a long weight stream decides
// how a single row block takes K: a block whose worker computes longer than
// it streams takes the long K pass, one that streams longer than it
// computes M blocks of 6 rows.  A single per-channel INT8 row
// block takes two row groups under the same bounds, and with cm_int8_l1_pct
// 6 rows per call and a shorter L1 pass for three calls.  FP32, per-group
// INT8 and tiles of fewer than 32 columns keep the rules' plan; pins and the
// switch keep their meaning; every plan stays legal.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_tile_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/int8/native_int4_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_family_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_grid.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_passes.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_file.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"
#include "matmul_native/native_brgemm_test_utils.hpp"
#include "matmul_native/native_cost_model_test_utils.hpp"

namespace {

using namespace native_brgemm_test::cost_model;

// The options a family sets on the core's steps of rows calls, which no row
// of today sets (each default is the core's step): native_rows_passes_t's
// l1_always takes the L1 pass whatever the switch, a call of more than
// l1_max_m rows keeps the passes of the L2 rule, and l1_pct gives the pass
// its share of L1 where the l1_pct key is at its rule; native_rows_model_t's
// short_rows false weighs no variant of cm_short_rows rows per call.
TEST(NativeCostModel, OptionsOfTheRowsSteps) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs the BF16 kernels";
    const nat::UarchParams &u = domains8();
    const nat::native_problem_t p = problem(64, 4096, 4096, 8, true);
    const auto passes = [&](const nat::heuristic_params_t &hp,
                                const nat::native_rows_passes_t &o) {
        const nat::native_plan_ctx_t c = nat::native_plan_ctx(p, u, hp);
        nat::native_plan_t q = nat::native_rules_plan(p, u, hp);
        q.kc = p.K;
        nat::native_rows_k_passes(c, q, o);
        return q.kc;
    };
    const nat::heuristic_params_t on = params(""), off = params("l1_pass=0");
    const int l1 = passes(on, {}), l2 = passes(off, {});
    ASSERT_NE(l1, l2) << "the block takes the L1 pass";
    nat::native_rows_passes_t always;
    always.l1_always = true;
    EXPECT_EQ(passes(off, always), l1);
    nat::native_rows_passes_t fewer;
    fewer.l1_max_m = p.M - 1;
    EXPECT_EQ(passes(on, fewer), l2);
    nat::native_rows_passes_t share;
    share.l1_pct = 40;
    EXPECT_EQ(passes(on, share), passes(params("l1_pct=40"), {}));
    EXPECT_NE(passes(on, share), l1);
    EXPECT_EQ(
            passes(params("l1_pct=60"), share), passes(params("l1_pct=60"), {}))
            << "the key's share wins over the family's";

    const nat::native_problem_t s = problem(1024, 4096, 4096, 32, true);
    const nat::heuristic_params_t hp;
    const nat::native_plan_ctx_t c = nat::native_plan_ctx(s, domains32(), hp);
    const nat::native_plan_t r = nat::native_rules_plan(s, domains32(), hp);
    ASSERT_EQ(nat::native_rows_model_plan(c, r, {}).mr, 8) << text(r);
    nat::native_rows_model_t no_short;
    no_short.short_rows = false;
    EXPECT_EQ(nat::native_rows_model_plan(c, r, no_short).mr, r.mr);
}

// The default machine model prices every compute path: UarchParams'
// constructor spells out one dot entry a path, and a path without its
// entry would take zero dot products a cycle.
TEST(NativeCostModel, EveryDotPathHasItsDefault) {
    const nat::UarchParams u;
    for (int i = 0; i < nat::kNativeDotPaths; ++i) {
        EXPECT_GT(u.dot[i].ipc, 0.0) << nat::kNativeDotPathNames[i];
        EXPECT_GT(u.dot[i].latency, 0) << nat::kNativeDotPathNames[i];
    }
}

// A tile of 16 rows takes two calls of 8 rows and the L1 pass of two full
// calls instead of a call of 12 rows and one of 4, on both hierarchies and on
// a team of two domains; a block of 12 rows keeps its one call of 12, and 32
// rows (12, 12 and 8) keep 12 rows per call.
TEST(NativeCostModel, RowsPerCallWithTheRemainder) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    for (const nat::UarchParams *u : kBoth)
        for (const int threads : {32, 64}) {
            SCOPED_TRACE("domain " + std::to_string(u->l3_domain_cores)
                    + " threads " + std::to_string(threads));
            const nat::native_plan_t before
                    = rules(*u, 16, 4096, 4096, threads);
            EXPECT_EQ(before.mr, 12);
            EXPECT_EQ(before.kc, 4096);
            const nat::native_plan_t q = plan(*u, 16, 4096, 4096, threads);
            EXPECT_EQ(q.mr, 8) << text(q);
            EXPECT_EQ(q.mb, 16);
            EXPECT_LT(q.kc, 4096) << text(q);
            EXPECT_EQ(q.kc % 2, 0);
            EXPECT_EQ(plan(*u, 12, 4096, 4096, threads).mr, 12);
            if (u == &domains8() || threads == 64) {
                EXPECT_EQ(plan(*u, 32, 4096, 4096, threads).mr, 12);
            }
        }
}

// The price of a call of more than 8 rows defaults to 12.5 percent per
// doubling of the threads of an L3 domain past 8: none on the 8-thread
// domains, 25 percent on the 32-thread ones.  Above decode_m a block of 192
// rows then takes calls of 8 rows on the 32-thread domain, whether or not K
// makes the source rows a multiple of 4 KiB apart, and keeps the rules' plan
// on the 8-thread domains.
TEST(NativeCostModel, ShortRowsAboveDecodeM) {
    const nat::heuristic_params_t hp;
    EXPECT_DOUBLE_EQ(nat::native_plan_tall_pct(domains8(), hp), 0.0);
    EXPECT_DOUBLE_EQ(nat::native_plan_tall_pct(domains32(), hp), 25.0);
    EXPECT_DOUBLE_EQ(nat::native_plan_tall_pct(caches(512, 256), hp), 50.0);
    EXPECT_DOUBLE_EQ(
            nat::native_plan_tall_pct(domains8(), params("cm_tall_pct=3")),
            3.0);
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    for (const int K : {1536, 2560, 4096, 5120}) {
        SCOPED_TRACE("K " + std::to_string(K));
        const nat::native_plan_t q = plan(domains32(), 1024, 4096, K, 32);
        EXPECT_EQ(q.mr, 8) << text(q);
        EXPECT_EQ(q.mb, rules(domains32(), 1024, 4096, K, 32).mb);
        EXPECT_TRUE(same(plan(domains8(), 1024, 4096, K, 32),
                rules(domains8(), 1024, 4096, K, 32)));
        // The 8-thread domains with the wide domain's price take 8 rows, and
        // the wide domain without a price keeps the rules' plan.
        EXPECT_EQ(nat::heuristic_plan(problem(1024, 4096, K, 32, true),
                          domains8(), params("cm_tall_pct=25"))
                          .mr,
                8);
        EXPECT_TRUE(same(nat::heuristic_plan(problem(1024, 4096, K, 32, true),
                                 domains32(), params("cm_tall_pct=0")),
                rules(domains32(), 1024, 4096, K, 32)));
    }
}

// Two row groups of 16 threads take M = 32 and 55 of a slice of 2.5 column
// tiles a thread (N 2560) where the 32 threads share one L3 domain; over
// 8-thread domains a column group's two threads sit in different domains,
// and on a 64-thread team over two 32-thread domains in both: each would
// stream every weight tile from memory once per domain, and the plan keeps
// the slice.
TEST(NativeCostModel, RowGroupsInsideOneL3Domain) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    for (const int M : {32, 55}) {
        SCOPED_TRACE("M " + std::to_string(M));
        const nat::native_plan_t wide = plan(domains32(), M, 2560, 4096, 32);
        EXPECT_EQ(wide.col_groups, 16) << text(wide);
        EXPECT_EQ(plan(domains8(), M, 2560, 4096, 32).col_groups, 0);
        EXPECT_EQ(plan(domains32(), M, 2560, 4096, 64).col_groups, 0);
        // A pinned domain of 8 threads on the wide hierarchy is the narrow
        // one.
        EXPECT_EQ(nat::heuristic_plan(problem(M, 2560, 4096, 32, true),
                          domains32(), params("domain_threads=8"))
                          .col_groups,
                0);
    }
    // Row groups of 8-row calls split the rows by those calls: 16 + 16 at
    // M = 32, 24 + 31 at M = 55.  A larger group of more than
    // cm_group_rows_pct (115) percent of half the rows (12 + 20 rows of
    // 12-row calls at M = 32) is not weighed.
    const nat::native_plan_t m32 = plan(domains32(), 32, 2560, 4096, 32);
    EXPECT_EQ(m32.mr, 8) << text(m32);
    EXPECT_EQ(m32.row_unit, 8);
    EXPECT_EQ(plan(domains32(), 55, 2560, 4096, 32).mr, 8);
    EXPECT_EQ(nat::heuristic_plan(problem(32, 2560, 4096, 32, true),
                      domains32(), params("mr=12"))
                      .col_groups,
            0);
    // Each group takes whole row units of 12 rows and more than
    // cm_short_rows rows: M = 16 (12 + 4) and 20 (12 + 8) keep the slice,
    // M = 21 (12 + 9) takes the groups, and so does M = 20 with a lower
    // cm_short_rows and a larger group of up to twice half the rows.
    EXPECT_EQ(plan(domains32(), 16, 2560, 4096, 32).col_groups, 0);
    EXPECT_EQ(plan(domains32(), 20, 2560, 4096, 32).col_groups, 0);
    EXPECT_EQ(plan(domains32(), 21, 2560, 4096, 32).col_groups, 16);
    EXPECT_EQ(
            nat::heuristic_plan(problem(20, 2560, 4096, 32, true), domains32(),
                    params("cm_short_rows=3,cm_group_rows_pct=200"))
                    .col_groups,
            16);
}

// A row unit other than the built-in one pins the units of the row groups,
// also of groups of cm_short_rows rows per call: at M 55, N 2560, K 4096 on
// the 32-thread domain row_unit=1 takes 27 + 28 rows of 8-row calls and
// row_unit=4 28 + 27, where the built-in unit gives such groups units of 8
// rows (24 + 31).
TEST(NativeCostModel, RowGroupsKeepAPinnedRowUnit) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    const nat::native_problem_t p = problem(55, 2560, 4096, 32, true);
    const nat::native_plan_t built_in = plan(domains32(), 55, 2560, 4096, 32);
    ASSERT_EQ(built_in.col_groups, 16) << text(built_in);
    EXPECT_EQ(built_in.mr, 8);
    EXPECT_EQ(built_in.row_unit, 8);
    for (const int unit : {1, 4}) {
        const nat::native_plan_t q = nat::heuristic_plan(
                p, domains32(), params("row_unit=" + std::to_string(unit)));
        EXPECT_EQ(q.col_groups, 16) << "row_unit " << unit << " " << text(q);
        EXPECT_EQ(q.mr, 8) << "row_unit " << unit;
        EXPECT_EQ(q.row_unit, unit);
        EXPECT_EQ(nat::validate_native_plan(q, p), nullptr);
    }
}

// Two row groups balance a slice whose busiest worker takes at least
// cm_group_skew_pct (110) percent of the mean column tiles a thread: at
// M 32 on 32 threads N 1536 (1.5 tiles a thread), 2560 (2.5) and 4608 (4.5)
// take them, N 2048, 4096 and 5120 (whole tiles a thread) keep the slice,
// which a skew bound of 100 percent gives up.
TEST(NativeCostModel, RowGroupsBalanceTheSlice) {
    const nat::heuristic_params_t hp;
    EXPECT_TRUE(nat::native_plan_slice_skewed(
            rules(domains32(), 32, 2560, 4096, 32), hp));
    EXPECT_FALSE(nat::native_plan_slice_skewed(
            rules(domains32(), 32, 4096, 4096, 32), hp));
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    for (const int N : {1536, 2560, 4608})
        EXPECT_EQ(plan(domains32(), 32, N, 4096, 32).col_groups, 16)
                << "N " << N;
    for (const int N : {2048, 4096, 5120}) {
        EXPECT_EQ(plan(domains32(), 32, N, 4096, 32).col_groups, 0)
                << "N " << N;
        EXPECT_EQ(nat::heuristic_plan(problem(32, N, 4096, 32, true),
                          domains32(), params("cm_group_skew_pct=100"))
                          .col_groups,
                16)
                << "N " << N;
    }
}

// The weight bytes of row groups by L3 domain: over 8-thread domains the two
// row groups stream each tile from memory twice, so their memory time is
// twice the slice's; inside one domain the second read hits L3 and the
// memory time stays below the slice's while the domain's weights fit its
// reuse window.
TEST(NativeCostModel, WeightReadsPerL3Domain) {
    const nat::heuristic_params_t hp;
    for (const nat::UarchParams *u : kBoth) {
        const nat::native_problem_t p = problem(32, 4096, 4096, 32, true);
        nat::native_plan_t slice = rules(*u, 32, 4096, 4096, 32);
        ASSERT_EQ(slice.col_groups, 0);
        nat::native_plan_t groups = nat::heuristic_plan(
                p, *u, params("cost_model=0,col_groups=16"));
        ASSERT_EQ(groups.col_groups, 16);
        const nat::native_plan_cost_t s
                = nat::native_plan_cost(slice, p, *u, hp);
        const nat::native_plan_cost_t g
                = nat::native_plan_cost(groups, p, *u, hp);
        ASSERT_GT(s.memory, 0);
        // Each worker has 4 column tiles in the slice and 8 in a row group;
        // the slice's later calls of a pass leave its stream idle longer.
        if (u == &domains8()) {
            EXPECT_GT(g.memory, 1.5 * s.memory)
                    << "slice " << s.memory << " groups " << g.memory;
        } else {
            EXPECT_LT(g.memory, s.memory)
                    << "slice " << s.memory << " groups " << g.memory;
            EXPECT_LT(g.cycles, s.cycles);
        }
        // The modeled time is the larger part plus cm_overlap_pct of the
        // smaller.
        for (const nat::native_plan_cost_t &c : {s, g})
            EXPECT_DOUBLE_EQ(c.cycles,
                    std::max(c.core, c.memory)
                            + hp.cm_overlap_pct / 100.0
                                    * std::min(c.core, c.memory));
    }
    // Weights beyond the reuse window: the second reads stream from memory.
    const nat::native_problem_t lm = problem(32, 262144, 4096, 32, true);
    const nat::native_plan_t groups = nat::heuristic_plan(
            lm, domains32(), params("cost_model=0,col_groups=16"));
    const nat::native_plan_t slice = rules(domains32(), 32, 262144, 4096, 32);
    EXPECT_GT(nat::native_plan_cost(groups, lm, domains32(), {}).memory,
            1.5 * nat::native_plan_cost(slice, lm, domains32(), {}).memory);
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    EXPECT_EQ(plan(domains32(), 32, 262144, 4096, 32).col_groups, 0);
}

// A domain reads a weight tile a second time, from L3, only where more
// than one of its row groups with rows reads it.  At M 32, N 4096, K 4096
// each worker streams its domain's share of the weights: 1024 KiB on the
// 32-thread domains, both for 32 column groups on 64 threads (one row group
// in each domain) and for 16 (two in each), and 2048 KiB for 16 column
// groups over the 8-thread domains (8 threads of one row group in each).
// Only the domains of two row groups add the second reads of the worker's
// tiles at cm_l3_cycles per KiB, as a 32-thread team in one domain does.
TEST(NativeCostModel, SecondReadsOnlyWhereADomainRereads) {
    const nat::heuristic_params_t hp;
    const auto cost = [&](const nat::UarchParams &u, int threads, int g) {
        const nat::native_problem_t p = problem(32, 4096, 4096, threads, true);
        const nat::native_plan_t q = nat::heuristic_plan(
                p, u, params("cost_model=0,col_groups=" + std::to_string(g)));
        EXPECT_EQ(q.col_groups, g);
        return nat::native_plan_cost(q, p, u, hp);
    };
    const double mem32 = nat::native_plan_mem_cycles(domains32(), hp);
    const double mem8 = nat::native_plan_mem_cycles(domains8(), hp);
    // 8 column tiles of 32 x 4096 bf16 weights a worker under 16 groups.
    const double rereads = 8 * 256.0 * hp.cm_l3_cycles;
    const nat::native_plan_cost_t own = cost(domains32(), 64, 32);
    EXPECT_DOUBLE_EQ(own.stream_kib, 1024.0);
    EXPECT_DOUBLE_EQ(own.stream, 1024.0 * mem32);
    const nat::native_plan_cost_t two = cost(domains32(), 64, 16);
    EXPECT_DOUBLE_EQ(two.stream_kib, 1024.0);
    EXPECT_DOUBLE_EQ(two.stream, 1024.0 * mem32 + rereads);
    EXPECT_DOUBLE_EQ(
            cost(domains32(), 32, 16).stream, 1024.0 * mem32 + rereads);
    const nat::native_plan_cost_t spans = cost(domains8(), 32, 16);
    EXPECT_DOUBLE_EQ(spans.stream_kib, 2048.0);
    EXPECT_DOUBLE_EQ(spans.stream, 2048.0 * mem8);
}

// A thread's memory rate defaults to 2400 cycles per KiB over the square
// root of the threads of an L3 domain, and cm_mem_cycles replaces it; the
// slower stream of the 8-thread domains covers more of a tile's later calls,
// so a decode tile of 16 rows on a long weight stream keeps 12 + 4 rows
// there and takes 8 + 8 on the 32-thread domain.
TEST(NativeCostModel, MemoryRateFollowsTheL3Domain) {
    const nat::heuristic_params_t hp;
    EXPECT_DOUBLE_EQ(nat::native_plan_mem_cycles(domains8(), hp),
            2400.0 / std::sqrt(8.0));
    EXPECT_DOUBLE_EQ(nat::native_plan_mem_cycles(domains32(), hp),
            2400.0 / std::sqrt(32.0));
    EXPECT_DOUBLE_EQ(nat::native_plan_mem_cycles(
                             domains32(), params("domain_threads=8")),
            2400.0 / std::sqrt(8.0));
    EXPECT_DOUBLE_EQ(nat::native_plan_mem_cycles(
                             domains8(), params("cm_mem_cycles=300")),
            300.0);
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    EXPECT_EQ(plan(domains8(), 16, 151936, 2048, 32).mr, 12);
    EXPECT_EQ(plan(domains32(), 16, 151936, 2048, 32).mr, 8);
    // The same machine with the wide domain's rate pinned takes 8 rows.
    EXPECT_EQ(nat::heuristic_plan(problem(16, 151936, 2048, 32, true),
                      domains8(), params("cm_mem_cycles=424"))
                      .mr,
            8);
}

// Where a core streams faster than its share of the domain's link
// (cm_stream_cycles below cm_mem_cycles: the 8-thread domains), the other
// streams of the domain fill the link while one idles, past the first
// cm_sync_tiles tiles of each worker.  A decode tile of 16 rows takes 8 + 8
// rows where the workers have few column tiles (2.5 at N = 2560) and keeps
// 12 + 4 on a long weight stream (242.5 at N = 248320); on the 32-thread
// domain every tile's idle counts and both take 8 + 8.
TEST(NativeCostModel, LinkFillsTheIdleOfLongStreams) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    for (const int threads : {32, 64}) {
        SCOPED_TRACE("threads " + std::to_string(threads));
        EXPECT_EQ(plan(domains8(), 16, 2560, 9216, threads).mr, 8);
        EXPECT_TRUE(same(plan(domains8(), 16, 248320, 4096, threads),
                rules(domains8(), 16, 248320, 4096, threads)));
        EXPECT_EQ(plan(domains32(), 16, 248320, 4096, threads).mr, 8);
    }
    // Every tile's idle counts where a core streams no faster than its
    // share, or where the workers stay in step.
    for (const char *input :
            {"cm_stream_cycles=1048576", "cm_sync_tiles=1048576"})
        EXPECT_EQ(nat::heuristic_plan(problem(16, 248320, 4096, 32, true),
                          domains8(), params(input))
                          .mr,
                8)
                << input;
}

// The FMA latency prices a call of few rows: a call of 4 rows of 32 columns
// issues 4 cycles of multiply-adds per K pair and waits cm_fma_lat (6) for
// its accumulators, so with the price of tall calls, the call cost and the
// L2 rate of the later calls left out, a decode tile of 4 rows costs
// cm_fma_lat cycles per K pair and 12 + 4 rows cost more core cycles than
// 8 + 8 over the same K and passes; without the latency the two cost the
// same.  The built-in plans of N 1536, K 4096 follow the latency: M 17 on
// the 8-thread domains keeps 12 + 5 rows (8 + 8 + 1 would wait on its 1-row
// call), and M 38 on the 32-thread domain takes 8-row calls (12 + 12 + 12 +
// 2 would wait on the 2-row call).
TEST(NativeCostModel, ShortCallsWaitForTheAccumulators) {
    const char *const only = "cm_tall_pct=0,cm_call_cycles=0,cm_l2_bytes=4096";
    const nat::native_problem_t decode = problem(4, 4096, 4096, 32, true);
    const nat::native_plan_t d = rules(domains8(), 4, 4096, 4096, 32);
    ASSERT_EQ(d.n_tiles, 128);
    ASSERT_EQ(d.threads, 32);
    // Each worker takes 4 column tiles of one call over K / 2 pairs.
    for (const int lat : {1, 6, 8}) {
        const nat::heuristic_params_t hp = params(
                std::string(only) + ",cm_fma_lat=" + std::to_string(lat));
        EXPECT_DOUBLE_EQ(nat::native_plan_cost(d, decode, domains8(), hp).core,
                4 * 2048.0 * std::max(lat, 4))
                << "cm_fma_lat " << lat;
    }
    const nat::native_problem_t p = problem(16, 4096, 4096, 32, true);
    nat::native_plan_t q = rules(domains8(), 16, 4096, 4096, 32);
    nat::native_plan_t r = q;
    r.mr = 8;
    q.kc = r.kc = 4096;
    q.scratch_floats = nat::native_plan_scratch_floats(q, p);
    r.scratch_floats = nat::native_plan_scratch_floats(r, p);
    const nat::heuristic_params_t lat = params(only);
    EXPECT_DOUBLE_EQ(nat::native_plan_cost(q, p, domains8(), lat).core,
            4 * 2048.0 * (12 + 6));
    EXPECT_DOUBLE_EQ(nat::native_plan_cost(r, p, domains8(), lat).core,
            4 * 2048.0 * (8 + 8));
    const nat::heuristic_params_t hp;
    EXPECT_GT(nat::native_plan_cost(q, p, domains8(), hp).core,
            nat::native_plan_cost(r, p, domains8(), hp).core);
    const nat::heuristic_params_t flat
            = params(std::string(only) + ",cm_fma_lat=1");
    EXPECT_DOUBLE_EQ(nat::native_plan_cost(q, p, domains8(), flat).core,
            nat::native_plan_cost(r, p, domains8(), flat).core);
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    const nat::native_plan_t m17 = plan(domains8(), 17, 1536, 4096, 32);
    EXPECT_EQ(m17.mr, 12) << text(m17);
    const nat::native_plan_t m38 = plan(domains32(), 38, 1536, 4096, 32);
    EXPECT_EQ(m38.mr, 8) << text(m38);
}

// A single row block of four calls or more of the rules' 12 rows whose
// busiest worker computes longer than it streams, over more than
// cm_drift_kib KiB of weights, takes the K pass of cm_pass_kib KiB of slab
// (2048 at 32 columns) and 12 rows per call, keeping the model's schedule,
// where one core streams slower than its share of the domain's link: at
// M 55 the slices of N 65536, K 5120 and of N 24576, K 4096.
// A shorter stream (N 4096, K 4096: 1 MiB a worker) keeps the L1 pass, and
// so do the 8-thread domains and cm_pass_kib=0.
TEST(NativeCostModel, LongPassForLongComputeBoundStreams) {
    EXPECT_TRUE(nat::native_plan_core_streams(domains32(), {}));
    EXPECT_FALSE(nat::native_plan_core_streams(domains8(), {}));
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    const nat::native_plan_t q = plan(domains32(), 55, 65536, 5120, 32);
    EXPECT_EQ(q.kc, 2048) << text(q);
    EXPECT_EQ(q.mr, 12);
    EXPECT_EQ(q.col_groups, 0);
    const nat::native_plan_t g = plan(domains32(), 55, 24576, 4096, 32);
    EXPECT_EQ(g.kc, 2048) << text(g);
    EXPECT_EQ(g.mr, 12);
    EXPECT_EQ(g.col_groups, 0);
    EXPECT_LT(plan(domains32(), 55, 4096, 4096, 32).kc, 1024);
    const nat::native_problem_t p = problem(55, 65536, 5120, 32, true);
    const nat::native_plan_t off
            = nat::heuristic_plan(p, domains32(), params("cm_pass_kib=0"));
    EXPECT_LT(off.kc, 1024) << text(off);
    // The rule's inputs: the busiest worker's core and weight-stream cycles
    // and the KiB of its share of the domain's weights.
    const nat::native_plan_cost_t c
            = nat::native_plan_cost(off, p, domains32(), {});
    EXPECT_GT(c.core, c.stream);
    EXPECT_GT(c.stream_kib, nat::heuristic_params_t {}.cm_drift_kib);
    EXPECT_GE(c.memory, c.stream);
    for (const int threads : {32, 64})
        EXPECT_TRUE(same(plan(domains8(), 55, 65536, 5120, threads),
                nat::heuristic_plan(problem(55, 65536, 5120, threads, true),
                        domains8(), params("cm_pass_kib=0"))));
    EXPECT_EQ(
            nat::heuristic_plan(p, domains32(), params("cm_drift_kib=1048576"))
                    .kc,
            off.kc);
}

// The long K pass takes the rules' rows per call and row unit under the
// model's row groups only where that unit splits the rows within
// cm_group_rows_pct.  The 32-thread domain takes two row groups of 8-row
// calls at M 37 and 55 of N 4608, K 8192; with cm_drift_kib 2048 the pass of
// 2048 takes M 55 in 12-row calls of 12-row units (24 + 31 rows), while at
// M 37 those units would split 24 + 13 rows and the groups keep their plan.
// The rules' passes take 100 percent of L1 (at -1 the decode block of M 55
// takes 150 percent for this weight, and the model weighs that pass).
TEST(NativeCostModel, LongPassKeepsTheRowGroupBounds) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    const nat::heuristic_params_t share = params("l1_pct=100");
    const nat::heuristic_params_t drift
            = params("cm_drift_kib=2048,l1_pct=100");
    const nat::native_problem_t p37 = problem(37, 4608, 8192, 32, true);
    const nat::native_plan_t g37 = nat::heuristic_plan(p37, domains32(), share);
    ASSERT_EQ(g37.col_groups, 16) << text(g37);
    ASSERT_EQ(g37.row_unit, 8);
    ASSERT_EQ(g37.mr, 8);
    ASSERT_LT(g37.kc, 2048);
    const nat::native_plan_t q37 = nat::heuristic_plan(p37, domains32(), drift);
    EXPECT_TRUE(same(q37, g37)) << text(q37);
    const nat::native_problem_t p55 = problem(55, 4608, 8192, 32, true);
    const nat::native_plan_t g55 = nat::heuristic_plan(p55, domains32(), share);
    ASSERT_EQ(g55.col_groups, 16) << text(g55);
    ASSERT_EQ(g55.row_unit, 8);
    const nat::native_plan_t q55 = nat::heuristic_plan(p55, domains32(), drift);
    EXPECT_EQ(q55.kc, 2048) << text(q55);
    EXPECT_EQ(q55.col_groups, 16);
    EXPECT_EQ(q55.row_unit, 12);
    EXPECT_EQ(q55.mr, 12);
    EXPECT_EQ(nat::validate_native_plan(q55, p55), nullptr);
}

// The slice of a single row block of more than two calls whose worker
// streams longer than it computes, over more than cm_block_kib KiB of
// weights, takes M blocks of tile_rows rows over all of K where the block's
// source rows and slab over K fit the bf16_l2_pct share of L2, on either
// hierarchy: M 32 of an lm_head of N 248320, K 4096.  At K 6656 they do
// not fit and the block stays; a shorter stream and a higher cm_block_kib
// keep 32 rows.
TEST(NativeCostModel, ShortBlocksForLongMemoryBoundStreams) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    for (const nat::UarchParams *u : kBoth) {
        SCOPED_TRACE("domain " + std::to_string(u->l3_domain_cores));
        const nat::native_plan_t q = plan(*u, 32, 248320, 4096, 32);
        EXPECT_EQ(q.mb, 6) << text(q);
        EXPECT_EQ(q.kc, 4096);
        EXPECT_EQ(q.col_groups, 0);
        EXPECT_EQ(plan(*u, 32, 202048, 6656, 32).mb, 32);
        EXPECT_EQ(plan(*u, 32, 24576, 4096, 32).mb, 32);
    }
    EXPECT_EQ(nat::heuristic_plan(problem(32, 248320, 4096, 32, true),
                      domains32(), params("cm_block_kib=1073741824"))
                      .mb,
            32);
    // A pinned K pass stays.
    EXPECT_EQ(nat::heuristic_plan(problem(32, 248320, 4096, 32, true),
                      domains32(), params("kc=512"))
                      .mb,
            32);
}

// The rules for long weight streams keep a blocks schedule and its unit
// tiles: under schedule=blocks,mr=12 the M 55 block of N 65536, K 5120 on
// the 32-thread domain takes the long K pass (2048) in the blocks of the
// rules' plan, with one tile a unit or with unit_tiles=4, and under
// schedule=blocks the M 32 lm_head of N 248320, K 4096 keeps the rules'
// plan: M blocks of tile_rows rows are a rule of the slice.
TEST(NativeCostModel, LongStreamRulesKeepTheBlocksSchedule) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    const nat::native_problem_t p = problem(55, 65536, 5120, 32, true);
    for (const std::string pin :
            {"schedule=blocks,mr=12", "schedule=blocks,mr=12,unit_tiles=4"}) {
        const nat::native_plan_t r = nat::heuristic_plan(
                p, domains32(), params(pin + ",cost_model=0"));
        ASSERT_GT(r.unit_tiles, 0) << pin << " " << text(r);
        const nat::native_plan_t q
                = nat::heuristic_plan(p, domains32(), params(pin));
        EXPECT_EQ(q.kc, 2048) << pin << " " << text(q);
        EXPECT_EQ(q.mr, 12) << pin;
        EXPECT_EQ(q.col_groups, 0) << pin;
        EXPECT_EQ(q.unit_tiles, r.unit_tiles) << pin;
        EXPECT_EQ(q.domain_threads, 32) << pin;
        EXPECT_EQ(nat::validate_native_plan(q, p), nullptr) << pin;
    }
    const nat::native_problem_t lm = problem(32, 248320, 4096, 32, true);
    const nat::native_plan_t q
            = nat::heuristic_plan(lm, domains32(), params("schedule=blocks"));
    EXPECT_TRUE(same(q,
            nat::heuristic_plan(
                    lm, domains32(), params("schedule=blocks,cost_model=0"))))
            << text(q);
    EXPECT_GT(q.unit_tiles, 0);
}

// The traffic rule gives every family row groups of the domain's threads
// for any team, the last group the threads left: the INT8 plan of M 8192
// takes row groups of the domain's 8 threads at 32 threads, and at 31 (the
// last group of 7).
TEST(NativeCostModel, TrafficRuleTakesTheDomainGroupsOfAnyTeam) {
    if (!int8_kernels()) GTEST_SKIP() << "needs AVX512-VNNI";
    const auto at = [](int threads) {
        return nat::heuristic_plan(problem(8192, 4096, 4096, threads, false),
                domains8(), nat::heuristic_params_t {});
    };
    EXPECT_EQ(at(32).col_groups, 8) << text(at(32));
    EXPECT_EQ(at(31).col_groups, 8) << text(at(31));
    EXPECT_EQ(nat::validate_native_plan(
                      at(31), problem(8192, 4096, 4096, 31, false)),
            nullptr);
}

// The cost model keeps the rules' row groups of any team: the s4 weight of
// one group of N 8192, K 28672 at M 1536 on the 8-core domains, one thread
// a core, takes the domain's groups of 8 threads at 120 and at 122 to 124
// threads, as the rules give them; at 121 the last group's one thread would
// read the whole weight, more bytes than its domain reads of the source in
// the slice, so the plan keeps the slice.
TEST(NativeCostModel, RulesKeepTheirGroupsOfAnyTeam) {
    if (!int8_kernels()) GTEST_SKIP() << "needs AVX512-VNNI";
    nat::UarchParams u = domains8();
    u.physical_cores = 256;
    const auto at = [&u](int threads, const nat::heuristic_params_t &hp) {
        return nat::heuristic_plan(
                int4_problem(1536, 8192, 28672, threads, 28672), u, hp);
    };
    for (int threads = 120; threads <= 124; ++threads) {
        const nat::native_plan_t q = at(threads, nat::heuristic_params_t {});
        EXPECT_EQ(q.col_groups, threads == 121 ? 0 : 8)
                << threads << " " << text(q);
        EXPECT_EQ(q.col_groups, at(threads, params("cost_model=0")).col_groups)
                << threads;
    }
}

// Row groups of any team, of the rules or of the cost model's halves of an
// odd team, stand only where they read in every L3 domain at most the bytes
// of the plan of the groups that divide the team
// (native_groups_traffic_holds), one thread a core.  At 63 threads on the
// 32-core domains two groups of 32 and 31 threads would have each domain
// read the whole weight where the slice reads about half of it, for half
// the source rows: BF16 N 2048, K 2048, M 64, f16 N 6144, K 4096, M 64 and
// s8 N 4096, K 4096, M 64 keep the slice.  Halves in one domain read the
// weight and the source once either way: BF16 N 1024, K 1024, M 48 at 31
// threads takes groups of 16 and 15, f16 N 256, K 4096, M 100 at 7 threads
// on the 8-core domains groups of 4 and 3.  The idle rule's groups of an s8
// call of N 4128, K 4096, M 192 at 128 threads on the 8-core domains would
// have each of the 16 domains read the whole weight: it keeps the slice.
TEST(NativeCostModel, GroupsOfAnyTeamReadNoMoreBytesInAnyDomain) {
    nat::UarchParams u8 = domains8(), u32 = domains32();
    u8.physical_cores = u32.physical_cores = 256;
    const auto f16 = [](int M, int N, int K, int threads) {
        nat::native_problem_t p = problem(M, N, K, threads, true);
        p.src_dt = p.wei_dt = p.dst_dt = data_type_t::f16;
        return p;
    };
    const nat::heuristic_params_t hp {};
    const auto groups
            = [&hp](const nat::native_problem_t &p, const nat::UarchParams &u) {
        const nat::native_plan_t q = nat::heuristic_plan(p, u, hp);
        return std::make_pair(q.col_groups, text(q));
    };
    const nat::native_problem_t two_domains[]
            = {problem(64, 2048, 2048, 63, true), f16(64, 6144, 4096, 63)};
    for (const nat::native_problem_t &p : two_domains) {
        const auto g = groups(p, u32);
        EXPECT_EQ(g.first, 0) << g.second;
    }
    const auto halves = groups(problem(48, 1024, 1024, 31, true), u32);
    EXPECT_EQ(halves.first, 16) << halves.second;
    const auto seven = groups(f16(100, 256, 4096, 7), u8);
    EXPECT_EQ(seven.first, 4) << seven.second;
    if (int8_kernels()) {
        const auto s8 = groups(problem(64, 4096, 4096, 63, false), u32);
        EXPECT_EQ(s8.first, 0) << s8.second;
        const auto idle = groups(problem(192, 4128, 4096, 128, false), u8);
        EXPECT_EQ(idle.first, 0) << idle.second;
    }
}

// Where a domain's row groups and slabs exceed its L3 share, each column
// tile of a thread sweeps its group's rows, the last group's, of the threads
// left, at that group's own tiles a thread: an s8 call of N 4096, K 28672,
// M 19968 at 9 and 17 threads of the 8-core domains leaves one thread in the
// last group, which takes all 128 column tiles and sweeps its rows 128
// times, more than the slice reads in that domain, and keeps the slice; at
// 25 threads the last thread's rows fit the share, and groups of 8 stand.
TEST(NativeCostModel, TheLastRowGroupSweepsItsRowsAtItsOwnTiles) {
    nat::native_plan_t q;
    q.nr = 32;
    q.n_tiles = 128;
    q.mb = 192;
    q.m_blocks = 104;
    q.row_unit = 12;
    const int64_t share = int64_t {32} << 20;
    for (const int threads : {9, 17, 25}) {
        q.threads = threads;
        EXPECT_EQ(nat::native_groups_traffic_holds(
                          q, 8, 0, 19968, 28672, 1, 1.0, 8, share),
                threads == 25)
                << threads;
    }
    if (!int8_kernels()) return;
    for (const int threads : {9, 17, 25}) {
        const nat::native_plan_t p = nat::heuristic_plan(
                problem(19968, 4096, 28672, threads, false), domains8(),
                nat::heuristic_params_t {});
        EXPECT_EQ(p.col_groups, threads == 25 ? 8 : 0)
                << threads << " " << text(p);
    }
}

// An even team weighs two row groups of half the team only where they
// divide the column tiles: an f16 call of N 4100 (129 column tiles of 32)
// at M 96 and 128 on 32 threads of the 8-core domains keeps the rules'
// column groups, not halves of 16 threads.
TEST(NativeCostModel, EvenTeamsWeighHalvesThatDivideTheColumnTiles) {
    for (const int M : {96, 128}) {
        nat::native_problem_t p = problem(M, 4100, 4096, 32, true);
        p.src_dt = p.wei_dt = p.dst_dt = data_type_t::f16;
        const nat::native_plan_t q = nat::heuristic_plan(
                p, domains8(), nat::heuristic_params_t {});
        const nat::native_plan_t r
                = nat::heuristic_plan(p, domains8(), params("cost_model=0"));
        EXPECT_NE(q.col_groups, 16) << M << " " << text(q);
        EXPECT_EQ(q.col_groups, r.col_groups) << M << " " << text(q);
    }
}

// On the routes the cost model does not price (FP32, per-group s8) the
// rules' row groups of any team stand only where the busiest workers of
// the partition do and read at most kNativeUnpricedGroupsPct percent more
// than under the groups that divide the team, and a plan of those groups
// that is of the blocks schedule keeps it.  On the 8-core domains: FP32
// N 4096, K 14336, M 333 at 25 threads keeps the slice, whose busiest
// worker groups of 8 would make half again as busy; FP32 N 128256, K 4096,
// M 2047 at 31 threads takes groups of 8, whose workers do and read less
// than in the one group, and FP32 N 4096, K 4096, M 8192 at 31 threads the
// traffic rule's groups of 8, whose workers read a quarter of the source
// rows; per-group s8 N 8192, K 28672, M 2048 at 17 threads keeps the blocks
// schedule.  On the 32-core domains FP32 N 8192, K 28672, M 333 at 33
// threads keeps the slice: the last of groups of 32 threads, one thread,
// would read every weight column.
TEST(NativeCostModel, UnpricedRoutesKeepGroupsWhereTheBusiestWorkerHolds) {
    const auto f32
            = [](const nat::UarchParams &u, int M, int N, int K, int threads) {
        nat::native_problem_t p = problem(M, N, K, threads, true);
        p.src_dt = p.wei_dt = p.dst_dt = data_type_t::f32;
        return nat::heuristic_plan(p, u, nat::heuristic_params_t {});
    };
    const nat::native_plan_t slice = f32(domains8(), 333, 4096, 14336, 25);
    EXPECT_EQ(slice.col_groups, 0) << text(slice);
    EXPECT_EQ(slice.unit_tiles, 0) << text(slice);
    const nat::native_plan_t groups = f32(domains8(), 2047, 128256, 4096, 31);
    EXPECT_EQ(groups.col_groups, 8) << text(groups);
    nat::native_plan_t one = groups;
    one.col_groups = 1;
    const nat::native_partition_load_t a
            = nat::native_partition_load(groups, 2047, 4, 4);
    const nat::native_partition_load_t b
            = nat::native_partition_load(one, 2047, 4, 4);
    EXPECT_LT(a.work, b.work);
    EXPECT_LT(a.reads, b.reads);
    EXPECT_EQ(f32(domains8(), 8192, 4096, 4096, 31).col_groups, 8);
    const nat::native_plan_t wide = f32(domains32(), 333, 8192, 28672, 33);
    EXPECT_EQ(wide.col_groups, 0) << text(wide);
    nat::native_problem_t s8 = problem(2048, 8192, 28672, 17, false);
    s8.int8_scheme = nat::native_int8_scheme_t::per_group;
    const nat::native_plan_t blocks
            = nat::heuristic_plan(s8, domains8(), nat::heuristic_params_t {});
    EXPECT_GT(blocks.unit_tiles, 0) << text(blocks);
    EXPECT_EQ(blocks.domain_threads, 8) << text(blocks);
}

// The split of two row groups weighs its rows in 64 bits: 20000004 rows in
// units of 12 over groups of 128 and 128 threads.
TEST(NativeCostModel, RowGroupsSplitOfManyRows) {
    const nat::heuristic_params_t hp {};
    EXPECT_TRUE(nat::native_row_groups_split(20000004, 12, 128, 256, hp));
    EXPECT_FALSE(nat::native_row_groups_split(20000004, 12, 0, 256, hp));
}

// The stream of a worker of uneven row groups idles behind each of its own
// tiles: BF16 M 180 in blocks and units of 12 rows over 15 threads in
// groups of 8 (the last of 7) and nine column tiles gives every worker nine
// tiles of 12 rows, parts of two columns, and on the 32-core domains, whose
// link does not limit 15 streams, the busiest worker idles as nine such
// tiles, not as the whole columns it touches.
TEST(NativeCostModel, UnevenRowGroupsIdleBehindTheirOwnTiles) {
    const nat::heuristic_params_t hp {};
    const nat::native_problem_t p = problem(180, 288, 4096, 15, true);
    const nat::native_plan_t q = nat::heuristic_plan(p, domains32(),
            params("cost_model=0,nr=32,mr=4,mb=12,kc=4096,row_unit=12,"
                   "col_groups=8"));
    ASSERT_EQ(q.col_groups, 8) << text(q);
    ASSERT_EQ(q.n_tiles, 9) << text(q);
    ASSERT_EQ(q.m_blocks, 15) << text(q);
    const nat::native_problem_t one_tile = problem(12, 32, 4096, 1, true);
    const nat::native_plan_t r = nat::heuristic_plan(one_tile, domains32(),
            params("cost_model=0,nr=32,mr=4,mb=12,kc=4096"));
    const nat::native_plan_cost_t c
            = nat::native_plan_cost(q, p, domains32(), hp);
    const nat::native_plan_cost_t c1
            = nat::native_plan_cost(r, one_tile, domains32(), hp);
    const double tile_idle = c1.memory - c1.stream;
    ASSERT_GT(tile_idle, 0.0);
    EXPECT_NEAR(c.memory - c.stream, 9 * tile_idle, 1e-9 * tile_idle);
}

// The busiest workers of the partition, of 4-byte elements: of a slice of
// the 7 row blocks of M 300 over 3 workers, the last worker's two full
// blocks and the last block of 12 rows of the one column; of row groups of
// 2 workers and of the last worker over 4 column tiles of M 96, the group
// of 2 takes 5 of the 8 row units of 12 (2 tiles of 60 rows a worker) and
// the last worker the other 36 rows of all 4 column tiles.
TEST(NativeCostModel, PartitionLoadOfTheBusiestWorkers) {
    nat::native_plan_t q;
    q.kind = nat::native_kernel_kind_t::f32;
    q.nr = 32;
    q.mr = 8;
    q.mb = 48;
    q.m_blocks = 7;
    q.n_tiles = 1;
    q.threads = 3;
    q.row_unit = 12;
    nat::native_partition_load_t l = nat::native_partition_load(q, 300, 4, 4);
    EXPECT_EQ(l.work, (2 * 48 + 12) * 32);
    EXPECT_EQ(l.reads, (2 * 48 + 12) * 4 + 32 * 4);
    q.m_blocks = 1;
    q.mb = 96;
    q.n_tiles = 4;
    q.col_groups = 2;
    l = nat::native_partition_load(q, 96, 4, 4);
    EXPECT_EQ(l.work, 4 * 36 * 32);
    EXPECT_EQ(l.reads, 36 * 4 + 4 * 32 * 4);
    q.unit_tiles = 1;
    l = nat::native_partition_load(q, 96, 4, 4);
    EXPECT_EQ(l.work, -1);
    EXPECT_EQ(l.reads, -1);
}

// The idle rule's row groups of a family of row groups of any team take any
// count up to the column tiles, the team and the domain: at 5 threads over
// 6 column tiles of 4 row blocks of 48 rows, groups of 3 threads (the last
// of 2), whose busiest worker takes less than with groups of one thread,
// the only count that divides the team, the column tiles and the 8-thread
// domain.
TEST(NativeCostModel, IdleRowGroupsOfAnyTeam) {
    nat::native_plan_t q;
    q.nr = 32;
    q.mr = 12;
    q.mb = 48;
    q.m_blocks = 4;
    q.n_tiles = 6;
    q.threads = 5;
    q.row_unit = 12;
    constexpr int64_t kAny = std::numeric_limits<int64_t>::max();
    EXPECT_EQ(nat::native_idle_col_groups(q, 192, 8, 0, kAny, true), 3);
    EXPECT_EQ(nat::native_idle_col_groups(q, 192, 8, 0, kAny, false), 1);
    EXPECT_LT(nat::native_row_group_work(q, 3, 16, 192, 0),
            nat::native_row_group_work(q, 1, 16, 192, 0));
}

// The long K pass needs one core to stream slower than its share of the
// domain's link, as on the 32-thread domains (424 cycles per KiB against
// cm_stream_cycles 600).  The derived rate of 16 threads to a domain ties
// it (2400 / sqrt(16) = 600): there the M 55 slices of the long pass keep
// the plan the model gives without the long-stream rules, on one domain
// and on two, while every tile's idle still counts (8 + 8 rows at M 16 of
// N 248320, which the 8-thread domains keep at 12 + 4), and the M 32
// lm_head takes the short blocks, which need no slower core.  A higher
// cm_stream_cycles gives them the long pass, and the tie holds on any
// hierarchy.
TEST(NativeCostModel, LongStreamRulesNeedASlowerCore) {
    const nat::heuristic_params_t hp;
    const nat::heuristic_params_t faster = params("cm_stream_cycles=601");
    const nat::heuristic_params_t none
            = params("cm_pass_kib=0,cm_block_kib=1073741824");
    EXPECT_DOUBLE_EQ(nat::native_plan_mem_cycles(domains16(), hp), 600.0);
    EXPECT_FALSE(nat::native_plan_core_streams(domains16(), hp));
    EXPECT_TRUE(nat::native_plan_core_streams(domains16(), faster));
    EXPECT_FALSE(nat::native_plan_core_streams(
            domains32(), params("cm_mem_cycles=600")));
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    const int shapes[][3] = {{55, 65536, 5120}, {55, 24576, 4096}};
    for (const int threads : {32, 64})
        for (const auto &s : shapes) {
            const nat::native_problem_t p
                    = problem(s[0], s[1], s[2], threads, true);
            EXPECT_TRUE(same(nat::heuristic_plan(p, domains16(), hp),
                    nat::heuristic_plan(p, domains16(), none)))
                    << "M " << s[0] << " N " << s[1] << " K " << s[2]
                    << " threads " << threads << " "
                    << text(nat::heuristic_plan(p, domains16(), hp));
        }
    EXPECT_EQ(nat::heuristic_plan(
                      problem(55, 65536, 5120, 32, true), domains16(), faster)
                      .kc,
            2048);
    for (const nat::heuristic_params_t *h : {&hp, &faster})
        EXPECT_EQ(nat::heuristic_plan(
                          problem(32, 248320, 4096, 32, true), domains16(), *h)
                          .mb,
                6);
    EXPECT_EQ(plan(domains16(), 16, 248320, 4096, 32).mr, 8);
    EXPECT_EQ(plan(domains8(), 16, 248320, 4096, 32).mr, 12);
}

// Two row groups are weighed only while a column tile's slab over all of K
// takes at most cm_group_slab_pct (75) percent of L2: at M 32, N 2560 the
// groups take K 4096 (256 KiB) and the slice keeps K 17920 (1120 KiB).
TEST(NativeCostModel, RowGroupsNeedTheSlabInL2) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    EXPECT_EQ(plan(domains32(), 32, 2560, 4096, 32).col_groups, 16);
    EXPECT_EQ(plan(domains32(), 32, 2560, 17920, 32).col_groups, 0);
    EXPECT_EQ(nat::heuristic_plan(problem(32, 2560, 17920, 32, true),
                      domains32(), params("cm_group_slab_pct=200"))
                      .col_groups,
            16);
}

// Two row groups are weighed only while the call's weights take at most
// cm_group_l3_pct (75) percent of the L3 of the domains the team spans:
// at M 32 the groups take N 4608, K 4096 (36 MiB of 128) and the slice
// keeps N 4608, K 12288 (108 MiB); a higher cm_group_l3_pct takes the
// groups there too, and the INT8 weights of one byte fit.
TEST(NativeCostModel, RowGroupsNeedTheWeightsInL3) {
    const nat::heuristic_params_t hp;
    const nat::native_problem_t within = problem(32, 4608, 4096, 32, true);
    const nat::native_problem_t beyond = problem(32, 4608, 12288, 32, true);
    const nat::native_plan_t q = rules(domains32(), 32, 4608, 4096, 32);
    EXPECT_TRUE(nat::native_plan_groups_fit_l3(within, q, domains32(), hp));
    EXPECT_FALSE(nat::native_plan_groups_fit_l3(beyond, q, domains32(), hp));
    EXPECT_TRUE(nat::native_plan_groups_fit_l3(
            problem(32, 4608, 12288, 32, false), q, domains32(), hp));
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    EXPECT_EQ(plan(domains32(), 32, 4608, 4096, 32).col_groups, 16);
    EXPECT_EQ(plan(domains32(), 32, 4608, 12288, 32).col_groups, 0);
    EXPECT_EQ(nat::heuristic_plan(
                      beyond, domains32(), params("cm_group_l3_pct=200"))
                      .col_groups,
            16);
}

// FP32 plans, per-group INT8 plans, INT4 plans below cm_int4_min_m rows or
// of more than one row block, INT8 plans of more than one row block or of
// at most 8 rows, BF16 tiles of fewer than 32 columns and single-call
// decode tiles keep the rules' plan.
TEST(NativeCostModel, LeavesOtherPlansToTheRules) {
    const nat::heuristic_params_t built_in;
    const nat::heuristic_params_t off = params("cost_model=0");
    size_t checked = 0;
    for (const nat::UarchParams *u : kBoth)
        for (const int threads : {8, 32, 64})
            for (const int M : {1, 4, 8, 16, 32, 55, 1024, 4096})
                for (const int N : {256, 1536, 4096, 28672})
                    for (const int K : {1536, 4096, 14336}) {
                        nat::native_problem_t s8
                                = problem(M, N, K, threads, false);
                        if (M <= 16 || M > 64) {
                            EXPECT_TRUE(
                                    same(nat::heuristic_plan(s8, *u, built_in),
                                            nat::heuristic_plan(s8, *u, off)))
                                    << "s8 M " << M << " N " << N << " K " << K;
                        }
                        nat::native_problem_t group = s8;
                        group.int8_scheme
                                = nat::native_int8_scheme_t::per_group;
                        EXPECT_TRUE(
                                same(nat::heuristic_plan(group, *u, built_in),
                                        nat::heuristic_plan(group, *u, off)))
                                << "per-group s8 M " << M << " N " << N << " K "
                                << K;
                        const nat::native_problem_t s4
                                = int4_problem(M, N, K, threads, 128);
                        EXPECT_TRUE(same(nat::heuristic_plan(s4, *u, built_in),
                                nat::heuristic_plan(s4, *u, off)))
                                << "s4 M " << M << " N " << N << " K " << K;
                        nat::native_problem_t f32 = s8;
                        f32.src_dt = f32.wei_dt = f32.dst_dt = data_type_t::f32;
                        f32.dynamic_quant = false;
                        EXPECT_TRUE(same(nat::heuristic_plan(f32, *u, built_in),
                                nat::heuristic_plan(f32, *u, off)))
                                << "f32 M " << M << " N " << N << " K " << K;
                        const nat::native_problem_t bf16
                                = problem(M, N, K, threads, true);
                        const nat::native_plan_t r
                                = nat::heuristic_plan(bf16, *u, off);
                        if (r.nr < 32 || M <= 8) {
                            EXPECT_TRUE(same(
                                    nat::heuristic_plan(bf16, *u, built_in), r))
                                    << "bf16 M " << M << " N " << N << " K "
                                    << K << " " << text(r);
                        }
                        ++checked;
                    }
    EXPECT_GT(checked, 0u);
}

// What a source pins stays pinned: rows per call, the K pass, the schedule
// and the column groups; tall_rows bounds the rows per call the model
// weighs; cost_model=0 is the rules' plan and cm_gain_pct=100 keeps it.
TEST(NativeCostModel, PinsAndSwitches) {
    for (const nat::UarchParams *u : kBoth) {
        const nat::native_problem_t m16 = problem(16, 4096, 4096, 32, true);
        const nat::native_problem_t m32 = problem(32, 4096, 4096, 32, true);
        EXPECT_EQ(nat::heuristic_plan(m16, *u, params("mr=12")).mr, 12);
        EXPECT_EQ(nat::heuristic_plan(m16, *u, params("kc=4096")).kc, 4096);
        EXPECT_EQ(nat::heuristic_plan(m16, *u, params("tall_rows=6")).mr, 6);
        for (const char *slice : {"schedule=slice", "col_groups=0"})
            EXPECT_EQ(nat::heuristic_plan(m32, *u, params(slice)).col_groups, 0)
                    << slice;
        EXPECT_EQ(
                nat::heuristic_plan(m32, *u, params("col_groups=8")).col_groups,
                8);
        EXPECT_TRUE(
                same(nat::heuristic_plan(m16, *u, params("cm_gain_pct=100")),
                        rules(*u, 16, 4096, 4096, 32)));
        EXPECT_TRUE(same(nat::heuristic_plan(m16, *u, params("cost_model=0")),
                rules(*u, 16, 4096, 4096, 32)));
        // cm_short_rows names the shorter call: calls of 4 rows wait for
        // the accumulators, and 12 + 4 rows stay.
        EXPECT_EQ(
                nat::heuristic_plan(m16, *u, params("cm_short_rows=4")).mr, 12);
    }
}

// The model's plans are legal for every input of its keys' ranges, on both
// hierarchies, over teams of 1 to 96 threads and shapes at the edges of the
// tile grid, and a planner without sources returns them.
TEST(NativeCostModel, PlansAreLegalOverTheInputs) {
    if (!bf16_kernels() || !int8_kernels())
        GTEST_SKIP() << "needs AVX512-BF16 and AVX512-VNNI";
    const char *const inputs[] = {"", "cm_gain_pct=0", "cm_short_rows=1",
            "cm_short_rows=11", "cm_fma_pipes=1", "cm_fma_pipes=16",
            "cm_fma_lat=1", "cm_fma_lat=64", "cm_call_cycles=0",
            "cm_call_cycles=1048576", "cm_tall_pct=0", "cm_tall_pct=100",
            "cm_l2_bytes=1", "cm_l2_bytes=4096", "cm_l3_cycles=1048576",
            "cm_mem_cycles=1", "cm_mem_cycles=1048576", "cm_prefetch_kib=0",
            "cm_prefetch_kib=1048576", "cm_overlap_pct=0", "cm_overlap_pct=100",
            "cm_reuse_pct=1", "cm_reuse_pct=1000", "cm_stream_cycles=0",
            "cm_stream_cycles=1048576", "cm_sync_tiles=0",
            "cm_sync_tiles=1048576", "cm_group_slab_pct=1",
            "cm_group_slab_pct=100000", "cm_group_l3_pct=1",
            "cm_group_l3_pct=100000", "cm_drift_kib=0",
            "cm_drift_kib=1073741824", "cm_pass_kib=0", "cm_pass_kib=1",
            "cm_pass_kib=1048576", "cm_pass_calls=1", "cm_pass_calls=4096",
            "cm_block_kib=0", "cm_block_kib=1073741824", "tile_rows=1",
            "cm_group_skew_pct=100", "cm_group_skew_pct=100000",
            "cm_group_rows_pct=100", "cm_group_rows_pct=200",
            "cm_int8_l1_pct=0", "cm_int8_l1_pct=1", "cm_int8_l1_pct=1000",
            "cm_int4_min_m=0", "cm_int4_min_m=1", "cm_int4_min_m=1073741824",
            "tall_rows=8", "row_unit=1", "min_tiles_per_thread=4"};
    size_t checked = 0, failed = 0;
    for (const char *input : inputs) {
        const nat::heuristic_params_t hp = params(input);
        for (const nat::UarchParams *u : kBoth) {
            const nat::native_planner_t planner(*u,
                    *input ? nat::make_native_override_source(input) : nullptr,
                    nullptr, nullptr);
            for (const int threads : {1, 2, 7, 16, 32, 33, 64, 96})
                for (const int M : {1, 9, 13, 16, 17, 24, 32, 40, 55, 64, 65,
                             129, 1024, 1031})
                    for (const int N : {32, 64, 96, 1536, 2560, 4096, 151936})
                        for (const int K : {2, 64, 1000, 4096, 14336})
                            for (const int dt : {0, 1, 2}) {
                                const bool bf16 = dt == 0;
                                const nat::native_problem_t p = dt == 2
                                        ? int4_problem(M, N, K, threads, K)
                                        : problem(M, N, K, threads, bf16);
                                const nat::native_plan_t q
                                        = nat::heuristic_plan(p, *u, hp);
                                const char *why
                                        = nat::validate_native_plan(q, p);
                                ++checked;
                                if (why != nullptr && failed++ < 10)
                                    ADD_FAILURE() << input
                                                  << (bf16 ? " bf16"
                                                                     : dt == 2
                                                                     ? " s4"
                                                                     : " s8")
                                                  << " M " << M << " N " << N
                                                  << " K " << K << " threads "
                                                  << threads << ": " << why;
                                if (!*input && !same(planner.plan(p), q)
                                        && failed++ < 10)
                                    ADD_FAILURE()
                                            << "the planner differs at M " << M
                                            << " N " << N << " K " << K;
                            }
        }
    }
    EXPECT_EQ(failed, 0u) << "of " << checked;
}

// Every CPU takes the class default, whatever its CPUID: today's prices (2
// dot products a cycle and 6 cycles on every path, no memory terms), which
// do not price kernels by path; only ZENDNNL_MATMUL_NATIVE_UARCH sets a
// machine's model.  fma_ports follows the BF16 path.
TEST(NativeMachineModel, EveryCpuTakesTheClassDefault) {
    const nat::UarchParams class_default;
    for (const nat::UarchParams &u :
            {nat::detect_uarch(), nat::native_plan_uarch(nat::native_hw())}) {
        EXPECT_EQ(u.dot_source, nat::native_dot_source_t::class_default);
        EXPECT_FALSE(nat::native_dot_prices(u));
        EXPECT_EQ(u.mem_cycles, 0);
        EXPECT_EQ(u.stream_cycles, 0);
        EXPECT_EQ(u.fma_ports, 2);
        for (int i = 0; i < nat::kNativeDotPaths; ++i) {
            EXPECT_DOUBLE_EQ(u.dot[i].ipc, class_default.dot[i].ipc);
            EXPECT_EQ(u.dot[i].latency, class_default.dot[i].latency);
        }
    }
    for (int i = 0; i < nat::kNativeDotPaths; ++i) {
        EXPECT_DOUBLE_EQ(class_default.dot[i].ipc, 2.0);
        EXPECT_EQ(class_default.dot[i].latency,
                nat::heuristic_params_t {}.cm_fma_lat);
    }
}

TEST(NativeMachineModel, ChainsArePipesTimesLatency) {
    EXPECT_EQ(nat::native_dot_chains({2.0, 4}), 8);
    EXPECT_EQ(nat::native_dot_chains({2.0, 6}), 12);
    EXPECT_EQ(nat::native_dot_chains({3.75, 4}), 15);
    EXPECT_EQ(nat::native_dot_chains({3.8, 4}), 16);
    EXPECT_EQ(nat::native_dot_chains({2.6, 4}), 11);
    EXPECT_EQ(nat::native_dot_chains({1.0, 4}), 4);
    EXPECT_EQ(nat::native_dot_chains({0.9, 4}), 4);
    EXPECT_EQ(nat::native_dot_chains({0.1, 1}), 1);
    // A count the model gives (the probe's chain sweep measures it) wins.
    EXPECT_EQ(nat::native_dot_chains({2.0, 4, 20}), 20);
    EXPECT_EQ(nat::native_dot_chains({2.0, 4, 1}), 1);
    EXPECT_EQ(nat::native_dot_chains({2.0, 4, 0}), 8);
    for (const nat::native_dot_t &d : nat::UarchParams().dot)
        EXPECT_EQ(d.chains, 0);
}

// ZENDNNL_MATMUL_NATIVE_UARCH sets paths item by item; a bad item (a number
// out of an int's range, an empty item, a space in an item) leaves
// the model as it was.
TEST(NativeMachineModel, EnvironmentSetsPaths) {
    using path = nat::native_dot_path_t;
    nat::UarchParams u;
    std::string why;
    ASSERT_TRUE(nat::apply_native_uarch(
            u, "int8_ipc=4, int8_lat=5,bf16_ipc=1.5", why))
            << why;
    EXPECT_DOUBLE_EQ(dot_ipc(u, path::int8), 4.0);
    EXPECT_EQ(dot_of(u, path::int8).latency, 5);
    EXPECT_DOUBLE_EQ(dot_ipc(u, path::bf16), 1.5);
    EXPECT_DOUBLE_EQ(dot_ipc(u, path::fp32), 2.0);
    EXPECT_EQ(u.fma_ports, 2);
    EXPECT_EQ(u.dot_source, nat::native_dot_source_t::set);
    EXPECT_TRUE(nat::native_dot_prices(u));
    ASSERT_TRUE(nat::apply_native_uarch(
            u, "mem_cycles=1200,stream_cycles=300", why))
            << why;
    EXPECT_EQ(u.mem_cycles, 1200);
    EXPECT_EQ(u.stream_cycles, 300);
    EXPECT_DOUBLE_EQ(dot_ipc(u, path::int8), 4.0);
    EXPECT_EQ(nat::native_dot_chains(dot_of(u, path::int8)), 20);
    ASSERT_TRUE(nat::apply_native_uarch(u, "int8_chains=30", why)) << why;
    EXPECT_EQ(dot_of(u, path::int8).chains, 30);
    EXPECT_EQ(nat::native_dot_chains(dot_of(u, path::int8)), 30);
    EXPECT_EQ(dot_of(u, path::int8).latency, 5);
    EXPECT_EQ(dot_of(u, path::bf16).chains, 0);
    for (const char *bad : {"", "int8_ipc=0", "int8_ipc=65", "int9_ipc=2",
                 "int8_chains=0", "int8_chains=65", "int8_chains=2.5",
                 "int8_lat=2.5", "int8_lat=0", "int8_lat=65", "int8=4",
                 "int8_ipc", "int8_ipc=x",
                 "fp32_ipc=2,int8_ipc=", "mem_cycles=0", "stream_cycles=1.5",
                 "mem_cycles=1048577", "mem_ipc=2", "fp32_cycles=2",
                 "fp32_ipc=1e10", "int8_lat=1e10", "int8_lat=-1e300",
                 "mem_cycles=1e10", "mem_cycles=1e400", "mem_cycles=inf",
                 "stream_cycles=nan", "int8_ipc=0x4", "int8_ipc=4,",
                 "int8_ipc=4,,int8_lat=4", "int8_ipc =4", "int8_ipc= 4"}) {
        nat::UarchParams v;
        why.clear();
        EXPECT_FALSE(nat::apply_native_uarch(v, bad, why)) << bad;
        EXPECT_FALSE(why.empty()) << bad;
        EXPECT_DOUBLE_EQ(dot_ipc(v, path::fp32), 2.0) << bad;
        EXPECT_EQ(v.dot_source, nat::native_dot_source_t::class_default) << bad;
        EXPECT_EQ(v.mem_cycles, 0) << bad;
    }
}

// Each family is priced on its own path: a faster INT8 path makes a
// compute-bound INT8 tile cheaper and leaves a BF16 tile alone, and a pinned
// cm_fma_pipes prices every path alike.
TEST(NativeCostModel, PricesEachFamilyByItsPath) {
    const nat::heuristic_params_t hp
            = params("cm_call_cycles=0,cm_tall_pct=0,cm_l2_bytes=4096");
    const nat::native_problem_t b = problem(64, 4096, 4096, 32, true);
    const nat::native_problem_t s = problem(64, 4096, 4096, 32, false);
    const nat::UarchParams priced = priced8();
    const nat::native_plan_t qb = nat::heuristic_plan(b, priced, hp);
    const nat::native_plan_t qs = nat::heuristic_plan(s, priced, hp);
    nat::UarchParams fast = priced;
    dot_of(fast, nat::native_dot_path_t::int8).ipc = 4.0;
    EXPECT_DOUBLE_EQ(nat::native_plan_cost(qb, b, fast, hp).core,
            nat::native_plan_cost(qb, b, priced, hp).core);
    EXPECT_LT(nat::native_plan_cost(qs, s, fast, hp).core,
            nat::native_plan_cost(qs, s, priced, hp).core);
    const nat::heuristic_params_t pinned = params(
            "cm_call_cycles=0,cm_tall_pct=0,cm_l2_bytes=4096,cm_fma_pipes=2");
    EXPECT_DOUBLE_EQ(nat::native_plan_cost(qs, s, fast, pinned).core,
            nat::native_plan_cost(qs, s, priced, pinned).core);
}

// A model that does not price kernels by path, whatever its paths, prices
// them at 2 dot products a cycle: under the default step floor its plans and
// costs are those of these pins over a model that prices.
TEST(NativeCostModel, UnpricedModelsKeepThePinnedPrice) {
    nat::UarchParams unpriced = domains8();
    for (nat::native_dot_t &d : unpriced.dot)
        d = {1.0, 9};
    const nat::UarchParams priced = priced8();
    const nat::heuristic_params_t hp {};
    const nat::heuristic_params_t pins = params("cm_fma_pipes=2,cm_fma_lat=6");
    for (const auto &[M, bf16] : std::vector<std::pair<int, bool>> {{2, false},
                 {16, true}, {16, false}, {64, true}, {128, false}}) {
        SCOPED_TRACE("M " + std::to_string(M) + (bf16 ? " bf16" : " s8"));
        const nat::native_problem_t p = problem(M, 4096, 4096, 32, bf16);
        const nat::native_plan_t q = nat::heuristic_plan(p, unpriced, hp);
        const nat::native_plan_t r = nat::heuristic_plan(p, priced, pins);
        EXPECT_TRUE(same(q, r)) << text(q) << " vs " << text(r);
        EXPECT_DOUBLE_EQ(nat::native_plan_cost(q, p, unpriced, hp).core,
                nat::native_plan_cost(q, p, priced, pins).core);
    }
}

// The memory terms are the machine's where it has them, the planner's
// constants where it has none, and a set key's either way.
TEST(NativeCostModel, MemoryTermsAreTheMachines) {
    nat::UarchParams u = domains16();
    const nat::heuristic_params_t hp {};
    EXPECT_DOUBLE_EQ(nat::native_plan_mem_cycles(u, hp), 600.0);
    EXPECT_EQ(nat::native_plan_stream_cycles(u, hp), 600);
    u.mem_cycles = 1200;
    u.stream_cycles = 400;
    EXPECT_DOUBLE_EQ(nat::native_plan_mem_cycles(u, hp), 300.0);
    EXPECT_EQ(nat::native_plan_stream_cycles(u, hp), 400);
    EXPECT_TRUE(nat::native_plan_core_streams(u, hp));
    const nat::heuristic_params_t set
            = params("cm_mem_cycles=500,cm_stream_cycles=0");
    EXPECT_DOUBLE_EQ(nat::native_plan_mem_cycles(u, set), 500.0);
    EXPECT_EQ(nat::native_plan_stream_cycles(u, set), 0);
    EXPECT_FALSE(nat::native_plan_core_streams(u, set));
}

// Two near ties of the cost model among the tuner's plan cases (cases 12,621
// and 35,375 of plan_cases.py: their problems, configs and machines, with the
// class default's model, as plan_dump plans them): the tuner's mirror, which
// rounds every product, plans the BF16 call with a row group per 32-thread
// domain (32 column groups, the second group the 16 threads left), and so
// does a build whose planner arithmetic is not contracted into fused
// multiply-adds.  The FP32 call, which the model does not price, takes the
// groups of 16 threads that divide the team: the first of row groups of a
// domain's threads would read twice the source rows a worker.
TEST(NativeCostModel, NearTiesOfThePlanCasesPlanAsTheMirror) {
    struct near_tie_t {
        const char *cfg;
        int l2;
        data_type_t dt;
        int N, K, M, pack_nr, col_groups;
    };
    const near_tie_t ties[] = {
            {"", 1 << 20, data_type_t::f32, 2048, 2048, 2048, 64, 16},
            {"l1_pass=1,bf16_narrow_n=1,bf16_narrow_n_min_m=4096,"
             "int8_blocks_min_m=1,decode_m=2047,mr=12,int8_kc=1024",
                    2 << 20, data_type_t::bf16, 4096, 4096, 2048, 32, 32},
    };
    for (const near_tie_t &t : ties) {
        nat::UarchParams u;
        u.l1d_bytes = 48 << 10;
        u.l2_bytes = t.l2;
        u.l3_domain_bytes = 16 << 20;
        u.l3_detected = true;
        u.family_l3_cores = 1;
        u.l3_domain_cores = 32;
        u.avx512f = u.avx512bf16 = u.avx512vnni = true;
        nat::GemmDescriptor desc;
        desc.M = t.M;
        desc.N = t.N;
        desc.K = t.K;
        desc.src_dt = desc.wei_dt = desc.dst_dt = t.dt;
        desc.num_threads = 48;
        const zendnnl::lowoha::matmul::matmul_params mp;
        nat::native_int8_decision_t decision;
        decision.scheme = nat::native_int8_scheme_t::per_channel;
        const nat::native_problem_t p = nat::make_native_problem(
                desc, mp, nullptr, t.pack_nr, decision);
        const nat::heuristic_params_t hp
                = *t.cfg != '\0' ? params(t.cfg) : nat::heuristic_params_t {};
        EXPECT_EQ(nat::heuristic_plan(p, u, hp).col_groups, t.col_groups)
                << "M=" << t.M << " N=" << t.N << " K=" << t.K << " "
                << (t.dt == data_type_t::f32 ? "f32" : "bf16");
    }
}

// The threads of an L3 domain stream at the price of their count: the
// link's time per KiB for them (cm_mem_cycles times their count over the
// threads of a full domain), at least the one-core rate (cm_stream_cycles,
// at most cm_mem_cycles), cm_mem_cycles for a full domain.  On the 8-core
// domains, whose link binds a full domain, 1 to 5 threads stream at the
// one-core rate and 6 and 7 at their share of the link; on the 32-core
// domains, where one core streams slower than its share, every team streams
// at cm_mem_cycles.  Priced as full domains, every team streams at
// cm_mem_cycles.  Teams of whole domains keep their plans' prices whatever
// the one-core rate.
TEST(NativeCostModel, DomainsStreamAtThePriceOfTheirThreads) {
    const nat::heuristic_params_t hp {};
    const std::pair<const nat::UarchParams *, int> machines[]
            = {{&domains8(), 8}, {&domains32(), 32}};
    for (const auto &[u, dt] : machines) {
        const double mem = nat::native_plan_mem_cycles(*u, hp);
        const double one_core
                = std::min<double>(nat::native_plan_stream_cycles(*u, hp), mem);
        for (int t = 1; t <= dt; ++t) {
            SCOPED_TRACE(std::to_string(t) + " of " + std::to_string(dt));
            const nat::native_problem_t p = problem(8, 4096, 4096, t, true);
            const nat::native_plan_t q = nat::heuristic_plan(p, *u, hp);
            ASSERT_EQ(q.col_groups, 0);
            const nat::native_plan_cost_t c
                    = nat::native_plan_cost(q, p, *u, hp);
            ASSERT_GT(c.stream_kib, 0.0);
            const double want
                    = t >= dt ? mem : std::max(one_core, mem * t / dt);
            EXPECT_NEAR(c.stream / c.stream_kib, want, 1e-9 * want);
            const nat::native_plan_cost_t f
                    = nat::native_plan_cost(q, p, *u, hp, true);
            EXPECT_NEAR(f.stream / f.stream_kib, mem, 1e-9 * mem);
        }
    }
    const nat::heuristic_params_t slow_core = params("cm_stream_cycles=1");
    for (const int t : {8, 16, 24, 32, 64})
        for (const int M : {8, 64, 1024}) {
            SCOPED_TRACE(std::to_string(t) + " threads M " + std::to_string(M));
            const nat::native_problem_t p = problem(M, 4096, 4096, t, true);
            const nat::native_plan_t q = nat::heuristic_plan(p, domains8(), hp);
            EXPECT_EQ(nat::native_plan_cost(q, p, domains8(), hp).cycles,
                    nat::native_plan_cost(q, p, domains8(), slow_core).cycles);
        }
}

// A team of whole domains and one more thread prices that thread's domain at
// the one-core rate, not as a full domain: the BF16 slice of M 8, N 4096,
// K 4096 on the 8-core domains is modeled no slower at 33 and 65 threads
// than at 32 and 64, and at 97 within cm_gain_pct of 96.
TEST(NativeCostModel, TeamsOfWholeDomainsAndOneMoreThread) {
    const nat::heuristic_params_t hp {};
    const auto cycles = [&hp](int threads) {
        const nat::native_problem_t p = problem(8, 4096, 4096, threads, true);
        const nat::native_plan_t q = nat::heuristic_plan(p, domains8(), hp);
        EXPECT_EQ(q.threads, threads);
        EXPECT_EQ(q.col_groups, 0);
        return nat::native_plan_cost(q, p, domains8(), hp).cycles;
    };
    EXPECT_LE(cycles(33), cycles(32));
    EXPECT_LE(cycles(65), cycles(64));
    EXPECT_LE(cycles(97), cycles(96) * (100 + hp.cm_gain_pct) / 100.0);
}

// The long-stream rules weigh full L3 domains where the block would keep a
// K pass shorter than K: the BF16 head of N 151936, K 2048 at M 64, whose
// rules' block takes K passes, takes M blocks of tile_rows rows over all of
// K at 1 to 25 threads of the 8-core domains, while at M 96, one pass over
// all of K, the same teams keep the one row block the threads of their
// domains price.  The M blocks of the head at M 33 on the 32-core domains
// need a K above cm_block_k only where the team fills its domains: at 32
// threads it keeps its K passes, at 31 and at 33 to 37 it takes the blocks.
TEST(NativeCostModel, LongStreamsWeighFullDomainsForAShorterPass) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs the BF16 kernels";
    const nat::heuristic_params_t hp {};
    for (const int threads : {1, 2, 3, 5, 9, 13, 17, 25}) {
        const nat::native_plan_t blocks
                = plan(domains8(), 64, 151936, 2048, threads);
        EXPECT_EQ(blocks.mb, hp.tile_rows) << threads << " " << text(blocks);
        EXPECT_EQ(blocks.kc, 2048) << threads << " " << text(blocks);
        EXPECT_LT(rules(domains8(), 64, 151936, 2048, threads).kc, 2048);
        const nat::native_plan_t one
                = plan(domains8(), 96, 151936, 2048, threads);
        EXPECT_EQ(one.mb, 96) << threads << " " << text(one);
        EXPECT_EQ(one.kc, 2048) << threads << " " << text(one);
    }
    for (const int threads : {31, 32, 33, 35, 37}) {
        const nat::native_plan_t q
                = plan(domains32(), 33, 151936, 2048, threads);
        if (threads == 32) {
            EXPECT_EQ(q.mb, 33) << text(q);
            EXPECT_LT(q.kc, 2048) << text(q);
        } else {
            EXPECT_EQ(q.mb, hp.tile_rows) << threads << " " << text(q);
            EXPECT_EQ(q.kc, 2048) << threads << " " << text(q);
        }
    }
}

// A team on shared cores maps its threads to domains of the domain's cores
// times its threads a core, and its memory terms keep the domain's cores:
// 48 threads on 24 cores of 6-core domains take domains of 12 threads,
// whose link streams a KiB for each of them at twice the price of a thread
// of a domain of 6 threads, one a core; the price a KiB, the tall price and
// whether one core streams slower are those of the 6 cores.
TEST(NativeCostModel, SharedCoresKeepTheDomainsLink) {
    nat::UarchParams u = caches(24, 6);
    u.physical_cores = 24;
    const nat::heuristic_params_t hp {};
    nat::heuristic_params_t shared;
    shared.domain_threads = 12;
    shared.shared_cores = true;
    nat::heuristic_params_t pin6, pin12;
    pin6.domain_threads = 6;
    pin12.domain_threads = 12;
    EXPECT_EQ(nat::native_plan_link_threads(u, shared), 6);
    EXPECT_EQ(nat::native_plan_link_threads(u, pin12), 12);
    EXPECT_EQ(nat::native_plan_mem_cycles(u, shared),
            nat::native_plan_mem_cycles(u, hp));
    EXPECT_EQ(nat::native_plan_tall_pct(u, shared),
            nat::native_plan_tall_pct(u, hp));
    EXPECT_EQ(nat::native_plan_core_streams(u, shared),
            nat::native_plan_core_streams(u, hp));
    EXPECT_LT(nat::native_plan_mem_cycles(u, pin12),
            nat::native_plan_mem_cycles(u, hp));
    const double mem = nat::native_plan_mem_cycles(u, hp);
    const nat::native_problem_t p = problem(16, 4608, 4096, 48, true);
    const nat::native_plan_t q = nat::heuristic_plan(p, u, hp);
    ASSERT_EQ(q.col_groups, 0) << text(q);
    const nat::native_plan_cost_t a = nat::native_plan_cost(q, p, u, shared);
    const nat::native_plan_cost_t b = nat::native_plan_cost(q, p, u, pin6);
    ASSERT_GT(a.stream_kib, 0.0);
    ASSERT_GT(b.stream_kib, 0.0);
    EXPECT_NEAR(a.stream / a.stream_kib, 2 * mem, 1e-9 * mem);
    EXPECT_NEAR(b.stream / b.stream_kib, mem, 1e-9 * mem);
}

// The one-core rate bounds the streams of the cores a domain's threads run
// on, which threads on shared cores share: eight threads bound to one core
// of an 8-core domain (a domain of 64 threads at the team's 8 a core) stream
// a KiB of the domain at the one-core rate, not at an eighth of it; a full
// domain of domain_threads 4 on shared cores, 64 threads on 32 cores, runs
// on 2 cores and prices a KiB a thread at twice the one-core rate, not at
// the price of its link below it.
TEST(NativeCostModel, OneCoreRateBoundsTheCoresOfADomain) {
    nat::UarchParams u = domains8();
    u.physical_cores = 1;
    const nat::native_problem_t p = problem(16, 4096, 4096, 8, true);
    const nat::native_plan_t q
            = nat::heuristic_plan(p, u, nat::heuristic_params_t {});
    ASSERT_EQ(q.threads, 8) << text(q);
    ASSERT_EQ(q.col_groups, 0) << text(q);
    nat::heuristic_params_t one_core;
    one_core.domain_threads = nat::native_team_domain_threads(8, u);
    one_core.shared_cores = true;
    ASSERT_EQ(one_core.domain_threads, 64);
    const double rate
            = std::min<double>(nat::native_plan_stream_cycles(u, one_core),
                    nat::native_plan_mem_cycles(u, one_core));
    const nat::native_plan_cost_t c = nat::native_plan_cost(q, p, u, one_core);
    ASSERT_GT(c.stream_kib, 0.0);
    EXPECT_NEAR(c.stream / c.stream_kib / q.threads, rate, 1e-9 * rate);
    // The core, not the link, limits those streams: the idle of every column
    // tile of a worker counts, as with no limit on the tiles that idle.
    nat::heuristic_params_t every_tile = one_core;
    every_tile.cm_sync_tiles = static_cast<int>(nat::kNativeKeyBig20);
    ASSERT_GT(c.memory, c.stream);
    EXPECT_EQ(c.memory, nat::native_plan_cost(q, p, u, every_tile).memory);

    nat::UarchParams v = domains8();
    v.physical_cores = 32;
    nat::heuristic_params_t pin4;
    pin4.domain_threads = 4;
    pin4.shared_cores = true;
    const nat::native_problem_t p64 = problem(16, 4096, 4096, 64, true);
    const nat::native_plan_t q64 = nat::heuristic_plan(p64, v, pin4);
    ASSERT_EQ(q64.threads, 64) << text(q64);
    ASSERT_EQ(q64.col_groups, 0) << text(q64);
    const nat::native_plan_cost_t c64
            = nat::native_plan_cost(q64, p64, v, pin4);
    ASSERT_GT(c64.stream_kib, 0.0);
    EXPECT_NEAR(c64.stream / c64.stream_kib, 2 * rate, 1e-9 * rate);
}

// Where the plan has the cores of the team's places, the one-core floor of a
// domain reads its share of the cores of its workers' places: a team of 16
// on 12 places of one core of 6-core domains, the first 4 of both its
// CPUs, binds two threads to each of those 4, so 8 workers under
// threads_cap 8 stream on 4 cores, twice the one-core rate a KiB a thread,
// where the team's proportion would give them 6.  16 places of one core,
// of both its CPUs, give a team of 32 threads in two domains of 16 the
// cores of both halves: each domain streams at its link's price, not at the
// floor of one core.
TEST(NativeCostModel, OneCoreFloorReadsTheCoresOfTheWorkersPlaces) {
    static const int table[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    nat::UarchParams w = caches(32, 6);
    w.physical_cores = 12;
    w.mem_cycles = 1200;
    nat::heuristic_params_t cap8;
    cap8.threads_cap = 8;
    const nat::native_problem_t p = problem(16, 4096, 4096, 16, true);
    const nat::native_plan_t q = nat::heuristic_plan(p, w, cap8);
    ASSERT_EQ(q.threads, 8) << text(q);
    ASSERT_EQ(q.col_groups, 0) << text(q);
    nat::heuristic_params_t shared;
    shared.domain_threads = nat::native_team_domain_threads(16, w);
    shared.shared_cores = true;
    ASSERT_EQ(shared.domain_threads, 8);
    nat::heuristic_params_t placed = shared;
    placed.place_cores = table;
    placed.places = static_cast<int>(std::size(table));
    const double one
            = std::min<double>(nat::native_plan_stream_cycles(w, shared),
                    nat::native_plan_mem_cycles(w, shared));
    const nat::native_plan_cost_t a = nat::native_plan_cost(q, p, w, placed);
    const nat::native_plan_cost_t b = nat::native_plan_cost(q, p, w, shared);
    ASSERT_GT(a.stream_kib, 0.0);
    ASSERT_GT(b.stream_kib, 0.0);
    EXPECT_NEAR(a.stream / a.stream_kib, 2 * one, 1e-9 * one);
    EXPECT_LT(b.stream / b.stream_kib, a.stream / a.stream_kib);

    std::vector<int> by_core;
    for (int n = 1; n <= 16; ++n)
        by_core.push_back(n);
    nat::UarchParams v = domains8();
    v.physical_cores = 16;
    const nat::native_problem_t p32 = problem(16, 4096, 4096, 32, true);
    const nat::native_plan_t q32
            = nat::heuristic_plan(p32, v, nat::heuristic_params_t {});
    ASSERT_EQ(q32.threads, 32) << text(q32);
    ASSERT_EQ(q32.col_groups, 0) << text(q32);
    nat::heuristic_params_t halves;
    halves.domain_threads = nat::native_team_domain_threads(32, v);
    halves.shared_cores = true;
    halves.place_cores = by_core.data();
    halves.places = static_cast<int>(by_core.size());
    ASSERT_EQ(halves.domain_threads, 16);
    const double link = nat::native_plan_mem_cycles(v, halves) * (16.0 / 8);
    const nat::native_plan_cost_t c
            = nat::native_plan_cost(q32, p32, v, halves);
    ASSERT_GT(c.stream_kib, 0.0);
    EXPECT_NEAR(c.stream / c.stream_kib, link, 1e-9 * link);
}

} // namespace
