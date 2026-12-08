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

// The BF16 module's rules and its cost model's search (native_bf16_* of
// families/bf16): the K bound of the M blocks of long streams, the blocks
// of a mid-sized slice, the traversal, the makespan of each order and the
// superblocks, the row groups of any team and of a team that is not a
// multiple of the L3 domain, the blocks of a padded N and the small weight.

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

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_family_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_grid.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_file.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"
#include "matmul_native/native_brgemm_test_utils.hpp"
#include "matmul_native/native_cost_model_test_utils.hpp"

namespace {

using namespace native_brgemm_test::cost_model;

// Where one core streams slower than its share of the link, the M blocks
// of a BF16 team that fills each L3 domain it spans take only a K above
// cm_block_k: on the 32-thread domains the M 32 lm_heads of N 262144,
// K 1536 and of N 151936, K 2048 keep their K passes at 32 threads, which
// the 8- and 16-thread domains replace by the blocks, and K 2560 takes
// them.  cm_block_k=0 and a slower core's limit lifted give the blocks
// back.  Teams of 8 to 28 and of 48 threads, and f16 plans, take the plan
// of no bound: the blocks at 16 threads for N 128256, K 2048.
TEST(NativeCostModel, ShortBlocksNeedALongerKWhereOneCoreStreamsSlower) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    const nat::heuristic_params_t unbounded = params("cm_block_k=0");
    const int heads[][2] = {{262144, 1536}, {151936, 2048}, {128256, 2048}};
    for (const auto &s : heads)
        for (const int threads : {8, 16, 24, 28, 48}) {
            SCOPED_TRACE("N " + std::to_string(s[0]) + " K "
                    + std::to_string(s[1]) + " threads "
                    + std::to_string(threads));
            const nat::native_problem_t p
                    = problem(32, s[0], s[1], threads, true);
            EXPECT_TRUE(same(nat::heuristic_plan(p, domains32(),
                                     nat::heuristic_params_t {}),
                    nat::heuristic_plan(p, domains32(), unbounded)));
        }
    const nat::native_plan_t t16 = plan(domains32(), 32, 128256, 2048, 16);
    EXPECT_EQ(t16.mb, 6) << text(t16);
    EXPECT_EQ(t16.kc, 2048);
    for (const auto &s : heads) {
        SCOPED_TRACE(
                "f16 N " + std::to_string(s[0]) + " K " + std::to_string(s[1]));
        nat::native_problem_t p = problem(32, s[0], s[1], 32, true);
        p.src_dt = p.wei_dt = p.dst_dt = data_type_t::f16;
        const nat::native_plan_t f = nat::heuristic_plan(
                p, domains32(), nat::heuristic_params_t {});
        EXPECT_TRUE(same(f, nat::heuristic_plan(p, domains32(), unbounded)));
        if (f.kind == nat::native_kernel_kind_t::f16_ph && s[0] != 128256) {
            EXPECT_EQ(f.mb, 6) << text(f);
            EXPECT_EQ(f.kc, s[1]);
        }
    }
    const int shapes[][2] = {{262144, 1536}, {151936, 2048}};
    for (const auto &s : shapes) {
        SCOPED_TRACE(
                "N " + std::to_string(s[0]) + " K " + std::to_string(s[1]));
        const nat::native_problem_t p = problem(32, s[0], s[1], 32, true);
        const nat::native_plan_t q = plan(domains32(), 32, s[0], s[1], 32);
        EXPECT_EQ(q.mb, 32) << text(q);
        EXPECT_LT(q.kc, s[1]);
        for (const nat::UarchParams *u : {&domains8(), &domains16()}) {
            const nat::native_plan_t b = plan(*u, 32, s[0], s[1], 32);
            EXPECT_EQ(b.mb, 6) << text(b);
            EXPECT_EQ(b.kc, s[1]);
        }
        for (const std::string lift :
                {"cm_block_k=0", "cm_stream_cycles=424"}) {
            const nat::native_plan_t b
                    = nat::heuristic_plan(p, domains32(), params(lift));
            EXPECT_EQ(b.mb, 6) << lift << " " << text(b);
            EXPECT_EQ(b.kc, s[1]) << lift;
            EXPECT_EQ(nat::validate_native_plan(b, p), nullptr) << lift;
        }
    }
    const nat::native_plan_t r = plan(domains32(), 32, 262144, 2560, 32);
    EXPECT_EQ(r.mb, 6) << text(r);
    EXPECT_EQ(r.kc, 2560);
    EXPECT_EQ(nat::heuristic_plan(problem(32, 262144, 2560, 32, true),
                      domains32(), params("cm_block_k=2560"))
                      .mb,
            32);
}

// A BF16 slice of 2048 to 8191 rows and N of 384 to 3072 takes the blocks
// schedule on 31 threads of the 8-core domains: M 2048 of N 768, K 3072 and
// of N 576, K 2048, and M 4096 and 8191 of N 3072, K 768; M 1024, M 8192,
// N 288, N 4096, a bf16_blocks_min_m above M and blocks=0 keep the slice,
// and the row groups an earlier rule gives (the traffic rule's at M 6144 of
// N 768, K 3072, and those of 32 threads without the makespan and traffic
// rules) stay.  On 63 threads of 32-core domains N starts at 768: M 2048 of
// N 576 keeps the slice, of N 768, K 3072 takes the blocks schedule.
TEST(NativeCostModel, MidRowsNarrowBf16TakesTheBlocksSchedule) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    const auto at = [](int M, int N, int K, const std::string &pin) {
        return nat::heuristic_plan(problem(M, N, K, 31, true), domains8(),
                pin.empty() ? nat::heuristic_params_t {} : params(pin));
    };
    for (const auto &s : {std::array<int, 3> {2048, 768, 3072},
                 std::array<int, 3> {8191, 3072, 768},
                 std::array<int, 3> {4096, 3072, 768}}) {
        const nat::native_plan_t q = at(s[0], s[1], s[2], "");
        EXPECT_GT(q.unit_tiles, 0) << s[0] << " " << text(q);
        EXPECT_EQ(q.col_groups, 0) << s[0];
        EXPECT_EQ(nat::validate_native_plan(
                          q, problem(s[0], s[1], s[2], 31, true)),
                nullptr)
                << s[0];
        EXPECT_EQ(at(s[0], s[1], s[2], "blocks=0").unit_tiles, 0) << s[0];
    }
    EXPECT_EQ(at(1024, 768, 3072, "").unit_tiles, 0);
    EXPECT_EQ(at(8192, 768, 3072, "").unit_tiles, 0);
    EXPECT_EQ(at(4096, 288, 1536, "").unit_tiles, 0);
    EXPECT_EQ(at(2048, 4096, 1024, "").unit_tiles, 0);
    EXPECT_EQ(at(2048, 768, 3072, "bf16_blocks_min_m=4096").unit_tiles, 0);
    EXPECT_GT(at(4096, 3072, 768, "bf16_blocks_min_m=4096").unit_tiles, 0);
    const nat::native_plan_t traffic = at(6144, 768, 3072, "");
    EXPECT_GT(traffic.col_groups, 0) << text(traffic);
    EXPECT_EQ(traffic.unit_tiles, 0) << text(traffic);
    const nat::native_plan_t groups
            = nat::heuristic_plan(problem(4096, 768, 4096, 32, true),
                    domains8(), params("makespan=0,traffic_groups=0"));
    EXPECT_GT(groups.col_groups, 0) << text(groups);
    EXPECT_EQ(groups.unit_tiles, 0) << text(groups);
    EXPECT_GT(at(2048, 576, 2048, "").unit_tiles, 0);
    const auto wide = [](int M, int N, int K) {
        return nat::heuristic_plan(problem(M, N, K, 63, true), domains32(),
                nat::heuristic_params_t {});
    };
    EXPECT_EQ(wide(2048, 576, 2048).unit_tiles, 0);
    EXPECT_GT(wide(2048, 768, 3072).unit_tiles, 0);
}

// A BF16 slice of 4096 to 16383 rows, N above 3072 up to 4096 in whole blocks
// and K of 512 to 1024 takes the blocks schedule in units of two column tiles on
// teams of two to four 8-core domains (12, 31 and 32 threads; M 16383 at K
// 512, where K 1024 takes the traffic rule's row groups); not past each
// bound, at a padded N, over a domain's share of the source above its L3 share
// (M 16383 at 32 threads: l3_pct 12, where 13 takes them), on one domain, on
// 33 and 64 threads of 8-core domains, on 16-core and 32-core domains or with
// the blocks rule off.  N 3072 takes the slice blocks rule's units of one
// tile.
TEST(NativeCostModel, WideBf16TakesBlocksOfTwoTiles) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    const auto at = [](int M, int N, int K, int threads,
                            const std::string &pin = std::string()) {
        return nat::heuristic_plan(problem(M, N, K, threads, true), domains8(),
                pin.empty() ? nat::heuristic_params_t {} : params(pin));
    };
    for (const auto &s : {std::array<int, 4> {4096, 4096, 1024, 31},
                 std::array<int, 4> {4096, 4096, 1024, 32},
                 std::array<int, 4> {8192, 4096, 1024, 31},
                 std::array<int, 4> {8192, 3104, 1024, 32},
                 std::array<int, 4> {8192, 4096, 512, 31},
                 std::array<int, 4> {16383, 4096, 512, 31},
                 std::array<int, 4> {16383, 4096, 512, 32},
                 std::array<int, 4> {4096, 4096, 1024, 12}}) {
        const nat::native_plan_t q = at(s[0], s[1], s[2], s[3]);
        EXPECT_EQ(q.unit_tiles, 2) << s[0] << " " << s[1] << " " << text(q);
        EXPECT_EQ(q.col_groups, 0) << s[0] << " " << s[1];
        EXPECT_EQ(nat::validate_native_plan(
                          q, problem(s[0], s[1], s[2], s[3], true)),
                nullptr)
                << s[0] << " " << s[1];
        EXPECT_EQ(at(s[0], s[1], s[2], s[3], "blocks=0").unit_tiles, 0)
                << s[0] << " " << s[1];
    }
    EXPECT_EQ(at(4095, 4096, 1024, 31).unit_tiles, 0);
    EXPECT_EQ(at(16384, 4096, 1024, 31).unit_tiles, 0);
    EXPECT_EQ(at(4096, 4128, 1024, 31).unit_tiles, 0);
    EXPECT_EQ(at(4096, 4096, 1026, 31).unit_tiles, 0);
    EXPECT_EQ(at(8192, 4096, 510, 31).unit_tiles, 0);
    nat::native_problem_t padded = problem(4096, 4096, 1024, 31, true);
    padded.valid_n = 4090;
    EXPECT_EQ(
            nat::heuristic_plan(padded, domains8(), nat::heuristic_params_t {})
                    .unit_tiles,
            0);
    EXPECT_EQ(at(4096, 4096, 1024, 8).unit_tiles, 0);
    EXPECT_EQ(at(4096, 3072, 1024, 31).unit_tiles, 1);
    EXPECT_EQ(at(16384, 4096, 512, 31).unit_tiles, 0);
    EXPECT_EQ(at(16383, 4096, 512, 32, "l3_pct=12").unit_tiles, 0);
    EXPECT_EQ(at(16383, 4096, 512, 32, "l3_pct=13").unit_tiles, 2);
    for (const int threads : {33, 64})
        EXPECT_EQ(at(4096, 4096, 1024, threads).unit_tiles, 0) << threads;
    for (const int threads : {32, 64})
        EXPECT_EQ(nat::heuristic_plan(problem(4096, 4096, 1024, threads, true),
                          domains16(), nat::heuristic_params_t {})
                          .unit_tiles,
                0)
                << threads;
    EXPECT_EQ(nat::heuristic_plan(problem(4096, 4096, 1024, 63, true),
                      domains32(), nat::heuristic_params_t {})
                      .unit_tiles,
            0);
}

// The traversal rule of a BF16 slice, case by case on the 8-core domains:
// each trigger at its bound and just past it, on a slice (31 threads where
// no rule takes row groups or the blocks schedule, the slice schedule, or 32
// threads without the makespan, traffic and blocks rules), the ViT FFN down
// projection, K at 8192 and above it, and the plans it leaves at m_inner:
// decode rows, N above M (on the slice schedule), row groups, the blocks
// schedule, its narrow-N and wide cases, no L3, the switch off.  m_inner
// pinned is the default the rule reads; n_inner pinned stays.
TEST(NativeCostModel, TraversalRuleCases) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    using tr = nat::native_traversal_t;
    enum schedule_t { slice, row_groups, blocks };
    const std::string iso = "makespan=0,traffic_groups=0,blocks=0";
    const std::string sliced = "schedule=slice";
    const struct {
        const char *what;
        int M, N, K, threads;
        std::string pin;
        bool l3;
        schedule_t schedule;
        tr want;
    } cases[] = {
            {"K up to 1024, 4 sources fill a domain", 4096, 4096, 1024, 31,
                    "blocks=0", true, slice, tr::n_inner},
            {"4 sources just short of a domain", 4096, 4096, 1022, 31,
                    "blocks=0", true, slice, tr::m_inner},
            {"source of 2 domains", 16384, 4096, 2048, 32, iso, true, slice,
                    tr::n_inner},
            {"source just short of 2 domains", 16368, 4096, 2048, 32, iso, true,
                    slice, tr::m_inner},
            {"N 2048 from 4096 rows", 4096, 2048, 2048, 32, iso, true, slice,
                    tr::n_inner},
            {"N 2048 below 4096 rows", 4064, 2048, 2048, 32, iso, true, slice,
                    tr::m_inner},
            {"N above 2048 at 4096 rows", 4096, 2080, 2048, 32, iso, true,
                    slice, tr::m_inner},
            {"ViT FFN down projection", 25088, 768, 3072, 31, sliced, true,
                    slice, tr::n_inner},
            {"K 8192", 16384, 4096, 8192, 31, sliced, true, slice, tr::n_inner},
            {"K above 8192", 16384, 4096, 8224, 31, sliced, true, slice,
                    tr::m_inner},
            {"an LLM FFN down projection of K 18944", 16384, 3584, 18944, 31,
                    sliced, true, slice, tr::m_inner},
            {"decode rows", 128, 128, 16384, 31, "", true, slice, tr::m_inner},
            {"N above M", 4096, 8192, 1024, 31, sliced, true, slice,
                    tr::m_inner},
            {"row groups of the traffic rule", 8192, 768, 3072, 31, "", true,
                    row_groups, tr::m_inner},
            {"blocks schedule", 2048, 768, 3072, 31, "", true, blocks,
                    tr::m_inner},
            {"narrow-N blocks schedule", 4096, 96, 1536, 16, "unit_tiles=1",
                    true, blocks, tr::m_inner},
            {"wide blocks schedule", 4096, 4096, 1024, 31, "", true, blocks,
                    tr::m_inner},
            {"no L3", 4096, 4096, 1024, 31, "", false, slice, tr::m_inner},
            {"switch off", 4096, 4096, 1024, 31, "blocks=0,bf16_traversal=0",
                    true, slice, tr::m_inner},
            {"m_inner pinned", 4096, 4096, 1024, 31,
                    "blocks=0,traversal=m_inner", true, slice, tr::n_inner},
            {"n_inner pinned, switch off", 4096, 4096, 1024, 31,
                    "blocks=0,bf16_traversal=0,traversal=n_inner", true, slice,
                    tr::n_inner},
    };
    const nat::UarchParams no_l3 = caches(0, 8);
    for (const auto &c : cases) {
        const nat::native_plan_t q = nat::heuristic_plan(
                problem(c.M, c.N, c.K, c.threads, true),
                c.l3 ? domains8() : no_l3,
                c.pin.empty() ? nat::heuristic_params_t {} : params(c.pin));
        const schedule_t got = q.unit_tiles > 0 ? blocks
                : q.col_groups > 0              ? row_groups
                                                : slice;
        EXPECT_EQ(got, c.schedule) << c.what << " " << text(q);
        EXPECT_EQ(q.traversal, c.want) << c.what << " " << text(q);
    }
}

// The busiest worker of a slice in each order: 32 row blocks of 132 rows
// (the last of 4) times 4 column tiles of 32 among 126 workers.  Under
// m_inner the two workers of two tiles each take a light last row block;
// under n_inner the last row block's tiles are the last 4 tiles and one of
// the two takes two full tiles.  Past a bound only whether the work stays
// below it counts.
TEST(NativeCostModel, SliceMakespanFollowsTheOrder) {
    using tr = nat::native_traversal_t;
    constexpr int64_t kAny = std::numeric_limits<int64_t>::max();
    nat::native_grid_t g;
    g.nr = 32;
    g.mr = 12;
    g.mb = 132;
    g.m_blocks = 32;
    g.n_tiles = 4;
    EXPECT_EQ(nat::native_slice_makespan(g, 4096, 126, 0, kAny, tr::m_inner),
            132 * 32 + 4 * 32);
    EXPECT_EQ(nat::native_slice_makespan(g, 4096, 126, 0, kAny, tr::n_inner),
            2 * 132 * 32);
    EXPECT_EQ(nat::native_slice_makespan(g, 4096, 126, 0, 5000, tr::n_inner),
            5000);
    EXPECT_EQ(nat::native_slice_makespan(g, 4096, 128, 0, kAny, tr::n_inner),
            132 * 32);
}

// The makespan rule weighs a BF16 n_inner slice in the order it runs: N=128
// K=1024 M=4096 on the 8-core domains.  The 132-row blocks the m_inner order
// balances at 126 threads leave a worker two full tiles under n_inner; there
// the plan stays an n_inner slice whose busiest worker takes no more than at
// 125 threads.  Every team of 120 to 128 threads gives the busiest worker of
// its slice, in the order the plan runs, at most 1.05 times the mean.
TEST(NativeCostModel, NInnerSlicesWeighTheirGridInTheirOrder) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    constexpr int M = 4096, N = 128, K = 1024;
    const auto busiest = [&](const nat::native_plan_t &q) {
        return nat::native_slice_makespan(nat::native_grid_of(q), M,
                std::max(1, q.threads), 0, std::numeric_limits<int64_t>::max(),
                q.traversal);
    };
    for (int threads = 120; threads <= 128; ++threads) {
        const nat::native_plan_t q = plan(domains8(), M, N, K, threads);
        ASSERT_EQ(q.col_groups, 0) << threads << " " << text(q);
        ASSERT_EQ(q.unit_tiles, 0) << threads << " " << text(q);
        EXPECT_LE(busiest(q) * q.threads * 100,
                nat::native_grid_work(q, M, 0) * 105)
                << threads << " " << text(q);
    }
    const nat::native_plan_t at125 = plan(domains8(), M, N, K, 125);
    const nat::native_plan_t at126 = plan(domains8(), M, N, K, 126);
    EXPECT_EQ(at126.traversal, nat::native_traversal_t::n_inner) << text(at126);
    EXPECT_LE(busiest(at126), busiest(at125)) << text(at126);
}

// The L2 panel of a BF16 slice that walks the columns of each row block, case
// by case: on a 32-core domain a one-pass block takes the most whole calls
// whose source rows fit 75 percent of L2 over the threads of one L2 (M 8192,
// N 1024 at 32 threads: 128 rows at K 3072, 96 at K 4096; M 4096, N 768,
// K 3072 at 31 threads: 128; 48 at K 4096 on 16 physical cores, 64 at K 3072
// on 64 threads of 32); 8- and 16-core domains, a pinned mb, K passes, the
// switch off and the row groups and blocks schedule of a pinned n_inner keep
// 192 rows.
TEST(NativeCostModel, PanelRuleCases) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    const auto cores = [](int physical) {
        nat::UarchParams u = domains32();
        u.physical_cores = physical;
        return u;
    };
    const nat::UarchParams one_l2 = cores(0), smt16 = cores(16),
                           smt32 = cores(32), smt64 = cores(64);
    const struct {
        const char *what;
        int M, N, K, threads;
        const char *pin;
        const nat::UarchParams *u;
        int mb;
    } cases[] = {
            {"K 3072", 8192, 1024, 3072, 32, "", &one_l2, 128},
            {"K 4096", 8192, 1024, 4096, 32, "", &one_l2, 96},
            {"31 threads", 4096, 768, 3072, 31, "", &one_l2, 128},
            {"16 cores for 32 threads", 8192, 1024, 4096, 32, "", &smt16, 48},
            {"32 cores for 64 threads", 8192, 1024, 3072, 64, "", &smt32, 64},
            {"64 cores for 64 threads", 8192, 1024, 3072, 64, "", &smt64, 128},
            {"8-core domains", 8192, 1024, 4096, 32, "schedule=slice",
                    &domains8(), 192},
            {"a 16-core domain", 8192, 1024, 4096, 16, "", &domains16(), 192},
            {"16-core domains", 8192, 1024, 4096, 32, "schedule=slice",
                    &domains16(), 192},
            {"mb pinned", 8192, 1024, 4096, 32, "mb=192", &one_l2, 192},
            {"K passes", 8192, 1024, 4096, 32, "kc=2048", &one_l2, 192},
            {"switch off", 8192, 1024, 4096, 32, "bf16_traversal=0", &one_l2,
                    192},
            {"blocks of a pinned n_inner", 8192, 1024, 4096, 32,
                    "traversal=n_inner,schedule=blocks", &one_l2, 192},
            {"row groups of a pinned n_inner", 8192, 1024, 4096, 32,
                    "traversal=n_inner,col_groups=16", &one_l2, 192},
    };
    for (const auto &c : cases) {
        const nat::native_problem_t p = problem(c.M, c.N, c.K, c.threads, true);
        const nat::native_plan_t q = nat::heuristic_plan(p, *c.u,
                *c.pin == '\0' ? nat::heuristic_params_t {} : params(c.pin));
        EXPECT_EQ(q.mb, c.mb) << c.what << " " << text(q);
        EXPECT_EQ(q.traversal,
                std::string(c.pin) == "bf16_traversal=0"
                        ? nat::native_traversal_t::m_inner
                        : nat::native_traversal_t::n_inner)
                << c.what;
        EXPECT_EQ(nat::validate_native_plan(q, p), nullptr) << c.what;
    }
}

// The superblock rule of a BF16 m_inner slice, case by case on the 8-core
// domains: a superblock of sb_kib KiB of source rows, at least one row block,
// at K 11008 and 4096 over a source larger than an L3 domain, on the slice
// schedule (the traffic rule takes row groups there), and with a smaller
// sb_kib;
// over a source that fits a domain, where a domain's share of
// the weight and one superblock fit half of its L3, at the bound where one
// superblock takes every row block and just past it, and where they do not
// fit; and the plans it leaves without, each of which takes superblocks
// without its condition: decode rows (two), n_inner (21, at 32 threads
// below), the blocks schedule (ten); and row groups, one column tile and the
// switch off.
TEST(NativeCostModel, SuperblockRuleCases) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    const struct {
        const char *what;
        int M, N, K, threads;
        const char *pin;
        int want;
    } cases[] = {
            {"K 11008: three row blocks", 16384, 4096, 11008, 31,
                    "schedule=slice", 3},
            {"K 4096: ten row blocks", 16384, 32000, 4096, 31, "schedule=slice",
                    10},
            {"sb_kib 3072: two row blocks", 16384, 32000, 4096, 31,
                    "schedule=slice,sb_kib=3072", 2},
            {"sb_kib 1: one row block", 16384, 32000, 4096, 31,
                    "schedule=slice,sb_kib=1", 1},
            {"a weight that stays: five of six row blocks", 1152, 2048, 4096,
                    31, "sb_kib=7680,mb=192", 5},
            {"a weight that stays: five row blocks in all", 960, 2048, 4096, 31,
                    "sb_kib=7680,mb=192", 0},
            {"a weight that stays: one superblock at the default", 1152, 2048,
                    4096, 31, "", 0},
            {"a weight over half of L3", 1152, 32000, 4096, 31, "sb_kib=7680",
                    0},
            {"decode rows", 128, 2048, 4096, 31, "mb=16,sb_kib=256", 0},
            {"row groups of the traffic rule", 8192, 768, 3072, 31, "", 0},
            {"blocks schedule", 16384, 32000, 4096, 31, "schedule=blocks", 0},
            {"one column tile", 16384, 32, 4096, 31, "", 0},
            {"switch off", 16384, 32000, 4096, 31,
                    "schedule=slice,bf16_superblock=0", 0},
    };
    for (const auto &c : cases) {
        const nat::native_plan_t q = nat::heuristic_plan(
                problem(c.M, c.N, c.K, c.threads, true), domains8(),
                *c.pin == '\0' ? nat::heuristic_params_t {} : params(c.pin));
        EXPECT_EQ(q.sb_blocks, c.want)
                << c.what << " " << text(q) << " m_blocks=" << q.m_blocks
                << " unit_tiles=" << q.unit_tiles << " traversal="
                << (q.traversal == nat::native_traversal_t::m_inner
                                   ? "m_inner"
                                   : "n_inner");
    }
    const nat::native_plan_t n_inner
            = nat::heuristic_plan(problem(16384, 4096, 2048, 32, true),
                    domains8(), params("makespan=0,traffic_groups=0,blocks=0"));
    EXPECT_EQ(n_inner.traversal, nat::native_traversal_t::n_inner)
            << text(n_inner);
    EXPECT_EQ(n_inner.sb_blocks, 0) << text(n_inner);
    // The narrow-N blocks schedule, which a slice the rule gave superblocks
    // turns into, keeps none.
    const nat::native_plan_t blocks = plan(domains8(), 2048, 256, 4096, 32);
    EXPECT_EQ(blocks.unit_tiles, 1) << text(blocks);
    EXPECT_EQ(blocks.sb_blocks, 0) << text(blocks);
}

// The traffic rule on the 8-core domains over a weight larger than the L3
// share: row groups of a domain's 8 threads at 32 threads, at 31 (the last
// group of 7) and over an odd count of column tiles (511 of N 16352), none
// of them sliced into superblocks.
TEST(NativeCostModel, TrafficRuleKeepsDomainRowGroupsForAnyTeam) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    const struct {
        int N, threads;
    } cases[] = {{16384, 32}, {16384, 31}, {16352, 32}, {16352, 31}};
    for (const auto &c : cases) {
        const nat::native_plan_t q
                = nat::heuristic_plan(problem(4096, c.N, 4096, c.threads, true),
                        domains8(), nat::heuristic_params_t {});
        EXPECT_EQ(q.col_groups, 8)
                << "N " << c.N << " threads " << c.threads << ": " << text(q);
        EXPECT_EQ(q.sb_blocks, 0) << text(q);
    }
}

// The row groups of a team over several domains that is not a multiple of
// the domain, case by case on the 8-core domains (an L3 share of 32 MiB): a
// BF16 weight of half the share and just above a third of it at 31 threads
// (the last group of 7) and at 12 (groups of 8 and 4), bands of rows of two
// and a half blocks a group, of block_rows and of a pinned mb; bands just
// short of them, a weight of a third of the share, 32 threads (a multiple of
// the domain), 7 (within a domain) and the switch off keep the slice.
TEST(NativeCostModel, UnevenTeamRowGroupRuleCases) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    const struct {
        const char *what;
        int M, N, K, threads;
        const char *pin;
        int want;
    } cases[] = {
            {"weight of half the share", 4096, 8192, 1024, 31, "", 8},
            {"weight just above a third of the share", 4096, 4096, 1376, 31, "",
                    8},
            {"12 threads", 4096, 8192, 1024, 12, "", 8},
            {"bands of two and a half blocks", 1860, 8192, 1024, 31, "", 8},
            {"bands of two and a half pinned blocks", 3720, 8192, 1024, 31,
                    "mb=384", 8},
            {"bands just short of two and a half blocks", 1856, 8192, 1024, 31,
                    "", 0},
            {"bands just short of two and a half pinned blocks", 3712, 8192,
                    1024, 31, "mb=384", 0},
            {"weight of a third of the share", 4096, 4096, 1360, 31, "", 0},
            {"32 threads", 4096, 8192, 1024, 32, "", 0},
            {"7 threads", 4096, 8192, 1024, 7, "", 0},
            {"switch off", 4096, 8192, 1024, 31, "traffic_groups=0", 0},
            {"column tiles that split evenly over the team", 16384, 3584, 3584,
                    28, "", 0},
            {"column tiles that split evenly at 12 threads", 8192, 3072, 3072,
                    12, "", 0},
            {"weight of an L3 domain", 4096, 8192, 2048, 31, "", 8},
            {"weight just above an L3 domain", 4096, 8192, 2080, 31, "", 0},
            {"weight above the share of l3_pct 50, within the domain", 4096,
                    8192, 1536, 31, "l3_pct=50", 8},
    };
    for (const auto &c : cases) {
        const nat::native_plan_t q = nat::heuristic_plan(
                problem(c.M, c.N, c.K, c.threads, true), domains8(),
                *c.pin == '\0' ? nat::heuristic_params_t {} : params(c.pin));
        EXPECT_EQ(q.col_groups, c.want) << c.what << " " << text(q);
        EXPECT_EQ(q.unit_tiles, 0) << c.what << " " << text(q);
    }
}

// The blocks schedule of a BF16 output of a padded N (valid_n), case by case
// on the 8-core domains: the vocabulary head of N 30522 at 31 and 32
// threads, from 8192 rows, and an output just above twice the 32 MiB share;
// rows just below 8192, an output of twice the share, one column tile, N a
// multiple of 32, a team of one domain and the switch off keep the slice.
TEST(NativeCostModel, PaddedNBlocksRuleCases) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    const struct {
        const char *what;
        int M, N, valid_n, K, threads;
        const char *pin;
        bool blocks;
    } cases[] = {
            {"vocabulary head", 16384, 30528, 30522, 128, 31, "", true},
            {"vocabulary head at 32 threads", 16384, 30528, 30522, 128, 32, "",
                    true},
            {"8192 rows", 8192, 30528, 30522, 768, 31, "", true},
            {"output just above twice the share", 8192, 4128, 4097, 768, 31, "",
                    true},
            {"rows just below 8192", 8191, 30528, 30522, 768, 31, "", false},
            {"output of twice the share", 8192, 4096, 4065, 768, 31, "", false},
            {"one column tile", 1327104, 32, 16, 16, 31, "", false},
            {"a small weight", 1327104, 64, 40, 144, 32, "", false},
            {"output of twice the share at the call's N, above it at the "
             "padded N",
                    8200, 4096, 4091, 768, 31, "", false},
            {"N a multiple of 32", 16384, 30528, 0, 128, 31, "", false},
            {"a team of one domain", 16384, 30528, 30522, 128, 8, "", false},
            {"switch off", 16384, 30528, 30522, 128, 31, "blocks=0", false},
    };
    for (const auto &c : cases) {
        nat::native_problem_t p = problem(c.M, c.N, c.K, c.threads, true);
        p.valid_n = c.valid_n;
        const nat::native_plan_t q = nat::heuristic_plan(p, domains8(),
                *c.pin == '\0' ? nat::heuristic_params_t {} : params(c.pin));
        EXPECT_EQ(q.unit_tiles > 0, c.blocks) << c.what << " " << text(q);
    }
    // N 30512 into bf16 rows of half lines, into f32 rows of whole lines.
    for (const data_type_t dst : {data_type_t::bf16, data_type_t::f32}) {
        nat::native_problem_t p = problem(16384, 30528, 128, 31, true);
        p.valid_n = 30512;
        p.dst_dt = dst;
        const nat::native_plan_t q = nat::heuristic_plan(
                p, domains8(), nat::heuristic_params_t {});
        EXPECT_EQ(q.unit_tiles > 0, dst == data_type_t::bf16) << text(q);
    }
}

// The column walk of a BF16 slice of a padded N (valid_n) on one large L3
// domain, case by case: from 8192 rows whose output rows are not whole cache
// lines, 31 and 32 threads of a 32-core domain walk the columns of each row
// block (N 30522 at K 128 and 768, the bf16 rows of half lines of N 30512,
// K 8192 on the slice schedule); 33 threads (two domains: the blocks
// schedule), M 8191, the f32 rows of whole lines of N 30512, K 8224, the
// switch off, a team of one 8-core or 16-core domain, one thread and no L3
// keep m_inner.
TEST(NativeCostModel, OneDomainVocabularyWalkCases) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    using tr = nat::native_traversal_t;
    enum schedule_t { slice, blocks };
    const nat::UarchParams no_l3 = caches(0, 32);
    const data_type_t bf16 = data_type_t::bf16, f32 = data_type_t::f32;
    const struct {
        const char *what;
        int M, valid_n, K, threads;
        const char *pin;
        data_type_t dst;
        const nat::UarchParams *u;
        schedule_t schedule;
        tr want;
    } cases[] = {
            {"vocabulary head at 32 threads", 16384, 30522, 128, 32, "", bf16,
                    &domains32(), slice, tr::n_inner},
            {"31 threads", 16384, 30522, 768, 31, "", bf16, &domains32(), slice,
                    tr::n_inner},
            {"8192 rows", 8192, 30522, 128, 31, "", bf16, &domains32(), slice,
                    tr::n_inner},
            {"bf16 rows of half lines", 16384, 30512, 128, 32, "", bf16,
                    &domains32(), slice, tr::n_inner},
            {"K 8192", 16384, 30522, 8192, 32, "schedule=slice", bf16,
                    &domains32(), slice, tr::n_inner},
            {"33 threads", 16384, 30522, 128, 33, "", bf16, &domains32(),
                    blocks, tr::m_inner},
            {"rows just below 8192", 8191, 30522, 128, 32, "", bf16,
                    &domains32(), slice, tr::m_inner},
            {"f32 rows of whole lines", 16384, 30512, 128, 32, "", f32,
                    &domains32(), slice, tr::m_inner},
            {"K above 8192", 16384, 30522, 8224, 32, "schedule=slice", bf16,
                    &domains32(), slice, tr::m_inner},
            {"switch off", 16384, 30522, 128, 32, "bf16_traversal=0", bf16,
                    &domains32(), slice, tr::m_inner},
            {"an 8-core domain", 16384, 30522, 128, 8, "", bf16, &domains8(),
                    slice, tr::m_inner},
            {"a 16-core domain", 16384, 30522, 128, 16, "", bf16, &domains16(),
                    slice, tr::m_inner},
            {"one thread", 16384, 30522, 128, 1, "", bf16, &domains32(), slice,
                    tr::m_inner},
            {"no L3", 16384, 30522, 128, 32, "", bf16, &no_l3, slice,
                    tr::m_inner},
    };
    for (const auto &c : cases) {
        nat::native_problem_t p = problem(c.M, 30528, c.K, c.threads, true);
        p.valid_n = c.valid_n;
        p.dst_dt = c.dst;
        const nat::native_plan_t q = nat::heuristic_plan(p, *c.u,
                *c.pin == '\0' ? nat::heuristic_params_t {} : params(c.pin));
        EXPECT_EQ(q.unit_tiles > 0 ? blocks : slice, c.schedule)
                << c.what << " " << text(q);
        EXPECT_EQ(q.col_groups, 0) << c.what << " " << text(q);
        EXPECT_EQ(q.traversal, c.want) << c.what << " " << text(q);
    }
}

// A BF16 plan of fewer column tiles than threads above decode rows takes 8
// rows per call on the 32-core domains (M 4096, N 768, K 768 at 32 threads,
// 24 column tiles), whatever cm_short_rows, cm_tall_pct and domain_threads
// set.  It keeps the rules' rows at K 128, over the K passes of the rules'
// plan (M 256, N 512, K 197951 at 31 threads; K 8194, where K 8190 takes one
// pass), where the busiest worker would take more work (M 2048, N 512 at 31
// threads), at decode rows (M 128), on the 8- and 16-core domains whatever
// cm_tall_pct and domain_threads set, with mr pinned and without the cost
// model.
TEST(NativeCostModel, ShortRowsOfFewColumnTiles) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    const auto at = [](const nat::UarchParams &u, int M, int N, int K,
                            int threads, const std::string &pin = "") {
        return nat::heuristic_plan(problem(M, N, K, threads, true), u,
                pin.empty() ? nat::heuristic_params_t {} : params(pin));
    };
    EXPECT_EQ(at(domains32(), 4096, 768, 768, 32, "cost_model=0").mr, 12);
    for (const char *pin :
            {"", "cm_short_rows=1", "cm_short_rows=12", "cm_tall_pct=0",
                    "cm_tall_pct=1,cm_gain_pct=100", "domain_threads=8"})
        EXPECT_EQ(at(domains32(), 4096, 768, 768, 32, pin).mr, 8) << pin;
    const struct {
        int M, N, K, threads, mr;
    } cases[] = {{4096, 768, 128, 32, 12}, {4096, 768, 160, 32, 8},
            {256, 512, 197951, 31, 12}, {4096, 768, 8194, 32, 12},
            {4096, 768, 8190, 32, 8}, {2048, 512, 768, 31, 12},
            {2048, 512, 768, 32, 8}, {128, 512, 768, 32, 12},
            {256, 512, 768, 32, 8}};
    for (const auto &c : cases) {
        SCOPED_TRACE("M " + std::to_string(c.M) + " N " + std::to_string(c.N)
                + " K " + std::to_string(c.K) + " threads "
                + std::to_string(c.threads));
        const nat::native_plan_t q = at(domains32(), c.M, c.N, c.K, c.threads);
        EXPECT_EQ(q.mr, c.mr) << text(q);
        if (c.mr == 12) {
            EXPECT_TRUE(same(q,
                    at(domains32(), c.M, c.N, c.K, c.threads, "cost_model=0")))
                    << text(q);
        }
    }
    const struct {
        const nat::UarchParams *u;
        int N, threads;
    } few_cores[] = {{&domains8(), 768, 32}, {&domains16(), 768, 32},
            {&domains16(), 384, 16}};
    for (const auto &s : few_cores)
        for (const char *pin : {"", "cm_tall_pct=25", "domain_threads=32"})
            EXPECT_EQ(at(*s.u, 4096, s.N, 768, s.threads, pin).mr, 12)
                    << s.u->l3_domain_cores << " cores, " << s.threads
                    << " threads " << pin;
    EXPECT_EQ(at(domains32(), 4096, 768, 768, 32, "mr=12").mr, 12);
}

// BF16 L1 passes up to decode_m rows only (M 256: one pass of all of K
// 4864 at 8 threads); the slice of a weight of twice L2 (N 512, K 2048 at M
// 8192 and 32 threads) and the traffic rule's row groups just past it (N 544),
// and past K 2048 (N 256, K 2080).
TEST(NativeCostModel, SmallWeightAndL1PassBounds) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    EXPECT_EQ(plan(domains8(), 256, 896, 4864, 8).kc, 4864);
    const int cases[][3]
            = {{512, 2048, 0}, {544, 2048, 8}, {256, 2048, 0}, {256, 2080, 8}};
    for (const auto &c : cases) {
        const nat::native_plan_t q = plan(domains8(), 8192, c[0], c[1], 32);
        EXPECT_EQ(q.col_groups, c[2]) << c[0] << " " << c[1] << " " << text(q);
        EXPECT_EQ(q.unit_tiles, 0) << text(q);
    }
}

// A pinned col_groups that does not divide the team takes the grid of the
// built-in plan that has it: M 4096, N 512 at 31 threads on the 8-core
// domains, groups of 8 and 132-row blocks.
TEST(NativeCostModel, PinnedRowGroupsOfAnyTeamKeepTheGrid) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    const nat::native_plan_t q = plan(domains8(), 4096, 512, 4096, 31);
    const nat::native_plan_t r
            = nat::heuristic_plan(problem(4096, 512, 4096, 31, true),
                    domains8(), params("col_groups=8"));
    EXPECT_EQ(q.col_groups, 8) << text(q);
    EXPECT_EQ(q.mb, 132) << text(q);
    EXPECT_TRUE(r.col_groups == q.col_groups && r.mb == q.mb && r.nr == q.nr
            && r.mr == q.mr)
            << text(q) << " / " << text(r);
}

// BF16 row groups that do not divide the team or the column tiles are
// priced as the partition splits them: the busiest worker of groups of g
// threads over N of 15 column tiles computes as the busiest of the slice of
// its group's rows and threads, not as the slice of the team.
TEST(NativeCostModel, UnevenRowGroupsArePricedAsThePartitionSplitsThem) {
    const nat::heuristic_params_t hp {};
    const auto pinned = [&](int M, int threads, int groups) {
        const nat::native_problem_t p = problem(M, 480, 4096, threads, true);
        nat::native_plan_t q = nat::heuristic_plan(p, domains8(),
                params("cost_model=0,mb=12,col_groups="
                        + std::to_string(groups)));
        EXPECT_EQ(q.col_groups, groups);
        return std::make_pair(q, nat::native_plan_cost(q, p, domains8(), hp));
    };
    // Groups of 4 over 8 threads take 48 of 96 rows each, 15 tiles a thread;
    // of 5 over 8 threads, 60 and 36 rows over 5 and 3 threads, 15 tiles a
    // thread; of 4 over 7 threads, 48 rows over 4 and over 3 threads, the
    // latter 20 tiles a thread, the busiest.
    const struct {
        int M, threads, groups, rows, team;
    } cases[] = {{96, 8, 4, 48, 4}, {96, 8, 5, 60, 5}, {96, 7, 4, 48, 3}};
    for (const auto &c : cases) {
        SCOPED_TRACE(std::to_string(c.threads) + " threads in groups of "
                + std::to_string(c.groups));
        const auto [q, cost] = pinned(c.M, c.threads, c.groups);
        const auto [s, slice] = pinned(c.rows, c.team, 0);
        ASSERT_EQ(s.mb, q.mb);
        EXPECT_EQ(cost.core, slice.core) << text(q) << " / " << text(s);
    }
    const auto [q, cost] = pinned(96, 7, 4);
    const auto [s, slice] = pinned(96, 7, 0);
    EXPECT_GT(cost.core, slice.core) << text(q) << " / " << text(s);
}

// An odd BF16 team weighs two row groups of the larger and the smaller half
// of the team for a single row block: 7 threads over N 256 and K 4096 of
// M 100 take groups of 4 and 3 on the 8-core domains, which the rules
// leave a slice; the rows split in proportion to the groups' threads.
TEST(NativeCostModel, OddTeamsWeighTwoRowGroupsOfTheirHalves) {
    if (!bf16_kernels()) GTEST_SKIP() << "needs AVX512-BF16";
    const nat::native_plan_t q = plan(domains8(), 100, 256, 4096, 7);
    EXPECT_EQ(q.col_groups, 4) << text(q);
    EXPECT_EQ(nat::heuristic_plan(problem(100, 256, 4096, 7, true), domains8(),
                      params("cost_model=0"))
                      .col_groups,
            0);
    const nat::heuristic_params_t hp {};
    EXPECT_TRUE(nat::native_row_groups_split(100, 12, 4, 7, hp));
    EXPECT_EQ(nat::native_row_groups_split(100, 12, 2, 4, hp),
            nat::native_row_groups_split(100, 12, 3, 6, hp));
    EXPECT_FALSE(nat::native_row_groups_split(100, 12, 0, 7, hp));
    EXPECT_FALSE(nat::native_row_groups_split(24, 12, 2, 3, hp));
}

} // namespace
