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

// The INT8 module's cost terms and its cost model's search (native_int8_*
// of families/int8): the price of per-channel tiles and the kernels'
// accumulator sets, the row groups and the blocks of three calls.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_tile_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_file.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"
#include "matmul_native/native_brgemm_test_utils.hpp"
#include "matmul_native/native_cost_model_test_utils.hpp"

namespace {

using namespace native_brgemm_test::cost_model;

// The model prices per-channel INT8 tiles: K in quads at the plan's call
// width and rows per call, one byte per weight, the K pass the INT8 tile
// takes for the tile's rows; it prices no per-group INT8 tile.
TEST(NativeCostModel, PricesPerChannelInt8Tiles) {
    const nat::heuristic_params_t hp;
    const nat::native_problem_t p = problem(16, 4096, 4096, 32, false);
    const nat::native_plan_t q = rules8(domains32(), 16, 4096, 4096, 32);
    const nat::native_plan_cost_t c
            = nat::native_plan_cost(q, p, domains32(), hp);
    EXPECT_GT(c.core, 0);
    EXPECT_GT(c.stream, 0);
    // The weight stream of a worker: its 4 column tiles of 32 x 4096 bytes.
    EXPECT_DOUBLE_EQ(c.stream_kib, 4 * 32 * 4096 / 1024.0);
    nat::native_problem_t g = p;
    g.int8_scheme = nat::native_int8_scheme_t::per_group;
    EXPECT_FALSE(nat::native_plan_cost_int8(g));
    EXPECT_DOUBLE_EQ(nat::native_plan_cost(q, g, domains32(), hp).cycles, 0.0);
    // Half the bytes of a BF16 weight: half the stream.
    const nat::native_problem_t b = problem(16, 4096, 4096, 32, true);
    EXPECT_DOUBLE_EQ(
            nat::native_plan_cost(
                    rules(domains32(), 16, 4096, 4096, 32), b, domains32(), hp)
                    .stream_kib,
            2 * c.stream_kib);
}

// A single per-channel INT8 row block takes two row groups where they
// balance the slice on the 32-thread domain (M 55, N 2560: 2.5 column tiles
// a thread), not a balanced slice (N 65536) nor with a higher
// cm_group_skew_pct, and not 12 + 20 rows (M 32); M 16 keeps 12 + 4 rows,
// and the 8-thread domains and pins keep the rules' plan.
TEST(NativeCostModel, Int8RowGroups) {
    if (!int8_kernels()) GTEST_SKIP() << "needs AVX512-VNNI";
    EXPECT_TRUE(same(plan8(domains32(), 16, 4096, 4096, 32),
            rules8(domains32(), 16, 4096, 4096, 32)));
    EXPECT_EQ(plan8(domains32(), 55, 2560, 4096, 32).col_groups, 16);
    EXPECT_EQ(plan8(domains32(), 55, 65536, 5120, 32).col_groups, 0);
    EXPECT_EQ(plan8(domains32(), 32, 2560, 4096, 32).col_groups, 0);
    EXPECT_EQ(nat::heuristic_plan(problem(55, 2560, 4096, 32, false),
                      domains32(), params("cm_group_skew_pct=200"))
                      .col_groups,
            0);
    for (const int M : {16, 32, 55})
        for (const int N : {2560, 24576})
            EXPECT_TRUE(same(plan8(domains8(), M, N, 4096, 32),
                    rules8(domains8(), M, N, 4096, 32)))
                    << "M " << M << " N " << N;
    for (const char *pin : {"int8_mr=10", "col_groups=0", "schedule=slice"}) {
        const nat::native_problem_t p = problem(55, 2560, 4096, 32, false);
        EXPECT_TRUE(same(nat::heuristic_plan(p, domains32(), params(pin)),
                nat::heuristic_plan(p, domains32(),
                        params(std::string(pin) + ",cost_model=0"))))
                << pin;
    }
}

// An odd team weighs two row groups of its larger and its smaller half: the
// per-channel INT8 row block of M 64, N 256, K 4096 on the 8-core domains
// takes groups of 2, 3 and 4 threads at 3, 5 and 7 threads.
TEST(NativeCostModel, Int8OddTeamsWeighTwoRowGroupsOfTheirHalves) {
    if (!int8_kernels()) GTEST_SKIP() << "needs AVX512-VNNI";
    for (const int threads : {3, 5, 7}) {
        const nat::native_plan_t q = plan8(domains8(), 64, 256, 4096, threads);
        EXPECT_EQ(q.m_blocks, 1) << threads << " " << text(q);
        EXPECT_EQ(q.col_groups, (threads + 1) / 2) << threads << " " << text(q);
        EXPECT_EQ(nat::validate_native_plan(
                          q, problem(64, 256, 4096, threads, false)),
                nullptr);
    }
}

// With cm_int8_l1_pct (off by default), where one core streams no faster
// than its share of the domain's link, a single INT8 row block of three
// calls (M 32) takes 6 rows per call and the L1 pass at that percent of L1
// (40: 128 quads at K 4096) while its slab and rows over K fit the
// int8_l2_pct share of L2.  Long K, K of fewer quads than the pass, the
// 8-thread domains and pins keep the rules' plan.
TEST(NativeCostModel, Int8BlocksOfThreeCallsTakeTileRows) {
    if (!int8_kernels()) GTEST_SKIP() << "needs AVX512-VNNI";
    const nat::heuristic_params_t on = params("cm_int8_l1_pct=40");
    const auto with = [&](const nat::UarchParams &u, int M, int N, int K) {
        return nat::heuristic_plan(problem(M, N, K, 32, false), u, on);
    };
    EXPECT_TRUE(same(plan8(domains32(), 32, 24576, 4096, 32),
            rules8(domains32(), 32, 24576, 4096, 32)));
    const nat::native_plan_t q32 = with(domains32(), 32, 24576, 4096);
    EXPECT_EQ(q32.int8.rows_nv2, 6) << text(q32);
    EXPECT_EQ(q32.int8.pass_quads, 128);
    EXPECT_EQ(q32.col_groups, 0);
    EXPECT_TRUE(same(with(domains32(), 32, 5120, 17920),
            rules8(domains32(), 32, 5120, 17920, 32)));
    EXPECT_TRUE(same(with(domains32(), 32, 4096, 122),
            rules8(domains32(), 32, 4096, 122, 32)));
    EXPECT_TRUE(same(with(domains8(), 32, 24576, 4096),
            rules8(domains8(), 32, 24576, 4096, 32)));
    const nat::native_problem_t p32 = problem(32, 24576, 4096, 32, false);
    for (const char *pin : {"int8_mr=10", "int8_kc=1024", "mb=16"})
        EXPECT_TRUE(
                same(nat::heuristic_plan(p32, domains32(),
                             params(std::string(pin) + ",cm_int8_l1_pct=40")),
                        nat::heuristic_plan(p32, domains32(),
                                params(std::string(pin) + ",cost_model=0"))))
                << pin;
    EXPECT_EQ(
            nat::heuristic_plan(p32, domains32(), params("cm_int8_l1_pct=100"))
                    .int8.pass_quads,
            256);
}

// The model's step floor (cm_fma_lat 0) counts the accumulator sets of the
// call's kernel: a call of two rows keeps more than one set and waits its
// path's latency over them a step, while a set cm_fma_lat pins the floor
// whatever the sets; calls of five accumulators or more keep one set.
TEST(NativeCostModel, StepFloorCountsTheKernelsSets) {
    const char *const only
            = "cm_call_cycles=0,cm_tall_pct=0,cm_l2_bytes=4096,cm_l3_cycles=0";
    nat::UarchParams slow = priced8();
    dot_of(slow, nat::native_dot_path_t::int8).latency = 64;
    const nat::heuristic_params_t model
            = params(std::string(only) + ",cm_fma_lat=0");
    const nat::heuristic_params_t pin
            = params(std::string(only) + ",cm_fma_lat=64");
    for (const int M : {2, 12}) {
        SCOPED_TRACE("M " + std::to_string(M));
        const nat::native_problem_t s = problem(M, 4096, 4096, 32, false);
        const nat::native_plan_t q = nat::heuristic_plan(s, slow, model);
        const int nv = nat::native_int8_col_width(q, q.nr) / 16;
        const int rows = std::min({M, q.mb, nat::native_int8_call_rows(q, nv)});
        ASSERT_EQ(M % rows, 0);
        const int sets = nat::native_int8_kernel_sets(rows, nv);
        if (M == 2) { EXPECT_GT(sets, 1); }
        EXPECT_DOUBLE_EQ(nat::native_plan_cost(q, s, slow, pin).core,
                sets * nat::native_plan_cost(q, s, slow, model).core);
    }
}

} // namespace
