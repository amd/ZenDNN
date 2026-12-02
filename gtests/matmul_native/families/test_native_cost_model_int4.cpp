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

// The INT4 module's cost terms and its cost model's search (native_int4_*
// of families/int4): the price of s4 tiles, the groups over K, the row
// blocks and the plans of one group.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int4/int4_tile_plan.hpp"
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

// An s4 plan is priced on its per-group tile: weights of half a byte an
// element plus the group's scale (bf16 scales at groups of 128: 0.515625
// bytes), so, with the stream idle and the L3 reads priced out, its memory
// term over the same grid is that of a BF16 weight times 0.515625 / 2; each
// group adds one FMA per row and output vector to the core term; below
// cm_int4_min_m rows the model leaves the s4 plan to the rules.
TEST(NativeCostModel, PricesInt4Tiles) {
    const nat::native_problem_t g128 = int4_problem(6, 4096, 4096, 32, 128);
    EXPECT_DOUBLE_EQ(nat::native_plan_weight_bytes(g128), 0.515625);
    EXPECT_DOUBLE_EQ(nat::native_plan_weight_bytes(
                             int4_problem(6, 4096, 4096, 32, 128, 4)),
            0.53125);
    EXPECT_DOUBLE_EQ(nat::native_plan_weight_bytes(
                             int4_problem(6, 4096, 4096, 32, 4096)),
            0.5 + 2.0 / 4096);
    const nat::heuristic_params_t hp
            = params("cm_prefetch_kib=1048576,cm_l3_cycles=0,cm_call_cycles=0");
    for (const nat::UarchParams *u : kBoth) {
        SCOPED_TRACE("domain " + std::to_string(u->l3_domain_cores));
        const nat::native_plan_t q = nat::heuristic_plan(g128, *u, hp);
        ASSERT_EQ(q.nr, 32);
        ASSERT_EQ(q.mb, 6);
        ASSERT_EQ(q.col_groups, 0);
        ASSERT_EQ(q.int8.rows_nv2, 6);
        const nat::native_plan_cost_t c
                = nat::native_plan_cost(q, g128, *u, hp);
        const nat::native_plan_cost_t b = nat::native_plan_cost(
                q, problem(6, 4096, 4096, 32, true), *u, hp);
        ASSERT_GT(c.memory, 0.0);
        EXPECT_NEAR(c.memory / b.memory, 0.515625 / 2, 1e-12);
        // 4 tiles per worker, one call of 6 rows over 2 output vectors and 2
        // pipes: a step per K quad (a word of 8 K values over its 2 nibble
        // planes), K / 4 steps of max(6 x 2 / 2, cm_fma_lat) = 6 cycles, and
        // 6 cycles per group.
        EXPECT_DOUBLE_EQ(c.core, 4 * (6.0 * 4096 / 4 + 32 * 6));
        // 6 cycles more per group.
        const nat::native_plan_cost_t c32 = nat::native_plan_cost(
                q, int4_problem(6, 4096, 4096, 32, 32), *u, hp);
        EXPECT_DOUBLE_EQ(c32.core - c.core, 4 * (128 - 32) * 6.0);
        EXPECT_GT(nat::native_plan_cost(
                          q, int4_problem(6, 4096, 4096, 32, 128, 4), *u, hp)
                          .memory,
                c.memory);
        // A per-group s8 weight is not priced.
        nat::native_problem_t g8 = problem(6, 4096, 4096, 32, false);
        g8.int8_scheme = nat::native_int8_scheme_t::per_group;
        EXPECT_EQ(nat::native_plan_cost(q, g8, *u, hp).cycles, 0.0);
    }
}

// At the largest K an s4 weight takes, groups of 4 (536870910 of them) price
// their epilogue as many groups: 6 cycles more per group for each of the
// worker's 4 tiles of one 6-row call than groups of 8, whose count times
// the rows fits an int.
TEST(NativeCostModel, Int4GroupsOfTheLargestK) {
    const int K = nat::kMaxNativeInt4K;
    const nat::heuristic_params_t hp
            = params("cm_prefetch_kib=1048576,cm_l3_cycles=0,cm_call_cycles=0");
    for (const nat::UarchParams *u : kBoth) {
        SCOPED_TRACE("domain " + std::to_string(u->l3_domain_cores));
        const nat::native_plan_t q = nat::heuristic_plan(
                int4_problem(6, 4096, 4096, 32, 128), *u, hp);
        ASSERT_EQ(q.nr, 32);
        ASSERT_EQ(q.mb, 6);
        ASSERT_EQ(q.int8.rows_nv2, 6);
        const nat::native_plan_cost_t g4 = nat::native_plan_cost(
                q, int4_problem(6, 4096, K, 32, 4), *u, hp);
        const nat::native_plan_cost_t g8 = nat::native_plan_cost(
                q, int4_problem(6, 4096, K, 32, 8), *u, hp);
        ASSERT_GT(g8.core, 0.0);
        EXPECT_DOUBLE_EQ(g4.core - g8.core, 4 * (536870910.0 - 268435455) * 6);
        EXPECT_GT(g4.cycles, g8.cycles);
    }
}

// A single s4 row block of cm_int4_min_m rows or more whose slice does not
// divide its column tiles over the threads takes the M blocks the model
// rates fastest, on both hierarchies: at M 128 and 32 threads, N 6656 (208
// tiles, 6.5 a thread) two blocks of 64 rows (13 tiles a thread), N 3840
// (120 tiles) four blocks of 32 rows (15 a thread).  Slices that divide (N
// 4096 and 5120), fewer rows than cm_int4_min_m, pins and the switches
// keep the rules' plan; the row blocks keep the plan legal.
TEST(NativeCostModel, Int4RowBlocks) {
    const nat::heuristic_params_t built_in;
    const nat::heuristic_params_t off = params("cost_model=0");
    ASSERT_EQ(built_in.int4.cm_min_m, 48);
    if (!int8_kernels()) GTEST_SKIP() << "needs AVX512-VNNI";
    for (const nat::UarchParams *u : kBoth) {
        SCOPED_TRACE("domain " + std::to_string(u->l3_domain_cores));
        const struct {
            int N, K, mb;
        } taken[] = {{6656, 19968, 64}, {3840, 15360, 32}};
        for (const auto &t : taken) {
            const nat::native_problem_t p
                    = int4_problem(128, t.N, t.K, 32, 128);
            const nat::native_plan_t r = nat::heuristic_plan(p, *u, off);
            ASSERT_EQ(r.m_blocks, 1) << t.N;
            ASSERT_NE(r.n_tiles % r.threads, 0) << t.N;
            const nat::native_plan_t q = nat::heuristic_plan(p, *u, built_in);
            EXPECT_EQ(q.mb, t.mb) << t.N << " " << text(q);
            EXPECT_EQ(q.nr, r.nr) << t.N;
            EXPECT_EQ(q.threads, r.threads) << t.N;
            EXPECT_EQ(q.col_groups, 0) << t.N;
            EXPECT_EQ(nat::validate_native_plan(q, p), nullptr) << t.N;
            EXPECT_LT(nat::native_plan_cost(q, p, *u, built_in).cycles,
                    0.95 * nat::native_plan_cost(r, p, *u, built_in).cycles)
                    << t.N;
            for (const char *pin : {"mb=128", "col_groups=0", "schedule=slice",
                         "cm_int4_min_m=0", "cm_int4_min_m=129",
                         "cm_gain_pct=100"})
                EXPECT_TRUE(same(nat::heuristic_plan(p, *u, params(pin)),
                        nat::heuristic_plan(p, *u,
                                params(std::string(pin) + ",cost_model=0"))))
                        << t.N << " " << pin;
        }
        for (const int N : {4096, 5120}) {
            const nat::native_problem_t p
                    = int4_problem(128, N, 14336, 32, 128);
            EXPECT_TRUE(same(nat::heuristic_plan(p, *u, built_in),
                    nat::heuristic_plan(p, *u, off)))
                    << N;
        }
        const nat::native_problem_t below = int4_problem(
                built_in.int4.cm_min_m - 1, 6656, 19968, 32, 128);
        EXPECT_TRUE(same(nat::heuristic_plan(below, *u, built_in),
                nat::heuristic_plan(below, *u, off)));
        EXPECT_GT(nat::heuristic_plan(below, *u,
                          params("cm_int4_min_m=" + std::to_string(below.M)))
                          .m_blocks,
                1);
    }
}

// The s4 row blocks of a weight of one group over K are the ones the model
// rates at the INT4 group kernel's rows per call (the plan at int8_mr=6),
// on both hierarchies, and the plan keeps the 12 rows per call of the
// kernels of one group inside them: among them the slices that 12-row
// prices would block otherwise (M 55 of N 7680, K 5120 and of N 6656, K
// 4096; M 64-128 of N 4608, K 6656), and blocks every price takes.
TEST(NativeCostModel, Int4OneGroupRowBlocksAtTheGroupKernelRows) {
    const nat::heuristic_params_t built_in;
    const nat::heuristic_params_t six = params("int8_mr=6");
    if (!int8_kernels()) GTEST_SKIP() << "needs AVX512-VNNI";
    size_t blocked = 0;
    for (const nat::UarchParams *u : kBoth) {
        SCOPED_TRACE("domain " + std::to_string(u->l3_domain_cores));
        const struct {
            int N, K;
        } shapes[] = {{7680, 5120}, {6656, 4096}, {4608, 6656}, {3840, 15360},
                {6656, 19968}, {128256, 4096}};
        for (const auto &s : shapes)
            for (const int M : {48, 55, 64, 80, 96, 112, 128}) {
                const nat::native_problem_t p
                        = int4_problem(M, s.N, s.K, 32, s.K);
                const nat::native_plan_t q
                        = nat::heuristic_plan(p, *u, built_in);
                const nat::native_plan_t g = nat::heuristic_plan(p, *u, six);
                const std::string at = std::to_string(M) + " "
                        + std::to_string(s.N) + " " + std::to_string(s.K);
                EXPECT_EQ(q.int8.rows_nv2, 12) << at;
                EXPECT_EQ(g.int8.rows_nv2, 6) << at;
                EXPECT_EQ(q.mb, g.mb) << at << " " << text(q);
                EXPECT_EQ(q.m_blocks, g.m_blocks) << at;
                EXPECT_EQ(nat::validate_native_plan(q, p), nullptr) << at;
                blocked += q.m_blocks > 1;
            }
    }
    EXPECT_GT(blocked, 0u);
}

// Under the cost model one group over K takes the int8_l2_pct share of L2,
// on both hierarchies, whatever cm_pass_calls: one pass where the group's
// slab fits it (M 32 of N 4096, K 14336, which the rules' plan splits into
// passes of the int4_l1_pct share of L1; an lm_head of N 128256, K 4096 at
// M 128; M 16), passes of that share for K 32768, whose slab exceeds it.
// Groups of 128 keep the L1 share.
TEST(NativeCostModel, Int4OneGroupTakesTheL2Share) {
    const nat::heuristic_params_t built_in;
    if (!int8_kernels()) GTEST_SKIP() << "needs AVX512-VNNI";
    const auto passes = [](const nat::native_plan_t &q, int K) {
        const int quads = K / 4;
        return quads
                / nat::native_int4_pass_quads(
                        q, quads, 32, std::min(q.mb, 32), q.int8.rows_nv2);
    };
    for (const nat::UarchParams *u : kBoth) {
        SCOPED_TRACE("domain " + std::to_string(u->l3_domain_cores));
        const int64_t l2 = static_cast<int64_t>(u->l2_bytes)
                * built_in.int8.l2_pct / 100;
        const nat::native_problem_t dn
                = int4_problem(32, 4096, 14336, 32, 14336);
        const nat::native_plan_t r
                = nat::heuristic_plan(dn, *u, params("cost_model=0"));
        ASSERT_LT(r.int8.pass_budget, l2);
        EXPECT_GT(passes(r, 14336), 1);
        for (const char *input : {"", "cm_pass_calls=1", "cm_pass_calls=3"}) {
            SCOPED_TRACE(input);
            const nat::native_plan_t q = nat::heuristic_plan(
                    dn, *u, *input ? params(input) : built_in);
            EXPECT_EQ(q.int8.pass_budget, l2) << text(q);
            EXPECT_EQ(passes(q, 14336), 1);
        }
        const nat::native_problem_t lm
                = int4_problem(128, 128256, 4096, 32, 4096);
        const nat::native_plan_t l = nat::heuristic_plan(lm, *u, built_in);
        EXPECT_EQ(l.int8.pass_budget, l2) << text(l);
        EXPECT_EQ(passes(l, 4096), 1);
        const nat::native_problem_t dn16
                = int4_problem(16, 4096, 14336, 32, 14336);
        EXPECT_EQ(nat::heuristic_plan(dn16, *u, built_in).int8.pass_budget, l2);
        const nat::native_problem_t wide
                = int4_problem(32, 5120, 32768, 32, 32768);
        const nat::native_plan_t w = nat::heuristic_plan(wide, *u, built_in);
        EXPECT_EQ(w.int8.pass_budget, l2) << text(w);
        EXPECT_GT(passes(w, 32768), 1);
        EXPECT_LT(nat::heuristic_plan(int4_problem(128, 128256, 4096, 32, 128),
                          *u, built_in)
                          .int8.pass_budget,
                l2);
    }
}

} // namespace
