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

// The INT4 module's rules (native_int4_fields of families/int4): the plans
// of s4 weights and the batches of their groups in L1.

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/int8/native_int4_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_file.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_keys.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"
#include "matmul_native/native_brgemm_test_utils.hpp"
#include "matmul_native/native_tuning_rules_test_utils.hpp"

namespace {

using namespace native_brgemm_test::tuning_rules;

// An s4 weight is half a byte an element: up to decode_m the makespan
// weighs a source row as two weight columns, the traffic rule weighs the
// weight at half the bytes of an s8 weight, and the tile's group batches
// take the int4_l1_pct share of L1.  Next to an s8 weight of per-group
// scales its plans differ only in the fields those rules (and the cost
// model's row blocks) decide, and under each of the makespan and traffic
// rules somewhere; the rules' plans do not depend on the group size (the
// cost model's may, by the price of the groups), and the plans are legal
// over every shape, M and team where the registry offers the s4 kernels.
TEST(NativeTuningRules, Int4Weights) {
    const bool kernels = nat::detect_uarch().avx512vnni;
    const struct {
        std::string setting;
        unsigned fields;
    } rules[] = {{every_switch("1"), kGrid | kGroups | kScratch | kBudget},
            {only("makespan"), kGrid | kGroups | kScratch | kBudget},
            {only("traffic_groups"), kGroups | kBudget}};
    report_t report;
    size_t changed[std::size(rules)] = {};
    for (size_t r = 0; r < std::size(rules); ++r) {
        const nat::heuristic_params_t hp = params(rules[r].setting);
        for (const nat::UarchParams &u : {caches(32, 8), caches(128, 32)})
            for (const int threads : {8, 24, 32, 64})
                for (const shape_t &s : kShapes)
                    for (const int M : kMs) {
                        nat::native_problem_t s8 = problem(M, s.N, s.K,
                                nat::kNativeLayoutPackNr, threads, false);
                        s8.int8_scheme = nat::native_int8_scheme_t::per_group;
                        // At least two groups over K.
                        const int gs = std::min(128, s.K / 2);
                        const nat::native_problem_t s4
                                = int4_problem(M, s.N, s.K, threads, gs);
                        const nat::native_plan_t q
                                = nat::heuristic_plan(s4, u, hp);
                        // The tile region of an s4 call quantizes its
                        // source by the rule, that of a per-group s8 call
                        // never.
                        nat::native_plan_t g = nat::heuristic_plan(s8, u, hp);
                        g.int8.dq = q.int8.dq;
                        const unsigned diff = plan_fields(q, g);
                        changed[r] += diff != 0;
                        report.check((diff & ~rules[r].fields) == 0, [&] {
                            return rules[r].setting + " " + describe(s4)
                                    + " changes a field of another rule";
                        });
                        const nat::native_problem_t quarter
                                = int4_problem(M, s.N, s.K, threads, gs / 4);
                        nat::heuristic_params_t rules_only = hp;
                        rules_only.cost_model = 0;
                        const nat::native_plan_t r4
                                = nat::heuristic_plan(s4, u, rules_only);
                        report.check(same_plan(r4,
                                             nat::heuristic_plan(
                                                     quarter, u, rules_only)),
                                [&] {
                            return rules[r].setting + " " + describe(s4)
                                    + ": the plan depends on the group size";
                        });
                        const char *why = kernels
                                ? nat::validate_native_plan(q, s4)
                                : nullptr;
                        report.check(why == nullptr, [&] {
                            return rules[r].setting + " " + describe(s4)
                                    + ": illegal plan: " + why;
                        });
                        // One group over K: the rules' plan of several
                        // groups at the rows of the kernels of one group.
                        const nat::native_problem_t one
                                = int4_problem(M, s.N, s.K, threads, s.K);
                        nat::native_plan_t want = r4;
                        want.int8.rows_nv1 = std::min(rules_only.int8.mr,
                                nat::native_int4_one_group_ukernel_max_mr(1));
                        want.int8.rows_nv2 = std::min(rules_only.int8.mr,
                                nat::native_int4_one_group_ukernel_max_mr(2));
                        report.check(same_plan(nat::heuristic_plan(
                                                       one, u, rules_only),
                                             want),
                                [&] {
                            return rules[r].setting + " " + describe(one)
                                    + ": the plan of one group differs in "
                                      "more than its rows per call";
                        });
                        const char *why_one = kernels
                                ? nat::validate_native_plan(
                                          nat::heuristic_plan(one, u, hp), one)
                                : nullptr;
                        report.check(why_one == nullptr, [&] {
                            return rules[r].setting + " " + describe(one)
                                    + ": illegal plan: " + why_one;
                        });
                    }
    }
    report.finish();
    for (size_t r = 0; r < std::size(rules); ++r)
        EXPECT_GT(changed[r], 0u) << rules[r].setting << " changed no plan";
}

// The group batches of an s4 tile in a plan of at most decode_m rows take
// the int4_l1_pct share of L1 (its later row calls read each batch again):
// by default half of L1 where the weight fits the L2 of the plan's threads
// and the source rows of its row block fit one L2 (both hold here up to
// M 128), else 125 percent of it; above decode_m rows and at int4_l1_pct=0 the
// int8_l2_pct share of L2, as a per-group s8 tile does at any M; a slab of
// K 32768 then takes batches that fit that share.  A set int4_l1_pct holds
// whatever the weight.
TEST(NativeTuningRules, Int4GroupBatchesInL1) {
    const nat::heuristic_params_t built_in;
    ASSERT_EQ(built_in.int4.l1_pct, -1);
    ASSERT_EQ(built_in.decode_m, 128);
    // 32 threads hold 32 MiB of L2: a weight of 4096 x 4096 s4 (8 MiB) fits
    // it, one of 5120 x 32768 (80 MiB) does not, nor does 4096 x 4096 the
    // 4 MiB of 4 threads.
    const struct {
        int N, K, threads, pct;
    } cases[] = {
            {4096, 4096, 32, 50}, {5120, 32768, 32, 125}, {4096, 4096, 4, 125}};
    for (const nat::UarchParams &u : {caches(32, 8), caches(128, 32)})
        for (const auto &c : cases) {
            const int64_t l1 = static_cast<int64_t>(u.l1d_bytes) * c.pct / 100;
            const int64_t pinned = static_cast<int64_t>(u.l1d_bytes) * 75 / 100;
            const int64_t l2 = static_cast<int64_t>(u.l2_bytes) * 50 / 100;
            for (const int M : {1, 32, 128, 129, 1024}) {
                const std::string what = std::to_string(c.N) + "x"
                        + std::to_string(c.K) + " threads "
                        + std::to_string(c.threads) + " M " + std::to_string(M);
                const nat::native_problem_t s4
                        = int4_problem(M, c.N, c.K, c.threads, 128);
                nat::native_problem_t s8 = problem(M, c.N, c.K,
                        nat::kNativeLayoutPackNr, c.threads, false);
                s8.int8_scheme = nat::native_int8_scheme_t::per_group;
                const nat::native_plan_t q
                        = nat::heuristic_plan(s4, u, built_in);
                ASSERT_EQ(q.threads, c.threads) << what;
                EXPECT_EQ(q.int8.pass_budget, M <= 128 ? l1 : l2) << what;
                EXPECT_EQ(nat::heuristic_plan(s8, u, built_in).int8.pass_budget,
                        l2)
                        << what;
                EXPECT_EQ(nat::heuristic_plan(s4, u, params("int4_l1_pct=0"))
                                  .int8.pass_budget,
                        l2)
                        << what;
                EXPECT_EQ(nat::heuristic_plan(s4, u, params("int4_l1_pct=75"))
                                  .int8.pass_budget,
                        M <= 128 ? pinned : l2)
                        << what;
            }
        }
}

// The bounds of the built-in share.  4096 x 14336 s4 (28 MiB) fits the
// 32 MiB of L2 of 32 threads; its batches take half of L1 while the row
// block's M x 14336 bytes of source rows fit one 1 MiB L2 (M at most 73),
// 125 percent from M 74.  The L2 caches are those of the threads' cores:
// 64 threads of 32 physical cores (SMT siblings) hold 32 MiB, which
// 28672 x 4096 (56 MiB) exceeds; 32 threads of 16 cores hold 16 MiB, which
// 4096 x 4096 (8 MiB) fits and 4096 x 14336 does not; unknown cores count
// one L2 a thread.
TEST(NativeTuningRules, Int4GroupBatchesBoundedBySourceRowsAndCores) {
    const nat::heuristic_params_t built_in;
    const auto budget = [&](nat::UarchParams u, int cores, int M, int N, int K,
                                int threads) {
        u.physical_cores = cores;
        const nat::native_plan_t q = nat::heuristic_plan(
                int4_problem(M, N, K, threads, 128), u, built_in);
        EXPECT_EQ(q.threads, threads) << M << " " << N << "x" << K;
        EXPECT_EQ(q.mb, M) << M << " " << N << "x" << K;
        return q.int8.pass_budget;
    };
    for (const nat::UarchParams &u : {caches(32, 8), caches(128, 32)}) {
        const int64_t half = static_cast<int64_t>(u.l1d_bytes) * 50 / 100;
        const int64_t stream = static_cast<int64_t>(u.l1d_bytes) * 125 / 100;
        for (const int M : {7, 32, 64, 73})
            EXPECT_EQ(budget(u, 0, M, 4096, 14336, 32), half) << M;
        for (const int M : {74, 96, 128})
            EXPECT_EQ(budget(u, 0, M, 4096, 14336, 32), stream) << M;
        for (const int M : {7, 128}) {
            EXPECT_EQ(budget(u, 0, M, 4096, 4096, 32), half) << M;
            EXPECT_EQ(budget(u, 0, M, 28672, 4096, 64), half) << M;
            EXPECT_EQ(budget(u, 64, M, 28672, 4096, 64), half) << M;
            EXPECT_EQ(budget(u, 32, M, 28672, 4096, 64), stream) << M;
            EXPECT_EQ(budget(u, 16, M, 4096, 4096, 32), half) << M;
            EXPECT_EQ(budget(u, 16, M, 4096, 14336, 32), stream) << M;
            EXPECT_EQ(
                    budget(u, 32, M, 4096, 14336, 32), M <= 73 ? half : stream)
                    << M;
        }
    }
}

} // namespace
