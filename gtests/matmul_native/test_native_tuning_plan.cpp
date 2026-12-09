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

// The built-in plan of the native BRGEMM: heuristic_params_t's defaults are
// the built-in constants, a planner without sources returns
// heuristic_plan(heuristic_params_t{}) over dense linear shapes plus small N,
// M from 1 to 8192, 1 to 256 threads and both dtypes, and that plan and the
// plan with every rule switched off pass validate_native_plan on the detected
// and on synthetic L2 / L3 / L3-domain sizes.  The INT8 tile's call widths,
// rows per call and K passes follow their definitions.  The L3 domain of the
// plan is the topology's physical cores per L3, else family_l3_cores; it must
// decide the row-group schedule and keep the plan legal for every domain and
// team size.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <ostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <omp.h>
#if defined(__linux__)
#include <sched.h>
#endif

#include <gtest/gtest.h>

#include "lowoha_operators/common/omp_thread_control.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_tile_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/int8/native_int8_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_machine.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_passes.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_file.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"
#include "matmul_native/native_brgemm_test_utils.hpp"
#include "matmul_native/native_tuning_plan_test_utils.hpp"

namespace {

using namespace native_brgemm_test::tuning_plan;

// The plans with every rule switch off, field by field, on 48 KiB of L1,
// 1 MiB of L2 and 32 MiB of L3 per 8 cores at 32 threads: the narrowing to
// 16 columns of a decode slice, the row split of one block, the BF16 L2 K
// pass, the INT8 pass budget and the L3 row-group test.
TEST(NativeTuningPlan, RulesOffWorkedExamples) {
    nat::UarchParams u = native_brgemm_test::native_example_uarch();
    u.l1d_bytes = 48 << 10;
    u.l2_bytes = 1 << 20;
    u.l3_domain_bytes = 32 << 20;
    u.family_l3_cores = 1;
    u.l3_domain_cores = 8;
    const nat::heuristic_params_t none = rules_off();
    const auto plan = [&](int M, int N, int K, bool bf16) {
        return nat::heuristic_plan(
                make_problem(M, N, K, nat::kNativeLayoutPackNr, 32, bf16, 0), u,
                none);
    };
    const struct {
        int M, N, K;
        bool bf16;
        int nr, mb, kc, threads, col_groups;
    } examples[] = {
            // A decode slice of 8 tiles narrows to 16 columns.
            {1, 256, 4096, true, 16, 1, 4096, 16, 0},
            // One block of 192 rows splits into two for 32 threads.
            {192, 256, 4096, true, 16, 96, 4096, 32, 0},
            // A 32-column B slab over K = 14336 passes half of L2.
            {1024, 4096, 14336, true, 32, 192, 8192, 32, 0},
            // The source and a domain's B slabs over 32 MiB, 24 column tiles
            // for 32 threads: row groups of the 8 threads of a domain.
            {4096, 768, 4096, true, 32, 192, 4096, 32, 8},
            // INT8: no K pass of its own; the INT8 source fits the share.
            {1024, 4096, 14336, false, 32, 192, 14336, 32, 0},
    };
    for (const auto &e : examples) {
        const nat::native_plan_t q = plan(e.M, e.N, e.K, e.bf16);
        SCOPED_TRACE(std::string(e.bf16 ? "bf16" : "int8")
                + " M=" + std::to_string(e.M) + " N=" + std::to_string(e.N)
                + " K=" + std::to_string(e.K));
        EXPECT_EQ(q.nr, e.nr);
        EXPECT_EQ(q.mb, e.mb);
        EXPECT_EQ(q.kc, e.kc);
        EXPECT_EQ(q.threads, e.threads);
        EXPECT_EQ(q.col_groups, e.col_groups);
        EXPECT_EQ(q.unit_tiles, 0);
    }
    // INT8 passes come from the tile's budget, half of L2: a tile of 192
    // rows at 32 columns and 12 rows per call takes two passes of K = 14336.
    const nat::native_plan_t i = plan(1024, 4096, 14336, false);
    EXPECT_EQ(i.int8.pass_quads, 0);
    EXPECT_EQ(i.int8.pass_budget, 1 << 19);
    EXPECT_EQ(nat::native_int8_pass_quads(i, 3584, 32, 192, 12), 1792);
}

// nb sizes the unit of the blocks schedule in columns: nb / nr column
// tiles, at least one, so a unit of 256 columns keeps its width at tiles of
// 16, 32 and 64 columns.  It replaces unit_tiles under the same bounds (at
// most n_tiles; under BF16 K passes the tiles whose accumulators fit the
// bf16_l2_pct share of L2) and takes no call to the blocks schedule; where
// the blocks rule takes one, the unit is nb wide.  1 MiB of L2 and 32 MiB
// of L3 per 8 cores, at 32 threads.
TEST(NativeTuningPlan, NbSizesTheBlocksUnit) {
    nat::UarchParams u = native_brgemm_test::native_example_uarch();
    u.l1d_bytes = 48 << 10;
    u.l2_bytes = 1 << 20;
    u.l3_domain_bytes = 32 << 20;
    u.family_l3_cores = 1;
    u.l3_domain_cores = 8;
    const nat::UarchParams &host = nat::detect_uarch();
    for (const bool bf16 : {true, false}) {
        SCOPED_TRACE(bf16 ? "bf16" : "int8");
        const nat::native_problem_t p = make_problem(
                1024, 4096, 4096, nat::kNativeLayoutPackNr, 32, bf16, 0);
        const bool isa = bf16 ? host.avx512bf16 : host.avx512vnni;
        nat::heuristic_params_t hp = rules_off();
        hp.schedule = nat::native_schedule_t::blocks;
        hp.kc = p.K;
        for (const int nr : {16, 32, 64}) {
            if (!bf16 && nr == 64) continue;
            hp.nr = nr;
            for (const int nb : {16, 48, 256, 1 << 20}) {
                SCOPED_TRACE("nr " + std::to_string(nr) + " nb "
                        + std::to_string(nb));
                hp.nb = nb;
                hp.unit_tiles = 0;
                const nat::native_plan_t q = nat::heuristic_plan(p, u, hp);
                EXPECT_EQ(q.unit_tiles,
                        std::min(std::max(1, nb / nr), q.n_tiles));
                if (isa) {
                    EXPECT_EQ(nat::validate_native_plan(q, p), nullptr);
                }
                hp.unit_tiles = 3;
                EXPECT_EQ(plan_diff(nat::heuristic_plan(p, u, hp), q), nullptr);
            }
            hp.nb = 256;
            hp.unit_tiles = 0;
            EXPECT_EQ(nr * nat::heuristic_plan(p, u, hp).unit_tiles, 256) << nr;
        }
        // A unit of every column: under BF16 K passes of 1024, the tiles
        // whose accumulators fit half of L2.
        hp.nr = 32;
        hp.nb = p.N;
        hp.kc = bf16 ? 1024 : 0;
        const nat::native_plan_t k = nat::heuristic_plan(p, u, hp);
        const int64_t fit = static_cast<int64_t>(u.l2_bytes) / 2
                / (static_cast<int64_t>(k.mb) * k.nr * sizeof(float));
        EXPECT_EQ(k.unit_tiles,
                bf16 ? std::clamp<int64_t>(fit, 1, k.n_tiles) : k.n_tiles);
        if (bf16) { EXPECT_LT(k.unit_tiles, k.n_tiles); }
        const nat::heuristic_params_t none = rules_off();
        nat::heuristic_params_t wide = none;
        wide.nb = 256;
        EXPECT_EQ(plan_diff(nat::heuristic_plan(p, u, wide),
                          nat::heuristic_plan(p, u, none)),
                nullptr);
    }
    // A BF16 B slab over K = 14336 exceeds half of L2 and a domain's share
    // of the source fits its L3: the blocks rule takes the call.
    nat::heuristic_params_t rule = rules_off();
    rule.blocks = 1;
    const nat::native_problem_t r = make_problem(
            4096, 4096, 14336, nat::kNativeLayoutPackNr, 32, true, 0);
    ASSERT_EQ(nat::heuristic_plan(r, u, rule).unit_tiles, 1);
    rule.nb = 128;
    const nat::native_plan_t b = nat::heuristic_plan(r, u, rule);
    EXPECT_EQ(b.unit_tiles, 128 / b.nr);
}

TEST(NativeTuningPlan, DefaultParamsAreTheBuiltInConstants) {
    const nat::heuristic_params_t hp;
    EXPECT_EQ(hp.nr, 0);
    EXPECT_EQ(hp.mr, 0);
    EXPECT_EQ(hp.mb, 0);
    EXPECT_EQ(hp.nb, 0);
    EXPECT_EQ(hp.kc, 0);
    EXPECT_EQ(hp.col_groups, -1);
    EXPECT_EQ(hp.schedule, nat::native_schedule_t::automatic);
    EXPECT_EQ(hp.traversal, nat::native_traversal_t::m_inner);
    EXPECT_EQ(hp.threads_cap, 0);
    EXPECT_EQ(hp.min_tiles_per_thread, 1);
    EXPECT_EQ(hp.row_unit, 12);
    EXPECT_EQ(hp.tile_rows, 6);
    EXPECT_EQ(hp.tall_rows, 12);
    EXPECT_EQ(hp.block_rows, 192);
    EXPECT_EQ(hp.min_tile_cols, 16);
    EXPECT_TRUE(hp.row_split);
    EXPECT_EQ(hp.min_pass_k, 256);
    EXPECT_EQ(hp.bf16_l2_pct, 50);
    EXPECT_EQ(hp.kc_split, nat::native_kc_split_t::budget);
    EXPECT_EQ(hp.l3_pct, 100);
    EXPECT_EQ(hp.domain_threads, 0);
    EXPECT_EQ(hp.int8.mr, 12);
    EXPECT_EQ(hp.int8.cw_mask, nat::kNativeInt8CwAll);
    EXPECT_EQ(hp.int8.l2_pct, 50);
    EXPECT_EQ(hp.int8.kc, 0);
    EXPECT_EQ(hp.int4.l1_pct, -1);
    EXPECT_TRUE(hp.int8.direct_store);
    EXPECT_TRUE(hp.int8.bias_in_dequant);
    EXPECT_EQ(hp.copy_block, 64);
    EXPECT_EQ(hp.bf16_copy_par_min, 0);
    EXPECT_EQ(hp.int8.copy_par_min, 65536);
    // Every rule is on.
    EXPECT_EQ(hp.makespan, 1);
    EXPECT_EQ(hp.min_gain_pct, 5);
    EXPECT_EQ(hp.idle_pct, 10);
    EXPECT_EQ(hp.decode_m, 128);
    EXPECT_EQ(hp.l1_pass, 1);
    EXPECT_EQ(hp.l1_pct, -1);
    EXPECT_EQ(hp.l1_pass_max_mb, 64);
    EXPECT_EQ(hp.traffic_groups, 1);
    EXPECT_EQ(hp.bf16_alias, 1);
    EXPECT_EQ(hp.bf16.narrow_n, 1);
    EXPECT_EQ(hp.blocks, 1);
    EXPECT_EQ(hp.cost_model, 1);
    // The cost model's inputs.
    EXPECT_EQ(hp.cm_gain_pct, 5);
    EXPECT_EQ(hp.cm_short_rows, 8);
    EXPECT_EQ(hp.cm_fma_pipes, 0);
    EXPECT_EQ(hp.cm_fma_lat, 6);
    EXPECT_EQ(hp.cm_call_cycles, 800);
    EXPECT_EQ(hp.cm_tall_pct, -1);
    EXPECT_EQ(hp.cm_l2_bytes, 16);
    EXPECT_EQ(hp.cm_l3_cycles, 10);
    EXPECT_EQ(hp.cm_mem_cycles, 0);
    EXPECT_EQ(hp.cm_prefetch_kib, 4);
    EXPECT_EQ(hp.cm_overlap_pct, 20);
    EXPECT_EQ(hp.cm_reuse_pct, 50);
    EXPECT_EQ(hp.cm_stream_cycles, -1);
    EXPECT_EQ(hp.cm_sync_tiles, 5);
    EXPECT_EQ(hp.cm_group_slab_pct, 75);
    EXPECT_EQ(hp.cm_group_l3_pct, 75);
    EXPECT_EQ(hp.cm_group_skew_pct, 110);
    EXPECT_EQ(hp.cm_group_rows_pct, 115);
    EXPECT_EQ(hp.cm_drift_kib, 4096);
    EXPECT_EQ(hp.cm_pass_kib, 128);
    EXPECT_EQ(hp.cm_pass_calls, 4);
    EXPECT_EQ(hp.cm_block_kib, 16384);
    EXPECT_EQ(hp.cm_block_k, 2048);
    EXPECT_EQ(hp.int8.cm_l1_pct, 0);
    EXPECT_EQ(hp.int4.cm_min_m, 48);
}

TEST(NativeTuningPlan, PlannerWithoutSettingsIsTheBuiltInPlan) {
    for (const char *name : {"ZENDNNL_MATMUL_NATIVE_CONFIG",
                 "ZENDNNL_MATMUL_NATIVE_TUNING_FILE"}) {
        const char *value = std::getenv(name);
        if (value != nullptr && *value != '\0')
            GTEST_SKIP() << name << " is set in this process";
    }
    const std::unique_ptr<nat::native_planner_t> unset
            = nat::make_native_planner(nullptr, nullptr);
    const std::unique_ptr<nat::native_planner_t> empty
            = nat::make_native_planner("", "");
    ASSERT_NE(unset, nullptr);
    ASSERT_NE(empty, nullptr);
    const nat::native_planner_t *planners[]
            = {&nat::native_planner(), unset.get(), empty.get()};
    const char *names[] = {"native_planner()", "make_native_planner(nullptr)",
            "make_native_planner(\"\")"};
    for (size_t i = 0; i < std::size(planners); ++i)
        EXPECT_FALSE(planners[i]->has_sources()) << names[i];

    const nat::UarchParams &uarch = nat::native_plan_uarch();
    const std::vector<shape_t> shapes = grid_shapes();
    const std::vector<int> ms = grid_ms();
    report_t report;
    for (size_t si = 0; si < shapes.size(); ++si)
        for (size_t mi = 0; mi < ms.size(); ++mi)
            for (size_t ti = 0; ti < std::size(kThreads); ++ti)
                for (bool bf16 : {true, false}) {
                    const nat::native_problem_t p
                            = make_problem(ms[mi], shapes[si].N, shapes[si].K,
                                    nat::kNativeLayoutPackNr, kThreads[ti],
                                    bf16, si * 5 + mi * 3 + ti);
                    const nat::native_plan_t want = nat::heuristic_plan(p,
                            nat::native_team_uarch(
                                    uarch, nat::native_hw(), p.threads),
                            nat::heuristic_params_t {});
                    for (size_t i = 0; i < std::size(planners); ++i) {
                        const char *field
                                = plan_diff(planners[i]->plan(p), want);
                        report.check(field == nullptr, [&] {
                            return describe(p) + ": " + names[i]
                                    + " differs in " + field;
                        });
                    }
                }
    report.finish();
}

struct uarch_case_t {
    std::string name;
    int l2_kib = 0; ///< 0: the micro-architecture the process plans with
    int l3_mib = 0;
    int family_l3_cores = 0;
    int l3_domain_cores = 0;
};

void PrintTo(const uarch_case_t &c, std::ostream *os) {
    *os << c.name;
}

std::vector<uarch_case_t> uarch_cases() {
    std::vector<uarch_case_t> v(1);
    v[0].name = "detected";
    // L3 domain unknown: family_l3_cores is the domain.
    for (int l2 : {512, 1024, 2048})
        for (int l3 : {16, 32, 96})
            for (int cores : {1, 8, 16}) {
                uarch_case_t c;
                c.name = "l2_" + std::to_string(l2) + "k_l3_"
                        + std::to_string(l3) + "m_fam" + std::to_string(cores);
                c.l2_kib = l2;
                c.l3_mib = l3;
                c.family_l3_cores = cores;
                v.push_back(c);
            }
    // L3 domain from the topology, over a family_l3_cores of 1.
    for (int l2 : {1024, 2048})
        for (int l3 : {32, 128, 256})
            for (int domain : {8, 32, 64}) {
                uarch_case_t c;
                c.name = "l2_" + std::to_string(l2) + "k_l3_"
                        + std::to_string(l3) + "m_dom" + std::to_string(domain);
                c.l2_kib = l2;
                c.l3_mib = l3;
                c.family_l3_cores = 1;
                c.l3_domain_cores = domain;
                v.push_back(c);
            }
    return v;
}

nat::UarchParams uarch_of(const uarch_case_t &c) {
    nat::UarchParams u = nat::native_plan_uarch();
    if (c.l2_kib == 0) return u;
    u.l2_bytes = c.l2_kib * 1024;
    u.l3_domain_bytes = c.l3_mib * 1024 * 1024;
    u.family_l3_cores = c.family_l3_cores;
    u.l3_domain_cores = c.l3_domain_cores;
    return u;
}

class NativeTuningPlanHierarchy
    : public ::testing::TestWithParam<uarch_case_t> {};

// The built-in plan and the plan with every rule switched off are legal on
// each hierarchy, and a planner without sources returns the built-in plan.
TEST_P(NativeTuningPlanHierarchy, PlansAreLegal) {
    const nat::UarchParams &host = nat::detect_uarch();
    const nat::UarchParams uarch = uarch_of(GetParam());
    const nat::native_planner_t planner(uarch, nullptr, nullptr, nullptr);
    EXPECT_FALSE(planner.has_sources());
    const nat::heuristic_params_t none = rules_off();
    const std::vector<shape_t> shapes = grid_shapes();
    const std::vector<int> ms = grid_ms();
    report_t report;
    for (size_t si = 0; si < shapes.size(); ++si)
        for (size_t mi = 0; mi < ms.size(); ++mi)
            for (size_t ti = 0; ti < std::size(kThreads); ++ti)
                for (bool bf16 : {true, false}) {
                    const nat::native_problem_t p
                            = make_problem(ms[mi], shapes[si].N, shapes[si].K,
                                    nat::kNativeLayoutPackNr, kThreads[ti],
                                    bf16, si * 5 + mi * 3 + ti);
                    const nat::native_plan_t q = nat::heuristic_plan(
                            p, uarch, nat::heuristic_params_t {});
                    // The kernel registry offers a dtype only on a CPU with
                    // its ISA.
                    if (p.bf16() ? host.avx512bf16 : host.avx512vnni) {
                        const nat::native_plan_t plans[]
                                = {q, nat::heuristic_plan(p, uarch, none)};
                        const char *const names[]
                                = {"the built-in plan", "every rule off"};
                        for (size_t i = 0; i < std::size(plans); ++i) {
                            const char *why
                                    = nat::validate_native_plan(plans[i], p);
                            report.check(why == nullptr, [&] {
                                return describe(p) + ": " + names[i]
                                        + ": validate_native_plan rejects it: "
                                        + why;
                            });
                        }
                    }
                    const char *field = plan_diff(planner.plan(p), q);
                    report.check(field == nullptr, [&] {
                        return describe(p)
                                + ": the planner without sources differs in "
                                + field;
                    });
                }
    report.finish();
}

INSTANTIATE_TEST_SUITE_P(NativeTuning, NativeTuningPlanHierarchy,
        ::testing::ValuesIn(uarch_cases()),
        [](const ::testing::TestParamInfo<uarch_case_t> &info) {
            return info.param.name;
        });

/// A machine with l3_threads logical CPUs on each L3 of l3_mib MiB, smt per
/// core (0: unknown), whose CPU family gives family_l3_cores.
nat::native_hw_t topology(
        int l3_threads, int smt, int l3_mib, int family_l3_cores) {
    nat::native_hw_t hw;
    hw.uarch = native_brgemm_test::native_example_uarch();
    hw.uarch.l2_bytes = 1 << 20;
    hw.uarch.l3_domain_bytes = l3_mib << 20;
    hw.uarch.family_l3_cores = family_l3_cores;
    hw.logical_cpus = 512;
    hw.smt = smt;
    hw.physical_cores = smt > 0 ? hw.logical_cpus / smt : 0;
    hw.l3_domain_threads = l3_threads;
    return hw;
}

TEST(NativeTuningPlanDomain, CoresPerL3FromTheTopology) {
    const struct {
        int l3_threads, smt, family_l3_cores, cores;
    } cases[] = {{64, 2, 8, 32}, {64, 2, 1, 32}, {32, 1, 8, 32}, {16, 2, 8, 8},
            {16, 2, 1, 8}, {16, 0, 8, 16}, {1, 2, 8, 1}, {0, 2, 8, 0},
            {0, 0, 1, 0}};
    for (const auto &c : cases) {
        SCOPED_TRACE("l3_threads " + std::to_string(c.l3_threads) + " smt "
                + std::to_string(c.smt) + " family_l3_cores "
                + std::to_string(c.family_l3_cores));
        const nat::native_hw_t hw
                = topology(c.l3_threads, c.smt, 128, c.family_l3_cores);
        const nat::UarchParams u = nat::native_plan_uarch(hw);
        EXPECT_EQ(u.l3_domain_cores, c.cores);
        EXPECT_EQ(u.physical_cores, c.smt > 0 ? 512 / c.smt : 0);
        EXPECT_EQ(u.family_l3_cores, c.family_l3_cores);
        EXPECT_EQ(u.l1d_bytes, hw.uarch.l1d_bytes);
        EXPECT_EQ(u.l2_bytes, hw.uarch.l2_bytes);
        EXPECT_EQ(u.l3_domain_bytes, hw.uarch.l3_domain_bytes);
        EXPECT_EQ(u.num_cores, hw.uarch.num_cores);
        EXPECT_EQ(u.fma_ports, hw.uarch.fma_ports);
        EXPECT_EQ(u.vec_width_bits, hw.uarch.vec_width_bits);
        EXPECT_EQ(u.avx512f, hw.uarch.avx512f);
        EXPECT_EQ(u.avx512bf16, hw.uarch.avx512bf16);
        EXPECT_EQ(u.avx512vnni, hw.uarch.avx512vnni);
    }
    // The process plans over the topology of the CPUs its default team runs
    // on; detect_uarch() has no domain.
    const nat::UarchParams &host = nat::detect_uarch();
    const nat::UarchParams &plan = nat::native_plan_uarch();
    const nat::native_hw_t &hw = nat::native_hw();
    const int team = zendnnl::lowoha::thread_guard::max_threads();
    EXPECT_EQ(host.l3_domain_cores, 0);
    EXPECT_EQ(host.physical_cores, 0);
    EXPECT_EQ(plan.l3_domain_cores,
            nat::native_team_uarch(nat::native_plan_uarch(hw), hw, team)
                    .l3_domain_cores);
    EXPECT_EQ(plan.physical_cores, nat::native_hw_team_cores(hw, team));
    EXPECT_EQ(plan.family_l3_cores, host.family_l3_cores);
    EXPECT_EQ(plan.l2_bytes, host.l2_bytes);
    EXPECT_EQ(plan.l3_domain_bytes, host.l3_domain_bytes);
}

/// A sysfs CPU directory of a synthetic machine in a temporary directory:
/// domains L3 domains of cores cores of smt threads each, the threads of
/// core k numbered k, k + C, k + 2C .. for C cores in all; CPU no_core has
/// no siblings list, CPU no_l3 no L3 list (-1: none missing).
class sysfs_t {
public:
    sysfs_t(int domains, int cores, int smt, int no_core = -1, int no_l3 = -1)
        : root_(::testing::TempDir() + "native_sysfs_"
                  + std::to_string(std::random_device {}())) {
        const int all = domains * cores;
        const auto list = [&](int first, int count) {
            std::string s;
            for (int t = 0; t < smt; ++t)
                s += (t > 0 ? "," : "") + std::to_string(first + t * all) + "-"
                        + std::to_string(first + t * all + count - 1);
            return s;
        };
        for (int cpu = 0; cpu < all * smt; ++cpu) {
            const int core = cpu % all;
            const std::string dir = root_ + "/cpu" + std::to_string(cpu);
            std::filesystem::create_directories(dir + "/topology");
            std::filesystem::create_directories(dir + "/cache/index0");
            std::filesystem::create_directories(dir + "/cache/index1");
            write(dir + "/cache/index0/level", "1");
            write(dir + "/cache/index1/level", "3");
            if (cpu != no_core)
                write(dir + "/topology/thread_siblings_list", list(core, 1));
            if (cpu != no_l3)
                write(dir + "/cache/index1/shared_cpu_list",
                        list(core / cores * cores, cores));
        }
    }
    ~sysfs_t() {
        std::error_code ignored;
        std::filesystem::remove_all(root_, ignored);
    }
    sysfs_t(const sysfs_t &) = delete;
    sysfs_t &operator=(const sysfs_t &) = delete;

    nat::native_cpuset_t topology(const std::vector<int> &cpus) const {
        return nat::native_cpuset_topology(cpus, root_);
    }

    std::vector<int> place_cores(
            const std::vector<std::vector<int>> &places) const {
        return nat::native_place_cores(places, root_);
    }

    std::vector<int> bound_cores(const std::vector<std::vector<int>> &places,
            nat::native_place_bind_t bind) const {
        return nat::native_team_place_cores(places, bind, root_);
    }

private:
    static void write(const std::string &path, const std::string &text) {
        std::ofstream(path) << text << "\n";
    }
    std::string root_;
};

/// The CPUs first .. first + count - 1 and, for smt 2 over C cores, their
/// siblings.
std::vector<int> cpus_of(int first, int count, int siblings_at = 0) {
    std::vector<int> v;
    for (int c = first; c < first + count; ++c)
        v.push_back(c);
    if (siblings_at > 0)
        for (int c = first; c < first + count; ++c)
            v.push_back(c + siblings_at);
    return v;
}

// The topology of the CPUs the process runs on, from the sysfs topology of
// those CPUs: their cores, the threads a core and the L3 of each, for a set
// of whole domains, one thread a core, a set that starts inside a domain
// and one core; a list that cannot be read leaves its counts unknown.
TEST(NativeTuningPlanDomain, CpusetTopologyFromSysfs) {
    // 4 domains of 3 cores, two threads a core: CPU c and c + 12 share a core.
    const sysfs_t sys(4, 3, 2);
    const struct {
        const char *what;
        std::vector<int> cpus;
        int count, cores, l3_threads, smt;
    } cases[] = {
            {"every CPU", cpus_of(0, 12, 12), 24, 12, 6, 2},
            {"one thread a core", cpus_of(0, 12), 12, 12, 6, 2},
            {"from inside a domain", cpus_of(2, 4, 12), 8, 4, 6, 2},
            {"one core, both threads", cpus_of(5, 1, 12), 2, 1, 6, 2},
            {"no CPU", {}, 0, 0, 0, 0},
    };
    for (const auto &c : cases) {
        SCOPED_TRACE(c.what);
        const nat::native_cpuset_t t = sys.topology(c.cpus);
        EXPECT_EQ(t.cpus, c.count);
        EXPECT_EQ(t.cores, c.cores);
        EXPECT_EQ(t.l3_threads, c.l3_threads);
        EXPECT_EQ(t.smt, c.smt);
    }
    const sysfs_t no_siblings(4, 3, 2, 7, -1), no_l3(4, 3, 2, -1, 7);
    const nat::native_cpuset_t a = no_siblings.topology(cpus_of(6, 3));
    EXPECT_EQ(a.cpus, 3);
    EXPECT_EQ(a.cores, 0);
    EXPECT_EQ(a.smt, 0);
    EXPECT_EQ(a.l3_threads, 6);
    const nat::native_cpuset_t b = no_l3.topology(cpus_of(7, 2));
    EXPECT_EQ(b.cores, 2);
    EXPECT_EQ(b.l3_threads, 0);
    // Places in order: a place a core, or a place of one CPU of each core,
    // one each; a place a thread, the two threads of a core next to each
    // other, share cores and give none.
    std::vector<std::vector<int>> threads, cores, firsts;
    for (int c = 0; c < 12; ++c) {
        threads.push_back({c});
        threads.push_back({c + 12});
        cores.push_back({c, c + 12});
        firsts.push_back({c});
    }
    const std::vector<int> by_core = sys.place_cores(cores);
    ASSERT_EQ(by_core.size(), 12u);
    for (int n = 1; n <= 12; ++n)
        EXPECT_EQ(by_core[n - 1], n) << n << " places";
    EXPECT_EQ(sys.place_cores(firsts), by_core);
    EXPECT_TRUE(sys.place_cores(threads).empty());
    EXPECT_TRUE(no_siblings.place_cores({{6}, {7}}).empty());
    // The process's own set, where Linux gives one.
    const nat::native_hw_t &hw = nat::native_hw();
    if (hw.cpuset_cpus > 0) {
        EXPECT_LE(hw.cpuset_cpus, hw.logical_cpus);
        if (hw.cpuset_cores > 0) {
            EXPECT_LE(hw.cpuset_cores, hw.cpuset_cpus);
            EXPECT_GE(hw.cpuset_smt, 1);
        }
    }
}

// The plan's model of the CPUs the process runs on: their cores, the L3
// domain of their L3, or where nothing describes the L3 one domain of those
// cores; the machine's domain stays the tuning file's l3_cores.  Counts of
// the set that were not read leave the machine's.
TEST(NativeTuningPlanDomain, PlanModelOfTheProcessCpus) {
    nat::native_hw_t hw = topology(16, 2, 128, 8);
    hw.cpuset_cpus = 48;
    hw.cpuset_cores = 24;
    hw.cpuset_l3_threads = 12;
    hw.cpuset_smt = 2;
    nat::UarchParams u = nat::native_plan_uarch(hw);
    EXPECT_EQ(u.physical_cores, 24);
    EXPECT_EQ(u.l3_domain_cores, 6);
    EXPECT_EQ(nat::native_hw_domain_cores(hw), 8);
    EXPECT_FALSE(nat::native_plan_domain_assumed(hw));
    // No L3 described: one domain of the set's cores; the tuning file keeps
    // the family's.
    hw.cpuset_l3_threads = 0;
    hw.l3_domain_threads = 0;
    u = nat::native_plan_uarch(hw);
    EXPECT_EQ(u.l3_domain_cores, 24);
    EXPECT_EQ(u.physical_cores, 24);
    EXPECT_TRUE(nat::native_plan_domain_assumed(hw));
    EXPECT_EQ(nat::native_hw_domain_cores(hw), 8);
    // A set whose topology was not read: the machine's counts.
    hw = topology(16, 2, 128, 8);
    hw.cpuset_cpus = 48;
    u = nat::native_plan_uarch(hw);
    EXPECT_EQ(u.physical_cores, 256);
    EXPECT_EQ(u.l3_domain_cores, 8);
    EXPECT_FALSE(nat::native_plan_domain_assumed(hw));
    // No set read and nothing describing the L3: the family's domain.
    hw = topology(0, 2, 128, 8);
    u = nat::native_plan_uarch(hw);
    EXPECT_EQ(u.l3_domain_cores, 0);
    EXPECT_EQ(u.physical_cores, 256);
    EXPECT_FALSE(nat::native_plan_domain_assumed(hw));
}

// A team plans on the topology of the CPUs it runs on where the process's
// CPU set holds it, else on the machine's.  With the set read from a thread
// bound to one CPU, a team of 32 threads plans as the model of the machine
// gives, through the planner too, and a team of one thread on that CPU's
// core.  Bound to places in order, a team runs on the cores of its first
// places, all of them on more threads than places: over 12 places of one
// core each, its two threads, 6 threads run on 6 cores, and 24 threads on
// the 12 cores of 6-core domains, two a core, and take their domain's 12
// threads.
TEST(NativeTuningPlanDomain, TeamsPlanOnTheCpusTheyRunOn) {
    nat::native_hw_t hw = topology(16, 2, 128, 8);
    const nat::UarchParams machine = nat::native_plan_uarch(hw);
    ASSERT_EQ(machine.physical_cores, 256);
    ASSERT_EQ(machine.l3_domain_cores, 8);
    hw.cpuset_cpus = 1;
    hw.cpuset_cores = 1;
    hw.cpuset_l3_threads = 16;
    hw.cpuset_smt = 2;
    const nat::UarchParams base = nat::native_plan_uarch(hw);
    EXPECT_EQ(base.physical_cores, 1);
    const nat::UarchParams at32 = nat::native_team_uarch(base, hw, 32);
    EXPECT_EQ(at32.physical_cores, machine.physical_cores);
    EXPECT_EQ(at32.l3_domain_cores, machine.l3_domain_cores);
    const nat::UarchParams at1 = nat::native_team_uarch(base, hw, 1);
    EXPECT_EQ(at1.physical_cores, 1);
    EXPECT_EQ(at1.l3_domain_cores, 8);
    const nat::native_planner_t planner(
            base, nullptr, nullptr, nullptr, nat::native_accel_terms_t {}, &hw);
    const std::vector<shape_t> shapes = grid_shapes();
    const std::vector<int> ms = grid_ms();
    report_t report;
    for (size_t si = 0; si < shapes.size(); ++si)
        for (size_t mi = 0; mi < ms.size(); ++mi)
            for (bool bf16 : {true, false}) {
                const nat::native_problem_t p = make_problem(ms[mi],
                        shapes[si].N, shapes[si].K, nat::kNativeLayoutPackNr,
                        32, bf16, si * 5 + mi * 3);
                const nat::native_plan_t want = nat::heuristic_plan(
                        p, machine, nat::heuristic_params_t {});
                const char *field = plan_diff(planner.plan(p), want);
                report.check(field == nullptr, [&] {
                    return describe(p) + ": the planner differs in " + field;
                });
                field = plan_diff(nat::heuristic_plan(
                                          p, at32, nat::heuristic_params_t {}),
                        want);
                report.check(field == nullptr,
                        [&] { return describe(p) + ": differs in " + field; });
            }
    report.finish();

    hw = topology(12, 2, 32, 8);
    hw.cpuset_cpus = 24;
    hw.cpuset_cores = 12;
    hw.cpuset_l3_threads = 12;
    hw.cpuset_smt = 2;
    for (int n = 1; n <= 12; ++n)
        hw.place_cores.push_back(n);
    EXPECT_EQ(nat::native_hw_team_cores(hw, 6), 6);
    EXPECT_EQ(nat::native_hw_team_cores(hw, 24), 12);
    EXPECT_EQ(nat::native_hw_team_cores(hw, 25), 256);
    const nat::UarchParams at24
            = nat::native_team_uarch(nat::native_plan_uarch(hw), hw, 24);
    EXPECT_EQ(at24.physical_cores, 12);
    EXPECT_EQ(at24.l3_domain_cores, 6);
    EXPECT_EQ(nat::native_team_domain_threads(24, at24), 12);
    const nat::native_plan_t q = nat::heuristic_plan(
            make_problem(
                    4096, 4096, 4096, nat::kNativeLayoutPackNr, 24, true, 0),
            at24, nat::heuristic_params_t {});
    EXPECT_EQ(q.col_groups, 12);
}

// The places a team takes, in the order the runtime binds its threads: those
// of its primary thread's partition from that thread's place on, wrapping
// round.  The cores a team takes of them: bound in order, those of its first
// places; bound to the place of its primary thread, that one place's for any
// team, whose threads share its cores; bound otherwise (no binding, spread),
// none, and the team takes the cores of the set.  A team started from place
// 1 of places of one core takes 2 cores with 2 threads and 4 with 4.  Eight
// threads bound to a primary place of one core run on that core and take a
// domain of its threads a core; a team of more threads than the set's CPUs
// plans on the machine's view.  Only regular places give a table: no two
// share a CPU or a physical core and each holds the same number of cores.
// Places that share a CPU (a CPU listed twice; a place of 16 cores, then
// places of one of its CPUs each), places that share a core (places of one
// CPU, the two of a core in two of them; places of 2 cores, the two CPUs
// of each of their cores in two of them) and places of 1, 1 and 16 cores
// give none under either binding, and the team takes the cores of the set;
// nine places of 2 cores, and places of 2 cores of both CPUs of each, give
// the cores of the first places, all of them on more threads than places.
TEST(NativeTuningPlanDomain, PlaceCoresOfTheBinding) {
    // 4 domains of 3 cores, two threads a core: CPU c and c + 12 share a core.
    const sysfs_t sys(4, 3, 2);
    std::vector<std::vector<int>> threads, cores, domains;
    for (int c = 0; c < 12; ++c) {
        threads.push_back({c});
        threads.push_back({c + 12});
        cores.push_back({c, c + 12});
    }
    for (int d = 0; d < 4; ++d)
        domains.push_back(cpus_of(3 * d, 3, 12));
    using bind_t = nat::native_place_bind_t;
    const std::vector<std::vector<int>> six(cores.begin(), cores.begin() + 6);
    const auto order = [&six](const std::vector<int> &partition, int at) {
        std::vector<int> firsts;
        for (const std::vector<int> &place :
                nat::native_team_places(six, partition, at))
            firsts.push_back(place.front());
        return firsts;
    };
    EXPECT_EQ(order({}, 1), (std::vector<int> {1, 2, 3, 4, 5, 0}));
    EXPECT_EQ(order({}, -1), (std::vector<int> {0, 1, 2, 3, 4, 5}));
    EXPECT_EQ(order({2, 3, 4}, 3), (std::vector<int> {3, 4, 2}));
    EXPECT_EQ(order({2, 3, 4}, 0), (std::vector<int> {2, 3, 4}));
    EXPECT_EQ(order({2, 9, 4}, 4), (std::vector<int> {4, 2}));
    const std::vector<int> from1 = sys.bound_cores(
            nat::native_team_places(cores, {}, 1), bind_t::in_order);
    ASSERT_EQ(from1.size(), 12u);
    EXPECT_EQ(from1[1], 2);
    EXPECT_EQ(from1[3], 4);
    EXPECT_EQ(sys.bound_cores(cores, bind_t::in_order), sys.place_cores(cores));
    EXPECT_EQ(sys.bound_cores(
                      nat::native_team_places(cores, {}, 5), bind_t::primary),
            std::vector<int> {1});
    for (const int at : {2, -1, 4})
        EXPECT_EQ(sys.bound_cores(nat::native_team_places(domains, {}, at),
                          bind_t::primary),
                std::vector<int> {3})
                << at;
    EXPECT_TRUE(sys.bound_cores(cores, bind_t::none).empty());
    EXPECT_TRUE(sys.bound_cores({}, bind_t::primary).empty());
    const sysfs_t no_siblings(4, 3, 2, 7, -1);
    EXPECT_TRUE(no_siblings.bound_cores({{7}, {6}}, bind_t::primary).empty());
    EXPECT_TRUE(sys.place_cores({{4}, {4}}).empty());
    // 3 domains of 6 cores, two threads a core: CPU c and c + 18 share a core.
    const sysfs_t wide(3, 6, 2);
    std::vector<std::vector<int>> nested {cpus_of(0, 16)}, pairs;
    for (int c = 1; c < 8; ++c)
        nested.push_back({c});
    const std::vector<std::vector<int>> uneven {{0}, {1}, cpus_of(2, 16)},
            crossed {{0, 1}, {18, 19}, {2, 3}, {20, 21}},
            whole {{0, 1, 18, 19}, {2, 3, 20, 21}};
    for (int c = 0; c < 18; c += 2)
        pairs.push_back(cpus_of(c, 2));
    for (const bind_t bind : {bind_t::in_order, bind_t::primary}) {
        EXPECT_TRUE(wide.bound_cores(nested, bind).empty());
        EXPECT_TRUE(wide.bound_cores(uneven, bind).empty());
        EXPECT_TRUE(wide.bound_cores(crossed, bind).empty());
        EXPECT_TRUE(sys.bound_cores(threads, bind).empty());
    }
    EXPECT_EQ(wide.bound_cores(whole, bind_t::in_order),
            (std::vector<int> {2, 4}));
    const std::vector<int> by_pair = wide.bound_cores(pairs, bind_t::in_order);
    ASSERT_EQ(by_pair.size(), 9u);
    for (int n = 1; n <= 9; ++n)
        EXPECT_EQ(by_pair[n - 1], 2 * n) << n << " places";
    EXPECT_EQ(wide.bound_cores(pairs, bind_t::primary), std::vector<int> {2});

    nat::native_hw_t hw = topology(6, 2, 32, 8);
    hw.cpuset_cpus = 24;
    hw.cpuset_cores = 12;
    hw.cpuset_l3_threads = 6;
    hw.cpuset_smt = 2;
    hw.place_cores = sys.bound_cores(cores, bind_t::primary);
    for (const int team : {1, 2, 8, 24})
        EXPECT_EQ(nat::native_hw_team_cores(hw, team), 1) << team;
    EXPECT_EQ(nat::native_hw_team_cores(hw, 25), hw.physical_cores);
    const nat::UarchParams at8
            = nat::native_team_uarch(nat::native_plan_uarch(hw), hw, 8);
    EXPECT_EQ(at8.physical_cores, 1);
    EXPECT_EQ(at8.l3_domain_cores, 3);
    EXPECT_EQ(nat::native_team_domain_threads(8, at8), 24);
    // The set of the 18 CPUs of the uneven places, one a core: over those
    // places 6 threads take the set's 18 cores; over the places of 2 cores,
    // the 12 cores of their first 6 places, and 18 threads all 18.
    hw.cpuset_cpus = 18;
    hw.cpuset_cores = 18;
    hw.place_cores = wide.bound_cores(uneven, bind_t::in_order);
    EXPECT_EQ(nat::native_hw_team_cores(hw, 6), 18);
    hw.place_cores = by_pair;
    EXPECT_EQ(nat::native_hw_team_cores(hw, 6), 12);
    EXPECT_EQ(nat::native_hw_team_cores(hw, 18), 18);
}

// Without places the set is the affinity of the calling thread, which the
// threads it starts inherit: a thread bound to one CPU of the process's
// affinity reads that CPU, the first thread its own affinity.
TEST(NativeTuningPlanDomain, AffinityOfTheCallingThread) {
#if defined(__linux__)
    const std::vector<int> all = nat::native_affinity_cpus();
    if (all.size() < 2 || all.back() >= CPU_SETSIZE)
        GTEST_SKIP() << "needs two CPUs below " << CPU_SETSIZE;
    std::vector<int> bound;
    std::thread([&] {
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(all.back(), &one);
        if (sched_setaffinity(0, sizeof(one), &one) == 0)
            bound = nat::native_affinity_cpus();
    }).join();
    EXPECT_EQ(bound, std::vector<int> {all.back()});
    EXPECT_EQ(nat::native_affinity_cpus(), all);
#else
    GTEST_SKIP() << "the affinity is read on Linux";
#endif
}

// A team of more threads than the physical cores it runs on plans as a
// domain_threads pin of the cores of a domain times its threads a core,
// rounded up, its memory terms on the cores of a domain (shared_cores); a
// team that fits those cores keeps the plan of a machine whose cores bound
// no team, and a domain_threads pin stays.
TEST(NativeTuningPlanDomain, TeamOnSharedCoresTakesTheirDomain) {
    nat::UarchParams u = nat::native_plan_uarch(topology(12, 2, 24, 8));
    ASSERT_EQ(u.l3_domain_cores, 6);
    u.physical_cores = 24;
    nat::UarchParams unbound = u;
    unbound.physical_cores = 0;
    const struct {
        int threads, domain_threads;
    } teams[] = {{1, 0}, {23, 0}, {24, 0}, {25, 7}, {30, 8}, {37, 10}, {47, 12},
            {48, 12}, {61, 16}, {96, 24}, {127, 32}};
    for (const auto &t : teams)
        EXPECT_EQ(
                nat::native_team_domain_threads(t.threads, u), t.domain_threads)
                << t.threads << " threads";
    EXPECT_EQ(nat::native_team_domain_threads(48, unbound), 0);
    const nat::UarchParams &host = nat::detect_uarch();
    nat::heuristic_params_t pin8;
    pin8.domain_threads = 8;
    report_t report;
    const std::vector<shape_t> shapes = grid_shapes();
    const std::vector<int> ms = grid_ms();
    for (size_t si = 0; si < shapes.size(); ++si)
        for (size_t mi = 0; mi < ms.size(); ++mi)
            for (const auto &t : teams)
                for (bool bf16 : {true, false}) {
                    const nat::native_problem_t p
                            = make_problem(ms[mi], shapes[si].N, shapes[si].K,
                                    nat::kNativeLayoutPackNr, t.threads, bf16,
                                    si * 5 + mi * 3 + t.threads);
                    const nat::native_plan_t q = nat::heuristic_plan(
                            p, u, nat::heuristic_params_t {});
                    nat::heuristic_params_t pin;
                    pin.domain_threads = t.domain_threads;
                    pin.shared_cores = t.domain_threads > 0;
                    const nat::native_plan_t want = nat::heuristic_plan(
                            p, t.domain_threads > 0 ? u : unbound, pin);
                    const char *field = plan_diff(q, want);
                    report.check(field == nullptr, [&] {
                        return describe(p) + ": differs from its pin in "
                                + field;
                    });
                    const nat::native_plan_t pinned
                            = nat::heuristic_plan(p, u, pin8);
                    report.check(pinned.unit_tiles == 0
                                    || pinned.domain_threads == 8,
                            [&] { return describe(p) + ": pin dropped"; });
                    if (p.bf16() ? host.avx512bf16 : host.avx512vnni) {
                        const char *why = nat::validate_native_plan(q, p);
                        report.check(why == nullptr,
                                [&] { return describe(p) + ": " + why; });
                    }
                }
    report.finish();
}

// A domain_threads setting on a team of more threads than its cores keeps
// its domains, and the memory terms keep the cores of a domain: 64 threads
// on 32 cores of 8-core domains plan with domain_threads 16 as without it
// (the pin of the domain's 16 threads), not as the setting of a team whose
// cores are unknown, whose link would be its 16 threads; with
// domain_threads 8 the team keeps domains of 8 threads.
TEST(NativeTuningPlanDomain, DomainThreadsOnSharedCoresKeepTheLink) {
    nat::UarchParams u = nat::native_plan_uarch(topology(16, 2, 32, 8));
    ASSERT_EQ(u.l3_domain_cores, 8);
    u.physical_cores = 32;
    nat::UarchParams unbound = u;
    unbound.physical_cores = 0;
    ASSERT_EQ(nat::native_team_domain_threads(64, u), 16);
    nat::heuristic_params_t pin16, pin8;
    pin16.domain_threads = 16;
    pin8.domain_threads = 8;
    report_t report;
    int linked = 0;
    const std::vector<shape_t> shapes = grid_shapes();
    const std::vector<int> ms = grid_ms();
    for (size_t si = 0; si < shapes.size(); ++si)
        for (size_t mi = 0; mi < ms.size(); ++mi)
            for (bool bf16 : {true, false}) {
                const nat::native_problem_t p = make_problem(ms[mi],
                        shapes[si].N, shapes[si].K, nat::kNativeLayoutPackNr,
                        64, bf16, si * 5 + mi * 3);
                const nat::native_plan_t automatic
                        = nat::heuristic_plan(p, u, nat::heuristic_params_t {});
                const char *field = plan_diff(
                        nat::heuristic_plan(p, u, pin16), automatic);
                report.check(field == nullptr, [&] {
                    return describe(p) + ": domain_threads 16 differs in "
                            + field;
                });
                if (plan_diff(nat::heuristic_plan(p, unbound, pin16), automatic)
                        != nullptr)
                    ++linked;
                const nat::native_plan_t eight
                        = nat::heuristic_plan(p, u, pin8);
                report.check(eight.unit_tiles == 0 || eight.domain_threads == 8,
                        [&] { return describe(p) + ": pin dropped"; });
            }
    report.finish();
    EXPECT_GT(linked, 0);
}

// The L2 caches a plan counts are those of the cores its workers run on,
// the first threads of the team: 8 workers of 48 threads on 24 cores use 4,
// as the team's domains of 12 threads take two threads a core, and of a
// team of 24 or 8 threads on those cores 8.  Under threads_cap 8 a team of
// 48 threads keeps its domains, and an INT8 weight of 6 MiB, which fits 8
// L2 caches of 1 MiB but not 4, takes the L1 pass of a weight that does
// not fit them.  Where the planner has the cores of the team's places,
// those of the workers' places: a team of 16 on 12 places of one core, the
// first 4 of both its CPUs, binds two threads to each of those 4, so 8
// workers use 4 caches, not the team's proportion of 6, through the
// process's planner too; of places of several cores, those up to the
// threads the team binds there.
TEST(NativeTuningPlanDomain, WorkersUseTheL2CachesOfTheirCores) {
    nat::UarchParams u = nat::native_plan_uarch(topology(12, 2, 32, 8));
    ASSERT_EQ(u.l3_domain_cores, 6);
    u.physical_cores = 24;
    u.l1d_bytes = 48 << 10;
    const nat::native_machine_t m = nat::native_machine(u);
    nat::native_plan_t q;
    const struct {
        int workers, team, caches;
    } counts[] = {{8, 48, 4}, {8, 24, 8}, {8, 8, 8}, {48, 48, 24}, {7, 36, 5},
            {1, 48, 1}};
    const nat::heuristic_params_t none {};
    for (const auto &c : counts) {
        q.threads = c.workers;
        EXPECT_EQ(nat::native_plan_l2_caches(q, m, c.team, none), c.caches)
                << c.workers << " of " << c.team;
    }
    q.threads = 8;
    EXPECT_EQ(nat::native_plan_l2_caches(q, nat::native_machine_t {}, 48, none),
            8);
    EXPECT_EQ(nat::native_team_domain_threads(48, u), 12);

    nat::heuristic_params_t cap, share, fit;
    cap.threads_cap = share.threads_cap = fit.threads_cap = 8;
    share.l1_pct = 100;
    fit.l1_pct = 75;
    const nat::native_problem_t p = make_problem(
            32, 1536, 4096, nat::kNativeLayoutPackNr, 48, false, 0);
    const nat::native_plan_t capped = nat::heuristic_plan(p, u, cap);
    ASSERT_EQ(capped.threads, 8);
    const nat::native_plan_t shared = nat::heuristic_plan(p, u, share);
    ASSERT_NE(shared.int8.pass_quads,
            nat::heuristic_plan(p, u, fit).int8.pass_quads);
    EXPECT_EQ(capped.int8.pass_quads, shared.int8.pass_quads);
    EXPECT_EQ(capped.domain_threads, shared.domain_threads);

    static const int table[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    nat::heuristic_params_t placed = cap;
    placed.place_cores = table;
    placed.places = static_cast<int>(std::size(table));
    nat::UarchParams u12 = u;
    u12.physical_cores = 12;
    const nat::native_machine_t m12 = nat::native_machine(u12);
    EXPECT_EQ(nat::native_plan_l2_caches(q, m12, 16, none), 6);
    EXPECT_EQ(nat::native_plan_l2_caches(q, m12, 16, placed), 4);
    // Of each place, its cores up to the threads the team binds there: 48
    // threads on two places of 16 cores hold 24 each, so 32 workers use 16
    // and 8 of their cores; 8 threads on one place of a core share it.
    static const int halves[] = {16, 32}, one[] = {1};
    EXPECT_EQ(nat::native_places_threads_cores(32, 48, halves, 2), 24);
    EXPECT_EQ(nat::native_places_threads_cores(48, 48, halves, 2), 32);
    EXPECT_EQ(nat::native_places_threads_cores(8, 8, one, 1), 1);
    EXPECT_EQ(nat::native_places_threads_cores(8, 16, table, 12), 4);
    const nat::native_problem_t p16 = make_problem(
            32, 1536, 4096, nat::kNativeLayoutPackNr, 16, false, 0);
    nat::heuristic_params_t placed_share = placed, placed_fit = placed;
    placed_share.l1_pct = 100;
    placed_fit.l1_pct = 75;
    const nat::native_plan_t on_places = nat::heuristic_plan(p16, u12, placed);
    ASSERT_EQ(on_places.threads, 8);
    EXPECT_EQ(on_places.int8.pass_quads,
            nat::heuristic_plan(p16, u12, placed_share).int8.pass_quads);
    EXPECT_EQ(nat::heuristic_plan(p16, u12, cap).int8.pass_quads,
            nat::heuristic_plan(p16, u12, placed_fit).int8.pass_quads);
    nat::native_hw_t hw = topology(12, 2, 32, 8);
    hw.uarch.l1d_bytes = u.l1d_bytes;
    hw.cpuset_cpus = 16;
    hw.cpuset_cores = 12;
    hw.cpuset_l3_threads = 12;
    hw.cpuset_smt = 2;
    hw.place_cores.assign(std::begin(table), std::end(table));
    const nat::native_planner_t planner(nat::native_plan_uarch(hw),
            nat::make_native_override_source("threads_cap=8"), nullptr, nullptr,
            nat::native_accel_terms_t {}, &hw);
    EXPECT_EQ(planner.plan(p16).int8.pass_quads, on_places.int8.pass_quads);
}

// The plans of prime teams above 33 and of teams of 65 to 255, of BF16 and
// INT8 weights on machines of 6-, 7-, 8-, 12- and 32-core L3 domains, one
// thread a core and two (teams over the 64 cores share them), keep to the
// team and give row groups at most the team and the column tiles, the
// plan validate_native_plan passes where the host has the kernels; a team
// on shared cores plans as the domain_threads pin of the domain's threads it
// occupies, its memory terms on the cores of a domain.
TEST(NativeTuningPlanDomain, PlansOfAnyTeamAndMachine) {
    const nat::UarchParams &host = nat::detect_uarch();
    const int teams[] = {37, 61, 127, 65, 96, 97, 128, 129, 160, 191, 200, 255};
    const shape_t shapes[] = {{4096, 4096}, {896, 4864}, {28672, 8192},
            {4128, 4096}, {32000, 4096}};
    report_t report;
    for (const int domain : {6, 7, 8, 12, 32})
        for (const int cores : {256, 64}) {
            nat::UarchParams u = nat::native_plan_uarch(
                    topology(domain, 1, 4 * domain, 8));
            u.physical_cores = cores;
            for (const auto &s : shapes)
                for (const int M : {16, 1024, 4096})
                    for (const int team : teams)
                        for (const bool bf16 : {true, false}) {
                            const nat::native_problem_t p = make_problem(M, s.N,
                                    s.K, nat::kNativeLayoutPackNr, team, bf16,
                                    0);
                            const nat::native_plan_t q = nat::heuristic_plan(
                                    p, u, nat::heuristic_params_t {});
                            const std::string where = describe(p) + " on "
                                    + std::to_string(domain) + "-core domains, "
                                    + std::to_string(cores) + " cores: ";
                            report.check(q.threads >= 1 && q.threads <= team
                                            && q.col_groups >= 0
                                            && q.col_groups <= std::min(
                                                       q.threads, q.n_tiles),
                                    [&] { return where + "team or groups"; });
                            if (team > cores) {
                                nat::heuristic_params_t pin;
                                pin.domain_threads
                                        = nat::native_team_domain_threads(
                                                team, u);
                                pin.shared_cores = true;
                                const char *field = plan_diff(
                                        q, nat::heuristic_plan(p, u, pin));
                                report.check(field == nullptr, [&] {
                                    return where + "differs from its pin in "
                                            + field;
                                });
                            }
                            if (p.bf16() ? host.avx512bf16 : host.avx512vnni) {
                                const char *why
                                        = nat::validate_native_plan(q, p);
                                report.check(why == nullptr,
                                        [&] { return where + why; });
                            }
                        }
        }
    report.finish();
}

TEST(NativeTuningPlanDomain, RowGroupsFollowTheDomain) {
    const nat::UarchParams wide
            = nat::native_plan_uarch(topology(64, 2, 128, 8));
    const nat::UarchParams wide_no_family
            = nat::native_plan_uarch(topology(64, 2, 128, 1));
    const nat::UarchParams narrow
            = nat::native_plan_uarch(topology(16, 2, 128, 8));
    const nat::UarchParams unknown
            = nat::native_plan_uarch(topology(0, 0, 128, 8));
    ASSERT_EQ(wide.l3_domain_cores, 32);
    ASSERT_EQ(wide_no_family.l3_domain_cores, 32);
    ASSERT_EQ(narrow.l3_domain_cores, 8);
    ASSERT_EQ(unknown.l3_domain_cores, 0);
    const nat::UarchParams &host = nat::detect_uarch();
    // The row-group rule of the plan with every rule switched off.
    const nat::heuristic_params_t none = rules_off();
    nat::heuristic_params_t pin8 = none, pin32 = none;
    pin8.domain_threads = 8;
    pin32.domain_threads = 32;
    const struct {
        const char *what;
        int M, N, K;
        bool bf16;
        int threads;
        int wide_groups, narrow_groups;
    } cases[] = {
            {"source and slabs over the L3 for both domains", 8192, 3072, 8192,
                    true, 128, 32, 8},
            {"over the L3 with the slabs of the wide domain only", 7680, 3072,
                    8192, true, 128, 32, 0},
            {"s8 over the L3 with the slabs of the wide domain only", 16000,
                    3072, 8192, false, 128, 32, 0},
            {"whole columns per thread", 8192, 4096, 8192, true, 128, 0, 0},
            {"team smaller than the wide domain", 8192, 3328, 8192, true, 24,
                    24, 8},
    };
    for (const auto &c : cases) {
        SCOPED_TRACE(c.what);
        const nat::native_problem_t p = make_problem(
                c.M, c.N, c.K, nat::kNativeLayoutPackNr, c.threads, c.bf16, 0);
        const nat::native_plan_t w = nat::heuristic_plan(p, wide, none);
        const nat::native_plan_t n = nat::heuristic_plan(p, narrow, none);
        EXPECT_EQ(w.col_groups, c.wide_groups) << describe(p);
        EXPECT_EQ(n.col_groups, c.narrow_groups) << describe(p);
        if (p.bf16() ? host.avx512bf16 : host.avx512vnni) {
            EXPECT_EQ(nat::validate_native_plan(w, p), nullptr) << describe(p);
            EXPECT_EQ(nat::validate_native_plan(n, p), nullptr) << describe(p);
        }
        // family_l3_cores counts only when the domain is unknown.
        const char *field
                = plan_diff(nat::heuristic_plan(p, wide_no_family, none), w);
        EXPECT_EQ(field, nullptr) << "family_l3_cores 1 under a known domain";
        field = plan_diff(nat::heuristic_plan(p, unknown, none), n);
        EXPECT_EQ(field, nullptr) << "unknown domain, family_l3_cores 8";
        // domain_threads replaces the detected domain.
        field = plan_diff(nat::heuristic_plan(p, wide, pin8), n);
        EXPECT_EQ(field, nullptr) << "domain_threads=8 on the wide domain";
        field = plan_diff(nat::heuristic_plan(p, narrow, pin32), w);
        EXPECT_EQ(field, nullptr) << "domain_threads=32 on the narrow domain";
        const nat::native_planner_t planner(wide, nullptr, nullptr, nullptr);
        field = plan_diff(planner.plan(p),
                nat::heuristic_plan(p, wide, nat::heuristic_params_t {}));
        EXPECT_EQ(field, nullptr) << "the planner over the wide domain";
        const nat::native_planner_t overridden(wide,
                nat::make_native_override_source(
                        std::string(native_brgemm_test::kNativeRulesOff)
                        + ",domain_threads=8"),
                nullptr, nullptr);
        const nat::native_plan_t o = overridden.plan(p);
        EXPECT_EQ(o.col_groups, c.narrow_groups) << "the override key";
        EXPECT_EQ(nat::native_plan_source_names(o), "override");
    }
}

TEST(NativeTuningPlanDomain, LegalForEveryDomainAndTeam) {
    const shape_t shapes[] = {{32, 64}, {96, 4097}, {1024, 1000}, {3072, 8192},
            {5120, 32768}, {14336, 4096}};
    const int ms[] = {1, 7, 12, 193, 1031, 4096, 8192};
    const nat::UarchParams &host = nat::detect_uarch();
    report_t report;
    for (int domain = 1; domain <= 64; ++domain) {
        const nat::UarchParams u = nat::native_plan_uarch(
                topology(2 * domain, 2, 4 * domain, 1));
        ASSERT_EQ(u.l3_domain_cores, domain);
        const nat::native_planner_t planner(u, nullptr, nullptr, nullptr);
        for (int threads = 1; threads <= 256; ++threads)
            for (size_t si = 0; si < std::size(shapes); ++si)
                for (size_t mi = 0; mi < std::size(ms); ++mi)
                    for (bool bf16 : {true, false}) {
                        const nat::native_problem_t p = make_problem(ms[mi],
                                shapes[si].N, shapes[si].K,
                                nat::kNativeLayoutPackNr, threads, bf16,
                                si * 5 + mi * 3 + threads);
                        const nat::native_plan_t q = nat::heuristic_plan(
                                p, u, nat::heuristic_params_t {});
                        const auto where = [&] {
                            return "domain " + std::to_string(domain) + " "
                                    + describe(p);
                        };
                        if (p.bf16() ? host.avx512bf16 : host.avx512vnni) {
                            const char *why = nat::validate_native_plan(q, p);
                            report.check(why == nullptr, [&] {
                                return where()
                                        + ": validate_native_plan rejects it: "
                                        + why;
                            });
                        }
                        report.check(q.col_groups >= 0
                                        && (q.col_groups == 0
                                                || std::min(domain, q.threads)
                                                                % q.col_groups
                                                        == 0),
                                [&] {
                            return where() + ": col_groups "
                                    + std::to_string(q.col_groups);
                        });
                        const char *field = plan_diff(planner.plan(p), q);
                        report.check(field == nullptr, [&] {
                            return where() + ": the planner differs in "
                                    + field;
                        });
                    }
    }
    report.finish();
}

} // namespace
