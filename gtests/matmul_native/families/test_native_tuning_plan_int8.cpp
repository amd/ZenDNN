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

// The INT8 tile's helpers of the plan fields (int8_tile_plan.hpp of
// families/int8): the call widths, the rows per call and the K passes of
// a tile; and the rules of the per-channel tile's wide calls and u8 view of
// an s8 source.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_tile_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/native_uarch_flags.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/int8/native_int8_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_machine.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_file.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"
#include "matmul_native/native_brgemm_test_utils.hpp"
#include "matmul_native/native_tuning_plan_test_utils.hpp"

namespace {

using namespace native_brgemm_test::tuning_plan;

/// Whether a mask of the machine model's flags holds int8_wide_dot.
bool wide_dot(uint32_t flags) {
    return nat::native_has_flag(flags, nat::kNativeInt8WideDotFlag.id);
}

/// u with the flag int8_wide_dot set or cleared.
nat::UarchParams with_wide_dot(nat::UarchParams u, bool on) {
    const uint32_t bit = nat::native_flag_bit(nat::kNativeInt8WideDotFlag.id);
    u.flags = on ? u.flags | bit : u.flags & ~bit;
    return u;
}

/// Quads per K pass of an INT8 tile cw columns wide and rows tall, max_mr
/// rows per call, under budget bytes: all of K unless the tile takes more
/// than one row call and the B slab plus one call's A rows exceed the
/// budget; then the fewest equal passes that fit.
int pass_quads_by_definition(
        int k_quads, int cw, int rows, int max_mr, int64_t budget) {
    const int64_t quad_bytes = static_cast<int64_t>(4) * (cw + max_mr);
    if (rows <= max_mr || k_quads * quad_bytes <= budget) return k_quads;
    const int64_t per = std::max<int64_t>(1, budget / quad_bytes);
    const int64_t passes = (k_quads + per - 1) / per;
    return static_cast<int>((k_quads + passes - 1) / passes);
}

TEST(NativeTuningPlan, Int8TileHelpers) {
    report_t report;
    for (int l2_kib : {256, 512, 1000, 1024, 2048}) {
        nat::UarchParams uarch = native_brgemm_test::native_example_uarch();
        uarch.l2_bytes = l2_kib * 1024;
        // Without the L1 pass rule the plan sets no pass of its own.
        const nat::native_problem_t p = make_problem(
                64, 256, 4096, nat::kNativeLayoutPackNr, 1, false, 0);
        const nat::native_plan_t q = nat::heuristic_plan(p, uarch, rules_off());
        ASSERT_EQ(q.int8.pass_quads, 0);
        EXPECT_EQ(q.int8.pass_budget, uarch.l2_bytes / 2);
        // A call is 32 columns wide when the mask allows it and 32 columns
        // are left, else 16.
        for (const uint8_t mask : {nat::kNativeInt8CwAll, nat::kNativeInt8Cw16,
                     nat::kNativeInt8Cw32}) {
            nat::native_plan_t m = q;
            m.int8.cw_mask = mask;
            for (int left = 16; left <= 256; left += 16) {
                const int cw = nat::native_int8_col_width(m, left);
                const int want
                        = (mask & nat::kNativeInt8Cw32) != 0 && left >= 32 ? 32
                                                                           : 16;
                report.check(cw == want, [&] {
                    return "mask " + std::to_string(mask) + ", "
                            + std::to_string(left)
                            + " columns left: call width " + std::to_string(cw);
                });
            }
        }
        // The rows per call of a per-channel call: int8_mr, at most the
        // kernel's rows at each width; of a per-group call, at most the
        // group kernel's.
        nat::native_problem_t pg = p;
        pg.int8_scheme = kPerGroup;
        const nat::native_plan_t g
                = nat::heuristic_plan(pg, uarch, rules_off());
        for (int nv : {1, 2}) {
            const int rows = nat::native_int8_call_rows(q, nv);
            const int want = std::min(12, nat::native_int8_ukernel_max_mr(nv));
            report.check(rows == want, [&] {
                return "nv " + std::to_string(nv) + ": rows per call "
                        + std::to_string(rows);
            });
            const int group_rows = nat::native_int8_call_rows(g, nv);
            const int group_want
                    = std::min(12, nat::native_int8_group_ukernel_max_mr(nv));
            report.check(group_rows == group_want, [&] {
                return "nv " + std::to_string(nv) + ": per-group rows per call "
                        + std::to_string(group_rows);
            });
        }
        // K quads up to the int32-exact bound of the INT8 layout.
        for (int k_quads : {1, 2, 3, 63, 64, 255, 256, 1000, 1024, 1025, 1724,
                     1725, 2048, 4096, 8192, 16449})
            for (int cw : {16, 32})
                for (int max_mr : {6, 12})
                    for (int rows = 1; rows <= 192;
                            rows += rows < 26 ? 1 : 11) {
                        const int got = nat::native_int8_pass_quads(
                                q, k_quads, cw, rows, max_mr);
                        const int want = pass_quads_by_definition(
                                k_quads, cw, rows, max_mr, q.int8.pass_budget);
                        report.check(got == want, [&] {
                            std::ostringstream os;
                            os << "K pass quads, L2 " << l2_kib
                               << " KiB k_quads " << k_quads << " cw " << cw
                               << " rows " << rows << " max_mr " << max_mr
                               << ": " << got << ", by definition " << want;
                            return os.str();
                        });
                    }
        // A pinned pass is kept, at most all of K.
        nat::native_plan_t pinned = q;
        for (int pin : {1, 7, 256, 1024, 20000}) {
            pinned.int8.pass_quads = pin;
            for (int k_quads : {1, 255, 1024, 16449}) {
                const int got = nat::native_int8_pass_quads(
                        pinned, k_quads, 32, 192, 12);
                report.check(got == std::min(pin, k_quads), [&] {
                    return "pinned " + std::to_string(pin) + " of "
                            + std::to_string(k_quads)
                            + " quads: " + std::to_string(got);
                });
            }
        }
    }
    report.finish();
}

/// heuristic_params_t{} with the settings of text.
nat::heuristic_params_t params_with(const char *text) {
    nat::native_config_t cfg;
    std::string why;
    EXPECT_TRUE(nat::parse_native_config(text, cfg, why))
            << text << ": " << why;
    return nat::apply_native_config(nat::heuristic_params_t {}, cfg);
}

// The per-channel INT8 plans of a machine that issues INT8 dot products
// faster than a call of 32 columns keeps up with: wide calls of 6 rows on
// tiles of 64 columns from 32 rows (a call of at most l1_pass_max_mb rows
// only where the threads take the wide tiles evenly), the u8 view of an s8
// source from 24 rows in calls of 32 columns and from 64 in wide calls,
// where the call's products per thread pay for the rewrite, on 48 KiB of
// L1, 1 MiB of L2 and 128 MiB of L3 per 32 cores; a machine without that
// rate takes neither.  The other machine's plans are those of a build before
// these settings.  The machine is one by its CPU's identity, whatever rates
// a machine model gives its kernels.
TEST(NativeTuningPlan, Int8WideCallsAndU8View) {
    nat::UarchParams plain = nat::detect_uarch();
    plain.l1d_bytes = 49152;
    plain.l2_bytes = 1 << 20;
    plain.l3_domain_bytes = 128 << 20;
    plain.l3_detected = true;
    plain.family_l3_cores = 8;
    plain.l3_domain_cores = 32;
    plain = with_wide_dot(plain, false);
    const nat::UarchParams wide = with_wide_dot(plain, true);
    EXPECT_FALSE(wide_dot(nat::native_machine(plain).flags));
    EXPECT_TRUE(wide_dot(nat::native_machine(wide).flags));
    // A model that prices kernels leaves it to the CPU: an entry that pins
    // the cost model's terms plans as those pins do without the model.
    const auto priced
            = [&](nat::UarchParams u, double int8, double bf16, double fp32) {
        u.dot_source = nat::native_dot_source_t::set;
        u.dot[static_cast<int>(nat::native_dot_path_t::int8)].ipc = int8;
        u.dot[static_cast<int>(nat::native_dot_path_t::bf16)].ipc = bf16;
        u.dot[static_cast<int>(nat::native_dot_path_t::fp32)].ipc = fp32;
        return u;
    };
    EXPECT_FALSE(
            wide_dot(nat::native_machine(priced(plain, 3.7, 2.0, 2.0)).flags));
    EXPECT_TRUE(
            wide_dot(nat::native_machine(priced(wide, 2.0, 2.0, 2.0)).flags));

    const nat::heuristic_params_t hp;
    const int pack = nat::kNativeLayoutPackNr;
    const int wide_rows
            = nat::native_int8_ukernel_max_mr(nat::kNativeInt8WideNv);
    ASSERT_EQ(wide_rows, 6);
    report_t report;
    const auto where = [](const nat::native_problem_t &p, const char *what) {
        return std::string(what) + ": " + describe(p);
    };
    const shape_t shapes[]
            = {{4096, 4096}, {6144, 4096}, {24576, 4096}, {4096, 12288}};
    for (const shape_t &s : shapes)
        for (int M :
                {1, 2, 8, 12, 23, 24, 31, 32, 48, 64, 128, 1024, 4096, 8192}) {
            const nat::native_problem_t p
                    = make_problem(M, s.N, s.K, pack, 32, false, 0);
            const nat::native_plan_t q = nat::heuristic_plan(p, wide, hp);
            const nat::native_plan_t b = nat::heuristic_plan(p, plain, hp);
            report.check(nat::validate_native_plan(q, p) == nullptr
                            && nat::validate_native_plan(b, p) == nullptr,
                    [&] { return where(p, "an illegal plan"); });
            // 30 Mi products of the call per thread pay for the rewrite.
            const bool pays = static_cast<int64_t>(M) * s.N * s.K
                    >= (int64_t {30} << 20) * 32;
            report.check(q.int8.src_u8 == (M >= 64 && pays) && !b.int8.src_u8,
                    [&] { return where(p, "the u8 view"); });
            report.check(q.int8.wide_rows == (M >= 32 ? wide_rows : 0)
                            && q.nr == (M >= 32 ? nat::kNativeInt8WideCols : 32)
                            && b.int8.wide_rows == 0 && b.nr == 32,
                    [&] { return where(p, "wide calls"); });
            report.check(M >= 32 || plan_diff(q, b) == nullptr,
                    [&] { return where(p, "plans of fewer rows differ"); });
            // The helpers of the tiles follow the plan.
            report.check(nat::native_int8_wide_col_width(q, 128)
                                    == (M >= 32 ? nat::kNativeInt8WideCols : 32)
                            && nat::native_int8_wide_col_width(q, 48) == 32
                            && nat::native_int8_col_width(q, 128) == 32
                            && nat::native_int8_wide_call_rows(
                                       q, nat::kNativeInt8WideNv)
                                    == q.int8.wide_rows,
                    [&] { return where(p, "the call widths and rows"); });
        }
    // Calls the wide calls do not serve keep tiles of 32 columns: an N that
    // is not whole tiles of 64, blocks of 64 columns, a gated call, a
    // per-group call, an s4 weight and a float one; the u8 view is the
    // per-channel tile's.
    const auto planned = [&](nat::native_problem_t p, const nat::UarchParams &u,
                                 const char *settings = "") {
        const nat::native_plan_t q
                = nat::heuristic_plan(p, u, params_with(settings));
        EXPECT_EQ(nat::validate_native_plan(q, p), nullptr)
                << describe(p) << " '" << settings << "'";
        return q;
    };
    const nat::native_problem_t dense
            = make_problem(1024, 4096, 4096, pack, 32, false, 0);
    {
        nat::native_problem_t odd = dense;
        odd.N = 4096 + 32;
        const nat::native_plan_t q = planned(odd, wide);
        EXPECT_EQ(q.int8.wide_rows, 0);
        EXPECT_EQ(q.nr, 32);
        EXPECT_TRUE(q.int8.src_u8);
        nat::native_problem_t wide_pack = dense;
        wide_pack.pack_nr = 64;
        EXPECT_EQ(planned(wide_pack, wide).int8.wide_rows, 0);
        nat::native_problem_t gated = dense;
        gated.epilogue = epilogue_t::gated;
        EXPECT_EQ(planned(gated, wide).int8.wide_rows, 0);
        EXPECT_TRUE(planned(gated, wide).int8.src_u8);
        nat::native_problem_t group = dense;
        group.int8_scheme = kPerGroup;
        const nat::native_plan_t g = planned(group, wide);
        EXPECT_EQ(g.int8.wide_rows, 0);
        EXPECT_FALSE(g.int8.src_u8);
        const nat::native_plan_t set
                = planned(group, wide, "int8_wide_min_m=1,int8_u8_src=1");
        EXPECT_FALSE(set.int8.src_u8);
        const nat::native_plan_t f = planned(
                make_problem(1024, 4096, 4096, pack, 32, true, 0), wide);
        EXPECT_EQ(f.int8.wide_rows, 0);
        EXPECT_FALSE(f.int8.src_u8);
    }
    // The keys: int8_wide_min_m 0 for none and a row count for any machine,
    // on tiles of 64 columns the rules leave or nr pins (128: two wide calls
    // in turn; 32: none), their rows int8_mr's at most the kernels', and an
    // int8_cw that allows calls of a whole block, and int8_u8_src as set.
    EXPECT_EQ(planned(dense, wide, "int8_wide_min_m=0").int8.wide_rows, 0);
    EXPECT_EQ(planned(dense, wide, "int8_wide_min_m=0").nr, 32);
    EXPECT_EQ(planned(dense, wide, "int8_wide_min_m=1025").int8.wide_rows, 0);
    EXPECT_EQ(planned(dense, wide, "int8_wide_min_m=1024").int8.wide_rows, 6);
    EXPECT_EQ(planned(dense, plain, "int8_wide_min_m=1").int8.wide_rows, 6);
    EXPECT_EQ(planned(dense, plain, "int8_wide_min_m=1").nr, 64);
    EXPECT_EQ(
            planned(dense, plain, "int8_wide_min_m=1,int8_mr=5").int8.wide_rows,
            5);
    EXPECT_EQ(planned(dense, plain, "int8_wide_min_m=1,int8_mr=12")
                      .int8.wide_rows,
            6);
    EXPECT_EQ(planned(dense, plain, "int8_wide_min_m=1,int8_cw=16")
                      .int8.wide_rows,
            0);
    EXPECT_EQ(planned(dense, plain, "int8_wide_min_m=1,int8_cw=16").nr, 32);
    EXPECT_EQ(
            planned(dense, plain, "int8_wide_min_m=1,nr=32").int8.wide_rows, 0);
    {
        const nat::native_plan_t q
                = planned(dense, plain, "int8_wide_min_m=1,nr=128");
        EXPECT_EQ(q.nr, 128);
        EXPECT_EQ(q.int8.wide_rows, 6);
        EXPECT_EQ(nat::native_int8_pass_cols(q), 128);
        // A row block of one call narrows its tiles for the team: no wide
        // call is left.
        const nat::native_plan_t narrowed
                = planned(make_problem(8, 1024, 4096, pack, 32, false, 0),
                        plain, "int8_wide_min_m=1");
        EXPECT_LT(narrowed.nr, 64);
        EXPECT_EQ(narrowed.int8.wide_rows, 0);
    }
    EXPECT_FALSE(planned(dense, wide, "int8_u8_src=0").int8.src_u8);
    EXPECT_TRUE(planned(dense, plain, "int8_u8_src=1").int8.src_u8);
    // The u8 view from 64 rows, of a plan of wide calls and of one of calls
    // of 32 columns alike.
    for (int M : {24, 32, 48, 63, 64, 65, 96, 128, 129, 192}) {
        const nat::native_problem_t p
                = make_problem(M, 4096, 12288, pack, 32, false, 0);
        EXPECT_EQ(planned(p, wide).int8.src_u8, M >= 64) << M;
        EXPECT_EQ(planned(p, wide, "int8_wide_min_m=0").int8.src_u8, M >= 64)
                << M;
        EXPECT_TRUE(planned(p, wide, "int8_u8_src=1").int8.src_u8) << M;
    }
    // And only where the call's products, M * N * K, are at least 30 Mi per
    // thread: the rewrite is one more pass over the source, which a call of
    // few columns or of little work does not earn back.  The key gives the
    // view to any call.
    {
        struct call_t {
            int M, N, K, threads;
            bool view;
        };
        for (const call_t &c : {call_t {512, 256, 256, 32, false},
                     call_t {512, 4096, 1024, 32, true},
                     call_t {64, 4096, 3840, 32, true},
                     call_t {64, 4096, 3776, 32, false},
                     call_t {128, 1024, 1408, 32, false},
                     call_t {24, 10240, 4096, 32, false},
                     call_t {63, 65536, 5120, 32, false},
                     call_t {64, 5120, 4096, 32, true},
                     call_t {64, 4096, 2048, 16, true},
                     call_t {64, 4096, 2048, 32, false},
                     call_t {64, 4096, 4096, 64, false},
                     call_t {128, 4096, 4096, 64, true},
                     call_t {192, 4096, 4096, 64, true}}) {
            const nat::native_problem_t p
                    = make_problem(c.M, c.N, c.K, pack, c.threads, false, 0);
            EXPECT_EQ(planned(p, wide).int8.src_u8, c.view) << describe(p);
            EXPECT_TRUE(planned(p, wide, "int8_u8_src=1").int8.src_u8)
                    << describe(p);
            EXPECT_FALSE(planned(p, plain).int8.src_u8) << describe(p);
        }
    }
    // A call of at most l1_pass_max_mb rows is one row block, whose workers
    // take whole column tiles: it takes the wide tiles only where they do
    // not lengthen the busiest worker's share by more than an eighth.  44
    // wide tiles on 32 threads give 12 workers two of them where 88 tiles
    // of 32 columns give no worker more than three; 560 give no worker more
    // than 18 against 35.  A call of more rows takes the wide tiles of any
    // count, and so does a row count the key sets.
    {
        struct count_t {
            int N, threads;
            bool even;
        };
        for (const count_t &c : {count_t {2816, 32, false},
                     count_t {5120, 32, false}, count_t {4608, 32, false},
                     count_t {6656, 32, false}, count_t {2560, 32, false},
                     count_t {3456, 32, true}, count_t {3840, 32, true},
                     count_t {4096, 32, true}, count_t {35840, 32, true},
                     count_t {39936, 32, true}, count_t {2816, 16, true},
                     count_t {2816, 8, true}, count_t {5120, 64, false}})
            for (int M : {32, 48, 64, 65, 96, 128, 1024}) {
                const nat::native_problem_t p
                        = make_problem(M, c.N, 4096, pack, c.threads, false, 0);
                const nat::native_plan_t q = planned(p, wide);
                const bool takes = c.even || M > 64;
                EXPECT_EQ(q.int8.wide_rows, takes ? wide_rows : 0)
                        << describe(p);
                EXPECT_EQ(planned(p, wide, "int8_wide_min_m=32").int8.wide_rows,
                        wide_rows)
                        << describe(p);
                EXPECT_EQ(planned(p, wide, "l1_pass_max_mb=16").int8.wide_rows,
                        wide_rows)
                        << describe(p);
                // Without them the plan is the other machine's but for the
                // view.
                if (!takes) {
                    nat::native_plan_t alike = planned(p, plain);
                    alike.int8.src_u8 = q.int8.src_u8;
                    EXPECT_EQ(plan_diff(q, alike), nullptr) << describe(p);
                }
            }
    }
    // On a wide L3 domain, a single row block of more than l1_pass_max_mb
    // rows keeps all of K by the rule.
    for (const shape_t &s : shapes)
        for (int M : {65, 96, 128}) {
            const nat::native_problem_t p
                    = make_problem(M, s.N, s.K, pack, 32, false, 0);
            const nat::native_plan_t q = planned(p, wide);
            ASSERT_EQ(q.m_blocks, 1) << describe(p);
            EXPECT_EQ(q.int8.pass_quads, 0) << describe(p);
            EXPECT_TRUE(q.int8.src_u8) << describe(p);
            EXPECT_EQ(planned(p, wide, "int8_kc=1024").int8.pass_quads, 256)
                    << describe(p);
        }
    EXPECT_EQ(planned(make_problem(129, 4096, 4096, pack, 32, false, 0), wide)
                      .int8.pass_quads,
            0);
    // A model that prices kernels does not move the rule.
    EXPECT_EQ(planned(dense, priced(plain, 3.7, 2.0, 2.0)).int8.wide_rows, 0);
    EXPECT_EQ(planned(dense, priced(wide, 2.0, 2.0, 2.0)).int8.wide_rows, 6);
    EXPECT_TRUE(planned(dense, priced(wide, 2.0, 2.0, 2.0)).int8.src_u8);
    // A plan of more rows than the wide kernels have, and one of another
    // route with the per-channel tile's fields, are turned away.
    {
        nat::native_plan_t q = planned(dense, wide);
        q.int8.wide_rows = static_cast<uint8_t>(wide_rows + 1);
        EXPECT_NE(nat::validate_native_plan(q, dense), nullptr);
        nat::native_problem_t group = dense;
        group.int8_scheme = kPerGroup;
        for (int field = 0; field < 2; ++field) {
            nat::native_plan_t g = planned(group, wide);
            if (field == 0) g.int8.wide_rows = 1;
            if (field == 1) g.int8.src_u8 = true;
            EXPECT_NE(nat::validate_native_plan(g, group), nullptr) << field;
        }
    }
    report.finish();
}

// Every plan of the grid on a machine of wide INT8 dot products is legal,
// and differs from the plan of the same machine without them only in what
// the wide calls and the u8 view move.
TEST(NativeTuningPlan, WideDotPlansAreLegal) {
    const nat::UarchParams plain = with_wide_dot(nat::detect_uarch(), false);
    const nat::UarchParams wide = with_wide_dot(plain, true);
    const nat::heuristic_params_t hp;
    report_t report;
    size_t variant = 0, wide_plans = 0;
    for (const shape_t &s : grid_shapes())
        for (int M : grid_ms())
            for (int threads : {1, 8, 32, 96}) {
                const nat::native_problem_t p = make_problem(M, s.N, s.K,
                        nat::kNativeLayoutPackNr, threads, false, variant++);
                const nat::native_plan_t q = nat::heuristic_plan(p, wide, hp);
                const nat::native_plan_t b = nat::heuristic_plan(p, plain, hp);
                const char *why = nat::validate_native_plan(q, p);
                report.check(why == nullptr, [&] {
                    return describe(p) + ": " + (why != nullptr ? why : "");
                });
                wide_plans += q.int8.wide_rows > 0 ? 1 : 0;
                const bool moved = q.int8.wide_rows > 0 || q.int8.src_u8;
                report.check(moved || plan_diff(q, b) == nullptr, [&] {
                    return describe(p) + ": differs in " + plan_diff(q, b);
                });
                report.check(!moved
                                || (nat::native_route(p.route()).cls
                                                == nat::native_route_class_t::
                                                        channel
                                        && M >= 32),
                        [&] { return describe(p) + ": moved"; });
            }
    EXPECT_GT(wide_plans, 0u);
    report.finish();
}

// The item of the machine model: ZENDNNL_MATMUL_NATIVE_UARCH and a tuning
// file's model set int8_wide_dot to 0 or 1 for any machine, and it leaves
// the source of the model's rates as it is (the cost model prices as
// before); any other value is a bad item.
TEST(NativeTuningPlan, Int8WideDotIsAnItemOfTheMachineModel) {
    const nat::UarchParams before = with_wide_dot(nat::detect_uarch(), false);
    nat::UarchParams u = before;
    std::string why;
    ASSERT_TRUE(nat::apply_native_uarch(u, "int8_wide_dot=1", why)) << why;
    EXPECT_TRUE(wide_dot(u.flags));
    EXPECT_TRUE(wide_dot(nat::native_machine(u).flags));
    EXPECT_EQ(u.flags & ~nat::native_flag_bit(nat::kNativeInt8WideDotFlag.id),
            before.flags);
    EXPECT_EQ(u.dot_source, before.dot_source);
    EXPECT_EQ(nat::native_dot_prices(u), nat::native_dot_prices(before));
    EXPECT_EQ(u.fma_ports, before.fma_ports);
    ASSERT_TRUE(nat::apply_native_uarch(u, "int8_wide_dot=0", why)) << why;
    EXPECT_FALSE(wide_dot(u.flags));
    // With an item of the rates the model prices, and the flag is as set.
    ASSERT_TRUE(nat::apply_native_uarch(u, "int8_ipc=3,int8_wide_dot=1", why))
            << why;
    EXPECT_TRUE(wide_dot(u.flags));
    EXPECT_TRUE(nat::native_dot_prices(u));
    for (const char *bad : {"int8_wide_dot=2", "int8_wide_dot=-1",
                 "int8_wide_dot=0.5", "int8_wide_dot=", "int8_wide_dot=yes"}) {
        nat::UarchParams v = before;
        EXPECT_FALSE(nat::apply_native_uarch(v, bad, why)) << bad;
        EXPECT_FALSE(wide_dot(v.flags)) << bad;
        EXPECT_NE(why.find("int8_wide_dot=0|1"), std::string::npos) << why;
    }
}

// The CPUs of a flag set it at detection: those of its module's identity
// rule and no other.  The registry finds a flag by its item's name.
TEST(NativeTuningPlan, TheFlagsComeFromTheirModules) {
    const nat::native_uarch_flag_desc_t &flag = nat::kNativeInt8WideDotFlag;
    ASSERT_GE(flag.cpu_count, 1);
    for (int i = 0; i < flag.cpu_count; ++i) {
        const nat::native_cpu_models_t &cpus = flag.cpus[i];
        nat::native_cpuid_identity_t id;
        id.vendor_ebx = cpus.vendor_ebx;
        id.family = cpus.family;
        for (int model = cpus.model_min - 2; model <= cpus.model_max + 2;
                ++model) {
            id.model = model;
            bool listed = false;
            for (int j = 0; j < flag.cpu_count; ++j)
                listed = listed || nat::native_cpu_of(flag.cpus[j], id);
            EXPECT_EQ(
                    listed, model >= cpus.model_min && model <= cpus.model_max)
                    << model;
            EXPECT_EQ(wide_dot(nat::native_cpu_flags(id)), listed) << model;
        }
        id.model = cpus.model_min;
        id.family = cpus.family + 1;
        EXPECT_EQ(wide_dot(nat::native_cpu_flags(id)),
                nat::native_flag_of_cpu(flag, id));
        id.family = cpus.family;
        id.vendor_ebx = cpus.vendor_ebx + 1;
        EXPECT_EQ(nat::native_cpu_flags(id), 0u);
    }
    const nat::native_uarch_flag_desc_t *named
            = nat::native_uarch_flag_named("int8_wide_dot");
    ASSERT_NE(named, nullptr);
    EXPECT_EQ(named->id, nat::kNativeInt8WideDotFlag.id);
    EXPECT_EQ(nat::native_uarch_flag_named("int8_wide"), nullptr);
    EXPECT_EQ(wide_dot(nat::detect_uarch().flags),
            wide_dot(nat::native_cpu_flags(nat::native_cpuid_identity())));
    // The predicate of the INT8 module reads its flag.
    EXPECT_TRUE(nat::native_int8_wide_dot(nat::native_flag_bit(flag.id)));
    EXPECT_FALSE(nat::native_int8_wide_dot(0u));
}

// A flag lists up to kNativeMaxFlagCpus ranges of CPUs, each of a vendor and
// of models in order, all of them counted: a second range sets the flag on
// the CPUs of either, and the registry refuses a count past the ranges it
// lists, a range past the count, a range of models out of order, a flag of
// another row's id or name.
TEST(NativeTuningPlan, AFlagListsItsRangesOfCpus) {
    EXPECT_TRUE(nat::native_uarch_flags_agree(nat::kNativeUarchFlags));
    nat::native_uarch_flag_desc_t two[] = {nat::kNativeInt8WideDotFlag};
    two[0].cpus[1] = {nat::kNativeExtCacheVendor, 0x30, 0x10, 0x1F};
    two[0].cpu_count = 2;
    EXPECT_TRUE(nat::native_uarch_flags_agree(two));
    nat::native_cpuid_identity_t id;
    id.vendor_ebx = nat::kNativeExtCacheVendor;
    id.family = 0x30;
    id.model = 0x18;
    EXPECT_TRUE(nat::native_flag_of_cpu(two[0], id));
    id.model = 0x20;
    EXPECT_FALSE(nat::native_flag_of_cpu(two[0], id));
    id.family = two[0].cpus[0].family;
    id.model = two[0].cpus[0].model_min;
    EXPECT_TRUE(nat::native_flag_of_cpu(two[0], id));
    nat::native_uarch_flag_desc_t uncounted[] = {two[0]};
    uncounted[0].cpu_count = 1;
    EXPECT_FALSE(nat::native_uarch_flags_agree(uncounted));
    nat::native_uarch_flag_desc_t overcounted[] = {nat::kNativeInt8WideDotFlag};
    overcounted[0].cpu_count = 2;
    EXPECT_FALSE(nat::native_uarch_flags_agree(overcounted));
    overcounted[0].cpu_count = nat::kNativeMaxFlagCpus + 1;
    EXPECT_FALSE(nat::native_uarch_flags_agree(overcounted));
    nat::native_uarch_flag_desc_t reversed[] = {nat::kNativeInt8WideDotFlag};
    reversed[0].cpus[0].model_min = reversed[0].cpus[0].model_max + 1;
    EXPECT_FALSE(nat::native_uarch_flags_agree(reversed));
    nat::native_uarch_flag_desc_t none[] = {nat::kNativeInt8WideDotFlag};
    none[0].cpus[0] = {};
    none[0].cpu_count = 0;
    EXPECT_TRUE(nat::native_uarch_flags_agree(none));
    EXPECT_FALSE(nat::native_flag_of_cpu(none[0], id));
    nat::native_uarch_flag_desc_t pair[]
            = {nat::kNativeInt8WideDotFlag, nat::kNativeInt8WideDotFlag};
    EXPECT_FALSE(nat::native_uarch_flags_agree(pair));
    pair[1].id = static_cast<nat::native_uarch_flag_t>(1);
    EXPECT_FALSE(nat::native_uarch_flags_agree(pair));
    pair[1].name = "int8_other";
    EXPECT_TRUE(nat::native_uarch_flags_agree(pair));
}

} // namespace
