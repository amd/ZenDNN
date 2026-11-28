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

// The engines of the native BRGEMM (native_engine.hpp) and what the machine
// description gives of them: names for every value, an accel engine that no
// machine reports yet, so that every family, plan and kernel is of the
// vector engine and today's behaviour is the default of every new field;
// the vec route each route computes, the rule of an accel plan's grid and
// the width of the route masks; the source preparation and panels of the
// families, and the engine sessions around a call's units.

#include <atomic>
#include <cstdint>
#include <iterator>
#include <set>
#include <string>
#include <vector>
#include <type_traits>

#include <omp.h>
#include <gtest/gtest.h>

#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/native_kernel_registry.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_engine_session.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_engine.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"

namespace {

namespace nat = zendnnl::lowoha::matmul::native;
using zendnnl::memory::data_type_t;

template <size_t N>
std::set<std::string> distinct(const char *const (&names)[N]) {
    std::set<std::string> out;
    for (const char *n : names)
        out.insert(n);
    return out;
}

TEST(NativeEngine, NameTablesHoldEveryValueOnce) {
    EXPECT_EQ(distinct(nat::kNativeEngineNames).size(), 2u);
    EXPECT_STREQ(nat::kNativeEngineNames[static_cast<int>(
                         nat::native_engine_t::vec)],
            "vec");
    EXPECT_STREQ(nat::kNativeEngineNames[static_cast<int>(
                         nat::native_engine_t::accel)],
            "accel");
    EXPECT_STREQ(nat::kNativeAccHomeNames[static_cast<int>(
                         nat::native_acc_home_t::regs)],
            "regs");
    EXPECT_STREQ(nat::kNativeAccHomeNames[static_cast<int>(
                         nat::native_acc_home_t::tiles)],
            "tiles");
    EXPECT_STREQ(
            nat::kNativeRowsNames[static_cast<int>(nat::native_rows_t::f32)],
            "f32");
    EXPECT_STREQ(
            nat::kNativeRowsNames[static_cast<int>(nat::native_rows_t::i32)],
            "i32");
    EXPECT_EQ(distinct(nat::kNativeAccelOpNames).size(),
            static_cast<size_t>(nat::kNativeAccelOps));
    EXPECT_EQ(nat::native_accel_op_bit(nat::native_accel_op_t::scaled),
            1u << (nat::kNativeAccelOps - 1));
}

// No machine reports an accel engine: its capabilities are all zero, and so
// are its terms in the planner's model without a value that sets them; only
// the vector engine runs kernels, on the base instruction sets.
TEST(NativeEngine, TheMachineHasTheVectorEngineOnly) {
    const nat::native_hw_t &hw = nat::native_hw();
    EXPECT_EQ(hw.accel.version, 0);
    EXPECT_EQ(hw.accel.ops, 0u);
    EXPECT_EQ(hw.accel.tiles, 0);
    EXPECT_EQ(hw.accel.tile_rows, 0);
    EXPECT_EQ(hw.accel.row_bytes, 0);
    EXPECT_EQ(hw.accel.scale_groups, 0);
    EXPECT_FALSE(hw.accel.os_ready);
    EXPECT_FALSE(hw.accel.present());
    for (int k : hw.accel.op_k)
        EXPECT_EQ(k, 0);
    if (nat::native_uarch_text().find("accel_") == std::string::npos) {
        for (double r : nat::native_plan_accel().rate)
            EXPECT_EQ(r, 0.0);
        EXPECT_FALSE(nat::native_plan_accel().priced());
    }
    EXPECT_EQ(nat::native_engine_offered(nat::native_engine_t::vec, hw),
            hw.base_isa);
    EXPECT_FALSE(nat::native_engine_offered(nat::native_engine_t::accel, hw));
}

// An engine is offered only when it exists and the process may use it;
// its terms price plans only once every one of them is set.
TEST(NativeEngine, AnEngineIsOfferedWithItsVersionAndTheOsLeave) {
    nat::native_hw_t hw;
    EXPECT_FALSE(nat::native_engine_offered(nat::native_engine_t::vec, hw));
    hw.base_isa = true;
    EXPECT_TRUE(nat::native_engine_offered(nat::native_engine_t::vec, hw));
    hw.accel.version = 1;
    EXPECT_FALSE(nat::native_engine_offered(nat::native_engine_t::accel, hw));
    hw.accel.os_ready = true;
    EXPECT_TRUE(nat::native_engine_offered(nat::native_engine_t::accel, hw));
    hw.accel.version = 0;
    EXPECT_FALSE(nat::native_engine_offered(nat::native_engine_t::accel, hw));

    nat::native_accel_terms_t t;
    EXPECT_FALSE(t.priced());
    t.latency = t.drain = t.panel = t.session = t.smt_pct = 1;
    EXPECT_TRUE(t.priced());
    t.session = 0;
    EXPECT_FALSE(t.priced());
}

// The accel terms are items of the machine model, set as the vector paths'
// are: apply_native_uarch takes them (accel items alone leave the vector
// model as it is), refuses a bad one like any bad item, and the planner
// carries the terms of its model, a tuning file's items under the
// variable's (synthetic values).
TEST(NativeEngine, TheAccelTermsAreItemsOfTheMachineModel) {
    const nat::UarchParams base;
    const auto same_vec_model = [&](const nat::UarchParams &u) {
        EXPECT_EQ(u.dot_source, base.dot_source);
        EXPECT_EQ(u.fma_ports, base.fma_ports);
        EXPECT_EQ(u.mem_cycles, base.mem_cycles);
        EXPECT_EQ(u.stream_cycles, base.stream_cycles);
        for (int i = 0; i < nat::kNativeDotPaths; ++i) {
            EXPECT_EQ(u.dot[i].ipc, base.dot[i].ipc);
            EXPECT_EQ(u.dot[i].latency, base.dot[i].latency);
            EXPECT_EQ(u.dot[i].chains, base.dot[i].chains);
        }
    };
    const int int8 = static_cast<int>(nat::native_accel_op_t::int8);
    const int fp8 = static_cast<int>(nat::native_accel_op_t::fp8);
    nat::UarchParams u = base;
    nat::native_accel_terms_t a;
    std::string why;
    ASSERT_TRUE(nat::apply_native_uarch(u, a,
            "accel_int8_rate=3,accel_fp8_rate=1.5,accel_lat=5,accel_drain=7,"
            "accel_panel=11,accel_session=13,accel_smt_pct=40",
            why))
            << why;
    EXPECT_EQ(a.rate[int8], 3.0);
    EXPECT_EQ(a.rate[fp8], 1.5);
    EXPECT_EQ(a.latency, 5);
    EXPECT_EQ(a.drain, 7);
    EXPECT_EQ(a.panel, 11);
    EXPECT_EQ(a.session, 13);
    EXPECT_EQ(a.smt_pct, 40);
    EXPECT_TRUE(a.priced());
    same_vec_model(u);

    // With a vector item the vector model is set as without accel items.
    nat::UarchParams v = base, w = base;
    nat::native_accel_terms_t b;
    ASSERT_TRUE(nat::apply_native_uarch(v, b, "bf16_ipc=3,accel_lat=6", why));
    ASSERT_TRUE(nat::apply_native_uarch(w, "bf16_ipc=3", why));
    EXPECT_EQ(v.dot_source, w.dot_source);
    EXPECT_EQ(v.fma_ports, w.fma_ports);
    EXPECT_EQ(b.latency, 6);

    // A bad accel item refuses the whole value and leaves both as they were.
    for (const char *bad : {"accel_lat=0", "accel_lat=65", "accel_lat=2.5",
                 "accel_smt_pct=101", "accel_drain=1048577",
                 "accel_int8_rate=0", "accel_int8_rate=65", "accel_vec_rate=1",
                 "accel_cfg=1", "bf16_ipc=3,accel_panel=0"}) {
        nat::UarchParams x = base;
        nat::native_accel_terms_t y = a;
        why.clear();
        EXPECT_FALSE(nat::apply_native_uarch(x, y, bad, why)) << bad;
        EXPECT_NE(why.find("accel_lat=1..64"), std::string::npos) << why;
        same_vec_model(x);
        EXPECT_EQ(y.latency, a.latency) << bad;
        EXPECT_EQ(y.panel, a.panel) << bad;
    }
    // The overload without terms checks them and drops them.
    nat::UarchParams z = base;
    EXPECT_TRUE(nat::apply_native_uarch(z, "accel_lat=5", why));
    same_vec_model(z);
    EXPECT_FALSE(nat::apply_native_uarch(z, "accel_lat=0", why));

    // A file's model, the variable's items over it, and the planner.
    const nat::native_accel_terms_t m = nat::native_model_accel(
            "mem_cycles=2,stream_cycles=3,accel_lat=5,accel_drain=6",
            "accel_lat=9");
    EXPECT_EQ(m.latency, 9);
    EXPECT_EQ(m.drain, 6);
    EXPECT_EQ(
            nat::native_model_accel("mem_cycles=2,accel_lat=0", "").latency, 0);
    const nat::native_planner_t planner(base, nullptr, nullptr, nullptr, m);
    EXPECT_EQ(planner.accel().latency, 9);
    EXPECT_EQ(planner.accel().drain, 6);
    EXPECT_EQ(nat::native_planner_t(base, nullptr, nullptr, nullptr)
                      .accel()
                      .latency,
            0);
}

// Every family has its engine row and every route its rows, at their
// indices: today's families are the vector engine's, holding their sums in
// registers over A rows, and only the per-channel s8 route leaves int32
// rows for its finish.
TEST(NativeEngine, EveryFamilyAndRouteHasItsEngineEntry) {
    EXPECT_TRUE(nat::native_engine_tables_agree());
    ASSERT_EQ(std::size(nat::kNativeFamilyEngines),
            std::size(nat::kNativeFamilies));
    for (const nat::native_family_desc_t &f : nat::kNativeFamilies) {
        const nat::native_family_engine_t &e = nat::native_family_engine(f.id);
        EXPECT_EQ(e.id, f.id) << f.name;
        EXPECT_EQ(e.engine, nat::native_engine_t::vec) << f.name;
        EXPECT_EQ(e.acc, nat::native_acc_home_t::regs) << f.name;
        EXPECT_EQ(e.a_layout, nat::native_a_layout_t::rows) << f.name;
        EXPECT_EQ(e.accel_ops, 0u) << f.name;
    }
    ASSERT_EQ(std::size(nat::kNativeRouteRows), std::size(nat::kNativeRoutes));
    for (const nat::native_route_desc_t &r : nat::kNativeRoutes)
        EXPECT_EQ(nat::native_route_leaves(r.id),
                r.id == nat::native_route_t::s8_channel
                        ? nat::native_rows_t::i32
                        : nat::native_rows_t::f32)
                << static_cast<int>(r.id);
}

// The registry offers kernels of the vector engine only, each of its
// family's engine and without a grid of accumulators.
TEST(NativeEngine, TheRegistryOffersKernelsOfTheirFamilysEngine) {
    for (const nat::native_kernel_caps_t &c :
            nat::native_kernel_registry().all()) {
        EXPECT_EQ(c.engine, nat::native_family_engine(c.kind).engine);
        EXPECT_EQ(c.engine, nat::native_engine_t::vec);
        EXPECT_EQ(c.tile_mt, 0);
        EXPECT_EQ(c.tile_nt, 0);
    }
}

nat::native_problem_t problem(int M, int N, int K, data_type_t wei) {
    nat::native_problem_t p;
    p.M = M;
    p.N = N;
    p.K = K;
    p.pack_nr = 32;
    p.threads = 4;
    p.wei_dt = wei;
    p.dst_dt = data_type_t::bf16;
    const bool quantized = wei == data_type_t::s8 || wei == data_type_t::s4;
    p.src_dt = wei == data_type_t::s8 ? data_type_t::u8
            : quantized               ? data_type_t::bf16
                                      : wei;
    p.dynamic_quant = wei == data_type_t::s4;
    if (wei == data_type_t::s4) {
        p.int8_scheme = nat::native_int8_scheme_t::per_group;
        p.wei_group_size = 32;
    }
    return p;
}

// Every plan is of the vector engine without a grid of accumulators, and
// its plan line has no engine fields; a plan of another engine than its
// family's, or a vec plan with a grid, is not legal.
TEST(NativeEngine, PlansAreOfTheirFamilysEngine) {
    for (const data_type_t wei : {data_type_t::bf16, data_type_t::s8,
                 data_type_t::s4, data_type_t::f32, data_type_t::f16})
        for (const int M : {1, 7, 300}) {
            const nat::native_problem_t p = problem(M, 256, 512, wei);
            const nat::native_plan_t q = nat::heuristic_plan(
                    p, nat::native_plan_uarch(), nat::heuristic_params_t {});
            const std::string what = std::to_string(static_cast<int>(wei))
                    + " M=" + std::to_string(M);
            EXPECT_EQ(q.engine.id, nat::native_engine_t::vec) << what;
            EXPECT_EQ(q.engine.tile_mt, 0) << what;
            EXPECT_EQ(q.engine.tile_nt, 0) << what;
            EXPECT_EQ(nat::native_plan_engine_fields(q), "") << what;
            // A machine without the kernels of p has no legal plan for it.
            if (nat::validate_native_plan(q, p) != nullptr) continue;
            nat::native_plan_t grid = q;
            grid.engine.tile_mt = grid.engine.tile_nt = 1;
            EXPECT_STREQ(nat::validate_native_plan(grid, p),
                    "a vec plan has a grid of accumulators, or the machine "
                    "does "
                    "not offer the accel engine or the plan has no grid")
                    << what;
            nat::native_plan_t accel = grid;
            accel.engine.id = nat::native_engine_t::accel;
            EXPECT_STREQ(nat::validate_native_plan(accel, p),
                    "the engine is not that of the family of the kernels")
                    << what;
        }
}

// The families of the masks that hold route (native_on_family), a bit per
// kind.
unsigned on_families(nat::native_route_t route) {
    using kind = nat::native_kernel_kind_t;
    const auto bit = [](kind k, bool on) {
        return on ? 1u << static_cast<unsigned>(k) : 0u;
    };
    return bit(kind::bf16, nat::native_on_family<kind::bf16>(route))
            | bit(kind::int8, nat::native_on_family<kind::int8>(route))
            | bit(kind::f32, nat::native_on_family<kind::f32>(route))
            | bit(kind::int4, nat::native_on_family<kind::int4>(route))
            | bit(kind::f16, nat::native_on_family<kind::f16>(route))
            | bit(kind::f16_ph, nat::native_on_family<kind::f16_ph>(route));
}

// The classes of the masks that hold route (native_of_class), a bit per
// class.
unsigned of_classes(nat::native_route_t route) {
    using cls = nat::native_route_class_t;
    const auto bit = [](cls c, bool on) {
        return on ? 1u << static_cast<unsigned>(c) : 0u;
    };
    return bit(cls::rows, nat::native_of_class<cls::rows>(route))
            | bit(cls::channel, nat::native_of_class<cls::channel>(route))
            | bit(cls::group, nat::native_of_class<cls::group>(route));
}

// Every route of today is of the vector engine: it computes itself, it is
// the vector engine's route of itself, and no other engine has a route of
// it; the masks by family and class hold a route by the route it computes,
// and a problem's route is a vec route.  No family runs on the accel
// engine, so the code only accel plans reach is not compiled in.
TEST(NativeEngine, EveryRouteComputesAVecRoute) {
    static_assert(!nat::kNativeHasAccelFamilies,
            "every family of today is of the vector engine");
    ASSERT_EQ(std::size(nat::kNativeRouteBase), std::size(nat::kNativeRoutes));
    for (const nat::native_route_desc_t &r : nat::kNativeRoutes) {
        const nat::native_route_t base = nat::native_route_base(r.id);
        const nat::native_route_desc_t &b = nat::native_route(base);
        const int id = static_cast<int>(r.id);
        EXPECT_EQ(base, r.id) << id;
        EXPECT_EQ(
                nat::native_engine_route(base, nat::native_engine_t::vec), r.id)
                << id;
        EXPECT_EQ(nat::native_engine_route(base, nat::native_engine_t::accel),
                base)
                << id;
        EXPECT_EQ(on_families(r.id), 1u << static_cast<unsigned>(b.family))
                << id;
        EXPECT_EQ(of_classes(r.id), 1u << static_cast<unsigned>(b.cls)) << id;
    }
    nat::native_problem_t one_group = problem(7, 256, 512, data_type_t::s4);
    one_group.wei_group_size = 0;
    nat::native_problem_t per_group = problem(7, 256, 512, data_type_t::s8);
    per_group.int8_scheme = nat::native_int8_scheme_t::per_group;
    for (const nat::native_problem_t &p :
            {problem(7, 256, 512, data_type_t::bf16),
                    problem(7, 256, 512, data_type_t::s8), per_group,
                    problem(7, 256, 512, data_type_t::s4), one_group,
                    problem(7, 256, 512, data_type_t::f32),
                    problem(7, 256, 512, data_type_t::f16)}) {
        const nat::native_route_t route = p.route();
        EXPECT_EQ(nat::native_route_base(route), route)
                << static_cast<int>(route);
        EXPECT_EQ(nat::native_family_engine(nat::native_route(route).family)
                          .engine,
                nat::native_engine_t::vec)
                << static_cast<int>(route);
    }
    EXPECT_EQ(one_group.route(), nat::native_route_t::s4_one_group);
    EXPECT_EQ(per_group.route(), nat::native_route_t::s8_group);
}

// The accel plan rule (native_accel_plan_misfit) with synthetic caps and
// kernel entries given to it: a plan is legal on a grid of its family's
// kernels with the rows and columns of the grid (15 rows here, past the
// vector kernels' 12), on a route of its family that computes the problem's
// route, on the tiles only.  Today no family runs on the accel engine:
// validate_native_plan keeps the 12-row bound of every plan and refuses an
// accel plan with today's messages.
TEST(NativeEngine, AnAccelPlanFitsItsGridAndRoute) {
    using kind = nat::native_kernel_kind_t;
    using route = nat::native_route_t;
    nat::native_accel_caps_t caps;
    caps.version = 1;
    caps.os_ready = true;
    caps.tiles = 6;
    caps.tile_rows = 5;
    caps.row_bytes = 32;
    const int cols = caps.row_bytes / 4;
    std::vector<nat::native_kernel_caps_t> entries;
    const auto grid = [&](kind k, route r, int mt, int nt) {
        nat::native_kernel_caps_t c;
        c.route = r;
        c.kind = k;
        c.engine = nat::native_engine_t::accel;
        c.nr = cols * nt;
        c.max_mr = caps.tile_rows * mt;
        c.tile_mt = static_cast<uint8_t>(mt);
        c.tile_nt = static_cast<uint8_t>(nt);
        entries.push_back(c);
    };
    grid(kind::bf16, route::bf16, 3, 2);
    grid(kind::bf16, route::bf16, 1, 4);
    grid(kind::f32, route::f32, 3, 2);
    const nat::native_problem_t p = problem(64, 256, 512, data_type_t::bf16);
    const auto plan = [&](int mt, int nt) {
        nat::native_plan_t q = nat::heuristic_plan(
                p, nat::native_plan_uarch(), nat::heuristic_params_t {});
        q.engine = {nat::native_engine_t::accel, static_cast<uint8_t>(mt),
                static_cast<uint8_t>(nt)};
        q.mr = caps.tile_rows * mt;
        q.nr = cols * nt;
        q.n_tiles = p.N / q.nr;
        q.gemv = false;
        q.scratch_floats = nat::native_plan_scratch_floats(q, p);
        return q;
    };
    const nat::native_plan_t tall = plan(3, 2);
    ASSERT_EQ(tall.route, route::bf16);
    EXPECT_EQ(tall.mr, 15);
    EXPECT_EQ(tall.nr, 16);
    EXPECT_EQ(nat::native_accel_plan_misfit(tall, p, caps, entries), nullptr);
    EXPECT_EQ(nat::native_accel_plan_misfit(plan(1, 4), p, caps, entries),
            nullptr);
    EXPECT_STREQ(nat::native_accel_plan_misfit(plan(2, 2), p, caps, entries),
            "no accel kernel of the plan's route on its grid");
    nat::native_plan_t q = tall;
    q.mr = 12;
    EXPECT_STREQ(nat::native_accel_plan_misfit(q, p, caps, entries),
            "mr or nr is not that of the plan's grid of accumulators");
    q = tall;
    q.nr = 32;
    EXPECT_STREQ(nat::native_accel_plan_misfit(q, p, caps, entries),
            "mr or nr is not that of the plan's grid of accumulators");
    const char *const wrong_route
            = "the route is not of the plan's family or "
              "does not compute the problem's route";
    q = tall;
    q.kind = kind::f32;
    EXPECT_STREQ(
            nat::native_accel_plan_misfit(q, p, caps, entries), wrong_route);
    q.route = route::f32;
    EXPECT_STREQ(
            nat::native_accel_plan_misfit(q, p, caps, entries), wrong_route);
    q = tall;
    q.gemv = true;
    EXPECT_STREQ(nat::native_accel_plan_misfit(q, p, caps, entries),
            "an accel plan is a plan of the tiles, not of GEMV");
    // Today: the 12-row bound, then the family's engine.
    EXPECT_STREQ(nat::validate_native_plan(tall, p), "mr is outside 1 .. 12");
    EXPECT_STREQ(nat::validate_native_plan(plan(1, 4), p),
            "the engine is not that of the family of the kernels");
}

// The routes of one family register their grids apart: an INT8 family whose
// per-channel kernels have a grid its per-group kernels lack.  A plan is
// legal only on a grid of its own route's kernels, whatever the family's
// other route has there.
TEST(NativeEngine, AnAccelPlanTakesTheKernelsOfItsRoute) {
    using kind = nat::native_kernel_kind_t;
    using route = nat::native_route_t;
    nat::native_accel_caps_t caps;
    caps.version = 1;
    caps.os_ready = true;
    caps.tiles = 6;
    caps.tile_rows = 5;
    caps.row_bytes = 32;
    const int cols = caps.row_bytes / 4;
    std::vector<nat::native_kernel_caps_t> entries;
    const auto grid = [&](route r, uint8_t schemes, int mt, int nt) {
        nat::native_kernel_caps_t c;
        c.route = r;
        c.kind = kind::int8;
        c.engine = nat::native_engine_t::accel;
        c.nr = cols * nt;
        c.max_mr = caps.tile_rows * mt;
        c.int8_schemes = schemes;
        c.tile_mt = static_cast<uint8_t>(mt);
        c.tile_nt = static_cast<uint8_t>(nt);
        entries.push_back(c);
    };
    using scheme = nat::native_int8_scheme_t;
    grid(route::s8_channel, nat::native_int8_scheme_bit(scheme::per_channel), 3,
            2);
    grid(route::s8_group, nat::native_int8_scheme_bit(scheme::per_group), 1, 4);
    nat::native_problem_t per_group = problem(64, 256, 512, data_type_t::s8);
    per_group.int8_scheme = scheme::per_group;
    const nat::native_problem_t per_channel
            = problem(64, 256, 512, data_type_t::s8);
    const auto plan = [&](const nat::native_problem_t &p, int mt, int nt) {
        nat::native_plan_t q = nat::heuristic_plan(
                p, nat::native_plan_uarch(), nat::heuristic_params_t {});
        q.engine = {nat::native_engine_t::accel, static_cast<uint8_t>(mt),
                static_cast<uint8_t>(nt)};
        q.mr = caps.tile_rows * mt;
        q.nr = cols * nt;
        q.n_tiles = p.N / q.nr;
        q.gemv = false;
        q.scratch_floats = nat::native_plan_scratch_floats(q, p);
        return q;
    };
    ASSERT_EQ(plan(per_group, 1, 4).route, route::s8_group);
    ASSERT_EQ(plan(per_channel, 3, 2).route, route::s8_channel);
    const char *const no_kernel
            = "no accel kernel of the plan's route on its grid";
    EXPECT_EQ(nat::native_accel_plan_misfit(
                      plan(per_group, 1, 4), per_group, caps, entries),
            nullptr);
    EXPECT_STREQ(nat::native_accel_plan_misfit(
                         plan(per_group, 3, 2), per_group, caps, entries),
            no_kernel);
    EXPECT_EQ(nat::native_accel_plan_misfit(
                      plan(per_channel, 3, 2), per_channel, caps, entries),
            nullptr);
    EXPECT_STREQ(nat::native_accel_plan_misfit(
                         plan(per_channel, 1, 4), per_channel, caps, entries),
            no_kernel);
}

// A route mask is as wide as the route table: 32 bits up to 32 routes, 64
// from the 33rd; today's table fits 32.
TEST(NativeEngine, RouteMasksAreAsWideAsTheRouteTable) {
    static_assert(std::is_same_v<nat::native_route_mask_of<1>, uint32_t>);
    static_assert(std::is_same_v<nat::native_route_mask_of<32>, uint32_t>);
    static_assert(std::is_same_v<nat::native_route_mask_of<33>, uint64_t>);
    static_assert(std::is_same_v<nat::native_route_mask_of<64>, uint64_t>);
    EXPECT_EQ(sizeof(nat::native_route_mask_t), sizeof(uint32_t));
    EXPECT_LE(std::size(nat::kNativeRoutes),
            8 * sizeof(nat::native_route_mask_t));
}

// Each route's family prepares a source as today's calls do: the rows of
// its format's source as given or transposed, widened for the family whose
// operands are wider than the source (the widening f16 kernels), and
// quantized where the call quantizes a bf16 or f32 source, a transposed one
// in the order native_quantizes_as_given gives: as given for s4, and for s8
// quantized to s8 with narrowed rows; made row-major first otherwise (the
// INT8 call tests compare this order with the bits a call gives).
TEST(NativeEngine, TheFamiliesPrepareTheSourceAsTheirCalls) {
    using prep = nat::native_a_prep_t;
    for (const nat::native_route_desc_t &r : nat::kNativeRoutes) {
        const nat::native_family_desc_t &f = nat::native_family(r.family);
        const nat::native_format_desc_t &fmt = nat::native_format(r.format);
        const bool widens = r.family == nat::native_kernel_kind_t::f16;
        for (const bool transA : {false, true}) {
            const prep given = widens ? prep::widen
                    : transA          ? prep::transpose
                                      : prep::none;
            EXPECT_EQ(nat::native_a_prep(
                              f, fmt, fmt.contract.src_bits, transA, {}),
                    given)
                    << f.name << " " << transA;
            if (!fmt.contract.dynamic_quant) continue;
            for (const bool to_s8 : {false, true})
                for (const bool narrowed : {false, true}) {
                    const bool as_given = fmt.contract.transposed_as_given
                            || (to_s8 && narrowed);
                    EXPECT_EQ(nat::native_a_prep(f, fmt, 16, transA,
                                      {true, to_s8, narrowed}),
                            transA && !as_given ? prep::transpose_quantize
                                                : prep::quantize)
                            << f.name << " " << transA << to_s8 << narrowed;
                }
        }
    }
    const nat::native_format_desc_t &s4
            = nat::native_format(nat::native_format_t::s4);
    const nat::native_format_desc_t &s8
            = nat::native_format(nat::native_format_t::s8);
    EXPECT_TRUE(nat::native_quantizes_as_given(s4, false, false));
    EXPECT_FALSE(nat::native_quantizes_as_given(s8, true, false));
    EXPECT_TRUE(nat::native_quantizes_as_given(s8, true, true));
    EXPECT_FALSE(nat::native_quantizes_as_given(s8, false, true));
    EXPECT_STREQ(
            nat::kNativeAPrepNames[static_cast<int>(prep::widen)], "widen");
    EXPECT_STREQ(
            nat::kNativeAPrepNames[static_cast<int>(prep::transpose_quantize)],
            "transpose_quantize");
}

// A panel takes its rows from the engine, and per row and K group the K
// values one step of the op sums (op_k of the engine's caps), whatever a
// word of the family's format holds: an s4 family on an op of K quads
// takes 4 K values of its 8-bit operands, not the octet of its words, and
// an f16 family on an op of K pairs 2 values, not the one of its words.  An
// accel family may step what its op sums where the format's words hold a
// multiple or a part of it; a vec family steps a word (a synthetic engine).
TEST(NativeEngine, APanelComesFromTheEngine) {
    using op_t = nat::native_accel_op_t;
    using kind_t = nat::native_kernel_kind_t;
    nat::native_accel_caps_t caps;
    caps.version = 1;
    caps.os_ready = true;
    caps.tiles = 5;
    caps.tile_rows = 3;
    caps.row_bytes = 24;
    const auto at = [](op_t o) { return static_cast<int>(o); };
    caps.op_k[at(op_t::int8)] = 4;
    caps.op_k[at(op_t::bf16)] = 2;
    caps.op_k[at(op_t::f16)] = 2;
    caps.op_k[at(op_t::f32)] = 1;
    struct case_t {
        kind_t family;
        op_t op;
        int group_k, group_bytes;
    };
    for (const case_t &c : {case_t {kind_t::int8, op_t::int8, 4, 4},
                 case_t {kind_t::int4, op_t::int8, 4, 4},
                 case_t {kind_t::bf16, op_t::bf16, 2, 4},
                 case_t {kind_t::f16_ph, op_t::f16, 2, 4},
                 case_t {kind_t::f32, op_t::f32, 1, 4}}) {
        const nat::native_family_desc_t &f = nat::native_family(c.family);
        const nat::native_panel_desc_t p = nat::native_panel(caps, f, c.op);
        EXPECT_EQ(p.rows, 3) << f.name;
        EXPECT_EQ(p.group_k, c.group_k) << f.name;
        EXPECT_EQ(p.group_bytes, c.group_bytes) << f.name;
        const size_t group = static_cast<size_t>(p.rows) * p.group_bytes;
        EXPECT_EQ(nat::native_panel_bytes(p, 1), group) << f.name;
        EXPECT_EQ(nat::native_panel_bytes(p, 5 * c.group_k), 5 * group)
                << f.name;
        EXPECT_EQ(nat::native_panel_bytes(p, 5 * c.group_k + 1), 6 * group)
                << f.name;
    }
    // The s4 and f16 families' words hold other K than the op's step.
    EXPECT_EQ(nat::native_format(nat::native_format_t::s4).geometry.k_per_word,
            8);
    EXPECT_EQ(nat::native_format(nat::native_format_t::f16).geometry.k_per_word,
            1);
    // An op the engine lacks gives no panel.
    EXPECT_EQ(nat::native_panel_bytes(
                      nat::native_panel(caps, nat::native_family(kind_t::int8),
                              op_t::fp8),
                      64),
            0u);
    using eng = nat::native_engine_t;
    EXPECT_TRUE(nat::native_family_steps_fit(eng::accel, 4, 8));
    EXPECT_TRUE(nat::native_family_steps_fit(eng::accel, 2, 1));
    EXPECT_TRUE(nat::native_family_steps_fit(eng::accel, 4, 4));
    EXPECT_FALSE(nat::native_family_steps_fit(eng::accel, 3, 8));
    EXPECT_FALSE(nat::native_family_steps_fit(eng::accel, 0, 8));
    EXPECT_FALSE(nat::native_family_steps_fit(eng::vec, 4, 8));
    EXPECT_TRUE(nat::native_family_steps_fit(eng::vec, 8, 8));
}

// The vector engine holds no session state; its acquire and release do
// nothing.
TEST(NativeEngine, TheVectorEngineHoldsNoSession) {
    using vec_session = nat::native_engine_session_t<nat::native_engine_t::vec>;
    static_assert(!vec_session::kHasState, "the vector engine has no state");
    vec_session::acquire(nat::native_plan_engine_t {});
    vec_session::release();
}

// An allocation no machine gives returns null, unless an address sanitizer
// stops the process at it.
#if defined(__SANITIZE_ADDRESS__)
constexpr bool kHugeAllocationsFail = false;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
constexpr bool kHugeAllocationsFail = false;
#else
constexpr bool kHugeAllocationsFail = true;
#endif
#else
constexpr bool kHugeAllocationsFail = true;
#endif

// A session of state, as an accel engine's would be: configured on a
// thread's first unit and again when the grid changes, held until released.
struct counting_session_t {
    static inline std::atomic<int> configures {0};
    static inline std::atomic<int> releases {0};
    static inline std::atomic<int> held {0};
    static inline thread_local bool holds = false;
    static inline thread_local nat::native_plan_engine_t grid {};
    static void acquire(const nat::native_plan_engine_t &shape) {
        if (holds && grid.tile_mt == shape.tile_mt
                && grid.tile_nt == shape.tile_nt)
            return;
        if (!holds) ++held;
        holds = true;
        grid = shape;
        ++configures;
    }
    static void release() {
        ++releases;
        if (holds) --held;
        holds = false;
    }
};

// The team of a route with a session acquires it for the plan's grid on each
// worker before its units and releases it on every thread of the region once
// they are done, before the after step; when no worker can get its scratch
// the call fails, its units and after step do not run, and the release still
// runs on every thread, so no thread holds a session after the call.
TEST(NativeEngine, ASessionIsReleasedOnEveryThreadOfACall) {
    nat::native_plan_t plan;
    plan.nr = 32;
    plan.mb = 12;
    plan.m_blocks = 4;
    plan.n_tiles = 2;
    plan.threads = 4;
    plan.row_unit = 12;
    const int M = 48;
    const nat::native_partition_t part(plan, M, 0, plan.n_tiles);
    const nat::native_plan_engine_t shape {nat::native_engine_t::accel, 2, 3};
    for (const size_t floats : {size_t {64}, size_t {1} << 60}) {
        const bool fails = floats > 64;
        if (fails && !kHugeAllocationsFail) continue;
        SCOPED_TRACE(fails ? "no scratch" : "scratch");
        counting_session_t::configures = 0;
        counting_session_t::releases = 0;
        struct count_t {
            mutable std::atomic<int> rows {0};
            mutable std::atomic<int> afters {0};
            mutable std::atomic<int> held_after {0};
        } const count;
        const nat::native_team_step_t after {[](const void *ctx, int, int) {
            const count_t &c = *static_cast<const count_t *>(ctx);
            ++c.afters;
            c.held_after += counting_session_t::holds;
        }, &count};
        int team_used = 0;
        const zendnnl::error_handling::status_t st
                = nat::native_run_cpu_team_session<counting_session_t>(part, 4,
                        4, floats,
                        [&](const nat::native_work_unit_t &u, float *acc) {
            EXPECT_NE(acc, nullptr);
            EXPECT_TRUE(counting_session_t::holds);
            EXPECT_EQ(counting_session_t::grid.tile_mt, 2);
            EXPECT_EQ(counting_session_t::grid.tile_nt, 3);
            count.rows += u.rows;
        }, &team_used, &after, shape);
        using zendnnl::error_handling::status_t;
        EXPECT_EQ(st, fails ? status_t::failure : status_t::success);
        EXPECT_EQ(count.rows.load(), fails ? 0 : M * plan.n_tiles);
        EXPECT_EQ(count.afters.load(), fails ? 0 : team_used);
        EXPECT_EQ(count.held_after.load(), 0)
                << "released before the after step";
        EXPECT_EQ(counting_session_t::releases.load(), team_used);
        if (!fails) { EXPECT_GE(counting_session_t::configures.load(), 1); }
        EXPECT_LE(counting_session_t::configures.load(), fails ? 0 : 4);
        EXPECT_EQ(counting_session_t::held.load(), 0);
    }
    // The vector engine's session takes the plan's engine fields and holds
    // nothing.
    nat::native_engine_session_t<nat::native_engine_t::vec>::acquire(
            nat::native_plan_engine_t {});
}

// A worker's scratch, which the second thread of a region never gets.
float *scratch_but_on_thread_1(size_t floats) {
    return omp_get_thread_num() == 1 ? nullptr
                                     : nat::native_thread_scratch(floats);
}

// A team in which one worker gets no scratch: the other workers run their
// units with the session acquired, the call fails without its after step,
// and every thread of the region releases the session, those that acquired
// it among them, so no thread holds a session after the call.
TEST(NativeEngine, ASessionIsReleasedWhenOneWorkerHasNoScratch) {
    nat::native_plan_t plan;
    plan.nr = 32;
    plan.mb = 12;
    plan.m_blocks = 4;
    plan.n_tiles = 2;
    plan.threads = 4;
    plan.row_unit = 12;
    const int M = 48;
    const nat::native_partition_t part(plan, M, 0, plan.n_tiles);
    const nat::native_plan_engine_t shape {nat::native_engine_t::accel, 2, 3};
    counting_session_t::configures = 0;
    counting_session_t::releases = 0;
    struct count_t {
        mutable std::atomic<int> rows {0};
        mutable std::atomic<int> afters {0};
    } const count;
    const nat::native_team_step_t after {[](const void *ctx, int, int) {
        ++static_cast<const count_t *>(ctx)->afters;
    }, &count};
    int team_used = 0;
    const zendnnl::error_handling::status_t st
            = nat::native_run_cpu_team_session<counting_session_t>(part, 4, 4,
                    64, [&](const nat::native_work_unit_t &u, float *acc) {
        EXPECT_NE(acc, nullptr);
        EXPECT_TRUE(counting_session_t::holds);
        count.rows += u.rows;
    }, &team_used, &after, shape, scratch_but_on_thread_1);
    using zendnnl::error_handling::status_t;
    if (team_used < 2) {
        EXPECT_EQ(st, status_t::success);
        GTEST_SKIP() << "the runtime gave the region one thread";
    }
    EXPECT_EQ(st, status_t::failure);
    EXPECT_GT(count.rows.load(), 0);
    EXPECT_LT(count.rows.load(), M * plan.n_tiles);
    EXPECT_EQ(count.afters.load(), 0);
    EXPECT_GE(counting_session_t::configures.load(), 1);
    EXPECT_EQ(counting_session_t::releases.load(), team_used);
    EXPECT_EQ(counting_session_t::held.load(), 0);
}

// An accel plan's line names its engine and grid.
TEST(NativeEngine, AnAccelPlanLineNamesItsEngineAndGrid) {
    nat::native_plan_t q;
    q.engine = {nat::native_engine_t::accel, 2, 3};
    EXPECT_EQ(nat::native_plan_engine_fields(q), " engine=accel mt=2 nt=3");
}

} // namespace
