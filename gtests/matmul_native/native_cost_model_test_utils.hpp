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

#ifndef MATMUL_NATIVE_NATIVE_COST_MODEL_TEST_UTILS_HPP
#define MATMUL_NATIVE_NATIVE_COST_MODEL_TEST_UTILS_HPP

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
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/int8/native_int4_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_file.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"
#include "matmul_native/native_brgemm_test_utils.hpp"

// The cost model tests' machines, problems, plans and plan checks.

namespace native_brgemm_test {
namespace cost_model {

namespace nat = zendnnl::lowoha::matmul::native;
using zendnnl::memory::data_type_t;

/// 48 KiB of L1d, 1 MiB of L2 and l3_mib MiB of L3 per domain of domain
/// cores, and the class default's model, which does not price kernels by
/// path (native_dot_prices) and has no memory terms of its own.
inline nat::UarchParams caches(int l3_mib, int domain) {
    nat::UarchParams u = native_brgemm_test::native_example_uarch();
    u.l1d_bytes = 48 << 10;
    u.l2_bytes = 1 << 20;
    u.l3_domain_bytes = l3_mib << 20;
    u.family_l3_cores = 1;
    u.l3_domain_cores = domain;
    const nat::UarchParams class_default;
    std::copy(
            std::begin(class_default.dot), std::end(class_default.dot), u.dot);
    u.dot_source = nat::native_dot_source_t::class_default;
    u.mem_cycles = u.stream_cycles = 0;
    u.fma_ports = 2;
    return u;
}

inline const nat::UarchParams &domains8() {
    static const nat::UarchParams u = caches(32, 8);
    return u;
}

inline const nat::UarchParams &domains32() {
    static const nat::UarchParams u = caches(128, 32);
    return u;
}

inline const nat::UarchParams &domains16() {
    static const nat::UarchParams u = caches(32, 16);
    return u;
}

/// The model takes a variant only as a legal plan, and a plan is legal only
/// with this CPU's kernels for it: the tests of BF16 choices need
/// AVX512-BF16 and those of INT8 and s4 choices AVX512-VNNI.  The prices
/// themselves need neither.
inline bool bf16_kernels() {
    return nat::detect_uarch().avx512bf16;
}

inline bool int8_kernels() {
    return nat::detect_uarch().avx512vnni;
}

/// A dense call of the framework's linear layers: a bf16 source, bf16
/// destination, no bias; INT8: per-channel weights, a bf16 source quantized
/// in the call.
inline nat::native_problem_t problem(
        int M, int N, int K, int threads, bool bf16) {
    nat::native_problem_t p;
    p.M = M;
    p.N = N;
    p.K = K;
    p.pack_nr = nat::kNativeLayoutPackNr;
    p.threads = threads;
    p.src_dt = data_type_t::bf16;
    p.wei_dt = bf16 ? data_type_t::bf16 : data_type_t::s8;
    p.dst_dt = data_type_t::bf16;
    p.dynamic_quant = !bf16;
    return p;
}

/// The problem of an s4 weight in groups of gs with scales of scale_bytes
/// over a bf16 source quantized in the call.
inline nat::native_problem_t int4_problem(
        int M, int N, int K, int threads, int gs, int scale_bytes = 2) {
    nat::native_problem_t p = problem(M, N, K, threads, false);
    p.wei_dt = data_type_t::s4;
    p.int8_scheme = nat::native_int8_scheme_t::per_group;
    p.wei_group_size = gs;
    p.wei_scale_bytes = scale_bytes;
    return p;
}

inline nat::heuristic_params_t params(const std::string &text) {
    nat::native_config_t cfg;
    std::string why;
    EXPECT_TRUE(nat::parse_native_config(text, cfg, why))
            << text << ": " << why;
    return nat::apply_native_config(nat::heuristic_params_t {}, cfg);
}

/// The built-in plan, and the rules' plan without the cost model.
inline nat::native_plan_t plan(
        const nat::UarchParams &u, int M, int N, int K, int threads) {
    return nat::heuristic_plan(
            problem(M, N, K, threads, true), u, nat::heuristic_params_t {});
}

inline nat::native_plan_t rules(
        const nat::UarchParams &u, int M, int N, int K, int threads) {
    return nat::heuristic_plan(
            problem(M, N, K, threads, true), u, params("cost_model=0"));
}

/// The same for a per-channel INT8 call.
inline nat::native_plan_t plan8(
        const nat::UarchParams &u, int M, int N, int K, int threads) {
    return nat::heuristic_plan(
            problem(M, N, K, threads, false), u, nat::heuristic_params_t {});
}

inline nat::native_plan_t rules8(
        const nat::UarchParams &u, int M, int N, int K, int threads) {
    return nat::heuristic_plan(
            problem(M, N, K, threads, false), u, params("cost_model=0"));
}

inline bool same(const nat::native_plan_t &a, const nat::native_plan_t &b) {
    return a.nr == b.nr && a.mr == b.mr && a.mb == b.mb && a.kc == b.kc
            && a.threads == b.threads && a.col_groups == b.col_groups
            && a.unit_tiles == b.unit_tiles && a.row_unit == b.row_unit
            && a.traversal == b.traversal
            && a.scratch_floats == b.scratch_floats
            && a.int8.rows_nv1 == b.int8.rows_nv1
            && a.int8.rows_nv2 == b.int8.rows_nv2
            && a.int8.pass_quads == b.int8.pass_quads;
}

inline std::string text(const nat::native_plan_t &q) {
    return "nr=" + std::to_string(q.nr) + " mr=" + std::to_string(q.mr)
            + " mb=" + std::to_string(q.mb) + " kc=" + std::to_string(q.kc)
            + " threads=" + std::to_string(q.threads)
            + " col_groups=" + std::to_string(q.col_groups)
            + " int8_rows=" + std::to_string(q.int8.rows_nv2)
            + " int8_pass=" + std::to_string(q.int8.pass_quads);
}

inline const nat::UarchParams *const kBoth[] = {&domains8(), &domains32()};

inline double dot_ipc(const nat::UarchParams &u, nat::native_dot_path_t p) {
    return u.dot[static_cast<int>(p)].ipc;
}

inline nat::native_dot_t &dot_of(
        nat::UarchParams &u, nat::native_dot_path_t p) {
    return u.dot[static_cast<int>(p)];
}

/// domains8 with its class default model set, so that the cost model prices
/// kernels by path.
inline nat::UarchParams priced8() {
    nat::UarchParams u = domains8();
    u.dot_source = nat::native_dot_source_t::set;
    return u;
}

} // namespace cost_model
} // namespace native_brgemm_test

#endif // MATMUL_NATIVE_NATIVE_COST_MODEL_TEST_UTILS_HPP
