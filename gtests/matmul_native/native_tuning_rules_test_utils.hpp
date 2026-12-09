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

#ifndef MATMUL_NATIVE_NATIVE_TUNING_RULES_TEST_UTILS_HPP
#define MATMUL_NATIVE_NATIVE_TUNING_RULES_TEST_UTILS_HPP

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
#include "matmul_native/families/native_int8_fields.hpp"
#include "matmul_native/native_brgemm_test_utils.hpp"

// The rules tests' problems, parameters, machines and plan checks.

namespace native_brgemm_test {
namespace tuning_rules {

namespace nat = zendnnl::lowoha::matmul::native;
using zendnnl::memory::data_type_t;

inline constexpr data_type_t kBf16 = data_type_t::bf16;
inline constexpr data_type_t kS8 = data_type_t::s8;

inline nat::native_problem_t problem(
        int M, int N, int K, int pack_nr, int threads, bool bf16) {
    nat::native_problem_t p;
    p.M = M;
    p.N = N;
    p.K = K;
    p.pack_nr = pack_nr;
    p.threads = threads;
    p.src_dt = kBf16;
    p.wei_dt = bf16 ? kBf16 : kS8;
    p.dst_dt = kBf16;
    p.dynamic_quant = !bf16;
    return p;
}

/// The problem of an s4 weight in groups of gs: an s8 source the call
/// quantizes, per-group scales.
inline nat::native_problem_t int4_problem(
        int M, int N, int K, int threads, int gs) {
    nat::native_problem_t p
            = problem(M, N, K, nat::kNativeLayoutPackNr, threads, false);
    p.wei_dt = data_type_t::s4;
    p.int8_scheme = nat::native_int8_scheme_t::per_group;
    p.wei_group_size = gs;
    return p;
}

inline std::string describe(const nat::native_problem_t &p) {
    std::ostringstream os;
    os << (p.bf16() ? "bf16" : (p.int4() ? "int4" : "int8")) << " M=" << p.M
       << " N=" << p.N << " K=" << p.K << " pack_nr=" << p.pack_nr
       << " threads=" << p.threads;
    if (p.int4()) os << " gs=" << p.wei_group_size;
    return os.str();
}

inline nat::heuristic_params_t params(const std::string &text) {
    nat::native_config_t cfg;
    std::string why;
    EXPECT_TRUE(nat::parse_native_config(text, cfg, why))
            << text << ": " << why;
    return nat::apply_native_config(nat::heuristic_params_t {}, cfg);
}

/// The parameters of base with the keys overlay sets replacing its own.
inline nat::heuristic_params_t over(
        const std::string &base, const std::string &overlay) {
    nat::native_config_t a, b;
    std::string why;
    EXPECT_TRUE(nat::parse_native_config(base, a, why)) << base << ": " << why;
    EXPECT_TRUE(nat::parse_native_config(overlay, b, why))
            << overlay << ": " << why;
    nat::merge_native_config(a, b);
    return nat::apply_native_config(nat::heuristic_params_t {}, a);
}

/// Every rule switch at value.
inline std::string every_switch(const char *value) {
    std::string text;
    for (const std::string &s : native_brgemm_test::native_rule_switches())
        text += (text.empty() ? "" : ",") + s + "=" + value;
    return text;
}

/// Every rule switch off but the switch of rule.
inline std::string only(const std::string &rule) {
    std::string text;
    for (const std::string &s : native_brgemm_test::native_rule_switches())
        text += (text.empty() ? "" : ",") + s + (s == rule ? "=1" : "=0");
    return text;
}

inline bool has_isa() {
    const nat::UarchParams &u = nat::detect_uarch();
    return u.avx512bf16 && u.avx512vnni;
}

/// A cache hierarchy of 48 KiB L1, 1 MiB L2 and l3_mib MiB of L3 shared by
/// domain cores, of a machine without the items of a CPU's identity
/// (native_example_uarch).
inline nat::UarchParams caches(int l3_mib, int domain) {
    nat::UarchParams u = native_brgemm_test::native_example_uarch();
    u.l1d_bytes = 48 << 10;
    u.l2_bytes = 1 << 20;
    u.l3_domain_bytes = l3_mib << 20;
    u.family_l3_cores = 1;
    u.l3_domain_cores = domain;
    return u;
}

/// Counts checks and lists the first failures in full.
class report_t {
public:
    template <typename Describe>
    void check(bool ok, Describe &&describe) {
        ++checked_;
        if (ok) return;
        if (failed_++ < kListed) ADD_FAILURE() << describe();
    }
    void finish() const {
        EXPECT_EQ(failed_, 0u) << "of " << checked_ << " checks (at most "
                               << kListed << " listed above)";
    }

private:
    static constexpr size_t kListed = 20;
    size_t checked_ = 0;
    size_t failed_ = 0;
};

/// The plan fields a rule may decide, as a mask.
enum field_t : unsigned {
    kGrid = 1, ///< nr, mr, mb, m_blocks, n_tiles, threads
    kPass = 2, ///< kc, int8_pass_quads
    kGroups = 4, ///< col_groups, unit_tiles, domain_threads
    kScratch = 8, ///< scratch_floats
    kRowUnit = 16, ///< row_unit
    kBudget = 32, ///< int8_pass_budget
    kTraversal = 64, ///< traversal
    kSuperblock = 128, ///< sb_blocks
};

/// The fields in which a and b differ, as a mask; other fields that differ
/// set every bit above kSuperblock.
inline unsigned plan_fields(
        const nat::native_plan_t &a, const nat::native_plan_t &b) {
    unsigned m = 0;
    if (a.nr != b.nr || a.mr != b.mr || a.mb != b.mb || a.m_blocks != b.m_blocks
            || a.n_tiles != b.n_tiles || a.threads != b.threads)
        m |= kGrid;
    if (a.kc != b.kc || a.int8.pass_quads != b.int8.pass_quads) m |= kPass;
    if (a.col_groups != b.col_groups || a.unit_tiles != b.unit_tiles
            || a.domain_threads != b.domain_threads)
        m |= kGroups;
    if (a.scratch_floats != b.scratch_floats) m |= kScratch;
    if (a.row_unit != b.row_unit) m |= kRowUnit;
    if (a.int8.pass_budget != b.int8.pass_budget) m |= kBudget;
    if (a.traversal != b.traversal) m |= kTraversal;
    if (a.sb_blocks != b.sb_blocks) m |= kSuperblock;
    // The INT8 fields but the K pass and the budget, which have their bits.
    zendnnl::lowoha::matmul::native::native_int8_plan_t a8 = a.int8;
    a8.pass_quads = b.int8.pass_quads;
    a8.pass_budget = b.int8.pass_budget;
    if (!native_brgemm_test::same_int8_fields(a8, b.int8)
            || a.copy_block != b.copy_block || a.copy_par_min != b.copy_par_min
            || a.sources != b.sources)
        m |= ~0u << 8;
    return m;
}

inline bool same_plan(
        const nat::native_plan_t &a, const nat::native_plan_t &b) {
    return plan_fields(a, b) == 0;
}

struct shape_t {
    int N, K;
};

inline const shape_t kShapes[]
        = {{32, 64}, {96, 4097}, {256, 1536}, {1024, 1000}, {1536, 4096},
                {3072, 8192}, {5120, 32768}, {14336, 4096}, {28672, 4096}};
inline const int kMs[]
        = {1, 7, 8, 12, 24, 32, 64, 65, 128, 193, 1031, 3077, 4096, 8192};

} // namespace tuning_rules
} // namespace native_brgemm_test

#endif // MATMUL_NATIVE_NATIVE_TUNING_RULES_TEST_UTILS_HPP
