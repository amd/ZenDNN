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

#ifndef MATMUL_NATIVE_NATIVE_TUNING_PLAN_TEST_UTILS_HPP
#define MATMUL_NATIVE_NATIVE_TUNING_PLAN_TEST_UTILS_HPP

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
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/int8/native_int8_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_file.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"
#include "matmul_native/native_brgemm_test_utils.hpp"

// The plan tests' shapes, call variants, problems and plan checks.

namespace native_brgemm_test {
namespace tuning_plan {

namespace nat = zendnnl::lowoha::matmul::native;
using zendnnl::memory::data_type_t;
using epilogue_t = nat::native_epilogue_class_t;

inline constexpr data_type_t kF32 = data_type_t::f32;
inline constexpr data_type_t kBf16 = data_type_t::bf16;
inline constexpr data_type_t kS8 = data_type_t::s8;
inline constexpr data_type_t kU8 = data_type_t::u8;
inline constexpr nat::native_int8_scheme_t kPerGroup
        = nat::native_int8_scheme_t::per_group;

struct shape_t {
    int N, K;
};

/// (N, K) of dense transformer linear layers, output projections included.
inline const shape_t kModelShapes[] = {{64, 2560}, {64, 4096}, {96, 5120},
        {256, 1536}, {256, 2560}, {768, 768}, {768, 3072}, {1024, 1024},
        {1024, 4096}, {1536, 256}, {1536, 768}, {1536, 1536}, {1536, 2048},
        {1536, 4096}, {1536, 6144}, {1536, 12288}, {2048, 1536}, {2048, 2048},
        {2048, 2560}, {2048, 6144}, {2560, 256}, {2560, 768}, {2560, 1536},
        {2560, 2048}, {2560, 4096}, {2560, 9216}, {2560, 10240}, {3072, 768},
        {3072, 1024}, {3072, 2560}, {3072, 3072}, {3072, 8192}, {3840, 3840},
        {3840, 4096}, {3840, 6912}, {3840, 8192}, {3840, 15360}, {4096, 1536},
        {4096, 2048}, {4096, 2560}, {4096, 4096}, {4096, 6656}, {4096, 12288},
        {4096, 14336}, {4608, 1536}, {4608, 6656}, {5120, 1024}, {5120, 1536},
        {5120, 3072}, {5120, 4096}, {5120, 5120}, {5120, 6144}, {5120, 17408},
        {5120, 17920}, {5120, 32768}, {6144, 2560}, {6144, 4096}, {6144, 5120},
        {6656, 4096}, {6656, 19968}, {7680, 5120}, {8192, 1024}, {8192, 3840},
        {8960, 1536}, {9216, 3840}, {10240, 2560}, {10240, 4096}, {10752, 2560},
        {12288, 1536}, {12288, 2048}, {12288, 2560}, {12288, 4096},
        {14336, 5120}, {16384, 3072}, {16384, 5120}, {18432, 2560},
        {20480, 2560}, {24576, 1536}, {24576, 4096}, {28672, 4096},
        {30720, 3840}, {34816, 5120}, {35840, 5120}, {39936, 6656},
        {65536, 5120}, {100352, 5120}, {128256, 4096}, {131072, 5120},
        {151936, 2048}, {151936, 4096}, {200064, 3072}, {202048, 6656},
        {248320, 2560}, {248320, 4096}, {248320, 5120}, {262144, 1536},
        {262144, 2560}, {262144, 3840}};

/// The model shapes plus narrow outputs at short, odd and long K.
inline std::vector<shape_t> grid_shapes() {
    std::vector<shape_t> v(std::begin(kModelShapes), std::end(kModelShapes));
    for (int N : {32, 64, 96, 128, 160, 192, 224, 256, 384, 512})
        for (int K : {1, 7, 64, 1000, 4097})
            v.push_back({N, K});
    return v;
}

inline std::vector<int> grid_ms() {
    std::vector<int> v;
    for (int m = 1; m <= 16; ++m)
        v.push_back(m);
    for (int m : {24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024, 2048, 4096,
                 8192})
        v.push_back(m);
    return v;
}

inline const int kThreads[] = {1, 8, 24, 32, 64, 96, 128, 192, 256};

/// Call properties the built-in plan does not read, cycled over the grid.
struct variant_t {
    data_type_t src, dst;
    bool trans_a, dynamic, has_bias;
    epilogue_t epilogue;
    nat::native_int8_scheme_t scheme = nat::native_int8_scheme_t::per_channel;
};

inline const variant_t kBf16Variants[] = {
        {kBf16, kBf16, false, false, false, epilogue_t::store},
        {kBf16, kF32, false, false, true, epilogue_t::bias},
        {kBf16, kBf16, true, false, false, epilogue_t::postops},
        {kBf16, kBf16, false, false, true, epilogue_t::gated},
};

inline const variant_t kInt8Variants[] = {
        {kBf16, kBf16, false, true, false, epilogue_t::store},
        {kU8, kF32, false, false, true, epilogue_t::store},
        {kS8, kBf16, true, false, false, epilogue_t::postops},
        {kF32, kBf16, false, true, true, epilogue_t::gated},
        {kS8, kS8, false, false, false, epilogue_t::postops},
        {kU8, kBf16, false, false, true, epilogue_t::bias},
        {kBf16, kBf16, false, true, false, epilogue_t::store, kPerGroup},
        {kS8, kF32, false, false, false, epilogue_t::store, kPerGroup},
};

inline nat::native_problem_t make_problem(int M, int N, int K, int pack_nr,
        int threads, bool bf16, size_t variant) {
    const variant_t &v = bf16
            ? kBf16Variants[variant % std::size(kBf16Variants)]
            : kInt8Variants[variant % std::size(kInt8Variants)];
    nat::native_problem_t p;
    p.M = M;
    p.N = N;
    p.K = K;
    p.pack_nr = pack_nr;
    p.threads = threads;
    p.src_dt = v.src;
    p.wei_dt = bf16 ? kBf16 : kS8;
    p.dst_dt = v.dst;
    p.trans_a = v.trans_a;
    p.dynamic_quant = v.dynamic;
    p.has_bias = v.has_bias;
    p.epilogue = v.epilogue;
    p.int8_scheme = v.scheme;
    return p;
}

inline std::string describe(const nat::native_problem_t &p) {
    std::ostringstream os;
    os << (p.bf16() ? "bf16" : "int8") << " M=" << p.M << " N=" << p.N
       << " K=" << p.K << " pack_nr=" << p.pack_nr << " threads=" << p.threads
       << " src=" << static_cast<int>(p.src_dt)
       << " dst=" << static_cast<int>(p.dst_dt) << " trans_a=" << p.trans_a
       << " epilogue=" << static_cast<int>(p.epilogue);
    return os.str();
}

/// The first field in which two plans differ, or nullptr.
inline const char *plan_diff(
        const nat::native_plan_t &a, const nat::native_plan_t &b) {
    if (a.nr != b.nr) return "nr";
    if (a.mr != b.mr) return "mr";
    if (a.mb != b.mb) return "mb";
    if (a.m_blocks != b.m_blocks) return "m_blocks";
    if (a.n_tiles != b.n_tiles) return "n_tiles";
    if (a.kc != b.kc) return "kc";
    if (a.threads != b.threads) return "threads";
    if (a.col_groups != b.col_groups) return "col_groups";
    if (a.unit_tiles != b.unit_tiles) return "unit_tiles";
    if (a.domain_threads != b.domain_threads) return "domain_threads";
    if (a.row_unit != b.row_unit) return "row_unit";
    if (a.traversal != b.traversal) return "traversal";
    if (a.scratch_floats != b.scratch_floats) return "scratch_floats";
    if (a.int8.rows_nv1 != b.int8.rows_nv1) return "int8_rows_nv1";
    if (a.int8.rows_nv2 != b.int8.rows_nv2) return "int8_rows_nv2";
    if (a.int8.cw_mask != b.int8.cw_mask) return "int8_cw_mask";
    if (a.int8.wide_rows != b.int8.wide_rows) return "int8_wide_rows";
    if (a.int8.src_u8 != b.int8.src_u8) return "int8_src_u8";
    if (a.int8.pass_budget != b.int8.pass_budget) return "int8_pass_budget";
    if (a.int8.pass_quads != b.int8.pass_quads) return "int8_pass_quads";
    if (a.int8.direct_store != b.int8.direct_store) return "int8_direct_store";
    if (a.int8.bias_in_dequant != b.int8.bias_in_dequant)
        return "int8_bias_in_dequant";
    if (a.int8.dq != b.int8.dq) return "int8_dq";
    if (a.copy_block != b.copy_block) return "copy_block";
    if (a.copy_par_min != b.copy_par_min) return "copy_par_min";
    if (a.sources != b.sources) return "sources";
    if (a.rules_entry != b.rules_entry) return "rules_entry";
    if (a.table_entry != b.table_entry) return "table_entry";
    if (a.override_entry != b.override_entry) return "override_entry";
    return nullptr;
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

/// The parameters with every rule switch off.
inline nat::heuristic_params_t rules_off() {
    nat::native_config_t cfg;
    std::string why;
    EXPECT_TRUE(nat::parse_native_config(
            native_brgemm_test::kNativeRulesOff, cfg, why))
            << why;
    return nat::apply_native_config(nat::heuristic_params_t {}, cfg);
}

} // namespace tuning_plan
} // namespace native_brgemm_test

#endif // MATMUL_NATIVE_NATIVE_TUNING_PLAN_TEST_UTILS_HPP
