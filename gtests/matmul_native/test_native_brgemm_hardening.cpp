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

// Edge cases of the native BRGEMM that must neither crash nor return wrong
// results: plans for every statically legal pin, partitions of unvalidated
// plans, malformed tuning files, weight buffers rewritten in place that are
// later overwritten, read through overlapping views or reached by calls
// selecting other algorithms, INT8 zero points and dynamic quantization
// settings at the edges of what the INT8 tile computes exactly, the rounding of
// the epilogue and special values on the BF16 path, the OpenMP team of a call,
// weight packs that must not hold up the lookups of other weights, and a bias
// read in its own type at the tile.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <omp.h>
#include <xmmintrin.h>

#if defined(__linux__)
#include <unistd.h>
#include <sys/mman.h>
#endif

#include "gtest_utils.hpp"
#include "lowoha_operators/common/omp_thread_control.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_tile.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/bf16/bf16_brgemm_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_brgemm_looper.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_partition.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_file.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_keys.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_epilogue.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_pack.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_weight_cache.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_weight_view.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"
#include "lowoha_operators/matmul/matmul_native/native_matmul.hpp"
#include "native_brgemm_test_utils.hpp"

namespace {

namespace nat = zendnnl::lowoha::matmul::native;
namespace nt = native_brgemm_test;
using zendnnl::error_handling::status_t;
using zendnnl::memory::data_type_t;

constexpr data_type_t kBf16 = data_type_t::bf16;
constexpr data_type_t kS8 = data_type_t::s8;

nat::native_problem_t problem(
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

class NativeBrgemmHardeningPlan : public ::testing::Test {
protected:
    void SetUp() override {
        const nat::UarchParams &u = nat::detect_uarch();
        if (!u.avx512bf16 || !u.avx512vnni)
            GTEST_SKIP() << "needs AVX512-BF16 and AVX512-VNNI";
    }
};

// A row-group plan of more column groups than the team runs as a slice
// partition and still covers every tile once.
TEST(NativeBrgemmHardeningPartition, ColGroupsAboveTheTeamRunsSlice) {
    nat::native_plan_t plan;
    plan.nr = 32;
    plan.mr = 12;
    plan.mb = 24;
    plan.m_blocks = 5;
    plan.n_tiles = 8;
    plan.threads = 2;
    plan.col_groups = 4;
    plan.row_unit = 12;
    const int M = 100;
    const nat::native_partition_t part(plan, M, 0, plan.n_tiles);
    EXPECT_EQ(part.kind(2), nat::native_partition_kind_t::slice);
    std::vector<int> cover(static_cast<size_t>(M) * plan.n_tiles, 0);
    for (int w = 0; w < 2; ++w)
        part.for_each(w, 2, [&](const nat::native_work_unit_t &u) {
            for (int r = u.m0; r < u.m0 + u.rows; ++r)
                ++cover[static_cast<size_t>(r) * plan.n_tiles + u.n0 / plan.nr];
        });
    EXPECT_TRUE(std::all_of(
            cover.begin(), cover.end(), [](int c) { return c == 1; }));
}

const char kTuningHead[]
        = R"({"format": "zendnnl-native-brgemm-tuning", "version": 2, )";

/// The sources of a tuning file of the given text, on this CPU.
nat::native_tuning_sources_t load_text(const std::string &text) {
    const nt::temp_file_t file("hardening.json", text);
    return nat::load_native_tuning_file(file.path(), nat::native_hw());
}

// Nesting far past the limit, anywhere in the file, makes the whole file
// ignored before it is parsed.
TEST(NativeBrgemmHardeningTuningFile, DeeplyNestedFileIsIgnored) {
    const std::string deep
            = std::string(100000, '[') + std::string(100000, ']');
    const std::string head = kTuningHead;
    const std::string files[] = {
            head + R"("entries": [{"match": {"m": )" + deep + "}}]}",
            head + R"("entries": [{"config": {"nr": )" + deep + "}}]}",
            head + R"("hardware": {"isa": )" + deep + "}}",
            head + R"("rules": {"kind": "ordered", "list": [{"when": )" + deep
                    + R"(, "config": {"nr": 32}}]}})",
    };
    for (size_t i = 0; i < std::size(files); ++i) {
        const nat::native_tuning_sources_t s = load_text(files[i]);
        EXPECT_EQ(s.table, nullptr) << "file " << i;
        EXPECT_EQ(s.rules, nullptr) << "file " << i;
    }
    // Brackets inside a string do not nest.
    const std::string in_string = head + R"("entries": [{"id": ")"
            + std::string(1000, '[')
            + R"(", "match": {"n": 64}, "config": {"nr": 32}}]})";
    const nat::native_tuning_sources_t s = load_text(in_string);
    EXPECT_NE(s.table, nullptr);
}

// A file with more values than the loader keeps a parsed document of is
// ignored before it is parsed, whatever its size in bytes.
TEST(NativeBrgemmHardeningTuningFile, FileWithTooManyValuesIsIgnored) {
    std::string many;
    many.reserve(3 << 21);
    for (size_t i = 0; i < (size_t {1} << 21) + 8; ++i)
        many += "{},";
    many += "{}";
    const nat::native_tuning_sources_t s = load_text(
            std::string(kTuningHead) + R"("entries": [)" + many + "]}");
    EXPECT_EQ(s.table, nullptr);
    EXPECT_EQ(s.rules, nullptr);
}

// A nested value an entry cannot use drops that entry only, and the warning
// names its size instead of printing it.
TEST(NativeBrgemmHardeningTuningFile, NestedBadValueDropsOnlyItsEntry) {
    const std::string nested = std::string(100, '[') + std::string(100, ']');
    const std::string text = std::string(kTuningHead) + R"("entries": [)"
            + R"({"match": {"m": )" + nested + R"(}, "config": {"nr": 32}},)"
            + R"({"config": {"mb": )" + nested + R"(}},)"
            + R"({"match": {"n": 64}, "config": {"nr": 32}}]})";
    ::testing::internal::CaptureStdout();
    const nat::native_tuning_sources_t s = load_text(text);
    const std::string log = ::testing::internal::GetCapturedStdout();
    ASSERT_NE(s.table, nullptr);
    nat::native_problem_t p = problem(8, 64, 64, 32, 8, true);
    const nat::native_config_entry_t *e = s.table->lookup(p);
    ASSERT_NE(e, nullptr);
    EXPECT_NE(e->label.find(" entry 2"), std::string::npos) << e->label;
    if (zendnnl::error_handling::apilog_warning_enabled()) {
        EXPECT_NE(log.find("<array of 1>"), std::string::npos) << log;
        EXPECT_EQ(log.find("[[[["), std::string::npos) << log;
    }
}

/// The table source of a tuning file with the given entries and rules.
nat::native_tuning_sources_t tuning_sources(
        const std::string &entries, const std::string &rules = "") {
    std::string text
            = std::string(kTuningHead) + R"("entries": [)" + entries + "]";
    if (!rules.empty()) text += R"(, "rules": )" + rules;
    return load_text(text + "}");
}

// Both layers are legal alone and illegal together: the higher layer stays
// and the lower one is dropped.
TEST_F(NativeBrgemmHardeningPlan, HigherLayerWinsWhenBothLegalAlone) {
    const nat::UarchParams &u = nat::detect_uarch();
    const nat::native_problem_t p = problem(256, 4096, 4096, 32, 8, true);
    {
        nat::native_tuning_sources_t t
                = tuning_sources(R"({"config": {"nr": 16}})");
        ASSERT_NE(t.table, nullptr);
        const nat::native_planner_t planner(u,
                nat::make_native_override_source("mr=12"), std::move(t.table),
                nullptr);
        const nat::native_plan_t q = planner.plan(p);
        EXPECT_EQ(nat::validate_native_plan(q, p), nullptr);
        EXPECT_EQ(nat::native_plan_source_names(q), "override");
        EXPECT_EQ(q.mr, 12);
        EXPECT_EQ(q.nr, 32);
        EXPECT_EQ(q.table_entry, nullptr);
        EXPECT_EQ(nat::native_plan_config_text(q), "mr=12");
    }
    {
        nat::native_tuning_sources_t t = tuning_sources(
                R"({"config": {"mr": 12}})",
                R"({"kind": "ordered", "list": [{"config": {"nr": 16}}]})");
        ASSERT_NE(t.table, nullptr);
        ASSERT_NE(t.rules, nullptr);
        const nat::native_planner_t planner(
                u, nullptr, std::move(t.table), std::move(t.rules));
        const nat::native_plan_t q = planner.plan(p);
        EXPECT_EQ(nat::native_plan_source_names(q), "table");
        EXPECT_EQ(q.mr, 12);
        EXPECT_EQ(q.rules_entry, nullptr);
    }
}

// schedule and col_groups merge as one key, and the merged config text of a
// plan parses back.
TEST_F(NativeBrgemmHardeningPlan, ScheduleAndColGroupsMergeAsOneKey) {
    const nat::UarchParams &u = nat::detect_uarch();
    const nat::native_problem_t p = problem(256, 4096, 4096, 32, 8, true);
    struct case_t {
        const char *override_text;
        const char *table_config;
        int col_groups;
    };
    for (const case_t &c : {
                 case_t {"schedule=slice", R"({"col_groups": 2})", 0},
                 case_t {"col_groups=2", R"({"schedule": "slice"})", 2},
                 case_t {"schedule=row_groups", R"({"col_groups": 0})", -1}}) {
        SCOPED_TRACE(c.override_text);
        nat::native_tuning_sources_t t = tuning_sources(
                std::string(R"({"config": )") + c.table_config + "}");
        ASSERT_NE(t.table, nullptr);
        const nat::native_planner_t planner(u,
                nat::make_native_override_source(c.override_text),
                std::move(t.table), nullptr);
        const nat::native_plan_t q = planner.plan(p);
        EXPECT_EQ(nat::validate_native_plan(q, p), nullptr);
        if (c.col_groups >= 0)
            EXPECT_EQ(q.col_groups, c.col_groups);
        else
            EXPECT_GT(q.col_groups, 0);
        const std::string text = nat::native_plan_config_text(q);
        nat::native_config_t back;
        std::string why;
        EXPECT_TRUE(nat::parse_native_config(text, back, why))
                << text << ": " << why;
    }
}

// A pinned BF16 mr above the narrow kernels' rows keeps the tile width those
// rows have kernels at, instead of dropping the layer.
TEST_F(NativeBrgemmHardeningPlan, PinnedTallMrStopsNarrowing) {
    const nat::UarchParams &u = nat::detect_uarch();
    const nat::native_problem_t p = problem(8, 256, 512, 32, 32, true);
    EXPECT_EQ(nat::heuristic_plan(p, u, nat::heuristic_params_t {}).nr, 16);
    const nat::native_planner_t planner(
            u, nat::make_native_override_source("mr=12"), nullptr, nullptr);
    const nat::native_plan_t q = planner.plan(p);
    EXPECT_EQ(nat::validate_native_plan(q, p), nullptr);
    EXPECT_EQ(nat::native_plan_source_names(q), "override");
    EXPECT_EQ(q.mr, 12);
    EXPECT_EQ(q.nr, 32);
}

// ── Weight buffers rewritten in place ────────────────────────────────────

/// A bf16 [K, N] (or [N, K] when trans_b) weight call into an f32 dst.
struct bf16_dense_t {
    int M, N, K;
    bool trans_b = false;
    nt::buffer_t src;
    std::vector<float> dst;

    bf16_dense_t(int m, int n, int k, bool tb) : M(m), N(n), K(k), trans_b(tb) {
        src = nt::random_buffer(kBf16, static_cast<size_t>(M) * K, 11, -1, 1);
        dst.assign(static_cast<size_t>(M) * N, -777.0f);
    }
    nt::call_t call(const void *wei, int32_t wc, matmul_algo_t algo) {
        nt::call_t c;
        c.M = M;
        c.N = N;
        c.K = K;
        c.transB = trans_b;
        c.src = src.get();
        c.wei = wei;
        c.dst = dst.data();
        c.params.dtypes.src = kBf16;
        c.params.dtypes.wei = kBf16;
        c.params.dtypes.dst = data_type_t::f32;
        c.params.num_threads = 8;
        c.params.weight_cache_type = wc;
        c.params.lowoha_algo = algo;
        return c;
    }
    /// dst against x * w computed here from the raw weight w.
    ::testing::AssertionResult matches(const nt::buffer_t &w) const {
        size_t bad = 0;
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double ref = 0;
                for (int k = 0; k < K; ++k) {
                    const size_t wi = trans_b ? static_cast<size_t>(n) * K + k
                                              : static_cast<size_t>(k) * N + n;
                    ref += static_cast<double>(nt::load_f32(src.get(), kBf16,
                                   static_cast<size_t>(m) * K + k))
                            * nt::load_f32(w.get(), kBf16, wi);
                }
                const float got = dst[static_cast<size_t>(m) * N + n];
                if (!(std::fabs(got - ref) <= 1e-2 + 1e-2 * std::fabs(ref)))
                    ++bad;
            }
        if (bad == 0) return ::testing::AssertionSuccess();
        return ::testing::AssertionFailure()
                << bad << " of " << M * N << " outputs differ from x * w";
    }
};

using zendnnl::common::matmul_algo_t;

class NativeBrgemmHardeningInPlace : public ::testing::Test {
protected:
    void SetUp() override {
        if (!nat::detect_uarch().avx512bf16)
            GTEST_SKIP() << "needs AVX512-BF16";
        ::reset_grp_matmul_caches();
        cache_ = std::make_unique<WeightCacheGuard>(2);
    }
    void TearDown() override {
        algo_.reset();
        cache_.reset();
        ::reset_grp_matmul_caches();
    }
    void pin(matmul_algo_t algo) {
        algo_.reset();
        algo_ = std::make_unique<nt::algo_pin_t>(algo);
    }

private:
    std::unique_ptr<WeightCacheGuard> cache_;
    std::unique_ptr<nt::algo_pin_t> algo_;
};

nt::buffer_t raw_bf16(size_t n, uint32_t seed) {
    return nt::random_buffer(kBf16, n, seed, -1.0f, 1.0f);
}

nt::buffer_t copy_buffer(const nt::buffer_t &b) {
    nt::buffer_t c = nt::make_buffer(b.bytes);
    std::memcpy(c.get(), b.get(), b.bytes);
    return c;
}

// A buffer rewritten in place and then overwritten with another raw weight
// (a reload, or the memory freed and reused) is read as that raw weight.
TEST_F(NativeBrgemmHardeningInPlace, OverwrittenImageIsReadAsRaw) {
    pin(matmul_algo_t::native_brgemm_blocked);
    for (bool trans_b : {false, true}) {
        SCOPED_TRACE(trans_b ? "transB" : "no transB");
        bf16_dense_t d(4, 64, 64, trans_b);
        const nt::buffer_t a = raw_bf16(64 * 64, 21);
        const nt::buffer_t b = raw_bf16(64 * 64, 22);
        nt::buffer_t w = copy_buffer(a);
        ASSERT_EQ(nt::run_matmul(d.call(w.get(), 2, matmul_algo_t::none)),
                status_t::success);
        EXPECT_TRUE(d.matches(a));
        ASSERT_TRUE(nat::native_weight_packed_in_place(w.get(), w.bytes));
        std::memcpy(w.get(), b.get(), b.bytes);
        EXPECT_FALSE(nat::native_weight_packed_in_place(w.get(), w.bytes));
        ASSERT_EQ(nt::run_matmul(d.call(w.get(), 2, matmul_algo_t::none)),
                status_t::success);
        EXPECT_EQ(nt::native_layouts(w.get()), 1u) << "the image of b";
        EXPECT_TRUE(d.matches(b));
        // Rewritten again, for b.
        EXPECT_TRUE(nat::native_weight_packed_in_place(w.get(), w.bytes));
        ASSERT_EQ(nt::run_matmul(d.call(w.get(), 2, matmul_algo_t::none)),
                status_t::success);
        EXPECT_TRUE(d.matches(b));
    }
}

// A request that starts below an image and reads into it fails instead of
// reading the image bytes as raw weight.
TEST_F(NativeBrgemmHardeningInPlace, ViewReadingIntoImageFails) {
    pin(matmul_algo_t::native_brgemm_blocked);
    const int K = 64;
    const nt::buffer_t raw = raw_bf16(2 * 64 * K, 31);
    nt::buffer_t w = copy_buffer(raw);
    bf16_dense_t upper(4, 64, K, true);
    const void *upper_w = w.as<uint16_t>() + 64 * K;
    ASSERT_EQ(nt::run_matmul(upper.call(upper_w, 2, matmul_algo_t::none)),
            status_t::success);
    ASSERT_TRUE(nat::native_weight_packed_in_place(
            upper_w, w.bytes - 64 * K * sizeof(uint16_t)));
    bf16_dense_t whole(4, 128, K, true);
    EXPECT_NE(nt::run_matmul(whole.call(w.get(), 2, matmul_algo_t::none)),
            status_t::success);
    EXPECT_TRUE(std::all_of(whole.dst.begin(), whole.dst.end(),
            [](float v) { return v == -777.0f; }));
}

// Selecting the native BRGEMM per call never rewrites the buffer: other
// calls on it may take other routes.
TEST_F(NativeBrgemmHardeningInPlace, PerCallSelectionNeverRewritesInPlace) {
    pin(matmul_algo_t::none);
    bf16_dense_t d(4, 64, 64, false);
    const nt::buffer_t a = raw_bf16(64 * 64, 41);
    nt::buffer_t w = copy_buffer(a);
    ASSERT_EQ(nt::run_matmul(
                      d.call(w.get(), 2, matmul_algo_t::native_brgemm_blocked)),
            status_t::success);
    EXPECT_EQ(nt::native_layouts(w.get()), 1u) << "one layout, cached";
    EXPECT_TRUE(d.matches(a));
    EXPECT_FALSE(nat::native_weight_packed_in_place(w.get(), w.bytes));
    EXPECT_EQ(std::memcmp(w.get(), a.get(), a.bytes), 0);
}

// Under ALGO 3, an explicit non-native algorithm must not reinterpret a
// native in-place image as raw input.  It fails closed and leaves dst and the
// image untouched.
TEST_F(NativeBrgemmHardeningInPlace, OtherAlgorithmOnImageFailsClosed) {
    pin(matmul_algo_t::native_brgemm_blocked);
    bf16_dense_t d(4, 64, 64, false);
    const nt::buffer_t a = raw_bf16(64 * 64, 51);
    nt::buffer_t w = copy_buffer(a);
    ASSERT_EQ(nt::run_matmul(d.call(w.get(), 2, matmul_algo_t::none)),
            status_t::success);
    ASSERT_TRUE(nat::native_weight_packed_in_place(w.get(), w.bytes));
    for (matmul_algo_t other :
            {matmul_algo_t::aocl_dlp_blocked, matmul_algo_t::onednn_blocked}) {
        SCOPED_TRACE(static_cast<int>(other));
        std::fill(d.dst.begin(), d.dst.end(), -777.0f);
        EXPECT_EQ(nt::run_matmul(d.call(w.get(), 2, other)), status_t::failure);
        EXPECT_TRUE(std::all_of(d.dst.begin(), d.dst.end(),
                [](float v) { return v == -777.0f; }));
        EXPECT_TRUE(nat::native_weight_packed_in_place(w.get(), w.bytes));
    }
}

// ── INT8 zero points and dynamic quantization ────────────────────────────

using quant_t
        = zendnnl::lowoha::matmul::matmul_quantization_params_t::matmul_quant_t;

void set_quant(quant_t &q, const void *buff, data_type_t dt,
        std::vector<int64_t> dims) {
    q.buff = buff;
    q.dt = dt;
    q.dims = std::move(dims);
}

nat::GemmDescriptor int8_desc(int M, int N, int K, data_type_t src) {
    nat::GemmDescriptor d;
    d.M = M;
    d.N = N;
    d.K = K;
    d.lda = K;
    d.ldb = N;
    d.ldc = N;
    d.src_dt = src;
    d.wei_dt = kS8;
    d.dst_dt = data_type_t::f32;
    d.num_threads = 4;
    return d;
}

zendnnl::lowoha::matmul::matmul_params int8_params(data_type_t src) {
    zendnnl::lowoha::matmul::matmul_params p;
    p.dtypes.src = src;
    p.dtypes.wei = kS8;
    p.dtypes.dst = data_type_t::f32;
    p.num_threads = 4;
    return p;
}

class NativeBrgemmHardeningInt8 : public ::testing::Test {
protected:
    void SetUp() override {
        if (!nat::detect_uarch().avx512vnni)
            GTEST_SKIP() << "needs AVX512-VNNI";
    }
};

/// x * w through native_brgemm_execute over a raw s8 [K, N] weight, packed
/// for the call (a cached layout is keyed by the weight's address, which a
/// later buffer can reuse).
status_t run_int8(const nat::GemmDescriptor &desc, const void *src,
        const void *wei, float *dst,
        zendnnl::lowoha::matmul::matmul_params &params) {
    nat::native_weight_ref_t ref;
    ref.weight = wei;
    ref.pack_nr = 32;
    ref.weight_cache_mode = 0;
    return nat::native_brgemm_execute(desc, ref, src, dst, nullptr, params);
}

// Zero points outside the source type's range, at depths where the int32
// zero-point term would wrap: the result is sum over K of (a - zp) * w,
// rounded once.
TEST_F(NativeBrgemmHardeningInt8, LargeZeroPointsAreExact) {
    struct case_t {
        data_type_t src, zp_dt;
        int32_t zp;
        int K;
    };
    const case_t cases[] = {
            {data_type_t::u8, data_type_t::s32, 300, 256},
            {data_type_t::u8, data_type_t::s32, 100000, 4096},
            {data_type_t::u8, data_type_t::s32, -5, 8192},
            {data_type_t::u8, kS8, -128, 8192},
            {kS8, data_type_t::s32, 128, 8192},
            {kS8, data_type_t::s32, -70000, 4096},
            {kS8, data_type_t::u8, 255, 8192},
    };
    const int M = 2, N = 32;
    for (const case_t &c : cases) {
        SCOPED_TRACE("src " + std::to_string(static_cast<int>(c.src)) + " zp "
                + std::to_string(c.zp) + " K " + std::to_string(c.K));
        const bool sgn = c.src == kS8;
        const nt::buffer_t src
                = nt::random_buffer(c.src, static_cast<size_t>(M) * c.K, 71,
                        sgn ? -128 : 0, sgn ? 127 : 255);
        const nt::buffer_t wei = nt::random_buffer(
                kS8, static_cast<size_t>(c.K) * N, 72, -127, 127);
        const int8_t zp8 = static_cast<int8_t>(c.zp);
        const uint8_t zpu8 = static_cast<uint8_t>(c.zp);
        const void *zp = c.zp_dt == data_type_t::s32
                ? static_cast<const void *>(&c.zp)
                : c.zp_dt == kS8 ? static_cast<const void *>(&zp8)
                                 : static_cast<const void *>(&zpu8);
        auto params = int8_params(c.src);
        set_quant(params.quant_params.src_zp, zp, c.zp_dt, {1, 1});
        std::vector<float> dst(static_cast<size_t>(M) * N, -1.0f);
        ASSERT_EQ(run_int8(int8_desc(M, N, c.K, c.src), src.get(), wei.get(),
                          dst.data(), params),
                status_t::success);
        size_t bad = 0;
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                int64_t ref = 0;
                for (int k = 0; k < c.K; ++k) {
                    const size_t idx = static_cast<size_t>(m) * c.K + k;
                    const int64_t a = sgn ? src.as<int8_t>()[idx]
                                          : src.as<uint8_t>()[idx];
                    ref += (a - c.zp)
                            * wei.as<int8_t>()[static_cast<size_t>(k) * N + n];
                }
                bad += dst[static_cast<size_t>(m) * N + n]
                        != static_cast<float>(ref);
            }
        EXPECT_EQ(bad, 0u);
    }
}

// Asymmetric dynamic quantization of rows whose values exclude 0 puts the
// zero point far outside the byte range; the result stays exact.
TEST_F(NativeBrgemmHardeningInt8, AsymmetricRowsOutsideTheByteRangeAreExact) {
    const int M = 2, N = 32, K = 8192;
    std::vector<uint16_t> src(static_cast<size_t>(M) * K);
    nt::store_f32(src.data(), kBf16, 0, 10.0f);
    std::fill(src.begin(), src.end(), src[0]);
    const std::vector<int8_t> wei(static_cast<size_t>(K) * N, 127);
    std::vector<float> scale(M);
    std::vector<int32_t> zp(M);
    auto params = int8_params(kBf16);
    params.dynamic_quant = true;
    params.dtypes.compute = data_type_t::u8;
    set_quant(params.quant_params.src_scale, scale.data(), data_type_t::f32,
            {M, 1});
    set_quant(params.quant_params.src_zp, zp.data(), data_type_t::s32, {M, 1});
    std::vector<float> dst(static_cast<size_t>(M) * N, -1.0f);
    ASSERT_EQ(run_int8(int8_desc(M, N, K, kBf16), src.data(), wei.data(),
                      dst.data(), params),
            status_t::success);
    EXPECT_LT(zp[0], -255) << "the zero point the quantizer gave";
    const double want = 10.0 * 127 * K;
    for (const float v : dst)
        EXPECT_NEAR(v, want, want * 1e-5);
}

// Dynamic settings the shared quantizer does not take are turned away
// before any work instead of failing the call.
TEST_F(NativeBrgemmHardeningInt8, DynamicSettingsTheQuantizerRejectsDecline) {
    const int M = 4;
    std::vector<float> scale(M);
    std::vector<int32_t> zp32(M);
    std::vector<int8_t> zp8(M);
    struct case_t {
        const char *name;
        data_type_t compute, scale_dt, zp_dt;
        std::vector<int64_t> dims;
        bool served;
    };
    const case_t cases[] = {
            {"per-token {M, 1}", kS8, data_type_t::f32, data_type_t::none,
                    {M, 1}, true},
            {"per-tensor", kS8, data_type_t::f32, data_type_t::none, {1, 1},
                    true},
            {"1-D {M}", kS8, data_type_t::f32, data_type_t::none, {M}, false},
            {"s32 scale", kS8, data_type_t::s32, data_type_t::none, {M, 1},
                    false},
            {"u8 with s32 zero point", data_type_t::u8, data_type_t::f32,
                    data_type_t::s32, {M, 1}, true},
            {"u8 with s8 zero point", data_type_t::u8, data_type_t::f32, kS8,
                    {M, 1}, false},
    };
    for (const case_t &c : cases) {
        SCOPED_TRACE(c.name);
        auto params = int8_params(kBf16);
        params.dynamic_quant = true;
        params.dtypes.compute = c.compute;
        set_quant(params.quant_params.src_scale, scale.data(), c.scale_dt,
                c.dims);
        if (c.zp_dt != data_type_t::none)
            set_quant(params.quant_params.src_zp,
                    c.zp_dt == data_type_t::s32
                            ? static_cast<const void *>(zp32.data())
                            : static_cast<const void *>(zp8.data()),
                    c.zp_dt, c.dims);
        const nat::GemmDescriptor desc = int8_desc(M, 64, 128, kBf16);
        EXPECT_EQ(nat::check_int8_call(desc, params,
                          nat::decide_int8_call(desc, params, nullptr)),
                c.served ? status_t::success : status_t::unimplemented);
    }
}

// A source that is already u8 keeps its zero point when dynamic_quant is
// set: the flag only concerns bf16 / f32 sources.  Both runs give the sum
// over K of (a - zp) * w, exact in f32 at this depth.
TEST_F(NativeBrgemmHardeningInt8, QuantizedSourceKeepsItsZeroPoint) {
    const int M = 5, N = 64, K = 128;
    const int32_t zp = 7;
    const nt::buffer_t src = nt::random_buffer(
            data_type_t::u8, static_cast<size_t>(M) * K, 81, 0, 255);
    const nt::buffer_t wei
            = nt::random_buffer(kS8, static_cast<size_t>(K) * N, 82, -127, 127);
    std::vector<float> plain(static_cast<size_t>(M) * N, -1.0f);
    std::vector<float> flagged(plain.size(), -2.0f);
    for (bool dynamic : {false, true}) {
        auto params = int8_params(data_type_t::u8);
        params.dynamic_quant = dynamic;
        set_quant(params.quant_params.src_zp, &zp, data_type_t::s32, {1, 1});
        ASSERT_EQ(run_int8(int8_desc(M, N, K, data_type_t::u8), src.get(),
                          wei.get(), dynamic ? flagged.data() : plain.data(),
                          params),
                status_t::success);
    }
    EXPECT_EQ(std::memcmp(plain.data(), flagged.data(),
                      plain.size() * sizeof(float)),
            0);
    size_t bad = 0;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            int64_t ref = 0;
            for (int k = 0; k < K; ++k)
                ref += (src.as<uint8_t>()[static_cast<size_t>(m) * K + k] - zp)
                        * wei.as<int8_t>()[static_cast<size_t>(k) * N + n];
            bad += flagged[static_cast<size_t>(m) * N + n]
                    != static_cast<float>(ref);
        }
    EXPECT_EQ(bad, 0u) << "elements other than the integer reference";
}

// ── Epilogue rounding and special values ─────────────────────────────────

float from_bits(uint32_t b) {
    float f;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

uint32_t bits_of(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

bool bf16_is_nan(uint16_t b) {
    return (b & 0x7F80u) == 0x7F80u && (b & 0x007Fu) != 0;
}

class NativeBrgemmHardeningEpilogue : public ::testing::Test {
protected:
    void SetUp() override {
        if (!nat::detect_uarch().avx512bf16)
            GTEST_SKIP() << "needs AVX512-BF16";
    }
};

/// One row of 16 columns of a BF16 call's epilogue into dst.
status_t epilogue_row(float alpha, float beta, data_type_t dst_dt, void *dst,
        float *acc, nat::native_epilogue_t &ep) {
    nat::GemmDescriptor d;
    d.M = 1;
    d.N = 16;
    d.K = 16;
    d.ldc = 16;
    d.alpha = alpha;
    d.beta = beta;
    d.src_dt = kBf16;
    d.wei_dt = kBf16;
    d.dst_dt = dst_dt;
    zendnnl::lowoha::matmul::matmul_params params;
    const status_t st
            = nat::prepare_epilogue(d, params, nullptr, dst, false, ep);
    if (st == status_t::success)
        nat::apply_epilogue_tile(ep, acc, 16, 0, 1, 0, 16);
    return st;
}

// beta * dst is rounded before it is added, as the reference does: an input
// pair whose fused and unfused results differ in the last bit.
TEST_F(NativeBrgemmHardeningEpilogue, BetaRoundsLikeTheReference) {
    const float acc0 = -0x1.9700fcp-1f, dst0 = -0x1.e03e74p+0f, beta = 1.5f;
    volatile float product = dst0 * beta;
    volatile float want = acc0 + product;
    ASSERT_EQ(bits_of(want), bits_of(-0x1.cdef18p+1f));
    std::vector<float> acc(16, acc0), dst(16, dst0);
    nat::native_epilogue_t ep;
    ASSERT_EQ(epilogue_row(
                      1.0f, beta, data_type_t::f32, dst.data(), acc.data(), ep),
            status_t::success);
    for (const float v : dst)
        EXPECT_EQ(bits_of(v), bits_of(want));
}

// The bf16 store keeps every NaN a NaN of its sign, infinities infinite and
// rounds the other values to nearest even.
TEST_F(NativeBrgemmHardeningEpilogue, Bf16StoreKeepsNan) {
    const uint32_t in[16] = {0x7F800001u, 0x7F807FFFu, 0x7FFFFFFFu, 0xFFFFFFFFu,
            0x7FC00000u, 0xFFC00001u, 0x7F800000u, 0xFF800000u, 0x00000001u,
            0x3F800000u, 0x3F808000u, 0x3F818000u, 0xBF800001u, 0x7F7FFFFFu,
            0x00800000u, 0x80000000u};
    std::vector<float> acc(16);
    for (int i = 0; i < 16; ++i)
        acc[i] = from_bits(in[i]);
    std::vector<uint16_t> dst(16, 0x1234);
    nat::native_epilogue_t ep;
    ASSERT_EQ(epilogue_row(1.0f, 0.0f, kBf16, dst.data(), acc.data(), ep),
            status_t::success);
    for (int i = 0; i < 6; ++i) {
        EXPECT_TRUE(bf16_is_nan(dst[i])) << i << ": " << dst[i];
        EXPECT_EQ(dst[i] & 0x8000u, (in[i] >> 16) & 0x8000u) << i;
    }
    const uint16_t want[10] = {0x7F80, 0xFF80, 0x0000, 0x3F80, 0x3F80, 0x3F82,
            0xBF80, 0x7F80, 0x0080, 0x8000};
    for (int i = 6; i < 16; ++i)
        EXPECT_EQ(dst[i], want[i - 6]) << i;
}

/// x * w + bias on the native BRGEMM over a raw bf16 [K, N] weight packed for
/// the call, f32 dst.
status_t run_bf16(int M, int N, int K, const void *src, const void *wei,
        const void *bias, float beta, float *dst, int threads) {
    nat::GemmDescriptor d;
    d.M = M;
    d.N = N;
    d.K = K;
    d.lda = K;
    d.ldb = N;
    d.ldc = N;
    d.beta = beta;
    d.src_dt = kBf16;
    d.wei_dt = kBf16;
    d.dst_dt = data_type_t::f32;
    d.num_threads = threads;
    zendnnl::lowoha::matmul::matmul_params params;
    params.dtypes.src = kBf16;
    params.dtypes.wei = kBf16;
    params.dtypes.dst = data_type_t::f32;
    params.dtypes.bias = data_type_t::f32;
    params.num_threads = threads;
    nat::native_weight_ref_t ref;
    ref.weight = wei;
    ref.pack_nr = 32;
    ref.weight_cache_mode = 0;
    return nat::native_brgemm_execute(d, ref, src, dst, bias, params);
}

// NaN and Inf in the source, the weight, the bias and the beta-read dst
// reach the output as the reference arithmetic gives them.
TEST_F(NativeBrgemmHardeningEpilogue, SpecialValuesPropagate) {
    const int M = 4, N = 32, K = 8;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<uint16_t> src(static_cast<size_t>(M) * K);
    std::vector<uint16_t> wei(static_cast<size_t>(K) * N);
    for (size_t i = 0; i < src.size(); ++i)
        nt::store_f32(src.data(), kBf16, i, 0.5f + 0.25f * (i % 3));
    for (size_t i = 0; i < wei.size(); ++i)
        nt::store_f32(wei.data(), kBf16, i, 0.125f * (1 + i % 5));
    nt::store_f32(src.data(), kBf16, 1, nan); // row 0
    nt::store_f32(wei.data(), kBf16, 3, inf); // k 0, column 3
    nt::store_f32(wei.data(), kBf16, N + 4, -inf); // k 1, column 4
    nt::store_f32(wei.data(), kBf16, 2 * N + 4, inf); // k 2, column 4
    std::vector<float> bias(N, 0.5f);
    bias[5] = nan;
    bias[6] = -inf;
    std::vector<float> dst(static_cast<size_t>(M) * N, 1.0f);
    dst[1 * N + 7] = nan;
    ASSERT_EQ(run_bf16(M, N, K, src.data(), wei.data(), bias.data(), 1.0f,
                      dst.data(), 4),
            status_t::success);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            const float v = dst[static_cast<size_t>(m) * N + n];
            const bool want_nan
                    = m == 0 || n == 4 || n == 5 || (m == 1 && n == 7);
            if (want_nan) {
                EXPECT_TRUE(std::isnan(v)) << m << "," << n << ": " << v;
            } else if (n == 3) {
                EXPECT_EQ(v, inf) << m << "," << n;
            } else if (n == 6) {
                EXPECT_EQ(v, -inf) << m << "," << n;
            } else {
                EXPECT_TRUE(std::isfinite(v)) << m << "," << n << ": " << v;
            }
        }
}

// FTZ and DAZ in the MXCSR do not change the output of normal values (the
// products ignore the MXCSR; nothing else sees a subnormal).
TEST_F(NativeBrgemmHardeningEpilogue, FtzDazKeepsNormalOutputs) {
    const int M = 5, N = 64, K = 96;
    const nt::buffer_t src
            = nt::random_buffer(kBf16, static_cast<size_t>(M) * K, 101, -1, 1);
    const nt::buffer_t wei
            = nt::random_buffer(kBf16, static_cast<size_t>(K) * N, 102, -1, 1);
    std::vector<float> plain(static_cast<size_t>(M) * N, 0.25f);
    std::vector<float> ftz(plain);
    ASSERT_EQ(run_bf16(M, N, K, src.get(), wei.get(), nullptr, 0.5f,
                      plain.data(), 1),
            status_t::success);
    const unsigned int csr = _mm_getcsr();
    _mm_setcsr(csr | 0x8040);
    const status_t st = run_bf16(
            M, N, K, src.get(), wei.get(), nullptr, 0.5f, ftz.data(), 1);
    _mm_setcsr(csr);
    ASSERT_EQ(st, status_t::success);
    EXPECT_EQ(std::memcmp(plain.data(), ftz.data(), plain.size() * 4), 0);
}

// ── OpenMP team ──────────────────────────────────────────────────────────

// A plan with fewer workers than the caller's team runs in a region of the
// caller's team: the first workers run every unit once, the others none.  One
// worker runs inline.
TEST(NativeBrgemmHardeningTeam, FewerWorkersKeepTheCallersTeam) {
    nat::native_plan_t plan;
    plan.nr = 32;
    plan.mb = 12;
    const int M = 48;
    plan.m_blocks = 4;
    plan.n_tiles = 2;
    plan.threads = 4;
    plan.row_unit = 12;
    const nat::native_partition_t part(plan, M, 0, plan.n_tiles);
    for (int workers : {4, 1}) {
        SCOPED_TRACE("workers " + std::to_string(workers));
        std::mutex mu;
        std::set<int> tids;
        int region = 0;
        std::vector<int> cover(static_cast<size_t>(M) * plan.n_tiles, 0);
        int team_used = 0;
        const status_t st = nat::native_run_cpu_team(part, workers, 8, 64,
                [&](const nat::native_work_unit_t &u, float *) {
            std::lock_guard<std::mutex> lock(mu);
            tids.insert(omp_get_thread_num());
            region = omp_get_num_threads();
            for (int r = u.m0; r < u.m0 + u.rows; ++r)
                ++cover[static_cast<size_t>(r) * plan.n_tiles + u.n0 / plan.nr];
        }, &team_used);
        ASSERT_EQ(st, status_t::success);
        EXPECT_TRUE(std::all_of(
                cover.begin(), cover.end(), [](int c) { return c == 1; }));
        EXPECT_EQ(team_used, region);
        if (workers == 1) {
            EXPECT_EQ(team_used, 1);
        } else {
            EXPECT_EQ(team_used, 8) << "the caller's team";
            EXPECT_LE(*tids.rbegin(), workers - 1);
        }
    }
}

// One worker with a step of all the threads (a source the region quantizes
// in shares) opens the region of the caller's team: every thread runs the
// step, then the worker runs every unit once.  Without the step it runs
// inline.
TEST(NativeBrgemmHardeningTeam, OneWorkerKeepsTheTeamForAStepOfAll) {
    nat::native_plan_t plan;
    plan.nr = 32;
    plan.mb = 12;
    const int M = 48;
    plan.m_blocks = 4;
    plan.n_tiles = 2;
    plan.threads = 1;
    plan.row_unit = 12;
    const nat::native_partition_t part(plan, M, 0, plan.n_tiles);
    struct step_state_t {
        std::mutex mu;
        std::set<int> tids, teams;
    } step;
    nat::native_entry_step_t before;
    before.all = true;
    before.ctx = &step;
    before.run = [](const void *ctx, int i, int n) {
        auto *s = static_cast<step_state_t *>(const_cast<void *>(ctx));
        std::lock_guard<std::mutex> lock(s->mu);
        s->tids.insert(i);
        s->teams.insert(n);
    };
    std::mutex mu;
    std::set<int> tids;
    std::vector<int> cover(static_cast<size_t>(M) * plan.n_tiles, 0);
    int team_used = 0;
    const status_t st = nat::native_run_cpu_team(
            part, 1, 8, 64, [&](const nat::native_work_unit_t &u, float *) {
        std::lock_guard<std::mutex> lock(mu);
        tids.insert(omp_get_thread_num());
        for (int r = u.m0; r < u.m0 + u.rows; ++r)
            ++cover[static_cast<size_t>(r) * plan.n_tiles + u.n0 / plan.nr];
    }, &team_used, nullptr, &before);
    ASSERT_EQ(st, status_t::success);
    EXPECT_EQ(team_used, 8) << "the caller's team";
    EXPECT_EQ(step.teams, std::set<int>({team_used}));
    EXPECT_EQ(static_cast<int>(step.tids.size()), team_used);
    EXPECT_EQ(tids, std::set<int>({0})) << "one worker runs the units";
    EXPECT_TRUE(std::all_of(
            cover.begin(), cover.end(), [](int c) { return c == 1; }));
    // A step of each worker keeps one worker inline.
    before.all = false;
    step.tids.clear();
    step.teams.clear();
    team_used = 0;
    ASSERT_EQ(nat::native_run_cpu_team(part, 1, 8, 64,
                      [](const nat::native_work_unit_t &, float *) {},
                      &team_used, nullptr, &before),
            status_t::success);
    EXPECT_EQ(team_used, 1);
    EXPECT_EQ(step.teams, std::set<int>({1}));
}

// A check of the native BRGEMM leaves the OpenMP thread count of its caller
// as it was: a check at one thread (as the batched path makes it for its
// tiles) inside a guard of two threads leaves two, not the count of the
// process.
TEST(NativeBrgemmHardeningTeam, ACheckLeavesTheCallersThreadCount) {
    if (!nat::native_base_isa())
        GTEST_SKIP() << "no native kernels on this CPU";
    const int M = 4, N = 64, K = 64;
    std::vector<float> src(static_cast<size_t>(M) * K, 0.5f);
    std::vector<float> wei(static_cast<size_t>(K) * N, 0.25f);
    std::vector<float> dst(static_cast<size_t>(M) * N, 0.0f);
    zendnnl::lowoha::matmul::matmul_params params;
    params.dtypes.src = data_type_t::f32;
    params.dtypes.wei = data_type_t::f32;
    params.dtypes.dst = data_type_t::f32;
    params.lowoha_algo = zendnnl::common::matmul_algo_t::native_brgemm_blocked;
    params.num_threads = 1;
    const zendnnl::lowoha::thread_guard two(
            2, zendnnl::lowoha::thread_guard::max_threads());
    ASSERT_EQ(omp_get_max_threads(), 2);
    status_t st = status_t::failure;
    const char *reason = nullptr;
    EXPECT_TRUE(nat::native_layout_check('r', false, false, M, N, K, 1.0f,
            src.data(), K, wei.data(), N, nullptr, 0.0f, dst.data(), N, true,
            /*batch_count=*/1, /*num_threads=*/1,
            zendnnl::lowoha::matmul::matmul_gated_act_t::none, params, st,
            reason));
    EXPECT_EQ(st, status_t::success) << (reason != nullptr ? reason : "");
    EXPECT_EQ(omp_get_max_threads(), 2);
}

#if defined(__GLIBC__)
/// The scratch the exit hook of AnExitHookTakesAScratchOfItsOwn takes.
constexpr size_t kExitScratchFloats = 4096;

/// Exits with code 2 when the main thread's scratch outlived its
/// thread-local objects, and with code 3 when the hook gets no scratch.
void scratch_at_exit() {
    if (nat::native_thread_scratch_floats() != 0) std::_Exit(2);
    float *const s = nat::native_thread_scratch(kExitScratchFloats);
    if (s == nullptr) std::_Exit(3);
    s[0] = 1.0f;
    s[kExitScratchFloats - 1] = 1.0f;
}

// A worker's scratch is freed with its thread's thread-local objects, which
// glibc destroys for the main thread before it runs the exit hooks: a hook
// the process registered after the main thread took its scratch takes a
// scratch of its own rather than the freed one.
TEST(NativeBrgemmHardeningTeam, AnExitHookTakesAScratchOfItsOwn) {
    nt::expect_in_child({}, [] {
        if (nat::native_thread_scratch(kExitScratchFloats) == nullptr
                || nat::native_thread_scratch_floats() < kExitScratchFloats)
            return 1;
        return std::atexit(scratch_at_exit) == 0 ? 0 : 1;
    }, "a scratch taken from an exit hook");
}
#endif

// An M = 1 call on a layout of at most a quarter of the L2 runs its units on
// the calling thread, whatever its plan's threads: its plan line says
// team=1.  The same call on a larger layout, and on the small one at M = 2,
// opens a region of the call's team.  bf16 x bf16 and u8 x s8 calls on 8
// threads, constant weights at weight cache mode 1.
TEST(NativeBrgemmHardeningTeam,
        OneRowCallsOfASmallLayoutRunOnTheCallingThread) {
    const nat::UarchParams &u = nat::detect_uarch();
    if (!u.avx512bf16 || !u.avx512vnni || !nat::native_base_isa())
        GTEST_SKIP() << "needs AVX512-BF16, AVX512-VNNI and AVX-512";
    nt::expect_in_child({{"ZENDNNL_API_LOG_LEVEL", "4"}}, [] {
        const size_t quarter
                = static_cast<size_t>(nat::detect_uarch().l2_bytes) / 4;
        const int N = 64;
        int bad = 0;
        uint32_t seed = 4700;
        for (const data_type_t wei : {data_type_t::bf16, data_type_t::s8}) {
            const bool int8 = wei == data_type_t::s8;
            const data_type_t src_dt = int8 ? data_type_t::u8 : wei;
            // K of a layout of a quarter of the L2, and of four quarters.
            const int small_k
                    = static_cast<int>(quarter
                              / (static_cast<size_t>(N) * nt::dt_bytes(wei)))
                    - 64;
            const int big_k = 4 * (small_k + 64);
            for (const auto &shape :
                    {std::make_pair(1, small_k), std::make_pair(2, small_k),
                            std::make_pair(1, big_k)}) {
                const int M = shape.first, K = shape.second;
                const bool alone = M == 1 && K == small_k;
                if ((K == small_k)
                        != (nat::native_packed_bytes(wei, K, N, 32)
                                <= quarter)) {
                    std::fprintf(stderr, "K %d: layout of %zu bytes\n", K,
                            nat::native_packed_bytes(wei, K, N, 32));
                    ++bad;
                    continue;
                }
                const nt::buffer_t src = nt::random_buffer(src_dt,
                        static_cast<size_t>(M) * K, seed++, int8 ? 0.0f : -1.0f,
                        int8 ? 15.0f : 1.0f);
                const nt::buffer_t w = nt::kept_until_exit(nt::random_buffer(
                        wei, static_cast<size_t>(K) * N, seed++,
                        int8 ? -8.0f : -1.0f, int8 ? 8.0f : 1.0f));
                const nt::buffer_t dst
                        = nt::make_buffer(static_cast<size_t>(M) * N * 4);
                float src_scale = 0.5f, wei_scale = 0.25f;
                nt::call_t c;
                c.M = M;
                c.N = N;
                c.K = K;
                c.src = src.get();
                c.wei = w.get();
                c.dst = dst.get();
                c.params.dtypes.src = src_dt;
                c.params.dtypes.wei = wei;
                c.params.dtypes.dst = data_type_t::f32;
                c.params.num_threads = 8;
                c.params.weight_cache_type = 1;
                c.params.lowoha_algo
                        = zendnnl::common::matmul_algo_t::native_brgemm_blocked;
                if (int8) {
                    auto &q = c.params.quant_params;
                    q.src_scale.buff = &src_scale;
                    q.src_scale.dt = data_type_t::f32;
                    q.src_scale.dims = {1, 1};
                    q.wei_scale.buff = &wei_scale;
                    q.wei_scale.dt = data_type_t::f32;
                    q.wei_scale.dims = {1, 1};
                }
                ::testing::internal::CaptureStdout();
                const status_t st = nt::run_matmul(c);
                const std::string log
                        = ::testing::internal::GetCapturedStdout();
                const size_t at = log.find("[MATMUL.NATIVE_BRGEMM] M=");
                const size_t team = log.find(" team=", at);
                const int region
                        = at == std::string::npos || team == std::string::npos
                        ? -1
                        : std::atoi(log.c_str() + team + 6);
                if (st != status_t::success || region != (alone ? 1 : 8)) {
                    std::fprintf(stderr,
                            "%s M %d K %d: status %d, team %d (%d expected)\n",
                            int8 ? "u8 x s8" : "bf16", M, K,
                            static_cast<int>(st), region, alone ? 1 : 8);
                    ++bad;
                }
            }
        }
        return bad;
    }, "ZENDNNL_API_LOG_LEVEL=4");
}

// ── Bias read at the tile ────────────────────────────────────────────────

// A bf16, f16, s8 or s32 bias read in its own type at the tile gives the bits
// of the same values given as f32, for a plain call and for a gated call
// over the same layout.
TEST_F(NativeBrgemmHardeningEpilogue, BiasInItsOwnTypeKeepsTheBits) {
    const int M = 5, N = 96, K = 64;
    const nt::buffer_t src
            = nt::random_buffer(kBf16, static_cast<size_t>(M) * K, 121, -1, 1);
    const nt::buffer_t wei
            = nt::random_buffer(kBf16, static_cast<size_t>(K) * N, 122, -1, 1);
    // Small integers: exact in every bias type.
    std::vector<float> bias_f32(N);
    for (int n = 0; n < N; ++n)
        bias_f32[n] = static_cast<float>((n * 7) % 23 - 11);
    using gated_t = zendnnl::lowoha::matmul::matmul_gated_act_t;
    for (gated_t gated : {gated_t::none, gated_t::silu_and_mul}) {
        const int n_out = gated == gated_t::none ? N : N / 2;
        auto run = [&](data_type_t bdt, const void *bias, float *dst) {
            nat::GemmDescriptor d;
            d.M = M;
            d.N = N;
            d.K = K;
            d.lda = K;
            d.ldb = N;
            d.ldc = n_out;
            d.src_dt = kBf16;
            d.wei_dt = kBf16;
            d.dst_dt = data_type_t::f32;
            d.num_threads = 4;
            d.gated_act = gated;
            zendnnl::lowoha::matmul::matmul_params params;
            params.dtypes.src = kBf16;
            params.dtypes.wei = kBf16;
            params.dtypes.dst = data_type_t::f32;
            params.dtypes.bias = bdt;
            params.num_threads = 4;
            nat::native_weight_ref_t ref;
            ref.weight = wei.get();
            ref.pack_nr = 32;
            ref.weight_cache_mode = 0;
            return nat::native_brgemm_execute(
                    d, ref, src.get(), dst, bias, params);
        };
        std::vector<float> want(static_cast<size_t>(M) * n_out, -1.0f);
        ASSERT_EQ(run(data_type_t::f32, bias_f32.data(), want.data()),
                status_t::success);
        for (data_type_t bdt :
                {kBf16, data_type_t::f16, kS8, data_type_t::s32}) {
            SCOPED_TRACE("gated " + std::to_string(static_cast<int>(gated))
                    + " bias " + std::to_string(static_cast<int>(bdt)));
            const nt::buffer_t bias = nt::make_buffer(N * 4);
            for (int n = 0; n < N; ++n)
                nt::store_f32(bias.get(), bdt, n, bias_f32[n]);
            std::vector<float> got(want.size(), -2.0f);
            ASSERT_EQ(run(bdt, bias.get(), got.data()), status_t::success);
            EXPECT_EQ(std::memcmp(got.data(), want.data(), want.size() * 4), 0);
        }
    }
}

// ── Staged gated rows ────────────────────────────────────────────────────

/// A bf16 call of M rows over a [N, K] weight (transB) into dst (bf16 for
/// silu_and_mul, else the f32 pre-activation), at weight cache mode 0.
nt::call_t staged_call(int M, int N, int K, const nt::buffer_t &src,
        const nt::buffer_t &wei, void *dst, bool gated) {
    nt::call_t c;
    c.M = M;
    c.N = N;
    c.K = K;
    c.transB = true;
    c.src = src.get();
    c.wei = wei.get();
    c.dst = dst;
    c.gated = gated ? zendnnl::lowoha::matmul::matmul_gated_act_t::silu_and_mul
                    : zendnnl::lowoha::matmul::matmul_gated_act_t::none;
    c.params.dtypes.src = kBf16;
    c.params.dtypes.wei = kBf16;
    c.params.dtypes.dst = gated ? kBf16 : data_type_t::f32;
    c.params.weight_cache_type = 0;
    return c;
}

// The staged rows of a gated call over halves that do not pair (N 4100):
// a check of the call allocates none; the calling thread keeps rows of up
// to kNativeThreadStagedFloats floats across its calls, grown to at least
// twice their size; a call that stages more grows them to its rows, and the
// thread's next call that fits the bound frees those.  Each call gives the
// activation of the same call's f32 pre-activation.
TEST_F(NativeBrgemmHardeningEpilogue,
        StagedRowsAboveTheBoundLastUntilACallFits) {
    const nt::algo_pin_t pin(matmul_algo_t::native_brgemm_blocked);
    const int N = 4100, K = 64;
    ASSERT_EQ(nat::native_paired_width(N, 32, 1, 32), 0);
    const nt::buffer_t wei = nt::random_buffer(
            kBf16, static_cast<size_t>(N) * K, 9100, -0.5f, 0.5f);
    const auto matches = [&](int M) {
        const nt::buffer_t src = nt::random_buffer(
                kBf16, static_cast<size_t>(M) * K, 9101 + M, -1.0f, 1.0f);
        std::vector<float> pre(static_cast<size_t>(M) * N);
        EXPECT_EQ(nt::run_matmul(
                          staged_call(M, N, K, src, wei, pre.data(), false)),
                status_t::success);
        std::vector<float> want(static_cast<size_t>(M) * N / 2);
        nt::gated_act_ref(pre.data(), M, N,
                zendnnl::lowoha::matmul::matmul_gated_act_t::silu_and_mul,
                want.data());
        nt::buffer_t dst = nt::make_buffer(want.size() * 2);
        const nt::call_t c = staged_call(M, N, K, src, wei, dst.get(), true);
        if (nt::refusal_of(c) != status_t::success
                || nt::run_matmul(c) != status_t::success)
            return false;
        for (size_t i = 0; i < want.size(); ++i)
            if (std::fabs(nt::load_f32(dst.get(), kBf16, i) - want[i])
                    > 1e-3f + std::fabs(want[i]) * (1.0f / 128.0f))
                return false;
        return true;
    };
    const size_t bound = nat::kNativeThreadStagedFloats;
    std::thread([&] {
        const nt::buffer_t src = nt::random_buffer(
                kBf16, static_cast<size_t>(4) * K, 9100, -1.0f, 1.0f);
        nt::buffer_t dst = nt::make_buffer(static_cast<size_t>(4) * N);
        EXPECT_EQ(
                nt::refusal_of(staged_call(4, N, K, src, wei, dst.get(), true)),
                status_t::success);
        EXPECT_EQ(nat::native_thread_staged_floats(), 0u)
                << "a check allocated staged rows";
        EXPECT_TRUE(matches(4));
        EXPECT_EQ(nat::native_thread_staged_floats(), size_t {4} * N);
        EXPECT_TRUE(matches(5));
        EXPECT_EQ(nat::native_thread_staged_floats(), size_t {8} * N);
        EXPECT_TRUE(matches(128));
        EXPECT_EQ(nat::native_thread_staged_floats(), size_t {128} * N);
        EXPECT_TRUE(matches(129));
        EXPECT_EQ(nat::native_thread_staged_floats(), bound);
        ASSERT_GT(size_t {256} * N, bound);
        EXPECT_TRUE(matches(256));
        EXPECT_EQ(nat::native_thread_staged_floats(), size_t {256} * N);
        EXPECT_TRUE(matches(4));
        EXPECT_EQ(nat::native_thread_staged_floats(), size_t {4} * N)
                << "a call that fits the bound kept the rows above it";
    }).join();
}

// The weight cache clears release the staged rows: the clearing thread's at
// once, another thread's at its next staged call, which takes rows of its
// own size where it would have kept larger ones.
TEST_F(NativeBrgemmHardeningEpilogue, TheClearsReleaseStagedRows) {
    const nt::algo_pin_t pin(matmul_algo_t::native_brgemm_blocked);
    const int N = 4100, K = 64;
    const nt::buffer_t wei = nt::random_buffer(
            kBf16, static_cast<size_t>(N) * K, 9200, -0.5f, 0.5f);
    const auto staged = [&](int M) {
        const nt::buffer_t src = nt::random_buffer(
                kBf16, static_cast<size_t>(M) * K, 9201 + M, -1.0f, 1.0f);
        nt::buffer_t dst = nt::make_buffer(static_cast<size_t>(M) * N);
        return nt::run_matmul(staged_call(M, N, K, src, wei, dst.get(), true));
    };
    for (bool all : {false, true}) {
        SCOPED_TRACE(all ? "clear_matmul_weight_caches"
                         : "clear_matmul_native_weight_caches");
        const auto clear = [&] {
            if (all)
                zendnnl::lowoha::matmul::clear_matmul_weight_caches();
            else
                zendnnl::lowoha::matmul::clear_matmul_native_weight_caches();
        };
        std::thread([&] {
            EXPECT_EQ(staged(1024), status_t::success);
            EXPECT_EQ(nat::native_thread_staged_floats(), size_t {1024} * N);
            clear();
            EXPECT_EQ(nat::native_thread_staged_floats(), 0u)
                    << "the clearing thread's rows";
        }).join();
        std::atomic<int> step {0};
        std::thread other([&] {
            EXPECT_EQ(staged(1024), status_t::success);
            step.store(1);
            while (step.load() != 2)
                std::this_thread::yield();
            EXPECT_EQ(staged(512), status_t::success);
            EXPECT_EQ(nat::native_thread_staged_floats(), size_t {512} * N)
                    << "rows taken before the clear were kept";
        });
        while (step.load() != 1)
            std::this_thread::yield();
        clear();
        step.store(2);
        other.join();
    }
}

// ── BF16 kernel addresses ────────────────────────────────────────────────

// Used by tests outside the Linux-only block below, so it is defined for
// every platform.
uint16_t bf16_of(float f) {
    return static_cast<uint16_t>(bits_of(f) >> 16);
}

#if defined(__linux__)
/// A read-only mapping of bytes bytes that reads zero (MAP_NORESERVE) until
/// a page of it is made writable.
class sparse_map_t {
public:
    explicit sparse_map_t(size_t bytes) : bytes_(bytes) {
        void *p = mmap(nullptr, bytes, PROT_READ,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p != MAP_FAILED) map_ = static_cast<uint8_t *>(p);
    }
    ~sparse_map_t() {
        if (map_ != nullptr) munmap(map_, bytes_);
    }
    sparse_map_t(const sparse_map_t &) = delete;
    sparse_map_t &operator=(const sparse_map_t &) = delete;

    uint8_t *get() const { return map_; }
    /// Makes the pages that hold [at, at + n) writable.
    bool writable(const void *at, size_t n) const {
        const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const auto lo = reinterpret_cast<std::uintptr_t>(at) / page * page;
        const auto hi = reinterpret_cast<std::uintptr_t>(at) + n;
        return mprotect(reinterpret_cast<void *>(lo), hi - lo,
                       PROT_READ | PROT_WRITE)
                == 0;
    }

private:
    uint8_t *map_ = nullptr;
    size_t bytes_ = 0;
};

// The bf16 kernels offset the K pairs of a weight and the rows of a source
// in an int.  The layout rule takes bf16 weights of K up to kMaxNativeBf16K
// (2^26), whose last K pair lies 2^31 - 64 elements after the first, and
// declines K 67108866, whose pair 33554432 would lie 2^31 after it.  A call
// of more rows whose source rows (12 a kernel call) reach past the int range
// is turned away before any work, a call of one row is not.  Over a sparse
// mapping that reads zero elsewhere, a kernel call of K kMaxNativeBf16K sums
// its last K pair where it lies.
TEST(NativeBrgemmHardeningBf16Kernel, KAndSourceRowsWithinTheKernelsInt) {
    if (!nat::detect_uarch().avx512bf16 || !nat::native_base_isa())
        GTEST_SKIP() << "needs AVX512-BF16 and AVX-512 F / BW / VL / DQ";
    const auto layout = [](int K) {
        nat::native_layout_query_t q;
        q.wei_dt = kBf16;
        q.src_dt = kBf16;
        q.K = K;
        q.N = 32;
        q.ldb = 32;
        return nat::decide_native_layout(q);
    };
    EXPECT_EQ(nat::kMaxNativeBf16K, 1 << 26);
    EXPECT_TRUE(layout(nat::kMaxNativeBf16K).native);
    const nat::native_layout_decision_t past = layout(67108866);
    EXPECT_FALSE(past.native);
    EXPECT_STREQ(past.reason,
            "a bf16 weight of K past the bf16 kernels' int offsets");

    const int lda = 200000000;
    alignas(64) uint16_t buf[64] = {};
    for (const int M : {12, 1}) {
        SCOPED_TRACE(::testing::Message() << "M " << M);
        nt::call_t c;
        c.M = M;
        c.N = 32;
        c.K = 64;
        c.lda = lda;
        c.src = buf;
        c.wei = buf;
        c.dst = buf;
        c.params.dtypes.src = kBf16;
        c.params.dtypes.wei = kBf16;
        c.params.dtypes.dst = kBf16;
        c.params.lowoha_algo = matmul_algo_t::native_brgemm_blocked;
        status_t native_status = status_t::success;
        const char *native_reason = nullptr;
        const bool taken = nat::native_layout_check('r', c.transA, c.transB,
                c.M, c.N, c.K, c.alpha, c.src, c.lda_or_tight(), c.wei,
                c.ldb_or_tight(), c.bias, c.beta, c.dst, c.ldc_or_tight(),
                c.is_weights_const, 1, 1,
                zendnnl::lowoha::matmul::matmul_gated_act_t::none, c.params,
                native_status, native_reason);
        if (M == 1) {
            EXPECT_TRUE(taken);
            EXPECT_EQ(native_status, status_t::success);
        } else {
            EXPECT_FALSE(taken);
            EXPECT_EQ(native_status, status_t::unimplemented);
            EXPECT_STREQ(native_reason,
                    "a bf16 source of rows past the bf16 kernels' int "
                    "offsets");
            EXPECT_EQ(nt::refusal_of(c), status_t::success)
                    << "the safe native refusal should fall back";
        }
    }

    const int K = nat::kMaxNativeBf16K, b_stride = 64;
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const size_t last = static_cast<size_t>(K / 2 - 1) * b_stride;
    const sparse_map_t wmap((last + b_stride) * 2 + page);
    const sparse_map_t amap(static_cast<size_t>(K) * 2 + page);
    if (wmap.get() == nullptr || amap.get() == nullptr)
        GTEST_SKIP() << "no address space for the weight";
    uint16_t *const b = reinterpret_cast<uint16_t *>(wmap.get());
    uint16_t *const a = reinterpret_cast<uint16_t *>(amap.get());
    ASSERT_TRUE(wmap.writable(b + last, b_stride * 2));
    ASSERT_TRUE(amap.writable(a + K - 2, 4));
    a[K - 2] = bf16_of(2.0f);
    for (int j = 0; j < 16; ++j) {
        b[last + 2 * j] = bf16_of(static_cast<float>(j + 1));
        b[last + 32 + 2 * j] = bf16_of(-static_cast<float>(j + 1));
    }
    std::vector<float> c(32, -1.0f);
    nat::select_bf16_brgemm_kernel(1, 32)(a, K, b, b_stride, c.data(), 32, K, K,
            0.0f, nullptr, nat::fused_postop_t::none, nullptr, 0);
    int bad = 0;
    for (int j = 0; j < 16; ++j) {
        bad += c[j] != 2.0f * (j + 1);
        bad += c[16 + j] != -2.0f * (j + 1);
    }
    EXPECT_EQ(bad, 0);
}

/// Bytes below the dst of far_dst_rows_off, which no call may touch.
constexpr size_t kFarDstGuard = size_t {16} << 30;

/// Bytes of the mapping of far_dst_rows_off at ldc.
size_t far_dst_bytes(int M, int N, int ldc) {
    return kFarDstGuard
            + (static_cast<size_t>(M - 1) * ldc + N) * sizeof(float);
}

/// far_dst_rows_off's calls under the plan of kc K values a pass: the
/// failures, each described on stderr.
int far_dst_rows_off(int kc) {
    const nt::algo_pin_t pin(matmul_algo_t::native_brgemm_blocked);
    const int M = 12, N = 32, K = 64;
    std::vector<uint16_t> a(static_cast<size_t>(M) * K);
    std::vector<uint16_t> b(static_cast<size_t>(K) * N);
    std::vector<float> want(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k)
            a[m * K + k] = bf16_of(static_cast<float>((m + k) % 4 - 1));
    for (int k = 0; k < K; ++k)
        for (int n = 0; n < N; ++n)
            b[k * N + n] = bf16_of(static_cast<float>((3 * k + n) % 5 - 2));
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k)
                want[m * N + n] += static_cast<float>((m + k) % 4 - 1)
                        * static_cast<float>((3 * k + n) % 5 - 2);
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const std::string plan = " nr=32 mb=12 kc=" + std::to_string(kc) + " ";
    int bad = 0;
    for (const int ldc : {195225786, 195225787, 200000000}) {
        const size_t bytes = far_dst_bytes(M, N, ldc);
        void *const map = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (map == MAP_FAILED) {
            std::fprintf(stderr, "ldc %d: no address space\n", ldc);
            ++bad;
            continue;
        }
        // Pages of 4 KiB only: a huge page of the first row would reach
        // below the dst.
        madvise(map, bytes, MADV_NOHUGEPAGE);
        float *const dst = reinterpret_cast<float *>(
                static_cast<uint8_t *>(map) + kFarDstGuard);
        nt::call_t c;
        c.M = M;
        c.N = N;
        c.K = K;
        c.ldc = ldc;
        c.src = a.data();
        c.wei = b.data();
        c.dst = dst;
        c.params.dtypes.src = c.params.dtypes.wei = kBf16;
        c.params.dtypes.dst = data_type_t::f32;
        c.params.num_threads = 1;
        ::testing::internal::CaptureStdout();
        const status_t st = nt::run_matmul(c);
        const std::string log = ::testing::internal::GetCapturedStdout();
        int off = 0;
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n)
                off += dst[static_cast<size_t>(m) * ldc + n] != want[m * N + n];
        std::vector<unsigned char> resident(kFarDstGuard / page);
        int touched = 0;
        if (mincore(map, kFarDstGuard, resident.data()) != 0)
            touched = -1;
        else
            for (const unsigned char r : resident)
                touched += r & 1;
        const bool rows12 = log.find(plan) != std::string::npos
                && log.find(" mr=12 ") != std::string::npos;
        if (st != status_t::success || off != 0 || touched != 0 || !rows12) {
            std::fprintf(stderr,
                    "ldc %d kc %d: status %d, %d of %d outputs off, %d pages "
                    "below the dst touched, plan of 12 rows a call %s: %s\n",
                    ldc, kc, static_cast<int>(st), off, M * N, touched,
                    rows12 ? "ran" : "did not run", log.c_str());
            ++bad;
        }
        munmap(map, bytes);
    }
    return bad;
}

// The bf16 kernels offset the rows of their calls in an int too, as m *
// ldc: a bf16 call whose epilogue is left with only the store to an f32
// dst accumulates into it while row 11 of a call of 12 rows lies within the
// int range of row 0 (ldc 195225786), and past that (195225787, 200000000)
// on the tiles' scratch, in one K pass and in two.  Over a sparse dst with
// 16 GiB below it, every row holds its exact sums and no page below the dst
// is touched.
TEST(NativeBrgemmHardeningBf16Kernel, DstRowsPastTheKernelsIntTakeTheScratch) {
    if (!nat::detect_uarch().avx512bf16 || !nat::native_base_isa())
        GTEST_SKIP() << "needs AVX512-BF16 and AVX-512 F / BW / VL / DQ";
    const size_t bytes = far_dst_bytes(12, 32, 200000000);
    void *const probe = mmap(nullptr, bytes, PROT_NONE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (probe == MAP_FAILED) GTEST_SKIP() << "no address space for the dst";
    munmap(probe, bytes);
    for (const int kc : {64, 32})
        nt::expect_in_child(
                {{"ZENDNNL_API_LOG_LEVEL", "4"},
                        {"ZENDNNL_MATMUL_NATIVE_CONFIG",
                                kc == 64 ? "nr=32,mr=12,kc=64"
                                         : "nr=32,mr=12,kc=32"},
                        {"ZENDNNL_MATMUL_NATIVE_TUNING_FILE", nullptr}},
                [kc] { return far_dst_rows_off(kc); },
                "bf16 store-only calls into dst rows far apart");
}
#endif

// ── Instruction sets ─────────────────────────────────────────────────────

// The masked BF16 kernels store, of a tile whose first cols columns lie below
// N, the bits the full kernel stores in those columns, with and without a
// bias, with each post-op the direct store takes (none, relu, gelu_erf,
// gelu_tanh) into bf16 and into f32, and nothing past them, at every row count
// the registry has (1 .. 6 at 16 columns, 1 .. 12 at 32), both widths and an
// odd K.
TEST(NativeBrgemmHardeningKernel, MaskedKernelsStoreOnlyTheirColumns) {
    if (!nat::detect_uarch().avx512bf16) GTEST_SKIP() << "needs AVX512-BF16";
    std::mt19937 gen(7);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    constexpr uint16_t kUntouched = 0x7fc1;
    constexpr float kUntouchedF32 = -7.0f;
    int bad = 0;
    for (const int nr : {16, 32}) {
        const nat::bf16_brgemm_masked_fn_t *masked
                = nat::bf16_brgemm_masked_table(nr);
        ASSERT_NE(masked, nullptr) << nr;
        for (const int K : {2, 31, 64, 130}) {
            const int b_stride = 2 * nr;
            std::vector<uint16_t> a(static_cast<size_t>(12) * K),
                    b(static_cast<size_t>((K + 1) / 2) * b_stride);
            for (uint16_t &x : a)
                x = bf16_of(dist(gen));
            for (uint16_t &x : b)
                x = bf16_of(dist(gen));
            std::vector<float> bias(nr);
            for (float &x : bias)
                x = dist(gen);
            for (int mr = 1; mr <= (nr == 16 ? 6 : 12); ++mr) {
                const nat::bf16_brgemm_fn_t full
                        = nat::select_bf16_brgemm_tall_kernel(mr, nr);
                ASSERT_NE(full, nullptr) << nr << " " << mr;
                const float *const biases[] = {bias.data(), nullptr};
                for (const float *bp : biases)
                    for (const nat::fused_postop_t op :
                            {nat::fused_postop_t::none,
                                    nat::fused_postop_t::relu,
                                    nat::fused_postop_t::gelu_erf,
                                    nat::fused_postop_t::gelu_tanh}) {
                        const size_t n = static_cast<size_t>(mr) * nr;
                        std::vector<float> scratch(n), want_f32(n);
                        std::vector<uint16_t> want(n);
                        full(a.data(), K, b.data(), b_stride, scratch.data(),
                                nr, K, K, 0.0f, bp, op, want.data(), nr);
                        full(a.data(), K, b.data(), b_stride, want_f32.data(),
                                nr, K, K, 0.0f, bp, op, nullptr, 0);
                        for (int cols = 1; cols < nr; ++cols) {
                            std::vector<uint16_t> got(n, kUntouched);
                            std::vector<float> got_f32(n, kUntouchedF32);
                            masked[mr](a.data(), K, b.data(), b_stride,
                                    scratch.data(), nr, K, K, 0.0f, bp, op,
                                    got.data(), nr, cols);
                            masked[mr](a.data(), K, b.data(), b_stride,
                                    got_f32.data(), nr, K, K, 0.0f, bp, op,
                                    nullptr, 0, cols);
                            for (int r = 0; r < mr; ++r)
                                for (int j = 0; j < nr; ++j) {
                                    const size_t i
                                            = static_cast<size_t>(r) * nr + j;
                                    if (j < cols) {
                                        bad += got[i] != want[i];
                                        bad += bits_of(got_f32[i])
                                                != bits_of(want_f32[i]);
                                    } else {
                                        bad += got[i] != kUntouched;
                                        bad += got_f32[i] != kUntouchedF32;
                                    }
                                }
                        }
                    }
            }
        }
    }
    EXPECT_EQ(bad, 0);
}

// A plain call (beta 0, no bias, no post-op) stores a bf16 dst with the bits
// the integer rounding gives the sums the same kernel stores as f32
// (avx512_f32_to_bf16_rne: to nearest even, a NaN quieted), whatever its
// tile holds: only normal sums, a row of zeros, a row whose sums would be
// subnormal, a row of infinite ones or of NaNs, or all of them; on the
// kernels of every row count the registry has at both widths, the masked
// kernels at every column count and the paired kernels, at an odd and an
// even K.  The kernels store such a dst by VCVTNEPS2BF16, which rounds
// every float but a subnormal as the integer rounding does: no sum of a
// plain call is subnormal, as VDPBF16PS gives a zero for a subnormal
// result.
TEST(NativeBrgemmHardeningKernel, PlainStoreRoundsEverySumAsTheIntegers) {
    if (!nat::detect_uarch().avx512bf16) GTEST_SKIP() << "needs AVX512-BF16";
    const auto rne = [](float f) {
        const uint32_t u = bits_of(f);
        if ((u & 0x7fffffffu) > 0x7f800000u)
            return static_cast<uint16_t>((u >> 16) | 0x40u);
        return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    };
    std::mt19937 gen(23);
    // A weight of magnitudes near 2^-12: against source rows near 1 the
    // sums are normal, against rows near 2^-120 below the least normal
    // float.
    std::uniform_real_distribution<float> dist(1.0f, 2.0f);
    const auto value = [&](int exp2) {
        const float v = std::ldexp(dist(gen), exp2);
        return bf16_of((gen() & 1u) != 0 ? -v : v);
    };
    constexpr uint16_t kUntouched = 0x7fc1;
    // What the special row of a tile holds: nothing special, zeros, values
    // that make its sums subnormal, an infinity, a NaN; kAll: a row of each.
    enum { kNormal, kZeros, kSubnormal, kInf, kNan, kAll, kKinds };
    int bad = 0, subnormal_sums = 0, zero_sums = 0, nan_sums = 0;
    for (const int nr : {16, 32}) {
        const nat::bf16_brgemm_masked_fn_t *masked
                = nat::bf16_brgemm_masked_table(nr);
        const nat::bf16_brgemm_paired_fn_t *paired
                = nr == 32 ? nat::bf16_brgemm_paired_table() : nullptr;
        ASSERT_NE(masked, nullptr) << nr;
        for (const int K : {1, 2, 31, 64}) {
            const int b_stride = 2 * nr;
            std::vector<uint16_t> b(
                    static_cast<size_t>((K + 1) / 2) * b_stride);
            for (uint16_t &x : b)
                x = value(-12);
            for (int kind = 0; kind < kKinds; ++kind) {
                std::vector<uint16_t> a(static_cast<size_t>(12) * K);
                for (uint16_t &x : a)
                    x = value(0);
                const auto fill_row = [&](int r, int what) {
                    for (int k = 0; k < K; ++k) {
                        uint16_t &x = a[static_cast<size_t>(r) * K + k];
                        if (what == kZeros) x = (k & 1) != 0 ? 0x8000 : 0;
                        if (what == kSubnormal) x = value(-120);
                        if (what == kInf && k == 0) x = 0x7f80;
                        if (what == kNan && k == K - 1) x = 0x7fc0;
                    }
                };
                for (int mr = 1; mr <= (nr == 16 ? 6 : 12); ++mr) {
                    if (kind == kAll) {
                        for (int r = 0; r < mr; ++r)
                            fill_row(r, r % kAll);
                    } else if (kind != kNormal) {
                        fill_row(mr - 1, kind);
                    }
                    const nat::bf16_brgemm_fn_t full
                            = nat::select_bf16_brgemm_tall_kernel(mr, nr);
                    ASSERT_NE(full, nullptr) << nr << " " << mr;
                    const size_t n = static_cast<size_t>(mr) * nr;
                    std::vector<float> sums(n), scratch(n);
                    full(a.data(), K, b.data(), b_stride, sums.data(), nr, K, K,
                            0.0f, nullptr, nat::fused_postop_t::none, nullptr,
                            0);
                    std::vector<uint16_t> want(n);
                    for (size_t i = 0; i < n; ++i) {
                        want[i] = rne(sums[i]);
                        const uint32_t u = bits_of(sums[i]) & 0x7fffffffu;
                        subnormal_sums += u != 0 && u < 0x00800000u;
                        zero_sums += u == 0;
                        nan_sums += u > 0x7f800000u;
                    }
                    std::vector<uint16_t> got(n, kUntouched);
                    full(a.data(), K, b.data(), b_stride, scratch.data(), nr, K,
                            K, 0.0f, nullptr, nat::fused_postop_t::none,
                            got.data(), nr);
                    for (size_t i = 0; i < n; ++i)
                        bad += got[i] != want[i];
                    if (paired != nullptr) {
                        std::fill(got.begin(), got.end(), kUntouched);
                        paired[mr](a.data(), K, b.data(), b_stride, 32,
                                scratch.data(), nr, K, K, 0.0f, nullptr,
                                nat::fused_postop_t::none, got.data(), nr);
                        for (size_t i = 0; i < n; ++i)
                            bad += got[i] != want[i];
                    }
                    for (int cols = 1; cols < nr; ++cols) {
                        std::fill(got.begin(), got.end(), kUntouched);
                        masked[mr](a.data(), K, b.data(), b_stride,
                                scratch.data(), nr, K, K, 0.0f, nullptr,
                                nat::fused_postop_t::none, got.data(), nr,
                                cols);
                        for (int r = 0; r < mr; ++r)
                            for (int j = 0; j < nr; ++j) {
                                const size_t i
                                        = static_cast<size_t>(r) * nr + j;
                                bad += got[i]
                                        != (j < cols ? want[i] : kUntouched);
                            }
                    }
                }
            }
        }
    }
    EXPECT_EQ(bad, 0);
    // What the stores rest on, and the tiles held what the test is about:
    // the rows of small values gave zeros.
    EXPECT_EQ(subnormal_sums, 0);
    EXPECT_GT(zero_sums, 0);
    EXPECT_GT(nan_sums, 0);
}

// The kernels of a plain call of one K pass (bf16_brgemm_plain_table,
// bf16_brgemm_plain_masked_table), which a call whose every kernel call is
// one takes in place of the entries that go on to them, against the general
// kernels (bf16_brgemm_general_table, bf16_brgemm_general_masked_table),
// which hold and store the sums of the same call by other code (the store
// of any call, the bf16 of each sum by the integer rounding): the bits of
// the general kernel in an f32 and in a bf16 destination whose rows lie
// further apart than the tile is wide, and nothing past the tile's columns,
// at every row count of both widths and every row and column count of the
// masked kernels, at an odd and an even K.  The entry, which goes on to the
// plain kernel, stores those bits too.
TEST(NativeBrgemmHardeningKernel, PlainKernelsStoreTheBitsOfTheGeneralKernels) {
    if (!nat::detect_uarch().avx512bf16) GTEST_SKIP() << "needs AVX512-BF16";
    std::mt19937 gen(29);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    constexpr float kUntouchedF32 = -7.0f;
    constexpr uint16_t kUntouched = 0x7fc1;
    EXPECT_EQ(nat::bf16_brgemm_plain_table(8), nullptr);
    EXPECT_EQ(nat::bf16_brgemm_plain_masked_table(8, 1), nullptr);
    EXPECT_EQ(nat::bf16_brgemm_general_table(8), nullptr);
    EXPECT_EQ(nat::bf16_brgemm_general_masked_table(8, 1), nullptr);
    int bad = 0, calls = 0, masked_calls = 0;
    for (const int nr : {16, 32}) {
        const nat::bf16_brgemm_fn_t *plain = nat::bf16_brgemm_plain_table(nr);
        const nat::bf16_brgemm_fn_t *general
                = nat::bf16_brgemm_general_table(nr);
        const nat::bf16_brgemm_masked_fn_t *masked
                = nat::bf16_brgemm_masked_table(nr);
        ASSERT_NE(plain, nullptr) << nr;
        ASSERT_NE(general, nullptr) << nr;
        ASSERT_NE(masked, nullptr) << nr;
        for (const int cols : {0, nr + 1}) {
            EXPECT_EQ(nat::bf16_brgemm_plain_masked_table(nr, cols), nullptr);
            EXPECT_EQ(nat::bf16_brgemm_general_masked_table(nr, cols), nullptr);
        }
        const int b_stride = 2 * nr, ld = nr + 5;
        for (const int K : {1, 2, 31, 64}) {
            std::vector<uint16_t> a(static_cast<size_t>(12) * K),
                    b(static_cast<size_t>((K + 1) / 2) * b_stride);
            for (uint16_t &x : a)
                x = bf16_of(dist(gen));
            for (uint16_t &x : b)
                x = bf16_of(dist(gen));
            // One kernel of mr rows against another of the same call, into
            // an f32 and into a bf16 destination: run(c, c_bf16, ld_bf16)
            // calls either.
            const auto compare = [&](int mr, int cols, const auto &reference,
                                         const auto &kernel) {
                const size_t n = static_cast<size_t>(mr) * ld;
                std::vector<float> want(n, kUntouchedF32),
                        got(n, kUntouchedF32), scratch(n);
                std::vector<uint16_t> want16(n, kUntouched),
                        got16(n, kUntouched);
                reference(want.data(), nullptr, 0);
                kernel(got.data(), nullptr, 0);
                reference(scratch.data(), want16.data(), ld);
                kernel(scratch.data(), got16.data(), ld);
                for (int r = 0; r < mr; ++r) {
                    for (int j = 0; j < ld; ++j) {
                        const size_t i = static_cast<size_t>(r) * ld + j;
                        bad += bits_of(got[i]) != bits_of(want[i]);
                        bad += got16[i] != want16[i];
                        if (j < cols) continue;
                        bad += bits_of(got[i]) != bits_of(kUntouchedF32);
                        bad += got16[i] != kUntouched;
                    }
                }
            };
            for (int mr = 1; mr <= (nr == 16 ? 6 : 12); ++mr) {
                const nat::bf16_brgemm_fn_t entry
                        = nat::select_bf16_brgemm_tall_kernel(mr, nr);
                ASSERT_NE(entry, nullptr) << nr << " " << mr;
                ASSERT_NE(plain[mr], nullptr) << nr << " " << mr;
                ASSERT_NE(general[mr], nullptr) << nr << " " << mr;
                // The three are functions of their own.
                EXPECT_NE(plain[mr], general[mr]) << nr << " " << mr;
                EXPECT_NE(plain[mr], entry) << nr << " " << mr;
                EXPECT_NE(general[mr], entry) << nr << " " << mr;
                const auto run = [&](nat::bf16_brgemm_fn_t fn) {
                    return [&, fn](float *c, uint16_t *c16, int ld16) {
                        fn(a.data(), K, b.data(), b_stride, c, ld, K, K, 0.0f,
                                nullptr, nat::fused_postop_t::none, c16, ld16);
                    };
                };
                compare(mr, nr, run(general[mr]), run(plain[mr]));
                compare(mr, nr, run(general[mr]), run(entry));
                ++calls;
            }
            // The masked kernels have every row count at both widths.
            for (int cols = 1; cols <= nr; ++cols) {
                const nat::bf16_brgemm_masked_fn_t *plain_masked
                        = nat::bf16_brgemm_plain_masked_table(nr, cols);
                const nat::bf16_brgemm_masked_fn_t *general_masked
                        = nat::bf16_brgemm_general_masked_table(nr, cols);
                ASSERT_NE(plain_masked, nullptr) << nr << " " << cols;
                ASSERT_NE(general_masked, nullptr) << nr << " " << cols;
                for (int mr = 1; mr <= 12; ++mr) {
                    ASSERT_NE(plain_masked[mr], nullptr) << nr << " " << mr;
                    ASSERT_NE(general_masked[mr], nullptr) << nr << " " << mr;
                    EXPECT_NE(plain_masked[mr], general_masked[mr])
                            << nr << " " << mr;
                    const auto run = [&](nat::bf16_brgemm_masked_fn_t fn) {
                        return [&, fn](float *c, uint16_t *c16, int ld16) {
                            fn(a.data(), K, b.data(), b_stride, c, ld, K, K,
                                    0.0f, nullptr, nat::fused_postop_t::none,
                                    c16, ld16, cols);
                        };
                    };
                    compare(mr, cols, run(general_masked[mr]),
                            run(plain_masked[mr]));
                    compare(mr, cols, run(general_masked[mr]), run(masked[mr]));
                    ++masked_calls;
                }
            }
        }
    }
    EXPECT_EQ(bad, 0);
    EXPECT_EQ(calls, 4 * (6 + 12));
    EXPECT_EQ(masked_calls, 4 * 12 * (16 + 32));
}

// The general kernels (bf16_brgemm_general_table,
// bf16_brgemm_general_masked_table), which a call whose kernels store its
// tiles with a bias or a post-op takes in place of the entries that go on
// to them: the bits of the entry of the same rows, width and columns for a
// call with a bias, with a bias and a post-op, and with beta 1, in an f32
// and in a bf16 destination, and nothing past the tile's columns.  A table
// that named the kernel of another row count, or at 32 columns the kernel
// of the wrong run count for the columns of its tile, would store other
// values or other cells.
TEST(NativeBrgemmHardeningKernel, GeneralKernelsStoreTheBitsOfTheirEntries) {
    if (!nat::detect_uarch().avx512bf16) GTEST_SKIP() << "needs AVX512-BF16";
    std::mt19937 gen(31);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    constexpr uint16_t kUntouched = 0x7fc1;
    struct form_t {
        float beta;
        bool bias;
        nat::fused_postop_t op;
    };
    const form_t forms[] = {{0.0f, true, nat::fused_postop_t::none},
            {0.0f, true, nat::fused_postop_t::relu},
            {0.0f, false, nat::fused_postop_t::relu},
            {1.0f, false, nat::fused_postop_t::none}};
    int bad = 0, calls = 0, masked_calls = 0;
    for (const int nr : {16, 32}) {
        const nat::bf16_brgemm_fn_t *general
                = nat::bf16_brgemm_general_table(nr);
        const nat::bf16_brgemm_masked_fn_t *masked
                = nat::bf16_brgemm_masked_table(nr);
        ASSERT_NE(general, nullptr) << nr;
        ASSERT_NE(masked, nullptr) << nr;
        const int b_stride = 2 * nr, ld = nr + 5;
        for (const int K : {1, 31, 64}) {
            std::vector<uint16_t> a(static_cast<size_t>(12) * K),
                    b(static_cast<size_t>((K + 1) / 2) * b_stride);
            std::vector<float> bias(nr), c0(static_cast<size_t>(12) * ld);
            for (uint16_t &x : a)
                x = bf16_of(dist(gen));
            for (uint16_t &x : b)
                x = bf16_of(dist(gen));
            for (float &x : bias)
                x = dist(gen);
            for (float &x : c0)
                x = dist(gen);
            for (const form_t &f : forms) {
                // want / got: the f32 destination of the call (which beta
                // reads), then its bf16 destination.
                const auto compare = [&](int mr, int cols, const auto &entry,
                                             const auto &kernel) {
                    const size_t n = static_cast<size_t>(mr) * ld;
                    std::vector<float> want(c0.begin(), c0.begin() + n),
                            got(want), scratch_a(want), scratch_b(want);
                    std::vector<uint16_t> want16(n, kUntouched),
                            got16(n, kUntouched);
                    entry(want.data(), nullptr, 0);
                    kernel(got.data(), nullptr, 0);
                    entry(scratch_a.data(), want16.data(), ld);
                    kernel(scratch_b.data(), got16.data(), ld);
                    for (int r = 0; r < mr; ++r) {
                        for (int j = 0; j < ld; ++j) {
                            const size_t i = static_cast<size_t>(r) * ld + j;
                            bad += bits_of(got[i]) != bits_of(want[i]);
                            bad += got16[i] != want16[i];
                            if (j < cols) continue;
                            bad += bits_of(got[i]) != bits_of(c0[i]);
                            bad += got16[i] != kUntouched;
                        }
                    }
                };
                const float *bias_of = f.bias ? bias.data() : nullptr;
                for (int mr = 1; mr <= (nr == 16 ? 6 : 12); ++mr) {
                    const nat::bf16_brgemm_fn_t entry
                            = nat::select_bf16_brgemm_tall_kernel(mr, nr);
                    ASSERT_NE(entry, nullptr) << nr << " " << mr;
                    ASSERT_NE(general[mr], nullptr) << nr << " " << mr;
                    const auto run = [&](nat::bf16_brgemm_fn_t fn) {
                        return [&, fn](float *c, uint16_t *c16, int ld16) {
                            fn(a.data(), K, b.data(), b_stride, c, ld, K, K,
                                    f.beta, bias_of, f.op, c16, ld16);
                        };
                    };
                    compare(mr, nr, run(entry), run(general[mr]));
                    ++calls;
                }
                for (int cols = 1; cols <= nr; ++cols) {
                    const nat::bf16_brgemm_masked_fn_t *general_masked
                            = nat::bf16_brgemm_general_masked_table(nr, cols);
                    ASSERT_NE(general_masked, nullptr) << nr << " " << cols;
                    for (const int mr : {1, 5, 12}) {
                        ASSERT_NE(general_masked[mr], nullptr)
                                << nr << " " << mr;
                        const auto run = [&](nat::bf16_brgemm_masked_fn_t fn) {
                            return [&, fn](float *c, uint16_t *c16, int ld16) {
                                fn(a.data(), K, b.data(), b_stride, c, ld, K, K,
                                        f.beta, bias_of, f.op, c16, ld16, cols);
                            };
                        };
                        compare(mr, cols, run(masked[mr]),
                                run(general_masked[mr]));
                        ++masked_calls;
                    }
                }
            }
        }
    }
    EXPECT_EQ(bad, 0);
    EXPECT_EQ(calls, 3 * 4 * (6 + 12));
    EXPECT_EQ(masked_calls, 3 * 4 * 3 * (16 + 32));
}

// A call in K passes of BK (BK < K) sums the K pairs in the order of one
// pass, so that with an even BK it stores the bits of the call of one pass:
// the entries, which no caller of the library gives a BK below K, go on to
// kernels of their own for such a call (the plain kernel of K passes, and
// the general one), and those have the bits of the kernels of one pass, for
// a plain call and for one with a bias and a post-op, into an f32 and into
// a bf16 destination, at every row count of both widths and for masked
// tiles of each run count.
TEST(NativeBrgemmHardeningKernel, KPassesStoreTheBitsOfOnePass) {
    if (!nat::detect_uarch().avx512bf16) GTEST_SKIP() << "needs AVX512-BF16";
    std::mt19937 gen(37);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    constexpr uint16_t kUntouched = 0x7fc1;
    constexpr float kUntouchedF32 = -7.0f;
    int bad = 0, calls = 0, masked_calls = 0;
    for (const int nr : {16, 32}) {
        const nat::bf16_brgemm_masked_fn_t *masked
                = nat::bf16_brgemm_masked_table(nr);
        ASSERT_NE(masked, nullptr) << nr;
        const int b_stride = 2 * nr, ld = nr + 5;
        for (const int K : {31, 64}) {
            std::vector<uint16_t> a(static_cast<size_t>(12) * K),
                    b(static_cast<size_t>((K + 1) / 2) * b_stride);
            std::vector<float> bias(nr);
            for (uint16_t &x : a)
                x = bf16_of(dist(gen));
            for (uint16_t &x : b)
                x = bf16_of(dist(gen));
            for (float &x : bias)
                x = dist(gen);
            // run(BK, c, c_bf16, ld_bf16) calls a kernel in passes of BK.
            const auto compare
                    = [&](int mr, int cols, int BK, const auto &run) {
                const size_t n = static_cast<size_t>(mr) * ld;
                std::vector<float> want(n, kUntouchedF32),
                        got(n, kUntouchedF32), scratch(n);
                std::vector<uint16_t> want16(n, kUntouched),
                        got16(n, kUntouched);
                run(K, want.data(), nullptr, 0);
                run(BK, got.data(), nullptr, 0);
                run(K, scratch.data(), want16.data(), ld);
                run(BK, scratch.data(), got16.data(), ld);
                for (int r = 0; r < mr; ++r) {
                    for (int j = 0; j < ld; ++j) {
                        const size_t i = static_cast<size_t>(r) * ld + j;
                        bad += bits_of(got[i]) != bits_of(want[i]);
                        bad += got16[i] != want16[i];
                        if (j < cols) continue;
                        bad += bits_of(got[i]) != bits_of(kUntouchedF32);
                        bad += got16[i] != kUntouched;
                    }
                }
            };
            for (const bool plain : {true, false}) {
                const float *bias_of = plain ? nullptr : bias.data();
                const nat::fused_postop_t op = plain
                        ? nat::fused_postop_t::none
                        : nat::fused_postop_t::relu;
                for (const int BK : {2, 8}) {
                    for (int mr = 1; mr <= (nr == 16 ? 6 : 12); ++mr) {
                        const nat::bf16_brgemm_fn_t entry
                                = nat::select_bf16_brgemm_tall_kernel(mr, nr);
                        ASSERT_NE(entry, nullptr) << nr << " " << mr;
                        compare(mr, nr, BK,
                                [&](int bk, float *c, uint16_t *c16, int ld16) {
                            entry(a.data(), K, b.data(), b_stride, c, ld, K, bk,
                                    0.0f, bias_of, op, c16, ld16);
                        });
                        ++calls;
                    }
                    for (const int cols : {1, nr / 2 + 1, nr - 1})
                        for (const int mr : {1, 5, 12}) {
                            compare(mr, cols, BK,
                                    [&](int bk, float *c, uint16_t *c16,
                                            int ld16) {
                                masked[mr](a.data(), K, b.data(), b_stride, c,
                                        ld, K, bk, 0.0f, bias_of, op, c16, ld16,
                                        cols);
                            });
                            ++masked_calls;
                        }
                }
            }
        }
    }
    EXPECT_EQ(bad, 0);
    EXPECT_EQ(calls, 2 * 2 * 2 * (6 + 12));
    EXPECT_EQ(masked_calls, 2 * 2 * 2 * 2 * 3 * 3);
}

// With beta 1 the masked kernels read and write C's first cols columns only:
// the full kernel's bits there from the same C, and nothing past them.
TEST(NativeBrgemmHardeningKernel, MaskedKernelsReadOnlyTheirColumnsOfC) {
    if (!nat::detect_uarch().avx512bf16) GTEST_SKIP() << "needs AVX512-BF16";
    std::mt19937 gen(11);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    constexpr float kUntouched = -7.0f;
    constexpr int K = 31;
    int bad = 0;
    for (const int nr : {16, 32}) {
        const nat::bf16_brgemm_masked_fn_t *masked
                = nat::bf16_brgemm_masked_table(nr);
        ASSERT_NE(masked, nullptr) << nr;
        const int b_stride = 2 * nr;
        std::vector<uint16_t> a(static_cast<size_t>(12) * K),
                b(static_cast<size_t>((K + 1) / 2) * b_stride);
        for (uint16_t &x : a)
            x = bf16_of(dist(gen));
        for (uint16_t &x : b)
            x = bf16_of(dist(gen));
        for (const int mr : {1, nr == 16 ? 6 : 12}) {
            const nat::bf16_brgemm_fn_t full
                    = nat::select_bf16_brgemm_tall_kernel(mr, nr);
            ASSERT_NE(full, nullptr) << nr << " " << mr;
            const size_t n = static_cast<size_t>(mr) * nr;
            std::vector<float> c0(n);
            for (float &x : c0)
                x = dist(gen);
            std::vector<float> want(c0);
            full(a.data(), K, b.data(), b_stride, want.data(), nr, K, K, 1.0f,
                    nullptr, nat::fused_postop_t::none, nullptr, 0);
            for (const int cols : {1, nr / 2 + 1, nr - 1}) {
                std::vector<float> got(n);
                for (size_t i = 0; i < n; ++i)
                    got[i] = static_cast<int>(i % nr) < cols ? c0[i]
                                                             : kUntouched;
                masked[mr](a.data(), K, b.data(), b_stride, got.data(), nr, K,
                        K, 1.0f, nullptr, nat::fused_postop_t::none, nullptr, 0,
                        cols);
                for (size_t i = 0; i < n; ++i)
                    bad += static_cast<int>(i % nr) < cols
                            ? bits_of(got[i]) != bits_of(want[i])
                            : got[i] != kUntouched;
            }
        }
    }
    EXPECT_EQ(bad, 0);
}

/// f rounded to bf16 to nearest even by integer arithmetic, a NaN quieted
/// (its upper half with the quiet bit set): the oracle of the bf16 stores.
uint16_t bf16_rne_of(uint32_t f) {
    if ((f & 0x7FFFFFFFu) > 0x7F800000u)
        return static_cast<uint16_t>((f >> 16) | 0x40u);
    return static_cast<uint16_t>((f + 0x7FFFu + ((f >> 16) & 1u)) >> 16);
}

bool f32_bits_subnormal(uint32_t f) {
    return (f & 0x7F800000u) == 0 && (f & 0x007FFFFFu) != 0;
}

/// The BF16 kernels of the native registry: full, masked or paired tiles of
/// nr columns and 1 .. rows rows.
struct bf16_kernel_t {
    const char *name;
    int nr, rows;
    bool masked, paired;
};

constexpr int kBf16Kernels = 5;
const bf16_kernel_t kBf16KernelList[kBf16Kernels] = {
        {"full 32", 32, 12, false, false}, {"full 16", 16, 6, false, false},
        {"masked 32", 32, 12, true, false}, {"masked 16", 16, 12, true, false},
        {"paired", 32, 12, false, true}};

/// Kernel k's call of mr rows over cols columns (all of them unless
/// masked) of the sums over K = 2 of A (rows K apart) and B (one VNNI pair
/// row of k.nr columns), with bias and op: an f32 store at C, or a bf16
/// store at C_bf16 when that is set.
void bf16_kernel_store(const bf16_kernel_t &k, int mr, int cols,
        const uint16_t *A, const uint16_t *B, const float *bias,
        nat::fused_postop_t op, float *C, uint16_t *C_bf16) {
    constexpr int K = 2;
    const int b_stride = 2 * k.nr;
    const int ldh = C_bf16 != nullptr ? k.nr : 0;
    if (k.paired)
        nat::bf16_brgemm_paired_table()[mr](A, K, B, b_stride, 32, C, k.nr, K,
                K, 0.0f, bias, op, C_bf16, ldh);
    else if (k.masked)
        nat::bf16_brgemm_masked_table(k.nr)[mr](A, K, B, b_stride, C, k.nr, K,
                K, 0.0f, bias, op, C_bf16, ldh, cols);
    else
        nat::select_bf16_brgemm_tall_kernel(mr, k.nr)(
                A, K, B, b_stride, C, k.nr, K, K, 0.0f, bias, op, C_bf16, ldh);
}

/// What the compared bf16 stores held, and per kernel the tiles that held a
/// subnormal value (stored by the integer rounding again) and the others
/// (by the conversion instruction alone).
struct bf16_stores_seen_t {
    int64_t values = 0, bad = 0, subnormal = 0, ties = 0, nan = 0, inf = 0,
            to_inf = 0;
    int64_t again[kBf16Kernels] = {};
    int64_t cvt[kBf16Kernels] = {};
};

/// One tile of kernel ki stored both ways: its bf16 store must be the
/// oracle's rounding of its f32 store, and neither may write a column past
/// cols, nor the bf16 store C.
void compare_bf16_store(int ki, int mr, int cols, const uint16_t *A,
        const uint16_t *B, const float *bias, nat::fused_postop_t op,
        bf16_stores_seen_t &seen) {
    const bf16_kernel_t &k = kBf16KernelList[ki];
    constexpr uint16_t kUntouched = 0x7fc1;
    const uint32_t untouched = bits_of(-7.0f);
    const size_t n = static_cast<size_t>(mr) * k.nr;
    std::vector<float> c32(n, from_bits(untouched)), c(c32);
    std::vector<uint16_t> c16(n, kUntouched);
    bf16_kernel_store(k, mr, cols, A, B, bias, op, c32.data(), nullptr);
    bf16_kernel_store(k, mr, cols, A, B, bias, op, c.data(), c16.data());
    bool subnormal = false;
    for (size_t i = 0; i < n; ++i) {
        seen.bad += bits_of(c[i]) != untouched;
        if (static_cast<int>(i % k.nr) >= cols) {
            seen.bad += c16[i] != kUntouched || bits_of(c32[i]) != untouched;
            continue;
        }
        const uint32_t v = bits_of(c32[i]), mag = v & 0x7FFFFFFFu;
        const uint16_t want = bf16_rne_of(v);
        ++seen.values;
        subnormal = subnormal || f32_bits_subnormal(v);
        seen.subnormal += f32_bits_subnormal(v);
        seen.ties += mag < 0x7F800000u && (v & 0xFFFFu) == 0x8000u;
        seen.nan += mag > 0x7F800000u;
        seen.inf += mag == 0x7F800000u;
        seen.to_inf += mag < 0x7F800000u && (want & 0x7FFFu) == 0x7F80u;
        if (c16[i] != want && seen.bad++ < 5)
            ADD_FAILURE() << k.name << " mr " << mr << " cols " << cols
                          << " element " << i << ": f32 " << std::hex << v
                          << " bf16 " << c16[i] << " want " << want;
    }
    ++(subnormal ? seen.again : seen.cvt)[ki];
}

// The BF16 kernels' bf16 stores (vcvtneps2bf16 for a tile, and the integer
// rounding again for a tile with a subnormal value, which the instruction
// takes for zero) store the integer round-to-nearest-even of the f32 values
// the same call stores without C_bf16: for every kernel (full tiles of 1 ..
// 12 rows at 32 columns and 1 .. 6 at 16, masked tiles of 1 .. 12 rows and
// every column count at both, paired tiles of 1 .. 12 rows), without a bias
// and with one, with no post-op and with relu.  Over sums that hold every
// rounding case (ties to even and to odd, values that round to infinity,
// infinities, NaN and a signalling NaN), and over sums of 2^-125 whose bias
// makes values subnormal (2^-127 from -1.5 * 2^-126, subnormal ties, one
// rounding to FLT_MIN, negative ones) in tiles of no subnormal value (the
// conversion alone), of one, of some and of all (the rounding again).  The
// columns past a masked tile, and C beside C_bf16, keep their bytes.  Also
// under FTZ and DAZ, where no value is subnormal.
TEST(NativeBrgemmHardeningKernel, Bf16StoresRoundToNearestEven) {
    if (!nat::detect_uarch().avx512bf16 || !nat::native_base_isa())
        GTEST_SKIP() << "needs AVX512-BF16 and AVX-512 F / BW / VL / DQ";
    std::mt19937 gen(5);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    // The sums t + s * d of the rows (1, s) of A over the columns (t, d) of
    // B.
    const float scales[12] = {1.0f, 0.0f, 0.5f, 1.5f, -1.0f, 2.0f, 0.75f, 1.25f,
            -0.5f, 3.0f, 0.25f, -2.0f};
    std::vector<uint16_t> sum_a(24);
    for (int m = 0; m < 12; ++m) {
        sum_a[2 * m] = 0x3F80;
        sum_a[2 * m + 1] = bf16_of(scales[m]);
    }
    std::vector<std::pair<uint16_t, uint16_t>> pairs = {
            {0x3F80, 0x3B80}, // 1 + s * 2^-8: a tie to even at s = 1
            {0x3F81, 0x3B80}, // a tie to odd at s = 1
            {0xBF81, 0x3B80},
            {0x7F7F, 0x7B00}, // the largest bf16 + s 2^119: Inf at s = 1
            {0xFF7F, 0x7B00}, {0x7F80, 0x3F80}, // Inf
            {0xFF80, 0x3F80}, // -Inf
            {0x7FC1, 0x3F80}, // NaN
            {0x7F81, 0x3F80}, // a signalling NaN
            {0x3F80, 0xBF80}}; // 1 - s
    while (pairs.size() < 16)
        pairs.push_back({bf16_of(dist(gen)), bf16_of(dist(gen))});
    // A = B = 2^-63: every sum 2^-125, which a bias takes to its value.
    const std::vector<uint16_t> tiny_a(24, 0x2000);
    const float tiny_sum = std::ldexp(1.0f, -125);
    const auto to = [&](uint32_t value) { return from_bits(value) - tiny_sum; };
    const float tie_odd = from_bits(0x3F818000u);
    const std::vector<float> normal_bias = {0.75f, from_bits(0x3F808000u),
            tie_odd, std::numeric_limits<float>::max(), from_bits(0x7F7F8000u),
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(), from_bits(0x7F800001u),
            -1.25f, -tie_odd};
    const std::vector<float> subnormal_bias = {-1.5f * std::ldexp(1.0f, -126),
            to(0x00208000u), to(0x00218000u), to(0x007F8000u), to(0x00000001u),
            -tiny_sum - std::ldexp(1.0f, -148),
            -tiny_sum - 3 * std::ldexp(1.0f, -148)};
    // B and the bias of trial t over nr columns: of the sums, or of 2^-125
    // with a bias that leaves no value subnormal (t % 4 == 0), one (1),
    // some (2) or every one (3).
    const auto inputs = [&](int nr, bool tiny, int t, std::vector<uint16_t> &b,
                                std::vector<float> &bias) {
        b.assign(static_cast<size_t>(2) * nr, 0x2000);
        bias.assign(nr, 0.0f);
        const size_t nn = normal_bias.size(), ns = subnormal_bias.size();
        for (int c = 0; c < nr; ++c) {
            const float normal = normal_bias[(c + t) % nn];
            const float sub = subnormal_bias[(c + t) % ns];
            if (!tiny) {
                const auto &pr = pairs[(c + t) % pairs.size()];
                b[2 * c] = pr.first;
                b[2 * c + 1] = pr.second;
                bias[c] = c % 2 == 0 ? -0.0f : dist(gen);
            } else if (t % 4 == 0) {
                bias[c] = normal;
            } else if (t % 4 == 1) {
                bias[c] = c == (5 * t) % nr ? sub : normal;
            } else if (t % 4 == 2) {
                bias[c] = c % 3 == 0 ? sub : normal;
            } else {
                bias[c] = sub;
            }
        }
    };
    const auto compare_all = [&](bf16_stores_seen_t &seen) {
        std::vector<uint16_t> b;
        std::vector<float> bias;
        for (int ki = 0; ki < kBf16Kernels; ++ki) {
            const bf16_kernel_t &k = kBf16KernelList[ki];
            for (const bool tiny : {false, true})
                for (int t = 0; t < 8; ++t) {
                    inputs(k.nr, tiny, t, b, bias);
                    const uint16_t *a = tiny ? tiny_a.data() : sum_a.data();
                    for (int mr = 1; mr <= k.rows; ++mr)
                        for (const float *bp : {
                                     static_cast<const float *>(nullptr),
                                     static_cast<const float *>(bias.data())})
                            for (const nat::fused_postop_t op :
                                    {nat::fused_postop_t::none,
                                            nat::fused_postop_t::relu})
                                for (int cols = k.masked ? 1 : k.nr;
                                        cols <= k.nr; ++cols)
                                    compare_bf16_store(ki, mr, cols, a,
                                            b.data(), bp, op, seen);
                }
        }
    };
    bf16_stores_seen_t seen;
    compare_all(seen);
    EXPECT_EQ(seen.bad, 0);
    EXPECT_GT(seen.subnormal, 0);
    EXPECT_GT(seen.ties, 0);
    EXPECT_GT(seen.nan, 0);
    EXPECT_GT(seen.inf, 0);
    EXPECT_GT(seen.to_inf, 0);
    for (int ki = 0; ki < kBf16Kernels; ++ki) {
        EXPECT_GT(seen.again[ki], 0)
                << kBf16KernelList[ki].name << ": no tile rounded again";
        EXPECT_GT(seen.cvt[ki], 0)
                << kBf16KernelList[ki].name << ": no tile converted alone";
    }
    const unsigned int csr = _mm_getcsr();
    _mm_setcsr(csr | 0x8040);
    bf16_stores_seen_t ftz;
    compare_all(ftz);
    _mm_setcsr(csr);
    EXPECT_EQ(ftz.bad, 0) << "under FTZ and DAZ";
    EXPECT_EQ(ftz.subnormal, 0) << "under FTZ and DAZ";
}

// The native route needs AVX-512 F, BW, VL and DQ and FMA besides its dot
// product instructions; every CPU with AVX512-BF16 or AVX512-VNNI has them.
TEST(NativeBrgemmHardeningIsa, BaseIsaComesWithTheDotProducts) {
    const nat::UarchParams &u = nat::detect_uarch();
    if (!u.avx512bf16 && !u.avx512vnni)
        GTEST_SKIP() << "needs AVX512-BF16 or AVX512-VNNI";
    EXPECT_TRUE(nat::native_base_isa());
}

} // namespace
