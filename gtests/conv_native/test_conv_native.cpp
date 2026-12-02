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

// The native direct convolution against the f64 oracle: the heuristic's plan
// and plans overriding each of its fields (both kernels, staged inputs, tile
// rows, splits), prepacked and cached filters.

#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "conv_test_utils.hpp"
#include "lowoha_operators/conv/conv_native/common/conv_native_format.hpp"
#include "lowoha_operators/conv/conv_native/common/conv_native_pack.hpp"
#include "lowoha_operators/conv/conv_native/native_conv.hpp"
#include "lowoha_operators/conv/conv_native/planner/conv_native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"

using namespace conv_test;
using zendnnl::error_handling::status_t;
namespace nat = zendnnl::lowoha::conv::native;
namespace lc = zendnnl::lowoha::conv;

namespace {

constexpr const char *kConfigEnv = "ZENDNNL_CONV_NATIVE_CONFIG";

/// ZENDNNL_CONV_NATIVE_CONFIG = cfg (unset when empty) while it lives.
class config_scope_t {
public:
    explicit config_scope_t(const std::string &cfg) {
        env_.emplace(kConfigEnv, cfg.empty() ? nullptr : cfg.c_str());
        nat::conv_native_reload_config();
    }
    ~config_scope_t() {
        env_.reset();
        nat::conv_native_reload_config();
    }

private:
    std::optional<env_scope_t> env_;
};

bool native_isa(const conv_case &c) {
    const auto &hw = zendnnl::lowoha::matmul::native::native_hw();
    return hw.base_isa
            && (c.int8() ? hw.uarch.avx512vnni : hw.uarch.avx512bf16);
}

/// Runs c on the native algorithm, which must take it.
::testing::AssertionResult run_native(
        const conv_case &c, conv_data &d, bool weights_const = false) {
    const uint64_t before = nat::native_conv_runs();
    const status_t s
            = run_conv(c, d, conv_algo_t::native_direct, weights_const);
    if (s != status_t::success)
        return ::testing::AssertionFailure() << "status " << int(s);
    if (nat::native_conv_runs() != before + 1)
        return ::testing::AssertionFailure() << "native declined the call";
    return ::testing::AssertionSuccess();
}

/// The sweeps' thread counts: a team of 16, and an odd one, whatever the
/// runner's OpenMP setting.
constexpr int kSweepThreads[] = {16, 5};

/// The heuristic's plan, then plans that override each of its fields.
const std::vector<std::string> &plan_configs() {
    static const std::vector<std::string> v {"", "kernel=per_tap", "staged=1",
            "staged=0", "mode=rows", "mode=flat",
            "mr=5:oc_blocks=1:row_chunks=3:tiles_outer=1", "mr=1:tiles_outer=0",
            "kernel=per_tap:staged=1:mr=7", "chunk_pixels=13:mr=12",
            "oc_threads=2:tiles_outer=1", "oc_threads=4:oc_blocks=1:mr=3",
            "nr=32", "nr=64:mr=3:tiles_outer=1",
            "nr=64:oc_threads=2:oc_blocks=2", "nr=64:mode=flat:mr=5",
            "row_group=1", "row_group=3:staged=0",
            "row_group=4:mr=2:row_chunks=2:staged=0",
            "row_group=6:nr=32:mr=4:staged=0:tiles_outer=1",
            "row_group=5:kernel=per_tap:staged=0",
            // Past the problem (taken as all of it), and past int64
            // (ignored).
            "chunk_pixels=9223372036854775807",
            "mode=flat:chunk_pixels=9223372036854775807",
            "mode=flat:chunk_pixels=99999999999999999999"};
    return v;
}

std::string case_name(const ::testing::TestParamInfo<conv_case> &info) {
    return info.param.name() + "_" + std::to_string(info.index);
}

class ConvNativeInt8 : public ::testing::TestWithParam<conv_case> {};
class ConvNativeBf16 : public ::testing::TestWithParam<conv_case> {};
class ConvNativeChain : public ::testing::TestWithParam<conv_case> {};

/// A few cases of each family and filter layout, the stem's fold among them.
std::vector<conv_case> pack_cases() {
    std::vector<conv_case> v;
    conv_case c;
    c.fusion = fusion_t::add_relu;
    for (const auto layout : {conv_weight_layout_t::oihw,
                 conv_weight_layout_t::ohwi, conv_weight_layout_t::hwio}) {
        c.layout = layout;
        v.push_back(c);
    }
    conv_case stem = c;
    stem.kh = stem.kw = 7;
    stem.sh = stem.sw = 2;
    stem.pt = stem.pl = stem.pb = stem.pr = 3;
    stem.ic = 3;
    stem.oc = 64;
    stem.ih = stem.iw = 20;
    v.push_back(stem);
    conv_case bf = c;
    bf.src = data_type_t::bf16;
    bf.dst = data_type_t::bf16;
    bf.kh = bf.kw = 1;
    bf.pt = bf.pl = bf.pb = bf.pr = 0;
    bf.ic = 64;
    bf.oc = 40;
    v.push_back(bf);
    return v;
}

} // namespace

TEST_P(ConvNativeInt8, EveryPlanMatchesOracle) {
    if (!native_isa(GetParam())) GTEST_SKIP() << "no AVX512-VNNI";
    for (const int threads : kSweepThreads) {
        conv_case c = GetParam();
        c.threads = threads;
        for (const std::string &cfg : plan_configs()) {
            SCOPED_TRACE(std::string(kConfigEnv) + "=" + cfg + " threads "
                    + std::to_string(threads));
            config_scope_t scope(cfg);
            conv_data d = make_data(c);
            ASSERT_TRUE(run_native(c, d));
            EXPECT_EQ(check_output(c, d), "");
        }
    }
}

// Every forced plan of the sweeps takes effect on some case: each clause of
// it shows in that case's plan line. The clauses past the problem, or past
// int64, are not taken as asked.
TEST(ConvNative, EveryForcedPlanTakesEffectSomewhere) {
    std::vector<std::pair<conv_case, conv_data>> cases;
    for (const std::vector<conv_case> &list : {int8_cases(), bf16_cases()})
        for (conv_case c : list) {
            if (!native_isa(c)) continue;
            for (const int threads : kSweepThreads) {
                c.threads = threads;
                cases.emplace_back(c, make_data(c));
            }
        }
    if (cases.empty()) GTEST_SKIP() << "no native kernels";
    const auto shows = [](const std::string &line, const std::string &field) {
        const size_t at = line.find(" " + field);
        const size_t end = at + 1 + field.size();
        return at != std::string::npos
                && (end == line.size() || line[end] == ' ');
    };
    for (const std::string &cfg : plan_configs()) {
        if (cfg.empty() || cfg.find("chunk_pixels=9") != std::string::npos)
            continue;
        SCOPED_TRACE(cfg);
        config_scope_t scope(cfg);
        int hits = 0;
        for (auto &[c, d] : cases) {
            const std::string line = lc::conv_native_plan_line(
                    make_params(c, d, conv_algo_t::native_direct));
            bool all = true;
            size_t from = 0;
            while (all && from <= cfg.size()) {
                const size_t to = std::min(cfg.find(':', from), cfg.size());
                all = shows(line, cfg.substr(from, to - from));
                from = to + 1;
            }
            hits += all ? 1 : 0;
        }
        EXPECT_GT(hits, 0);
    }
}

INSTANTIATE_TEST_SUITE_P(
        Sweep, ConvNativeInt8, ::testing::ValuesIn(int8_cases()), case_name);

TEST_P(ConvNativeBf16, EveryPlanMatchesOracle) {
    if (!native_isa(GetParam())) GTEST_SKIP() << "no AVX512-BF16";
    for (const int threads : kSweepThreads) {
        conv_case c = GetParam();
        c.threads = threads;
        for (const std::string &cfg : plan_configs()) {
            SCOPED_TRACE(std::string(kConfigEnv) + "=" + cfg + " threads "
                    + std::to_string(threads));
            config_scope_t scope(cfg);
            conv_data d = make_data(c);
            ASSERT_TRUE(run_native(c, d));
            EXPECT_EQ(check_output(c, d), "");
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
        Sweep, ConvNativeBf16, ::testing::ValuesIn(bf16_cases()), case_name);

// Every post-op chain on the native convolution, under the heuristic's plan
// and the per-tap kernels'.
TEST_P(ConvNativeChain, MatchesOracle) {
    if (!native_isa(GetParam()))
        GTEST_SKIP() << "no native kernels of these types";
    for (const int threads : kSweepThreads) {
        conv_case c = GetParam();
        c.threads = threads;
        for (const std::string cfg : {"", "kernel=per_tap"}) {
            SCOPED_TRACE(std::string(kConfigEnv) + "=" + cfg + " threads "
                    + std::to_string(threads));
            config_scope_t scope(cfg);
            conv_data d = make_data(c);
            ASSERT_TRUE(run_native(c, d));
            EXPECT_EQ(check_output(c, d), "");
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
        Chains, ConvNativeChain, ::testing::ValuesIn(chain_cases()), case_name);

// A filter conv_native_prepack wrote, passed with the native layout, gives
// the bytes of the same call over the filter as it is.
TEST(ConvNative, PrepackedFilterWritesTheBytesOfTheUnpackedOne) {
    for (const conv_case &c : pack_cases()) {
        if (!native_isa(c)) continue;
        SCOPED_TRACE(c.name());
        conv_data d = make_data(c);
        ASSERT_TRUE(run_native(c, d));
        conv_data e = make_data(c);
        conv_params params = make_params(c, e, conv_algo_t::native_direct);
        const size_t bytes = lc::conv_native_packed_bytes(params);
        ASSERT_GT(bytes, 0u);
        bytes_t packed(bytes);
        ASSERT_EQ(
                lc::conv_native_prepack(e.filter.data(), packed.data(), params),
                status_t::success);
        params.weight_layout = conv_weight_layout_t::native;
        const uint64_t before = nat::native_conv_runs();
        ASSERT_EQ(lc::conv_direct(e.input.data(), packed.data(),
                          c.bias_dt == data_type_t::none ? nullptr
                                                         : e.bias.data(),
                          e.output.data(), true, params),
                status_t::success);
        EXPECT_EQ(nat::native_conv_runs(), before + 1);
        EXPECT_EQ(e.output, d.output);
    }
}

// A packed filter of other dims is refused, not read.
TEST(ConvNative, PackedFilterOfOtherDimsFails) {
    conv_case c;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    conv_params params = make_params(c, d, conv_algo_t::native_direct);
    bytes_t packed(lc::conv_native_packed_bytes(params));
    ASSERT_EQ(lc::conv_native_prepack(d.filter.data(), packed.data(), params),
            status_t::success);
    conv_case other = c;
    other.oc = 64;
    conv_data e = make_data(other);
    conv_params p2 = make_params(other, e, conv_algo_t::native_direct);
    p2.weight_layout = conv_weight_layout_t::native;
    EXPECT_NE(lc::conv_direct(e.input.data(), packed.data(), e.bias.data(),
                      e.output.data(), true, p2),
            status_t::success);
    // Nothing written.
    conv_data untouched = e;
    reset_output(other, untouched);
    EXPECT_EQ(e.output, untouched.output);
}

// A constant filter is packed once and cached by its address: the second
// call reads the cached pack and writes the same bytes; a change of every
// value at the same address, the sampled words among them, is packed again
// (a change outside them needs a clear, below).
TEST(ConvNative, CachedFilterFollowsTheFilterValues) {
    conv_case c;
    c.fusion = fusion_t::add_relu;
    c.seed = 91;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    ASSERT_TRUE(run_native(c, d, true));
    const bytes_t first = d.output;
    EXPECT_EQ(check_output(c, d), "");
    ASSERT_TRUE(run_native(c, d, true));
    EXPECT_EQ(d.output, first);
    conv_case c2 = c;
    c2.seed = 92;
    const bytes_t changed = make_data(c2).filter;
    std::copy(changed.begin(), changed.end(), d.filter.begin());
    ASSERT_TRUE(run_native(c, d, true));
    const bytes_t cached = d.output;
    ASSERT_TRUE(run_native(c, d, false));
    EXPECT_EQ(cached, d.output);
    EXPECT_NE(cached, first);
}

// Filters the native convolution cannot run, whatever the call: a folded
// stem dilated along the width, and an INT8 reduction past the exact int32
// range, have no packed size and are not prepacked.
TEST(ConvNative, FiltersItCannotRunAreNotPacked) {
    conv_case stem;
    stem.kh = stem.kw = 7;
    stem.sh = stem.sw = 2;
    stem.pt = stem.pl = stem.pb = stem.pr = 3;
    stem.ic = 3;
    stem.oc = 64;
    stem.ih = stem.iw = 20;
    conv_case wide;
    wide.ic = 8192;
    wide.oc = 32;
    wide.ih = wide.iw = 3;
    for (const bool dilated_stem : {true, false}) {
        const conv_case &c = dilated_stem ? stem : wide;
        SCOPED_TRACE(c.name());
        conv_data d = make_data(c);
        conv_params p = make_params(c, d, conv_algo_t::native_direct);
        if (dilated_stem) p.dilation_w = 2;
        EXPECT_EQ(lc::conv_native_packed_bytes(p), 0u);
        bytes_t packed(1 << 20);
        EXPECT_EQ(lc::conv_native_prepack(d.filter.data(), packed.data(), p),
                status_t::failure);
    }
}

// Dims whose packed size, or any step toward it, leaves int64 have no packed
// filter; the largest dims within the bounds still have one.
TEST(ConvNative, PackedSizeOfHugeDimsIsRefused) {
    constexpr int64_t big = int64_t {1} << 62;
    constexpr int64_t i64max = std::numeric_limits<int64_t>::max();
    constexpr int64_t i32max = std::numeric_limits<int32_t>::max();
    struct dims_t {
        int64_t ic, oc, kh, kw;
    };
    for (const nat::conv_family_t family :
            {nat::conv_family_t::int8, nat::conv_family_t::bf16}) {
        for (const dims_t &d : {dims_t {16, 32, big, 4}, dims_t {2, 32, 1, big},
                     dims_t {i64max, 32, 1, 1}, dims_t {64, i64max, 1, 1},
                     dims_t {64, 32, i64max, i64max},
                     dims_t {i32max, i32max, i32max, i32max},
                     dims_t {i32max + int64_t {1}, 32, 1, 1}}) {
            nat::conv_pack_geom_t g;
            EXPECT_FALSE(nat::conv_pack_geom(family, d.ic, d.oc, d.kh, d.kw, g))
                    << d.ic << " " << d.oc << " " << d.kh << " " << d.kw;
        }
        nat::conv_pack_geom_t g;
        ASSERT_TRUE(nat::conv_pack_geom(family, i32max, 32, 1, 1, g));
        EXPECT_GT(g.total_bytes(), i32max);
    }
    conv_case c;
    conv_data d = make_data(c);
    conv_params p = make_params(c, d, conv_algo_t::native_direct);
    p.dims.in_channels = 16;
    p.dims.filter_height = static_cast<uint64_t>(big);
    p.dims.filter_width = 4;
    EXPECT_EQ(lc::conv_native_packed_bytes(p), 0u);
}

// A call the native convolution refuses runs on another algorithm and still
// matches: a 3-channel filter folded along its width under a width
// dilation, an INT8 reduction past 65793 elements (65792 still runs
// natively), and an input zero point outside the input type.
TEST(ConvNative, RefusedCallsRunOnAnotherAlgorithm) {
    conv_case base;
    if (!native_isa(base)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case stem;
    stem.kh = stem.kw = 7;
    stem.sh = stem.sw = 2;
    stem.pt = stem.pl = stem.pb = stem.pr = 3;
    stem.ic = 3;
    stem.oc = 64;
    stem.ih = stem.iw = 20;
    stem.dw = 2;
    conv_case wide;
    wide.kh = wide.kw = 1;
    wide.pt = wide.pl = wide.pb = wide.pr = 0;
    wide.ih = wide.iw = 2;
    wide.ic = 65796;
    conv_case fits = wide;
    fits.ic = 65792;
    for (const std::pair<conv_case, bool> &t :
            {std::pair<conv_case, bool> {stem, false}, {wide, false},
                    {fits, true}}) {
        const conv_case &c = t.first;
        SCOPED_TRACE(c.name());
        conv_data d = make_data(c);
        const uint64_t before = nat::native_conv_runs();
        ASSERT_EQ(
                run_conv(c, d, conv_algo_t::native_direct), status_t::success);
        EXPECT_EQ(nat::native_conv_runs(), before + (t.second ? 1 : 0));
        EXPECT_EQ(check_output(c, d), "");
    }
    conv_data d = make_data(base);
    d.src_zp[0] = 300;
    conv_data ref = d;
    ASSERT_EQ(run_conv(base, ref, conv_algo_t::reference), status_t::success);
    const uint64_t before = nat::native_conv_runs();
    ASSERT_EQ(run_conv(base, d, conv_algo_t::native_direct), status_t::success);
    EXPECT_EQ(nat::native_conv_runs(), before);
    EXPECT_EQ(compare_outputs(base, ref.output, d.output), "");
}

// Grouped and depthwise filters, which no packed filter holds, have no packed
// size, are not prepacked, and the native convolution declines their calls.
TEST(ConvNative, GroupedFiltersAreNotPacked) {
    conv_case c;
    c.ic = c.oc = 32;
    c.src = data_type_t::bf16;
    c.dst = data_type_t::bf16;
    for (const bool depthwise : {false, true}) {
        SCOPED_TRACE(depthwise ? "depthwise" : "grouped");
        conv_data d = make_data(c);
        conv_params p = make_params(c, d, conv_algo_t::native_direct);
        p.weight_layout = conv_weight_layout_t::hwio;
        p.depthwise.groups = depthwise ? 32 : 2;
        p.depthwise.is_depthwise = depthwise;
        EXPECT_EQ(lc::conv_native_packed_bytes(p), 0u);
        bytes_t packed(1 << 20);
        EXPECT_EQ(lc::conv_native_prepack(d.filter.data(), packed.data(), p),
                status_t::failure);
        const std::string line = lc::conv_native_plan_line(p);
        EXPECT_NE(line.find("declined: a grouped or depthwise"),
                std::string::npos)
                << line;
    }
}

// The cache finds a constant filter again while its 8 sampled words of 8
// bytes hash as at its pack: a refill at the same address that changes only
// other bytes keeps the old pack, until clear_conv_native_weight_caches.
namespace {

/// An exit handler: native calls over a constant and another filter, and the
/// clear; exits 1 on a wrong output.
void run_at_exit() {
    conv_case c;
    c.seed = 98;
    if (!native_isa(c)) return;
    conv_data d = make_data(c);
    for (const bool weights_const : {true, false})
        if (!run_native(c, d, weights_const) || !check_output(c, d).empty())
            std::_Exit(1);
    lc::clear_conv_native_weight_caches();
}

/// A byte of a filter of bytes bytes that no word the cache samples covers
/// (words at (bytes - 8) * s / 7, s < 8); bytes when there is none.
int64_t unsampled_byte(int64_t bytes) {
    int64_t b = 0;
    for (; b < bytes; ++b) {
        bool sampled = false;
        for (int s = 0; s < 8; ++s) {
            const int64_t off = (bytes - 8) * s / 7;
            sampled = sampled || (b >= off && b < off + 8);
        }
        if (!sampled) break;
    }
    return b;
}

} // namespace

TEST(ConvNative, CachedFilterChangedOutsideItsSamplesNeedsAClear) {
    conv_case c;
    c.seed = 93;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    ASSERT_TRUE(run_native(c, d, true));
    const bytes_t packed_result = d.output;
    const int64_t bytes = static_cast<int64_t>(d.filter.size());
    const int64_t b = unsampled_byte(bytes);
    ASSERT_LT(b, bytes);
    d.filter[static_cast<size_t>(b)]
            = static_cast<uint8_t>(d.filter[static_cast<size_t>(b)] ^ 0x5a);
    ASSERT_TRUE(run_native(c, d, true));
    EXPECT_EQ(d.output, packed_result);
    // The same filter values at a fresh address, uncached.
    conv_data fresh = d;
    ASSERT_TRUE(run_native(c, fresh, false));
    ASSERT_NE(fresh.output, packed_result);
    lc::clear_conv_native_weight_caches();
    ASSERT_TRUE(run_native(c, d, true));
    EXPECT_EQ(d.output, fresh.output);
}

// Convolutions and the clear from exit handlers: one registered before the
// process's first call, whose caches and per-thread lists would otherwise be
// destroyed before it runs, and one after, which runs once the thread's
// thread-local objects are destroyed.
TEST(ConvNative, RunsFromExitHandlers) {
    conv_case c;
    c.seed = 97;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    testing::FLAGS_gtest_death_test_style = "threadsafe";
    EXPECT_EXIT(
            {
                std::atexit(run_at_exit);
                conv_data d = make_data(c);
                const bool ok
                        = run_native(c, d, true) && check_output(c, d).empty();
                std::atexit(run_at_exit);
                std::exit(ok ? 0 : 1);
            },
            ::testing::ExitedWithCode(0), "");
}

// A kept buffer is kept at its largest size within kConvKeptBytes; past
// them, the thread's next request within them frees it. The clear frees
// every kept buffer at the thread's next request.
TEST(ConvNative, KeptBuffersFollowTheirBound) {
    using nat::conv_kept_t;
    const conv_kept_t staged = conv_kept_t::staged_input;
    const size_t small_bytes = 4096, mid = size_t {64} << 20;
    const size_t big = nat::kConvKeptBytes + small_bytes;
    ASSERT_NE(nat::conv_kept_buffer(staged, mid), nullptr);
    ASSERT_NE(nat::conv_kept_buffer(staged, small_bytes), nullptr);
    EXPECT_GE(nat::conv_kept_bytes(staged), mid);
    ASSERT_NE(nat::conv_kept_buffer(staged, big), nullptr);
    EXPECT_GE(nat::conv_kept_bytes(staged), big);
    ASSERT_NE(nat::conv_kept_buffer(staged, small_bytes), nullptr);
    EXPECT_LE(nat::conv_kept_bytes(staged), nat::kConvKeptBytes);
    ASSERT_NE(
            nat::conv_kept_buffer(conv_kept_t::quantized_input, mid), nullptr);
    lc::clear_conv_native_weight_caches();
    ASSERT_NE(nat::conv_kept_buffer(staged, small_bytes), nullptr);
    EXPECT_LT(nat::conv_kept_bytes(staged), mid);
    EXPECT_EQ(nat::conv_kept_bytes(conv_kept_t::quantized_input), 0u);
}

// With the weight cache off, a constant filter is packed on every call: a
// change outside the sampled words shows at the next call, without a clear.
// The setting is read once, so each runs in a fresh process.
TEST(ConvNative, WeightCacheOffPacksEveryCall) {
    conv_case c;
    c.seed = 93;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    testing::FLAGS_gtest_death_test_style = "threadsafe";
    const std::pair<const char *, const char *> settings[]
            = {{"ZENDNNL_CONV_WEIGHT_CACHE", "0"}, {"ZENDNNL_CACHE_OFF", "1"}};
    for (const auto &[name, value] : settings) {
        SCOPED_TRACE(name);
        env_scope_t env(name, value);
        EXPECT_EXIT(
                {
                    conv_data d = make_data(c);
                    bool ok = run_native(c, d, true);
                    const bytes_t first = d.output;
                    const int64_t b = unsampled_byte(
                            static_cast<int64_t>(d.filter.size()));
                    ok = ok && b < static_cast<int64_t>(d.filter.size());
                    if (ok)
                        d.filter[static_cast<size_t>(b)] = static_cast<uint8_t>(
                                d.filter[static_cast<size_t>(b)] ^ 0x5a);
                    ok = ok && run_native(c, d, true);
                    conv_data fresh = d;
                    ok = ok && run_native(c, fresh, false);
                    ok = ok && d.output == fresh.output && d.output != first;
                    std::exit(ok ? 0 : 1);
                },
                ::testing::ExitedWithCode(0), "");
    }
}

// A NaN requantizes alike on the fused and the generic epilogue: to the
// type's largest value, without an activation to map it first.
TEST(ConvNative, NanRequantizesAlikeOnEveryPlan) {
    conv_case c;
    c.fusion = fusion_t::add;
    c.residual = data_type_t::f32;
    c.seed = 95;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    for (const data_type_t dst : {data_type_t::u8, data_type_t::s8}) {
        c.dst = dst;
        SCOPED_TRACE(c.name());
        bytes_t first;
        for (const std::string cfg : {"", "kernel=per_tap"}) {
            SCOPED_TRACE(cfg);
            config_scope_t scope(cfg);
            conv_data d = make_data(c);
            const float nan = std::numeric_limits<float>::quiet_NaN();
            std::memcpy(
                    d.residual.data() + 5 * sizeof(float), &nan, sizeof(nan));
            ASSERT_TRUE(run_native(c, d));
            EXPECT_EQ(static_cast<int>(output_value(c, d.output, 5)),
                    dst == data_type_t::u8 ? 255 : 127);
            if (first.empty())
                first = d.output;
            else
                EXPECT_EQ(d.output, first);
        }
    }
}

// The clear releases the staged and quantized inputs each thread keeps: the
// calls after it stage and quantize into fresh buffers.
TEST(ConvNative, CallsAfterAClearStageAgain) {
    conv_case c;
    c.kh = c.kw = 7;
    c.sh = c.sw = 2;
    c.pt = c.pl = c.pb = c.pr = 3;
    c.ic = 3;
    c.oc = 64;
    c.ih = c.iw = 20;
    c.seed = 97;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    for (int i = 0; i < 3; ++i) {
        conv_data d = make_data(c);
        ASSERT_TRUE(run_native(c, d, true));
        EXPECT_EQ(check_output(c, d), "");
        lc::clear_conv_native_weight_caches();
    }
}
