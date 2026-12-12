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

#include <algorithm>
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
            "kernel=per_tap:staged=1:mr=7", "chunk_pixels=13:nr=32:mr=12",
            "oc_threads=2:tiles_outer=1", "oc_threads=4:oc_blocks=1:mr=3",
            "nr=32", "nr=64:mr=3:tiles_outer=1", "stream=1",
            "stream=1:nr=32:mr=4", "nr=64:oc_threads=2:oc_blocks=2",
            "nr=64:mode=flat:mr=5", "row_group=1", "row_group=3:staged=0",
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
INSTANTIATE_TEST_SUITE_P(
        Rows, ConvNativeBf16, ::testing::ValuesIn(bf16_row_cases()), case_name);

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
// natively), and an input or output zero point outside its type (an output
// one of INT32_MAX saturates a u8 output, whose finish would wrap it).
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
    for (const bool dst : {false, true}) {
        SCOPED_TRACE(dst ? "output zero point" : "input zero point");
        conv_data d = make_data(base);
        if (dst)
            d.dst_zp[0] = std::numeric_limits<int32_t>::max();
        else
            d.src_zp[0] = 300;
        conv_data ref = d;
        ASSERT_EQ(
                run_conv(base, ref, conv_algo_t::reference), status_t::success);
        const uint64_t before = nat::native_conv_runs();
        ASSERT_EQ(run_conv(base, d, conv_algo_t::native_direct),
                status_t::success);
        EXPECT_EQ(nat::native_conv_runs(), before);
        EXPECT_EQ(compare_outputs(base, ref.output, d.output), "");
        if (dst) {
            EXPECT_TRUE(std::all_of(d.output.begin(),
                    d.output.begin()
                            + static_cast<std::ptrdiff_t>(
                                    base.n * base.oh() * base.ow() * base.oc),
                    [](uint8_t v) { return v == 255; }));
        }
    }
}

// An output zero point is added exactly: with zero dot products, a bias of
// -2^24 and zero point 2^24 + 1 at scale 1, a u8 output is 1 on the
// reference and on a native_direct call, which declines the zero point.
TEST(ConvNative, AnOutputZeroPointPast2To24IsAddedExactly) {
    conv_case c;
    c.fusion = fusion_t::none;
    for (const conv_algo_t algo :
            {conv_algo_t::reference, conv_algo_t::native_direct}) {
        SCOPED_TRACE(static_cast<int>(algo));
        conv_data d = make_data(c);
        std::fill(d.filter.begin(), d.filter.end(), uint8_t {0});
        const float bias = -16777216.0f;
        for (int64_t oc = 0; oc < c.oc; ++oc)
            std::memcpy(
                    d.bias.data() + oc * sizeof(float), &bias, sizeof(float));
        d.dst_scale[0] = 1.0f;
        d.dst_zp[0] = 16777217;
        ASSERT_EQ(run_conv(c, d, algo), status_t::success);
        const auto n
                = static_cast<std::ptrdiff_t>(c.n * c.oh() * c.ow() * c.oc);
        EXPECT_TRUE(std::all_of(d.output.begin(), d.output.begin() + n,
                [](uint8_t v) { return v == 1; }));
    }
}

// The heuristic streams the bf16 output of a call whose input, output and
// operands exceed the L3 of its threads, at their own element sizes, and no
// other: not where the CPU reports no L3, nor a chain the kernels do not
// fuse, nor on the per-tap kernels; an override sets it where it applies.
TEST(ConvNative, StreamsABf16OutputPastTheL3) {
    using zendnnl::common::post_op_type_t;
    conv_case bf16;
    bf16.src = bf16.dst = data_type_t::bf16;
    if (!native_isa(bf16)) GTEST_SKIP() << "no AVX512-BF16";
    {
        // The heuristic's own plans: no tuning file and no config.
        env_scope_t no_tuning("ZENDNNL_CONV_NATIVE_TUNING_FILE", nullptr);
        config_scope_t no_config("");
        enum class post_t { none, sum, add, add_f32, gelu, mul };
        // A 1x1 convolution of 64 to 256 channels over n x h x w pixels:
        // 128 and 512 bytes a pixel of input and output, and 512 (bf16) or
        // 1024 (f32) of another operand; a sum reads the output itself.
        // Planning reads no data.
        const auto line = [](int64_t n, int64_t h, int64_t w, data_type_t dst,
                                  post_t post) {
            conv_params p;
            p.dims.batch = n;
            p.dims.in_height = p.dims.out_height = h;
            p.dims.in_width = p.dims.out_width = w;
            p.dims.in_channels = 64;
            p.dims.out_channels = 256;
            p.dims.filter_height = p.dims.filter_width = 1;
            p.pad_top = p.pad_left = p.pad_bottom = p.pad_right = 0;
            p.algo = conv_algo_t::native_direct;
            p.dtypes.input = p.dtypes.filter = data_type_t::bf16;
            p.dtypes.output = dst;
            p.dtypes.bias = data_type_t::f32;
            p.weight_layout = conv_weight_layout_t::oihw;
            p.num_threads = 8;
            static float operand = 0.0f; // planning reads no operand
            lc::conv_postop po;
            po.buff = &operand;
            switch (post) {
                case post_t::sum: po.po_type = post_op_type_t::sum; break;
                case post_t::add: // no type: the input's, bf16
                    po.po_type = post_op_type_t::binary_add;
                    break;
                case post_t::add_f32:
                    po.po_type = post_op_type_t::binary_add;
                    po.dtype = data_type_t::f32;
                    break;
                case post_t::gelu: po.po_type = post_op_type_t::gelu_erf; break;
                case post_t::mul:
                    po.po_type = post_op_type_t::binary_mul;
                    po.dtype = dst;
                    break;
                default: break;
            }
            if (post != post_t::none) p.postop_.push_back(po);
            return lc::conv_native_plan_line(p);
        };
        const auto streams = [](const std::string &l) {
            return l.find(" stream=1 ") != std::string::npos;
        };
        const data_type_t b = data_type_t::bf16;
        const int64_t l3 = nat::conv_native_team_l3_bytes(8);
        // Gigabytes, past any L3, of a chain the kernels fuse and of ones they
        // do not; kilobytes, inside any.
        EXPECT_EQ(streams(line(4096, 56, 56, b, post_t::none)), l3 > 0);
        EXPECT_EQ(streams(line(4096, 56, 56, b, post_t::sum)), l3 > 0);
        EXPECT_FALSE(streams(line(4096, 56, 56, b, post_t::gelu)));
        EXPECT_FALSE(streams(line(4096, 56, 56, b, post_t::mul)));
        EXPECT_FALSE(
                streams(line(4096, 56, 56, data_type_t::f32, post_t::none)));
        EXPECT_FALSE(streams(line(1, 7, 7, b, post_t::sum)));
        if (l3 > 0) {
            // Input and output inside the L3 and a bf16 operand past it (an
            // add of no type, planned at the type conv_direct gives it), then
            // an f32 operand past it where a bf16 one would not be: the
            // operand counts at its own size, and the plan cache keys it. A
            // sum, which reads the output, stays inside until the input and
            // output alone are past it.
            const int64_t rows = l3 / 896, rows_f32 = l3 / 1400;
            const int64_t rows_out = l3 / 560;
            EXPECT_FALSE(streams(line(1, rows, 1, b, post_t::none)));
            EXPECT_FALSE(streams(line(1, rows, 1, b, post_t::sum)));
            EXPECT_TRUE(streams(line(1, rows, 1, b, post_t::add)));
            EXPECT_FALSE(streams(line(1, rows, 1, b, post_t::none)));
            EXPECT_FALSE(streams(line(1, rows_f32, 1, b, post_t::sum)));
            EXPECT_FALSE(streams(line(1, rows_f32, 1, b, post_t::add)));
            EXPECT_TRUE(streams(line(1, rows_f32, 1, b, post_t::add_f32)));
            EXPECT_TRUE(streams(line(1, rows_out, 1, b, post_t::sum)));
        }
        {
            config_scope_t scope("stream=0");
            EXPECT_FALSE(streams(line(4096, 56, 56, b, post_t::none)));
        }
        {
            config_scope_t scope("stream=1");
            EXPECT_TRUE(streams(line(1, 7, 7, b, post_t::sum)));
            EXPECT_FALSE(streams(line(1, 7, 7, data_type_t::f32, post_t::sum)));
            EXPECT_FALSE(streams(line(1, 7, 7, b, post_t::gelu)));
        }
        {
            config_scope_t scope("kernel=per_tap:stream=1");
            EXPECT_FALSE(streams(line(1, 7, 7, b, post_t::sum)));
        }
    }
    nat::conv_native_reload_config(); // the caller's settings again
}

// Streaming stores write the bytes of plain ones: whole rows of a bf16
// output of 32 and 64-column tiles, alone, after a residual operand and
// after a sum of the output, on a team of 16 and an odd one.
TEST(ConvNative, StreamingStoresWriteTheBytesOfPlainStores) {
    conv_case c;
    c.src = c.dst = data_type_t::bf16;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-BF16";
    c.oc = 64;
    for (const fusion_t f :
            {fusion_t::relu, fusion_t::add_relu, fusion_t::sum_relu})
        for (const std::string tile :
                {"kernel=brgemm:nr=64", "kernel=brgemm:nr=32"})
            for (const int threads : kSweepThreads) {
                c.fusion = f;
                c.threads = threads;
                SCOPED_TRACE(tile + " fusion " + std::to_string(int(f))
                        + " threads " + std::to_string(threads));
                conv_data d = make_data(c);
                bytes_t plain;
                {
                    config_scope_t scope(tile + ":stream=0");
                    ASSERT_TRUE(run_native(c, d));
                    EXPECT_EQ(check_output(c, d), "");
                    plain = d.output;
                }
                config_scope_t scope(tile + ":stream=1");
                const std::string line = lc::conv_native_plan_line(
                        make_params(c, d, conv_algo_t::native_direct));
                EXPECT_NE(line.find(" stream=1 "), std::string::npos) << line;
                ASSERT_TRUE(run_native(c, d));
                EXPECT_TRUE(d.output == plain);
            }
}

// A streaming plan writes an output whose rows do not start on a 64-byte
// boundary (its base 2 or 32 bytes past one) with plain stores: the bytes of
// the aligned output, of 32 and 64-column tiles.
TEST(ConvNative, StreamingPlansTakeUnalignedOutputs) {
    conv_case c;
    c.src = c.dst = data_type_t::bf16;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-BF16";
    c.fusion = fusion_t::add_relu;
    for (const int64_t oc : {32, 64}) {
        c.oc = oc;
        conv_data d = make_data(c);
        const size_t bytes = d.expected.size() * sizeof(uint16_t);
        bytes_t aligned;
        {
            config_scope_t scope("stream=0");
            ASSERT_TRUE(run_native(c, d));
            EXPECT_EQ(check_output(c, d), "");
            aligned = d.output;
        }
        config_scope_t scope("kernel=brgemm:stream=1");
        for (const size_t shift : {size_t {2}, size_t {32}}) {
            SCOPED_TRACE("oc " + std::to_string(oc) + " shift "
                    + std::to_string(shift));
            bytes_t out(bytes + 64, 0);
            conv_params p = make_params(c, d, conv_algo_t::native_direct);
            const uint64_t before = nat::native_conv_runs();
            ASSERT_EQ(lc::conv_direct(d.input.data(), d.filter.data(),
                              d.bias.data(), out.data() + shift, false, p),
                    status_t::success);
            EXPECT_EQ(nat::native_conv_runs(), before + 1);
            EXPECT_TRUE(std::equal(aligned.begin(), aligned.begin() + bytes,
                    out.begin() + shift));
        }
    }
}

// The hard activations round as the reference does where alpha * x and beta
// cancel, which a fused multiply-add would not: every output is 1.0078125,
// which 1e8 * x - 100781248 takes to 2 fused and to 0 rounded (1.0078125e8
// is 100781248 in f32).
TEST(ConvNative, HardActivationsRoundAsTheReference) {
    using zendnnl::common::post_op_type_t;
    conv_case c;
    c.src = data_type_t::bf16;
    c.dst = data_type_t::f32;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-BF16";
    c.kh = c.kw = 1;
    c.pt = c.pl = c.pb = c.pr = 0;
    c.bias_dt = data_type_t::none;
    c.fusion = fusion_t::none;
    for (const post_op_type_t t :
            {post_op_type_t::hardsigmoid, post_op_type_t::hardswish}) {
        SCOPED_TRACE(static_cast<int>(t));
        c.chain = {{t, 1e8f, -100781248.0f}};
        conv_data d = make_data(c);
        // Input channel 0 holds 1.0078125 (bf16 0x3f81), the filter 1 (0x3f80)
        // over input channel 0 of every output channel (oihw, 1x1).
        auto *x = reinterpret_cast<uint16_t *>(d.input.data());
        auto *w = reinterpret_cast<uint16_t *>(d.filter.data());
        for (int64_t i = 0; i < c.n * c.ih * c.iw * c.ic; ++i)
            x[i] = i % c.ic == 0 ? 0x3f81 : 0;
        for (int64_t i = 0; i < c.oc * c.ic; ++i)
            w[i] = i % c.ic == 0 ? 0x3f80 : 0;
        ASSERT_TRUE(run_native(c, d));
        const bytes_t native = d.output;
        ASSERT_EQ(run_conv(c, d, conv_algo_t::reference), status_t::success);
        EXPECT_TRUE(d.output == native);
        float first;
        std::memcpy(&first, native.data(), sizeof(first));
        EXPECT_EQ(first, 0.0f);
    }
}

// A NaN a post-op makes saturates an INT8 output to its largest value on the
// reference as on the native convolution: hardswish of outputs the bias takes
// to -infinity.
TEST(ConvNative, NanSaturatesAnInt8OutputOnBothAlgorithms) {
    using zendnnl::common::post_op_type_t;
    conv_case c; // u8 to u8
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    c.fusion = fusion_t::none;
    c.chain = {{post_op_type_t::hardswish}};
    conv_data d = make_data(c);
    const float minus_inf = -std::numeric_limits<float>::infinity();
    std::memcpy(d.bias.data(), &minus_inf, sizeof(minus_inf)); // channel 0
    ASSERT_TRUE(run_native(c, d));
    const bytes_t native = d.output;
    ASSERT_EQ(run_conv(c, d, conv_algo_t::reference), status_t::success);
    for (int64_t px = 0; px < c.n * c.oh() * c.ow(); ++px) {
        EXPECT_EQ(native[px * c.oc], 255) << px;
        EXPECT_EQ(d.output[px * c.oc], 255) << px;
    }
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
