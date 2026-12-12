/********************************************************************************
# * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# *
# * Licensed under the Apache License, Version 2.0 (the "License");
# * you may not use this file except in compliance with the License.
# * You may obtain a copy of the License at
# *
# *     http://www.apache.org/licenses/LICENSE-2.0
# *
# * Unless required by applicable law or agreed to in writing, software
# * distributed under the License is distributed on an "AS IS" BASIS,
# * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# * See the License for the specific language governing permissions and
# * limitations under the License.
# *******************************************************************************/

// conv_direct's API: the configured algorithm, and the INT8 and BF16 calls of
// the reference and oneDNN algorithms against an independent f64 oracle of
// PT2E's quantized convolution.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

#include "common/op_config.hpp"
#include "conv_test_utils.hpp"
#include "lowoha_operators/common/omp_thread_control.hpp"
#include "lowoha_operators/conv/conv_native/native_conv.hpp"
#include "lowoha_operators/conv/lowoha_conv_utils.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"

using namespace conv_test;
using zendnnl::common::conv_config_t;
using zendnnl::error_handling::status_t;
using lc_quant_t = zendnnl::lowoha::conv::conv_quant_t;

namespace {

std::string case_name(const ::testing::TestParamInfo<conv_case> &info) {
    return info.param.name() + "_" + std::to_string(info.index);
}

class ConvInt8 : public ::testing::TestWithParam<conv_case> {};
class ConvBf16 : public ::testing::TestWithParam<conv_case> {};
class ConvChain : public ::testing::TestWithParam<conv_case> {};
class ConvGroupedSweep : public ::testing::TestWithParam<conv_case> {};

namespace nat = zendnnl::lowoha::conv::native;

/// conv_config_t's algorithm, which a call of none takes, set for a scope
/// (-1: none) and restored after it.
struct conv_algo_scope_t {
    explicit conv_algo_scope_t(int32_t algo) {
        // The configuration is read before it is set, not over it after.
        zendnnl::lowoha::conv::conv_configured_algo();
        saved = conv_config_t::instance().get_algo();
        conv_config_t::instance().set_algo(algo);
    }
    ~conv_algo_scope_t() { conv_config_t::instance().set_algo(saved); }
    int32_t saved = -1;
};

bool has_vnni() {
    const auto &hw = zendnnl::lowoha::matmul::native::native_hw();
    return hw.base_isa && hw.uarch.avx512vnni;
}

#if ZENDNNL_DEPENDS_ONEDNN
/// Where a call asked of oneDNN ran: on oneDNN, on the reference as a call
/// oneDNN does not take, or on the reference after oneDNN failed.
enum class onednn_run_t { ran, refused, failed };

/// Runs c on oneDNN into d; failed also when conv_direct fails.
onednn_run_t run_on_onednn(const conv_case &c, conv_data &d) {
    namespace lc = zendnnl::lowoha::conv;
    const uint64_t runs = lc::conv_onednn_runs();
    const uint64_t refusals = lc::conv_onednn_refusals();
    if (run_conv(c, d, conv_algo_t::onednn) != status_t::success)
        return onednn_run_t::failed;
    if (lc::conv_onednn_runs() == runs + 1) return onednn_run_t::ran;
    return lc::conv_onednn_refusals() == refusals + 1 ? onednn_run_t::refused
                                                      : onednn_run_t::failed;
}

/// Whether the oneDNN wrapper takes p, by its rules (onednn_kernel.cpp): not
/// a grouped filter, an INT8 depthwise one or one of another layout than
/// hwio, a sum of a zero point into a float output, a sum beside a quantized
/// residual, nor a binary operand other than an INT8 call's first quantized
/// residual of the output's type or a float operand of scale 1 and zero
/// point 0.
bool onednn_takes(const conv_params &p) {
    using zendnnl::common::post_op_type_t;
    if (p.depthwise.groups > 1 && !p.depthwise.is_depthwise) return false;
    const auto quantized = [](data_type_t t) {
        return t == data_type_t::u8 || t == data_type_t::s8;
    };
    const bool int8 = zendnnl::lowoha::conv::conv_is_int8(p.dtypes);
    if (p.depthwise.is_depthwise
            && (int8 || p.weight_layout != conv_weight_layout_t::hwio))
        return false;
    bool sum = false, residual = false;
    for (const auto &po : p.postop_) {
        if (po.po_type == post_op_type_t::sum) {
            if (!quantized(p.dtypes.output) && po.zero_point != 0) return false;
            sum = true;
        }
        if (po.po_type != post_op_type_t::binary_add
                && po.po_type != post_op_type_t::binary_mul)
            continue;
        const data_type_t dt = po.dtype != data_type_t::none
                ? po.dtype
                : (int8 ? p.dtypes.output : p.dtypes.input);
        if (int8 && quantized(dt) && po.po_type == post_op_type_t::binary_add
                && dt == p.dtypes.output && !residual) {
            residual = true;
            continue;
        }
        if (!quantized(dt) && po.scale == 1.0f && po.zero_point == 0) continue;
        return false;
    }
    return !(sum && residual);
}

/// c on oneDNN against the oracle. A call oneDNN refuses is skipped when
/// onednn_takes expects the refusal and fails when it does not, and a call
/// oneDNN runs that onednn_takes expects refused fails too: the test's rule
/// and the wrapper's move together.
void onednn_matches_oracle(const conv_case &c) {
    conv_data d = make_data(c);
    const bool takes = onednn_takes(make_params(c, d, conv_algo_t::onednn));
    const onednn_run_t ran = run_on_onednn(c, d);
    ASSERT_NE(ran, onednn_run_t::failed);
    if (ran == onednn_run_t::refused) {
        ASSERT_FALSE(takes) << "oneDNN refused a call it takes";
        GTEST_SKIP() << "oneDNN hands the call to the reference";
    }
    ASSERT_TRUE(takes) << "oneDNN ran a call onednn_takes expects refused";
    EXPECT_EQ(check_output(c, d), "");
}
#endif

} // namespace

TEST(ConvConfig, AlgoNamesAndNumbers) {
    EXPECT_EQ(conv_config_t::str_to_conv_algo("native"), 10);
    EXPECT_EQ(conv_config_t::str_to_conv_algo("Native_Direct"), 10);
    EXPECT_EQ(conv_config_t::str_to_conv_algo("10"), 10);
    EXPECT_EQ(conv_config_t::str_to_conv_algo("onednn"), 5);
    EXPECT_EQ(conv_config_t::str_to_conv_algo("5"), 5);
    EXPECT_EQ(conv_config_t::str_to_conv_algo("onednn_blocked"), 2);
    EXPECT_EQ(conv_config_t::str_to_conv_algo("reference"), 9);
    EXPECT_EQ(conv_config_t::str_to_conv_algo("7"), -1);
    EXPECT_EQ(conv_config_t::str_to_conv_algo("brgemm"), -1);
}

// A call that sets none runs on the configured algorithm, else the native
// one.
TEST(ConvConfig, DefaultAlgoIsTheConfiguredOneElseNative) {
    namespace lc = zendnnl::lowoha::conv;
    const std::pair<int32_t, conv_algo_t> cases[]
            = {{-1, conv_algo_t::native_direct}, {9, conv_algo_t::reference},
                    {10, conv_algo_t::native_direct}, {5, conv_algo_t::onednn}};
    for (const auto &[algo, want] : cases) {
        SCOPED_TRACE(algo);
        conv_algo_scope_t scope(algo);
        EXPECT_EQ(lc::conv_default_algo(), want);
    }
}

TEST(ConvConfig, ConfiguredAlgoReachesACallThatSetsNone) {
    conv_config_t &cfg = conv_config_t::instance();
    const int32_t saved = cfg.get_algo();
    conv_case c;
    for (const int32_t algo : {9, 10}) {
        if (algo == 10 && !has_vnni()) continue;
        SCOPED_TRACE(algo);
        cfg.set_algo(algo);
        conv_data d = make_data(c);
        const uint64_t before = nat::native_conv_runs();
        EXPECT_EQ(run_conv(c, d, conv_algo_t::none), status_t::success);
        EXPECT_EQ(check_output(c, d), "");
        EXPECT_EQ(nat::native_conv_runs(), before + (algo == 10 ? 1 : 0));
    }
    cfg.set_algo(saved);
}

// ZENDNNL_CONV_ALGO picks the algorithm of a call that sets none, an unknown
// name is ignored (the call takes the default, the native convolution), and
// a config file's runtime_variables.conv.algo replaces it. Both are read
// once, so each runs in a fresh process.
TEST(ConvConfig, AlgoOfTheEnvironmentAndOfAConfigFile) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    testing::FLAGS_gtest_death_test_style = "threadsafe";
    const std::string file = ::testing::TempDir() + "conv_algo_config.json";
    std::ofstream(file)
            << "{\"runtime_variables\": {\"conv\": {\"algo\": \"reference\"}}}";
    struct setting_t {
        const char *algo;
        const char *file;
        bool native;
    };
    for (const setting_t &s : {setting_t {"reference", nullptr, false},
                 setting_t {"bogus", nullptr, true},
                 setting_t {"native", file.c_str(), false}}) {
        SCOPED_TRACE(std::string(s.algo) + (s.file ? " with a file" : ""));
        env_scope_t algo("ZENDNNL_CONV_ALGO", s.algo);
        env_scope_t config("ZENDNNL_CONFIG_FILE", s.file);
        EXPECT_EXIT(
                {
                    conv_case c;
                    conv_data d = make_data(c);
                    const uint64_t before = nat::native_conv_runs();
                    const bool ok = run_conv(c, d, conv_algo_t::none)
                                    == status_t::success
                            && check_output(c, d).empty()
                            && (nat::native_conv_runs() == before + 1)
                                    == s.native;
                    std::exit(ok ? 0 : 1);
                },
                ::testing::ExitedWithCode(0), "");
    }
    std::remove(file.c_str());
}

// A binary operand covers the whole output: broadcast shapes, which no
// algorithm reads as such, are refused before any reads it.
TEST(ConvValidation, BinaryOperandMustCoverTheOutput) {
    for (const data_type_t src : {data_type_t::u8, data_type_t::bf16}) {
        conv_case c;
        c.src = src;
        c.dst = src;
        c.fusion = fusion_t::add_relu;
        SCOPED_TRACE(c.name());
        conv_data d = make_data(c);
        for (const conv_algo_t algo : {conv_algo_t::reference,
                     conv_algo_t::native_direct, conv_algo_t::onednn}) {
            conv_params p = make_params(c, d, algo);
            p.postop_[0].dims = {1, 1, 1, c.oc};
            EXPECT_EQ(zendnnl::lowoha::conv::conv_direct(d.input.data(),
                              d.filter.data(), d.bias.data(), d.output.data(),
                              false, p),
                    status_t::failure);
        }
    }
}

// A binary operand of no type is read as of the output's type.
TEST(ConvValidation, BinaryOperandOfNoTypeTakesTheOutputType) {
    for (const data_type_t src : {data_type_t::u8, data_type_t::bf16}) {
        conv_case c;
        c.src = src;
        c.dst = src;
        c.fusion = fusion_t::add_relu;
        SCOPED_TRACE(c.name());
        conv_data d = make_data(c);
        conv_params p = make_params(c, d, conv_algo_t::reference);
        p.postop_[0].dtype = data_type_t::none;
        ASSERT_EQ(zendnnl::lowoha::conv::conv_direct(d.input.data(),
                          d.filter.data(), d.bias.data(), d.output.data(),
                          false, p),
                status_t::success);
        EXPECT_EQ(check_output(c, d), "");
    }
}

// The filter zero point is checked before it is read: s32, u8 or s8, per
// tensor or per output channel, and zero.
TEST(ConvValidation, FilterZeroPointTypeShapeAndValue) {
    conv_case c;
    conv_data d = make_data(c);
    const auto run = [&](const lc_quant_t &zp) {
        conv_params p = make_params(c, d, conv_algo_t::reference);
        p.quant.wei_zp = zp;
        return zendnnl::lowoha::conv::conv_direct(d.input.data(),
                d.filter.data(), d.bias.data(), d.output.data(), false, p);
    };
    std::vector<int32_t> zeros(static_cast<size_t>(c.oc), 0);
    std::vector<uint16_t> bf16_zero(1, 0);
    EXPECT_EQ(run({zeros.data(), data_type_t::s32, {c.oc}}), status_t::success);
    EXPECT_EQ(run({zeros.data(), data_type_t::s32, {1}}), status_t::success);
    EXPECT_EQ(
            run({bf16_zero.data(), data_type_t::bf16, {1}}), status_t::failure);
    EXPECT_EQ(run({zeros.data(), data_type_t::s32, {0}}), status_t::failure);
    EXPECT_EQ(run({zeros.data(), data_type_t::s32, {c.oc + 1}}),
            status_t::failure);
    zeros[3] = 1;
    EXPECT_EQ(run({zeros.data(), data_type_t::s32, {c.oc}}), status_t::failure);
}

// Every scale is finite and positive, each per-channel filter scale too: a
// zero, negative, infinite or NaN one is refused before any backend runs.
TEST(ConvValidation, ScalesAreFiniteAndPositive) {
    conv_case c;
    conv_data d = make_data(c);
    const float bad[] = {0.0f, -1.0f, std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN()};
    for (const float v : bad) {
        SCOPED_TRACE(v);
        for (int which = 0; which < 3; ++which) {
            conv_data e = d;
            if (which == 0) e.src_scale[0] = v;
            if (which == 1) e.wei_scale[e.wei_scale.size() / 2] = v;
            if (which == 2) e.dst_scale[0] = v;
            conv_params p = make_params(c, e, conv_algo_t::reference);
            EXPECT_EQ(zendnnl::lowoha::conv::conv_direct(e.input.data(),
                              e.filter.data(), e.bias.data(), e.output.data(),
                              false, p),
                    status_t::failure)
                    << "scale " << which;
        }
    }
}

// A depthwise filter takes the hwio, oihw and ohwi layouts, of one input
// channel too, and not the native one.
TEST(ConvValidation, DepthwiseFiltersTakeTheRawLayouts) {
    conv_case c;
    c.src = c.dst = data_type_t::bf16;
    c.ic = 1;
    c.oc = 2;
    c.depthwise = true;
    c.fusion = fusion_t::none;
    for (const conv_weight_layout_t layout : {conv_weight_layout_t::hwio,
                 conv_weight_layout_t::oihw, conv_weight_layout_t::ohwi}) {
        SCOPED_TRACE(static_cast<int>(layout));
        c.layout = layout;
        conv_data d = make_data(c);
        ASSERT_EQ(run_conv(c, d, conv_algo_t::reference), status_t::success);
        EXPECT_EQ(check_output(c, d), "");
    }
    conv_data d = make_data(c);
    conv_params p = make_params(c, d, conv_algo_t::native_direct);
    p.weight_layout = conv_weight_layout_t::native;
    EXPECT_EQ(
            zendnnl::lowoha::conv::conv_direct(d.input.data(), d.filter.data(),
                    d.bias.data(), d.output.data(), false, p),
            status_t::failure);
}

// A call's groups are positive and divide its input and output channels,
// INT8 or float.
TEST(ConvValidation, GroupsDivideTheChannels) {
    for (const data_type_t src : {data_type_t::u8, data_type_t::bf16}) {
        conv_case c;
        c.src = c.dst = src;
        c.oc = 24;
        c.groups = 4;
        c.layout = conv_weight_layout_t::hwio;
        conv_data d = make_data(c);
        // None, the output's only, the input's only, neither.
        for (const uint32_t g : {0u, 3u, 16u, 48u}) {
            SCOPED_TRACE(std::string(zendnnl::common::dtype_info(src))
                    + " groups " + std::to_string(g));
            conv_params p = make_params(c, d, conv_algo_t::reference);
            p.depthwise.groups = g;
            EXPECT_EQ(zendnnl::lowoha::conv::conv_direct(d.input.data(),
                              d.filter.data(), d.bias.data(), d.output.data(),
                              false, p),
                    status_t::failure);
        }
        ASSERT_EQ(run_conv(c, d, conv_algo_t::reference), status_t::success);
        EXPECT_EQ(check_output(c, d), "");
    }
}

// A hardswish or hardsigmoid post-op takes a finite alpha and beta; alpha 0
// or NaN is PyTorch's, 1 / 6 and 1 / 2.
TEST(ConvValidation, HardActivationsTakeFiniteFactors) {
    using zendnnl::common::post_op_type_t;
    constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
    constexpr float kInf = std::numeric_limits<float>::infinity();
    struct factors_t {
        float alpha, beta;
        bool valid;
    };
    for (const post_op_type_t type :
            {post_op_type_t::hardswish, post_op_type_t::hardsigmoid})
        for (const factors_t &f :
                {factors_t {kNaN, kNaN, true}, factors_t {0.0f, kInf, true},
                        factors_t {kInf, 0.5f, false},
                        factors_t {0.25f, kNaN, false}}) {
            SCOPED_TRACE(std::to_string(static_cast<int>(type)) + " alpha "
                    + std::to_string(f.alpha) + " beta "
                    + std::to_string(f.beta));
            conv_case c;
            c.src = c.dst = data_type_t::bf16;
            c.fusion = fusion_t::none;
            c.chain = {{type, f.alpha, f.beta}};
            conv_data d = make_data(c);
            const status_t s = run_conv(c, d, conv_algo_t::reference);
            EXPECT_EQ(s, f.valid ? status_t::success : status_t::failure);
            if (f.valid) { EXPECT_EQ(check_output(c, d), ""); }
        }
}

// A call of no algorithm, and one asked of the native convolution, run on
// the native convolution, and those it declines (f32, grouped, depthwise)
// on the reference: none reaches oneDNN, and the caller's params.algo stays
// as it set it.
TEST(ConvRouting, DeclinedCallsRunOnTheReference) {
    conv_algo_scope_t unset(-1);
    conv_case dense;
    conv_case f32 = dense;
    f32.src = f32.dst = data_type_t::f32;
    conv_case grouped = dense;
    grouped.groups = 4;
    conv_case depthwise = dense;
    depthwise.src = depthwise.dst = data_type_t::bf16;
    depthwise.oc = depthwise.ic;
    depthwise.depthwise = true;
    struct route_t {
        conv_case c;
        bool native;
    };
    for (const conv_algo_t algo :
            {conv_algo_t::none, conv_algo_t::native_direct})
        for (const route_t &r :
                {route_t {dense, has_vnni()}, route_t {f32, false},
                        route_t {grouped, false}, route_t {depthwise, false}}) {
            SCOPED_TRACE(r.c.name() + " algo "
                    + std::to_string(static_cast<int>(algo)));
            conv_data d = make_data(r.c);
            const uint64_t native = nat::native_conv_runs();
#if ZENDNNL_DEPENDS_ONEDNN
            namespace lc = zendnnl::lowoha::conv;
            const uint64_t onednn
                    = lc::conv_onednn_runs() + lc::conv_onednn_refusals();
#endif
            reset_output(r.c, d);
            conv_params p = make_params(r.c, d, algo);
            ASSERT_EQ(zendnnl::lowoha::conv::conv_direct(d.input.data(),
                              d.filter.data(), d.bias.data(), d.output.data(),
                              false, p),
                    status_t::success);
            EXPECT_EQ(check_output(r.c, d), "");
            EXPECT_EQ(nat::native_conv_runs(), native + (r.native ? 1 : 0));
            // The caller's algorithm stays as it set it, whatever ran.
            EXPECT_EQ(p.algo, algo);
#if ZENDNNL_DEPENDS_ONEDNN
            EXPECT_EQ(lc::conv_onednn_runs() + lc::conv_onednn_refusals(),
                    onednn);
#endif
        }
}

// conv_kernel_wrapper leaves params.algo naming the algorithm that ran, which
// conv_direct's profile line prints as ran=.
TEST(ConvRouting, TheWrapperNamesTheAlgorithmThatRan) {
    conv_case c;
    c.src = c.dst = data_type_t::f32;
    for (const conv_algo_t algo :
            {conv_algo_t::dynamic_dispatch, conv_algo_t::aocl_dlp_blocked,
                    conv_algo_t::onednn_blocked, conv_algo_t::aocl_dlp,
                    conv_algo_t::onednn, conv_algo_t::auto_tuner,
                    conv_algo_t::reference, conv_algo_t::native_direct}) {
        SCOPED_TRACE("algo " + std::to_string(static_cast<int>(algo)));
        conv_data d = make_data(c);
        reset_output(c, d);
        conv_params p = make_params(c, d, algo);
        ASSERT_EQ(zendnnl::lowoha::conv::conv_kernel_wrapper(d.input.data(),
                          d.filter.data(), d.bias.data(), d.output.data(),
                          false, p),
                status_t::success);
        EXPECT_EQ(check_output(c, d), "");
#if ZENDNNL_DEPENDS_ONEDNN
        const bool onednn = algo == conv_algo_t::onednn
                || algo == conv_algo_t::onednn_blocked;
        EXPECT_EQ(p.algo, onednn ? algo : conv_algo_t::reference);
#else
        EXPECT_EQ(p.algo, conv_algo_t::reference);
#endif
    }
}

// A call of its own num_threads leaves the calling task's thread setting as
// it found it, inside a parallel region too, whose setting is not the
// process's.
TEST(ConvApi, CallLeavesTheCallerThreadSetting) {
    conv_case c;
    conv_data d = make_data(c);
    const int outer = omp_get_max_threads();
    ASSERT_EQ(run_conv(c, d, conv_algo_t::reference), status_t::success);
    conv_case two = c;
    two.threads = 2;
    int set = 0, inner = 0;
    status_t s = status_t::failure;
#pragma omp parallel num_threads(1)
    {
        // MSVC's OpenMP 2.0 runtime ignores a setting made in a region.
        omp_set_num_threads(3);
        set = omp_get_max_threads();
        s = run_conv(two, d, conv_algo_t::reference);
        inner = omp_get_max_threads();
    }
    EXPECT_EQ(s, status_t::success);
    EXPECT_EQ(inner, set);
    EXPECT_EQ(omp_get_max_threads(), outer);
}

// A call of no num_threads runs on the calling task's thread count: in a team
// of two, the count a thread_guard there set, not the process's. A call the
// native convolution declines asks it of OpenMP on the reference.
TEST(ConvApi, CallOfNoThreadsTakesTheCallerThreadCount) {
    namespace lc = zendnnl::lowoha::conv;
    conv_algo_scope_t unset(-1);
    conv_params p;
    p.num_threads = 3;
    EXPECT_EQ(lc::conv_threads(p), 3);
    p.num_threads = 0;
    EXPECT_EQ(lc::conv_threads(p), zendnnl::lowoha::effective_num_threads());
    const int32_t want
            = zendnnl::lowoha::thread_guard::max_threads() == 3 ? 2 : 3;
    conv_case c;
    c.src = c.dst = data_type_t::f32;
    conv_data d[2] = {make_data(c), make_data(c)};
    int32_t resolved[2] = {0, 0}, asked[2] = {0, 0}, team[2] = {0, 0};
    status_t s[2] = {status_t::failure, status_t::failure};
#pragma omp parallel num_threads(2)
    {
        const int t = omp_get_thread_num();
        team[t] = omp_get_num_threads();
        zendnnl::lowoha::thread_guard guard(want);
        resolved[t] = lc::conv_threads(p);
        s[t] = run_conv(c, d[t], conv_algo_t::none);
        asked[t] = lc::conv_reference_threads();
    }
    for (int t = 0; t < (team[0] > 1 ? 2 : 1); ++t) {
        SCOPED_TRACE("thread " + std::to_string(t));
        EXPECT_EQ(resolved[t], want);
        EXPECT_EQ(asked[t], want);
        EXPECT_EQ(s[t], status_t::success);
        EXPECT_EQ(check_output(c, d[t]), "");
    }
}

// The reference sums an INT8 reduction exactly in 64 bits, so a reduction
// whose largest sum could pass them is refused: at a u8 input's zero point
// INT32_MIN, 33554428 elements are the most; at zero point 0, far more.
TEST(ConvValidation, Int8SumsPast64BitsAreRefused) {
    namespace lc = zendnnl::lowoha::conv;
    conv_case c;
    conv_data d = make_data(c);
    conv_params p = make_params(c, d, conv_algo_t::reference);
    int32_t zp = std::numeric_limits<int32_t>::min();
    p.quant.src_zp = {&zp, data_type_t::s32, {1}};
    p.dims.filter_height = p.dims.filter_width = 1;
    p.dims.in_channels = 33554428;
    EXPECT_EQ(lc::validate_conv_types(p), status_t::success);
    p.dims.in_channels = 33554429;
    EXPECT_EQ(lc::validate_conv_types(p), status_t::failure);
    zp = 0;
    EXPECT_EQ(lc::validate_conv_types(p), status_t::success);
}

// An INT8 bias of no type is f32 on every algorithm.
TEST(ConvValidation, Int8BiasOfNoTypeIsF32) {
    conv_case c;
    c.seed = 41;
    for (const conv_algo_t algo : {conv_algo_t::reference,
                 conv_algo_t::native_direct, conv_algo_t::onednn}) {
        SCOPED_TRACE(static_cast<int>(algo));
        conv_data d = make_data(c);
        conv_params p = make_params(c, d, algo);
        p.dtypes.bias = data_type_t::none;
        ASSERT_EQ(zendnnl::lowoha::conv::conv_direct(d.input.data(),
                          d.filter.data(), d.bias.data(), d.output.data(),
                          false, p),
                status_t::success);
        EXPECT_EQ(check_output(c, d), "");
    }
}

// Post-ops outside the documented set are refused; one of type none is
// dropped.
TEST(ConvValidation, PostOpsOutsideTheSetAreRefused) {
    conv_case c;
    c.src = c.dst = data_type_t::bf16;
    c.fusion = fusion_t::none;
    conv_data d = make_data(c);
    for (const auto type : {zendnnl::common::post_op_type_t::mish,
                 zendnnl::common::post_op_type_t::abs,
                 zendnnl::common::post_op_type_t::exp}) {
        conv_params p = make_params(c, d, conv_algo_t::reference);
        zendnnl::lowoha::conv::conv_postop po;
        po.po_type = type;
        p.postop_.push_back(po);
        EXPECT_EQ(zendnnl::lowoha::conv::conv_direct(d.input.data(),
                          d.filter.data(), d.bias.data(), d.output.data(),
                          false, p),
                status_t::failure);
    }
    conv_params p = make_params(c, d, conv_algo_t::reference);
    p.postop_.push_back(zendnnl::lowoha::conv::conv_postop {});
    ASSERT_EQ(
            zendnnl::lowoha::conv::conv_direct(d.input.data(), d.filter.data(),
                    d.bias.data(), d.output.data(), false, p),
            status_t::success);
    EXPECT_EQ(check_output(c, d), "");
}

// A grouped (not depthwise) f32 convolution, filter [G][KH][KW][IC/G][OC/G],
// against a direct computation, on oneDNN (which hands it to the reference),
// the reference and the default algorithm.
TEST(ConvGrouped, MatchesADirectComputation) {
    const int64_t N = 2, H = 7, W = 6, IC = 16, OC = 24, G = 4, K = 3;
    const int64_t ICg = IC / G, OCg = OC / G;
    std::vector<float> x(N * H * W * IC), w(G * K * K * ICg * OCg), bias(OC);
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (auto &v : x)
        v = u(rng);
    for (auto &v : w)
        v = u(rng);
    for (auto &v : bias)
        v = u(rng);
    std::vector<double> ref(N * H * W * OC);
    for (int64_t n = 0; n < N; ++n)
        for (int64_t oh = 0; oh < H; ++oh)
            for (int64_t ow = 0; ow < W; ++ow)
                for (int64_t oc = 0; oc < OC; ++oc) {
                    const int64_t g = oc / OCg, o = oc % OCg;
                    double acc = bias[oc];
                    for (int64_t ky = 0; ky < K; ++ky)
                        for (int64_t kx = 0; kx < K; ++kx) {
                            const int64_t ih = oh + ky - 1, iw = ow + kx - 1;
                            if (ih < 0 || ih >= H || iw < 0 || iw >= W)
                                continue;
                            for (int64_t i = 0; i < ICg; ++i)
                                acc += static_cast<double>(
                                               x[((n * H + ih) * W + iw) * IC
                                                       + g * ICg + i])
                                        * w[(((g * K + ky) * K + kx) * ICg + i)
                                                        * OCg
                                                + o];
                        }
                    ref[((n * H + oh) * W + ow) * OC + oc] = acc;
                }
    for (const conv_algo_t algo :
            {conv_algo_t::onednn, conv_algo_t::reference, conv_algo_t::none}) {
        SCOPED_TRACE(static_cast<int>(algo));
        zendnnl::lowoha::conv::conv_params p;
        p.dims.batch = N;
        p.dims.in_height = H;
        p.dims.in_width = W;
        p.dims.in_channels = IC;
        p.dims.out_channels = OC;
        p.dims.filter_height = p.dims.filter_width = K;
        p.dims.out_height = H;
        p.dims.out_width = W;
        p.pad_top = p.pad_left = p.pad_bottom = p.pad_right = 1;
        p.depthwise.groups = G;
        p.algo = algo;
        p.dtypes.input = p.dtypes.filter = p.dtypes.output = p.dtypes.bias
                = data_type_t::f32;
        std::vector<float> y(ref.size(), 777.0f);
        ASSERT_EQ(zendnnl::lowoha::conv::conv_direct(
                          x.data(), w.data(), bias.data(), y.data(), false, p),
                status_t::success);
        for (size_t i = 0; i < y.size(); ++i)
            ASSERT_NEAR(y[i], ref[i], 1e-4) << "element " << i;
    }
}

// The output check itself: it refuses a requantization one step up, a floor
// instead of the rounding, a write past the output and an output left
// unwritten.
TEST(ConvOracle, RefusesOutputsOneStepOffOrNotWrittenAsAsked) {
    conv_case c;
    c.seed = 43;
    conv_data d = make_data(c);
    ASSERT_EQ(run_conv(c, d, conv_algo_t::reference), status_t::success);
    ASSERT_EQ(check_output(c, d), "");
    const size_t n = d.expected.size();
    const double inv = 1.0 / d.dst_scale[0];
    conv_data up = d, floored = d;
    for (size_t i = 0; i < n; ++i) {
        up.output[i] = static_cast<uint8_t>(std::min(255, d.output[i] + 1));
        const double x = std::floor(d.expected[i] * inv + d.dst_zp[0]);
        floored.output[i] = static_cast<uint8_t>(std::clamp(x, 0.0, 255.0));
    }
    EXPECT_NE(check_output(c, up), "");
    EXPECT_NE(check_output(c, floored), "");
    conv_data past = d;
    past.output[n] = static_cast<uint8_t>(past.output[n] ^ 1);
    EXPECT_NE(check_output(c, past), "");
    conv_data unwritten = d;
    reset_output(c, unwritten);
    EXPECT_NE(check_output(c, unwritten), "");
}

TEST_P(ConvInt8, ReferenceMatchesOracle) {
    const conv_case &c = GetParam();
    conv_data d = make_data(c);
    ASSERT_EQ(run_conv(c, d, conv_algo_t::reference), status_t::success);
    EXPECT_EQ(check_output(c, d), "");
}

#if ZENDNNL_DEPENDS_ONEDNN
// A constant filter's weights are reordered once and cached by address: the
// second call reads them back and writes the same bytes. The caches start
// cold: an earlier test's filter, freed, may have had this one's address.
TEST(ConvOneDnn, CachedWeightsWriteTheSameBytes) {
    zendnnl::lowoha::conv::clear_conv_onednn_weight_caches();
    conv_case c;
    c.fusion = fusion_t::add_relu;
    c.seed = 77;
    conv_data d = make_data(c);
    ASSERT_EQ(run_conv(c, d, conv_algo_t::onednn, true), status_t::success);
    const bytes_t first = d.output;
    EXPECT_EQ(check_output(c, d), "");
    ASSERT_EQ(run_conv(c, d, conv_algo_t::onednn, true), status_t::success);
    EXPECT_EQ(d.output, first);
}

// A constant filter changed in place is reordered again after
// clear_conv_onednn_weight_caches: the call then writes what an uncached
// call over the changed filter at another address writes.
TEST(ConvOneDnn, ClearedCachesReorderAChangedFilter) {
    conv_case c;
    c.fusion = fusion_t::add_relu;
    c.seed = 79;
    conv_data d = make_data(c);
    ASSERT_EQ(run_conv(c, d, conv_algo_t::onednn, true), status_t::success);
    for (uint8_t &b : d.filter)
        b = static_cast<uint8_t>(b ^ 0x55);
    conv_data fresh = d;
    ASSERT_EQ(
            run_conv(c, fresh, conv_algo_t::onednn, false), status_t::success);
    zendnnl::lowoha::conv::clear_conv_onednn_weight_caches();
    ASSERT_EQ(run_conv(c, d, conv_algo_t::onednn, true), status_t::success);
    EXPECT_EQ(d.output, fresh.output);
}

TEST_P(ConvInt8, OneDnnMatchesOracle) {
    onednn_matches_oracle(GetParam());
}

// A float sum of a nonzero zero point, which oneDNN's sum drops, runs on the
// reference: (old - zero_point) * scale is added.
TEST(ConvOneDnn, FloatSumOfAZeroPointMatchesTheReference) {
    conv_case c;
    c.src = data_type_t::bf16;
    c.dst = data_type_t::f32;
    c.fusion = fusion_t::sum;
    conv_data ref = make_data(c), dnnl = make_data(c);
    ref.residual_zp = dnnl.residual_zp = 2;
    ASSERT_EQ(run_conv(c, ref, conv_algo_t::reference), status_t::success);
    ASSERT_EQ(run_conv(c, dnnl, conv_algo_t::onednn), status_t::success);
    EXPECT_EQ(compare_outputs(c, ref.output, dnnl.output), "");
}

// An INT8 sum beside a quantized residual operand, two sums over one output
// on oneDNN, runs on the reference.
TEST(ConvOneDnn, Int8SumBesideAQuantizedResidualMatchesTheReference) {
    conv_case c;
    c.fusion = fusion_t::sum;
    // An operand of other values than the output the sum reads.
    bytes_t other;
    const auto run = [&](conv_algo_t algo, conv_data &d) {
        conv_params p = make_params(c, d, algo);
        other.assign(d.residual.size(), 0);
        for (size_t i = 0; i < other.size(); ++i)
            other[i] = static_cast<uint8_t>(255 - d.residual[i]);
        zendnnl::lowoha::conv::conv_postop add;
        add.po_type = zendnnl::common::post_op_type_t::binary_add;
        add.buff = other.data();
        add.dtype = data_type_t::u8;
        add.scale = 0.05f;
        add.zero_point = 4;
        p.postop_.push_back(add);
        return zendnnl::lowoha::conv::conv_direct(d.input.data(),
                d.filter.data(), d.bias.data(), d.output.data(), false, p);
    };
    conv_data ref = make_data(c), dnnl = make_data(c);
    ASSERT_EQ(run(conv_algo_t::reference, ref), status_t::success);
    ASSERT_EQ(run(conv_algo_t::onednn, dnnl), status_t::success);
    EXPECT_EQ(compare_outputs(c, ref.output, dnnl.output), "");
}
#endif

INSTANTIATE_TEST_SUITE_P(
        Sweep, ConvInt8, ::testing::ValuesIn(int8_cases()), case_name);

TEST_P(ConvBf16, ReferenceMatchesOracle) {
    const conv_case &c = GetParam();
    conv_data d = make_data(c);
    ASSERT_EQ(run_conv(c, d, conv_algo_t::reference), status_t::success);
    EXPECT_EQ(check_output(c, d), "");
}

#if ZENDNNL_DEPENDS_ONEDNN
TEST_P(ConvBf16, OneDnnMatchesOracle) {
    onednn_matches_oracle(GetParam());
}
#endif

INSTANTIATE_TEST_SUITE_P(
        Sweep, ConvBf16, ::testing::ValuesIn(bf16_cases()), case_name);

TEST_P(ConvChain, ReferenceMatchesOracle) {
    const conv_case &c = GetParam();
    conv_data d = make_data(c);
    ASSERT_EQ(run_conv(c, d, conv_algo_t::reference), status_t::success);
    EXPECT_EQ(check_output(c, d), "");
}

#if ZENDNNL_DEPENDS_ONEDNN
TEST_P(ConvChain, OneDnnMatchesOracle) {
    // A call oneDNN hands to the reference (a quantized binary_mul, an
    // operand of its own scale) is ReferenceMatchesOracle's.
    onednn_matches_oracle(GetParam());
}
#endif

INSTANTIATE_TEST_SUITE_P(
        Chains, ConvChain, ::testing::ValuesIn(chain_cases()), case_name);

// Grouped and depthwise convolutions, INT8 and float, in each filter layout,
// on the reference and as calls of no algorithm, which the native
// convolution hands to the reference.
TEST_P(ConvGroupedSweep, ReferenceMatchesOracle) {
    const conv_case &c = GetParam();
    conv_data d = make_data(c);
    ASSERT_EQ(run_conv(c, d, conv_algo_t::reference), status_t::success);
    EXPECT_EQ(check_output(c, d), "");
    conv_algo_scope_t unset(-1);
    ASSERT_EQ(run_conv(c, d, conv_algo_t::none), status_t::success);
    EXPECT_EQ(check_output(c, d), "");
}

#if ZENDNNL_DEPENDS_ONEDNN
TEST_P(ConvGroupedSweep, OneDnnMatchesOracle) {
    // oneDNN takes float depthwise hwio filters; it hands the others to the
    // reference.
    onednn_matches_oracle(GetParam());
}
#endif

INSTANTIATE_TEST_SUITE_P(Sweep, ConvGroupedSweep,
        ::testing::ValuesIn(grouped_cases()), case_name);
