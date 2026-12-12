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

// An f32 input the convolution quantizes (quant.src_dt): every algorithm, and
// the native one staged and not, writes the bytes of the same convolution
// over the input quantize_per_tensor gives.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "conv_test_utils.hpp"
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

bool vnni() {
    const auto &hw = zendnnl::lowoha::matmul::native::native_hw();
    return hw.base_isa && hw.uarch.avx512vnni;
}

/// The stem (3 channels, 7x7 / 2, padded: always staged), a 3x3 and a 1x1
/// of 64 channels, grouped and depthwise 3x3s; u8 and s8.
std::vector<conv_case> cases() {
    std::vector<conv_case> v;
    conv_case stem;
    stem.kh = stem.kw = 7;
    stem.sh = stem.sw = 2;
    stem.pt = stem.pl = stem.pb = stem.pr = 3;
    stem.ic = 3;
    stem.oc = 64;
    stem.n = 2;
    stem.ih = stem.iw = 37;
    v.push_back(stem);
    conv_case k3;
    k3.ic = 16;
    k3.oc = 48;
    k3.ih = k3.iw = 11;
    k3.fusion = fusion_t::none;
    v.push_back(k3);
    conv_case k1;
    k1.kh = k1.kw = 1;
    k1.pt = k1.pl = k1.pb = k1.pr = 0;
    k1.ic = 64;
    k1.oc = 64;
    k1.ih = k1.iw = 9;
    v.push_back(k1);
    // Grouped filters (hwio and oihw) and a depthwise one of multiplier 2
    // (ohwi), which run on the reference on every algorithm.
    conv_case g;
    g.ic = 16;
    g.oc = 32;
    g.ih = g.iw = 9;
    g.groups = 4;
    g.layout = conv_weight_layout_t::hwio;
    v.push_back(g);
    g.layout = conv_weight_layout_t::oihw;
    v.push_back(g);
    conv_case dw = g;
    dw.groups = 1;
    dw.depthwise = true;
    dw.layout = conv_weight_layout_t::ohwi;
    v.push_back(dw);
    for (size_t i = 0, n = v.size(); i < n; ++i) {
        conv_case s = v[i];
        s.src = data_type_t::s8;
        s.dst = data_type_t::s8;
        s.seed = 7;
        v.push_back(s);
    }
    return v;
}

/// f32 values of c's input whose quantization spans the type and beyond,
/// around the rounding boundaries; q holds their quantize_per_tensor.
std::vector<float> f32_input(
        const conv_case &c, const conv_data &d, bytes_t &q) {
    const size_t n = static_cast<size_t>(c.n * c.ih * c.iw * c.ic);
    const bool sgn = c.src == data_type_t::s8;
    const float scale = d.src_scale[0];
    const int32_t zp = d.src_zp[0];
    const float inv = static_cast<float>(1.0 / static_cast<double>(scale));
    std::mt19937 rng(c.seed + 100);
    std::uniform_int_distribution<int> level(sgn ? -150 : -20, sgn ? 150 : 275);
    std::uniform_int_distribution<int> frac(0, 4);
    const float fracs[5] = {-0.5f, -0.25f, 0.0f, 0.25f, 0.5f};
    std::vector<float> x(n);
    q.resize(n);
    for (size_t i = 0; i < n; ++i) {
        x[i] = (static_cast<float>(level(rng) - zp) + fracs[frac(rng)]) * scale;
        const int32_t v = static_cast<int32_t>(std::nearbyint(x[i] * inv)) + zp;
        q[i] = static_cast<uint8_t>(
                std::clamp(v, sgn ? -128 : 0, sgn ? 127 : 255));
    }
    return x;
}

/// Runs c over d's buffers with the f32 input x on algo; params as the call
/// left them.
status_t run_f32(const conv_case &c, conv_data &d, const std::vector<float> &x,
        conv_algo_t algo, conv_params &params) {
    params = make_params(c, d, algo);
    params.dtypes.input = data_type_t::f32;
    params.quant.src_dt = c.src;
    return lc::conv_direct(x.data(), d.filter.data(),
            c.bias_dt == data_type_t::none ? nullptr : d.bias.data(),
            d.output.data(), false, params);
}

} // namespace

TEST(ConvQuantizeInput, EveryAlgorithmWritesTheBytesOfTheQuantizedInput) {
    for (const conv_case &c : cases()) {
        SCOPED_TRACE(c.name());
        for (const conv_algo_t algo : {conv_algo_t::native_direct,
                     conv_algo_t::reference, conv_algo_t::onednn}) {
            // Only the native convolution needs AVX512-VNNI.
            if (algo == conv_algo_t::native_direct && !vnni()) continue;
            SCOPED_TRACE(static_cast<int>(algo));
            for (const std::string cfg : {"", "staged=1", "staged=0"}) {
                if (algo != conv_algo_t::native_direct && !cfg.empty())
                    continue;
                SCOPED_TRACE(cfg);
                config_scope_t scope(cfg);
                conv_data d = make_data(c);
                bytes_t q;
                const std::vector<float> x = f32_input(c, d, q);
                d.input = q;
                ASSERT_EQ(run_conv(c, d, algo), status_t::success);
                const bytes_t expected = d.output;
                reset_output(c, d);
                const uint64_t before = nat::native_conv_runs();
                conv_params params;
                ASSERT_EQ(run_f32(c, d, x, algo, params), status_t::success);
                if (algo == conv_algo_t::native_direct) {
                    // The native convolution declines grouped filters.
                    const bool dense = c.groups == 1 && !c.depthwise;
                    EXPECT_EQ(
                            nat::native_conv_runs(), before + (dense ? 1 : 0));
                }
                EXPECT_EQ(d.output, expected);
                // The caller's parameters keep describing its f32 input.
                EXPECT_EQ(params.dtypes.input, data_type_t::f32);
                EXPECT_EQ(params.quant.src_dt, c.src);
            }
        }
    }
}

// quant.src_dt takes an f32 input over an s8 filter, and a zero point of its
// type.
TEST(ConvQuantizeInput, RefusesSrcDtOtherThanAnF32InputOfItsRange) {
    conv_case c;
    conv_data d = make_data(c);
    conv_params p = make_params(c, d, conv_algo_t::reference);
    p.quant.src_dt = data_type_t::u8;
    EXPECT_NE(lc::conv_direct(d.input.data(), d.filter.data(), d.bias.data(),
                      d.output.data(), false, p),
            status_t::success);
    const std::vector<float> x(d.input.size(), 0.0f);
    conv_params p2 = make_params(c, d, conv_algo_t::reference);
    p2.dtypes.input = data_type_t::f32;
    p2.quant.src_dt = data_type_t::s8;
    std::vector<int32_t> zp {200};
    p2.quant.src_zp = {zp.data(), data_type_t::s32, {1}};
    EXPECT_NE(lc::conv_direct(x.data(), d.filter.data(), d.bias.data(),
                      d.output.data(), false, p2),
            status_t::success);
}
