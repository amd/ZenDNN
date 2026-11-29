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

// The native u8 / s8 pooling kernels against a scalar reference of their
// definition (native_kernel.hpp), over ResNet's pools and odd shapes.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"
#include "lowoha_operators/pooling/lowoha_pooling.hpp"

namespace {

namespace lp = zendnnl::lowoha::pooling;
using zendnnl::common::data_type_t;

/// A pooling: k, stride and pad along the height (and the width, unless
/// kw, sw, pb and pr give its own and the bottom and right pads).
struct pool_case {
    int64_t n, h, w, c, k, stride, pad;
    bool max;
    bool include_pad;
    bool is_signed;
    int32_t zp;
    int64_t kw = 0, sw = 0, pb = -1, pr = -1;

    int64_t kw_() const { return kw > 0 ? kw : k; }
    int64_t sw_() const { return sw > 0 ? sw : stride; }
    int64_t pb_() const { return pb >= 0 ? pb : pad; }
    int64_t pr_() const { return pr >= 0 ? pr : pad; }
    int64_t oh() const { return (h + pad + pb_() - k) / stride + 1; }
    int64_t ow() const { return (w + pad + pr_() - kw_()) / sw_() + 1; }
};

std::string name_of(const pool_case &t) {
    return "n" + std::to_string(t.n) + "_" + std::to_string(t.h) + "x"
            + std::to_string(t.w) + "x" + std::to_string(t.c) + "_k"
            + std::to_string(t.k) + "x" + std::to_string(t.kw_()) + "s"
            + std::to_string(t.stride) + "x" + std::to_string(t.sw_()) + "p"
            + std::to_string(t.pad) + std::to_string(t.pad)
            + std::to_string(t.pb_()) + std::to_string(t.pr_())
            + (t.max ? "_max" : "_avg") + (t.include_pad ? "_incl" : "")
            + (t.is_signed ? "_s8" : "_u8") + "_zp"
            + std::to_string(t.zp < 0 ? -t.zp : t.zp);
}

lp::pool_params params_of(const pool_case &t) {
    lp::pool_params p;
    p.dims.batch = t.n;
    p.dims.in_height = t.h;
    p.dims.in_width = t.w;
    p.dims.channels = t.c;
    p.dims.kernel_height = t.k;
    p.dims.kernel_width = t.kw_();
    p.dims.out_height = t.oh();
    p.dims.out_width = t.ow();
    p.stride_h = static_cast<uint32_t>(t.stride);
    p.stride_w = static_cast<uint32_t>(t.sw_());
    p.pad_top = p.pad_left = static_cast<uint32_t>(t.pad);
    p.pad_bottom = static_cast<uint32_t>(t.pb_());
    p.pad_right = static_cast<uint32_t>(t.pr_());
    p.is_max_pooling = t.max;
    p.avg_mode = t.include_pad ? lp::avg_pooling_mode_t::include_padding
                               : lp::avg_pooling_mode_t::exclude_padding;
    p.dtypes.src = p.dtypes.dst
            = t.is_signed ? data_type_t::s8 : data_type_t::u8;
    p.zero_point = t.zp;
    return p;
}

/// PyTorch's quantized pooling, one value at a time: the maximum stored
/// value, or quantize(avg_pool(dequantize(x))) with one scale and the zero
/// point, the padding being real zero, in f64.
std::vector<int32_t> reference(const pool_case &t, const lp::pool_params &p,
        const std::vector<int32_t> &x) {
    const int64_t OH = p.dims.out_height, OW = p.dims.out_width;
    const int32_t lo = t.is_signed ? -128 : 0, hi = t.is_signed ? 127 : 255;
    std::vector<int32_t> y(t.n * OH * OW * t.c);
    for (int64_t n = 0; n < t.n; ++n)
        for (int64_t oh = 0; oh < OH; ++oh)
            for (int64_t ow = 0; ow < OW; ++ow)
                for (int64_t c = 0; c < t.c; ++c) {
                    int64_t sum = 0, count = 0;
                    int32_t best = lo;
                    for (int64_t ky = 0; ky < t.k; ++ky)
                        for (int64_t kx = 0; kx < t.kw_(); ++kx) {
                            const int64_t ih = oh * t.stride - t.pad + ky;
                            const int64_t iw = ow * t.sw_() - t.pad + kx;
                            if (ih < 0 || ih >= t.h || iw < 0 || iw >= t.w)
                                continue;
                            const int32_t v
                                    = x[((n * t.h + ih) * t.w + iw) * t.c + c];
                            best = std::max(best, v);
                            sum += v - t.zp;
                            ++count;
                        }
                    int32_t out = best;
                    if (!t.max) {
                        const int64_t div = t.include_pad
                                ? t.k * t.kw_()
                                : std::max<int64_t>(1, count);
                        const double mean = static_cast<double>(sum)
                                / static_cast<double>(div);
                        out = static_cast<int32_t>(std::nearbyint(mean)) + t.zp;
                        out = std::clamp(out, lo, hi);
                    }
                    y[((n * OH + oh) * OW + ow) * t.c + c] = out;
                }
    return y;
}

class PoolingNative : public ::testing::TestWithParam<pool_case> {};

TEST_P(PoolingNative, MatchesItsDefinition) {
    if (!zendnnl::lowoha::matmul::native::native_hw().base_isa)
        GTEST_SKIP() << "no AVX-512";
    const pool_case t = GetParam();
    lp::pool_params p = params_of(t);
    std::mt19937 rng(static_cast<uint32_t>(t.c * 31 + t.k));
    std::uniform_int_distribution<int> d(
            t.is_signed ? -128 : 0, t.is_signed ? 127 : 255);
    std::vector<int32_t> x(t.n * t.h * t.w * t.c);
    std::vector<uint8_t> in(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = d(rng);
        in[i] = static_cast<uint8_t>(x[i]);
    }
    const std::vector<int32_t> ref = reference(t, p, x);
    std::vector<uint8_t> out(ref.size(), 0x5a);
    ASSERT_EQ(lp::pooling_direct(in.data(), out.data(), p),
            zendnnl::error_handling::status_t::success);
    EXPECT_EQ(p.algo, lp::pooling_algo_t::native);
    for (size_t i = 0; i < ref.size(); ++i) {
        const int32_t got = t.is_signed ? static_cast<int8_t>(out[i]) : out[i];
        ASSERT_EQ(got, ref[i]) << "element " << i;
    }
}

// u8 / s8 tensors have no kernel but the native one: another algorithm
// reports failure instead of leaving the output unwritten.
TEST(PoolingNative, OtherAlgorithmsReportU8AsFailure) {
    const pool_case t {1, 9, 11, 37, 3, 2, 1, true, false, false, 0};
    std::vector<uint8_t> in(t.n * t.h * t.w * t.c, 7), out(4096, 0x5a);
    for (const auto algo :
            {lp::pooling_algo_t::reference, lp::pooling_algo_t::onednn}) {
        lp::pool_params p = params_of(t);
        p.algo = algo;
        EXPECT_EQ(lp::pooling_direct(in.data(), out.data(), p),
                zendnnl::error_handling::status_t::failure);
    }
}

std::vector<pool_case> cases() {
    std::vector<pool_case> v;
    for (bool s : {false, true}) {
        const int32_t zp = s ? -3 : 117;
        // ResNet: the stem's 3x3 / 2 max pool, and the global average of 7x7.
        v.push_back({2, 112, 112, 64, 3, 2, 1, true, false, s, 0});
        v.push_back({3, 7, 7, 2048, 7, 1, 0, false, false, s, zp});
        // Odd channels and sizes, padding, both average modes.
        v.push_back({1, 9, 11, 37, 3, 2, 1, true, false, s, 0});
        v.push_back({1, 9, 11, 37, 3, 2, 1, false, false, s, zp});
        v.push_back({2, 8, 8, 70, 3, 1, 1, false, true, s, zp});
        // Padding counted, a zero point far from the input's middle.
        v.push_back({1, 6, 7, 64, 3, 1, 1, false, true, s, s ? 40 : 200});
        v.push_back({1, 5, 6, 130, 2, 2, 0, false, false, s, 0});
        v.push_back({1, 13, 13, 1, 5, 3, 2, true, false, s, 0});
        // Windows past 32768 positions, both average modes.
        v.push_back({1, 200, 200, 70, 200, 1, 0, false, false, s, zp});
        v.push_back({1, 190, 190, 3, 192, 1, 1, false, true, s, zp});
        // Kernels, strides and pads of their own along the width, and
        // bottom and right pads apart from the top and left.
        v.push_back({2, 9, 13, 40, 3, 2, 1, true, false, s, 0, 2, 1, 0, 2});
        v.push_back({1, 11, 7, 70, 2, 1, 0, false, false, s, zp, 4, 3, 1, 1});
        v.push_back({1, 10, 12, 33, 3, 3, 1, false, true, s, zp, 5, 2, 2, 0});
        // Windows all in the padding: no input position.
        v.push_back({1, 1, 1, 64, 1, 1, 2, true, false, s, 0});
        v.push_back({1, 1, 1, 64, 1, 1, 2, false, false, s, zp});
        v.push_back({1, 1, 1, 64, 1, 1, 2, false, true, s, zp});
    }
    return v;
}

// Native pooling refuses what it cannot run: f32 asked of it, and a u8
// input with an s8 output on any algorithm.
TEST(PoolingNative, RefusesWhatItCannotRun) {
    const pool_case t {1, 9, 11, 37, 3, 2, 1, true, false, false, 0};
    std::vector<float> fin(t.n * t.h * t.w * t.c, 1.0f), fout(4096, 0.0f);
    lp::pool_params p = params_of(t);
    p.algo = lp::pooling_algo_t::native;
    p.dtypes.src = p.dtypes.dst = data_type_t::f32;
    EXPECT_EQ(lp::pooling_direct(fin.data(), fout.data(), p),
            zendnnl::error_handling::status_t::failure);
    std::vector<uint8_t> in(t.n * t.h * t.w * t.c, 7), out(4096, 0x5a);
    lp::pool_params q = params_of(t);
    q.dtypes.dst = data_type_t::s8;
    EXPECT_EQ(lp::pooling_direct(in.data(), out.data(), q),
            zendnnl::error_handling::status_t::failure);
}

// A 3000 x 3000 window: a sum of 255s past int32 still averages 255, and
// alternate rows of the type's bounds average half way, rounded to even.
TEST(PoolingNative, LargeWindowsAverageExactly) {
    if (!zendnnl::lowoha::matmul::native::native_hw().base_isa)
        GTEST_SKIP() << "no AVX-512";
    for (const bool s : {false, true}) {
        const int32_t lo = s ? -128 : 0, hi = s ? 127 : 255;
        for (const int32_t zp : {0, s ? -3 : 1}) {
            const pool_case t {
                    1, 3000, 3000, 1, 3000, 1, 0, false, false, s, zp};
            const lp::pool_params p = params_of(t);
            for (const bool halves : {false, true}) {
                SCOPED_TRACE(name_of(t) + (halves ? "_halves" : "_full"));
                std::vector<int32_t> x(t.h * t.w, hi);
                if (halves)
                    for (int64_t y = 1; y < t.h; y += 2)
                        std::fill_n(x.begin() + y * t.w, t.w, lo);
                std::vector<uint8_t> in(x.size());
                for (size_t i = 0; i < x.size(); ++i)
                    in[i] = static_cast<uint8_t>(x[i]);
                const std::vector<int32_t> ref = reference(t, p, x);
                lp::pool_params run = p;
                std::vector<uint8_t> out(1, 0x5a);
                ASSERT_EQ(lp::pooling_direct(in.data(), out.data(), run),
                        zendnnl::error_handling::status_t::success);
                const int32_t got = s ? static_cast<int8_t>(out[0]) : out[0];
                EXPECT_EQ(got, ref[0]);
            }
        }
    }
    // A 257 x 257 window of 33025 values of 129 and 33024 of 128: a mean
    // just past 128.5, which a float quotient rounds to the half.
    const pool_case t {1, 257, 257, 1, 257, 1, 0, false, false, false, 0};
    std::vector<int32_t> x(t.h * t.w, 128);
    std::fill_n(x.begin(), 33025, 129);
    std::vector<uint8_t> in(x.begin(), x.end()), out(1, 0x5a);
    lp::pool_params run = params_of(t);
    ASSERT_EQ(lp::pooling_direct(in.data(), out.data(), run),
            zendnnl::error_handling::status_t::success);
    EXPECT_EQ(out[0], 129);
    EXPECT_EQ(reference(t, params_of(t), x)[0], 129);
}

INSTANTIATE_TEST_SUITE_P(Sweep, PoolingNative, ::testing::ValuesIn(cases()),
        [](const ::testing::TestParamInfo<pool_case> &i) {
            return name_of(i.param) + "_" + std::to_string(i.index);
        });

} // namespace
