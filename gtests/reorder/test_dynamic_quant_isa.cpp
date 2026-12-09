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

/// @file test_dynamic_quant_isa.cpp
/// @brief Dynamic-quant dispatch without the native ISA: the AVX-512
/// kernels are declined and the portable path computes the scales.

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "gtest_utils.hpp"
#include "lowoha_operators/reorder/lowoha_reorder_utils.hpp"
#include "lowoha_operators/reorder/reorder_data_type/dynamic_quant_impl/dynamic_kernels.hpp"

namespace {

using namespace zendnnl::lowoha::reorder;

constexpr int64_t kRows = 8;
constexpr int64_t kCols = 64;
constexpr int64_t kGroups = 4;
constexpr float kScaleSentinel = -3.0f;
constexpr int32_t kZpSentinel = -1;
constexpr uint8_t kDstSentinel = 77;

// f32 or bf16 source quantized to s8 (symmetric) or u8 (asymmetric), with one
// scale per row ({rows, 1}) or per group of columns ({rows, groups}).
struct dynamic_quant_case_t {
    dynamic_quant_case_t(data_type_t src_dt, bool symmetric, int64_t groups)
        : src_f32(kRows * kCols)
        , src_bf16(kRows * kCols)
        , dst(kRows * kCols, kDstSentinel)
        , scale(kRows * groups, kScaleSentinel)
        , zp(kRows * groups, kZpSentinel) {
        for (size_t i = 0; i < src_f32.size(); ++i) {
            src_f32[i]
                    = static_cast<float>(static_cast<int>(i % 23) - 9) * 0.25f;
            src_bf16[i] = float_to_bf16(src_f32[i]);
        }
        params.src_dtype = src_dt;
        params.dst_dtype = symmetric ? data_type_t::s8 : data_type_t::u8;
        params.src_shape = {kRows, kCols};
        params.dst_shape = {kRows, kCols};
        params.dynamic_quant = true;
        params.algo = reorder_algo_t::native;
        params.quant_params.scale.buff = scale.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = {kRows, groups};
        if (!symmetric) {
            params.quant_params.zero_point.buff = zp.data();
            params.quant_params.zero_point.dt = data_type_t::s32;
            params.quant_params.zero_point.dims = {kRows, groups};
        }
    }
    dynamic_quant_case_t(const dynamic_quant_case_t &) = delete;
    dynamic_quant_case_t &operator=(const dynamic_quant_case_t &) = delete;

    const void *src() const {
        return params.src_dtype == data_type_t::f32
                ? static_cast<const void *>(src_f32.data())
                : static_cast<const void *>(src_bf16.data());
    }

    bool untouched() const {
        for (uint8_t v : dst) {
            if (v != kDstSentinel) { return false; }
        }
        for (float v : scale) {
            if (v != kScaleSentinel) { return false; }
        }
        for (int32_t v : zp) {
            if (v != kZpSentinel) { return false; }
        }
        return true;
    }

    std::vector<float> src_f32;
    std::vector<uint16_t> src_bf16;
    std::vector<uint8_t> dst;
    std::vector<float> scale;
    std::vector<int32_t> zp;
    reorder_params_t params;
};

TEST(DynamicQuantIsa, DispatchDeclinesWithoutNativeIsa) {
    const bool has_native_isa = reorder_native_isa_available();
    for (data_type_t src_dt : {data_type_t::f32, data_type_t::bf16}) {
        for (bool symmetric : {true, false}) {
            dynamic_quant_case_t fused(src_dt, symmetric, 1);
            EXPECT_FALSE(dispatch_fused_per_token(fused.src(), fused.dst.data(),
                    fused.params, kRows, kCols, false));
            EXPECT_TRUE(fused.untouched());

            dynamic_quant_case_t unfused(src_dt, symmetric, 1);
            EXPECT_FALSE(dispatch_unfused_per_token(unfused.src(),
                    unfused.dst.data(), unfused.params, kRows, kCols, false));
            EXPECT_TRUE(unfused.untouched());

            dynamic_quant_case_t grouped(src_dt, symmetric, kGroups);
            EXPECT_FALSE(dispatch_fused_per_group(grouped.src(),
                    grouped.dst.data(), grouped.params, kRows, kCols, false));
            EXPECT_TRUE(grouped.untouched());

            // The same calls are dispatched where the ISA is present.
            if (has_native_isa) {
                EXPECT_TRUE(dispatch_fused_per_token(fused.src(),
                        fused.dst.data(), fused.params, kRows, kCols, true));
                EXPECT_TRUE(dispatch_fused_per_group(grouped.src(),
                        grouped.dst.data(), grouped.params, kRows, kCols,
                        true));
            }
        }
    }

    dynamic_quant_case_t token(data_type_t::bf16, true, 1);
    dynamic_quant_case_t group(data_type_t::bf16, true, kGroups);
    dynamic_quant_case_t channel(data_type_t::bf16, true, 1);
    const std::vector<int> rows {static_cast<int>(kRows)};
    const std::vector<int> cols {static_cast<int>(kCols)};
    group_dynamic_quant_params_t group_params;
    group_params.src_dtype = data_type_t::bf16;
    group_params.dst_dtype = data_type_t::s8;
    group_params.scale_dtype = data_type_t::f32;
    group_params.num_groups = static_cast<int32_t>(kGroups);
    EXPECT_FALSE(dispatch_group_dynamic_per_token({token.src()}, rows, cols,
            cols, {token.dst.data()}, cols, {token.scale.data()}, group_params,
            false));
    EXPECT_TRUE(token.untouched());
    EXPECT_FALSE(dispatch_group_dynamic_per_group({group.src()}, rows, cols,
            cols, {group.dst.data()}, cols, {group.scale.data()}, group_params,
            false));
    EXPECT_TRUE(group.untouched());
    EXPECT_FALSE(dispatch_group_dynamic_per_channel({channel.src()}, rows, cols,
            cols, {channel.dst.data()}, cols, {channel.scale.data()},
            group_params, false));
    EXPECT_TRUE(channel.untouched());
}

TEST(DynamicQuantIsa, ScalesWithoutNativeIsaMatchNativeKernels) {
    const bool has_native_isa = reorder_native_isa_available();
    for (data_type_t src_dt : {data_type_t::f32, data_type_t::bf16}) {
        for (bool symmetric : {true, false}) {
            dynamic_quant_case_t portable(src_dt, symmetric, 1);
            ASSERT_EQ(compute_dynamic_quant_params(
                              portable.src(), portable.params, false),
                    status_t::success);
            for (float v : portable.scale) {
                ASSERT_GT(v, 0.0f);
            }
            if (!has_native_isa) { continue; }
            dynamic_quant_case_t native(src_dt, symmetric, 1);
            ASSERT_EQ(compute_dynamic_quant_params(
                              native.src(), native.params, true),
                    status_t::success);
            for (int64_t m = 0; m < kRows; ++m) {
                EXPECT_FLOAT_EQ(portable.scale[m], native.scale[m])
                        << "row " << m;
                if (!symmetric) {
                    EXPECT_EQ(portable.zp[m], native.zp[m]) << "row " << m;
                }
            }
        }
    }
}

} // namespace
