/*******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 ******************************************************************************/

/// @file test_dynamic_quant_team.cpp
/// @brief The per-token dynamic quantization kernels on a team smaller than
///        the thread count they read.
///
/// A call of fewer rows than threads gives every row, scale and zero point
/// the bits of that row quantized on its own, whatever team its parallel
/// region gets.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <omp.h>

#include "common/bfloat16.hpp"
#include "common/float16.hpp"
#include "gtest_utils.hpp"
#include "lowoha_operators/reorder/lowoha_reorder_common.hpp"
#include "lowoha_operators/reorder/reorder_data_type/dynamic_quant_impl/dynamic_kernels.hpp"

namespace {

namespace rdr = zendnnl::lowoha::reorder;
using zendnnl::common::bfloat16_t;
using zendnnl::common::float16_t;

enum class src_t { bf16, f16, f32 };

using quant_fn_t = void (*)(const void *src, void *dst, float *scales,
        int32_t *zps, int64_t M, int64_t N);

struct kernel_t {
    const char *name;
    src_t src;
    quant_fn_t run;
};

void bf16_s8(
        const void *s, void *d, float *sc, int32_t *, int64_t M, int64_t N) {
    rdr::dynamic_per_token_quant_bf16_s8_native(
            static_cast<const uint16_t *>(s), static_cast<int8_t *>(d), sc, M,
            N);
}

void f32_s8(
        const void *s, void *d, float *sc, int32_t *, int64_t M, int64_t N) {
    rdr::dynamic_per_token_quant_f32_s8_native(
            static_cast<const float *>(s), static_cast<int8_t *>(d), sc, M, N);
}

void bf16_u8(
        const void *s, void *d, float *sc, int32_t *zp, int64_t M, int64_t N) {
    rdr::dynamic_per_token_quant_bf16_u8_native(
            static_cast<const uint16_t *>(s), static_cast<uint8_t *>(d), sc, zp,
            M, N);
}

void f32_u8(
        const void *s, void *d, float *sc, int32_t *zp, int64_t M, int64_t N) {
    rdr::dynamic_per_token_quant_f32_u8_native(static_cast<const float *>(s),
            static_cast<uint8_t *>(d), sc, zp, M, N);
}

void f16_s8(
        const void *s, void *d, float *sc, int32_t *, int64_t M, int64_t N) {
    rdr::dynamic_per_token_quant_f16_s8_native(static_cast<const uint16_t *>(s),
            static_cast<int8_t *>(d), sc, M, N);
}

void f16_s8_ph(
        const void *s, void *d, float *sc, int32_t *, int64_t M, int64_t N) {
    rdr::dynamic_per_token_quant_f16_s8_avx512fp16(
            static_cast<const uint16_t *>(s), static_cast<int8_t *>(d), sc, M,
            N);
}

std::vector<kernel_t> kernels() {
    std::vector<kernel_t> k {
            {"dynamic_per_token_quant_bf16_s8_native", src_t::bf16, bf16_s8},
            {"dynamic_per_token_quant_f32_s8_native", src_t::f32, f32_s8},
            {"dynamic_per_token_quant_bf16_u8_native", src_t::bf16, bf16_u8},
            {"dynamic_per_token_quant_f32_u8_native", src_t::f32, f32_u8},
            {"dynamic_per_token_quant_f16_s8_native", src_t::f16, f16_s8}};
    if (rdr::can_use_f16_fma_kernel())
        k.push_back({"dynamic_per_token_quant_f16_s8_avx512fp16", src_t::f16,
                f16_s8_ph});
    return k;
}

std::vector<uint8_t> make_source(src_t src, int64_t M, int64_t N) {
    std::mt19937 gen(static_cast<uint32_t>(M));
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    const size_t es = src == src_t::f32 ? sizeof(float) : sizeof(uint16_t);
    std::vector<uint8_t> bytes(static_cast<size_t>(M * N) * es);
    for (int64_t i = 0; i < M * N; ++i) {
        const float m = static_cast<float>(i / N);
        const float v = (m + 1.0f) * unit(gen) + 0.125f * m;
        const uint16_t half = src == src_t::f16
                ? float16_t::f32_to_f16_val(v)
                : static_cast<uint16_t>(bfloat16_t::f32_to_bf16_val(v));
        std::memcpy(bytes.data() + static_cast<size_t>(i) * es,
                src == src_t::f32 ? static_cast<const void *>(&v) : &half, es);
    }
    return bytes;
}

// Every row, scale and zero point of a call has the bits of the same row
// quantized on its own; returns the rows that do not.
std::string rows_off(const kernel_t &k, int64_t M) {
    constexpr int64_t N = 1000;
    const std::vector<uint8_t> src = make_source(k.src, M, N);
    const size_t src_row = src.size() / static_cast<size_t>(M);
    std::vector<uint8_t> dst(static_cast<size_t>(M * N), 0x5a);
    std::vector<float> scales(static_cast<size_t>(M), -1.0f);
    std::vector<int32_t> zps(static_cast<size_t>(M), -1);
    k.run(src.data(), dst.data(), scales.data(), zps.data(), M, N);
    std::string off;
    std::vector<uint8_t> one(static_cast<size_t>(N));
    for (int64_t m = 0; m < M; ++m) {
        float scale = -1.0f;
        int32_t zp = -1;
        k.run(src.data() + static_cast<size_t>(m) * src_row, one.data(), &scale,
                &zp, 1, N);
        if (std::memcmp(one.data(), dst.data() + m * N, one.size()) != 0
                || std::memcmp(&scale, &scales[m], sizeof(float)) != 0
                || zp != zps[m])
            off += " " + std::to_string(m);
    }
    return off;
}

int team_of(int threads) {
    int team = 0;
#pragma omp parallel num_threads(threads)
    {
        if (omp_get_thread_num() == 0) team = omp_get_num_threads();
    }
    return team;
}

// The number of calls of fewer rows than threads in which a row differs from
// its single-row call; each one is printed.
int calls_off() {
    const int prev = omp_get_max_threads();
    int off = 0;
    for (const int threads : {16, 24}) {
        omp_set_num_threads(threads);
        const int team = team_of(threads);
        for (const kernel_t &k : kernels()) {
            for (const int64_t M : {2, 3, 4, 5, 8, 9, 15, 17, 23}) {
                if (M >= threads) continue;
                const std::string rows = rows_off(k, M);
                if (rows.empty()) continue;
                std::fprintf(stderr,
                        "%s, M %d at %d threads on a team of %d: rows%s "
                        "differ\n",
                        k.name, static_cast<int>(M), threads, team,
                        rows.c_str());
                ++off;
            }
        }
    }
    omp_set_num_threads(prev);
    return off;
}

class env_pin_t {
public:
    env_pin_t(const char *name, const char *value) : name_(name) {
        const char *old = std::getenv(name);
        had_ = old != nullptr;
        if (had_) old_ = old;
        setenv(name, value, 1);
    }
    ~env_pin_t() {
        if (had_)
            setenv(name_.c_str(), old_.c_str(), 1);
        else
            unsetenv(name_.c_str());
    }
    env_pin_t(const env_pin_t &) = delete;
    env_pin_t &operator=(const env_pin_t &) = delete;

private:
    std::string name_;
    std::string old_;
    bool had_ = false;
};

// A thread limit takes effect only when the runtime starts, so the calls
// under one run in a re-executed child process.
TEST(DynamicPerTokenQuant, SmallerTeamQuantizesEveryRow) {
    const auto &platform = zendnnl::common::zendnnl_platform_info();
    if (!platform.get_avx512f_status() || !platform.get_avx512_bw_vl_status())
        GTEST_SKIP() << "needs AVX-512";
#if GTEST_HAS_DEATH_TEST
    testing::FLAGS_gtest_death_test_style = "threadsafe";
    for (const char *limit : {"1", "8", "9"}) {
        const env_pin_t pin("OMP_THREAD_LIMIT", limit);
        EXPECT_EXIT(std::exit(calls_off() == 0 ? 0 : 1),
                ::testing::ExitedWithCode(0), "")
                << "OMP_THREAD_LIMIT=" << limit;
    }
#endif
    EXPECT_EQ(calls_off(), 0);
}

} // namespace
