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
 *******************************************************************************/

/// Dynamic-INT8 flash SDPA matmuls on the custom kernel against an exact
/// integer reference and AOCL-DLP, the pack-time quantizers and prepacked
/// matmuls against the reorder op and those matmuls, and INT8 flash SDPA
/// against the FP reference.

#include "common/zendnnl_global.hpp"
#include "lowoha_operators/sdpa/flash_sdpa/lowoha_sdpa_flash_cpu_common.hpp"
#include "lowoha_operators/sdpa/flash_sdpa/lowoha_sdpa_int8_utils.hpp"
#include "lowoha_operators/sdpa/lowoha_sdpa.hpp"
#include "lowoha_operators/sdpa/sdpa_gemm_ck/lowoha_sdpa_ck.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <ostream>
#include <random>
#include <vector>

namespace {

using zendnnl::common::bfloat16_t;
using zendnnl::common::data_type_t;
using zendnnl::common::status_t;
namespace sd = zendnnl::lowoha::sdpa;
namespace ck = zendnnl::lowoha::sdpa::ck;

/// The ISA `ck::int8_mode()` requires.
bool has_ck_isa() {
    const auto &pi = zendnnl::common::zendnnl_platform_info();
    return pi.get_avx512_vnni_status() && pi.get_avx512_bw_vl_status();
}

/// Sets the INT8 custom-kernel mode (0 off, 1 GEMM) and counts the CK calls;
/// restores the environment's mode on exit.
struct ck_guard {
    explicit ck_guard(int value) {
        ck::test_api::set_int8_mode(value);
        ck::test_api::count_calls(true);
    }
    ~ck_guard() {
        ck::test_api::count_calls(false);
        ck::test_api::set_int8_mode(-1);
    }
    uint64_t calls() const { return ck::test_api::int8_gemm_calls(); }
};

struct gemm_case {
    int64_t m, n, k;
};

void PrintTo(const gemm_case &g, std::ostream *os) {
    *os << "M" << g.m << " N" << g.n << " K" << g.k;
}

template <typename T>
std::vector<T> random_int(size_t n, int lo, int hi, std::mt19937 &rng) {
    std::uniform_int_distribution<int> ud(lo, hi);
    std::vector<T> v(n);
    for (auto &x : v)
        x = static_cast<T>(ud(rng));
    return v;
}

std::vector<float> random_scales(size_t n, std::mt19937 &rng) {
    std::uniform_real_distribution<float> ud(0.001f, 0.05f);
    std::vector<float> v(n);
    for (auto &x : v)
        x = ud(rng);
    return v;
}

class SdpaCkInt8Gemm : public ::testing::TestWithParam<gemm_case> {
protected:
    void SetUp() override {
        if (!has_ck_isa()) GTEST_SKIP() << "needs AVX512-VNNI/BW/VL";
    }
};

// The int32 sums are exact; only the scaling may round differently.
float tolerance(double ref) {
    return float(1e-5 * std::fabs(ref) + 1e-6);
}

TEST_P(SdpaCkInt8Gemm, QkMatchesReferenceAndAocl) {
    const gemm_case g = GetParam();
    std::mt19937 rng(20261018);
    const auto q = random_int<int8_t>(g.m * g.k, -127, 127, rng);
    const auto k = random_int<int8_t>(g.n * g.k, -127, 127, rng);
    const auto qs = random_scales(g.m, rng);
    const auto ks = random_scales(g.n, rng);
    std::vector<float> aocl(g.m * g.n, 7.f), got(g.m * g.n, 7.f);
    {
        ck_guard guard(0);
        ASSERT_EQ(sd::sdpa_qk_int8_matmul(q.data(), k.data(), aocl.data(),
                          int(g.m), int(g.n), int(g.k), qs.data(), ks.data()),
                status_t::success);
        EXPECT_EQ(guard.calls(), 0u);
    }
    {
        ck_guard guard(1);
        ASSERT_EQ(sd::sdpa_qk_int8_matmul(q.data(), k.data(), got.data(),
                          int(g.m), int(g.n), int(g.k), qs.data(), ks.data()),
                status_t::success);
        EXPECT_EQ(guard.calls(), 1u);
    }
    for (int64_t i = 0; i < g.m; ++i)
        for (int64_t j = 0; j < g.n; ++j) {
            int64_t sum = 0;
            for (int64_t x = 0; x < g.k; ++x)
                sum += int64_t(q[i * g.k + x]) * k[j * g.k + x];
            const double ref = double(sum) * qs[i] * ks[j];
            const size_t at = size_t(i * g.n + j);
            EXPECT_NEAR(got[at], ref, tolerance(ref))
                    << "row " << i << " col " << j;
            EXPECT_NEAR(got[at], aocl[at], tolerance(ref))
                    << "row " << i << " col " << j;
        }
}

TEST_P(SdpaCkInt8Gemm, PvMatchesReferenceAndAocl) {
    const gemm_case g = GetParam();
    std::mt19937 rng(20261019);
    const auto p = random_int<uint8_t>(g.m * g.k, 0, 255, rng);
    const auto v = random_int<int8_t>(g.k * g.n, -127, 127, rng);
    const auto vs = random_scales(g.n, rng);
    const float ps = 1.f / 255.f;
    std::vector<float> aocl(g.m * g.n, 7.f), got(g.m * g.n, 7.f);
    {
        ck_guard guard(0);
        ASSERT_EQ(sd::sdpa_pv_int8_matmul(p.data(), v.data(), aocl.data(),
                          int(g.m), int(g.n), int(g.k), &ps, vs.data()),
                status_t::success);
    }
    {
        ck_guard guard(1);
        ASSERT_EQ(sd::sdpa_pv_int8_matmul(p.data(), v.data(), got.data(),
                          int(g.m), int(g.n), int(g.k), &ps, vs.data()),
                status_t::success);
        EXPECT_EQ(guard.calls(), 1u);
    }
    for (int64_t i = 0; i < g.m; ++i)
        for (int64_t j = 0; j < g.n; ++j) {
            int64_t sum = 0;
            for (int64_t x = 0; x < g.k; ++x)
                sum += int64_t(p[i * g.k + x]) * v[x * g.n + j];
            const double ref = double(sum) * ps * vs[j];
            const size_t at = size_t(i * g.n + j);
            EXPECT_NEAR(got[at], ref, tolerance(ref))
                    << "row " << i << " col " << j;
            EXPECT_NEAR(got[at], aocl[at], tolerance(ref))
                    << "row " << i << " col " << j;
        }
}

INSTANTIATE_TEST_SUITE_P(Shapes, SdpaCkInt8Gemm,
        ::testing::Values(gemm_case {2, 1, 1}, gemm_case {3, 5, 2},
                gemm_case {7, 33, 5}, gemm_case {8, 32, 64},
                gemm_case {13, 50, 127}, gemm_case {9, 17, 3},
                gemm_case {32, 512, 64}, gemm_case {64, 476, 128},
                gemm_case {33, 512, 256}, gemm_case {256, 128, 512},
                gemm_case {64, 96, 509}));

// One-row P*V stays on AOCL-DLP, which leaves it correct; one-row Q*K^T
// (decode) runs on CK.
TEST(SdpaCkInt8GemmApi, RoutesOneRowPvToAocl) {
    if (!has_ck_isa()) GTEST_SKIP() << "needs AVX512-VNNI/BW/VL";
    std::vector<int8_t> a(64, 3), b(64 * 64, -2);
    std::vector<uint8_t> pa(64, 200);
    std::vector<float> s(64, 0.01f), out(64, 7.f);
    const float ps = 0.5f;
    EXPECT_FALSE(ck::int8::pv(
            pa.data(), b.data(), out.data(), 1, 64, 64, ps, s.data()));
    for (float x : out)
        EXPECT_EQ(x, 7.f);
    {
        ck_guard guard(1);
        ASSERT_EQ(sd::sdpa_pv_int8_matmul(pa.data(), b.data(), out.data(), 1,
                          64, 64, &ps, s.data()),
                status_t::success);
        EXPECT_EQ(guard.calls(), 0u);
        for (float x : out)
            EXPECT_NEAR(x, 200 * -2 * 64 * ps * 0.01f, 1e-4f);
    }
    {
        ck_guard guard(1);
        ASSERT_EQ(sd::sdpa_qk_int8_matmul(a.data(), b.data(), out.data(), 1, 64,
                          64, s.data(), s.data()),
                status_t::success);
        EXPECT_EQ(guard.calls(), 1u);
        for (float x : out)
            EXPECT_NEAR(x, 3 * -2 * 64 * 0.01f * 0.01f, 1e-6f);
    }
}

std::vector<bfloat16_t> random_bf16(size_t n, std::mt19937 &rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<bfloat16_t> v(n);
    for (auto &x : v)
        x = bfloat16_t(nd(rng));
    return v;
}

/// Overwrites `count` random elements of `x` with NaN and infinities.
void add_non_finite(std::vector<bfloat16_t> &x, int count, std::mt19937 &rng) {
    const float specials[] = {std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity()};
    std::uniform_int_distribution<size_t> at(0, x.size() - 1);
    for (int i = 0; i < count; ++i)
        x[at(rng)] = bfloat16_t(specials[i % 3]);
}

/// Index of the first element whose bits differ between `a` and `b`, or -1.
int64_t first_bit_mismatch(
        const std::vector<float> &a, const std::vector<float> &b) {
    for (size_t x = 0; x < a.size(); ++x)
        if (std::memcmp(&a[x], &b[x], sizeof(float)) != 0) return int64_t(x);
    return -1;
}

class SdpaCkInt8Packed : public ::testing::TestWithParam<gemm_case> {
protected:
    void SetUp() override {
        if (!has_ck_isa()) GTEST_SKIP() << "needs AVX512-VNNI/BW/VL";
    }
};

// The pack-time quantizers give the reorder op's codes and scales (its
// per-channel 64-column and row-chunk schedules alike), and the prepacked
// matmuls the per-GEMM ones' output, bit for bit. M query rows, N keys and a
// head dim of K, rows K + 3 elements apart.
TEST_P(SdpaCkInt8Packed, MatchesPerGemmPath) {
    const gemm_case g = GetParam();
    constexpr int64_t kNR = 32;
    const int64_t ld = g.k + 3;
    std::mt19937 rng(20261116);
    auto q = random_bf16(g.m * ld, rng);
    auto k = random_bf16(g.n * ld, rng);
    auto v = random_bf16(g.n * ld, rng);
    add_non_finite(q, 3, rng);
    add_non_finite(k, 3, rng);
    add_non_finite(v, 3, rng);

    std::vector<int8_t> q_s8(g.m * g.k), k_s8(g.n * g.k), v_s8(g.n * g.k),
            v_s8_rows(g.n * g.k);
    std::vector<float> q_ref(g.m), k_ref(g.n), v_ref(g.k), v_ref_rows(g.k);
    ASSERT_EQ(sd::sdpa_group_quantize_bf16_s8_per_token({q.data(), k.data()},
                      {int(g.m), int(g.n)}, {int(g.k), int(g.k)},
                      {{ld, 1}, {ld, 1}}, {q_s8.data(), k_s8.data()},
                      {q_ref.data(), k_ref.data()}, 1),
            status_t::success);
    // One thread takes 64-column blocks when K allows; 64 threads split rows.
    ASSERT_EQ(
            sd::sdpa_group_quantize_bf16_s8_per_channel({v.data()}, {int(g.n)},
                    {int(g.k)}, {{ld, 1}}, {v_s8.data()}, {v_ref.data()}, 1),
            status_t::success);
    ASSERT_EQ(sd::sdpa_group_quantize_bf16_s8_per_channel({v.data()},
                      {int(g.n)}, {int(g.k)}, {{ld, 1}}, {v_s8_rows.data()},
                      {v_ref_rows.data()}, 64),
            status_t::success);
    EXPECT_EQ(v_s8_rows, v_s8);
    EXPECT_EQ(first_bit_mismatch(v_ref_rows, v_ref), -1);

    std::vector<uint8_t> q_u8(g.m * g.k);
    std::vector<float> q_scales(g.m);
    for (int64_t r = 0; r < g.m; ++r)
        q_scales[r] = ck::int8::quantize_row(
                q.data() + r * ld, g.k, true, q_u8.data() + r * g.k);
    const int64_t nblk = (g.n + kNR - 1) / kNR;
    const int64_t kt_bytes = int64_t(ck::int8::kt_block_bytes(g.k));
    const int64_t v_col_bytes = int64_t(ck::int8::v_block_bytes(g.n));
    std::vector<int8_t> stage(kNR * g.k), kt(nblk * kt_bytes),
            vp((g.k + kNR - 1) / kNR * v_col_bytes);
    std::vector<int32_t> comp(nblk * kNR);
    std::vector<float> k_scales(nblk * kNR), absmax(nblk * g.k, 0.f),
            v_scales(g.k);
    for (int64_t b = 0; b < nblk; ++b) {
        const int64_t k0 = b * kNR, nk = std::min(kNR, g.n - k0);
        ck::int8::quant_pack_kt(g.k, nk, k.data() + k0 * ld, ld, stage.data(),
                kt.data() + b * kt_bytes, comp.data() + k0,
                k_scales.data() + k0);
        ck::int8::column_absmax(
                v.data() + k0 * ld, ld, nk, g.k, absmax.data() + b * g.k);
    }
    for (int64_t b = 1; b < nblk; ++b)
        for (int64_t c = 0; c < g.k; ++c)
            absmax[c] = std::max(absmax[c], absmax[b * g.k + c]);
    ck::int8::channel_scales(absmax.data(), g.k, v_scales.data());
    for (int64_t b = 0; b < nblk; ++b) {
        const int64_t k0 = b * kNR, nk = std::min(kNR, g.n - k0);
        ck::int8::quant_pack_v(nk, g.k, v.data() + k0 * ld, ld, v_scales.data(),
                stage.data(), vp.data() + k0 * kNR, v_col_bytes);
    }

    EXPECT_EQ(first_bit_mismatch(q_scales, q_ref), -1);
    k_scales.resize(size_t(g.n));
    EXPECT_EQ(first_bit_mismatch(k_scales, k_ref), -1);
    EXPECT_EQ(first_bit_mismatch(v_scales, v_ref), -1);
    for (int64_t x = 0; x < g.m * g.k; ++x)
        ASSERT_EQ(q_u8[x] ^ 0x80, uint8_t(q_s8[x])) << "Q code " << x;

    // Codes of K and V through the matmuls; P*V also accumulating.
    const auto p = random_int<uint8_t>(g.m * g.n, 0, 255, rng);
    const float ps = 1.f / 255.f;
    std::vector<float> qk_ref(g.m * g.n), qk(g.m * g.n), pv_ref(g.m * g.k),
            pv(g.m * g.k);
    std::vector<float> acc = random_scales(g.m * g.k, rng), acc_ref = acc;
    {
        ck_guard guard(1);
        ASSERT_EQ(sd::sdpa_qk_int8_matmul(q_s8.data(), k_s8.data(),
                          qk_ref.data(), int(g.m), int(g.n), int(g.k),
                          q_ref.data(), k_ref.data()),
                status_t::success);
        ASSERT_EQ(sd::sdpa_pv_int8_matmul(p.data(), v_s8.data(), pv_ref.data(),
                          int(g.m), int(g.k), int(g.n), &ps, v_ref.data()),
                status_t::success);
        EXPECT_EQ(guard.calls(), 2u);
    }
    ck::int8::qk_packed(g.m, g.n, g.k, q_u8.data(), g.k, kt.data(), kt_bytes,
            comp.data(), q_scales.data(), k_scales.data(), qk.data(), g.n);
    ck::int8::pv_packed(g.m, g.k, g.n, p.data(), g.n, vp.data(), v_col_bytes,
            ps, v_scales.data(), pv.data(), g.k, false);
    ck::int8::pv_packed(g.m, g.k, g.n, p.data(), g.n, vp.data(), v_col_bytes,
            ps, v_scales.data(), acc.data(), g.k, true);
    for (size_t x = 0; x < acc_ref.size(); ++x)
        acc_ref[x] += pv_ref[x];
    EXPECT_EQ(first_bit_mismatch(qk, qk_ref), -1);
    EXPECT_EQ(first_bit_mismatch(pv, pv_ref), -1);
    EXPECT_EQ(first_bit_mismatch(acc, acc_ref), -1);
}

// Two rows or more: the per-GEMM path sends a one-row P*V to AOCL-DLP.
INSTANTIATE_TEST_SUITE_P(Shapes, SdpaCkInt8Packed,
        ::testing::Values(gemm_case {2, 1, 16}, gemm_case {3, 5, 2},
                gemm_case {7, 33, 5}, gemm_case {8, 32, 64},
                gemm_case {13, 50, 127}, gemm_case {2, 77, 18},
                gemm_case {5, 37, 36}, gemm_case {32, 512, 64},
                gemm_case {64, 476, 128}, gemm_case {33, 600, 72},
                gemm_case {64, 300, 256}));

struct flash_case {
    int64_t batch, heads, kv_heads, seq, kv_seq, head_dim;
    bool causal;
    int64_t window; ///< 0 = off
    bool qk_quant = true, pv_quant = true;
    bool fused = false; ///< Q, K and V interleaved per token in one QKV buffer
    bool non_finite = false; ///< NaN and infinities in Q, K and V
    bool mask = false; ///< additive f32 [seq, kv_seq] mask
};

void PrintTo(const flash_case &c, std::ostream *os) {
    *os << "B" << c.batch << " H" << c.heads << " KVH" << c.kv_heads << " S"
        << c.seq << " KV" << c.kv_seq << " D" << c.head_dim
        << (c.causal ? " causal" : "") << " W" << c.window
        << (c.qk_quant ? " int8-qk" : "") << (c.pv_quant ? " int8-pv" : "")
        << (c.fused ? " fused-qkv" : "") << (c.non_finite ? " non-finite" : "")
        << (c.mask ? " mask" : "");
}

size_t flash_case_elems(const flash_case &c) {
    if (c.fused)
        return c.batch * c.seq * (c.heads + 2 * c.kv_heads) * c.head_dim;
    return (c.batch * c.heads * c.seq + 2 * c.batch * c.kv_heads * c.kv_seq)
            * c.head_dim;
}

/// Additive [seq, kv_seq] mask: penalties in [-2, 0], every 97th key at -inf,
/// and every 50th row (from row 7) at -inf throughout, so those rows have no
/// visible key. Every 50th row from row 32 is -inf over the first 512 keys,
/// the first KV tile, so with more keys it starts on an empty tile and is live
/// in a later one.
std::vector<float> flash_case_mask(const flash_case &c, std::mt19937 &rng) {
    std::uniform_real_distribution<float> ud(-2.f, 0.f);
    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::vector<float> m(static_cast<size_t>(c.seq * c.kv_seq));
    for (int64_t i = 0; i < c.seq; ++i)
        for (int64_t j = 0; j < c.kv_seq; ++j) {
            const bool masked
                    = i % 50 == 7 || j % 97 == 5 || (i % 50 == 32 && j < 512);
            m[i * c.kv_seq + j] = masked ? neg_inf : ud(rng);
        }
    return m;
}

/// `kernel` on Q/K/V from `buf` as laid out by the case, with `mask` when it
/// is not empty; the case's INT8 modes apply on the flash kernel.
std::vector<bfloat16_t> run_flash_case(const flash_case &c,
        const std::vector<bfloat16_t> &buf, const std::vector<float> &mask,
        sd::sdpa_kernel_t kernel) {
    const int64_t D = c.head_dim;
    sd::sdpa_params p;
    p.batch = c.batch;
    p.num_heads = c.heads;
    p.kv_num_heads = c.kv_heads;
    p.seq_len = c.seq;
    p.kv_seq_len = c.kv_seq;
    p.head_dim = D;
    const bfloat16_t *q = buf.data(), *k = nullptr, *v = nullptr;
    if (c.fused) {
        const int64_t T = (c.heads + 2 * c.kv_heads) * D;
        k = q + c.heads * D;
        v = k + c.kv_heads * D;
        p.q_stride_b = p.k_stride_b = p.v_stride_b = c.seq * T;
        p.q_stride_s = p.k_stride_s = p.v_stride_s = T;
        p.q_stride_h = p.k_stride_h = p.v_stride_h = D;
        p.o_stride_b = c.seq * c.heads * D;
        p.o_stride_s = c.heads * D;
        p.o_stride_h = D;
    } else {
        k = q + c.batch * c.heads * c.seq * D;
        v = k + c.batch * c.kv_heads * c.kv_seq * D;
        p.q_stride_b = p.o_stride_b = c.heads * c.seq * D;
        p.q_stride_h = p.o_stride_h = c.seq * D;
        p.q_stride_s = p.o_stride_s = D;
        p.k_stride_b = p.v_stride_b = c.kv_heads * c.kv_seq * D;
        p.k_stride_h = p.v_stride_h = c.kv_seq * D;
        p.k_stride_s = p.v_stride_s = D;
    }
    p.q_stride_d = p.k_stride_d = p.v_stride_d = p.o_stride_d = 1;
    p.qkv_dt = data_type_t::bf16;
    p.out_dt = data_type_t::bf16;
    p.scale = 1.0 / std::sqrt(static_cast<double>(D));
    p.is_causal = c.causal;
    p.sliding_window = c.window > 0;
    p.sliding_window_size = c.window;
    const bool flash = kernel == sd::sdpa_kernel_t::flash;
    p.is_qk_quant = flash && c.qk_quant;
    p.is_pv_quant = flash && c.pv_quant;
    p.kernel = kernel;
    if (!mask.empty()) {
        p.mask_ndims = 2;
        p.mask_sizes[0] = c.seq;
        p.mask_sizes[1] = c.kv_seq;
        p.mask_strides[0] = c.kv_seq;
        p.mask_strides[1] = 1;
        p.mask_dt = data_type_t::f32;
    }
    std::vector<bfloat16_t> out(c.batch * c.heads * c.seq * D, bfloat16_t(0.f));
    EXPECT_EQ(sd::sdpa_direct(q, k, v, mask.empty() ? nullptr : mask.data(),
                      out.data(), p),
            status_t::success);
    return out;
}

class SdpaCkInt8Flash : public ::testing::TestWithParam<flash_case> {
protected:
    void SetUp() override {
        if (!has_ck_isa()) GTEST_SKIP() << "needs AVX512-VNNI/BW/VL";
    }
};

// Within the fixed band of the dense INT8 tests in test_sdpa.cpp. NaN and
// infinities quantize to 0, so the reference reads zeros there.
TEST_P(SdpaCkInt8Flash, MatchesReference) {
    const flash_case c = GetParam();
    std::mt19937 rng(20261103);
    std::vector<bfloat16_t> buf = random_bf16(flash_case_elems(c), rng);
    if (c.non_finite) add_non_finite(buf, 24, rng);
    std::vector<bfloat16_t> ref_buf = buf;
    for (auto &x : ref_buf)
        if (!std::isfinite(static_cast<float>(x))) x = bfloat16_t(0.f);
    const std::vector<float> mask
            = c.mask ? flash_case_mask(c, rng) : std::vector<float>();
    std::vector<bfloat16_t> got;
    {
        ck_guard guard(1);
        got = run_flash_case(c, buf, mask, sd::sdpa_kernel_t::flash);
        EXPECT_GT(guard.calls(), 0u);
    }
    const auto ref
            = run_flash_case(c, ref_buf, mask, sd::sdpa_kernel_t::reference);
    constexpr float atol = 8e-2f, rtol = 5e-2f;
    size_t bad = 0, first = 0;
    for (size_t x = 0; x < ref.size(); ++x) {
        const float actual = static_cast<float>(got[x]);
        const float expected = static_cast<float>(ref[x]);
        if (!(std::fabs(actual - expected) <= atol + rtol * std::fabs(expected))
                && bad++ == 0)
            first = x;
    }
    EXPECT_EQ(bad, 0u) << "first at " << first << ": flash "
                       << static_cast<float>(got[first]) << ", reference "
                       << static_cast<float>(ref[first]);
}

INSTANTIATE_TEST_SUITE_P(Shapes, SdpaCkInt8Flash,
        ::testing::Values(
                // Both matmuls INT8: encoder, causal GQA over two KV tiles
                // with and without a window, cross-attention with odd
                // lengths, more than four batches (one 300-row Q tile), and
                // decode.
                flash_case {1, 4, 4, 600, 600, 64, false, 0},
                flash_case {2, 8, 2, 700, 700, 128, true, 0},
                flash_case {2, 8, 2, 700, 700, 128, true, 129},
                flash_case {3, 6, 3, 201, 701, 96, false, 0},
                flash_case {6, 4, 2, 300, 300, 64, false, 0},
                flash_case {2, 8, 2, 1, 1000, 128, false, 0},
                // EmbeddingGemma: 3 query heads on 1 K/V head, D 256, one QKV
                // buffer, window (257) and full layers.
                flash_case {
                        1, 3, 1, 1024, 1024, 256, false, 257, true, true, true},
                flash_case {
                        2, 3, 1, 1024, 1024, 256, false, 0, true, true, true},
                // Head sizes off the 16-lane vector (72), the 32-channel
                // block (36) and the 4-byte quad (18); window GEMMs that
                // start inside a packed block.
                flash_case {
                        1, 4, 4, 333, 333, 72, false, 100, true, true, true},
                flash_case {1, 2, 1, 37, 37, 36, false, 0},
                flash_case {1, 2, 2, 50, 77, 18, false, 0},
                // NaN and infinities in Q, K and V.
                flash_case {1, 3, 1, 600, 600, 256, false, 128, true, true,
                        true, true},
                flash_case {
                        1, 2, 2, 50, 77, 18, false, 0, true, true, false, true},
                // An additive mask with -inf keys and rows, on the window and
                // on causal GQA; with 700 keys, rows 532, 582, 632 and 682
                // find their first KV tile empty and the second live.
                flash_case {1, 4, 4, 333, 333, 72, false, 100, true, true, true,
                        false, true},
                flash_case {2, 8, 2, 700, 700, 128, true, 0, true, true, false,
                        false, true},
                // INT8 Q*K^T only (BF16 P*V) and INT8 P*V only (BF16 Q*K^T):
                // causal GQA cross-attention, masked window GEMMs that start
                // inside a packed block, masked causal GQA with empty first
                // KV tiles, and decode.
                flash_case {1, 4, 2, 300, 600, 64, true, 0, true, false},
                flash_case {1, 4, 2, 300, 600, 64, true, 0, false, true},
                flash_case {1, 4, 4, 333, 333, 72, false, 100, true, false,
                        true, false, true},
                flash_case {1, 4, 4, 333, 333, 72, false, 100, false, true,
                        true, false, true},
                flash_case {2, 8, 2, 700, 700, 128, true, 0, true, false, false,
                        false, true},
                flash_case {2, 8, 2, 700, 700, 128, true, 0, false, true, false,
                        false, true},
                flash_case {2, 8, 2, 1, 1000, 128, false, 0, true, false},
                flash_case {2, 8, 2, 1, 1000, 128, false, 0, false, true}));

// A dense call that claims 2^59 batches over one-element buffers passes the
// validator, which checks strides, not buffer sizes; each INT8 mode must reject
// the overflowing scratch sizes before it packs or writes anything.
TEST(SdpaCkInt8FlashApi, RejectsOverflowingScratchSizes) {
    if (!has_ck_isa()) GTEST_SKIP() << "needs AVX512-VNNI/BW/VL";
    std::vector<bfloat16_t> q(1, bfloat16_t(1.f)), k = q, v = q,
                                                   out(1, bfloat16_t(0.f));
    const std::pair<bool, bool> modes[]
            = {{true, true}, {true, false}, {false, true}};
    for (const auto &mode : modes) {
        sd::sdpa_params p;
        p.batch = int64_t(1) << 59;
        p.num_heads = p.kv_num_heads = 1;
        p.seq_len = p.kv_seq_len = 1;
        p.head_dim = 1;
        p.q_stride_b = p.q_stride_h = 0;
        p.k_stride_b = p.k_stride_h = 0;
        p.v_stride_b = p.v_stride_h = 0;
        p.o_stride_h = 0;
        p.o_stride_b = 1;
        p.q_stride_s = p.k_stride_s = p.v_stride_s = p.o_stride_s = 1;
        p.q_stride_d = p.k_stride_d = p.v_stride_d = p.o_stride_d = 1;
        p.qkv_dt = data_type_t::bf16;
        p.out_dt = data_type_t::bf16;
        p.scale = 1.0;
        p.is_qk_quant = mode.first;
        p.is_pv_quant = mode.second;
        p.kernel = sd::sdpa_kernel_t::flash;
        EXPECT_EQ(sd::sdpa_direct(
                          q.data(), k.data(), v.data(), nullptr, out.data(), p),
                status_t::failure)
                << "is_qk_quant " << mode.first << ", is_pv_quant "
                << mode.second;
    }
}

} // namespace
