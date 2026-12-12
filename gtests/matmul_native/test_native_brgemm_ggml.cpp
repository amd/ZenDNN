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

// The GGML formats on the native BRGEMM.  Q4_0 and Q4_K, each in plain blocks
// and in superblocks of 8 rows, run through matmul_direct on the blocked
// native BRGEMM from their packs, and Q8_0 from the weight its unpack makes,
// marked as the unpack marks it; each result is compared with a reference
// that dequantizes the GGML blocks as GGML defines them (Q4_0 d * (q - 8),
// Q8_0 d * q, Q4_K d * sc * q - dmin * m).  Then the marks the unpack leaves,
// the GGML format of the planner's problem and its family, and the plans of
// each GGML format's family against those of its storage format's.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "common/bfloat16.hpp"
#include "gtest_native_refusal.hpp"
#include "gtest_utils.hpp"
#include "lowoha_operators/matmul/ggml_weight_unpack.hpp"
#include "lowoha_operators/matmul/lowoha_matmul.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_call.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_family_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_pack.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/ggml/native_ggml_formats.hpp"
#include "matmul_native/families/native_int8_fields.hpp"
#include "matmul_native/native_brgemm_test_utils.hpp"

namespace {

namespace mm = zendnnl::lowoha::matmul;
namespace nat = zendnnl::lowoha::matmul::native;
namespace nt = native_brgemm_test;
using zendnnl::common::matmul_algo_t;
using zendnnl::error_handling::status_t;
using zendnnl::memory::data_type_t;

bool native_isa() {
    const nat::UarchParams &u = nat::detect_uarch();
    return u.avx512f && u.avx512bf16 && u.avx512vnni;
}

constexpr int kM[] = {1, 5, 33};
constexpr int kN = 96;
constexpr int kK = 512;
constexpr int kGroups = kK / 32;

/// GGML block scales exact in fp16, bf16 and f32: their fp16 bits and value.
constexpr uint16_t kScaleBits[] = {0x3400, 0x3600, 0x3800, 0x3a00};
constexpr float kScaleValues[] = {0.25f, 0.375f, 0.5f, 0.75f};

/// The s8 source of M rows and its {M, K / 32} bf16 scales of 0.5.
struct source_t {
    std::vector<int8_t> a;
    std::vector<uint16_t> scale;
    explicit source_t(int M)
        : a(static_cast<size_t>(M) * kK)
        , scale(static_cast<size_t>(M) * kGroups) {
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < kK; ++k)
                a[static_cast<size_t>(m) * kK + k]
                        = static_cast<int8_t>((m * 5 + k * 3) % 17 - 8);
        std::fill(scale.begin(), scale.end(),
                static_cast<uint16_t>(
                        zendnnl::common::bfloat16_t::f32_to_bf16_val(0.5f)));
    }
};

/// The reference of a source of M rows times the dequantized weight w
/// ([N, K]): sum over K of (0.5 a) * w, in double.
std::vector<double> reference(
        const source_t &s, int M, const std::vector<double> &w) {
    std::vector<double> out(static_cast<size_t>(M) * kN, 0.0);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < kN; ++n) {
            double acc = 0.0;
            for (int k = 0; k < kK; ++k)
                acc += 0.5 * s.a[static_cast<size_t>(m) * kK + k]
                        * w[static_cast<size_t>(n) * kK + k];
            out[static_cast<size_t>(m) * kN + n] = acc;
        }
    return out;
}

void expect_near(const std::vector<float> &got, const std::vector<double> &want,
        const char *what) {
    ASSERT_EQ(got.size(), want.size());
    for (size_t i = 0; i < got.size(); ++i)
        ASSERT_NEAR(got[i], want[i], 1e-3 * std::max(1.0, std::fabs(want[i])))
                << what << " element " << i;
}

/// The params of a call with the s8 source s of M rows into an f32 dst on
/// the blocked native BRGEMM, over a weight of type wei.
mm::matmul_params call_params(const source_t &s, int M, data_type_t wei) {
    mm::matmul_params p;
    p.dtypes.src = data_type_t::s8;
    p.dtypes.wei = wei;
    p.dtypes.dst = data_type_t::f32;
    p.dtypes.compute = data_type_t::s8;
    p.quant_params.src_scale.buff = s.scale.data();
    p.quant_params.src_scale.dt = data_type_t::bf16;
    p.quant_params.src_scale.dims
            = {static_cast<int64_t>(M), static_cast<int64_t>(kGroups)};
    p.lowoha_algo = matmul_algo_t::native_brgemm_blocked;
    p.num_threads = 4;
    return p;
}

status_t run(const source_t &s, int M, const void *weight,
        const mm::matmul_params &p, std::vector<float> &dst) {
    dst.assign(static_cast<size_t>(M) * kN, 123.0f);
    mm::matmul_batch_params_t batch;
    return run_matmul_direct('r', false, true, M, kN, kK, 1.0f, s.a.data(), kK,
            weight, kK, nullptr, 0.0f, dst.data(), kN, true, batch, p);
}

/// A Q4_0 or Q8_0 weight: codes q (in [-8, 7] or [-127, 127]) and the f32
/// scales {K / 32, N} (element g * N + n) the GGML blocks carry as fp16.
struct grouped_t {
    std::vector<int8_t> q;
    std::vector<float> scale;
    grouped_t(int lo, int hi)
        : q(static_cast<size_t>(kN) * kK)
        , scale(static_cast<size_t>(kGroups) * kN) {
        for (int n = 0; n < kN; ++n)
            for (int k = 0; k < kK; ++k)
                q[static_cast<size_t>(n) * kK + k] = static_cast<int8_t>(
                        lo + (n * 7 + k * 5 + n * k) % (hi - lo + 1));
        for (size_t i = 0; i < scale.size(); ++i)
            scale[i] = kScaleValues[i % std::size(kScaleValues)];
    }
    std::vector<double> dequantized() const {
        std::vector<double> w(q.size());
        for (int n = 0; n < kN; ++n)
            for (int k = 0; k < kK; ++k)
                w[static_cast<size_t>(n) * kK + k]
                        = static_cast<double>(
                                  scale[static_cast<size_t>(k / 32) * kN + n])
                        * q[static_cast<size_t>(n) * kK + k];
        return w;
    }
};

/// GGML block_q4_K and its superblock of 8 rows, block_q4_Kx8.
struct block_q4_k_t {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct block_q4_kx8_t {
    uint16_t d[8];
    uint16_t dmin[8];
    uint8_t scales[96];
    uint8_t qs[1024];
};
static_assert(sizeof(block_q4_k_t) == 144 && sizeof(block_q4_kx8_t) == 1152,
        "GGML Q4_K block sizes");

/// The 6-bit packing of 8 (scale, min) pairs into 12 bytes, as GGML packs a
/// Q4_K block's groups (and a superblock the rows of one group).
void pack_scales(const int sc[8], const int mn[8], uint8_t out[12]) {
    for (int j = 0; j < 4; ++j) {
        out[j] = static_cast<uint8_t>((sc[j] & 63) | ((sc[j + 4] >> 4) << 6));
        out[j + 4]
                = static_cast<uint8_t>((mn[j] & 63) | ((mn[j + 4] >> 4) << 6));
        out[j + 8] = static_cast<uint8_t>(
                (sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4));
    }
}

/// A Q4_K weight: codes in [0, 15], 6-bit group scales and mins, and the
/// fp16 d and dmin of each block; its plain blocks and its superblocks.
struct q4_k_t {
    std::vector<int> q;
    std::vector<int> sc, mn; // [N][K / 32]
    std::vector<int> d, dmin; // index into kScaleBits, [N][K / 256]
    q4_k_t()
        : q(static_cast<size_t>(kN) * kK)
        , sc(static_cast<size_t>(kN) * kGroups)
        , mn(static_cast<size_t>(kN) * kGroups)
        , d(static_cast<size_t>(kN) * (kK / 256))
        , dmin(static_cast<size_t>(kN) * (kK / 256)) {
        for (int n = 0; n < kN; ++n) {
            for (int k = 0; k < kK; ++k)
                q[static_cast<size_t>(n) * kK + k]
                        = (n * 3 + k * 7 + k / 5) & 15;
            for (int g = 0; g < kGroups; ++g) {
                sc[static_cast<size_t>(n) * kGroups + g]
                        = (n * 5 + g * 11) % 64;
                mn[static_cast<size_t>(n) * kGroups + g]
                        = (n * 13 + g * 3) % 64;
            }
            for (int b = 0; b < kK / 256; ++b) {
                d[static_cast<size_t>(n) * (kK / 256) + b] = (n + b) % 4;
                dmin[static_cast<size_t>(n) * (kK / 256) + b]
                        = (n + 2 * b + 1) % 4;
            }
        }
    }
    block_q4_k_t block(int n, int b) const {
        block_q4_k_t blk {};
        blk.d = kScaleBits[d[static_cast<size_t>(n) * (kK / 256) + b]];
        blk.dmin = kScaleBits[dmin[static_cast<size_t>(n) * (kK / 256) + b]];
        int s8[8], m8[8];
        for (int j = 0; j < 8; ++j) {
            s8[j] = sc[static_cast<size_t>(n) * kGroups + b * 8 + j];
            m8[j] = mn[static_cast<size_t>(n) * kGroups + b * 8 + j];
        }
        pack_scales(s8, m8, blk.scales);
        for (int c = 0; c < 4; ++c)
            for (int l = 0; l < 32; ++l) {
                const size_t at
                        = static_cast<size_t>(n) * kK + b * 256 + 64 * c;
                blk.qs[32 * c + l] = static_cast<uint8_t>(
                        q[at + l] | (q[at + 32 + l] << 4));
            }
        return blk;
    }
    std::vector<block_q4_k_t> plain() const {
        std::vector<block_q4_k_t> out;
        for (int n = 0; n < kN; ++n)
            for (int b = 0; b < kK / 256; ++b)
                out.push_back(block(n, b));
        return out;
    }
    /// Rows r8 * 8 .. r8 * 8 + 7 of block b in one superblock: d and dmin
    /// per row, the 12 bytes of group j of every row at scales[j * 12], and
    /// the rows' qs interleaved 8 bytes at a time.
    std::vector<block_q4_kx8_t> superblocks() const {
        std::vector<block_q4_kx8_t> out;
        for (int r8 = 0; r8 < kN / 8; ++r8)
            for (int b = 0; b < kK / 256; ++b) {
                block_q4_kx8_t x {};
                block_q4_k_t rows[8];
                for (int ri = 0; ri < 8; ++ri) {
                    rows[ri] = block(r8 * 8 + ri, b);
                    x.d[ri] = rows[ri].d;
                    x.dmin[ri] = rows[ri].dmin;
                    for (int p = 0; p < 128; ++p)
                        x.qs[(p / 8) * 64 + ri * 8 + p % 8] = rows[ri].qs[p];
                }
                for (int j = 0; j < 8; ++j) {
                    int s8[8], m8[8];
                    for (int ri = 0; ri < 8; ++ri) {
                        const size_t at
                                = static_cast<size_t>(r8 * 8 + ri) * kGroups
                                + b * 8 + j;
                        s8[ri] = sc[at];
                        m8[ri] = mn[at];
                    }
                    pack_scales(s8, m8, &x.scales[j * 12]);
                }
                out.push_back(x);
            }
        return out;
    }
    std::vector<double> dequantized() const {
        std::vector<double> w(q.size());
        for (int n = 0; n < kN; ++n)
            for (int k = 0; k < kK; ++k) {
                const int g = k / 32, b = k / 256;
                const size_t row_g = static_cast<size_t>(n) * kGroups + g;
                const size_t row_b = static_cast<size_t>(n) * (kK / 256) + b;
                const double dd = kScaleValues[d[row_b]];
                const double dm = kScaleValues[dmin[row_b]];
                w[static_cast<size_t>(n) * kK + k]
                        = dd * sc[row_g] * q[static_cast<size_t>(n) * kK + k]
                        - dm * mn[row_g];
            }
        return w;
    }
};

TEST(NativeBrgemmGgml, Q4_0MatchesTheDequantizedBlocks) {
    if (!native_isa()) GTEST_SKIP() << "needs the native BRGEMM's INT8 kernels";
    const grouped_t w(-8, 7);
    std::vector<uint8_t> plain(static_cast<size_t>(kN) * kGroups * 18);
    std::vector<uint8_t> x8(plain.size());
    repack_weights_q4_0(w.q.data(), w.scale.data(), kN, kK, plain.data());
    repack_weights_q4_0_superblock(
            w.q.data(), w.scale.data(), kN, kK, x8.data());
    const std::vector<double> deq = w.dequantized();
    for (const bool superblock : {false, true}) {
        SCOPED_TRACE(superblock ? "block_q4_0x8" : "block_q4_0");
        for (const int M : kM) {
            SCOPED_TRACE("M " + std::to_string(M));
            const source_t s(M);
            mm::matmul_params p = call_params(s, M, data_type_t::s4);
            p.packing.pack_format_b = 1;
            p.packing.is_superblock = superblock;
            std::vector<float> dst;
            ASSERT_EQ(run(s, M, superblock ? x8.data() : plain.data(), p, dst),
                    status_t::success);
            expect_near(dst, reference(s, M, deq), "Q4_0");
        }
        mm::clear_matmul_weight_caches();
    }
}

TEST(NativeBrgemmGgml, Q4_KMatchesTheDequantizedBlocks) {
    if (!native_isa()) GTEST_SKIP() << "needs the native BRGEMM's INT8 kernels";
    const q4_k_t w;
    const std::vector<block_q4_k_t> plain = w.plain();
    const std::vector<block_q4_kx8_t> x8 = w.superblocks();
    const std::vector<double> deq = w.dequantized();
    for (const bool superblock : {false, true}) {
        SCOPED_TRACE(superblock ? "block_q4_Kx8" : "block_q4_K");
        for (const int M : kM) {
            SCOPED_TRACE("M " + std::to_string(M));
            const source_t s(M);
            mm::matmul_params p = call_params(s, M, data_type_t::s4);
            p.packing.pack_format_b = 1;
            p.packing.ggml_type = mm::kGgmlTypeQ4_K;
            p.packing.is_superblock = superblock;
            std::vector<float> dst;
            const void *weight = superblock
                    ? static_cast<const void *>(x8.data())
                    : static_cast<const void *>(plain.data());
            ASSERT_EQ(run(s, M, weight, p, dst), status_t::success);
            expect_near(dst, reference(s, M, deq), "Q4_K");
        }
        mm::clear_matmul_weight_caches();
    }
}

TEST(NativeBrgemmGgml, Q8_0MarkedMatchesTheDequantizedBlocks) {
    if (!native_isa()) GTEST_SKIP() << "needs the native BRGEMM's INT8 kernels";
    const grouped_t w(-127, 127);
    std::vector<uint8_t> pack(static_cast<size_t>(kN) * kGroups * 34);
    repack_weights_q8_0(w.q.data(), w.scale.data(), kN, kK, pack.data());
    const std::vector<double> deq = w.dequantized();
    // The weight the unpack makes of the pack, marked kGgmlTypeQ8_0.
    for (const int M : kM) {
        SCOPED_TRACE("M " + std::to_string(M));
        const source_t s(M);
        mm::matmul_params p = call_params(s, M, data_type_t::s8);
        p.packing.pack_format_b = 1;
        const void *weight = pack.data();
        ASSERT_EQ(mm::unpack_ggml_weights_and_cache(weight, kN, kK, kK, 't', p),
                status_t::success);
        ASSERT_EQ(p.packing.ggml_type, mm::kGgmlTypeQ8_0);
        ASSERT_EQ(p.dtypes.wei, data_type_t::s8);
        std::vector<float> dst;
        ASSERT_EQ(run(s, M, weight, p, dst), status_t::success);
        EXPECT_GE(nt::native_layouts(weight), 1u)
                << "the marked Q8_0 weight did not run on the native BRGEMM";
        expect_near(dst, reference(s, M, deq), "Q8_0");
    }
    mm::clear_matmul_weight_caches();
    // The packed weight keeps its route, the default one.
    for (const int M : kM) {
        SCOPED_TRACE("M " + std::to_string(M) + " on the default route");
        const source_t s(M);
        mm::matmul_params packed = call_params(s, M, data_type_t::s8);
        packed.packing.pack_format_b = 1;
        packed.lowoha_algo = matmul_algo_t::none;
        std::vector<float> dst;
        ASSERT_EQ(run(s, M, pack.data(), packed, dst), status_t::success);
        expect_near(dst, reference(s, M, deq), "Q8_0 on the default route");
    }
    mm::clear_matmul_weight_caches();
}

TEST(NativeBrgemmGgml, TheUnpackMarksEachBlockFormat) {
    const grouped_t w4(-8, 7);
    const grouped_t w8(-127, 127);
    const q4_k_t wk;
    std::vector<uint8_t> q4_0(static_cast<size_t>(kN) * kGroups * 18);
    std::vector<uint8_t> q8_0(static_cast<size_t>(kN) * kGroups * 34);
    repack_weights_q4_0(w4.q.data(), w4.scale.data(), kN, kK, q4_0.data());
    repack_weights_q8_0(w8.q.data(), w8.scale.data(), kN, kK, q8_0.data());
    const std::vector<block_q4_k_t> q4_k = wk.plain();
    struct case_t {
        const char *what;
        const void *pack;
        data_type_t wei;
        uint8_t selector;
        uint8_t mark;
        data_type_t scale_dt;
        bool offset;
    };
    const case_t cases[] = {
            {"Q4_0", q4_0.data(), data_type_t::s4, 0, mm::kGgmlTypeQ4_0,
                    data_type_t::bf16, false},
            {"Q8_0", q8_0.data(), data_type_t::s8, 0, mm::kGgmlTypeQ8_0,
                    data_type_t::bf16, false},
            {"Q8_0 of a weight without a dtype", q8_0.data(), data_type_t::none,
                    0, mm::kGgmlTypeQ8_0, data_type_t::bf16, false},
            {"Q4_K", q4_k.data(), data_type_t::s4, mm::kGgmlTypeQ4_K,
                    mm::kGgmlTypeQ4_K, data_type_t::f32, true},
    };
    for (const case_t &c : cases) {
        SCOPED_TRACE(c.what);
        mm::clear_matmul_weight_caches();
        mm::matmul_params p;
        p.dtypes.wei = c.wei;
        p.packing.pack_format_b = 1;
        p.packing.ggml_type = c.selector;
        EXPECT_EQ(mm::ggml_packed_mark(c.wei, c.selector), c.mark);
        const void *weight = c.pack;
        ASSERT_EQ(mm::unpack_ggml_weights_and_cache(weight, kN, kK, kK, 't', p),
                status_t::success);
        EXPECT_EQ(p.packing.ggml_type, c.mark);
        EXPECT_EQ(p.packing.pack_format_b, 0);
        EXPECT_FALSE(p.packing.is_superblock);
        EXPECT_EQ(p.quant_params.wei_scale.dt, c.scale_dt);
        EXPECT_EQ(p.quant_params.wei_zp.buff != nullptr, c.offset);
        // A mark fed back as the selector of another pack of the same format
        // (Op2 of a fused MoE call) infers the same format.
        mm::matmul_params again;
        again.dtypes.wei = c.wei;
        again.packing.pack_format_b = 1;
        again.packing.ggml_type = p.packing.ggml_type;
        EXPECT_EQ(mm::ggml_packed_mark(c.wei, again.packing.ggml_type), c.mark);
        const void *weight2 = c.pack;
        mm::clear_matmul_weight_caches();
        ASSERT_EQ(mm::unpack_ggml_weights_and_cache(
                          weight2, kN, kK, kK, 't', again),
                status_t::success);
        EXPECT_EQ(again.packing.ggml_type, c.mark);
        EXPECT_EQ(again.quant_params.wei_scale.dt, c.scale_dt);
    }
    // The weight types the unpack refuses have no mark.
    const std::pair<data_type_t, uint8_t> refused[]
            = {{data_type_t::s8, mm::kGgmlTypeQ4_K}, {data_type_t::bf16, 0},
                    {data_type_t::f32, 0}, {data_type_t::u8, 0},
                    {data_type_t::u4, mm::kGgmlTypeQ4_K}};
    for (const auto &r : refused) {
        SCOPED_TRACE("weight type " + std::to_string(static_cast<int>(r.first))
                + " selector " + std::to_string(r.second));
        EXPECT_EQ(mm::ggml_packed_mark(r.first, r.second), 0);
        mm::matmul_params p;
        p.dtypes.wei = r.first;
        p.packing.pack_format_b = 1;
        p.packing.ggml_type = r.second;
        const void *weight = q8_0.data();
        EXPECT_NE(mm::unpack_ggml_weights_and_cache(weight, kN, kK, kK, 't', p),
                status_t::success);
        EXPECT_EQ(nat::native_ggml_packed(p), nat::native_ggml_t::none);
    }
    mm::clear_matmul_weight_caches();
}

// The single calls the native BRGEMM serves over a GGML pack are those of the
// formats that say so (native_ggml_desc_t::dense_native): an s4 weight's
// (Q4_0, or Q4_K under its selector) and a weight without a type under Q4_K's
// selector; a Q8_0 pack unpacks on the default route.
TEST(NativeBrgemmGgml, EachFormatSaysWhetherTheNativeBrgemmServesIt) {
    EXPECT_TRUE(nat::native_ggml(nat::native_ggml_t::q4_0).dense_native);
    EXPECT_TRUE(nat::native_ggml(nat::native_ggml_t::q4_k).dense_native);
    EXPECT_FALSE(nat::native_ggml(nat::native_ggml_t::q8_0).dense_native);
    for (int packed = 0; packed <= 2; ++packed)
        for (int t = 0; t <= static_cast<int>(data_type_t::f8_e8m0); ++t)
            for (int selector = 0; selector < 256; ++selector) {
                mm::matmul_params p;
                p.dtypes.wei = static_cast<data_type_t>(t);
                p.packing.pack_format_b = packed;
                p.packing.ggml_type = static_cast<uint8_t>(selector);
                const bool served = packed == 1
                        && (p.dtypes.wei == data_type_t::s4
                                || (selector == mm::kGgmlTypeQ4_K
                                        && p.dtypes.wei == data_type_t::none));
                ASSERT_EQ(nat::native_ggml_dense_native(p), served)
                        << "pack_format_b " << packed << " weight type " << t
                        << " selector " << selector;
            }
}

/// GGML block_q4_0 and block_q8_0: an fp16 scale and the values of 32 K.
struct block_q4_0_t {
    uint16_t d;
    uint8_t qs[16];
};
struct block_q8_0_t {
    uint16_t d;
    int8_t qs[32];
};

// A GGML format's blocks are those of its packs (block_bytes of block_k
// values of a column), and a call over a pack spans the blocks of the format
// the unpack will give it (native_ggml_pack_bytes of native_ggml_packed): of
// Q4_0 for an s4 weight, of Q8_0 for an s8 one or one without a type, of Q4_K
// under its selector.  Q4_K's blocks take 18 bytes per 32 values, as Q4_0's.
TEST(NativeBrgemmGgml, EachFormatsBlocksSpanItsPacks) {
    const auto contract = [](nat::native_ggml_t id) {
        return nat::native_ggml(id).contract;
    };
    EXPECT_EQ(contract(nat::native_ggml_t::q4_0).block_k, 32);
    EXPECT_EQ(contract(nat::native_ggml_t::q4_0).block_bytes,
            static_cast<int>(sizeof(block_q4_0_t)));
    EXPECT_EQ(contract(nat::native_ggml_t::q8_0).block_k, 32);
    EXPECT_EQ(contract(nat::native_ggml_t::q8_0).block_bytes,
            static_cast<int>(sizeof(block_q8_0_t)));
    EXPECT_EQ(contract(nat::native_ggml_t::q4_k).block_k, 256);
    EXPECT_EQ(contract(nat::native_ggml_t::q4_k).block_bytes,
            static_cast<int>(sizeof(block_q4_k_t)));
    struct case_t {
        data_type_t wei;
        uint8_t selector;
        nat::native_ggml_t ggml;
        size_t bytes_per_32;
    };
    const case_t cases[] = {
            {data_type_t::s4, 0, nat::native_ggml_t::q4_0, 18},
            {data_type_t::s4, mm::kGgmlTypeQ4_0, nat::native_ggml_t::q4_0, 18},
            {data_type_t::s8, 0, nat::native_ggml_t::q8_0, 34},
            {data_type_t::none, 0, nat::native_ggml_t::q8_0, 34},
            {data_type_t::s4, mm::kGgmlTypeQ4_K, nat::native_ggml_t::q4_k, 18},
            {data_type_t::none, mm::kGgmlTypeQ4_K, nat::native_ggml_t::q4_k,
                    18},
    };
    for (const case_t &c : cases) {
        mm::matmul_params p;
        p.dtypes.wei = c.wei;
        p.packing.pack_format_b = 1;
        p.packing.ggml_type = c.selector;
        ASSERT_EQ(nat::native_ggml_packed(p), c.ggml)
                << static_cast<int>(c.wei) << " " << int {c.selector};
        for (const int N : {1, 40, 96})
            for (const int K : {256, 512, 4096})
                EXPECT_EQ(nat::native_ggml_pack_bytes(c.ggml, K, N),
                        static_cast<size_t>(N) * (K / 32) * c.bytes_per_32)
                        << static_cast<int>(c.wei) << " " << int {c.selector}
                        << " N " << N << " K " << K;
    }
    // A K of a partial block spans the whole block.
    EXPECT_EQ(nat::native_ggml_pack_bytes(nat::native_ggml_t::q8_0, 40, 3),
            3u * 2 * 34);
    EXPECT_EQ(nat::native_ggml_pack_bytes(nat::native_ggml_t::q4_k, 300, 2),
            2u * 2 * 144);
}

// The GGML registry refuses a module that disagrees with its storage format:
// an affine term its storage format's kernels do not apply (an offset on
// s8), blocks no larger than their values at the storage format's bits, a
// mark of another format, and a name of a format or of another GGML format.
TEST(NativeBrgemmGgml, TheRegistryRefusesAModuleOffItsStorage) {
    EXPECT_TRUE(nat::native_ggml_formats_agree(nat::kNativeGgmlFormats));
    EXPECT_TRUE(nat::native_ggml_names_distinct(nat::kNativeGgmlFormats));
    nat::native_ggml_desc_t offset_on_s8[] = {nat::kNativeQ8_0Format};
    EXPECT_TRUE(nat::native_ggml_formats_agree(offset_on_s8));
    offset_on_s8[0].contract.offset = nat::native_offset_t::group_f32;
    EXPECT_FALSE(nat::native_ggml_formats_agree(offset_on_s8));
    nat::native_ggml_desc_t offset_on_s4[] = {nat::kNativeQ4_0Format};
    offset_on_s4[0].contract.offset = nat::native_offset_t::group_f32;
    EXPECT_TRUE(nat::native_ggml_formats_agree(offset_on_s4));
    nat::native_ggml_desc_t short_blocks[] = {nat::kNativeQ4_0Format};
    short_blocks[0].contract.block_bytes = 16;
    EXPECT_FALSE(nat::native_ggml_formats_agree(short_blocks));
    short_blocks[0].contract.block_bytes = 17;
    EXPECT_TRUE(nat::native_ggml_formats_agree(short_blocks));
    nat::native_ggml_desc_t same_mark[]
            = {nat::kNativeQ4_0Format, nat::kNativeQ8_0Format};
    same_mark[1].mark = nat::kNativeQ4_0Format.mark;
    EXPECT_FALSE(nat::native_ggml_formats_agree(same_mark));
    nat::native_ggml_desc_t format_name[] = {nat::kNativeQ4_0Format};
    format_name[0].name = nat::native_format(format_name[0].storage).name;
    EXPECT_FALSE(nat::native_ggml_names_distinct(format_name));
    nat::native_ggml_desc_t same_name[]
            = {nat::kNativeQ4_0Format, nat::kNativeQ8_0Format};
    same_name[1].name = nat::kNativeQ4_0Format.name;
    EXPECT_FALSE(nat::native_ggml_names_distinct(same_name));
    same_name[1].name = "";
    EXPECT_FALSE(nat::native_ggml_names_distinct(same_name));
}

// The unpack's buffer holds the native BRGEMM's image of a weight of each
// GGML format whose single calls it serves over a storage format it rewrites
// in place (dense_native and cache.in_place), at an N of whole blocks of 32
// columns or not, and a weight it unpacks states that capacity.
TEST(NativeBrgemmGgml, TheUnpackHoldsTheNativeImage) {
    int formats = 0;
    for (const nat::native_ggml_desc_t &g : nat::kNativeGgmlFormats) {
        const nat::native_format_desc_t &s = nat::native_format(g.storage);
        if (!g.dense_native || !s.cache.in_place) continue;
        ++formats;
        for (const int N : {1, 8, 31, 32, 40, 96, 100, 4104})
            for (const int blocks : {1, 2, 16}) {
                const int K = blocks * g.contract.block_k;
                EXPECT_GE(mm::ggml_unpack_weight_capacity(g.mark, N, K),
                        nat::native_packed_bytes(
                                s.wei_dt, K, N, nat::kNativeLayoutPackNr))
                        << g.name << " N " << N << " K " << K;
            }
    }
    EXPECT_GE(formats, 1);
    EXPECT_EQ(mm::ggml_unpack_weight_capacity(0, kN, kK), 0u);
    constexpr int kN40 = 40;
    std::vector<int8_t> q(static_cast<size_t>(kN40) * kK);
    for (size_t i = 0; i < q.size(); ++i)
        q[i] = static_cast<int8_t>(static_cast<int>(i * 7 % 16) - 8);
    const std::vector<float> scale(static_cast<size_t>(kGroups) * kN40, 0.5f);
    std::vector<uint8_t> pack(static_cast<size_t>(kN40) * kGroups * 18);
    repack_weights_q4_0(q.data(), scale.data(), kN40, kK, pack.data());
    mm::clear_matmul_weight_caches();
    mm::matmul_params p;
    p.dtypes.wei = data_type_t::s4;
    p.packing.pack_format_b = 1;
    const void *weight = pack.data();
    ASSERT_EQ(mm::unpack_ggml_weights_and_cache(weight, kN40, kK, kK, 't', p),
            status_t::success);
    EXPECT_EQ(p.wei_buffer_capacity_bytes,
            mm::ggml_unpack_weight_capacity(mm::kGgmlTypeQ4_0, kN40, kK));
    EXPECT_GE(p.wei_buffer_capacity_bytes,
            nat::native_packed_bytes(
                    data_type_t::s4, kK, kN40, nat::kNativeLayoutPackNr));
    mm::clear_matmul_weight_caches();
}

/// The problem of a call over a weight of type wei with groups of 32 values
/// of K, marked mark.
nat::native_problem_t problem(data_type_t wei, uint8_t mark, int M, int N,
        int K, int threads, bool f32_scales) {
    nat::GemmDescriptor desc;
    desc.M = M;
    desc.N = N;
    desc.K = K;
    desc.src_dt = data_type_t::bf16;
    desc.wei_dt = wei;
    desc.dst_dt = data_type_t::bf16;
    desc.num_threads = threads;
    mm::matmul_params params;
    params.dynamic_quant = true;
    params.packing.ggml_type = mark;
    params.quant_params.wei_scale.dt
            = f32_scales ? data_type_t::f32 : data_type_t::bf16;
    nat::native_int8_decision_t decision;
    decision.scheme = nat::native_int8_scheme_t::per_group;
    decision.groups = K / 32;
    return nat::make_native_problem(
            desc, params, nullptr, nat::kNativeLayoutPackNr, decision);
}

TEST(NativeBrgemmGgml, TheProblemTakesTheMarkOfItsStorageType) {
    const auto ggml = [](data_type_t wei, uint8_t mark) {
        return problem(wei, mark, 8, 256, 512, 16, false).ggml;
    };
    EXPECT_EQ(
            ggml(data_type_t::s4, mm::kGgmlTypeQ4_0), nat::native_ggml_t::q4_0);
    EXPECT_EQ(
            ggml(data_type_t::s4, mm::kGgmlTypeQ4_K), nat::native_ggml_t::q4_k);
    EXPECT_EQ(
            ggml(data_type_t::s8, mm::kGgmlTypeQ8_0), nat::native_ggml_t::q8_0);
    EXPECT_EQ(ggml(data_type_t::s4, 0), nat::native_ggml_t::none);
    EXPECT_EQ(
            ggml(data_type_t::s8, mm::kGgmlTypeQ4_0), nat::native_ggml_t::none);
    EXPECT_EQ(
            ggml(data_type_t::s4, mm::kGgmlTypeQ8_0), nat::native_ggml_t::none);
    EXPECT_EQ(
            ggml(data_type_t::s8, mm::kGgmlTypeQ4_K), nat::native_ggml_t::none);
    EXPECT_EQ(ggml(data_type_t::s4, 3), nat::native_ggml_t::none);
    const nat::native_problem_t plain
            = problem(data_type_t::s4, 0, 8, 256, 512, 16, false);
    const nat::native_problem_t marked = problem(
            data_type_t::s4, mm::kGgmlTypeQ4_0, 8, 256, 512, 16, false);
    EXPECT_FALSE(plain == marked);
    EXPECT_STREQ(
            nat::native_family_plan(marked, nat::native_kernel_kind_t::int4)
                    .name,
            "q4_0");
    EXPECT_EQ(nat::native_family_plan(plain, nat::native_kernel_kind_t::int4)
                      .name,
            nullptr);
    for (const nat::native_ggml_desc_t &g : nat::kNativeGgmlFormats) {
        const nat::native_problem_t p
                = problem(nat::native_format(g.storage).wei_dt, g.mark, 8, 256,
                        512, 16, g.contract.scale == nat::native_scale_t::f32);
        EXPECT_EQ(p.ggml, g.id) << g.name;
        EXPECT_STREQ(
                nat::native_family_plan(p, nat::native_route(p.route()).family)
                        .name,
                g.name);
    }
}

// The unpack leaves {K / 32, N} weight scales, so a GGML weight of one group
// over K has {1, N} scales: decide_int8_call takes them as per channel over
// an s8 weight (Q8_0 at K = 32) and as one group over K over an s4 weight
// (Q4_0 at K = 32), whether the source's scales are per row or per group of
// 32 values; Q4_K's K is whole blocks of 8 groups.  The problem takes that
// scheme and its route.
TEST(NativeBrgemmGgml, AWeightOfOneGroupTakesTheSchemeOfItsScales) {
    struct case_t {
        nat::native_ggml_t ggml;
        int K;
        nat::native_int8_scheme_t scheme;
        int groups;
        nat::native_route_t route;
    };
    using scheme_t = nat::native_int8_scheme_t;
    using route_t = nat::native_route_t;
    const case_t cases[] = {
            {nat::native_ggml_t::q8_0, 32, scheme_t::per_channel, 0,
                    route_t::s8_channel},
            {nat::native_ggml_t::q8_0, 64, scheme_t::per_group, 2,
                    route_t::s8_group},
            {nat::native_ggml_t::q4_0, 32, scheme_t::per_group, 1,
                    route_t::s4_one_group},
            {nat::native_ggml_t::q4_0, 64, scheme_t::per_group, 2,
                    route_t::s4_group},
            {nat::native_ggml_t::q4_k, 256, scheme_t::per_group, 8,
                    route_t::s4_group},
    };
    constexpr int N = 64;
    for (const case_t &c : cases) {
        const nat::native_ggml_desc_t &g = nat::native_ggml(c.ggml);
        SCOPED_TRACE(std::string(g.name) + " K " + std::to_string(c.K));
        mm::clear_matmul_weight_caches();
        const std::vector<uint8_t> pack(
                nat::native_ggml_pack_bytes(c.ggml, c.K, N), 0);
        mm::matmul_params p;
        p.dtypes.wei = nat::native_format(g.storage).wei_dt;
        p.packing.pack_format_b = 1;
        p.packing.ggml_type = g.mark;
        const void *weight = pack.data();
        ASSERT_EQ(
                mm::unpack_ggml_weights_and_cache(weight, N, c.K, c.K, 't', p),
                status_t::success);
        ASSERT_EQ(p.packing.ggml_type, g.mark);
        ASSERT_EQ(p.quant_params.wei_scale.dims,
                (std::vector<int64_t> {c.K / 32, N}));
        for (const int M : {1, 8})
            for (const int64_t src_groups : {int64_t {1}, int64_t {c.K / 32}}) {
                SCOPED_TRACE("M " + std::to_string(M) + ", source scales {M, "
                        + std::to_string(src_groups) + "}");
                mm::matmul_params call = p;
                call.dtypes.src = data_type_t::bf16;
                call.dtypes.dst = data_type_t::bf16;
                call.dynamic_quant = true;
                call.quant_params.src_scale.dt = data_type_t::f32;
                call.quant_params.src_scale.dims = {M, src_groups};
                nat::GemmDescriptor desc;
                desc.M = M;
                desc.N = N;
                desc.K = c.K;
                desc.src_dt = data_type_t::bf16;
                desc.wei_dt = call.dtypes.wei;
                desc.dst_dt = data_type_t::bf16;
                desc.num_threads = 8;
                const nat::native_int8_decision_t d
                        = nat::decide_int8_call(desc, call, nullptr);
                EXPECT_EQ(d.scheme, c.scheme);
                EXPECT_EQ(d.groups, c.groups);
                const nat::native_problem_t problem = nat::make_native_problem(
                        desc, call, nullptr, nat::kNativeLayoutPackNr, d);
                EXPECT_EQ(problem.ggml, c.ggml);
                EXPECT_EQ(problem.int8_scheme, c.scheme);
                EXPECT_EQ(problem.route(), c.route);
            }
    }
    mm::clear_matmul_weight_caches();
}

/// Every plan field the planner decides, the INT8 tile's among them.
std::string plan_text(
        const nat::native_plan_t &q, const nat::native_problem_t &p) {
    std::ostringstream os;
    os << "nr=" << q.nr << " mr=" << q.mr << " mb=" << q.mb
       << " m_blocks=" << q.m_blocks << " n_tiles=" << q.n_tiles
       << " kc=" << q.kc << " kind=" << nat::native_family(q.kind).name
       << " route=" << static_cast<int>(q.route) << " threads=" << q.threads
       << " col_groups=" << q.col_groups << " unit_tiles=" << q.unit_tiles
       << " domain_threads=" << q.domain_threads << " row_unit=" << q.row_unit
       << " traversal=" << static_cast<int>(q.traversal)
       << " sb_blocks=" << q.sb_blocks << " scratch=" << q.scratch_floats
       << " copy_block=" << q.copy_block << " copy_par_min=" << q.copy_par_min
       << " gemv=" << q.gemv << " gemv_blocks=" << q.gemv_blocks
       << " gemv_one_thread_pct=" << q.gemv_one_thread_pct
       << " int8=" << nt::int8_fields_text(q.int8)
       << " valid=" << (nat::validate_native_plan(q, p) == nullptr);
    return os.str();
}

nat::heuristic_params_t params_of(const std::string &text) {
    nat::native_config_t cfg;
    std::string why;
    EXPECT_TRUE(nat::parse_native_config(text, cfg, why))
            << text << ": " << why;
    return nat::apply_native_config(nat::heuristic_params_t {}, cfg);
}

TEST(NativeBrgemmGgml, EachFamilyPlansAsItsStorageFormatAtEqualKeys) {
    nat::UarchParams u;
    u.l1d_bytes = 48 << 10;
    u.l2_bytes = 1 << 20;
    u.l3_domain_bytes = 32 << 20;
    u.l3_detected = true;
    u.family_l3_cores = 1;
    u.l3_domain_cores = 8;
    // A GGML family's keys beside the storage family's keys of the same rule.
    struct keys_t {
        nat::native_ggml_t ggml;
        std::vector<std::pair<std::string, std::string>> settings;
    };
    const keys_t keys[] = {
            {nat::native_ggml_t::q4_0,
                    {{"", ""}, {"q4_0_l1_pct=125", "int4_l1_pct=125"},
                            {"q4_0_l1_pct=0", "int4_l1_pct=0"},
                            {"cm_q4_0_min_m=16", "cm_int4_min_m=16"},
                            {"int8_mr=6", "int8_mr=6"}}},
            {nat::native_ggml_t::q4_k,
                    {{"", ""}, {"q4_k_l1_pct=125", "int4_l1_pct=125"},
                            {"cm_q4_k_min_m=0", "cm_int4_min_m=0"}}},
            {nat::native_ggml_t::q8_0,
                    {{"", ""}, {"int8_mr=6", "int8_mr=6"},
                            {"int8_blocks_min_m=1", "int8_blocks_min_m=1"}}}};
    size_t plans = 0;
    for (const keys_t &k : keys) {
        const nat::native_ggml_desc_t &g = nat::native_ggml(k.ggml);
        const data_type_t wei = nat::native_format(g.storage).wei_dt;
        const bool f32 = g.contract.scale == nat::native_scale_t::f32;
        for (const auto &s : k.settings) {
            const nat::heuristic_params_t own = params_of(s.first);
            const nat::heuristic_params_t storage = params_of(s.second);
            for (int M : {1, 4, 32, 256, 2048})
                for (int N : {256, 4096})
                    for (int K : {256, 4096})
                        for (int threads : {1, 16, 32, 64}) {
                            const nat::native_problem_t marked = problem(
                                    wei, g.mark, M, N, K, threads, f32);
                            const nat::native_problem_t plain
                                    = problem(wei, 0, M, N, K, threads, f32);
                            ASSERT_EQ(marked.ggml, k.ggml);
                            // But a GGML weight's calls quantize their
                            // source before the tile region.
                            nat::native_plan_t twin
                                    = nat::heuristic_plan(plain, u, storage);
                            twin.int8.dq = nat::native_int8_dq_t::separate;
                            EXPECT_EQ(plan_text(nat::heuristic_plan(
                                                        marked, u, own),
                                              marked),
                                    plan_text(twin, plain))
                                    << g.name << " " << s.first << " M=" << M
                                    << " N=" << N << " K=" << K
                                    << " threads=" << threads;
                            ++plans;
                        }
        }
    }
    EXPECT_GT(plans, 0u);
}

} // namespace
