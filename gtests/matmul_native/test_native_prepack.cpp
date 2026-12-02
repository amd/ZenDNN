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
 *******************************************************************************/

// reorder_direct prepack with algo native_brgemm: the bytes written are the
// native layout (native_pack_weight), and matmul_direct with mem_format_b 'r'
// and lowoha_algo native_brgemm reads the caller's buffer where it lies, with
// results bitwise equal to the raw native call.

#include <gtest/gtest.h>

#include <cstring>
#include <string>
#include <vector>

#include "common/op_config.hpp"
#include "gtest_utils.hpp"
#include "lowoha_operators/matmul/lowoha_matmul.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_pack.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_weight_cache.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"
#include "lowoha_operators/matmul/matmul_native/native_matmul.hpp"
#include "lowoha_operators/matmul/unreorder_cache.hpp"
#include "lowoha_operators/reorder/lowoha_reorder.hpp"
#include "lowoha_operators/reorder/prepack/lowoha_prepack.hpp"
#include "matmul_native/native_brgemm_test_utils.hpp"

namespace {

namespace mm = zendnnl::lowoha::matmul;
namespace nat = zendnnl::lowoha::matmul::native;
namespace nt = native_brgemm_test;
namespace reorder = zendnnl::lowoha::reorder;
using zendnnl::common::matmul_algo_t;
using zendnnl::memory::data_type_t;
using zendnnl::memory::status_t;

constexpr data_type_t kBf16 = data_type_t::bf16;
constexpr data_type_t kF16 = data_type_t::f16;
constexpr data_type_t kF32 = data_type_t::f32;
constexpr data_type_t kS4 = data_type_t::s4;
constexpr data_type_t kS8 = data_type_t::s8;
constexpr data_type_t kU8 = data_type_t::u8;
constexpr data_type_t kS32 = data_type_t::s32;
constexpr int kPackNr = nat::kNativeLayoutPackNr;

/// A weight type the native BRGEMM packs, with the source of its calls.
struct kind_t {
    const char *name;
    data_type_t wei, src;
};

const kind_t kKinds[] = {{"bf16", kBf16, kBf16}, {"f16", kF16, kF16},
        {"f32", kF32, kF32}, {"s8 x u8", kS8, kU8}, {"s8 x s8", kS8, kS8},
        {"s4 x s8", kS4, kS8}};

/// The CPU runs the native kernels of the kind.
bool served_here(const kind_t &k) {
    const nat::UarchParams &u = nat::detect_uarch();
    if (!nat::native_base_isa()) return false;
    if (k.wei == kBf16) return u.avx512bf16;
    if (k.wei == kS8 || k.wei == kS4) return u.avx512vnni;
    return true;
}

/// A raw [K, N] weight (or [N, K] with transB), rows tight.
nt::buffer_t raw_weight(
        const kind_t &k, int K, int N, bool transB, uint32_t seed) {
    if (k.wei == kS4)
        return nt::random_buffer(kU8,
                nat::native_raw_weight_bytes(kS4, K, N, transB ? K : N, transB),
                seed, 0.0f, 255.0f);
    const bool int8 = k.wei == kS8;
    return nt::random_buffer(k.wei, static_cast<size_t>(K) * N, seed,
            int8 ? -8.0f : -1.0f, int8 ? 8.0f : 1.0f);
}

uint8_t nibble_at(const void *ptr, size_t i) {
    const auto *bytes = static_cast<const uint8_t *>(ptr);
    return static_cast<uint8_t>((bytes[i >> 1] >> ((i & 1) * 4)) & 0x0F);
}

void set_nibble(void *ptr, size_t i, uint8_t value) {
    auto *bytes = static_cast<uint8_t *>(ptr);
    const int shift = static_cast<int>((i & 1) * 4);
    const uint8_t mask = static_cast<uint8_t>(0x0F << shift);
    bytes[i >> 1] = static_cast<uint8_t>(
            (bytes[i >> 1] & ~mask) | ((value & 0x0F) << shift));
}

void copy_logical_weight_element(const kind_t &kind, const void *src,
        bool src_trans, int src_ldb, int k, int n, void *dst, bool dst_trans,
        int dst_ldb) {
    const size_t src_i = src_trans ? static_cast<size_t>(n) * src_ldb + k
                                   : static_cast<size_t>(k) * src_ldb + n;
    const size_t dst_i = dst_trans ? static_cast<size_t>(n) * dst_ldb + k
                                   : static_cast<size_t>(k) * dst_ldb + n;
    if (kind.wei == kS4) {
        set_nibble(dst, dst_i, nibble_at(src, src_i));
        return;
    }
    const size_t elem = zendnnl::common::size_of(kind.wei);
    std::memcpy(static_cast<uint8_t *>(dst) + dst_i * elem,
            static_cast<const uint8_t *>(src) + src_i * elem, elem);
}

/// The prepack request of a K x N weight of kind k, tight ldb.
reorder::reorder_params_t prepack_of(
        const kind_t &k, int K, int N, bool transB) {
    reorder::reorder_params_t rp;
    rp.is_prepack = true;
    rp.prepack.algo = matmul_algo_t::native_brgemm;
    rp.prepack.wei_dtype = k.wei;
    rp.prepack.src_dtype = k.src;
    rp.prepack.K = K;
    rp.prepack.N = N;
    rp.prepack.ldb = transB ? K : N;
    rp.prepack.transposed = transB;
    return rp;
}

/// One dense call of kind k on wei: its operands, quantization and call_t.
/// Both calls of a comparison are built with the same seed, so they read the
/// same source and scales.
struct op_t {
    nt::call_t c;
    nt::buffer_t src, dst, wei_scale, src_scales;
    float src_scale = 0.03125f;
    int32_t src_zp = 3;

    op_t(const kind_t &k, const void *wei, int M, int N, int K, bool transB,
            uint32_t seed) {
        const bool int8 = k.wei == kS8 || k.wei == kS4;
        c.M = M;
        c.N = N;
        c.K = K;
        c.transB = transB;
        c.wei = wei;
        const float lo = k.src == kU8 ? 0.0f : (int8 ? -8.0f : -1.0f);
        src = nt::random_buffer(k.src, static_cast<size_t>(M) * K, seed, lo,
                int8 ? 8.0f : 1.0f);
        c.src = src.get();
        dst = nt::make_buffer(static_cast<size_t>(M) * N * sizeof(float));
        c.dst = dst.get();
        c.params.dtypes.src = k.src;
        c.params.dtypes.wei = k.wei;
        c.params.dtypes.dst = kF32;
        if (int8) {
            auto &q = c.params.quant_params;
            q.src_scale.buff = &src_scale;
            q.src_scale.dt = kF32;
            q.src_scale.dims = {1, 1};
            if (k.wei == kS4) {
                src_scales = nt::random_buffer(
                        kF32, static_cast<size_t>(M), seed + 2, 0.02f, 0.04f);
                q.src_scale.buff = src_scales.get();
                q.src_scale.dims = {M, 1};
                c.params.dtypes.compute = kS8;
            }
            if (k.src == kU8) {
                q.src_zp.buff = &src_zp;
                q.src_zp.dt = kS32;
                q.src_zp.dims = {1, 1};
            }
            wei_scale = nt::random_buffer(
                    kF32, static_cast<size_t>(N), seed + 1, 0.0625f, 0.25f);
            q.wei_scale.buff = wei_scale.get();
            q.wei_scale.dt = kF32;
            q.wei_scale.dims = {1, N};
        }
    }
};

TEST(NativePrepack, PrepackWritesTheNativeLayout) {
    if (!nat::native_base_isa()) GTEST_SKIP() << "needs AVX-512";
    int ran = 0;
    uint32_t seed = 41000;
    for (const kind_t &k : kKinds) {
        if (!served_here(k)) continue;
        ++ran;
        // S4 groups must contain whole K quads; 204 exercises octet padding
        // while satisfying that contract. Other types use 203 to exercise
        // their odd/pair/quad tails.
        const int tail_k = k.wei == kS4 ? 204 : 203;
        for (const int K : {200, tail_k})
            for (const int N : {64, 100})
                for (const bool transB : {false, true}) {
                    SCOPED_TRACE(std::string(k.name) + ", N "
                            + std::to_string(N) + ", K " + std::to_string(K)
                            + (transB ? ", [N, K]" : ", [K, N]"));
                    const nt::buffer_t raw
                            = raw_weight(k, K, N, transB, seed += 4);
                    reorder::reorder_params_t rp = prepack_of(k, K, N, transB);
                    const size_t bytes = reorder::weight_prepack_size(rp);
                    const size_t want_bytes
                            = nat::native_packed_bytes(k.wei, K, N, kPackNr);
                    ASSERT_EQ(bytes, want_bytes);
                    nt::buffer_t packed = nt::make_buffer(bytes);
                    ASSERT_EQ(reorder::reorder_direct(
                                      raw.get(), packed.get(), rp),
                            status_t::success);
                    std::vector<uint8_t> want(want_bytes);
                    ASSERT_EQ(nat::native_pack_weight(k.wei, raw.get(), K, N,
                                      transB ? K : N, kPackNr, transB,
                                      want.data(), 1),
                            status_t::success);
                    EXPECT_EQ(
                            std::memcmp(packed.get(), want.data(), want_bytes),
                            0);
                }
    }
    if (ran == 0) GTEST_SKIP() << "no weight type of the native BRGEMM here";
}

TEST(NativePrepack, Algo3ConvertsSymmetricAoclS8SourceMetadata) {
    const kind_t k {"s8 x s8", kS8, kS8};
    if (!served_here(k)) GTEST_SKIP() << "needs AVX512-VNNI";
    constexpr int K = 64, N = 96, group = 32;
    const nt::buffer_t raw = raw_weight(k, K, N, false, 41900);
    const nt::algo_pin_t pin(matmul_algo_t::native_brgemm_blocked);

    reorder::reorder_params_t converted;
    converted.is_prepack = true;
    converted.prepack.algo = matmul_algo_t::aocl_dlp_blocked;
    converted.prepack.wei_dtype = kS8;
    converted.prepack.src_dtype = kBf16;
    converted.prepack.K = K;
    converted.prepack.N = N;
    converted.prepack.ldb = N;
    converted.prepack.sym_group_size = group;

    reorder::reorder_params_t explicit_native = converted;
    explicit_native.prepack.algo = matmul_algo_t::native_brgemm;
    explicit_native.prepack.src_dtype = kS8;

    const size_t bytes = reorder::weight_prepack_size(converted);
    ASSERT_GT(bytes, 0u);
    EXPECT_EQ(converted.prepack.resolved_algo, matmul_algo_t::native_brgemm);
    ASSERT_EQ(bytes, reorder::weight_prepack_size(explicit_native));
    nt::buffer_t got = nt::make_buffer(bytes);
    nt::buffer_t want = nt::make_buffer(bytes);
    ASSERT_EQ(reorder::reorder_direct(raw.get(), got.get(), converted),
            status_t::success);
    ASSERT_EQ(reorder::reorder_direct(raw.get(), want.get(), explicit_native),
            status_t::success);
    EXPECT_EQ(std::memcmp(got.get(), want.get(), bytes), 0);

    constexpr int M = 4;
    nt::buffer_t src = nt::random_buffer(
            kBf16, static_cast<size_t>(M) * K, 41904, -1.0f, 1.0f);
    nt::buffer_t expected
            = nt::make_buffer(static_cast<size_t>(M) * N * sizeof(float));
    nt::buffer_t actual = nt::make_buffer(expected.bytes);
    std::vector<float> src_scales(M);
    std::vector<float> wei_scales(static_cast<size_t>(K / group) * N, 0.125f);
    mm::matmul_params params;
    params.dtypes.src = kBf16;
    params.dtypes.wei = kS8;
    params.dtypes.dst = kF32;
    params.dtypes.compute = kS8;
    params.dynamic_quant = true;
    params.weight_cache_type = 1;
    params.quant_params.src_scale.buff = src_scales.data();
    params.quant_params.src_scale.dt = kF32;
    params.quant_params.src_scale.dims = {M, 1};
    params.quant_params.wei_scale.buff = wei_scales.data();
    params.quant_params.wei_scale.dt = kF32;
    params.quant_params.wei_scale.dims = {K / group, N};
    mm::matmul_batch_params_t batch;
    ASSERT_EQ(mm::matmul_direct('r', false, false, M, N, K, 1.0f, src.get(), K,
                      raw.get(), N, nullptr, 0.0f, expected.get(), N, true,
                      batch, params),
            status_t::success);
    params.mem_format_b = 'r';
    ASSERT_EQ(mm::matmul_direct('r', false, false, M, N, K, 1.0f, src.get(), K,
                      got.get(), N, nullptr, 0.0f, actual.get(), N, true, batch,
                      params),
            status_t::success);
    EXPECT_EQ(std::memcmp(actual.get(), expected.get(), actual.bytes), 0)
            << "the ALGO-3 reader did not recognize the normalized native "
               "prepack";
}

TEST(NativePrepack, Algo3WoqPrepackAndReaderStayOnAocl) {
#if !ZENDNNL_DEPENDS_AOCLDLP
    GTEST_SKIP() << "WOQ prepack needs AOCL-DLP";
#else
    constexpr int M = 4, K = 64, N = 64;
    const nt::algo_pin_t pin(matmul_algo_t::native_brgemm_blocked);
    uint32_t seed = 41910;
    for (const data_type_t wei_dt : {kS4, data_type_t::u4}) {
        SCOPED_TRACE(wei_dt == kS4 ? "s4" : "u4");
        nt::buffer_t raw = nt::random_buffer(
                kU8, static_cast<size_t>(K) * N / 2, seed += 4, 0, 255);
        reorder::reorder_params_t rp;
        rp.is_prepack = true;
        rp.prepack.algo = matmul_algo_t::aocl_dlp_blocked;
        rp.prepack.wei_dtype = wei_dt;
        rp.prepack.src_dtype = kBf16;
        rp.prepack.K = K;
        rp.prepack.N = N;
        rp.prepack.ldb = N;
        const size_t bytes = reorder::weight_prepack_size(rp);
        ASSERT_GT(bytes, 0u);
        EXPECT_EQ(rp.prepack.resolved_algo, matmul_algo_t::aocl_dlp_blocked);
        nt::buffer_t packed = nt::make_buffer(bytes);
        ASSERT_EQ(reorder::reorder_direct(raw.get(), packed.get(), rp),
                status_t::success);
        std::vector<uint8_t> packed_before(bytes);
        std::memcpy(packed_before.data(), packed.get(), bytes);

        nt::buffer_t src = nt::random_buffer(
                kBf16, static_cast<size_t>(M) * K, seed + 1, -1.0f, 1.0f);
        nt::buffer_t expected
                = nt::make_buffer(static_cast<size_t>(M) * N * sizeof(float));
        nt::buffer_t got = nt::make_buffer(expected.bytes);
        std::vector<float> scales(static_cast<size_t>(2) * N, 0.25f);
        int8_t zp = 8;
        nt::call_t call;
        call.M = M;
        call.N = N;
        call.K = K;
        call.src = src.get();
        call.wei = packed.get();
        call.dst = expected.get();
        call.is_weights_const = true;
        call.params.dtypes.src = kBf16;
        call.params.dtypes.wei = wei_dt;
        call.params.dtypes.dst = kF32;
        call.params.mem_format_b = 'r';
        call.params.lowoha_algo = matmul_algo_t::aocl_dlp_blocked;
        call.params.quant_params.wei_scale.buff = scales.data();
        call.params.quant_params.wei_scale.dt = kF32;
        call.params.quant_params.wei_scale.dims = {2, N};
        if (wei_dt == data_type_t::u4) {
            call.params.quant_params.wei_zp.buff = &zp;
            call.params.quant_params.wei_zp.dt = kS8;
            call.params.quant_params.wei_zp.dims = {1};
        }
        ASSERT_EQ(nt::run_matmul(call), status_t::success);
        for (const matmul_algo_t selection :
                {matmul_algo_t::none, matmul_algo_t::native_brgemm,
                        matmul_algo_t::native_brgemm_blocked}) {
            SCOPED_TRACE(
                    "selection=" + std::to_string(static_cast<int>(selection)));
            std::memset(got.get(), 0, got.bytes);
            call.dst = got.get();
            call.params.lowoha_algo = selection;
            ASSERT_EQ(nt::run_matmul(call), status_t::success);
            EXPECT_EQ(std::memcmp(got.get(), expected.get(), got.bytes), 0);
        }
        EXPECT_EQ(std::memcmp(packed.get(), packed_before.data(), bytes), 0);
    }
#endif
}

TEST(NativePrepack, NativeUnreorderRoundTripsEveryFormat) {
    if (!nat::native_base_isa()) GTEST_SKIP() << "needs AVX-512";
    int ran = 0;
    uint32_t seed = 41920;
    for (const kind_t &kind : kKinds) {
        if (!served_here(kind)) continue;
        ++ran;
        const int K = kind.wei == kS4 ? 12 : kind.wei == kS8 ? 7 : 5;
        for (const int N : {1, 31, 32, 33, 100})
            for (const bool src_trans : {false, true})
                for (const bool dst_trans : {false, true}) {
                    SCOPED_TRACE(std::string(kind.name) + " K="
                            + std::to_string(K) + " N=" + std::to_string(N)
                            + " src_trans=" + std::to_string(src_trans)
                            + " dst_trans=" + std::to_string(dst_trans));
                    const int src_ldb = src_trans ? K : N;
                    const nt::buffer_t raw
                            = raw_weight(kind, K, N, src_trans, seed += 4);
                    reorder::reorder_params_t rp
                            = prepack_of(kind, K, N, src_trans);
                    rp.num_threads = (seed & 1) ? 1 : 4;
                    const size_t packed_bytes
                            = reorder::weight_prepack_size(rp);
                    ASSERT_GT(packed_bytes, 0u);
                    nt::buffer_t packed = nt::make_buffer(packed_bytes);
                    ASSERT_EQ(reorder::reorder_direct(
                                      raw.get(), packed.get(), rp),
                            status_t::success);
                    std::vector<uint8_t> packed_before(packed_bytes);
                    std::memcpy(
                            packed_before.data(), packed.get(), packed_bytes);

                    rp.is_prepack = false;
                    rp.is_unreorder = true;
                    rp.prepack.transposed = dst_trans;
                    rp.prepack.ldb = (dst_trans ? K : N) + (dst_trans ? 3 : 2);
                    const size_t plain_bytes
                            = reorder::weight_unreorder_size(rp);
                    ASSERT_GT(plain_bytes, 0u);
                    nt::buffer_t got = nt::make_buffer(plain_bytes);
                    std::memset(got.get(), 0xA5, plain_bytes);
                    std::vector<uint8_t> want(plain_bytes, 0xA5);
                    for (int k = 0; k < K; ++k)
                        for (int n = 0; n < N; ++n)
                            copy_logical_weight_element(kind, raw.get(),
                                    src_trans, src_ldb, k, n, want.data(),
                                    dst_trans,
                                    static_cast<int>(rp.prepack.ldb));

                    ASSERT_EQ(reorder::reorder_direct(
                                      packed.get(), got.get(), rp),
                            status_t::success);
                    EXPECT_EQ(std::memcmp(got.get(), want.data(), plain_bytes),
                            0);
                    EXPECT_EQ(std::memcmp(packed.get(), packed_before.data(),
                                      packed_bytes),
                            0);
                }
    }
    if (ran == 0) GTEST_SKIP() << "no weight type of the native BRGEMM here";
}

TEST(NativePrepack, S8UnreorderIgnoresColumnSums) {
    const kind_t kind {"s8 x u8", kS8, kU8};
    if (!served_here(kind)) GTEST_SKIP() << "needs AVX512-VNNI";
    constexpr int K = 7, N = 33;
    const nt::buffer_t raw = raw_weight(kind, K, N, false, 41936);
    reorder::reorder_params_t rp = prepack_of(kind, K, N, false);
    const size_t packed_bytes = reorder::weight_prepack_size(rp);
    nt::buffer_t packed = nt::make_buffer(packed_bytes);
    ASSERT_EQ(reorder::reorder_direct(raw.get(), packed.get(), rp),
            status_t::success);

    const nat::native_format_desc_t &format = nat::native_format(kS8);
    const nat::native_block_desc_t &block = nat::native_block(format.id);
    const size_t block_bytes = nat::native_block_bytes(kS8, K, kPackNr);
    const size_t sums_at = nat::native_block_side_offset(
            block, format.geometry, nat::native_side_kind_t::col_sums, K);
    ASSERT_NE(sums_at, nat::kNativeNoTailSide);
    for (int nb = 0; nb < (N + kPackNr - 1) / kPackNr; ++nb)
        std::memset(static_cast<uint8_t *>(packed.get())
                        + static_cast<size_t>(nb) * block_bytes + sums_at,
                0xCD, kPackNr * sizeof(int32_t));

    rp.is_prepack = false;
    rp.is_unreorder = true;
    const size_t plain_bytes = reorder::weight_unreorder_size(rp);
    nt::buffer_t plain = nt::make_buffer(plain_bytes);
    ASSERT_EQ(reorder::reorder_direct(packed.get(), plain.get(), rp),
            status_t::success);
    EXPECT_EQ(std::memcmp(plain.get(), raw.get(), raw.bytes), 0);
}

TEST(NativePrepack, HistoricalAoclUnreorderStillWorks) {
#if !ZENDNNL_DEPENDS_AOCLDLP
    GTEST_SKIP() << "needs AOCL-DLP";
#else
    const kind_t kind {"bf16", kBf16, kBf16};
    constexpr int K = 64, N = 64;
    const nt::buffer_t raw = raw_weight(kind, K, N, false, 41940);
    reorder::reorder_params_t rp = prepack_of(kind, K, N, false);
    rp.prepack.algo = matmul_algo_t::aocl_dlp_blocked;
    const nt::algo_pin_t pin(matmul_algo_t::none);
    const size_t packed_bytes = reorder::weight_prepack_size(rp);
    ASSERT_GT(packed_bytes, 0u);
    EXPECT_EQ(rp.prepack.resolved_algo, matmul_algo_t::aocl_dlp_blocked);
    nt::buffer_t packed = nt::make_buffer(packed_bytes);
    ASSERT_EQ(reorder::reorder_direct(raw.get(), packed.get(), rp),
            status_t::success);
    rp.is_prepack = false;
    rp.is_unreorder = true;
    const size_t plain_bytes = reorder::weight_unreorder_size(rp);
    ASSERT_EQ(plain_bytes, raw.bytes);
    nt::buffer_t plain = nt::make_buffer(plain_bytes);
    ASSERT_EQ(reorder::reorder_direct(packed.get(), plain.get(), rp),
            status_t::success);
    EXPECT_EQ(std::memcmp(plain.get(), raw.get(), plain_bytes), 0);
#endif
}

TEST(NativePrepack, MatmulReadsThePrepackAsItLies) {
    if (!nat::native_base_isa()) GTEST_SKIP() << "needs AVX-512";
    int ran = 0;
    uint32_t seed = 42000;
    const nt::algo_pin_t pin(matmul_algo_t::none);
    for (const kind_t &k : kKinds) {
        if (!served_here(k)) continue;
        ++ran;
        for (const int N : {64, 100})
            for (const bool transB : {false, true})
                for (const int M : {1, 7, 64}) {
                    SCOPED_TRACE(std::string(k.name) + ", N "
                            + std::to_string(N) + ", M " + std::to_string(M)
                            + (transB ? ", [N, K]" : ", [K, N]"));
                    const int K = 200;
                    seed += 8;
                    const nt::buffer_t raw = raw_weight(k, K, N, transB, seed);
                    reorder::reorder_params_t rp = prepack_of(k, K, N, transB);
                    const size_t bytes = reorder::weight_prepack_size(rp);
                    ASSERT_GT(bytes, 0u);
                    nt::buffer_t packed = nt::make_buffer(bytes);
                    ASSERT_EQ(reorder::reorder_direct(
                                      raw.get(), packed.get(), rp),
                            status_t::success);

                    op_t want(k, raw.get(), M, N, K, transB, seed + 2);
                    want.c.params.lowoha_algo = matmul_algo_t::native_brgemm;
                    want.c.params.mem_format_b = 'n';
                    want.c.params.weight_cache_type = 0;
                    op_t got(k, packed.get(), M, N, K, transB, seed + 2);
                    got.c.params.lowoha_algo = matmul_algo_t::native_brgemm;
                    got.c.params.mem_format_b = 'r';
                    got.c.params.weight_cache_type = 0;

                    ASSERT_EQ(nt::run_matmul(want.c), status_t::success)
                            << "the raw native call";
                    ASSERT_EQ(nt::run_matmul(got.c), status_t::success)
                            << "the prepacked call";
                    EXPECT_EQ(
                            std::memcmp(got.dst.get(), want.dst.get(),
                                    static_cast<size_t>(M) * N * sizeof(float)),
                            0);
                }
    }
    if (ran == 0) GTEST_SKIP() << "no weight type of the native BRGEMM here";
}

TEST(NativePrepack, S8SourceZeroPointMatchesRawNativeCall) {
    const kind_t k {"s8 x s8", kS8, kS8};
    if (!served_here(k)) GTEST_SKIP() << "needs AVX512-VNNI";
    const int M = 7, N = 64, K = 64;
    const nt::buffer_t raw = raw_weight(k, K, N, false, 42300);
    reorder::reorder_params_t rp = prepack_of(k, K, N, false);
    const size_t bytes = reorder::weight_prepack_size(rp);
    ASSERT_GT(bytes, 0u);
    nt::buffer_t packed = nt::make_buffer(bytes);
    ASSERT_EQ(reorder::reorder_direct(raw.get(), packed.get(), rp),
            status_t::success);

    op_t want(k, raw.get(), M, N, K, false, 42304);
    op_t got(k, packed.get(), M, N, K, false, 42304);
    for (op_t *op : {&want, &got}) {
        op->c.params.lowoha_algo = matmul_algo_t::native_brgemm;
        op->c.params.quant_params.src_zp.buff = &op->src_zp;
        op->c.params.quant_params.src_zp.dt = kS32;
        op->c.params.quant_params.src_zp.dims = {1, 1};
        op->c.params.weight_cache_type = 0;
    }
    got.c.params.mem_format_b = 'r';

    ASSERT_EQ(nt::run_matmul(want.c), status_t::success);
    ASSERT_EQ(nt::run_matmul(got.c), status_t::success);
    EXPECT_EQ(std::memcmp(got.dst.get(), want.dst.get(),
                      static_cast<size_t>(M) * N * sizeof(float)),
            0);
}

TEST(NativePrepack, ModeTwoNeverRewritesTheCallerPrepack) {
    const kind_t k {"bf16", kBf16, kBf16};
    if (!served_here(k)) GTEST_SKIP() << "needs AVX512-BF16";
    const nt::algo_pin_t pin(matmul_algo_t::native_brgemm);
    const int M = 7, N = 64, K = 200;
    const nt::buffer_t raw = raw_weight(k, K, N, false, 42500);
    reorder::reorder_params_t rp = prepack_of(k, K, N, false);
    const size_t bytes = reorder::weight_prepack_size(rp);
    ASSERT_GT(bytes, 0u);
    nt::buffer_t packed = nt::make_buffer(bytes);
    ASSERT_EQ(reorder::reorder_direct(raw.get(), packed.get(), rp),
            status_t::success);
    std::vector<uint8_t> before(bytes);
    std::memcpy(before.data(), packed.get(), bytes);

    op_t want(k, raw.get(), M, N, K, false, 42504);
    want.c.params.lowoha_algo = matmul_algo_t::native_brgemm;
    want.c.params.weight_cache_type = 0;
    ASSERT_EQ(nt::run_matmul(want.c), status_t::success);

    op_t got(k, packed.get(), M, N, K, false, 42504);
    got.c.params.mem_format_b = 'r';
    got.c.params.lowoha_algo = matmul_algo_t::native_brgemm;
    got.c.params.weight_cache_type = 2;
    got.c.is_weights_const = true;
    for (int call = 0; call < 2; ++call) {
        SCOPED_TRACE(call);
        ASSERT_EQ(nt::run_matmul(got.c), status_t::success);
        EXPECT_EQ(std::memcmp(got.dst.get(), want.dst.get(),
                          static_cast<size_t>(M) * N * sizeof(float)),
                0);
        EXPECT_EQ(std::memcmp(packed.get(), before.data(), bytes), 0)
                << "caller prepack was rewritten";
    }
}

TEST(NativePrepack, UnsupportedNativePrepackCallFallsBackToAocl) {
    const kind_t kind {"s8 x u8", kS8, kU8};
    if (!served_here(kind)) GTEST_SKIP() << "needs AVX512-VNNI";
    constexpr int M = 7, N = 64, K = 200;
    const nt::buffer_t raw = raw_weight(kind, K, N, false, 42600);
    reorder::reorder_params_t rp = prepack_of(kind, K, N, false);
    const size_t bytes = reorder::weight_prepack_size(rp);
    ASSERT_GT(bytes, 0u);
    nt::buffer_t packed = nt::make_buffer(bytes);
    ASSERT_EQ(reorder::reorder_direct(raw.get(), packed.get(), rp),
            status_t::success);
    std::vector<uint8_t> packed_before(bytes);
    std::memcpy(packed_before.data(), packed.get(), bytes);
    int32_t wei_zp = 2;

    for (const bool process_selection : {false, true})
        for (const int32_t wc : {1, 2}) {
            SCOPED_TRACE(std::string(process_selection ? "process" : "explicit")
                    + " wc=" + std::to_string(wc));
            const nt::algo_pin_t pin(process_selection
                            ? matmul_algo_t::native_brgemm_blocked
                            : matmul_algo_t::none);
            op_t want(kind, raw.get(), M, N, K, false, 42604);
            op_t got(kind, packed.get(), M, N, K, false, 42604);
            want.c.params.quant_params.wei_zp.buff = &wei_zp;
            want.c.params.quant_params.wei_zp.dt = kS32;
            want.c.params.quant_params.wei_zp.dims = {1};
            got.c.params.quant_params.wei_zp
                    = want.c.params.quant_params.wei_zp;
            want.c.params.lowoha_algo = matmul_algo_t::aocl_dlp_blocked;
            want.c.params.weight_cache_type = 1;
            got.c.params.mem_format_b = 'r';
            got.c.params.weight_cache_type = wc;
            if (!process_selection)
                got.c.params.lowoha_algo = matmul_algo_t::native_brgemm;

            ASSERT_EQ(nt::run_matmul(want.c), status_t::success);
            for (int call = 0; call < 2; ++call) {
                std::memset(got.dst.get(), 0, got.dst.bytes);
                ASSERT_EQ(nt::run_matmul(got.c), status_t::success);
                EXPECT_EQ(std::memcmp(
                                  got.dst.get(), want.dst.get(), got.dst.bytes),
                        0);
                EXPECT_EQ(
                        std::memcmp(packed.get(), packed_before.data(), bytes),
                        0);
            }
        }
}

TEST(NativePrepack, NativeFallbackAoclCacheHitsAndClears) {
#if !ZENDNNL_DEPENDS_AOCLDLP
    GTEST_SKIP() << "fallback cache needs AOCL-DLP";
#else
    const WeightCacheGuard cache(1);
    const kind_t kind {"bf16", kBf16, kBf16};
    if (!served_here(kind)) GTEST_SKIP() << "needs AVX512-BF16";
    constexpr int K = 64, N = 64;
    const nt::buffer_t raw = raw_weight(kind, K, N, false, 42620);
    reorder::reorder_params_t rp = prepack_of(kind, K, N, false);
    const size_t bytes = reorder::weight_prepack_size(rp);
    nt::buffer_t packed = nt::make_buffer(bytes);
    ASSERT_EQ(reorder::reorder_direct(raw.get(), packed.get(), rp),
            status_t::success);

    mm::matmul_params params;
    params.dtypes.src = kBf16;
    params.dtypes.wei = kBf16;
    params.dtypes.dst = kF32;
    params.weight_cache_type = 1;
    mm::clear_native_aocl_weight_cache();
    std::shared_ptr<void> first, second, after_group_clear, after_native_clear;
    bool hit = true;
    ASSERT_EQ(mm::get_or_cache_native_aocl_weight(packed.get(), K, N, N, false,
                      /*num_threads=*/1, params,
                      /*is_weights_const=*/true, first, &hit),
            status_t::success);
    EXPECT_FALSE(hit);
    ASSERT_EQ(mm::get_or_cache_native_aocl_weight(packed.get(), K, N, N, false,
                      /*num_threads=*/1, params,
                      /*is_weights_const=*/true, second, &hit),
            status_t::success);
    EXPECT_TRUE(hit);
    EXPECT_EQ(first.get(), second.get());

    mm::clear_grp_matmul_weight_caches();
    ASSERT_EQ(mm::get_or_cache_native_aocl_weight(packed.get(), K, N, N, false,
                      /*num_threads=*/1, params, /*is_weights_const=*/true,
                      after_group_clear, &hit),
            status_t::success);
    EXPECT_TRUE(hit);
    EXPECT_EQ(first.get(), after_group_clear.get());

    mm::clear_matmul_native_weight_caches();
    ASSERT_EQ(mm::get_or_cache_native_aocl_weight(packed.get(), K, N, N, false,
                      /*num_threads=*/1, params, /*is_weights_const=*/true,
                      after_native_clear, &hit),
            status_t::success);
    EXPECT_FALSE(hit);
    mm::clear_matmul_native_weight_caches();
#endif
}

TEST(NativePrepack, BatchedNativePrepackFallsBackToAocl) {
#if !ZENDNNL_DEPENDS_AOCLDLP
    GTEST_SKIP() << "batched fallback needs AOCL-DLP";
#else
    const kind_t kind {"bf16", kBf16, kBf16};
    if (!served_here(kind)) GTEST_SKIP() << "needs AVX512-BF16";
    constexpr int B = 3, M = 4, N = 64, K = 64;
    const nt::buffer_t raw = raw_weight(kind, K, N, false, 42640);
    reorder::reorder_params_t rp = prepack_of(kind, K, N, false);
    const size_t bytes = reorder::weight_prepack_size(rp);
    nt::buffer_t packed = nt::make_buffer(bytes);
    ASSERT_EQ(reorder::reorder_direct(raw.get(), packed.get(), rp),
            status_t::success);
    std::vector<uint8_t> packed_before(bytes);
    std::memcpy(packed_before.data(), packed.get(), bytes);

    const nt::buffer_t src = nt::random_buffer(
            kBf16, static_cast<size_t>(B) * M * K, 42644, -1.0f, 1.0f);
    nt::buffer_t expected
            = nt::make_buffer(static_cast<size_t>(B) * M * N * sizeof(float));
    mm::matmul_batch_params_t batch;
    batch.Batch_A = B;
    batch.Batch_B = 1;
    mm::matmul_params baseline;
    baseline.dtypes.src = kBf16;
    baseline.dtypes.wei = kBf16;
    baseline.dtypes.dst = kF32;
    baseline.lowoha_algo = matmul_algo_t::aocl_dlp_blocked;
    baseline.weight_cache_type = 1;
    {
        const nt::algo_pin_t pin(matmul_algo_t::none);
        ASSERT_EQ(mm::matmul_direct('r', false, false, M, N, K, 1.0f, src.get(),
                          K, raw.get(), N, nullptr, 0.0f, expected.get(), N,
                          true, batch, baseline),
                status_t::success);
    }

    struct selection_t {
        const char *name;
        matmul_algo_t process;
        matmul_algo_t per_call;
    };
    const selection_t selections[] = {
            {"process ALGO 3", matmul_algo_t::native_brgemm_blocked,
                    matmul_algo_t::none},
            {"explicit blocked", matmul_algo_t::none,
                    matmul_algo_t::native_brgemm_blocked},
            {"explicit transient", matmul_algo_t::none,
                    matmul_algo_t::native_brgemm},
    };
    for (const selection_t &selection : selections) {
        SCOPED_TRACE(selection.name);
        const nt::algo_pin_t pin(selection.process);
        nt::buffer_t got = nt::make_buffer(expected.bytes);
        mm::matmul_params params = baseline;
        params.mem_format_b = 'r';
        params.lowoha_algo = selection.per_call;
        ASSERT_EQ(mm::matmul_direct('r', false, false, M, N, K, 1.0f, src.get(),
                          K, packed.get(), N, nullptr, 0.0f, got.get(), N, true,
                          batch, params),
                status_t::success);
        // Under process-wide ALGO 3 the tiles of the batched call run on the
        // native BRGEMM over the prepack (NativeBatched): the values of the
        // AOCL-DLP call, within the band of the type.  A call that only
        // names the native BRGEMM itself falls back to AOCL-DLP: its bits.
        if (selection.process == matmul_algo_t::native_brgemm_blocked) {
            EXPECT_TRUE(nt::within_band(got.get(), N, expected.get(), N, kF32,
                    B * M, N, 1e-2f, 4e-2f));
        } else {
            EXPECT_EQ(std::memcmp(got.get(), expected.get(), got.bytes), 0);
        }
        EXPECT_EQ(std::memcmp(packed.get(), packed_before.data(), bytes), 0);
        mm::clear_matmul_weight_caches();
    }

    batch.Batch_A = 2;
    batch.Batch_B = 2;
    for (const selection_t &selection : selections) {
        SCOPED_TRACE(std::string(selection.name) + ", distinct Batch_B");
        const nt::algo_pin_t pin(selection.process);
        nt::buffer_t got = nt::make_buffer(expected.bytes);
        std::memset(got.get(), 0xA5, got.bytes);
        std::vector<uint8_t> before(got.bytes);
        std::memcpy(before.data(), got.get(), got.bytes);
        mm::matmul_params params = baseline;
        params.mem_format_b = 'r';
        params.lowoha_algo = selection.per_call;
        const status_t expected
                = selection.process == matmul_algo_t::native_brgemm_blocked
                ? status_t::failure
                : status_t::unimplemented;
        EXPECT_EQ(mm::matmul_direct('r', false, false, M, N, K, 1.0f, src.get(),
                          K, packed.get(), N, nullptr, 0.0f, got.get(), N, true,
                          batch, params),
                expected);
        EXPECT_EQ(std::memcmp(got.get(), before.data(), got.bytes), 0);
        EXPECT_EQ(std::memcmp(packed.get(), packed_before.data(), bytes), 0);
        mm::clear_matmul_weight_caches();
    }
#endif
}

TEST(NativePrepack, RefusedMatmulLeavesPrepackAndDstUntouched) {
    const kind_t k {"bf16", kBf16, kBf16};
    if (!served_here(k)) GTEST_SKIP() << "needs AVX512-BF16";
    const int M = 4, N = 64, K = 64;
    const nt::buffer_t raw = raw_weight(k, K, N, false, 42700);
    reorder::reorder_params_t rp = prepack_of(k, K, N, false);
    const size_t bytes = reorder::weight_prepack_size(rp);
    ASSERT_GT(bytes, 0u);
    nt::buffer_t packed = nt::make_buffer(bytes);
    ASSERT_EQ(reorder::reorder_direct(raw.get(), packed.get(), rp),
            status_t::success);
    std::vector<uint8_t> packed_before(bytes);
    std::memcpy(packed_before.data(), packed.get(), bytes);

    struct refusal_case_t {
        const char *name;
        char layout;
        int batch_count;
        bool ggml;
        bool reordered_src;
    };
    const refusal_case_t cases[] = {
            {"batched", 'r', 2, false, false},
            {"column-major", 'c', 1, false, false},
            {"GGML", 'r', 1, true, false},
            {"reordered source", 'r', 1, false, true},
    };
    for (const matmul_algo_t provenance :
            {matmul_algo_t::none, matmul_algo_t::native_brgemm,
                    matmul_algo_t::native_brgemm_blocked})
        for (const refusal_case_t &rc : cases) {
            const nt::algo_pin_t pin(provenance == matmul_algo_t::none
                            ? matmul_algo_t::native_brgemm_blocked
                            : matmul_algo_t::none);
            SCOPED_TRACE(std::string(rc.name) + ", provenance="
                    + std::to_string(static_cast<int>(provenance)));
            op_t call(k, packed.get(), M, N, K, false, 42704);
            call.c.params.mem_format_b = 'r';
            call.c.params.lowoha_algo = provenance;
            call.c.params.packing.pack_format_b = rc.ggml ? 1 : 0;
            call.c.params.mem_format_a = rc.reordered_src ? 'r' : 'n';
            std::memset(call.dst.get(), 0xA5, call.dst.bytes);
            std::vector<uint8_t> dst_before(call.dst.bytes);
            std::memcpy(dst_before.data(), call.dst.get(), call.dst.bytes);

            status_t status = status_t::success;
            const bool taken = nat::native_layout_matmul(rc.layout,
                    call.c.transA, call.c.transB, M, N, K, call.c.alpha,
                    call.c.src, call.c.lda_or_tight(), call.c.wei,
                    call.c.ldb_or_tight(), call.c.bias, call.c.beta, call.c.dst,
                    call.c.ldc_or_tight(), call.c.is_weights_const,
                    rc.batch_count, /*num_threads=*/1,
                    mm::matmul_gated_act_t::none, call.c.params, nullptr,
                    status);
            const bool falls_back = rc.batch_count != 1 || rc.ggml;
            EXPECT_EQ(taken, !falls_back);
            EXPECT_EQ(status, status_t::unimplemented);
            EXPECT_EQ(std::memcmp(call.dst.get(), dst_before.data(),
                              call.dst.bytes),
                    0);
            EXPECT_EQ(
                    std::memcmp(packed.get(), packed_before.data(), bytes), 0);
        }
}

TEST(NativePrepack, Algo3OverridesEveryAoclPrepackAndSelectsNativeKernel) {
    const kind_t k {"bf16", kBf16, kBf16};
    if (!served_here(k)) GTEST_SKIP() << "needs AVX512-BF16";
    const int M = 7, N = 100, K = 200;
    const nt::buffer_t raw = raw_weight(k, K, N, false, 43000);

    // With no process algorithm, the default prepack and a dense call keep
    // main's AOCL defaults.
    reorder::reorder_params_t rp;
    rp.is_prepack = true;
    rp.prepack.wei_dtype = kBf16;
    rp.prepack.src_dtype = kBf16;
    rp.prepack.K = K;
    rp.prepack.N = N;
    rp.prepack.ldb = N;
    EXPECT_EQ(rp.prepack.algo, matmul_algo_t::aocl_dlp_blocked);
    {
        const nt::algo_pin_t pin(matmul_algo_t::none);
        reorder::reorder_params_t explicit_aocl = rp;
        explicit_aocl.prepack.algo = matmul_algo_t::aocl_dlp_blocked;
        const size_t bytes = reorder::weight_prepack_size(rp);
        ASSERT_EQ(bytes, reorder::weight_prepack_size(explicit_aocl));
        nt::buffer_t by_default = nt::make_buffer(bytes);
        nt::buffer_t by_name = nt::make_buffer(bytes);
        ASSERT_EQ(reorder::reorder_direct(raw.get(), by_default.get(), rp),
                status_t::success);
        ASSERT_EQ(reorder::reorder_direct(
                          raw.get(), by_name.get(), explicit_aocl),
                status_t::success);
        EXPECT_EQ(
                std::memcmp(by_default.get(), by_name.get(), by_default.bytes),
                0);
        op_t default_call(k, raw.get(), M, N, K, false, 43004);
        EXPECT_FALSE(nt::native_selected(default_call.c.params));
    }

    // Process-wide ALGO 3 changes both default and explicitly named AOCL
    // prepack requests to the native layout and selects its persistent native
    // reader on matmul_direct.
    {
        const nt::algo_pin_t pin(matmul_algo_t::native_brgemm_blocked);
        reorder::reorder_params_t explicit_aocl = rp;
        explicit_aocl.prepack.algo = matmul_algo_t::aocl_dlp_blocked;
        reorder::reorder_params_t explicit_native = rp;
        explicit_native.prepack.algo = matmul_algo_t::native_brgemm;
        const size_t bytes = reorder::weight_prepack_size(rp);
        ASSERT_EQ(bytes, nat::native_packed_bytes(kBf16, K, N, kPackNr));
        ASSERT_EQ(bytes, reorder::weight_prepack_size(explicit_aocl));
        ASSERT_EQ(bytes, reorder::weight_prepack_size(explicit_native));
        EXPECT_EQ(rp.prepack.resolved_algo, matmul_algo_t::native_brgemm);
        EXPECT_EQ(explicit_aocl.prepack.resolved_algo,
                matmul_algo_t::native_brgemm);
        EXPECT_EQ(explicit_native.prepack.resolved_algo,
                matmul_algo_t::native_brgemm);
        nt::buffer_t by_algo3 = nt::make_buffer(bytes);
        nt::buffer_t by_aocl_name = nt::make_buffer(bytes);
        nt::buffer_t by_name = nt::make_buffer(bytes);
        ASSERT_EQ(reorder::reorder_direct(raw.get(), by_algo3.get(), rp),
                status_t::success);
        ASSERT_EQ(reorder::reorder_direct(
                          raw.get(), by_aocl_name.get(), explicit_aocl),
                status_t::success);
        ASSERT_EQ(reorder::reorder_direct(
                          raw.get(), by_name.get(), explicit_native),
                status_t::success);
        EXPECT_EQ(
                std::memcmp(by_algo3.get(), by_aocl_name.get(), by_algo3.bytes),
                0);
        EXPECT_EQ(
                std::memcmp(by_algo3.get(), by_name.get(), by_algo3.bytes), 0);

        op_t want(k, raw.get(), M, N, K, false, 43004);
        want.c.params.weight_cache_type = 0;
        ASSERT_EQ(nt::run_matmul(want.c), status_t::success);

        op_t got(k, by_algo3.get(), M, N, K, false, 43004);
        got.c.params.mem_format_b = 'r';
        got.c.params.weight_cache_type = 0;
        EXPECT_TRUE(nt::native_selected(got.c.params));
        ASSERT_EQ(nt::run_matmul(got.c), status_t::success);
        EXPECT_EQ(std::memcmp(got.dst.get(), want.dst.get(), got.dst.bytes), 0);
    }
}

TEST(NativePrepack, EnvAlgo3SelectsNativePrepackBeforeAnyMatmul) {
    const kind_t k {"bf16", kBf16, kBf16};
    if (!served_here(k)) GTEST_SKIP() << "needs AVX512-BF16";
    nt::expect_in_child({{"ZENDNNL_MATMUL_ALGO", "3"}}, [] {
        constexpr int K = 200, N = 100;
        reorder::reorder_params_t rp;
        rp.is_prepack = true;
        rp.prepack.wei_dtype = kBf16;
        rp.prepack.src_dtype = kBf16;
        rp.prepack.K = K;
        rp.prepack.N = N;
        rp.prepack.ldb = N;
        if (rp.prepack.algo != matmul_algo_t::aocl_dlp_blocked) return 1;
        return reorder::weight_prepack_size(rp)
                        == nat::native_packed_bytes(kBf16, K, N, kPackNr)
                ? 0
                : 2;
    }, "ZENDNNL_MATMUL_ALGO=3 selects prepack before matmul");
}

TEST(NativePrepack, PrepackRefusesWhatTheLayoutDoes) {
    const kind_t k {"bf16", kBf16, kBf16};
    if (!served_here(k)) GTEST_SKIP() << "needs AVX512-BF16";
    const int K = 64, N = 64;
    reorder::reorder_params_t rp = prepack_of(k, K, N, false);
    ASSERT_GT(reorder::weight_prepack_size(rp), 0u);

    reorder::reorder_params_t bad = rp;
    bad.prepack.wei_dtype = kS32;
    EXPECT_EQ(reorder::weight_prepack_size(bad), 0u) << "an s32 weight";

    bad = rp;
    bad.prepack.pack_nr = 64;
    EXPECT_EQ(reorder::weight_prepack_size(bad), 0u) << "pack_nr 64";

    bad = rp;
    bad.prepack.interleave_split_halves = true;
    EXPECT_EQ(reorder::weight_prepack_size(bad), 0u)
            << "split-halves interleave";

    bad = rp;
    bad.prepack.ldb = N - 1;
    EXPECT_EQ(reorder::weight_prepack_size(bad), 0u) << "ldb below the row";

    bad = rp;
    bad.prepack.K = 0;
    EXPECT_EQ(reorder::weight_prepack_size(bad), 0u) << "K of 0";
}

} // namespace
