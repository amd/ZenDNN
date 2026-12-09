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
#include "common/platform_info.hpp"
#include "gtest_utils.hpp"
#include "lowoha_operators/matmul/lowoha_matmul.hpp"
#include "lowoha_operators/matmul/lowoha_matmul_utils.hpp"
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
    rp.prepack.format_tag.format
            = zendnnl::lowoha::packed_format::native_brgemm;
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

TEST(NativePrepack, AnyFormatIsResolvedWithoutMutatingInputTag) {
    constexpr int K = 64, N = 96;
    const zendnnl::lowoha::reorder_format_tag any {
            zendnnl::lowoha::packed_format::any};
    struct automatic_t {
        data_type_t wei, src;
    };
    for (const automatic_t c : {automatic_t {kBf16, kBf16}, {kF32, kF32},
                 {kF16, kF16}, {kS8, kU8}, {kS4, kS8}}) {
        SCOPED_TRACE(static_cast<int>(c.wei));
        EXPECT_EQ(zendnnl::lowoha::resolve_packed_format(
                          zendnnl::lowoha::packed_format::any, c.wei, c.src),
                zendnnl::lowoha::packed_format::native_brgemm);
        EXPECT_EQ(nat::resolve_runtime_packed_format(
                          any, c.wei, c.src, matmul_algo_t::none, false),
                zendnnl::lowoha::packed_format::aocl_dlp);
        EXPECT_EQ(nat::resolve_runtime_packed_format(
                          any, c.wei, c.src, matmul_algo_t::none, true),
                zendnnl::lowoha::packed_format::native_brgemm);
    }
    for (const data_type_t wei : {kS4, data_type_t::u4}) {
        EXPECT_EQ(zendnnl::lowoha::resolve_packed_format(
                          zendnnl::lowoha::packed_format::any, wei, kBf16),
                zendnnl::lowoha::packed_format::aocl_dlp);
        EXPECT_EQ(nat::resolve_runtime_packed_format(
                          any, wei, kBf16, matmul_algo_t::none, true),
                zendnnl::lowoha::packed_format::aocl_dlp);
    }
    EXPECT_EQ(nat::resolve_runtime_packed_format(any, kBf16, kBf16,
                      matmul_algo_t::native_brgemm_blocked, false),
            zendnnl::lowoha::packed_format::native_brgemm);
    const zendnnl::lowoha::reorder_format_tag explicit_native {
            zendnnl::lowoha::packed_format::native_brgemm};
    EXPECT_EQ(nat::resolve_runtime_packed_format(explicit_native, kBf16, kBf16,
                      matmul_algo_t::none, false),
            zendnnl::lowoha::packed_format::native_brgemm);
    const zendnnl::lowoha::reorder_format_tag explicit_aocl {
            zendnnl::lowoha::packed_format::aocl_dlp};
    EXPECT_EQ(nat::resolve_runtime_packed_format(explicit_aocl, kF32, kF32,
                      matmul_algo_t::native_brgemm_blocked, true),
            zendnnl::lowoha::packed_format::aocl_dlp);

    // The dtype-only overloads remain source-compatible for existing callers.
    EXPECT_EQ(nat::resolve_runtime_packed_format(
                      any, kBf16, matmul_algo_t::none, false, false),
            zendnnl::lowoha::packed_format::aocl_dlp);
    EXPECT_EQ(nat::resolve_runtime_packed_format(
                      any, kBf16, matmul_algo_t::none, true, false),
            zendnnl::lowoha::packed_format::native_brgemm);
    EXPECT_EQ(nat::resolve_runtime_packed_format(any, kBf16,
                      matmul_algo_t::native_brgemm_blocked, false, false),
            zendnnl::lowoha::packed_format::native_brgemm);
    EXPECT_EQ(nat::resolve_runtime_packed_format(explicit_native, kBf16,
                      matmul_algo_t::none, false, false),
            zendnnl::lowoha::packed_format::native_brgemm);
    EXPECT_EQ(nat::resolve_runtime_packed_format(
                      any, kS8, matmul_algo_t::none, true, false),
            zendnnl::lowoha::packed_format::aocl_dlp);
    EXPECT_EQ(nat::resolve_runtime_packed_format(
                      any, kS8, matmul_algo_t::none, false, true),
            zendnnl::lowoha::packed_format::native_brgemm);

    for (const data_type_t dt :
            {kBf16, kF32, data_type_t::f16, kS8, kS4, data_type_t::u4}) {
        EXPECT_EQ(zendnnl::lowoha::resolve_packed_format(
                          zendnnl::lowoha::packed_format::any, dt),
                zendnnl::lowoha::packed_format::native_brgemm);
    }

    reorder::reorder_params_t bf16;
    bf16.is_prepack = true;
    bf16.prepack.wei_dtype = kBf16;
    bf16.prepack.src_dtype = kBf16;
    bf16.prepack.K = K;
    bf16.prepack.N = N;
    bf16.prepack.ldb = N;
    EXPECT_EQ(bf16.prepack.format_tag.format,
            zendnnl::lowoha::packed_format::any);
    reorder::reorder_params_t expected_bf16 = bf16;
    expected_bf16.prepack.format_tag.format = nat::native_bf16_isa()
            ? zendnnl::lowoha::packed_format::native_brgemm
            : zendnnl::lowoha::packed_format::aocl_dlp;
    EXPECT_EQ(reorder::weight_prepack_size(bf16),
            reorder::weight_prepack_size(expected_bf16));
    EXPECT_EQ(bf16.prepack.format_tag.format,
            zendnnl::lowoha::packed_format::any);

    reorder::reorder_params_t f32 = bf16;
    f32.prepack.format_tag = {};
    f32.prepack.wei_dtype = kF32;
    f32.prepack.src_dtype = kF32;
    reorder::reorder_params_t expected_f32 = f32;
    expected_f32.prepack.format_tag.format = nat::native_default_isa(kF32)
            ? zendnnl::lowoha::packed_format::native_brgemm
            : zendnnl::lowoha::packed_format::aocl_dlp;
    EXPECT_EQ(reorder::weight_prepack_size(f32),
            reorder::weight_prepack_size(expected_f32));
    EXPECT_EQ(
            f32.prepack.format_tag.format, zendnnl::lowoha::packed_format::any);
}

TEST(NativePrepack, CustomInterleaveRequiresMatchingPhysicalTag) {
    constexpr int K = 64, N = 64;
    reorder::reorder_params_t rp;
    rp.is_prepack = true;
    rp.prepack.format_tag.format
            = zendnnl::lowoha::packed_format::moe_custom_kernel;
    rp.prepack.wei_dtype = kBf16;
    rp.prepack.src_dtype = kBf16;
    rp.prepack.K = K;
    rp.prepack.N = N;
    rp.prepack.ldb = N;
    EXPECT_GT(reorder::weight_prepack_size(rp), 0u);

    rp.prepack.interleave_split_halves = true;
    EXPECT_EQ(reorder::weight_prepack_size(rp), 0u);

    rp.prepack.format_tag.format
            = zendnnl::lowoha::packed_format::moe_custom_kernel_split_halves;
    EXPECT_GT(reorder::weight_prepack_size(rp), 0u);

    rp.prepack.interleave_split_halves = false;
    EXPECT_EQ(reorder::weight_prepack_size(rp), 0u);
}

TEST(NativePrepack, ExplicitNativeFormatPacksSymmetricS8) {
    const kind_t k {"s8 x s8", kS8, kS8};
    if (!served_here(k)) GTEST_SKIP() << "needs AVX512-VNNI";
    constexpr int K = 64, N = 96, group = 32;
    const nt::buffer_t raw = raw_weight(k, K, N, false, 41900);
    const nt::algo_pin_t pin(matmul_algo_t::native_brgemm_blocked);

    reorder::reorder_params_t converted;
    converted.is_prepack = true;
    converted.prepack.format_tag.format
            = zendnnl::lowoha::packed_format::native_brgemm;
    converted.prepack.wei_dtype = kS8;
    converted.prepack.src_dtype = kBf16;
    converted.prepack.K = K;
    converted.prepack.N = N;
    converted.prepack.ldb = N;
    converted.prepack.sym_group_size = group;

    reorder::reorder_params_t explicit_native = converted;
    explicit_native.prepack.format_tag.format
            = zendnnl::lowoha::packed_format::native_brgemm;
    explicit_native.prepack.src_dtype = kS8;

    const size_t bytes = reorder::weight_prepack_size(converted);
    ASSERT_GT(bytes, 0u);
    EXPECT_EQ(converted.prepack.format_tag.format,
            zendnnl::lowoha::packed_format::native_brgemm);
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
    params.reorder_format = converted.prepack.format_tag;
    ASSERT_EQ(mm::matmul_direct('r', false, false, M, N, K, 1.0f, src.get(), K,
                      got.get(), N, nullptr, 0.0f, actual.get(), N, true, batch,
                      params),
            status_t::success);
    EXPECT_EQ(std::memcmp(actual.get(), expected.get(), actual.bytes), 0)
            << "the ALGO-3 reader did not recognize the normalized native "
               "prepack";
}

TEST(NativePrepack, DefaultInt4WoqPackAndKernelUseAocl) {
#if !ZENDNNL_DEPENDS_AOCLDLP
    GTEST_SKIP() << "WOQ prepack needs AOCL-DLP";
#else
    constexpr int M = 4, K = 64, N = 64;
    const nt::algo_pin_t pin(matmul_algo_t::none);
    uint32_t seed = 41910;
    for (const data_type_t wei_dt : {kS4, data_type_t::u4}) {
        SCOPED_TRACE(wei_dt == kS4 ? "s4" : "u4");
        nt::buffer_t raw = nt::random_buffer(
                kU8, static_cast<size_t>(K) * N / 2, seed += 4, 0, 255);
        reorder::reorder_params_t rp;
        rp.is_prepack = true;
        rp.prepack.wei_dtype = wei_dt;
        rp.prepack.src_dtype = kBf16;
        rp.prepack.K = K;
        rp.prepack.N = N;
        rp.prepack.ldb = N;
        rp.prepack.sym_group_size = 3; // Accepted and ignored for A16W4 WOQ.
        const size_t bytes = reorder::weight_prepack_size(rp);
        ASSERT_GT(bytes, 0u);
        EXPECT_EQ(rp.prepack.format_tag.format,
                zendnnl::lowoha::packed_format::any);
        nt::buffer_t packed = nt::make_buffer(bytes);
        ASSERT_EQ(reorder::reorder_direct(raw.get(), packed.get(), rp),
                status_t::success);
        std::vector<uint8_t> packed_before(bytes);
        std::memcpy(packed_before.data(), packed.get(), bytes);

        reorder::reorder_params_t aocl_rp = rp;
        aocl_rp.prepack.format_tag.format
                = zendnnl::lowoha::packed_format::aocl_dlp;
        const size_t aocl_bytes = reorder::weight_prepack_size(aocl_rp);
        ASSERT_GT(aocl_bytes, 0u);
        ASSERT_EQ(bytes, aocl_bytes);
        nt::buffer_t aocl_packed = nt::make_buffer(aocl_bytes);
        ASSERT_EQ(
                reorder::reorder_direct(raw.get(), aocl_packed.get(), aocl_rp),
                status_t::success);
        EXPECT_EQ(std::memcmp(packed.get(), aocl_packed.get(), bytes), 0);
        reorder::reorder_params_t inverse = aocl_rp;
        inverse.is_prepack = false;
        inverse.is_unreorder = true;
        const size_t plain_bytes = reorder::weight_unreorder_size(inverse);
        ASSERT_EQ(plain_bytes, raw.bytes);
        nt::buffer_t plain = nt::make_buffer(plain_bytes);
        ASSERT_EQ(reorder::reorder_direct(
                          aocl_packed.get(), plain.get(), inverse),
                status_t::success);
        EXPECT_EQ(std::memcmp(plain.get(), raw.get(), raw.bytes), 0);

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
        call.wei = aocl_packed.get();
        call.dst = expected.get();
        call.is_weights_const = true;
        call.params.dtypes.src = kBf16;
        call.params.dtypes.wei = wei_dt;
        call.params.dtypes.dst = kF32;
        call.params.mem_format_b = 'r';
        call.params.reorder_format = aocl_rp.prepack.format_tag;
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
        call.wei = packed.get();
        call.params.reorder_format = rp.prepack.format_tag;
        call.params.lowoha_algo = matmul_algo_t::none;
        EXPECT_EQ(mm::prepacked_weight_format(call.params),
                zendnnl::lowoha::packed_format::aocl_dlp);
        std::memset(got.get(), 0, got.bytes);
        call.dst = got.get();
        ASSERT_EQ(nt::run_matmul(call), status_t::success);
        EXPECT_EQ(std::memcmp(got.get(), expected.get(), got.bytes), 0);

        call.params.lowoha_algo = matmul_algo_t::native_brgemm_blocked;
        std::vector<uint8_t> before(got.bytes, 0xA5);
        std::memcpy(got.get(), before.data(), got.bytes);
        EXPECT_EQ(nt::run_matmul(call), status_t::failure);
        EXPECT_EQ(std::memcmp(got.get(), before.data(), got.bytes), 0);
        EXPECT_EQ(std::memcmp(packed.get(), packed_before.data(), bytes), 0);
    }
#endif
}

TEST(NativePrepack, BatchedWoqNativePrepackFallsBackToAocl) {
#if !ZENDNNL_DEPENDS_AOCLDLP
    GTEST_SKIP() << "WOQ fallback needs AOCL-DLP";
#else
    constexpr int B = 2, M = 3, K = 64, N = 64;
    mm::clear_matmul_weight_caches();
    uint32_t seed = 41918;
    for (const data_type_t wei_dt : {kS4, data_type_t::u4}) {
        SCOPED_TRACE(wei_dt == kS4 ? "s4" : "u4");
        nt::buffer_t raw = nt::random_buffer(
                kU8, static_cast<size_t>(K) * N / 2, seed += 4, 0, 255);

        reorder::reorder_params_t native_rp;
        native_rp.is_prepack = true;
        native_rp.prepack.format_tag.format
                = zendnnl::lowoha::packed_format::native_brgemm;
        native_rp.prepack.wei_dtype = wei_dt;
        native_rp.prepack.src_dtype = kBf16;
        native_rp.prepack.K = K;
        native_rp.prepack.N = N;
        native_rp.prepack.ldb = N;
        const size_t native_bytes = reorder::weight_prepack_size(native_rp);
        ASSERT_GT(native_bytes, 0u);
        nt::buffer_t native_packed = nt::make_buffer(native_bytes);
        ASSERT_EQ(reorder::reorder_direct(
                          raw.get(), native_packed.get(), native_rp),
                status_t::success);

        reorder::reorder_params_t aocl_rp = native_rp;
        aocl_rp.prepack.format_tag.format
                = zendnnl::lowoha::packed_format::aocl_dlp;
        const size_t aocl_bytes = reorder::weight_prepack_size(aocl_rp);
        ASSERT_GT(aocl_bytes, 0u);
        nt::buffer_t aocl_packed = nt::make_buffer(aocl_bytes);
        ASSERT_EQ(
                reorder::reorder_direct(raw.get(), aocl_packed.get(), aocl_rp),
                status_t::success);

        nt::buffer_t src = nt::random_buffer(
                kBf16, static_cast<size_t>(B) * M * K, seed + 1, -1.0f, 1.0f);
        nt::buffer_t expected = nt::make_buffer(
                static_cast<size_t>(B) * M * N * sizeof(float));
        nt::buffer_t got = nt::make_buffer(expected.bytes);
        std::vector<float> scales(static_cast<size_t>(2) * N, 0.25f);
        int8_t zp = 8;
        mm::matmul_params params;
        params.dtypes.src = kBf16;
        params.dtypes.wei = wei_dt;
        params.dtypes.dst = kF32;
        params.mem_format_b = 'r';
        params.reorder_format = aocl_rp.prepack.format_tag;
        params.lowoha_algo = matmul_algo_t::aocl_dlp_blocked;
        params.quant_params.wei_scale.buff = scales.data();
        params.quant_params.wei_scale.dt = kF32;
        params.quant_params.wei_scale.dims = {2, N};
        if (wei_dt == data_type_t::u4) {
            params.quant_params.wei_zp.buff = &zp;
            params.quant_params.wei_zp.dt = kS8;
            params.quant_params.wei_zp.dims = {1};
        }
        mm::matmul_batch_params_t batch;
        batch.Batch_A = B;
        batch.Batch_B = 1;
        ASSERT_EQ(mm::matmul_direct('r', false, false, M, N, K, 1.0f, src.get(),
                          K, aocl_packed.get(), N, nullptr, 0.0f,
                          expected.get(), N, true, batch, params),
                status_t::success);

        params.reorder_format = native_rp.prepack.format_tag;
        params.lowoha_algo = matmul_algo_t::none;
        ASSERT_EQ(mm::matmul_direct('r', false, false, M, N, K, 1.0f, src.get(),
                          K, native_packed.get(), N, nullptr, 0.0f, got.get(),
                          N, true, batch, params),
                status_t::success);
        EXPECT_EQ(std::memcmp(got.get(), expected.get(), got.bytes), 0);
    }
    mm::clear_matmul_weight_caches();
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
    rp.prepack.format_tag.format = zendnnl::lowoha::packed_format::aocl_dlp;
    const nt::algo_pin_t pin(matmul_algo_t::none);
    const size_t packed_bytes = reorder::weight_prepack_size(rp);
    ASSERT_GT(packed_bytes, 0u);
    EXPECT_EQ(rp.prepack.format_tag.format,
            zendnnl::lowoha::packed_format::aocl_dlp);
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
                    want.c.params.lowoha_algo
                            = matmul_algo_t::native_brgemm_blocked;
                    want.c.params.mem_format_b = 'n';
                    want.c.params.weight_cache_type = 0;
                    op_t got(k, packed.get(), M, N, K, transB, seed + 2);
                    got.c.params.lowoha_algo
                            = matmul_algo_t::native_brgemm_blocked;
                    got.c.params.mem_format_b = 'r';
                    got.c.params.reorder_format.format
                            = zendnnl::lowoha::packed_format::native_brgemm;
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
        op->c.params.lowoha_algo = matmul_algo_t::native_brgemm_blocked;
        op->c.params.quant_params.src_zp.buff = &op->src_zp;
        op->c.params.quant_params.src_zp.dt = kS32;
        op->c.params.quant_params.src_zp.dims = {1, 1};
        op->c.params.weight_cache_type = 0;
    }
    got.c.params.mem_format_b = 'r';
    got.c.params.reorder_format.format
            = zendnnl::lowoha::packed_format::native_brgemm;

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
    want.c.params.lowoha_algo = matmul_algo_t::native_brgemm_blocked;
    want.c.params.weight_cache_type = 0;
    ASSERT_EQ(nt::run_matmul(want.c), status_t::success);

    op_t got(k, packed.get(), M, N, K, false, 42504);
    got.c.params.mem_format_b = 'r';
    got.c.params.reorder_format.format
            = zendnnl::lowoha::packed_format::native_brgemm;
    got.c.params.lowoha_algo = matmul_algo_t::native_brgemm_blocked;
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

TEST(NativePrepack, UnsupportedNativePrepackCallFailsClosed) {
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
            op_t got(kind, packed.get(), M, N, K, false, 42604);
            got.c.params.quant_params.wei_zp.buff = &wei_zp;
            got.c.params.quant_params.wei_zp.dt = kS32;
            got.c.params.quant_params.wei_zp.dims = {1};
            got.c.params.mem_format_b = 'r';
            got.c.params.reorder_format.format
                    = zendnnl::lowoha::packed_format::native_brgemm;
            got.c.params.weight_cache_type = wc;
            if (!process_selection)
                got.c.params.lowoha_algo = matmul_algo_t::native_brgemm_blocked;

            for (int call = 0; call < 2; ++call) {
                std::memset(got.dst.get(), 0xA5, got.dst.bytes);
                std::vector<uint8_t> dst_before(got.dst.bytes);
                std::memcpy(dst_before.data(), got.dst.get(), got.dst.bytes);
                EXPECT_EQ(nt::run_matmul(got.c), status_t::unimplemented);
                EXPECT_EQ(std::memcmp(got.dst.get(), dst_before.data(),
                                  got.dst.bytes),
                        0);
                EXPECT_EQ(
                        std::memcmp(packed.get(), packed_before.data(), bytes),
                        0);
            }
        }
}

TEST(NativePrepack, DefaultAnyInt8PrepackRefusalIsUnimplemented) {
    const kind_t kind {"s8 x u8", kS8, kU8};
    if (!served_here(kind)) GTEST_SKIP() << "needs AVX512-VNNI";
    const nt::algo_pin_t pin(matmul_algo_t::none);
    constexpr int M = 7, N = 64, K = 200;
    const nt::buffer_t raw = raw_weight(kind, K, N, false, 42610);
    reorder::reorder_params_t rp = prepack_of(kind, K, N, false);
    rp.prepack.format_tag.format = zendnnl::lowoha::packed_format::any;
    const size_t bytes = reorder::weight_prepack_size(rp);
    ASSERT_EQ(bytes, nat::native_packed_bytes(kS8, K, N, kPackNr));
    nt::buffer_t packed = nt::make_buffer(bytes);
    ASSERT_EQ(reorder::reorder_direct(raw.get(), packed.get(), rp),
            status_t::success);
    EXPECT_EQ(
            rp.prepack.format_tag.format, zendnnl::lowoha::packed_format::any);

    op_t call(kind, packed.get(), M, N, K, false, 42614);
    int32_t wei_zp = 2;
    call.c.params.quant_params.wei_zp.buff = &wei_zp;
    call.c.params.quant_params.wei_zp.dt = kS32;
    call.c.params.quant_params.wei_zp.dims = {1};
    call.c.params.mem_format_b = 'r';
    call.c.params.reorder_format = rp.prepack.format_tag;
    call.c.params.weight_cache_type = 1;
    EXPECT_EQ(mm::prepacked_weight_format(call.c.params),
            zendnnl::lowoha::packed_format::native_brgemm);
    EXPECT_TRUE(nt::native_selected(call.c.params));

    std::memset(call.dst.get(), 0xA5, call.dst.bytes);
    std::vector<uint8_t> dst_before(call.dst.bytes);
    std::memcpy(dst_before.data(), call.dst.get(), call.dst.bytes);
    EXPECT_EQ(nt::run_matmul(call.c), status_t::unimplemented);
    EXPECT_EQ(
            std::memcmp(call.dst.get(), dst_before.data(), call.dst.bytes), 0);
}

TEST(NativePrepack, ExplicitNativeWoqFallbackAoclCacheHitsAndClears) {
#if !ZENDNNL_DEPENDS_AOCLDLP
    GTEST_SKIP() << "fallback cache needs AOCL-DLP";
#else
    const WeightCacheGuard cache(1);
    const nt::algo_pin_t pin(matmul_algo_t::none);
    if (!nat::native_default_isa(kS4))
        GTEST_SKIP() << "explicit INT4 native prepack needs AVX512-VNNI";
    constexpr int K = 64, N = 64;
    uint32_t seed = 42620;
    for (const data_type_t wei_dt : {kS4, data_type_t::u4}) {
        SCOPED_TRACE(wei_dt == kS4 ? "S4" : "U4");
        const nt::buffer_t raw = nt::random_buffer(
                kU8, static_cast<size_t>(K) * N / 2, seed += 4, 0, 255);
        reorder::reorder_params_t rp;
        rp.is_prepack = true;
        rp.prepack.wei_dtype = wei_dt;
        rp.prepack.src_dtype = kBf16;
        rp.prepack.K = K;
        rp.prepack.N = N;
        rp.prepack.ldb = N;
        rp.prepack.sym_group_size = 3; // Accepted and ignored for A16W4 WOQ.
        rp.prepack.format_tag.format
                = zendnnl::lowoha::packed_format::native_brgemm;
        const size_t bytes = reorder::weight_prepack_size(rp);
        ASSERT_GT(bytes, 0u);
        EXPECT_EQ(rp.prepack.format_tag.format,
                zendnnl::lowoha::packed_format::native_brgemm);
        nt::buffer_t packed = nt::make_buffer(bytes);
        ASSERT_EQ(reorder::reorder_direct(raw.get(), packed.get(), rp),
                status_t::success);

        mm::matmul_params params;
        params.dtypes.src = kBf16;
        params.dtypes.wei = wei_dt;
        params.dtypes.dst = kF32;
        params.weight_cache_type = 1;
        mm::clear_native_aocl_weight_cache();
        std::shared_ptr<void> first, second, after_group_clear,
                after_native_clear;
        bool hit = true;
        ASSERT_EQ(mm::get_or_cache_native_aocl_weight(packed.get(), K, N, N,
                          false, /*num_threads=*/1, params,
                          /*is_weights_const=*/true, first, &hit),
                status_t::success);
        EXPECT_FALSE(hit);
        ASSERT_EQ(mm::get_or_cache_native_aocl_weight(packed.get(), K, N, N,
                          false, /*num_threads=*/1, params,
                          /*is_weights_const=*/true, second, &hit),
                status_t::success);
        EXPECT_TRUE(hit);
        EXPECT_EQ(first.get(), second.get());

        mm::clear_grp_matmul_weight_caches();
        ASSERT_EQ(mm::get_or_cache_native_aocl_weight(packed.get(), K, N, N,
                          false, /*num_threads=*/1, params,
                          /*is_weights_const=*/true, after_group_clear, &hit),
                status_t::success);
        EXPECT_TRUE(hit);
        EXPECT_EQ(first.get(), after_group_clear.get());

        mm::clear_matmul_native_weight_caches();
        ASSERT_EQ(mm::get_or_cache_native_aocl_weight(packed.get(), K, N, N,
                          false, /*num_threads=*/1, params,
                          /*is_weights_const=*/true, after_native_clear, &hit),
                status_t::success);
        EXPECT_FALSE(hit);
        mm::clear_matmul_native_weight_caches();
    }
#endif
}

TEST(NativePrepack, NonWoqNativeToAoclDerivationIsRejected) {
#if !ZENDNNL_DEPENDS_AOCLDLP
    GTEST_SKIP() << "needs AOCL-DLP";
#else
    if (!nat::native_base_isa()) GTEST_SKIP() << "needs AVX-512";
    constexpr int K = 64, N = 64, group = 32;
    uint32_t seed = 42590;
    for (const bool w4a8 : {false, true}) {
        SCOPED_TRACE(w4a8 ? "s8xs4-grouped" : "u8xs8-static");
        const data_type_t wei_dt = w4a8 ? kS4 : kS8;
        const data_type_t src_dt = w4a8 ? kS8 : kU8;
        const size_t raw_bytes = static_cast<size_t>(K) * N / (w4a8 ? 2 : 1);
        nt::buffer_t raw = nt::random_buffer(kU8, raw_bytes, seed += 4, 0, 255);

        reorder::reorder_params_t native_rp;
        native_rp.is_prepack = true;
        native_rp.num_threads = 1;
        native_rp.prepack.format_tag.format
                = zendnnl::lowoha::packed_format::native_brgemm;
        native_rp.prepack.wei_dtype = wei_dt;
        native_rp.prepack.src_dtype = src_dt;
        native_rp.prepack.K = K;
        native_rp.prepack.N = N;
        native_rp.prepack.ldb = N;
        const size_t native_bytes = reorder::weight_prepack_size(native_rp);
        ASSERT_GT(native_bytes, 0u);
        nt::buffer_t native_packed = nt::make_buffer(native_bytes);
        ASSERT_EQ(reorder::reorder_direct(
                          raw.get(), native_packed.get(), native_rp),
                status_t::success);

        mm::matmul_params params;
        params.dtypes.src = src_dt;
        params.dtypes.wei = wei_dt;
        params.dtypes.dst = kF32;
        params.dtypes.compute = w4a8 ? kS8 : data_type_t::none;
        params.weight_cache_type = 1;
        std::vector<float> wei_scale(
                static_cast<size_t>(w4a8 ? K / group : 1) * N, 1.0f);
        if (w4a8) {
            params.quant_params.wei_scale.buff = wei_scale.data();
            params.quant_params.wei_scale.dt = kF32;
            params.quant_params.wei_scale.dims = {K / group, N};
        }
        params.mem_format_b = 'r';
        params.reorder_format = native_rp.prepack.format_tag;

        std::shared_ptr<void> derived;
        ASSERT_EQ(mm::get_or_cache_native_aocl_weight(native_packed.get(), K, N,
                          N, false, 1, params, true, derived),
                status_t::unimplemented);
        EXPECT_FALSE(derived);
        mm::clear_native_aocl_weight_cache();
    }
#endif
}

TEST(NativePrepack, BatchedNativePrepackUsesNativeFormatRoute) {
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
    };
    for (const selection_t &selection : selections) {
        SCOPED_TRACE(selection.name);
        const nt::algo_pin_t pin(selection.process);
        nt::buffer_t got = nt::make_buffer(expected.bytes);
        mm::matmul_params params = baseline;
        params.mem_format_b = 'r';
        params.reorder_format = rp.prepack.format_tag;
        params.lowoha_algo = selection.per_call;
        ASSERT_EQ(mm::matmul_direct('r', false, false, M, N, K, 1.0f, src.get(),
                          K, packed.get(), N, nullptr, 0.0f, got.get(), N, true,
                          batch, params),
                status_t::success);
        EXPECT_TRUE(nt::within_band(
                got.get(), N, expected.get(), N, kF32, B * M, N, 1e-2f, 4e-2f));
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
        params.reorder_format = rp.prepack.format_tag;
        params.lowoha_algo = selection.per_call;
        params.wei_buffer_capacity_bytes = bytes;
        EXPECT_EQ(mm::matmul_direct('r', false, false, M, N, K, 1.0f, src.get(),
                          K, packed.get(), N, nullptr, 0.0f, got.get(), N, true,
                          batch, params),
                status_t::failure);
        EXPECT_EQ(std::memcmp(got.get(), before.data(), got.bytes), 0);
        EXPECT_EQ(std::memcmp(packed.get(), packed_before.data(), bytes), 0);
        mm::clear_matmul_weight_caches();
    }
#endif
}

TEST(NativePrepack, AoclTaggedBmmIgnoresNativeBmmPolicy) {
#if !ZENDNNL_DEPENDS_AOCLDLP
    GTEST_SKIP() << "needs AOCL-DLP";
#else
    const kind_t kind {"bf16", kBf16, kBf16};
    if (!served_here(kind)) GTEST_SKIP() << "needs AVX512-BF16";
    constexpr int B = 3, M = 4, N = 64, K = 64;
    const nt::buffer_t raw = raw_weight(kind, K, N, false, 42648);
    reorder::reorder_params_t rp = prepack_of(kind, K, N, false);
    rp.prepack.format_tag.format = zendnnl::lowoha::packed_format::aocl_dlp;
    const size_t bytes = reorder::weight_prepack_size(rp);
    ASSERT_GT(bytes, 0u);
    nt::buffer_t packed = nt::make_buffer(bytes);
    ASSERT_EQ(reorder::reorder_direct(raw.get(), packed.get(), rp),
            status_t::success);

    const nt::buffer_t src = nt::random_buffer(
            kBf16, static_cast<size_t>(B) * M * K, 42652, -1.0f, 1.0f);
    nt::buffer_t expected
            = nt::make_buffer(static_cast<size_t>(B) * M * N * sizeof(float));
    nt::buffer_t got = nt::make_buffer(expected.bytes);
    mm::matmul_batch_params_t batch;
    batch.Batch_A = B;
    batch.Batch_B = 1;
    mm::matmul_params params;
    params.dtypes.src = kBf16;
    params.dtypes.wei = kBf16;
    params.dtypes.dst = kF32;
    params.lowoha_algo = matmul_algo_t::aocl_dlp_blocked;
    ASSERT_EQ(mm::matmul_direct('r', false, false, M, N, K, 1.0f, src.get(), K,
                      raw.get(), N, nullptr, 0.0f, expected.get(), N, true,
                      batch, params),
            status_t::success);

    params.mem_format_b = 'r';
    params.reorder_format = rp.prepack.format_tag;
    params.lowoha_algo = matmul_algo_t::none;
    const nt::algo_pin_t pin(matmul_algo_t::native_brgemm_blocked);
    ASSERT_EQ(mm::matmul_direct('r', false, false, M, N, K, 1.0f, src.get(), K,
                      packed.get(), N, nullptr, 0.0f, got.get(), N, true, batch,
                      params),
            status_t::success);
    EXPECT_TRUE(nt::within_band(
            got.get(), N, expected.get(), N, kF32, B * M, N, 1e-2f, 4e-2f));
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
            {matmul_algo_t::none, matmul_algo_t::native_brgemm_blocked})
        for (const refusal_case_t &rc : cases) {
            const nt::algo_pin_t pin(provenance == matmul_algo_t::none
                            ? matmul_algo_t::native_brgemm_blocked
                            : matmul_algo_t::none);
            SCOPED_TRACE(std::string(rc.name) + ", provenance="
                    + std::to_string(static_cast<int>(provenance)));
            op_t call(k, packed.get(), M, N, K, false, 42704);
            call.c.params.mem_format_b = 'r';
            call.c.params.reorder_format.format
                    = zendnnl::lowoha::packed_format::native_brgemm;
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

TEST(NativePrepack, NativeFormatRequiresMatchingBlockedAlgorithm) {
    const kind_t k {"bf16", kBf16, kBf16};
    if (!served_here(k)) GTEST_SKIP() << "needs AVX512-BF16";
    const nt::algo_pin_t default_algo(matmul_algo_t::none);
    const int M = 7, N = 100, K = 200;
    const nt::buffer_t raw = raw_weight(k, K, N, false, 43000);

    reorder::reorder_params_t rp;
    rp.is_prepack = true;
    rp.prepack.wei_dtype = kBf16;
    rp.prepack.src_dtype = kBf16;
    rp.prepack.K = K;
    rp.prepack.N = N;
    rp.prepack.ldb = N;
    EXPECT_EQ(
            rp.prepack.format_tag.format, zendnnl::lowoha::packed_format::any);
    const size_t bytes = reorder::weight_prepack_size(rp);
    ASSERT_EQ(bytes, nat::native_packed_bytes(kBf16, K, N, kPackNr));
    EXPECT_EQ(
            rp.prepack.format_tag.format, zendnnl::lowoha::packed_format::any);
    nt::buffer_t packed = nt::make_buffer(bytes);
    ASSERT_EQ(reorder::reorder_direct(raw.get(), packed.get(), rp),
            status_t::success);

    reorder::reorder_params_t explicit_aocl = rp;
    explicit_aocl.prepack.format_tag.format
            = zendnnl::lowoha::packed_format::aocl_dlp;
    {
        const nt::algo_pin_t pin(matmul_algo_t::native_brgemm_blocked);
        ASSERT_GT(reorder::weight_prepack_size(explicit_aocl), 0u);
        EXPECT_EQ(explicit_aocl.prepack.format_tag.format,
                zendnnl::lowoha::packed_format::aocl_dlp);
    }

    op_t want(k, raw.get(), M, N, K, false, 43004);
    want.c.params.lowoha_algo = matmul_algo_t::native_brgemm_blocked;
    want.c.params.weight_cache_type = 0;
    ASSERT_EQ(nt::run_matmul(want.c), status_t::success);

    {
        op_t got(k, packed.get(), M, N, K, false, 43004);
        got.c.params.mem_format_b = 'r';
        got.c.params.reorder_format = rp.prepack.format_tag;
        got.c.params.lowoha_algo = matmul_algo_t::native_brgemm_blocked;
        got.c.params.weight_cache_type = 0;
        EXPECT_TRUE(nt::native_selected(got.c.params));
        ASSERT_EQ(nt::run_matmul(got.c), status_t::success);
        EXPECT_EQ(std::memcmp(got.dst.get(), want.dst.get(), got.dst.bytes), 0);
    }

    for (const matmul_algo_t mismatched : {matmul_algo_t::dynamic_dispatch,
                 matmul_algo_t::aocl_dlp_blocked, matmul_algo_t::onednn_blocked,
                 matmul_algo_t::native_brgemm, matmul_algo_t::auto_tuner}) {
        SCOPED_TRACE(static_cast<int>(mismatched));
        op_t got(k, packed.get(), M, N, K, false, 43004);
        got.c.params.mem_format_b = 'r';
        got.c.params.reorder_format = rp.prepack.format_tag;
        got.c.params.lowoha_algo = mismatched;
        std::memset(got.dst.get(), 0xA5, got.dst.bytes);
        std::vector<uint8_t> before(got.dst.bytes);
        std::memcpy(before.data(), got.dst.get(), got.dst.bytes);
        EXPECT_EQ(nt::run_matmul(got.c), status_t::failure);
        EXPECT_EQ(std::memcmp(got.dst.get(), before.data(), got.dst.bytes), 0);
    }
}

TEST(NativePrepack, AnyPrepackFollowsSupportedMatmulEnvironment) {
    const kind_t k {"bf16", kBf16, kBf16};
    if (!served_here(k)) GTEST_SKIP() << "needs AVX512-BF16";
    struct env_case_t {
        const char *value;
        zendnnl::lowoha::packed_format format;
        data_type_t dtype;
    };
    for (const env_case_t &env_case :
            {env_case_t {"1", zendnnl::lowoha::packed_format::aocl_dlp, kBf16},
                    env_case_t {"3",
                            zendnnl::lowoha::packed_format::native_brgemm,
                            kF32},
                    env_case_t {"11",
                            zendnnl::lowoha::packed_format::moe_custom_kernel,
                            kBf16}}) {
        SCOPED_TRACE(env_case.value);
        nt::expect_in_child(
                {{"ZENDNNL_MATMUL_ALGO", env_case.value}}, [env_case] {
            constexpr int K = 200, N = 128;
            reorder::reorder_params_t rp;
            rp.is_prepack = true;
            rp.prepack.wei_dtype = env_case.dtype;
            rp.prepack.src_dtype = env_case.dtype;
            rp.prepack.K = K;
            rp.prepack.N = N;
            rp.prepack.ldb = N;
            if (rp.prepack.format_tag.format
                    != zendnnl::lowoha::packed_format::any)
                return 1;
            const size_t bytes = reorder::weight_prepack_size(rp);
            if (rp.prepack.format_tag.format
                    != zendnnl::lowoha::packed_format::any)
                return 2;
            reorder::reorder_params_t explicit_rp = rp;
            explicit_rp.prepack.format_tag.format = env_case.format;
            if (bytes == 0
                    || bytes != reorder::weight_prepack_size(explicit_rp))
                return 3;
            mm::matmul_params params;
            params.dtypes.src = env_case.dtype;
            params.dtypes.wei = env_case.dtype;
            params.dtypes.dst = kF32;
            params.mem_format_b = 'r';
            if (mm::prepacked_weight_format(params) != env_case.format)
                return 4;
            const bool native = mm::native::native_brgemm_selected(params);
            return native
                            == (env_case.format
                                    == zendnnl::lowoha::packed_format::
                                            native_brgemm)
                    ? 0
                    : 5;
        }, "any prepack and consumer must follow ZENDNNL_MATMUL_ALGO");
    }
}

TEST(NativePrepack, FirstSizeQueryInitializesEnvironmentBeforeResolvingFormat) {
    for (const std::pair<const char *, const char *> &env_case :
            {std::pair<const char *, const char *> {"1", "aocl_dlp"},
                    {"11", "moe_custom_kernel"}}) {
        SCOPED_TRACE(env_case.first);
        nt::expect_in_child(
                {{"ZENDNNL_MATMUL_ALGO", env_case.first},
                        {"ZENDNNL_GTEST_COLD_PREPACK_EXPECT", env_case.second}},
                [] { return 1; },
                "the first size query must initialize format policy");
    }
}

TEST(NativePrepack, ColdGroupedAnyTagSeesEnvironmentBeforeCompatibilityCheck) {
    nt::expect_in_child({{"ZENDNNL_MATMUL_ALGO", "1"},
                                {"ZENDNNL_GTEST_COLD_GROUP_AOCL", "1"}},
            [] { return 1; },
            "a cold grouped any tag must resolve after process initialization");
}

TEST(NativePrepack, DefaultMatmulSelectsSupportedNativeFamilies) {
    const nt::algo_pin_t pin(matmul_algo_t::none);
    mm::matmul_params params;
    params.dtypes.src = kBf16;
    params.dtypes.wei = kBf16;
    params.dtypes.dst = kF32;
    EXPECT_EQ(nt::native_selected(params), nat::native_bf16_isa());
    EXPECT_EQ(mm::native::native_brgemm_requested_algo(params, 1),
            nat::native_bf16_isa() ? matmul_algo_t::native_brgemm_blocked
                                   : matmul_algo_t::none);
    params.lowoha_algo = matmul_algo_t::dynamic_dispatch;
    EXPECT_FALSE(nt::native_selected(params));
    params.lowoha_algo = matmul_algo_t::none;

    params.dtypes.src = kF32;
    params.dtypes.wei = kF32;
    EXPECT_EQ(nt::native_selected(params), nat::native_default_isa(kF32));
    EXPECT_EQ(mm::native::native_brgemm_requested_algo(params, 1),
            nat::native_default_isa(kF32) ? matmul_algo_t::native_brgemm_blocked
                                          : matmul_algo_t::none);
    EXPECT_EQ(mm::native::native_brgemm_requested_algo(params, 2),
            matmul_algo_t::none)
            << "the implicit default remains single-MatMul only";

    params.dtypes.src = kF16;
    params.dtypes.wei = kF16;
    EXPECT_EQ(nt::native_selected(params), nat::native_default_isa(kF16));

    float src_scale = 0.125f, wei_scale = 0.25f;
    params.dtypes.src = kS8;
    params.dtypes.wei = kS4;
    params.dtypes.compute = kS8;
    params.quant_params.src_scale.buff = &src_scale;
    params.quant_params.src_scale.dt = kF32;
    params.quant_params.src_scale.dims = {1, 1};
    params.quant_params.wei_scale.buff = &wei_scale;
    params.quant_params.wei_scale.dt = kF32;
    params.quant_params.wei_scale.dims = {1, 1};
    EXPECT_EQ(nt::native_selected(params), nat::native_default_isa(kS4));
    params.quant_params.src_scale = {};
    EXPECT_EQ(nt::native_selected(params), nat::native_default_isa(kS4))
            << "static DA8W4 defaults its missing source scale after routing";

    params.dynamic_quant = false;
    params.dtypes.src = kBf16;
    EXPECT_FALSE(nt::native_selected(params))
            << "raw A16W4 remains on the existing WOQ route";
    params.dtypes.wei = data_type_t::u4;
    EXPECT_FALSE(nt::native_selected(params))
            << "U4 has native storage but no native compute family";

    params.quant_params = {};
    params.dtypes.src = kS8;
    params.dtypes.wei = kS8;
    params.dtypes.compute = data_type_t::none;
    EXPECT_EQ(nt::native_selected(params), nat::native_default_isa(kS8));
    EXPECT_EQ(mm::native::native_brgemm_requested_algo(params, 1),
            nat::native_default_isa(kS8) ? matmul_algo_t::native_brgemm_blocked
                                         : matmul_algo_t::none);
    params.dtypes.dst = kS32;
    EXPECT_FALSE(nt::native_selected(params))
            << "implicit INT8 keeps exact s32 accumulation on the main flow";
    params.dtypes.dst = kF32;
    params.dtypes.src = kU8;
    EXPECT_EQ(nt::native_selected(params), nat::native_default_isa(kS8));
    params.packing.pack_format_b = 1;
    EXPECT_FALSE(nt::native_selected(params))
            << "GGML Q8 remains on its normalization route";
    params.packing.pack_format_b = 0;
    params.dtypes.src = kBf16;
    params.dtypes.compute = kS8;
    params.dynamic_quant = true;
    EXPECT_EQ(nt::native_selected(params), nat::native_default_isa(kS8));
    params.dtypes.compute = kU8;
    EXPECT_EQ(nt::native_selected(params), nat::native_default_isa(kS8));
    params.dtypes.compute = data_type_t::none;
    EXPECT_FALSE(nt::native_selected(params));
    params.dtypes.compute = kS8;
    params.dynamic_quant = false;
    EXPECT_FALSE(nt::native_selected(params))
            << "an unquantized float source is not an INT8 native call";
}

TEST(NativePrepack, ExplicitAoclAndNewDefaultsPreserveSharedRawWeight) {
#if !ZENDNNL_DEPENDS_AOCLDLP
    GTEST_SKIP() << "shared raw test needs AOCL-DLP";
#else
    const nt::algo_pin_t pin(matmul_algo_t::none);
    constexpr int M = 4, K = 64, N = 64;
    const std::vector<kind_t> kinds {{"f32", kF32, kF32}, {"f16", kF16, kF16},
            {"s8 x u8", kS8, kU8}, {"s4 x s8", kS4, kS8}};
    uint32_t seed = 43004;
    for (const kind_t &kind : kinds) {
        if (!served_here(kind)) continue;
        if (kind.wei == kF16
                && !zendnnl::common::zendnnl_platform_info()
                            .get_avx512_f16_status())
            continue;
        SCOPED_TRACE(kind.name);
        mm::clear_matmul_weight_caches();
        const nt::buffer_t original = raw_weight(kind, K, N, false, seed += 4);
        nt::buffer_t shared = nt::make_buffer(original.bytes);
        std::memcpy(shared.get(), original.get(), original.bytes);

        op_t aocl(kind, shared.get(), M, N, K, false, seed + 1);
        aocl.c.params.lowoha_algo = matmul_algo_t::aocl_dlp_blocked;
        aocl.c.params.weight_cache_type = 2;
        ASSERT_EQ(nt::run_matmul(aocl.c), status_t::success);
        EXPECT_EQ(std::memcmp(shared.get(), original.get(), original.bytes), 0);
        EXPECT_FALSE(mm::weights_rewritten_in_place(shared.get()));
        EXPECT_FALSE(nat::native_weight_packed_in_place(
                shared.get(), original.bytes));

        op_t automatic(kind, shared.get(), M, N, K, false, seed + 1);
        automatic.c.params.weight_cache_type = 2;
        ASSERT_TRUE(nt::native_selected(automatic.c.params));
        ASSERT_EQ(nt::run_matmul(automatic.c), status_t::success);
        EXPECT_EQ(std::memcmp(shared.get(), original.get(), original.bytes), 0);
        EXPECT_FALSE(mm::weights_rewritten_in_place(shared.get()));
        EXPECT_FALSE(nat::native_weight_packed_in_place(
                shared.get(), original.bytes));
    }
    mm::clear_matmul_weight_caches();
#endif
}

TEST(NativePrepack, AoclFormatRequiresMatchingBlockedAlgorithm) {
#if !ZENDNNL_DEPENDS_AOCLDLP
    GTEST_SKIP() << "needs AOCL-DLP";
#else
    const kind_t k {"bf16", kBf16, kBf16};
    const nt::algo_pin_t process_native(matmul_algo_t::native_brgemm_blocked);
    constexpr int M = 4, K = 64, N = 64;
    const nt::buffer_t raw = raw_weight(k, K, N, false, 43020);
    reorder::reorder_params_t rp = prepack_of(k, K, N, false);
    rp.prepack.format_tag.format = zendnnl::lowoha::packed_format::aocl_dlp;
    const size_t bytes = reorder::weight_prepack_size(rp);
    ASSERT_GT(bytes, 0u);
    nt::buffer_t packed = nt::make_buffer(bytes);
    ASSERT_EQ(reorder::reorder_direct(raw.get(), packed.get(), rp),
            status_t::success);

    op_t want(k, raw.get(), M, N, K, false, 43024);
    want.c.params.lowoha_algo = matmul_algo_t::aocl_dlp_blocked;
    want.c.params.weight_cache_type = 0;
    ASSERT_EQ(nt::run_matmul(want.c), status_t::success);

    {
        op_t got(k, packed.get(), M, N, K, false, 43024);
        got.c.params.mem_format_b = 'r';
        got.c.params.reorder_format = rp.prepack.format_tag;
        got.c.params.lowoha_algo = matmul_algo_t::aocl_dlp_blocked;
        got.c.params.weight_cache_type = 0;
        EXPECT_FALSE(nt::native_selected(got.c.params));
        ASSERT_EQ(nt::run_matmul(got.c), status_t::success);
        EXPECT_EQ(std::memcmp(got.dst.get(), want.dst.get(), got.dst.bytes), 0);
    }

    for (const matmul_algo_t mismatched :
            {matmul_algo_t::dynamic_dispatch, matmul_algo_t::onednn_blocked,
                    matmul_algo_t::native_brgemm_blocked,
                    matmul_algo_t::aocl_dlp, matmul_algo_t::auto_tuner}) {
        SCOPED_TRACE(static_cast<int>(mismatched));
        op_t got(k, packed.get(), M, N, K, false, 43024);
        got.c.params.mem_format_b = 'r';
        got.c.params.reorder_format = rp.prepack.format_tag;
        got.c.params.lowoha_algo = mismatched;
        std::memset(got.dst.get(), 0xA5, got.dst.bytes);
        std::vector<uint8_t> before(got.dst.bytes);
        std::memcpy(before.data(), got.dst.get(), got.dst.bytes);
        EXPECT_EQ(nt::run_matmul(got.c), status_t::failure);
        EXPECT_EQ(std::memcmp(got.dst.get(), before.data(), got.dst.bytes), 0);
    }
#endif
}

TEST(NativePrepack, CapacityRejectsTruncatedNativeBuffer) {
    const kind_t k {"bf16", kBf16, kBf16};
    if (!served_here(k)) GTEST_SKIP() << "needs AVX512-BF16";
    constexpr int M = 2, K = 64, N = 64;
    const nt::buffer_t raw = raw_weight(k, K, N, false, 43030);
    reorder::reorder_params_t rp = prepack_of(k, K, N, false);
    const size_t bytes = reorder::weight_prepack_size(rp);
    ASSERT_GT(bytes, 1u);
    nt::buffer_t packed = nt::make_buffer(bytes);
    ASSERT_EQ(reorder::reorder_direct(raw.get(), packed.get(), rp),
            status_t::success);

    op_t call(k, packed.get(), M, N, K, false, 43034);
    call.c.params.mem_format_b = 'r';
    call.c.params.reorder_format = rp.prepack.format_tag;
    call.c.params.wei_buffer_capacity_bytes = bytes - 1;
    EXPECT_EQ(nt::run_matmul(call.c), status_t::failure);
}

TEST(NativePrepack, CapacityRejectsTruncatedAoclBuffer) {
#if !ZENDNNL_DEPENDS_AOCLDLP
    GTEST_SKIP() << "needs AOCL-DLP";
#else
    const kind_t k {"bf16", kBf16, kBf16};
    if (!served_here(k)) GTEST_SKIP() << "needs AVX512-BF16";
    constexpr int M = 2, K = 64, N = 64;
    const nt::buffer_t raw = raw_weight(k, K, N, false, 43036);
    reorder::reorder_params_t rp = prepack_of(k, K, N, false);
    rp.prepack.format_tag.format = zendnnl::lowoha::packed_format::aocl_dlp;
    const size_t bytes = reorder::weight_prepack_size(rp);
    ASSERT_GT(bytes, 1u);
    nt::buffer_t packed = nt::make_buffer(bytes);
    ASSERT_EQ(reorder::reorder_direct(raw.get(), packed.get(), rp),
            status_t::success);

    op_t call(k, packed.get(), M, N, K, false, 43038);
    call.c.params.mem_format_b = 'r';
    call.c.params.reorder_format = rp.prepack.format_tag;
    call.c.params.wei_buffer_capacity_bytes = 1;
    call.c.params.lowoha_algo = matmul_algo_t::aocl_dlp_blocked;
    EXPECT_EQ(nt::run_matmul(call.c), status_t::failure);
#endif
}

TEST(NativePrepack, AoclCapacityReconstructsOnlySupportedSymmetricGroups) {
#if !ZENDNNL_DEPENDS_AOCLDLP
    GTEST_SKIP() << "needs AOCL-DLP";
#else
    constexpr int K = 64, N = 32, groups = 2;
    struct case_t {
        data_type_t src;
        data_type_t wei;
        int sym_group_size;
    };
    for (const case_t &c : {case_t {kU8, kS8, 0}, case_t {kBf16, kS4, 0},
                 case_t {kBf16, data_type_t::u4, 0},
                 case_t {kBf16, kS8, K / groups},
                 case_t {kS8, kS4, K / groups}}) {
        SCOPED_TRACE(std::to_string(static_cast<int>(c.src)) + "x"
                + std::to_string(static_cast<int>(c.wei)));
        mm::matmul_params params;
        params.dtypes.src = c.src;
        params.dtypes.wei = c.wei;
        params.mem_format_b = 'r';
        params.reorder_format.format = zendnnl::lowoha::packed_format::aocl_dlp;
        params.quant_params.wei_scale.dims = {groups, N};

        reorder::reorder_params_t rp;
        rp.is_prepack = true;
        rp.prepack.format_tag.format = zendnnl::lowoha::packed_format::aocl_dlp;
        rp.prepack.src_dtype = c.src;
        rp.prepack.wei_dtype = c.wei;
        rp.prepack.K = K;
        rp.prepack.N = N;
        rp.prepack.ldb = N;
        rp.prepack.sym_group_size = c.sym_group_size;
        const size_t expected = reorder::weight_prepack_size(rp);
        ASSERT_GT(expected, 0u);
        EXPECT_EQ(mm::prepacked_weight_required_bytes(params, K, N, N, false),
                expected);
    }
#endif
}

TEST(NativePrepack, NativePrepackRejectsOverlappingInputAndOutput) {
    if (!nat::native_base_isa()) GTEST_SKIP() << "needs AVX-512";
    const kind_t k {"bf16", kBf16, kBf16};
    constexpr int K = 2, N = 64;
    reorder::reorder_params_t rp = prepack_of(k, K, N, false);
    const size_t bytes = reorder::weight_prepack_size(rp);
    ASSERT_GT(bytes, 0u);
    nt::buffer_t buffer = nt::make_buffer(bytes);
    const nt::buffer_t raw = raw_weight(k, K, N, false, 43040);
    std::memcpy(buffer.get(), raw.get(), raw.bytes);
    std::vector<uint8_t> before(bytes);
    std::memcpy(before.data(), buffer.get(), bytes);
    EXPECT_EQ(reorder::reorder_direct(buffer.get(), buffer.get(), rp),
            status_t::failure);
    EXPECT_EQ(std::memcmp(buffer.get(), before.data(), bytes), 0);

    constexpr size_t shift = 64;
    nt::buffer_t partial = nt::make_buffer(bytes + shift);
    std::memcpy(partial.get(), raw.get(), raw.bytes);
    std::vector<uint8_t> partial_before(partial.bytes);
    std::memcpy(partial_before.data(), partial.get(), partial.bytes);
    auto *shifted_dst = static_cast<uint8_t *>(partial.get()) + shift;
    EXPECT_EQ(reorder::reorder_direct(partial.get(), shifted_dst, rp),
            status_t::failure);
    EXPECT_EQ(std::memcmp(partial.get(), partial_before.data(), partial.bytes),
            0);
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

TEST(NativePrepack, DirectMatmulRejectsUnrepresentableNativeDescriptor) {
    constexpr int M = 1, K = 8, N = 8;
    std::vector<float> src(static_cast<size_t>(M) * K, 1.0f);
    std::vector<int32_t> weight(static_cast<size_t>(K) * N, 1);
    std::vector<float> dst(static_cast<size_t>(M) * N, 7.0f);
    mm::matmul_params params;
    params.dtypes.src = kF32;
    params.dtypes.wei = kS32;
    params.dtypes.dst = kF32;
    params.mem_format_b = 'r';
    params.reorder_format.format
            = zendnnl::lowoha::packed_format::native_brgemm;
    mm::matmul_batch_params_t batch;
    EXPECT_EQ(mm::matmul_direct('r', false, false, M, N, K, 1.0f, src.data(), K,
                      weight.data(), N, nullptr, 0.0f, dst.data(), N, true,
                      batch, params),
            status_t::failure);
    for (float value : dst)
        EXPECT_EQ(value, 7.0f);
}

TEST(NativePrepack, SameAnyInputTagMatchesProducerAndConsumer) {
    const kind_t bf16 {"bf16", kBf16, kBf16};
    const kind_t s8_u8 {"s8 x u8", kS8, kU8};
    const kind_t s8_s8 {"s8 x s8", kS8, kS8};
#if !ZENDNNL_DEPENDS_AOCLDLP
    if (!served_here(bf16) || !served_here(s8_u8))
        GTEST_SKIP() << "an ISA-gated fallback needs AOCL-DLP";
#endif
    const nt::algo_pin_t pin(matmul_algo_t::none);
    constexpr int M = 4, K = 64, N = 64;

    std::vector<kind_t> kinds {bf16, {"f32", kF32, kF32}, {"f16", kF16, kF16},
            s8_u8, s8_s8, {"s4 x s8", kS4, kS8}};
    uint32_t seed = 43044;
    for (const kind_t &kind : kinds) {
        if ((kind.wei == kF16 || kind.wei == kS8 || kind.wei == kS4)
                && !nat::native_default_isa(kind.wei))
            continue;
        SCOPED_TRACE(kind.name);
        const nt::buffer_t raw = raw_weight(kind, K, N, false, seed += 4);
        reorder::reorder_params_t rp;
        rp.is_prepack = true;
        rp.prepack.wei_dtype = kind.wei;
        rp.prepack.src_dtype = kind.src;
        rp.prepack.K = K;
        rp.prepack.N = N;
        rp.prepack.ldb = N;
        if (kind.wei == kS4) rp.prepack.sym_group_size = K;
        ASSERT_EQ(rp.prepack.format_tag.format,
                zendnnl::lowoha::packed_format::any);
        const size_t bytes = reorder::weight_prepack_size(rp);
        ASSERT_GT(bytes, 0u);
        const bool expected_native = nat::native_default_isa(kind.wei);
        const auto expected_format = expected_native
                ? zendnnl::lowoha::packed_format::native_brgemm
                : zendnnl::lowoha::packed_format::aocl_dlp;
        ASSERT_EQ(rp.prepack.format_tag.format,
                zendnnl::lowoha::packed_format::any);
        nt::buffer_t packed = nt::make_buffer(bytes);
        ASSERT_EQ(reorder::reorder_direct(raw.get(), packed.get(), rp),
                status_t::success);

        op_t expected(kind, raw.get(), M, N, K, false, seed + 1);
        expected.c.params.lowoha_algo = matmul_algo_t::none;
        expected.c.params.weight_cache_type = 0;
        EXPECT_EQ(nt::native_selected(expected.c.params), expected_native);
        ASSERT_EQ(nt::run_matmul(expected.c), status_t::success);

        op_t actual(kind, packed.get(), M, N, K, false, seed + 1);
        actual.c.params.mem_format_b = 'r';
        actual.c.params.reorder_format = rp.prepack.format_tag;
        actual.c.params.weight_cache_type = 0;
        ASSERT_EQ(actual.c.params.reorder_format.format,
                zendnnl::lowoha::packed_format::any);
        EXPECT_EQ(
                mm::prepacked_weight_format(actual.c.params), expected_format);
        EXPECT_EQ(nt::native_selected(actual.c.params), expected_native);
        ASSERT_EQ(nt::run_matmul(actual.c), status_t::success);
        EXPECT_EQ(std::memcmp(actual.dst.get(), expected.dst.get(),
                          actual.dst.bytes),
                0);
    }
}

TEST(NativePrepack, PrepackKeepsInputDescriptorUnchanged) {
    const kind_t kind {"bf16", kBf16, kBf16};
    if (!served_here(kind)) GTEST_SKIP() << "needs AVX512-BF16";
    constexpr int K = 64, N = 64;
    reorder::reorder_params_t rp;
    rp.is_prepack = true;
    rp.prepack.format_tag = {zendnnl::lowoha::packed_format::native_brgemm};
    rp.prepack.wei_dtype = kBf16;
    rp.prepack.src_dtype = kBf16;
    rp.prepack.K = K;
    rp.prepack.N = N;
    rp.prepack.ldb = N;
    const zendnnl::lowoha::reorder_format_tag before = rp.prepack.format_tag;

    const size_t bytes = reorder::weight_prepack_size(rp);
    ASSERT_GT(bytes, 0u);
    const nt::buffer_t raw = raw_weight(kind, K, N, false, 43060);
    nt::buffer_t packed = nt::make_buffer(bytes);
    ASSERT_EQ(reorder::reorder_direct(raw.get(), packed.get(), rp),
            status_t::success);

    EXPECT_EQ(rp.prepack.format_tag.format, before.format);
}

TEST(NativePrepack, ExplicitUnspecifiedConsumerTagIsRejected) {
    constexpr int M = 1, K = 8, N = 8;
    std::vector<float> src(static_cast<size_t>(M) * K, 1.0f);
    std::vector<float> weight(static_cast<size_t>(K) * N, 1.0f);
    std::vector<float> dst(static_cast<size_t>(M) * N, 7.0f);
    mm::matmul_params params;
    params.dtypes.src = kF32;
    params.dtypes.wei = kF32;
    params.dtypes.dst = kF32;
    params.mem_format_b = 'r';
    params.reorder_format.format = zendnnl::lowoha::packed_format::unspecified;
    mm::matmul_batch_params_t batch;
    EXPECT_EQ(mm::matmul_direct('r', false, false, M, N, K, 1.0f, src.data(), K,
                      weight.data(), N, nullptr, 0.0f, dst.data(), N, true,
                      batch, params),
            status_t::failure);
    for (float value : dst)
        EXPECT_EQ(value, 7.0f);
}

} // namespace
