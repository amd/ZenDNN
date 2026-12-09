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

// The native BRGEMM as the kernel of the tiles of a batched matmul_direct
// call.  Under ZENDNNL_MATMUL_ALGO=3 or 6 with no batched algorithm set (or
// with ZENDNNL_BMM_ALGO=3 or 6), the threads of a batched call take equal
// shares of its rows, and each tile runs on the native BRGEMM over the
// weight of its batch, which its thread packs into the native layout.
// The result has the bits of one native call per matrix. Native BMM selection
// is terminal: a call its tiles do not run returns their status. A batched
// call on native prepacks runs its tiles over them where they lie.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#include "common/zendnnl_global.hpp"
#include "gtest_utils.hpp"
#include "lowoha_operators/matmul/group_matmul/common/group_matmul_parallel_common.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_brgemm_looper.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_bmm_pack_arena.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_pack.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"
#include "lowoha_operators/matmul/matmul_native/native_matmul.hpp"
#include "lowoha_operators/matmul/partitioning/bmm/kernel/bmm_kernel.hpp"
#include "lowoha_operators/reorder/lowoha_reorder.hpp"
#include "native_brgemm_test_utils.hpp"

namespace {

namespace mm = zendnnl::lowoha::matmul;
namespace nat = zendnnl::lowoha::matmul::native;
namespace nt = native_brgemm_test;
namespace ro = zendnnl::lowoha::reorder;
using zendnnl::common::matmul_algo_t;
using zendnnl::common::matmul_config_t;
using zendnnl::common::post_op_type_t;
using zendnnl::memory::data_type_t;
using zendnnl::memory::status_t;

constexpr data_type_t f32 = data_type_t::f32, bf16 = data_type_t::bf16,
                      s8 = data_type_t::s8, u8 = data_type_t::u8,
                      f16 = data_type_t::f16, s32 = data_type_t::s32;

/// The process-wide matmul algorithm that keeps a call off the native
/// BRGEMM unless the call or the batched algorithm names it:
/// ZENDNNL_MATMUL_ALGO=1, the AOCL-DLP blocked route.
constexpr matmul_algo_t kAlgoOffNative = matmul_algo_t::aocl_dlp_blocked;

const char *dt_name(data_type_t dt) {
    switch (dt) {
        case data_type_t::f32: return "f32";
        case data_type_t::bf16: return "bf16";
        case data_type_t::s8: return "s8";
        case data_type_t::u8: return "u8";
        case data_type_t::f16: return "f16";
        case data_type_t::s32: return "s32";
        default: return "?";
    }
}

/// The matmul and batched algorithms of the process, which a test changes
/// and its end restores, with the matmul caches cleared around it.
class NativeBatched : public ::testing::Test {
protected:
    void SetUp() override {
        ::reset_grp_matmul_caches();
        // resolve_matmul_backend() keeps the algorithm it first sees: the
        // process's, not a test's.
        (void)mm::resolve_matmul_backend();
        algo_ = matmul_config_t::instance().get_algo();
        bmm_ = matmul_config_t::instance().get_bmm_algo();
        on();
    }
    void TearDown() override {
        matmul_config_t::instance().set_algo(algo_);
        matmul_config_t::instance().set_bmm_algo(bmm_);
        ::reset_grp_matmul_caches();
    }

    static void algo(matmul_algo_t a) {
        matmul_config_t::instance().set_algo(static_cast<int32_t>(a));
    }
    static void bmm_algo(matmul_algo_t a) {
        matmul_config_t::instance().set_bmm_algo(static_cast<int32_t>(a));
    }
    /// A process of ZENDNNL_MATMUL_ALGO=3 that sets no ZENDNNL_BMM_ALGO: its
    /// batched calls run their tiles on the native BRGEMM.
    static void on() {
        algo(matmul_algo_t::native_brgemm_blocked);
        bmm_algo(matmul_algo_t::none);
    }
    /// ZENDNNL_MATMUL_ALGO=1: no call goes to the native BRGEMM by itself.
    static void off() {
        algo(kAlgoOffNative);
        bmm_algo(matmul_algo_t::none);
    }

private:
    int32_t algo_ = 0;
    int32_t bmm_ = 0;
};

/// The CPU runs the native BRGEMM over weights of dt: its base ISA, and
/// AVX512-BF16 for a bf16 weight, AVX512-VNNI for an s8 one.
bool runs_here(data_type_t wei_dt) {
    if (!nat::native_base_isa()) return false;
    const nat::UarchParams &u = nat::detect_uarch();
    if (wei_dt == bf16) return u.avx512bf16;
    if (wei_dt == s8) return u.avx512vnni;
    return wei_dt == f32 || wei_dt == f16;
}

struct types_t {
    data_type_t src, wei, dst;
};

const types_t kTypes[] = {{f32, f32, f32}, {bf16, bf16, bf16},
        {bf16, bf16, f32}, {u8, s8, f32}, {s8, s8, f32}, {s8, s8, bf16}};

std::string name_of(const types_t &t) {
    return std::string(dt_name(t.src)) + " x " + dt_name(t.wei) + " -> "
            + dt_name(t.dst);
}

/// A batched call of batch_a sources [M, K] and batch_b weights ([K, N], or
/// [N, K] with transB), each count 1 or the batch, into max(batch_a,
/// batch_b) results [M, N]; an s8 weight with a per-tensor source scale and
/// per-column weight scales.  pad widens every leading dimension and batch
/// stride by that many elements; beta scales what dst holds.
struct batch_t {
    int batch_a, batch_b, M, N, K;
    types_t t;
    bool transB;
    int pad;
    bool constant = false;
    float beta = 0.0f;
    nt::buffer_t src, wei, raw, wei_scale;
    float src_scale = 0.0625f;

    batch_t(const types_t &t_, int batch_a_, int batch_b_, int M_, int N_,
            int K_, uint32_t seed, bool transB_ = false, int pad_ = 0)
        : batch_a(batch_a_)
        , batch_b(batch_b_)
        , M(M_)
        , N(N_)
        , K(K_)
        , t(t_)
        , transB(transB_)
        , pad(pad_) {
        const bool int8 = t.wei == s8;
        src = nt::random_buffer(t.src, src_stride() * batch_a, seed,
                int8 ? (t.src == u8 ? 0.0f : -60.0f) : -1.0f,
                int8 ? 60.0f : 1.0f);
        // Kept until the process exits: no later weight takes its address,
        // which the caches of other routes key their entries on.
        wei = nt::kept_until_exit(
                nt::random_buffer(t.wei, wei_stride() * batch_b, seed + 1,
                        int8 ? -127.0f : -1.0f, int8 ? 127.0f : 1.0f));
        raw = nt::make_buffer(wei.bytes);
        std::memcpy(raw.get(), wei.get(), wei.bytes);
        wei_scale = nt::random_buffer(f32, N, seed + 2, 0.001f, 0.004f);
    }

    int batches() const { return batch_a > batch_b ? batch_a : batch_b; }
    int lda() const { return K + pad; }
    int ldb() const { return (transB ? K : N) + pad; }
    int ldc() const { return N + pad; }
    /// Elements from one matrix of the batch to the next.
    size_t src_stride() const { return static_cast<size_t>(M) * lda() + pad; }
    size_t wei_stride() const {
        return static_cast<size_t>(transB ? N : K) * ldb() + pad;
    }
    size_t dst_stride() const { return static_cast<size_t>(M) * ldc() + pad; }
    size_t dst_bytes() const {
        return dst_stride() * batches() * nt::dt_bytes(t.dst);
    }

    const void *src_of(int b) const {
        return src.as<uint8_t>()
                + (batch_a == 1 ? 0 : b) * src_stride() * nt::dt_bytes(t.src);
    }
    const void *wei_of(int b, const nt::buffer_t &w) const {
        return w.as<uint8_t>()
                + (batch_b == 1 ? 0 : b) * wei_stride() * nt::dt_bytes(t.wei);
    }
    void *dst_of(int b, const nt::buffer_t &dst) const {
        return dst.as<uint8_t>() + b * dst_stride() * nt::dt_bytes(t.dst);
    }

    mm::matmul_params params(int threads) const {
        mm::matmul_params p;
        p.dtypes.src = t.src;
        p.dtypes.wei = t.wei;
        p.dtypes.dst = t.dst;
        p.num_threads = threads;
        if (t.wei == s8) {
            auto &q = p.quant_params;
            q.src_scale.buff = &src_scale;
            q.src_scale.dt = f32;
            q.src_scale.dims = {1};
            q.wei_scale.buff = wei_scale.get();
            q.wei_scale.dt = f32;
            q.wei_scale.dims = {1, N};
        }
        return p;
    }

    /// The batched call with params p into dst.
    status_t run(const mm::matmul_params &p, const nt::buffer_t &dst,
            const void *bias = nullptr) const {
        mm::matmul_batch_params_t batch;
        batch.Batch_A = batch_a;
        batch.Batch_B = batch_b;
        // The default strides are those of matrices without a gap.
        if (pad != 0) {
            batch.batch_stride_src = src_stride();
            batch.batch_stride_wei = wei_stride();
            batch.batch_stride_dst = dst_stride();
        }
        return mm::matmul_direct('r', false, transB, M, N, K, 1.0f, src.get(),
                lda(), wei.get(), ldb(), bias, beta, dst.get(), ldc(), constant,
                batch, p);
    }

    /// Matrix b of the batch as a call of its own with params p.
    nt::call_t one(int b, const mm::matmul_params &p, void *dst_b,
            const void *bias = nullptr) const {
        nt::call_t c;
        c.M = M;
        c.N = N;
        c.K = K;
        c.transB = transB;
        c.lda = lda();
        c.ldb = ldb();
        c.ldc = ldc();
        c.beta = beta;
        c.src = src_of(b);
        c.wei = wei_of(b, wei);
        c.bias = bias;
        c.dst = dst_b;
        c.is_weights_const = constant;
        c.params = p;
        return c;
    }

    /// The weights hold the bytes they were made with.
    bool weights_kept() const {
        return std::memcmp(wei.get(), raw.get(), wei.bytes) == 0;
    }

    /// The N values of each of the M rows of matrix b are the same bits.
    ::testing::AssertionResult same_bits(
            int b, const nt::buffer_t &got, const nt::buffer_t &want) const {
        const size_t esz = nt::dt_bytes(t.dst);
        const uint8_t *g = static_cast<const uint8_t *>(dst_of(b, got));
        const uint8_t *w = static_cast<const uint8_t *>(dst_of(b, want));
        for (int m = 0; m < M; ++m)
            if (std::memcmp(g + static_cast<size_t>(m) * ldc() * esz,
                        w + static_cast<size_t>(m) * ldc() * esz,
                        static_cast<size_t>(N) * esz)
                    != 0)
                return ::testing::AssertionFailure()
                        << "matrix " << b << " row " << m << " differs";
        return ::testing::AssertionSuccess();
    }

    /// Matrix b is the reference kernel's result on the raw weight, over the
    /// matrix b of held (beta's dst) when held is set.
    ::testing::AssertionResult matches_reference(int b,
            const mm::matmul_params &p, const nt::buffer_t &got,
            const void *bias = nullptr,
            const nt::buffer_t *held = nullptr) const {
        nt::buffer_t ref = nt::make_buffer(dst_stride() * nt::dt_bytes(t.dst));
        if (held != nullptr)
            std::memcpy(ref.get(), dst_of(b, *held), ref.bytes);
        const nt::call_t c = one(b, p, ref.get(), bias);
        const status_t st = nt::run_reference(c, wei_of(b, raw), ref.get());
        if (st != status_t::success)
            return ::testing::AssertionFailure() << "the reference failed";
        const bool narrow = t.dst != f32 || t.src == bf16;
        return nt::within_band(dst_of(b, got), ldc(), ref.get(), ldc(), t.dst,
                M, N, narrow ? 1e-2f : 2e-4f, narrow ? 4e-2f : 2e-3f);
    }
};

/// The call of matrix b of d on the native BRGEMM by name, with the params
/// of the batched call p as params_of(b) gives them for that matrix.
template <typename ParamsOf>
status_t native_single(const batch_t &d, int b, const ParamsOf &params_of,
        void *dst_b, const void *bias = nullptr) {
    mm::matmul_params p = params_of(b);
    p.lowoha_algo = matmul_algo_t::native_brgemm_blocked;
    // Packed for the call: the weight keeps no layout.
    p.weight_cache_type = 0;
    return nt::run_matmul(d.one(b, p, dst_b, bias));
}

// Under ZENDNNL_MATMUL_ALGO=3, a batched call runs on the native BRGEMM: its
// result has the bits of one native call per matrix, at one row (the GEMV
// kernels), at an M whose rows are one share (13 rows: the call runs on one
// thread) and at one whose matrices the shares of its threads cut (37
// rows), for sources and weights of the batch or one of either shared by
// it, on a weight that is constant or not.  The call keeps no layout and
// writes no weight.
TEST_F(NativeBatched, TilesRunOnTheNativeBrgemm) {
    struct shape_t {
        int batch_a, batch_b, M, threads;
    };
    const shape_t shapes[]
            = {{2, 2, 1, 8}, {2, 2, 13, 8}, {2, 2, 37, 8}, {3, 3, 37, 4},
                    {3, 1, 13, 8}, {1, 3, 37, 2}, {4, 4, 9, 1}, {2, 1, 37, 1}};
    uint32_t seed = 41000;
    bool ran = false;
    for (const types_t &t : kTypes) {
        if (!runs_here(t.wei)) continue;
        ran = true;
        for (const shape_t &s : shapes)
            for (const bool constant : {false, true}) {
                SCOPED_TRACE(name_of(t) + " batch " + std::to_string(s.batch_a)
                        + " x " + std::to_string(s.batch_b) + " M "
                        + std::to_string(s.M) + " threads "
                        + std::to_string(s.threads)
                        + (constant ? " constant" : " not constant"));
                batch_t d(t, s.batch_a, s.batch_b, s.M, 70, 96, seed += 7);
                d.constant = constant;
                const mm::matmul_params p = d.params(s.threads);
                nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
                nt::buffer_t want = nt::make_buffer(d.dst_bytes());
                on();
                ASSERT_TRUE(nat::native_bmm_selected(p));
                ASSERT_EQ(d.run(p, dst), status_t::success);
                EXPECT_EQ(nt::native_layouts(d.wei.get()), 0u);
                EXPECT_TRUE(d.weights_kept());
                for (int b = 0; b < d.batches(); ++b) {
                    ASSERT_EQ(native_single(d, b, [&](int) { return p; },
                                      d.dst_of(b, want)),
                            status_t::success);
                    EXPECT_TRUE(d.same_bits(b, dst, want));
                    EXPECT_TRUE(d.matches_reference(b, p, dst));
                }
                ::reset_grp_matmul_caches();
            }
    }
    if (!ran) GTEST_SKIP() << "no native ISA for any tested weight type";
}

// A call past the size the layer runs with its task loop
// (zendnnl_parallel_for, above 6 MFLOPs a matrix) has the bits of one native
// call per matrix too.
TEST_F(NativeBatched, TilesOfALargeCall) {
    uint32_t seed = 41500;
    bool ran = false;
    for (const types_t &t : kTypes) {
        if (!runs_here(t.wei)) continue;
        ran = true;
        SCOPED_TRACE(name_of(t));
        // 2 * 96 * 256 * 320 flops a matrix: 15.7 MFLOPs.
        const batch_t d(t, 3, 3, 96, 256, 320, seed += 7);
        const mm::matmul_params p = d.params(8);
        nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
        nt::buffer_t want = nt::make_buffer(d.dst_bytes());
        on();
        ASSERT_EQ(d.run(p, dst), status_t::success);
        EXPECT_TRUE(d.weights_kept());
        for (int b = 0; b < d.batches(); ++b) {
            ASSERT_EQ(native_single(
                              d, b, [&](int) { return p; }, d.dst_of(b, want)),
                    status_t::success);
            EXPECT_TRUE(d.same_bits(b, dst, want));
        }
        ::reset_grp_matmul_caches();
    }

    // The delayed post-quant native attempt keeps an infinite clip bound:
    // an infinite bias stays infinite instead of being clamped to FLT_MAX
    // for a fallback route.
    if (runs_here(s8)) {
        ran = true;
        const int B = 2, clip_m = 3, N = 70, K = 96;
        const batch_t d(types_t {bf16, s8, f32}, B, B, clip_m, N, K, seed += 7);
        mm::matmul_params p = d.params(4);
        std::vector<float> scale(clip_m, 0.0f);
        p.dynamic_quant = true;
        p.dtypes.compute = s8;
        p.dtypes.bias = f32;
        p.quant_params.src_scale.buff = scale.data();
        p.quant_params.src_scale.dims = {1, clip_m, 1};
        mm::matmul_post_op clip;
        clip.po_type = post_op_type_t::clip;
        clip.alpha = 0.0f;
        clip.beta = std::numeric_limits<float>::infinity();
        p.postop_.push_back(clip);
        std::vector<float> bias(N, std::numeric_limits<float>::infinity());
        nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
        on();
        ASSERT_EQ(d.run(p, dst, bias.data()), status_t::success);
        for (size_t i = 0; i < static_cast<size_t>(B) * clip_m * N; ++i)
            EXPECT_EQ(
                    dst.as<float>()[i], std::numeric_limits<float>::infinity());
        ::reset_grp_matmul_caches();
    }
    if (!ran) GTEST_SKIP() << "no native ISA for any tested weight type";
}

TEST_F(NativeBatched, PackArenaIsReusedAndCleared) {
    if (!runs_here(f32)) GTEST_SKIP() << "needs AVX-512";
    nat::release_native_bmm_pack_arenas();
    const auto initial = nat::native_bmm_pack_arena_stats();
    const batch_t d(types_t {f32, f32, f32}, 3, 3, 8, 40, 48, 41800);
    const mm::matmul_params p = d.params(4);
    on();
    for (int call = 0; call < 2; ++call) {
        nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
        ASSERT_EQ(d.run(p, dst), status_t::success);
        const auto stats = nat::native_bmm_pack_arena_stats();
        EXPECT_EQ(stats.allocations, initial.allocations + 1);
        EXPECT_EQ(stats.idle_arenas, 1u);
        EXPECT_GT(stats.idle_bytes, 0u);
    }
    mm::clear_matmul_weight_caches();
    const auto cleared = nat::native_bmm_pack_arena_stats();
    EXPECT_EQ(cleared.idle_arenas, 0u);
    EXPECT_EQ(cleared.idle_bytes, 0u);
    EXPECT_GT(cleared.generation, initial.generation);

    {
        auto active = nat::acquire_native_bmm_pack_arena(4096);
        ASSERT_TRUE(active);
        nat::release_native_bmm_pack_arenas();
        EXPECT_EQ(nat::native_bmm_pack_arena_stats().idle_bytes, 0u);
    }
    EXPECT_EQ(nat::native_bmm_pack_arena_stats().idle_bytes, 0u);
}

TEST_F(NativeBatched, PlainNarrowAndDecodeCallsReadRawWeights) {
    struct shape_t {
        types_t types;
        int B, M, N, K;
    };
    const shape_t shapes[] = {
            {{bf16, bf16, bf16}, 3, 1, 128, 256},
            {{bf16, bf16, bf16}, 3, 32, 1, 256},
            {{bf16, bf16, f32}, 3, 32, 1, 255},
            {{bf16, bf16, f32}, 3, 32, 8, 256},
            {{f32, f32, f32}, 3, 27, 27, 128},
    };
    uint32_t seed = 41900;
    for (const shape_t &s : shapes) {
        if (!runs_here(s.types.wei)) continue;
        SCOPED_TRACE(name_of(s.types) + " M " + std::to_string(s.M) + " N "
                + std::to_string(s.N));
        nat::release_native_bmm_pack_arenas();
        const auto before = nat::native_bmm_pack_arena_stats();
        const batch_t d(s.types, s.B, s.B, s.M, s.N, s.K, seed += 7);
        const mm::matmul_params p = d.params(8);
        nt::buffer_t got = nt::make_buffer(d.dst_bytes());
        nt::buffer_t want = nt::make_buffer(d.dst_bytes());
        on();
        ASSERT_EQ(d.run(p, got), status_t::success);
        EXPECT_EQ(nat::native_bmm_pack_arena_stats().allocations,
                before.allocations);
        for (int b = 0; b < d.batches(); ++b) {
            ASSERT_EQ(native_single(
                              d, b, [&](int) { return p; }, d.dst_of(b, want)),
                    status_t::success);
            if (!(s.N == 1 && s.types.dst == f32)) {
                EXPECT_TRUE(d.same_bits(b, got, want));
            }
            EXPECT_TRUE(d.matches_reference(b, p, got));
        }
    }
}

// The packs of a batched call lie in one lease of the pack arena, whoever
// makes them: the threads of its shares, each of the weight of the matrix it
// is on (more matrices than threads, and fewer), or the call before its
// tiles, part by part, of a few weights of 1 MiB or more.  A later call of
// the form takes the arena again, and a clear frees it.  An f32 call of
// more rows than one share that only stores its sums leases none: its
// kernels read the raw [K, N] weights where they lie, and pack [N, K] ones.
// Either way each matrix has the bits of one native call.
TEST_F(NativeBatched, ThePacksOfACallShareOneLease) {
    struct shape_t {
        types_t types;
        int batch, M, N, K, threads;
        bool transB;
        uint64_t leases;
    };
    const shape_t shapes[] = {
            // A pack per thread: six matrices to a thread, then three
            // threads to a matrix.
            {{bf16, bf16, bf16}, 24, 40, 72, 96, 4, false, 1},
            {{bf16, bf16, f32}, 3, 160, 72, 96, 8, true, 1},
            {{s8, s8, f32}, 12, 40, 72, 96, 4, false, 1},
            // Two weights of more than 1 MiB in the layout, on four threads:
            // a share for each, and two shares in the team of four that
            // packed them.
            {{bf16, bf16, bf16}, 2, 4, 1024, 520, 4, false, 1},
            {{bf16, bf16, bf16}, 2, 2, 1024, 520, 4, false, 1},
            // The raw read of an f32 call, and its pack of [N, K] weights.
            {{f32, f32, f32}, 6, 64, 72, 96, 4, false, 0},
            {{f32, f32, f32}, 6, 64, 72, 96, 4, true, 1},
    };
    uint32_t seed = 41850;
    bool ran = false;
    for (const shape_t &s : shapes) {
        if (!runs_here(s.types.wei)) continue;
        ran = true;
        SCOPED_TRACE(name_of(s.types) + " batch " + std::to_string(s.batch)
                + " M " + std::to_string(s.M) + " N " + std::to_string(s.N)
                + " K " + std::to_string(s.K) + " threads "
                + std::to_string(s.threads) + (s.transB ? " transB" : ""));
        nat::release_native_bmm_pack_arenas();
        const auto initial = nat::native_bmm_pack_arena_stats();
        const batch_t d(
                s.types, s.batch, s.batch, s.M, s.N, s.K, seed += 7, s.transB);
        const mm::matmul_params p = d.params(s.threads);
        nt::buffer_t want = nt::make_buffer(d.dst_bytes());
        on();
        for (int call = 0; call < 2; ++call) {
            nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
            ASSERT_EQ(d.run(p, dst), status_t::success);
            const auto stats = nat::native_bmm_pack_arena_stats();
            EXPECT_EQ(stats.allocations, initial.allocations + s.leases);
            EXPECT_EQ(stats.idle_arenas, s.leases);
            for (int b = 0; b < d.batches(); ++b) {
                ASSERT_EQ(native_single(d, b, [&](int) { return p; },
                                  d.dst_of(b, want)),
                        status_t::success);
                EXPECT_TRUE(d.same_bits(b, dst, want));
            }
        }
        EXPECT_TRUE(d.weights_kept());
        mm::clear_matmul_weight_caches();
        EXPECT_EQ(nat::native_bmm_pack_arena_stats().idle_arenas, 0u);
        ::reset_grp_matmul_caches();
    }
    if (!ran) GTEST_SKIP() << "no native ISA for any tested weight type";
}

// The threads of a batched call take equal shares of its batch x M rows,
// and a share ends inside a matrix only where it leaves tiles of two rows or
// more.  Whatever the shares cut, each matrix has the bits of one native
// call on it: matrices of one to five rows (those below four rows stay
// whole), of a few rows and of more rows than a thread's share, more
// matrices than threads and fewer, at thread counts that divide the rows
// and that do not, for weights of the batch ([K, N] and [N, K]) and one
// weight the batch shares, with padded strides.  The plain bf16 call of one
// column whose kernel reads the raw weights sums a column in another
// grouping than a native call (PlainNarrowAndDecodeCallsReadRawWeights):
// its shares give the bits of the call on one thread, and the values of
// the reference.
TEST_F(NativeBatched, SharesOfTheRows) {
    struct shape_t {
        int batch, M, N, K;
    };
    // N * K of 5000 and more: the grain of a share is 34 rows at most, so
    // these calls run on several threads.
    const shape_t shapes[] = {{160, 1, 72, 96}, {160, 2, 72, 96},
            {120, 3, 72, 96}, {90, 4, 72, 96}, {70, 5, 72, 96},
            {19, 23, 80, 66}, {5, 131, 64, 80}, {2, 301, 96, 65},
            {40, 9, 33, 160}, {300, 7, 1, 5120}};
    uint32_t seed = 41700;
    for (const types_t &t :
            {types_t {f32, f32, f32}, types_t {bf16, bf16, bf16},
                    types_t {bf16, bf16, f32}, types_t {s8, s8, f32}}) {
        if (!runs_here(t.wei)) continue;
        int turn = 0;
        for (const shape_t &sh : shapes)
            for (const int threads : {1, 2, 3, 7, 16}) {
                // Two thread counts of each shape, in turn over the shapes.
                if ((turn++ + (&sh - shapes)) % 5 > 1) continue;
                // Each form of the weights at some thread count of a shape.
                const int form = (threads + sh.M) % 3;
                const bool shared = form == 1, transB = form == 2;
                const int pad = threads == 7 ? 3 : 0;
                SCOPED_TRACE(name_of(t) + " batch " + std::to_string(sh.batch)
                        + " M " + std::to_string(sh.M) + " N "
                        + std::to_string(sh.N) + " K " + std::to_string(sh.K)
                        + " threads " + std::to_string(threads)
                        + (shared ? " shared weight" : "")
                        + (transB ? " transB" : ""));
                const batch_t d(t, sh.batch, shared ? 1 : sh.batch, sh.M, sh.N,
                        sh.K, seed += 7, transB, pad);
                const mm::matmul_params p = d.params(threads);
                nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
                nt::buffer_t want = nt::make_buffer(d.dst_bytes());
                std::memset(dst.get(), 0x5A, d.dst_bytes());
                std::memset(want.get(), 0x5A, d.dst_bytes());
                on();
                ASSERT_TRUE(nat::native_bmm_selected(p));
                ASSERT_EQ(d.run(p, dst), status_t::success);
                EXPECT_TRUE(d.weights_kept());
                // The raw-weight kernel of one bf16 column, 32 products of
                // K to a sum: [K, 1] weights a column apart.
                const bool other_grouping
                        = t.wei == bf16 && sh.N == 1 && !transB && d.ldb() == 1;
                if (other_grouping) {
                    ASSERT_EQ(d.run(d.params(1), want), status_t::success);
                    for (int b = 0; b < d.batches(); ++b)
                        EXPECT_TRUE(d.matches_reference(b, p, dst));
                } else {
                    for (int b = 0; b < d.batches(); ++b)
                        ASSERT_EQ(native_single(d, b, [&](int) { return p; },
                                          d.dst_of(b, want)),
                                status_t::success);
                }
                // The values, and every byte between them.
                EXPECT_EQ(std::memcmp(dst.get(), want.get(), d.dst_bytes()), 0);
                ::reset_grp_matmul_caches();
            }
    }
}

/// The share edges of a batched call that fall inside a matrix, leaving
/// tiles of two rows or more on both sides: batch matrices of M rows of N * K
/// multiply-adds on threads threads, by the rule of bmm_native_execute (the
/// grain TheGrainOfTheShares pins, equal shares of the rows, an edge moved
/// off the second and the last row of its matrix, matrices of fewer than
/// four rows whole).
int edges_inside_a_matrix(int batch, int M, int N, int K, int threads) {
    const int64_t rows = static_cast<int64_t>(batch) * M;
    const int64_t per_row = static_cast<int64_t>(N) * K + 1000;
    const int64_t grain = std::max<int64_t>(
            M == 1 ? 1 : 2, (200000 + per_row - 1) / per_row);
    if (threads < 2 || rows <= grain || M < 4) return 0;
    const int64_t workers
            = std::min<int64_t>(threads, (rows + grain - 1) / grain);
    const int64_t chunk = (rows + workers - 1) / workers;
    int inside = 0;
    for (int64_t r = chunk; r < rows; r += chunk) {
        const int64_t m = r % M;
        inside += m > 1 && m < M - 1;
    }
    return inside;
}

// The shares of a call whose kernels read the raw weights of the batch end
// inside its matrices as any other's do: a plain bf16 call of a narrow N on
// the raw-weight kernels (bmm_native_raw_tile), into both destination
// types, and a plain f32 call on the kernels of the call each thread
// prepares (native_matrix_tiles_t::run_rows_raw), of N below a block of 32
// columns (the block of its last columns alone) and above one.  Each packs
// nothing and gives the bits of the call on one thread, which no share
// cuts, with every byte between its rows left as it was.  The bf16 call of
// two columns or more and the f32 call have the bits of one native call
// per matrix too; the bf16 call of one column, whose kernel groups its sums
// otherwise, the values of the reference.
TEST_F(NativeBatched, SharesCutMatricesOnTheRawWeights) {
    struct shape_t {
        types_t types;
        int batch, M, N, K;
    };
    const shape_t shapes[] = {
            {{bf16, bf16, bf16}, 300, 7, 1, 5120},
            {{bf16, bf16, f32}, 300, 7, 1, 5120},
            {{bf16, bf16, bf16}, 300, 7, 3, 640},
            {{bf16, bf16, f32}, 300, 7, 3, 640},
            {{bf16, bf16, bf16}, 120, 13, 8, 640},
            {{bf16, bf16, f32}, 120, 13, 8, 640},
            {{f32, f32, f32}, 300, 7, 8, 640},
            {{f32, f32, f32}, 120, 13, 40, 160},
    };
    uint32_t seed = 41600;
    bool ran = false;
    for (const shape_t &s : shapes) {
        if (!runs_here(s.types.wei)) continue;
        ran = true;
        for (const int threads : {7, 16}) {
            SCOPED_TRACE(name_of(s.types) + " batch " + std::to_string(s.batch)
                    + " M " + std::to_string(s.M) + " N " + std::to_string(s.N)
                    + " K " + std::to_string(s.K) + " threads "
                    + std::to_string(threads));
            // What the test is about: a share of this call ends inside a
            // matrix.
            ASSERT_GT(
                    edges_inside_a_matrix(s.batch, s.M, s.N, s.K, threads), 0);
            nat::release_native_bmm_pack_arenas();
            const auto before = nat::native_bmm_pack_arena_stats();
            // A pad between the rows and the matrices of the destination.
            const batch_t d(s.types, s.batch, s.batch, s.M, s.N, s.K, seed += 7,
                    false, threads == 7 ? 3 : 0);
            const mm::matmul_params p = d.params(threads);
            nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
            nt::buffer_t one_thread = nt::make_buffer(d.dst_bytes());
            std::memset(dst.get(), 0x5A, d.dst_bytes());
            std::memset(one_thread.get(), 0x5A, d.dst_bytes());
            on();
            ASSERT_TRUE(nat::native_bmm_selected(p));
            ASSERT_EQ(d.run(p, dst), status_t::success);
            ASSERT_EQ(d.run(d.params(1), one_thread), status_t::success);
            // Nothing packed, on either thread count.
            EXPECT_EQ(nat::native_bmm_pack_arena_stats().allocations,
                    before.allocations);
            EXPECT_TRUE(d.weights_kept());
            EXPECT_EQ(
                    std::memcmp(dst.get(), one_thread.get(), d.dst_bytes()), 0);
            if (s.types.wei == bf16 && s.N == 1) {
                for (int b = 0; b < d.batches(); b += 37)
                    EXPECT_TRUE(d.matches_reference(b, p, dst));
            } else {
                nt::buffer_t want = nt::make_buffer(d.dst_bytes());
                std::memset(want.get(), 0x5A, d.dst_bytes());
                for (int b = 0; b < d.batches(); ++b)
                    ASSERT_EQ(native_single(d, b, [&](int) { return p; },
                                      d.dst_of(b, want)),
                            status_t::success);
                EXPECT_EQ(std::memcmp(dst.get(), want.get(), d.dst_bytes()), 0);
            }
            ::reset_grp_matmul_caches();
        }
    }
    if (!ran) GTEST_SKIP() << "no native ISA for any tested weight type";
}

#if defined(__linux__)
/// A mapping of bytes bytes that reads zero until written and commits only
/// the pages it is written at (MAP_NORESERVE), unmapped when it goes; null
/// without address space.
struct sparse_map_t {
    void *at = nullptr;
    size_t bytes = 0;
    explicit sparse_map_t(size_t n) : bytes(n) {
        void *const p = mmap(nullptr, n, PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) return;
        at = p;
        // Pages of 4 KiB: a row commits its own pages, not 2 MiB.
        madvise(at, bytes, MADV_NOHUGEPAGE);
    }
    ~sparse_map_t() {
        if (at != nullptr) munmap(at, bytes);
    }
    sparse_map_t(const sparse_map_t &) = delete;
    sparse_map_t &operator=(const sparse_map_t &) = delete;
};

/// The rows of TilesStartInsideAMatrixOfRowsFarApart: two matrices of 40
/// rows whose source or destination rows lie kFarRows elements apart, on
/// three threads, whose second share starts at row 27 of the first matrix.
constexpr int kFarBatch = 2, kFarM = 40, kFarThreads = 3, kFarRows = 90000000;

/// The calls of TilesStartInsideAMatrixOfRowsFarApart: the failures, each
/// described on stderr.
int far_rows_off() {
    const nt::algo_pin_t pin(matmul_algo_t::native_brgemm_blocked);
    struct form_t {
        const char *what;
        int N, K;
        bool far_src, operand;
    };
    const form_t forms[] = {
            {"the raw-weight kernels, dst rows far apart", 8, 640, false,
                    false},
            {"the raw-weight kernels, src rows far apart", 8, 640, true, false},
            {"tiles that are calls of their own, dst rows far apart", 72, 128,
                    false, true},
            {"tiles that are calls of their own, src rows far apart", 72, 128,
                    true, true},
    };
    constexpr int B = kFarBatch, M = kFarM;
    int bad = 0;
    uint32_t seed = 47300;
    for (const form_t &f : forms) {
        const int N = f.N, K = f.K;
        const int lda = f.far_src ? kFarRows : K;
        const int ldc = f.far_src ? N : kFarRows;
        const size_t src_stride = static_cast<size_t>(M) * lda;
        const size_t dst_stride = static_cast<size_t>(M) * ldc;
        const sparse_map_t src_map((src_stride * B + K) * sizeof(uint16_t));
        const sparse_map_t dst_map((dst_stride * B + N) * sizeof(uint16_t));
        if (src_map.at == nullptr || dst_map.at == nullptr) {
            std::fprintf(stderr, "%s: no address space\n", f.what);
            ++bad;
            continue;
        }
        uint16_t *const src = static_cast<uint16_t *>(src_map.at);
        uint16_t *const dst = static_cast<uint16_t *>(dst_map.at);
        const nt::buffer_t rows = nt::random_buffer(
                bf16, static_cast<size_t>(B) * M * K, seed += 7, -1.0f, 1.0f);
        const nt::buffer_t wei = nt::random_buffer(
                bf16, static_cast<size_t>(B) * K * N, seed + 1, -1.0f, 1.0f);
        const nt::buffer_t operand = nt::random_buffer(
                f32, static_cast<size_t>(B) * M * N, seed + 2, 0.5f, 1.5f);
        for (int b = 0; b < B; ++b)
            for (int m = 0; m < M; ++m)
                std::memcpy(src + b * src_stride + static_cast<size_t>(m) * lda,
                        rows.as<uint16_t>()
                                + (static_cast<size_t>(b) * M + m) * K,
                        K * sizeof(uint16_t));
        const auto row = [&](int b, int m) {
            return dst + b * dst_stride + static_cast<size_t>(m) * ldc;
        };
        // The N values of every row of the call on threads threads, or
        // nothing when the call fails.
        const auto run = [&](int threads) {
            std::vector<uint16_t> out;
            for (int b = 0; b < B; ++b)
                for (int m = 0; m < M; ++m)
                    std::memset(row(b, m), 0x5A, N * sizeof(uint16_t));
            mm::matmul_params p;
            p.dtypes.src = p.dtypes.wei = p.dtypes.dst = bf16;
            p.num_threads = threads;
            if (f.operand) {
                // An operand of the batch: every tile is a call of its own.
                mm::matmul_post_op po;
                po.po_type = post_op_type_t::binary_add;
                po.dtype = f32;
                po.buff = operand.get();
                po.dims = {B, M, N};
                p.postop_.push_back(po);
            }
            mm::matmul_batch_params_t batch;
            batch.Batch_A = B;
            batch.Batch_B = B;
            batch.batch_stride_src = src_stride;
            batch.batch_stride_dst = dst_stride;
            if (mm::matmul_direct('r', false, false, M, N, K, 1.0f, src, lda,
                        wei.get(), N, nullptr, 0.0f, dst, ldc, false, batch, p)
                    != status_t::success)
                return out;
            for (int b = 0; b < B; ++b)
                for (int m = 0; m < M; ++m)
                    out.insert(out.end(), row(b, m), row(b, m) + N);
            return out;
        };
        // One thread starts every tile at row 0 of its matrix.
        const std::vector<uint16_t> want = run(1);
        const std::vector<uint16_t> got = run(kFarThreads);
        if (want.empty() || got != want) {
            std::fprintf(stderr, "%s: %s\n", f.what,
                    want.empty()          ? "the call on one thread failed"
                            : got.empty() ? "the call on its threads failed"
                                          : "rows differ from one thread's");
            ++bad;
        }
        ::reset_grp_matmul_caches();
    }
    return bad;
}

// A tile that starts inside a matrix lies row * lda elements into the
// source and row * ldc into the destination, which no int holds where the
// rows lie far apart: 27 * 90000000 for the second share of 2 x 40 rows on
// three threads.  Over a sparse source or destination of such rows, the
// call gives the rows of the call on one thread, on the raw-weight kernels
// (a plain call of N = 8) and for tiles that are calls of their own (a
// binary operand of the batch).  In a child process: an offset that wraps
// reads or writes far outside the mapping.
TEST_F(NativeBatched, TilesStartInsideAMatrixOfRowsFarApart) {
    if (!runs_here(bf16)) GTEST_SKIP() << "needs AVX512-BF16";
    // What the test is about: the second share starts at row 27.
    for (const auto &nk : {std::pair<int, int> {8, 640}, {72, 128}})
        ASSERT_GT(edges_inside_a_matrix(
                          kFarBatch, kFarM, nk.first, nk.second, kFarThreads),
                0);
    ASSERT_GT(static_cast<int64_t>(27) * kFarRows,
            static_cast<int64_t>(std::numeric_limits<int>::max()));
    {
        const sparse_map_t probe(
                (static_cast<size_t>(kFarM) * kFarRows * kFarBatch + 640)
                * sizeof(uint16_t));
        if (probe.at == nullptr)
            GTEST_SKIP() << "no address space for rows far apart";
    }
    nt::expect_in_child({}, [] { return far_rows_off(); },
            "tiles that start inside a matrix of rows far apart");
}
#endif

// The call a thread prepares for its tiles (native_matrix_tiles_t), from one
// matrix of the batch and its weight in the native layout: it runs every
// matrix of the batch, and any rows of one, with the bits of one native
// call on that matrix, a bias and a post-op included, and writes no row it
// is not asked for.  An f32 call that only stores its sums also runs on
// the raw weight, which its kernels read where it lies.  It prepares f32
// and bf16 calls of two rows or more whose source is not transposed, and
// no other.
TEST_F(NativeBatched, ThePreparedCallOfAThread) {
    struct shape_t {
        int M, N, K;
    };
    const shape_t shapes[]
            = {{2, 31, 9}, {13, 64, 33}, {50, 70, 96}, {301, 45, 20}};
    constexpr int kPackNr = nat::kNativeLayoutPackNr;
    uint32_t seed = 41900;
    for (const types_t &t : {types_t {f32, f32, f32},
                 types_t {bf16, bf16, bf16}, types_t {bf16, bf16, f32}}) {
        if (!runs_here(t.wei)) continue;
        for (const shape_t &sh : shapes)
            for (const bool plain : {true, false}) {
                SCOPED_TRACE(name_of(t) + " M " + std::to_string(sh.M) + " N "
                        + std::to_string(sh.N) + " K " + std::to_string(sh.K)
                        + (plain ? "" : " bias and relu"));
                const int M = sh.M, N = sh.N, K = sh.K;
                const batch_t d(t, 3, 3, M, N, K, seed += 7);
                const nt::buffer_t bias
                        = nt::random_buffer(f32, N, seed + 3, -1.0f, 1.0f);
                mm::matmul_params p = d.params(1);
                if (!plain) {
                    p.dtypes.bias = f32;
                    mm::matmul_post_op relu;
                    relu.po_type = post_op_type_t::relu;
                    p.postop_.push_back(relu);
                }
                const void *bp = plain ? nullptr : bias.get();
                // The weights in the native layout, and the params of a tile.
                const size_t one
                        = nat::native_packed_bytes(t.wei, K, N, kPackNr);
                ASSERT_GT(one, 0u);
                nt::buffer_t packed = nt::make_buffer(one * 3);
                for (int b = 0; b < 3; ++b)
                    ASSERT_EQ(nat::native_pack_weight(t.wei, d.wei_of(b, d.wei),
                                      K, N, d.ldb(), kPackNr, false,
                                      packed.as<uint8_t>() + b * one, 1),
                            status_t::success);
                mm::matmul_params tile = p;
                mm::bmm::bmm_native_tile_params(tile, 0, 0, M, M, N);
                nt::buffer_t want = nt::make_buffer(d.dst_bytes());
                nt::buffer_t got = nt::make_buffer(d.dst_bytes());
                std::memset(want.get(), 0x5A, d.dst_bytes());
                nat::native_matrix_tiles_t tiles;
                ASSERT_TRUE(nat::native_layout_prepare(tiles, 'r', false, M, N,
                        K, 1.0f, d.src_of(0), d.lda(), packed.get(), bp, 0.0f,
                        got.get(), d.ldc(), tile));
                ASSERT_TRUE(tiles.ready());
                for (int b = 0; b < 3; ++b)
                    ASSERT_EQ(native_single(d, b, [&](int) { return p; },
                                      d.dst_of(b, want), bp),
                            status_t::success);
                // Whole matrices.
                std::memset(got.get(), 0x5A, d.dst_bytes());
                for (int b = 0; b < 3; ++b)
                    ASSERT_EQ(tiles.run(d.src_of(b),
                                      packed.as<uint8_t>() + b * one,
                                      d.dst_of(b, got)),
                            status_t::success);
                EXPECT_EQ(std::memcmp(got.get(), want.get(), d.dst_bytes()), 0);
                // Each matrix in two parts, at every row: after the first
                // part the other rows are as they were.
                const size_t row_bytes
                        = static_cast<size_t>(d.ldc()) * nt::dt_bytes(t.dst);
                int bad = 0;
                for (int cut = 1; cut < M; cut += M > 40 ? 17 : 1) {
                    std::memset(got.get(), 0x5A, d.dst_bytes());
                    for (int b = 0; b < 3; ++b)
                        ASSERT_EQ(tiles.run_rows(d.src_of(b),
                                          packed.as<uint8_t>() + b * one,
                                          d.dst_of(b, got), 0, cut),
                                status_t::success);
                    for (int b = 0; b < 3; ++b) {
                        const uint8_t *g = static_cast<const uint8_t *>(
                                d.dst_of(b, got));
                        const uint8_t *w = static_cast<const uint8_t *>(
                                d.dst_of(b, want));
                        bad += std::memcmp(g, w, cut * row_bytes) != 0;
                        for (size_t i = cut * row_bytes; i < M * row_bytes; ++i)
                            bad += g[i] != 0x5A;
                    }
                    for (int b = 0; b < 3; ++b)
                        ASSERT_EQ(tiles.run_rows(d.src_of(b),
                                          packed.as<uint8_t>() + b * one,
                                          d.dst_of(b, got), cut, M - cut),
                                status_t::success);
                    bad += std::memcmp(got.get(), want.get(), d.dst_bytes())
                            != 0;
                }
                EXPECT_EQ(bad, 0);
                // An f32 call that only stores its sums reads the raw
                // weight where it lies, whole and in two parts.
                EXPECT_EQ(tiles.reads_raw(), plain && t.wei == f32);
                if (tiles.reads_raw()) {
                    std::memset(got.get(), 0x5A, d.dst_bytes());
                    for (int b = 0; b < 3; ++b) {
                        const int cut = b == 0 ? M : (M + b) / 2;
                        ASSERT_EQ(tiles.run_rows_raw(d.src_of(b),
                                          d.wei_of(b, d.wei), d.ldb(),
                                          d.dst_of(b, got), 0, cut),
                                status_t::success);
                        if (cut < M) {
                            ASSERT_EQ(tiles.run_rows_raw(d.src_of(b),
                                              d.wei_of(b, d.wei), d.ldb(),
                                              d.dst_of(b, got), cut, M - cut),
                                    status_t::success);
                        }
                    }
                    EXPECT_EQ(std::memcmp(got.get(), want.get(), d.dst_bytes()),
                            0);
                    // A thread whose rows all read raw weights never runs
                    // rows of a pack: the call it prepares makes the block
                    // of its last columns when asked, and no units.
                    nat::native_matrix_tiles_t raw_only;
                    ASSERT_TRUE(nat::native_layout_prepare(raw_only, 'r', false,
                            M, N, K, 1.0f, d.src_of(0), d.lda(), packed.get(),
                            bp, 0.0f, got.get(), d.ldc(), tile));
                    ASSERT_TRUE(raw_only.reads_raw());
                    std::memset(got.get(), 0x5A, d.dst_bytes());
                    for (int b = 0; b < 3; ++b)
                        ASSERT_EQ(raw_only.run_rows_raw(d.src_of(b),
                                          d.wei_of(b, d.wei), d.ldb(),
                                          d.dst_of(b, got), 0, M),
                                status_t::success);
                    EXPECT_EQ(std::memcmp(got.get(), want.get(), d.dst_bytes()),
                            0);
                }
                // No call with a softmax, whose rows the tiles of one call
                // count: turned away by its post-ops.
                {
                    nat::native_matrix_tiles_t soft;
                    mm::matmul_params with_softmax = tile;
                    mm::matmul_post_op softmax;
                    softmax.po_type = post_op_type_t::softmax;
                    with_softmax.postop_.push_back(softmax);
                    EXPECT_FALSE(nat::native_layout_prepare(soft, 'r', false, M,
                            N, K, 1.0f, d.src_of(0), d.lda(), packed.get(), bp,
                            0.0f, got.get(), d.ldc(), with_softmax));
                    EXPECT_FALSE(soft.ready());
                    EXPECT_FALSE(soft.reads_raw());
                }
                // No call of one row, and none of a transposed source.
                nat::native_matrix_tiles_t none;
                mm::matmul_params row = p;
                mm::bmm::bmm_native_tile_params(row, 0, 0, 1, 1, N);
                EXPECT_FALSE(nat::native_layout_prepare(none, 'r', false, 1, N,
                        K, 1.0f, d.src_of(0), d.lda(), packed.get(), bp, 0.0f,
                        got.get(), d.ldc(), row));
                EXPECT_FALSE(none.ready());
                if (M <= K) {
                    EXPECT_FALSE(nat::native_layout_prepare(none, 'r', true, M,
                            N, K, 1.0f, d.src_of(0), d.lda(), packed.get(), bp,
                            0.0f, got.get(), d.ldc(), tile));
                    EXPECT_FALSE(none.ready());
                }
                ::reset_grp_matmul_caches();
            }
    }
    // An INT8 call prepares none: its tiles run as calls of their own.
    if (runs_here(s8)) {
        const batch_t d(types_t {s8, s8, f32}, 2, 2, 13, 64, 33, seed += 7);
        mm::matmul_params tile = d.params(1);
        mm::bmm::bmm_native_tile_params(tile, 0, 0, d.M, d.M, d.N);
        const size_t one = nat::native_packed_bytes(s8, d.K, d.N, kPackNr);
        nt::buffer_t packed = nt::make_buffer(one);
        ASSERT_EQ(nat::native_pack_weight(s8, d.wei_of(0, d.wei), d.K, d.N,
                          d.ldb(), kPackNr, false, packed.get(), 1),
                status_t::success);
        nt::buffer_t got = nt::make_buffer(d.dst_bytes());
        nat::native_matrix_tiles_t none;
        EXPECT_FALSE(nat::native_layout_prepare(none, 'r', false, d.M, d.N, d.K,
                1.0f, d.src_of(0), d.lda(), packed.get(), nullptr, 0.0f,
                got.get(), d.ldc(), tile));
        EXPECT_FALSE(none.ready());
    }
}

// The matrices of a batch lie where the call says: leading dimensions and
// batch strides wider than the matrices, and weights stored [N, K].
TEST_F(NativeBatched, StridesAndTransposedWeights) {
    uint32_t seed = 42000;
    bool ran = false;
    for (const types_t &t : kTypes) {
        if (!runs_here(t.wei)) continue;
        ran = true;
        for (const bool transB : {false, true})
            for (const int pad : {0, 5}) {
                SCOPED_TRACE(name_of(t) + (transB ? " transB" : "") + " pad "
                        + std::to_string(pad));
                const batch_t d(t, 3, 3, 21, 45, 80, seed += 7, transB, pad);
                const mm::matmul_params p = d.params(4);
                nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
                nt::buffer_t want = nt::make_buffer(d.dst_bytes());
                // What a call leaves between the rows and matrices of dst.
                std::memset(dst.get(), 0x5A, d.dst_bytes());
                std::memset(want.get(), 0x5A, d.dst_bytes());
                on();
                ASSERT_EQ(d.run(p, dst), status_t::success);
                EXPECT_TRUE(d.weights_kept());
                for (int b = 0; b < d.batches(); ++b) {
                    ASSERT_EQ(native_single(d, b, [&](int) { return p; },
                                      d.dst_of(b, want)),
                            status_t::success);
                    EXPECT_TRUE(d.matches_reference(b, p, dst));
                }
                // The values, and every byte between them.
                EXPECT_EQ(std::memcmp(dst.get(), want.get(), d.dst_bytes()), 0);
                ::reset_grp_matmul_caches();
            }
    }
    if (!ran) GTEST_SKIP() << "no native ISA for any tested weight type";
}

nt::buffer_t prepacks_of(const batch_t &d, size_t &stride,
        data_type_t packed_src = data_type_t::none);

// Batch_B may describe several logical weights while a zero stride explicitly
// shares the first one, for raw and native-prepacked calls.
TEST_F(NativeBatched, ZeroWeightStrideSharesOneWeight) {
    if (!runs_here(bf16)) GTEST_SKIP() << "needs AVX512-BF16";
    const int B = 3;
    const batch_t d(types_t {bf16, bf16, bf16}, B, B, 9, 48, 64, 42500);
    const mm::matmul_params raw_p = d.params(4);
    nt::buffer_t want = nt::make_buffer(d.dst_bytes());
    for (int b = 0; b < B; ++b) {
        mm::matmul_params p = raw_p;
        p.lowoha_algo = matmul_algo_t::native_brgemm_blocked;
        p.weight_cache_type = 0;
        nt::call_t c = d.one(b, p, d.dst_of(b, want));
        c.wei = d.wei.get();
        ASSERT_EQ(nt::run_matmul(c), status_t::success);
    }
    mm::matmul_batch_params_t batch;
    batch.Batch_A = B;
    batch.Batch_B = B;
    batch.batch_stride_wei = 0;
    nt::buffer_t raw = nt::make_buffer(d.dst_bytes());
    on();
    ASSERT_EQ(mm::matmul_direct('r', false, false, d.M, d.N, d.K, 1.0f,
                      d.src.get(), d.lda(), d.wei.get(), d.ldb(), nullptr, 0.0f,
                      raw.get(), d.ldc(), true, batch, raw_p),
            status_t::success);
    for (int b = 0; b < B; ++b)
        EXPECT_TRUE(d.same_bits(b, raw, want));

    size_t stride = 0;
    const nt::buffer_t packed = prepacks_of(d, stride);
    ASSERT_NE(packed.get(), nullptr);
    mm::matmul_params packed_p = raw_p;
    packed_p.mem_format_b = 'r';
    packed_p.reorder_format.format
            = zendnnl::lowoha::packed_format::native_brgemm;
    packed_p.lowoha_algo = matmul_algo_t::native_brgemm_blocked;
    packed_p.wei_buffer_capacity_bytes = stride - 128;
    nt::buffer_t prepacked = nt::make_buffer(d.dst_bytes());
    ASSERT_EQ(mm::matmul_direct('r', false, false, d.M, d.N, d.K, 1.0f,
                      d.src.get(), d.lda(), packed.get(), d.N, nullptr, 0.0f,
                      prepacked.get(), d.ldc(), true, batch, packed_p),
            status_t::success);
    for (int b = 0; b < B; ++b)
        EXPECT_TRUE(d.same_bits(b, prepacked, want));
}

// The post-ops of a batched call are those of each tile: a bias and a relu,
// a binary operand of the batch ({batch, M, N}: the rows of the tile's
// matrix), one every matrix shares ({M, N}), a row of N values, and a sum
// over what dst held.
TEST_F(NativeBatched, PostOpsOfTheTiles) {
    if (!runs_here(bf16)) GTEST_SKIP() << "needs AVX512-BF16";
    enum class what_t { bias_relu, operand_3d, operand_2d, operand_row, sum };
    struct form_t {
        const char *name;
        what_t what;
    };
    const form_t forms[] = {{"bias and relu", what_t::bias_relu},
            {"a binary operand of the batch", what_t::operand_3d},
            {"a binary operand the batch shares", what_t::operand_2d},
            {"a row operand", what_t::operand_row}, {"sum", what_t::sum}};
    uint32_t seed = 43000;
    for (const types_t &t : {types_t {f32, f32, f32},
                 types_t {bf16, bf16, bf16}, types_t {u8, s8, f32}}) {
        if (!runs_here(t.wei)) continue;
        for (const form_t &f : forms) {
            SCOPED_TRACE(name_of(t) + " " + f.name);
            // 53 rows a matrix on eight threads: the three shares its rows
            // keep busy, of 36, 36 and 34 rows, which end at row 36 of the
            // first matrix and at row 19 of the second.
            const int B = 2, M = 53, N = 70, K = 64;
            const batch_t d(t, B, B, M, N, K, seed += 7);
            const nt::buffer_t bias
                    = nt::random_buffer(f32, N, seed + 3, -1, 1);
            const nt::buffer_t operand = nt::random_buffer(
                    f32, static_cast<size_t>(B) * M * N, seed + 4, 0.5f, 1.5f);
            const nt::buffer_t held = nt::random_buffer(
                    t.dst, d.dst_stride() * B, seed + 5, -1.0f, 1.0f);
            const void *b_ptr
                    = f.what == what_t::bias_relu ? bias.get() : nullptr;
            // The params of the batched call (b < 0) or of matrix b alone.
            const auto params_of = [&](int b) {
                mm::matmul_params p = d.params(8);
                if (f.what == what_t::bias_relu) p.dtypes.bias = f32;
                mm::matmul_post_op po;
                switch (f.what) {
                    case what_t::bias_relu:
                        po.po_type = post_op_type_t::relu;
                        break;
                    case what_t::operand_3d:
                        po.po_type = post_op_type_t::binary_add;
                        po.dtype = f32;
                        po.buff = operand.as<float>()
                                + (b < 0 ? 0 : b) * static_cast<size_t>(M) * N;
                        if (b < 0)
                            po.dims = {B, M, N};
                        else
                            po.dims = {M, N};
                        break;
                    case what_t::operand_2d:
                        po.po_type = post_op_type_t::binary_mul;
                        po.dtype = f32;
                        po.buff = operand.get();
                        po.dims = {M, N};
                        break;
                    case what_t::operand_row:
                        po.po_type = post_op_type_t::binary_mul;
                        po.dtype = f32;
                        po.buff = operand.get();
                        po.dims = {1, N};
                        break;
                    case what_t::sum:
                        po.po_type = post_op_type_t::sum;
                        po.alpha = 0.5f;
                        break;
                }
                p.postop_.push_back(po);
                return p;
            };
            nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
            nt::buffer_t want = nt::make_buffer(d.dst_bytes());
            std::memcpy(dst.get(), held.get(), d.dst_bytes());
            std::memcpy(want.get(), held.get(), d.dst_bytes());
            on();
            ASSERT_EQ(d.run(params_of(-1), dst, b_ptr), status_t::success);
            for (int b = 0; b < B; ++b) {
                ASSERT_EQ(native_single(
                                  d, b, params_of, d.dst_of(b, want), b_ptr),
                        status_t::success);
                EXPECT_TRUE(d.same_bits(b, dst, want));
            }
            ::reset_grp_matmul_caches();
        }
    }
}

// Every binary operation accepts one matrix broadcast over the batch or one
// matrix per output batch.  A shorter leading batch dimension is rejected
// before a tile can offset past the operand.
TEST_F(NativeBatched, BinaryOperandCoversTheBatch) {
    if (!runs_here(f32)) GTEST_SKIP() << "needs AVX-512";
    const int B = 3, M = 2, N = 2;
    const batch_t d(types_t {f32, f32, f32}, B, B, M, N, 8, 43900);
    std::vector<float> operand(static_cast<size_t>(B) * M * N);
    for (size_t i = 0; i < operand.size(); ++i)
        operand[i] = 1.0f + static_cast<float>(i) / 32.0f;
    for (const post_op_type_t binary :
            {post_op_type_t::binary_add, post_op_type_t::binary_mul,
                    post_op_type_t::binary_sub, post_op_type_t::binary_div}) {
        SCOPED_TRACE(static_cast<int>(binary));
        const auto params = [&](int described_batch, int matrix) {
            mm::matmul_params p = d.params(4);
            mm::matmul_post_op po;
            po.po_type = binary;
            po.buff = operand.data()
                    + (matrix < 0 || described_batch == 1
                                    ? 0
                                    : static_cast<size_t>(matrix) * M * N);
            po.dtype = f32;
            po.dims = matrix < 0 ? std::vector<int64_t> {described_batch, M, N}
                                 : std::vector<int64_t> {M, N};
            p.postop_.push_back(po);
            return p;
        };
        nt::buffer_t short_dst = nt::make_buffer(d.dst_bytes());
        std::memset(short_dst.get(), 0x5A, short_dst.bytes);
        on();
        EXPECT_EQ(d.run(params(B - 1, -1), short_dst), status_t::unimplemented);
        const uint8_t *bytes = short_dst.as<uint8_t>();
        EXPECT_TRUE(std::all_of(bytes, bytes + short_dst.bytes,
                [](uint8_t v) { return v == 0x5A; }));
        for (const std::vector<int64_t> &bad_dims :
                {std::vector<int64_t> {B, 1, M, N},
                        std::vector<int64_t> {B, 1, 1, N},
                        std::vector<int64_t> {M, 1},
                        std::vector<int64_t> {B, M, 1}}) {
            SCOPED_TRACE("bad rank/shape " + std::to_string(bad_dims.size()));
            mm::matmul_params bad = d.params(4);
            mm::matmul_post_op po;
            po.po_type = binary;
            po.buff = operand.data();
            po.dtype = f32;
            po.dims = bad_dims;
            bad.postop_.push_back(po);
            nt::buffer_t bad_dst = nt::make_buffer(d.dst_bytes());
            std::memset(bad_dst.get(), 0x5A, bad_dst.bytes);
            EXPECT_EQ(d.run(bad, bad_dst), status_t::unimplemented);
            const uint8_t *bad_bytes = bad_dst.as<uint8_t>();
            EXPECT_TRUE(std::all_of(bad_bytes, bad_bytes + bad_dst.bytes,
                    [](uint8_t v) { return v == 0x5A; }));
        }

        for (const int described_batch : {1, B}) {
            SCOPED_TRACE("operand batch " + std::to_string(described_batch));
            nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
            nt::buffer_t want = nt::make_buffer(d.dst_bytes());
            ASSERT_EQ(
                    d.run(params(described_batch, -1), dst), status_t::success);
            for (int b = 0; b < B; ++b) {
                ASSERT_EQ(native_single(d, b,
                                  [&](int) {
                    return params(described_batch, b);
                }, d.dst_of(b, want)),
                        status_t::success);
                EXPECT_TRUE(d.same_bits(b, dst, want));
            }
        }
    }
    ::reset_grp_matmul_caches();
}

// A raw batched pack never reads a buffer another backend rewrote in place,
// including a later matrix of the batch.
TEST_F(NativeBatched, ForeignInPlaceImageIsNotPackedAsRaw) {
    if (!runs_here(f32)) GTEST_SKIP() << "needs AVX-512";
    const int B = 2;
    const batch_t d(types_t {f32, f32, f32}, B, B, 5, 40, 48, 43950);
    for (const mm::weight_rewriter by :
            {mm::weight_rewriter::aocl, mm::weight_rewriter::onednn}) {
        SCOPED_TRACE(static_cast<int>(by));
        mm::record_weights_rewritten_in_place(d.wei_of(1, d.wei), by);
        nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
        std::memset(dst.get(), 0x5A, dst.bytes);
        on();
        const status_t st = d.run(d.params(4), dst);
        mm::forget_weights_rewritten_in_place(by);
        EXPECT_EQ(st, status_t::failure);
        const uint8_t *bytes = dst.as<uint8_t>();
        EXPECT_TRUE(std::all_of(
                bytes, bytes + dst.bytes, [](uint8_t v) { return v == 0x5A; }));
    }
    ::reset_grp_matmul_caches();
}

// A batched call of beta 1 over its dst (alpha 1, no bias or post-op), whose
// tiles take beta as an add of their rows of dst: each matrix has the bits of
// one native call of beta 1 over the same dst, and the reference kernel's
// acc + 1 * dst, at one row, at M the layer splits over the threads of a
// batch (13 rows over four: tiles of 4, 4, 4 and 1 rows) and at M it leaves
// whole, over padded rows and matrices, which keep their bytes.
TEST_F(NativeBatched, BetaOneAddsTheDstOfEachTile) {
    struct shape_t {
        int M, threads;
    };
    const shape_t shapes[] = {{1, 4}, {13, 8}, {13, 1}};
    uint32_t seed = 43500;
    for (const types_t &t : {types_t {f32, f32, f32},
                 types_t {bf16, bf16, bf16}, types_t {bf16, bf16, f32}}) {
        if (!runs_here(t.wei)) continue;
        for (const shape_t &s : shapes) {
            SCOPED_TRACE(name_of(t) + " M " + std::to_string(s.M) + " threads "
                    + std::to_string(s.threads));
            batch_t d(t, 2, 2, s.M, 70, 96, seed += 7, false, 3);
            d.beta = 1.0f;
            const mm::matmul_params p = d.params(s.threads);
            const nt::buffer_t held = nt::random_buffer(t.dst,
                    d.dst_bytes() / nt::dt_bytes(t.dst), seed + 5, -1.0f, 1.0f);
            nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
            nt::buffer_t want = nt::make_buffer(d.dst_bytes());
            std::memcpy(dst.get(), held.get(), d.dst_bytes());
            std::memcpy(want.get(), held.get(), d.dst_bytes());
            on();
            ASSERT_EQ(d.run(p, dst), status_t::success);
            for (int b = 0; b < d.batches(); ++b) {
                ASSERT_EQ(native_single(d, b, [&](int) { return p; },
                                  d.dst_of(b, want)),
                        status_t::success);
                EXPECT_TRUE(d.matches_reference(b, p, dst, nullptr, &held));
            }
            EXPECT_EQ(std::memcmp(dst.get(), want.get(), d.dst_bytes()), 0);
            ::reset_grp_matmul_caches();
        }
    }
}

// The batched algorithm selects the kernel of the tiles: the native BRGEMM
// where ZENDNNL_BMM_ALGO names it by either native ID, or names none in a
// process whose ZENDNNL_MATMUL_ALGO is 3 or 6 (each runs the same tiles, on
// weights packed for the call).  A process that names no native algorithm
// keeps a batched call off it, as does another batched algorithm and an
// algorithm the call names.
TEST_F(NativeBatched, TheBatchedAlgorithmSelectsTheKernel) {
    if (!runs_here(bf16)) GTEST_SKIP() << "needs AVX512-BF16";
    const batch_t d(types_t {bf16, bf16, bf16}, 3, 3, 13, 70, 96, 44000);
    const mm::matmul_params p = d.params(4);
    nt::buffer_t native = nt::make_buffer(d.dst_bytes());
    for (int b = 0; b < d.batches(); ++b)
        ASSERT_EQ(native_single(
                          d, b, [&](int) { return p; }, d.dst_of(b, native)),
                status_t::success);
    nt::buffer_t before = nt::make_buffer(d.dst_bytes());
    off();
    EXPECT_FALSE(nat::native_bmm_selected(p));
    ASSERT_EQ(d.run(p, before), status_t::success);

    struct setting_t {
        const char *name;
        matmul_algo_t algo, bmm;
        bool native;
    };
    const setting_t settings[] = {
            {"ALGO=3", matmul_algo_t::native_brgemm_blocked,
                    matmul_algo_t::none, true},
            {"ALGO=6", matmul_algo_t::native_brgemm, matmul_algo_t::none, true},
            {"BMM_ALGO=3 under ALGO=1", kAlgoOffNative,
                    matmul_algo_t::native_brgemm_blocked, true},
            {"BMM_ALGO=3", matmul_algo_t::none,
                    matmul_algo_t::native_brgemm_blocked, true},
            {"BMM_ALGO=6 under ALGO=1", kAlgoOffNative,
                    matmul_algo_t::native_brgemm, true},
            {"BMM_ALGO=6", matmul_algo_t::none, matmul_algo_t::native_brgemm,
                    true},
            {"BMM_ALGO=4 under ALGO=3", matmul_algo_t::native_brgemm_blocked,
                    matmul_algo_t::aocl_dlp, false},
            {"unset", matmul_algo_t::none, matmul_algo_t::none, false},
            {"ALGO=1", kAlgoOffNative, matmul_algo_t::none, false},
    };
    for (const setting_t &s : settings) {
        SCOPED_TRACE(s.name);
        ::reset_grp_matmul_caches();
        algo(s.algo);
        bmm_algo(s.bmm);
        EXPECT_EQ(nat::native_bmm_selected(p), s.native);
        nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
        ASSERT_EQ(d.run(p, dst), status_t::success);
        for (int b = 0; b < d.batches(); ++b) {
            if (s.native) { EXPECT_TRUE(d.same_bits(b, dst, native)); }
            EXPECT_TRUE(d.matches_reference(b, p, dst));
        }
        EXPECT_TRUE(d.weights_kept());
    }
    // A call that names another algorithm keeps it.
    on();
    mm::matmul_params named = p;
    named.lowoha_algo = matmul_algo_t::aocl_dlp;
    EXPECT_FALSE(nat::native_bmm_selected(named));
}

// A batched call that names a native single-call ID still reaches the native
// BMM selected by the environment. This matters for an f16 destination on a
// base-ISA CPU without AVX512-FP16: the tiles can store it, while the
// single-call hand-back path cannot.
TEST_F(NativeBatched, NamedNativeCallUsesSelectedBmmBeforeF16IsaFallback) {
    if (!runs_here(bf16)) GTEST_SKIP() << "needs AVX512-BF16";
    if (zendnnl::common::zendnnl_platform_info().get_avx512_f16_status())
        GTEST_SKIP() << "regression is specific to no AVX512-FP16";
    const batch_t d(types_t {bf16, bf16, f16}, 2, 2, 7, 40, 64, 47400);
    const mm::matmul_params base = d.params(4);
    nt::buffer_t want = nt::make_buffer(d.dst_bytes());
    on();
    ASSERT_EQ(d.run(base, want), status_t::success);
    for (const matmul_algo_t process :
            {matmul_algo_t::native_brgemm_blocked, kAlgoOffNative})
        for (const matmul_algo_t bmm :
                {matmul_algo_t::none, matmul_algo_t::native_brgemm_blocked})
            for (const matmul_algo_t named :
                    {matmul_algo_t::native_brgemm_blocked,
                            matmul_algo_t::native_brgemm}) {
                if (process == kAlgoOffNative && bmm == matmul_algo_t::none)
                    continue;
                SCOPED_TRACE("process "
                        + std::to_string(static_cast<int>(process)) + " bmm "
                        + std::to_string(static_cast<int>(bmm)) + " named "
                        + std::to_string(static_cast<int>(named)));
                algo(process);
                bmm_algo(bmm);
                mm::matmul_params p = base;
                p.lowoha_algo = named;
                nt::buffer_t got = nt::make_buffer(d.dst_bytes());
                ASSERT_EQ(d.run(p, got), status_t::success);
                for (int matrix = 0; matrix < d.batches(); ++matrix)
                    EXPECT_TRUE(d.same_bits(matrix, got, want));
            }
    off();
    for (const matmul_algo_t named : {matmul_algo_t::native_brgemm_blocked,
                 matmul_algo_t::native_brgemm}) {
        mm::matmul_params p = base;
        p.lowoha_algo = named;
        nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
        std::memset(dst.get(), 0x5A, dst.bytes);
        EXPECT_EQ(d.run(p, dst), status_t::unimplemented);
        EXPECT_TRUE(
                std::all_of(dst.as<uint8_t>(), dst.as<uint8_t>() + dst.bytes,
                        [](uint8_t v) { return v == 0x5A; }));
    }
}

// A BMM-only setting does not suppress the independent automatic native
// default of a supported single F32 call.
TEST_F(NativeBatched, BmmAlgorithmDoesNotSuppressSingleCallNativeDefault) {
    if (!runs_here(f32)) GTEST_SKIP() << "needs AVX-512";
    const batch_t d(types_t {f32, f32, f32}, 1, 1, 3, 16, 16, 44900);
    mm::matmul_params p = d.params(4);
    mm::matmul_post_op clip;
    clip.po_type = post_op_type_t::clip;
    clip.alpha = 0.0f;
    clip.beta = std::numeric_limits<float>::infinity();
    p.postop_.push_back(clip);
    algo(matmul_algo_t::none);
    bmm_algo(matmul_algo_t::native_brgemm_blocked);
    nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
    std::memset(dst.get(), 0x5A, dst.bytes);
    EXPECT_TRUE(nt::native_selected(p));
    EXPECT_EQ(d.run(p, dst), status_t::success);
    const uint8_t *bytes = dst.as<uint8_t>();
    EXPECT_FALSE(std::all_of(
            bytes, bytes + dst.bytes, [](uint8_t v) { return v == 0x5A; }));
}

// Native BMM selection is terminal: a form the native tiles do not run
// returns unimplemented with dst untouched, never success from a fallback
// backend that has no kernel.
TEST_F(NativeBatched, ACallItDoesNotRunFailsWithoutFallback) {
    if (!runs_here(s8) || !runs_here(bf16))
        GTEST_SKIP() << "needs AVX512-BF16 and AVX512-VNNI";
    enum class what_t { none, weight_zero_point, pooling };
    struct form_t {
        const char *name;
        what_t what;
        types_t t;
    };
    const form_t forms[] = {
            {"a weight zero point", what_t::weight_zero_point, {u8, s8, f32}},
            {"a pooling post-op", what_t::pooling, {bf16, bf16, f32}},
            {"BF16 source and F32 weight", what_t::none, {bf16, f32, f32}},
            {"F32 source and BF16 weight", what_t::none, {f32, bf16, f32}}};
    uint32_t seed = 45000;
    int32_t wei_zp = 2;
    for (const form_t &f : forms) {
        SCOPED_TRACE(f.name);
        const batch_t d(f.t, 2, 2, 24, 70, 64, seed += 7);
        mm::matmul_params p = d.params(4);
        if (f.what == what_t::weight_zero_point) {
            p.quant_params.wei_zp.buff = &wei_zp;
            p.quant_params.wei_zp.dt = data_type_t::s32;
            p.quant_params.wei_zp.dims = {1};
        } else if (f.what == what_t::pooling) {
            mm::matmul_post_op pool;
            pool.po_type = post_op_type_t::pooling;
            p.postop_.push_back(pool);
        }
        nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
        std::memset(dst.get(), 0x5A, d.dst_bytes());
        on();
        EXPECT_EQ(d.run(p, dst), status_t::unimplemented);
        const uint8_t *bytes = dst.as<uint8_t>();
        EXPECT_TRUE(std::all_of(bytes, bytes + d.dst_bytes(),
                [](uint8_t v) { return v == 0x5A; }));
        EXPECT_EQ(nt::native_layouts(d.wei.get()), 0u);
        EXPECT_TRUE(d.weights_kept());
        ::reset_grp_matmul_caches();
    }
    {
        SCOPED_TRACE("column-major");
        const batch_t d(types_t {f32, f32, f32}, 2, 2, 8, 16, 12, seed);
        mm::matmul_batch_params_t batch;
        batch.Batch_A = 2;
        batch.Batch_B = 2;
        nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
        std::memset(dst.get(), 0x5A, dst.bytes);
        on();
        EXPECT_EQ(mm::matmul_direct('c', false, false, d.M, d.N, d.K, 1.0f,
                          d.src.get(), d.M, d.wei.get(), d.K, nullptr, 0.0f,
                          dst.get(), d.M, false, batch, d.params(4)),
                status_t::unimplemented);
        EXPECT_TRUE(
                std::all_of(dst.as<uint8_t>(), dst.as<uint8_t>() + dst.bytes,
                        [](uint8_t v) { return v == 0x5A; }));
        EXPECT_TRUE(d.weights_kept());
    }
}

/// The native prepacks (reorder_direct prepacks of algo native_brgemm) of
/// the weights of d, stride bytes apart, with what a call leaves between
/// them; empty when a prepack fails.
nt::buffer_t prepacks_of(
        const batch_t &d, size_t &stride, data_type_t packed_src) {
    ro::reorder_params_t rp;
    rp.is_prepack = true;
    rp.prepack.format_tag.format
            = zendnnl::lowoha::packed_format::native_brgemm;
    rp.prepack.wei_dtype = d.t.wei;
    rp.prepack.src_dtype
            = packed_src == data_type_t::none ? d.t.src : packed_src;
    rp.prepack.K = d.K;
    rp.prepack.N = d.N;
    rp.prepack.ldb = d.ldb();
    rp.prepack.transposed = d.transB;
    const size_t one = ro::weight_prepack_size(rp);
    if (one == 0) return {};
    // A prepack and a gap after it.
    stride = one + 128;
    nt::buffer_t packed = nt::make_buffer(stride * d.batch_b);
    std::memset(packed.get(), 0x5A, packed.bytes);
    for (int b = 0; b < d.batch_b; ++b)
        if (ro::reorder_direct(d.wei_of(b, d.wei),
                    packed.as<uint8_t>() + static_cast<size_t>(b) * stride, rp)
                != status_t::success)
            return {};
    return packed;
}

// A batched call on native prepacks, one per weight of the batch
// batch_stride_wei elements apart or one the batch shares, runs its tiles on
// the native BRGEMM over them where they lie. Packed-format provenance wins
// over process-wide MatMul/BMM policy, so every setting below produces the
// bits of one native call per matrix on the raw weight. The prepacks keep
// their bytes in every case.
TEST_F(NativeBatched, PrepacksOfTheBatchAreReadWhereTheyLie) {
    uint32_t seed = 47000;
    bool ran = false;
    for (const types_t &t : kTypes) {
        if (!runs_here(t.wei)) continue;
        ran = true;
        for (const int batch_b : {1, 3})
            for (const bool transB : {false, true}) {
                SCOPED_TRACE(name_of(t) + " batch 3 x "
                        + std::to_string(batch_b) + (transB ? " transB" : ""));
                const int B = 3, M = 13, N = 70, K = 96;
                const batch_t d(t, B, batch_b, M, N, K, seed += 7, transB);
                size_t stride = 0;
                const nt::buffer_t packed = prepacks_of(d, stride);
                ASSERT_NE(packed.get(), nullptr);
                nt::buffer_t kept = nt::make_buffer(packed.bytes);
                std::memcpy(kept.get(), packed.get(), packed.bytes);
                const mm::matmul_params raw_p = d.params(4);
                mm::matmul_params p = raw_p;
                p.mem_format_b = 'r';
                p.reorder_format.format
                        = zendnnl::lowoha::packed_format::native_brgemm;
                p.lowoha_algo = matmul_algo_t::native_brgemm_blocked;
                mm::matmul_batch_params_t batch;
                batch.Batch_A = B;
                batch.Batch_B = batch_b;
                if (batch_b > 1)
                    batch.batch_stride_wei = stride / nt::dt_bytes(t.wei);
                nt::buffer_t want = nt::make_buffer(d.dst_bytes());
                on();
                for (int b = 0; b < B; ++b)
                    ASSERT_EQ(native_single(d, b, [&](int) { return raw_p; },
                                      d.dst_of(b, want)),
                            status_t::success);
                struct setting_t {
                    const char *name;
                    matmul_algo_t algo, bmm;
                    bool tiles;
                };
                const setting_t settings[] = {
                        {"ALGO=3", matmul_algo_t::native_brgemm_blocked,
                                matmul_algo_t::none, true},
                        {"BMM_ALGO=4 under ALGO=3",
                                matmul_algo_t::native_brgemm_blocked,
                                matmul_algo_t::aocl_dlp, true},
                        {"BMM_ALGO=3 under ALGO=1", kAlgoOffNative,
                                matmul_algo_t::native_brgemm_blocked, true},
                        {"ALGO=1", kAlgoOffNative, matmul_algo_t::none, false},
                        {"unset", matmul_algo_t::none, matmul_algo_t::none,
                                false},
                };
                for (const setting_t &s : settings) {
                    SCOPED_TRACE(s.name);
                    ::reset_grp_matmul_caches();
                    algo(s.algo);
                    bmm_algo(s.bmm);
                    EXPECT_EQ(nat::native_bmm_prepacks_selected(), s.tiles);
                    nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
                    std::memset(dst.get(), 0x5A, d.dst_bytes());
                    const status_t st = mm::matmul_direct('r', false, transB, M,
                            N, K, 1.0f, d.src.get(), d.lda(), packed.get(),
                            d.ldb(), nullptr, 0.0f, dst.get(), d.ldc(), true,
                            batch, p);
                    EXPECT_EQ(
                            std::memcmp(packed.get(), kept.get(), packed.bytes),
                            0);
                    ASSERT_EQ(st, status_t::success);
                    for (int b = 0; b < B; ++b)
                        EXPECT_TRUE(d.same_bits(b, dst, want));
                }
                ::reset_grp_matmul_caches();
            }
    }
    if (!ran) GTEST_SKIP() << "no native ISA for any tested weight type";
}

// A batch of native prepacks tells where each lies: without
// batch_stride_wei the call is refused and writes nothing.
TEST_F(NativeBatched, ABatchOfPrepacksNeedsItsStride) {
    if (!runs_here(f32)) GTEST_SKIP() << "no native kernels on this CPU";
    const batch_t d(types_t {f32, f32, f32}, 2, 2, 5, 40, 48, 47500);
    size_t stride = 0;
    const nt::buffer_t packed = prepacks_of(d, stride);
    ASSERT_NE(packed.get(), nullptr);
    mm::matmul_params p = d.params(2);
    p.mem_format_b = 'r';
    p.reorder_format.format = zendnnl::lowoha::packed_format::native_brgemm;
    p.lowoha_algo = matmul_algo_t::native_brgemm_blocked;
    mm::matmul_batch_params_t batch;
    batch.Batch_A = 2;
    batch.Batch_B = 2;
    nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
    std::memset(dst.get(), 0x5A, d.dst_bytes());
    nt::buffer_t before = nt::make_buffer(d.dst_bytes());
    std::memcpy(before.get(), dst.get(), d.dst_bytes());
    EXPECT_EQ(mm::matmul_direct('r', false, false, d.M, d.N, d.K, 1.0f,
                      d.src.get(), d.lda(), packed.get(), d.ldb(), nullptr,
                      0.0f, dst.get(), d.ldc(), true, batch, p),
            status_t::failure);
    EXPECT_EQ(std::memcmp(dst.get(), before.get(), d.dst_bytes()), 0);
}

// Distinct native prepacks occupy whole layout images: their nonzero stride
// covers one image, and a declared buffer capacity covers the last one.
TEST_F(NativeBatched, PrepackStrideAndCapacityCoverEveryImage) {
    if (!runs_here(f32)) GTEST_SKIP() << "no native kernels on this CPU";
    for (const data_type_t dt : {f32, bf16}) {
        if (!runs_here(dt)) continue;
        SCOPED_TRACE(dt_name(dt));
        const int B = 2;
        const batch_t d(types_t {dt, dt, dt}, B, B, 5, 40, 48,
                47600 + static_cast<uint32_t>(dt));
        size_t stride = 0;
        const nt::buffer_t packed = prepacks_of(d, stride);
        ASSERT_NE(packed.get(), nullptr);
        const size_t elem = nt::dt_bytes(dt);
        const size_t one = stride - 128;
        ASSERT_EQ(one % elem, 0u);
        ASSERT_EQ(stride % elem, 0u);
        mm::matmul_params base = d.params(2);
        base.mem_format_b = 'r';
        base.reorder_format.format
                = zendnnl::lowoha::packed_format::native_brgemm;
        base.lowoha_algo = matmul_algo_t::native_brgemm_blocked;
        mm::matmul_batch_params_t batch;
        batch.Batch_A = B;
        batch.Batch_B = B;
        const auto run = [&](size_t stride_elements, size_t capacity,
                                 nt::buffer_t &dst) {
            mm::matmul_params p = base;
            p.wei_buffer_capacity_bytes = capacity;
            batch.batch_stride_wei = stride_elements;
            return mm::matmul_direct('r', false, false, d.M, d.N, d.K, 1.0f,
                    d.src.get(), d.lda(), packed.get(), d.ldb(), nullptr, 0.0f,
                    dst.get(), d.ldc(), true, batch, p);
        };
        on();
        nt::buffer_t got = nt::make_buffer(d.dst_bytes());
        ASSERT_EQ(run(stride / elem, packed.bytes, got), status_t::success);
        nt::buffer_t want = nt::make_buffer(d.dst_bytes());
        const mm::matmul_params raw = d.params(2);
        for (int b = 0; b < B; ++b) {
            ASSERT_EQ(native_single(d, b, [&](int) { return raw; },
                              d.dst_of(b, want)),
                    status_t::success);
            EXPECT_TRUE(d.same_bits(b, got, want));
        }
        const auto refused = [&](size_t stride_elements, size_t capacity) {
            nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
            std::memset(dst.get(), 0x5A, dst.bytes);
            EXPECT_EQ(run(stride_elements, capacity, dst), status_t::failure);
            const uint8_t *bytes = dst.as<uint8_t>();
            EXPECT_TRUE(std::all_of(bytes, bytes + dst.bytes,
                    [](uint8_t v) { return v == 0x5A; }));
        };
        refused(one / elem - 1, packed.bytes);
        refused(stride / elem, stride + one - 1);
        refused(std::numeric_limits<size_t>::max(), packed.bytes);
        ::reset_grp_matmul_caches();
    }
}

// A batched call on an s8 source with one scale per row ({M, 1}: the rows
// of every matrix of the batch), or one per row and group of K over weight
// scales of the same groups ({M, G} over {G, N}): each tile takes the scales
// of its rows, and the call has the bits of one native call per matrix, at
// one row, at M the layer splits and at M it leaves whole.
TEST_F(NativeBatched, SourceScalesPerRow) {
    if (!runs_here(s8)) GTEST_SKIP() << "needs AVX512-VNNI";
    struct shape_t {
        int M, threads, groups;
    };
    const shape_t shapes[] = {{1, 4, 1}, {13, 4, 1}, {37, 8, 1}, {37, 1, 1},
            {13, 4, 4}, {37, 8, 4}, {9, 1, 4}};
    const int N = 70;
    uint32_t seed = 47700;
    for (const shape_t &sh : shapes)
        for (const int batch_b : {1, 3}) {
            SCOPED_TRACE("M " + std::to_string(sh.M) + " threads "
                    + std::to_string(sh.threads) + " groups "
                    + std::to_string(sh.groups) + " batch 3 x "
                    + std::to_string(batch_b));
            const batch_t d(
                    types_t {s8, s8, f32}, 3, batch_b, sh.M, N, 96, seed += 7);
            const nt::buffer_t scales = nt::random_buffer(f32,
                    static_cast<size_t>(sh.M) * sh.groups, seed + 3, 0.01f,
                    0.09f);
            const nt::buffer_t group_scales
                    = nt::random_buffer(f32, static_cast<size_t>(sh.groups) * N,
                            seed + 4, 0.001f, 0.004f);
            mm::matmul_params p = d.params(sh.threads);
            auto &q = p.quant_params;
            q.src_scale.buff = scales.get();
            q.src_scale.dims = {sh.M, sh.groups};
            if (sh.groups > 1) {
                q.wei_scale.buff = group_scales.get();
                q.wei_scale.dims = {sh.groups, N};
            }
            nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
            nt::buffer_t want = nt::make_buffer(d.dst_bytes());
            on();
            ASSERT_TRUE(nat::native_bmm_selected(p));
            ASSERT_EQ(d.run(p, dst), status_t::success);
            EXPECT_TRUE(d.weights_kept());
            for (int b = 0; b < d.batches(); ++b) {
                ASSERT_EQ(native_single(d, b, [&](int) { return p; },
                                  d.dst_of(b, want)),
                        status_t::success);
                EXPECT_TRUE(d.same_bits(b, dst, want));
                if (sh.groups == 1) {
                    EXPECT_TRUE(d.matches_reference(b, p, dst));
                    continue;
                }
                // Each group's integer sum times its source and weight
                // scales.
                const int8_t *a = static_cast<const int8_t *>(d.src_of(b));
                const int8_t *w
                        = static_cast<const int8_t *>(d.wei_of(b, d.raw));
                const float *ss = scales.as<float>();
                const float *ws = group_scales.as<float>();
                const float *got = static_cast<const float *>(d.dst_of(b, dst));
                const int group = d.K / sh.groups;
                int off = 0;
                for (int m = 0; m < sh.M; ++m)
                    for (int n = 0; n < N; ++n) {
                        double model = 0.0;
                        for (int g = 0; g < sh.groups; ++g) {
                            int32_t sum = 0;
                            for (int k = g * group; k < (g + 1) * group; ++k)
                                sum += static_cast<int32_t>(a[m * d.lda() + k])
                                        * w[k * d.ldb() + n];
                            model += static_cast<double>(sum)
                                    * ss[m * sh.groups + g] * ws[g * N + n];
                        }
                        const double v = got[m * d.ldc() + n];
                        if (std::fabs(v - model)
                                > 1e-4 * std::fabs(model) + 1e-4)
                            ++off;
                    }
                EXPECT_EQ(off, 0) << "matrix " << b
                                  << " is off the sum of its scaled groups";
            }
            ::reset_grp_matmul_caches();
        }
}

/// The scales of a batched source the call quantizes, in the three
/// dimensions of the source: one for the batch ({1, 1, 1}) or one per row
/// ({1, M, 1}).
struct quant_form_t {
    const char *name;
    bool per_row;
    bool u8_too; ///< also quantized to u8, with one zero point
};

const quant_form_t kQuantForms[]
        = {{"one scale", false, true}, {"a scale per row", true, true}};

// A batched call that quantizes its bf16 or f32 source over s8 weights
// (dynamic_quant, to s8, or to u8 with a zero point; one scale for the
// batch or one per row, in the dims of the batched source, {1, 1, 1} and
// {1, M, 1}): the batch is quantized once, as on any kernel, and the tiles
// run on the native BRGEMM over the quantized rows, at an M the layer
// splits and at one it leaves whole.  Each matrix has the bits of a native
// call on the rows, scales and zero point reorder_direct makes of the
// batch, and the values of the call under ZENDNNL_MATMUL_ALGO=1 (the same
// quantized rows on AOCL-DLP); the weights keep their bytes.
TEST_F(NativeBatched, ACallThatQuantizesItsSourceRunsOnTheTiles) {
    if (!runs_here(s8)) GTEST_SKIP() << "needs AVX512-VNNI";
    uint32_t seed = 48000;
    const int M = 13, N = 70, K = 96, batch_a = 3;
    struct run_t {
        const quant_form_t *form;
        data_type_t src_dt, compute;
        int batch_b, threads;
    };
    std::vector<run_t> runs;
    for (const quant_form_t &form : kQuantForms)
        for (const data_type_t src_dt : {bf16, f32})
            for (const data_type_t compute : {s8, u8})
                for (const int batch_b : {1, 3})
                    for (const int threads : {1, 4})
                        if (compute == s8 || form.u8_too)
                            runs.push_back(
                                    {&form, src_dt, compute, batch_b, threads});
    for (const run_t &r : runs) {
        SCOPED_TRACE(std::string(r.form->name) + ", " + dt_name(r.src_dt)
                + " quantized to " + dt_name(r.compute) + ", batch 3 x "
                + std::to_string(r.batch_b) + ", threads "
                + std::to_string(r.threads));
        const batch_t d(types_t {r.src_dt, s8, f32}, batch_a, r.batch_b, M, N,
                K, seed += 7);
        const std::vector<int64_t> dims = {1, r.form->per_row ? M : 1, 1};
        // The scales and the zero point the quantization makes go into
        // buffers of the call.
        std::vector<float> scale(r.form->per_row ? M : 1, 0.0f);
        std::vector<int32_t> zp(r.form->per_row ? M : 1, 0);
        const auto params = [&]() {
            mm::matmul_params p = d.params(r.threads);
            p.dynamic_quant = true;
            p.dtypes.compute = r.compute;
            auto &q = p.quant_params;
            q.src_scale.buff = scale.data();
            q.src_scale.dt = f32;
            q.src_scale.dims = dims;
            if (r.compute == u8) {
                q.src_zp.buff = zp.data();
                q.src_zp.dt = data_type_t::s32;
                q.src_zp.dims = dims;
            }
            return p;
        };
        nt::buffer_t before = nt::make_buffer(d.dst_bytes());
        nt::buffer_t now = nt::make_buffer(d.dst_bytes());
        const bool aocl_has_oracle = !(r.form->per_row && r.compute == u8);
        std::vector<float> off_scale;
        std::vector<int32_t> off_zp;
        if (aocl_has_oracle) {
            off();
            ASSERT_EQ(d.run(params(), before), status_t::success);
            off_scale = scale;
            off_zp = zp;
        }
        ::reset_grp_matmul_caches();
        on();
        std::fill(scale.begin(), scale.end(), 0.0f);
        std::fill(zp.begin(), zp.end(), 0);
        ASSERT_TRUE(nat::native_bmm_selected(params()));
        ASSERT_EQ(d.run(params(), now), status_t::success);
        for (const float v : scale)
            ASSERT_GT(v, 0.0f);
        if (aocl_has_oracle) {
            EXPECT_EQ(scale, off_scale);
            EXPECT_EQ(zp, off_zp);
        }
        EXPECT_TRUE(d.weights_kept());
        EXPECT_EQ(nt::native_layouts(d.wei.get()), 0u);

        // The rows, scales and zero point of the batch, by reorder_direct.
        std::vector<uint8_t> rows(static_cast<size_t>(batch_a) * M * K);
        std::vector<float> row_scale(scale.size(), 0.0f);
        std::vector<int32_t> row_zp(zp.size(), 0);
        ro::reorder_params_t rp;
        rp.src_dtype = r.src_dt;
        rp.dst_dtype = r.compute;
        rp.dynamic_quant = true;
        rp.num_threads = r.threads;
        rp.algo = ro::reorder_algo_t::native;
        rp.src_shape = {batch_a, M, K};
        rp.dst_shape = rp.src_shape;
        rp.quant_params.scale.buff = row_scale.data();
        rp.quant_params.scale.dt = f32;
        rp.quant_params.scale.dims = dims;
        if (r.compute == u8) {
            rp.quant_params.zero_point.buff = row_zp.data();
            rp.quant_params.zero_point.dt = data_type_t::s32;
            rp.quant_params.zero_point.dims = dims;
        }
        ASSERT_EQ(ro::reorder_direct(d.src.get(), rows.data(), rp),
                status_t::success);
        EXPECT_EQ(row_scale, scale);
        EXPECT_EQ(row_zp, zp);
        nt::buffer_t want = nt::make_buffer(d.dst_bytes());
        for (int b = 0; b < d.batches(); ++b) {
            mm::matmul_params p = d.params(r.threads);
            p.dtypes.src = r.compute;
            p.lowoha_algo = matmul_algo_t::native_brgemm_blocked;
            p.weight_cache_type = 0;
            auto &q = p.quant_params;
            q.src_scale.buff = row_scale.data();
            q.src_scale.dt = f32;
            if (r.form->per_row)
                q.src_scale.dims = {M, 1};
            else
                q.src_scale.dims = {1};
            if (r.compute == u8) {
                q.src_zp.buff = row_zp.data();
                q.src_zp.dt = data_type_t::s32;
                q.src_zp.dims = r.form->per_row ? std::vector<int64_t> {M, 1}
                                                : std::vector<int64_t> {1};
            }
            nt::call_t c = d.one(b, p, d.dst_of(b, want));
            c.src = rows.data() + static_cast<size_t>(b) * M * K;
            ASSERT_EQ(nt::run_matmul(c), status_t::success);
            EXPECT_TRUE(d.same_bits(b, now, want));
            if (!(r.form->per_row && r.compute == u8)) {
                EXPECT_TRUE(nt::within_band(d.dst_of(b, now), d.ldc(),
                        d.dst_of(b, before), d.ldc(), f32, d.M, d.N, 1e-5f,
                        1e-4f));
            }
        }

        // The same quantized rows run directly over caller-owned native
        // prepacks, one per weight or one shared.  No prepack is converted
        // for another BMM backend under native selection.
        size_t stride = 0;
        const nt::buffer_t packed = prepacks_of(d, stride, r.compute);
        ASSERT_NE(packed.get(), nullptr);
        nt::buffer_t packed_before = nt::make_buffer(packed.bytes);
        std::memcpy(packed_before.get(), packed.get(), packed.bytes);
        mm::matmul_params packed_p = params();
        packed_p.mem_format_b = 'r';
        packed_p.reorder_format.format
                = zendnnl::lowoha::packed_format::native_brgemm;
        packed_p.lowoha_algo = matmul_algo_t::native_brgemm_blocked;
        packed_p.wei_buffer_capacity_bytes = packed.bytes;
        mm::matmul_batch_params_t batch;
        batch.Batch_A = batch_a;
        batch.Batch_B = r.batch_b;
        if (r.batch_b > 1) batch.batch_stride_wei = stride / nt::dt_bytes(s8);
        std::fill(scale.begin(), scale.end(), 0.0f);
        std::fill(zp.begin(), zp.end(), 0);
        nt::buffer_t packed_dst = nt::make_buffer(d.dst_bytes());
        ASSERT_EQ(
                mm::matmul_direct('r', false, d.transB, M, N, K, 1.0f,
                        d.src.get(), d.lda(), packed.get(), d.ldb(), nullptr,
                        0.0f, packed_dst.get(), d.ldc(), true, batch, packed_p),
                status_t::success);
        EXPECT_EQ(scale, row_scale);
        EXPECT_EQ(zp, row_zp);
        EXPECT_EQ(std::memcmp(packed.get(), packed_before.get(), packed.bytes),
                0);
        for (int b = 0; b < d.batches(); ++b)
            EXPECT_TRUE(d.same_bits(b, packed_dst, want));
        ::reset_grp_matmul_caches();
    }
}

/// The lines of log that hold text.
int lines_with(const std::string &log, const std::string &text) {
    int n = 0;
    for (size_t at = log.find(text); at != std::string::npos;
            at = log.find(text, at + text.size()))
        ++n;
    return n;
}

// A batched call on the native tiles logs one line, with the batch and the
// kernel, and no line of a tile; one whose tiles the native BRGEMM does not
// run logs its terminal refusal.
TEST_F(NativeBatched, ABatchedCallLogsOneLine) {
    if (!runs_here(s8) || !runs_here(bf16))
        GTEST_SKIP() << "needs AVX512-BF16 and AVX512-VNNI";
    nt::expect_in_child({{"ZENDNNL_API_LOG_LEVEL", "4"}}, [] {
        const nt::algo_pin_t pin(matmul_algo_t::native_brgemm_blocked);
        int bad = 0;
        {
            const batch_t d(
                    types_t {bf16, bf16, bf16}, 3, 3, 13, 70, 96, 46000);
            const mm::matmul_params p = d.params(4);
            nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
            ::testing::internal::CaptureStdout();
            const status_t st = d.run(p, dst);
            const std::string log = ::testing::internal::GetCapturedStdout();
            if (st != status_t::success
                    || lines_with(log, "LOWOHA matmul_direct:") != 1
                    || lines_with(log, "Batch_A=3, Batch_B=3") != 1
                    || lines_with(log,
                               "kernel=native_brgemm_blocked, "
                               "layout=native_nr32, "
                               "weight_cache=0")
                            != 1
                    || lines_with(log, "takes the default route") != 0
                    || lines_with(log, "[MATMUL.NATIVE_BRGEMM]") != 0) {
                std::fprintf(stderr, "on the native tiles:\n%s\n", log.c_str());
                ++bad;
            }
        }
        {
            const batch_t d(types_t {u8, s8, f32}, 2, 2, 8, 64, 64, 46100);
            mm::matmul_params p = d.params(4);
            int32_t wei_zp = 2;
            p.quant_params.wei_zp.buff = &wei_zp;
            p.quant_params.wei_zp.dt = data_type_t::s32;
            p.quant_params.wei_zp.dims = {1};
            nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
            std::memset(dst.get(), 0x5A, d.dst_bytes());
            ::testing::internal::CaptureStdout();
            const status_t st = d.run(p, dst);
            const std::string log = ::testing::internal::GetCapturedStdout();
            const uint8_t *bytes = dst.as<uint8_t>();
            if (st != status_t::unimplemented
                    || lines_with(log,
                               "native BMM did not serve the call (weight "
                               "zero points); ALGO 3/6 takes no fallback route")
                            != 1
                    || lines_with(log, "[MATMUL.NATIVE_BRGEMM]") != 0
                    || !std::all_of(bytes, bytes + d.dst_bytes(),
                            [](uint8_t v) { return v == 0x5A; })) {
                std::fprintf(stderr, "native refusal:\n%s\n", log.c_str());
                ++bad;
            }
        }
        {
            const batch_t d(types_t {bf16, f32, f32}, 2, 2, 8, 64, 64, 46120);
            nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
            ::testing::internal::CaptureStdout();
            const status_t st = d.run(d.params(4), dst);
            const std::string log = ::testing::internal::GetCapturedStdout();
            if (st != status_t::unimplemented
                    || lines_with(log,
                               "native BMM did not serve the call (f32 weight "
                               "with a non-f32 source)")
                            != 1) {
                std::fprintf(stderr, "layout-rule refusal:\n%s\n", log.c_str());
                ++bad;
            }
        }
        // A batched call whose kernel another batched algorithm selects
        // logs that it takes the default route, once.
        {
            matmul_config_t::instance().set_bmm_algo(
                    static_cast<int32_t>(matmul_algo_t::aocl_dlp));
            const batch_t d(
                    types_t {bf16, bf16, bf16}, 2, 2, 13, 70, 96, 46150);
            const mm::matmul_params p = d.params(4);
            nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
            ::testing::internal::CaptureStdout();
            for (int i = 0; i < 3; ++i)
                (void)d.run(p, dst);
            const std::string log = ::testing::internal::GetCapturedStdout();
            if (lines_with(log,
                        "the native BRGEMM does not serve (a batched call) "
                        "takes the default route")
                            != 1
                    || lines_with(log, "kernel=native_brgemm") != 0) {
                std::fprintf(stderr, "under BMM_ALGO=4:\n%s\n", log.c_str());
                ++bad;
            }
        }
        // A call that quantizes its source logs the native line too, with
        // one scale for the batch or one per row, at an M the layer splits
        // (four threads) and at one it leaves whole (one thread).
        matmul_config_t::instance().set_bmm_algo(
                static_cast<int32_t>(matmul_algo_t::none));
        for (const quant_form_t &form : kQuantForms)
            for (const int threads : {1, 4}) {
                const int M = 13;
                const batch_t d(
                        types_t {bf16, s8, f32}, 2, 2, M, 70, 96, 46170);
                mm::matmul_params p = d.params(threads);
                std::vector<float> scale(form.per_row ? M : 1, 0.0f);
                p.dynamic_quant = true;
                p.dtypes.compute = s8;
                p.quant_params.src_scale.buff = scale.data();
                p.quant_params.src_scale.dims = {1, form.per_row ? M : 1, 1};
                nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
                ::testing::internal::CaptureStdout();
                const status_t st = d.run(p, dst);
                const std::string log
                        = ::testing::internal::GetCapturedStdout();
                if (st != status_t::success
                        || lines_with(log,
                                   "dynamic_quant=true, "
                                   "kernel=native_brgemm_blocked, "
                                   "layout=native_nr32, weight_cache=0")
                                != 1
                        || lines_with(log, "takes the default route") != 0
                        || lines_with(log, "[MATMUL.NATIVE_BRGEMM]") != 0) {
                    std::fprintf(stderr,
                            "a quantized source (%s, %d threads):\n%s\n",
                            form.name, threads, log.c_str());
                    ++bad;
                }
            }
        // Under ZENDNNL_BMM_ALGO=6 the line names the transient algorithm.
        {
            matmul_config_t::instance().set_bmm_algo(
                    static_cast<int32_t>(matmul_algo_t::native_brgemm));
            const batch_t d(
                    types_t {bf16, bf16, bf16}, 2, 2, 13, 70, 96, 46200);
            const mm::matmul_params p = d.params(4);
            nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
            ::testing::internal::CaptureStdout();
            const status_t st = d.run(p, dst);
            const std::string log = ::testing::internal::GetCapturedStdout();
            if (st != status_t::success
                    || lines_with(log,
                               "kernel=native_brgemm, layout=native_nr32, "
                               "weight_cache=0")
                            != 1
                    || lines_with(log, "[MATMUL.NATIVE_BRGEMM]") != 0) {
                std::fprintf(stderr, "under BMM_ALGO=6:\n%s\n", log.c_str());
                ++bad;
            }
        }
        // Environment selection reaches the tiles for either native ID and
        // stays off them when neither setting selects native.
        struct route_setting_t {
            const char *name;
            matmul_algo_t matmul, bmm;
            bool native;
        };
        for (const route_setting_t &s : {
                     route_setting_t {"ALGO=6", matmul_algo_t::native_brgemm,
                             matmul_algo_t::none, true},
                     route_setting_t {"BMM_ALGO=3", matmul_algo_t::none,
                             matmul_algo_t::native_brgemm_blocked, true},
                     route_setting_t {"unset", matmul_algo_t::none,
                             matmul_algo_t::none, false},
                     route_setting_t {"ALGO=1", matmul_algo_t::aocl_dlp_blocked,
                             matmul_algo_t::none, false}}) {
            matmul_config_t::instance().set_algo(
                    static_cast<int32_t>(s.matmul));
            matmul_config_t::instance().set_bmm_algo(
                    static_cast<int32_t>(s.bmm));
            const batch_t d(types_t {f32, f32, f32}, 2, 2, 5, 40, 48, 46220);
            const mm::matmul_params p = d.params(4);
            nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
            ::testing::internal::CaptureStdout();
            const status_t st = d.run(p, dst);
            const std::string log = ::testing::internal::GetCapturedStdout();
            const int native_lines = lines_with(log, "kernel=native_brgemm");
            if (st != status_t::success || native_lines != (s.native ? 1 : 0)
                    || lines_with(log, "[MATMUL.NATIVE_BRGEMM]") != 0) {
                std::fprintf(stderr, "%s route:\n%s\n", s.name, log.c_str());
                ++bad;
            }
        }
        // Execution reads the prepack in canonical order, but the one public
        // line retains the transB flag of the call that supplied it.
        {
            matmul_config_t::instance().set_bmm_algo(
                    static_cast<int32_t>(matmul_algo_t::native_brgemm_blocked));
            const batch_t d(types_t {bf16, bf16, bf16}, 2, 2, 5, 64, 48, 46250,
                    /*transB=*/true);
            size_t stride = 0;
            const nt::buffer_t packed = prepacks_of(d, stride);
            if (packed.get() == nullptr) {
                ++bad;
            } else {
                mm::matmul_params p = d.params(4);
                p.mem_format_b = 'r';
                p.reorder_format.format
                        = zendnnl::lowoha::packed_format::native_brgemm;
                p.lowoha_algo = matmul_algo_t::native_brgemm_blocked;
                p.wei_buffer_capacity_bytes = packed.bytes;
                mm::matmul_batch_params_t batch;
                batch.Batch_A = 2;
                batch.Batch_B = 2;
                batch.batch_stride_wei = stride / nt::dt_bytes(bf16);
                nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
                ::testing::internal::CaptureStdout();
                const status_t st = mm::matmul_direct('r', false, true, d.M,
                        d.N, d.K, 1.0f, d.src.get(), d.lda(), packed.get(),
                        d.ldb(), nullptr, 0.0f, dst.get(), d.ldc(), true, batch,
                        p);
                const std::string log
                        = ::testing::internal::GetCapturedStdout();
                if (st != status_t::success
                        || lines_with(log, "transB=true") != 1
                        || lines_with(log, "weight_cache=prepacked") != 1
                        || lines_with(log, "[MATMUL.NATIVE_BRGEMM]") != 0) {
                    std::fprintf(
                            stderr, "transposed prepack:\n%s\n", log.c_str());
                    ++bad;
                }
            }
        }
        return bad;
    }, "the lines of a batched call");
}

// The line of a batched call names layout=raw for the plain calls on the
// raw-weight kernels and no other: a bf16 call of one row or of a narrow N,
// and an f32 call of a narrow N.  An f32 call of wide rows that only stores
// its sums reads its raw weights too, by the kernels of the call each
// thread prepares, and is a call on the native tiles: its line names
// layout=native_nr32, as that of a call that packs its weights does.  The
// calls that read raw weights lease no pack.
TEST_F(NativeBatched, TheLineNamesTheLayoutOfARawRead) {
    if (!runs_here(bf16)) GTEST_SKIP() << "needs AVX512-BF16";
    nt::expect_in_child({{"ZENDNNL_API_LOG_LEVEL", "4"}}, [] {
        const nt::algo_pin_t pin(matmul_algo_t::native_brgemm_blocked);
        struct shape_t {
            const char *what;
            types_t types;
            int B, M, N, K;
            bool transB;
            const char *layout;
            uint64_t leases;
        };
        const shape_t shapes[] = {
                {"bf16 decode", {bf16, bf16, bf16}, 3, 1, 128, 256, false,
                        "raw", 0},
                {"bf16 narrow", {bf16, bf16, f32}, 3, 32, 8, 256, false, "raw",
                        0},
                {"f32 narrow", {f32, f32, f32}, 3, 27, 27, 128, false, "raw",
                        0},
                {"f32 wide, raw read", {f32, f32, f32}, 6, 64, 72, 96, false,
                        "native_nr32", 0},
                {"f32 wide, [N, K] weights", {f32, f32, f32}, 6, 64, 72, 96,
                        true, "native_nr32", 1},
                {"bf16 wide", {bf16, bf16, bf16}, 6, 64, 72, 96, false,
                        "native_nr32", 1},
        };
        int bad = 0;
        uint32_t seed = 46300;
        for (const shape_t &s : shapes) {
            nat::release_native_bmm_pack_arenas();
            const auto before = nat::native_bmm_pack_arena_stats();
            const batch_t d(
                    s.types, s.B, s.B, s.M, s.N, s.K, seed += 7, s.transB);
            const mm::matmul_params p = d.params(4);
            nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
            ::testing::internal::CaptureStdout();
            const status_t st = d.run(p, dst);
            const std::string log = ::testing::internal::GetCapturedStdout();
            const uint64_t leases
                    = nat::native_bmm_pack_arena_stats().allocations
                    - before.allocations;
            const std::string line
                    = std::string("kernel=native_brgemm_blocked, layout=")
                    + s.layout + ", weight_cache=0";
            if (st != status_t::success || lines_with(log, line) != 1
                    || lines_with(log, ", layout=") != 1
                    || leases != s.leases) {
                std::fprintf(stderr,
                        "%s: status %d, leases %llu (want %llu), want one "
                        "line with %s:\n%s\n",
                        s.what, static_cast<int>(st),
                        static_cast<unsigned long long>(leases),
                        static_cast<unsigned long long>(s.leases), line.c_str(),
                        log.c_str());
                ++bad;
            }
        }
        return bad;
    }, "the layout the line of a batched call names");
}

/// The rows per thread the info line of a batched call names, or -1.
int64_t logged_grain(const std::string &log) {
    const std::string text = "rows per thread at least ";
    const size_t at = log.find(text);
    if (at == std::string::npos) return -1;
    return std::strtoll(log.c_str() + at + text.size(), nullptr, 10);
}

// The rows a thread of a batched call takes at least, which its info line
// names: those of 200000 multiply-adds, a row counted as its N * K and a
// thousand more for its kernel calls, so that a call of rows of few
// multiply-adds (N = 1, K = 9) runs on the threads its time pays for; two
// rows at least, and one for matrices of one row, which no share cuts, so
// that a decode batch of at most one matrix per thread runs one on each.
// Each matrix keeps the bits of one native call.
TEST_F(NativeBatched, TheGrainOfTheShares) {
    if (!runs_here(bf16)) GTEST_SKIP() << "needs AVX512-BF16";
    nt::expect_in_child({{"ZENDNNL_API_LOG_LEVEL", "4"}}, [] {
        const nt::algo_pin_t pin(matmul_algo_t::native_brgemm_blocked);
        struct shape_t {
            int B, M, N, K;
            int64_t grain;
        };
        const shape_t shapes[] = {
                // Rows of 262144 multiply-adds: one of a one-row matrix is a
                // share, two of a longer one.
                {4, 1, 2048, 128, 1},
                {4, 2, 2048, 128, 2},
                // 200000 / (6720 + 1000), rounded up.
                {6, 5, 70, 96, 26},
                // 200000 / (9 + 1000), rounded up: not 200000 / 9.
                {64, 64, 1, 9, 199},
        };
        int bad = 0;
        uint32_t seed = 46900;
        for (const shape_t &s : shapes) {
            const batch_t d(types_t {bf16, bf16, bf16}, s.B, s.B, s.M, s.N, s.K,
                    seed += 7);
            const mm::matmul_params p = d.params(4);
            nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
            nt::buffer_t want = nt::make_buffer(d.dst_bytes());
            ::testing::internal::CaptureStdout();
            const status_t st = d.run(p, dst);
            const std::string log = ::testing::internal::GetCapturedStdout();
            bool same = st == status_t::success;
            for (int b = 0; same && b < d.batches(); ++b)
                same = native_single(
                               d, b, [&](int) { return p; }, d.dst_of(b, want))
                                == status_t::success
                        && d.same_bits(b, dst, want);
            if (!same || logged_grain(log) != s.grain) {
                std::fprintf(stderr,
                        "batch %d M %d N %d K %d: status %d, bits %s, rows "
                        "per thread at least %lld, want %lld\n",
                        s.B, s.M, s.N, s.K, static_cast<int>(st),
                        same ? "same" : "differ",
                        static_cast<long long>(logged_grain(log)),
                        static_cast<long long>(s.grain));
                ++bad;
            }
        }
        return bad;
    }, "the grain of the shares of a batched call");
}

// ─── Every form of a single call, as a batched call ────────────────────────

/// A form of a call the native BRGEMM runs: what it adds to the params of a
/// batched call of B matrices of M rows (b < 0), or to those of matrix b
/// alone.  operand holds B * M * N f32 values for a binary post-op.
struct single_form_t {
    std::string name;
    std::function<void(
            mm::matmul_params &, int b, float *operand, int B, int M, int N)>
            add;
    int M = 13;
    data_type_t bias = data_type_t::none;
};

mm::matmul_post_op post_op(post_op_type_t type,
        float alpha = std::numeric_limits<float>::quiet_NaN(),
        float beta = 0.0f) {
    mm::matmul_post_op po;
    po.po_type = type;
    po.alpha = alpha;
    po.beta = beta;
    return po;
}

/// How a binary post-op names its operand.
enum class operand_t {
    row, ///< N values every row takes
    matrix, ///< {M, N}, which every matrix of the batch takes
    batch, ///< {B, M, N}: the rows of each matrix
};

mm::matmul_post_op binary_op(post_op_type_t type, operand_t shape, int b,
        float *operand, int B, int M, int N) {
    mm::matmul_post_op po = post_op(type);
    po.dtype = f32;
    po.buff = operand;
    if (shape == operand_t::row) {
        po.dims = {1, N};
    } else if (shape == operand_t::matrix || b >= 0) {
        if (shape == operand_t::batch)
            po.buff = operand + static_cast<size_t>(b) * M * N;
        po.dims = {M, N};
    } else {
        po.dims = {B, M, N};
    }
    return po;
}

constexpr float kFormDstScale = 0.75f;
constexpr int32_t kFormSrcZpU8 = 4, kFormSrcZpS8 = -7, kFormDstZpU8 = 20,
                  kFormDstZpS8 = -30;

/// The quantization of a call of types t every form shares: a u8 source and
/// a u8 destination have a zero point, and an integer destination a scale.
void base_quant(mm::matmul_params &p, const types_t &t) {
    if (t.wei != s8) return;
    auto &q = p.quant_params;
    if (t.src == u8) {
        q.src_zp.buff = &kFormSrcZpU8;
        q.src_zp.dt = s32;
        q.src_zp.dims = {1};
    }
    if (t.dst == u8 || t.dst == s8 || t.dst == s32) {
        q.dst_scale.buff = &kFormDstScale;
        q.dst_scale.dt = f32;
        q.dst_scale.dims = {1};
    }
    if (t.dst == u8) {
        q.dst_zp.buff = &kFormDstZpU8;
        q.dst_zp.dt = s32;
        q.dst_zp.dims = {1};
    }
}

/// The forms a single call of types t takes on the native BRGEMM: each
/// post-op its epilogue applies, binary operands of each shape, a sum, a
/// chain of them, a bias, and for an s8 weight the zero point of an s8
/// source and of an s8 destination, an f16 bias, and the one-row call a
/// quantized linear makes.
std::vector<single_form_t> forms_of_a_single_call(const types_t &t) {
    using P = post_op_type_t;
    const bool int_dst = t.dst == u8 || t.dst == s8 || t.dst == s32;
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<single_form_t> v;
    const auto add_ops = [&v](const std::string &name,
                                 std::vector<mm::matmul_post_op> ops) {
        v.push_back({name,
                [ops](mm::matmul_params &p, int, float *, int, int, int) {
            for (const mm::matmul_post_op &po : ops)
                p.postop_.push_back(po);
        }});
    };
    add_ops("no post-op", {});
    add_ops("relu", {post_op(P::relu)});
    add_ops("leaky_relu", {post_op(P::leaky_relu, 0.1f)});
    add_ops("elu", {post_op(P::elu, 1.0f)});
    add_ops("gelu_tanh", {post_op(P::gelu_tanh)});
    add_ops("gelu_erf", {post_op(P::gelu_erf)});
    add_ops("sigmoid", {post_op(P::sigmoid)});
    add_ops("swish", {post_op(P::swish, 1.0f)});
    add_ops("tanh", {post_op(P::tanh)});
    add_ops("square", {post_op(P::square)});
    add_ops("abs", {post_op(P::abs)});
    add_ops("sqrt", {post_op(P::sqrt)});
    add_ops("exp", {post_op(P::exp)});
    add_ops("log", {post_op(P::log)});
    add_ops("mish", {post_op(P::mish)});
    add_ops("clip", {post_op(P::clip, -0.5f, 0.75f)});
    add_ops("clip with an open side", {post_op(P::clip, 0.0f, inf)});
    add_ops("hardswish", {post_op(P::hardswish)});
    add_ops("hardsigmoid", {post_op(P::hardsigmoid)});
    if (!int_dst) add_ops("softmax", {post_op(P::softmax)});
    // A sum takes the zero point of an s8 / u8 destination.
    const mm::matmul_post_op sum = t.dst == u8 || t.dst == s8
            ? post_op(P::sum, 0.37f, 3.0f)
            : post_op(P::sum, 0.5f);
    add_ops("sum", {sum});
    add_ops("sum and relu", {sum, post_op(P::relu)});
    struct binary_t {
        const char *name;
        P type;
    };
    for (const binary_t &bin : {binary_t {"binary_add", P::binary_add},
                 binary_t {"binary_mul", P::binary_mul},
                 binary_t {"binary_sub", P::binary_sub},
                 binary_t {"binary_div", P::binary_div}})
        for (const operand_t shape :
                {operand_t::row, operand_t::matrix, operand_t::batch}) {
            const P type = bin.type;
            v.push_back({std::string(bin.name)
                            + (shape == operand_t::row ? " of a row"
                                            : shape == operand_t::matrix
                                            ? " of a matrix the batch shares"
                                            : " of a matrix of the batch"),
                    [type, shape](mm::matmul_params &p, int b, float *operand,
                            int B, int M, int N) {
                p.postop_.push_back(
                        binary_op(type, shape, b, operand, B, M, N));
            }});
        }
    v.push_back({"a chain: binary_add, hardswish, sum, clip",
            [sum, inf](mm::matmul_params &p, int b, float *operand, int B,
                    int M, int N) {
        p.postop_.push_back(binary_op(
                P::binary_add, operand_t::batch, b, operand, B, M, N));
        p.postop_.push_back(post_op(P::hardswish));
        p.postop_.push_back(sum);
        p.postop_.push_back(post_op(P::clip, -inf, 2.0f));
    }});
    {
        single_form_t f {"a bias and relu",
                [](mm::matmul_params &p, int, float *, int, int, int) {
            p.postop_.push_back(post_op(P::relu));
        }};
        f.bias = f32;
        v.push_back(f);
    }
    if (t.wei != s8) return v;
    if (t.src == s8)
        v.push_back({"a zero point of the s8 source",
                [](mm::matmul_params &p, int, float *, int, int, int) {
            p.quant_params.src_zp.buff = &kFormSrcZpS8;
            p.quant_params.src_zp.dt = s32;
            p.quant_params.src_zp.dims = {1};
        }});
    if (t.dst == s8)
        v.push_back({"a zero point of the s8 destination",
                [](mm::matmul_params &p, int, float *, int, int, int) {
            p.quant_params.dst_zp.buff = &kFormDstZpS8;
            p.quant_params.dst_zp.dt = s32;
            p.quant_params.dst_zp.dims = {1};
            p.postop_.push_back(post_op(P::relu));
        }});
    if (t.dst == f16) {
        single_form_t f {"an f16 bias",
                [](mm::matmul_params &, int, float *, int, int, int) {}};
        f.bias = f16;
        v.push_back(f);
    }
    {
        // The call a symmetric static W8A8 linear makes for one sequence.
        single_form_t f {"one row",
                [](mm::matmul_params &, int, float *, int, int, int) {}};
        f.M = 1;
        v.push_back(f);
    }
    return v;
}

const types_t kFormTypes[] = {{f32, f32, f32}, {bf16, bf16, bf16},
        {bf16, bf16, f32}, {bf16, bf16, f16}, {f16, f16, f16}, {f16, f16, f32},
        {u8, s8, f32}, {s8, s8, f32}, {s8, s8, bf16}, {u8, s8, u8},
        {s8, s8, s8}, {u8, s8, s32}, {s8, s8, f16}};

/// Runs every form of a single call of every type as a batched call on the
/// native tiles, on raw weights and on native prepacks, one per matrix and
/// one the batch shares.  Returns the calls that did not run on the tiles
/// with the bits of one native call per matrix, each described on stderr.
/// In a process whose API log is on.
int forms_off_the_tiles() {
    int bad = 0;
    const int B = 3, N = 70, K = 96;
    uint32_t seed = 49000;
    for (const types_t &t : kFormTypes) {
        if (!runs_here(t.wei)) continue;
        const bool int_dst = t.dst == u8 || t.dst == s8 || t.dst == s32;
        for (const single_form_t &f : forms_of_a_single_call(t))
            for (const int batch_b : {B, 1})
                for (const bool prepacked : {false, true}) {
                    const int M = f.M;
                    const batch_t d(t, B, batch_b, M, N, K, seed += 7);
                    const nt::buffer_t operand = nt::random_buffer(f32,
                            static_cast<size_t>(B) * M * N, seed + 3, 0.5f,
                            1.5f);
                    const nt::buffer_t held = nt::random_buffer(t.dst,
                            d.dst_stride() * B, seed + 5,
                            int_dst ? (t.dst == u8 ? 3.0f : -100.0f) : -2.0f,
                            int_dst ? 100.0f : 2.0f);
                    nt::buffer_t bias;
                    if (f.bias != data_type_t::none)
                        bias = nt::random_buffer(
                                f.bias, N, seed + 4, -1.0f, 1.0f);
                    const auto params_of = [&](int b) {
                        mm::matmul_params p = d.params(8);
                        base_quant(p, t);
                        if (f.bias != data_type_t::none) p.dtypes.bias = f.bias;
                        f.add(p, b, operand.as<float>(), B, M, N);
                        return p;
                    };
                    nt::buffer_t dst = nt::make_buffer(d.dst_bytes());
                    nt::buffer_t want = nt::make_buffer(d.dst_bytes());
                    std::memcpy(dst.get(), held.get(), d.dst_bytes());
                    std::memcpy(want.get(), held.get(), d.dst_bytes());
                    mm::matmul_params p = params_of(-1);
                    size_t stride = 0;
                    nt::buffer_t packed;
                    if (prepacked) packed = prepacks_of(d, stride);
                    status_t st = status_t::failure;
                    ::testing::internal::CaptureStdout();
                    if (!prepacked) {
                        st = d.run(p, dst, bias.get());
                    } else if (packed.get() != nullptr) {
                        // As a framework passes them: no algorithm named.
                        p.mem_format_b = 'r';
                        p.reorder_format.format
                                = zendnnl::lowoha::packed_format::native_brgemm;
                        mm::matmul_batch_params_t batch;
                        batch.Batch_A = B;
                        batch.Batch_B = batch_b;
                        if (batch_b > 1)
                            batch.batch_stride_wei
                                    = stride / nt::dt_bytes(t.wei);
                        st = mm::matmul_direct('r', false, false, M, N, K, 1.0f,
                                d.src.get(), d.lda(), packed.get(), d.ldb(),
                                bias.get(), 0.0f, dst.get(), d.ldc(), true,
                                batch, p);
                    }
                    const std::string log
                            = ::testing::internal::GetCapturedStdout();
                    const std::string line = std::string(
                                                     "kernel=native_brgemm_"
                                                     "blocked, layout=native_"
                                                     "nr32, weight_cache=")
                            + (prepacked ? "prepacked" : "0");
                    const char *why = nullptr;
                    if (st != status_t::success)
                        why = "the batched call failed";
                    else if (lines_with(log, line) != 1)
                        why = "the batched call did not run on the native "
                              "tiles";
                    for (int b = 0; why == nullptr && b < B; ++b) {
                        if (native_single(d, b, params_of, d.dst_of(b, want),
                                    bias.get())
                                != status_t::success)
                            why = "the single call failed";
                        else if (!d.same_bits(b, dst, want))
                            why = "a matrix differs from its single call";
                    }
                    if (why != nullptr) {
                        std::fprintf(stderr, "%s, %s, batch %d x %d%s: %s\n",
                                name_of(t).c_str(), f.name.c_str(), B, batch_b,
                                prepacked ? ", prepacked" : "", why);
                        ++bad;
                    }
                    ::reset_grp_matmul_caches();
                }
    }
    return bad;
}

// A batched call is a loop over single calls of the native BRGEMM: every
// form a single call takes on it runs as a batched call on the native
// tiles, on raw weights and on native prepacks, one per matrix or one the
// batch shares, with the bits of one native call per matrix.  The forms are
// each post-op the epilogue applies, binary operands of each shape, a sum, a
// chain, a bias, and for an s8 weight the zero points of either source and
// destination, the f32, bf16, f16, s8, u8 and s32 destinations and the
// one-row call of a quantized linear.  (A source the call quantizes:
// ACallThatQuantizesItsSourceRunsOnTheTiles.)
TEST_F(NativeBatched, TheFormsOfASingleCallRunOnTheTiles) {
    if (!nat::native_base_isa())
        GTEST_SKIP() << "no native kernels on this CPU";
    nt::expect_in_child({{"ZENDNNL_API_LOG_LEVEL", "3"}}, [] {
        const nt::algo_pin_t pin(matmul_algo_t::native_brgemm_blocked);
        matmul_config_t::instance().set_bmm_algo(
                static_cast<int32_t>(matmul_algo_t::none));
        return forms_off_the_tiles();
    }, "the forms of a single call as batched calls");
}

} // namespace
