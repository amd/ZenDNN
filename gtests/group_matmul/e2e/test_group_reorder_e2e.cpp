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

/// @file test_group_reorder_e2e.cpp
/// @brief End-to-end model-style flow for the custom-kernel weight prepack:
///        an 8-expert MoE layer prepacks its weights once via
///        `reorder::group_reorder` (moe_custom_kernel mode) into
///        caller-owned VNNI buffers, then runs inference via the
///        `group_matmul` API with `mem_format_b='r'`, which consumes those
///        already-reordered buffers DIRECTLY — no re-pack, no cache.
///
/// Three things are asserted:
///   1. NO RE-PACK: because every weight is `mem_format_b='r'`, the eager
///      ALGO-3 warm (`prepack_n_tile`) is skipped, so no prepack
///      invocation is recorded (`stats.valid == false`).
///   2. CK ENGAGED: `group_matmul_direct` returns `status_t::success`.
///      For a prepacked weight that is sufficient proof the custom kernel
///      ran on ALGO 3 — the CK-only-or-fail guard fails any prepacked call
///      that would fall back to a non-CK executor (which would mis-read the
///      VNNI bytes as a raw weight).
///   3. CORRECTNESS: the group_matmul output matches the per-expert
///      reference GEMM (on the ORIGINAL un-packed weights) within BF16
///      tolerance — proving the directly-consumed VNNI buffers are correct.
///
/// The env guards below request ALGO 3 + CK (via CustomKernelOverride,
/// which bypasses the process-cached ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL
/// snapshot a sibling test may have taken). The host-support check at entry
/// skips the test where AVX-512 BF16 is unavailable.
///
/// Two variants live here: the bf16 flow (VDPBF16PS VNNI pack) and an
/// FP16 sibling (native AVX-512-FP16 plain slab, gated on
/// `avx512f16_available()`) that exercises the f16 external-prepack
/// surface (`prepack_weight_into_f16` via group_reorder).

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "common/op_config.hpp"
#include "group_matmul_test_helpers.hpp"
#include "gtest_utils.hpp"
#include "moe_test_utils.hpp"

#include "lowoha_operators/matmul/group_matmul/custom_kernel/dispatch.hpp"
#include "lowoha_operators/matmul/group_matmul/prepack/prepack.hpp"
#include "lowoha_operators/reorder/lowoha_reorder.hpp"
#include "lowoha_operators/reorder/prepack/lowoha_prepack.hpp"

namespace {

namespace rdr = zendnnl::lowoha::reorder;
namespace ck = zendnnl::lowoha::matmul::custom_kernel;
namespace prepack = zendnnl::lowoha::matmul::group_matmul_prepack;
namespace mt = moe_test_utils;

// RAII for the library-wide weight-cache toggle so the warm actually
// populates the LRU (custom_kernel prepack no-ops when it is off).
class WeightCacheGuard {
public:
    explicit WeightCacheGuard(int32_t v)
        : prev_(zendnnl::common::matmul_config_t::instance()
                          .get_weight_cache()) {
        zendnnl::common::matmul_config_t::instance().set_weight_cache(v);
    }
    ~WeightCacheGuard() {
        zendnnl::common::matmul_config_t::instance().set_weight_cache(prev_);
    }
    WeightCacheGuard(const WeightCacheGuard &) = delete;
    WeightCacheGuard &operator=(const WeightCacheGuard &) = delete;

private:
    int32_t prev_;
};

// ──────────────────────────────────────────────────────────────────
// 8-expert MoE: warm via group_reorder, infer via group_matmul.
// ──────────────────────────────────────────────────────────────────
TEST(GroupReorderModelE2E, WarmUpThenInferenceFetchesReorderedWeights) {
    if (!ck::bf16_isa_supported()) {
        GTEST_SKIP() << "AVX-512 BF16 not available; the custom-kernel pack "
                        "path cannot run on this host";
    }
    prepack::clear_fingerprint_cache_for_test();
    reset_grp_matmul_caches();
    prepack::test_api::clear_last_invocation_stats();

    // Force the decode ALGO-3 + custom-kernel path for inference.
    // CustomKernelOverride bypasses the process-cached
    // ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL toggle (a plain EnvVarGuard is read
    // too late), so CK deterministically engages. All restored on exit.
    mt::AlgoEnvGuard algo3(3);
    mt::CustomKernelOverride ck_on(true);
    // The warm only populates the LRU when the weight cache is enabled.
    WeightCacheGuard wc_on(1);
    // Arm capture of the dispatch-time prepack probe stats so we can assert
    // the group_matmul ALGO-3 warm HITs the cache group_reorder populated.
    mt::LastInvocationCaptureGuard stats_capture;

    // gpt-oss-style decode shape: small M, K/N multiples of the pack width.
    constexpr int E = 8; // experts
    constexpr int M = 16; // tokens routed to each expert
    constexpr int K = 256; // in features
    constexpr int N = 256; // out features (multiple of pack_nr=32)
    constexpr matmul_algo_t kAlgo = matmul_algo_t::aocl_dlp_blocked;

    tensor_factory_t tf {};
    std::vector<tensor_t> inp(E), wt(E), bias(E), out(E), out_ref(E);
    std::vector<const void *> wptr(E);
    for (int e = 0; e < E; ++e) {
        inp[e] = tf.uniform_dist_tensor({M, K}, data_type_t::bf16, 2.0, false);
        wt[e] = tf.uniform_dist_tensor({K, N}, data_type_t::bf16, 2.0, false);
        bias[e] = tensor_t {}; // no bias (CK bf16 none-act path)
        out[e] = tf.uniform_dist_tensor({M, N}, data_type_t::bf16, 2.0);
        fill_tensor_with_nan(out[e]);
        out_ref[e] = tf.uniform_dist_tensor({M, N}, data_type_t::bf16, 2.0);
        wptr[e] = wt[e].get_raw_handle_unsafe();
    }

    // ── PREPACK: group_reorder changes each weight's MEMORY FORMAT into a
    //    caller-owned VNNI buffer (no caching).  Two-step contract:
    //    weight_prepack_size() -> allocate -> group_reorder() writes the
    //    VNNI bytes into the caller's dst. ───────────────────────────────
    std::vector<rdr::reorder_params_t> rp(E);
    std::vector<const void *> src_w(E);
    std::vector<void *> prepacked(E, nullptr);
    for (int e = 0; e < E; ++e) {
        rp[e].is_prepack = true;
        rp[e].prepack.format_tag.format
                = zendnnl::lowoha::packed_format::moe_custom_kernel;
        rp[e].prepack.wei_dtype = data_type_t::bf16;
        rp[e].prepack.src_dtype = data_type_t::bf16;
        rp[e].prepack.K = K;
        rp[e].prepack.N = N;
        rp[e].prepack.ldb = N; // row-major [K, N]
        rp[e].prepack.transposed = false;
        rp[e].prepack.pack_nr = 0; // auto (plan_pack_nr)

        const size_t bytes = rdr::weight_prepack_size(rp[e]);
        ASSERT_GT(bytes, 0u)
                << "weight_prepack_size returned 0 for expert " << e;
        // 64-byte aligned: the custom-kernel microkernel reads the packed
        // weight with aligned AVX-512 loads (_mm512_load_si512).
        prepacked[e] = zendnnl_aligned_alloc(64, bytes);
        ASSERT_NE(prepacked[e], nullptr);
        src_w[e] = wptr[e]; // original raw weight (read by reorder)
    }
    ASSERT_EQ(rdr::group_reorder(src_w, prepacked, rp),
            zendnnl::memory::status_t::success)
            << "group_reorder (memory-format change) failed";

    // ── INFERENCE: group_matmul over the PREPACKED weights, telling it the
    //    weights are already reordered (mem_format_b='r') so it consumes
    //    them directly and does NOT re-pack. ─────────────────────────────
    std::vector<char> layouts(E, 'r');
    std::vector<bool> transAs(E, false), transBs(E, false);
    std::vector<int> Ms(E, M), Ns(E, N), Ks(E, K);
    std::vector<float> alphas(E, 1.0f), betas(E, 0.0f);
    std::vector<int> ldas(E, K), ldbs(E, N), ldcs(E, N);
    // is_weights_const=true is REQUIRED for the CK path to engage at
    // runtime (prepare_for_call refuses a non-const active expert).
    std::vector<bool> is_wc(E, true);

    std::vector<const void *> srcs(E), weis(E), biases(E, nullptr);
    std::vector<void *> dsts(E);
    std::vector<matmul_params> params(E);
    for (int e = 0; e < E; ++e) {
        srcs[e] = inp[e].get_raw_handle_unsafe();
        weis[e] = prepacked[e]; // the VNNI-packed weight from group_reorder
        dsts[e] = out[e].get_raw_handle_unsafe();
        params[e].dtypes.src = data_type_t::bf16;
        params[e].dtypes.wei = data_type_t::bf16;
        params[e].dtypes.dst = data_type_t::bf16;
        params[e].dtypes.bias = data_type_t::none;
        params[e].mem_format_b = 'r'; // already reordered -> consume directly
        params[e].reorder_format = rp[e].prepack.format_tag;
        // 'r' is ambiguous on its own; the copied format tag identifies the
        // CK VNNI bytes group_reorder produced above.
        params[e].lowoha_algo = matmul_algo_t::moe_custom_kernel;
        params[e].num_threads = 0;
    }

    status_t st = group_matmul_direct(layouts, transAs, transBs, Ms, Ns, Ks,
            alphas, srcs, ldas, weis, ldbs, biases, betas, dsts, ldcs, is_wc,
            params, /*moe_postop=*/nullptr);
    ASSERT_EQ(st, status_t::success)
            << "group_matmul_direct (mem_format_b='r') failed";

    // Contract check: a pre-reordered (mem_format_b='r') weight is consumed
    // DIRECTLY by the custom kernel and must NOT be re-packed.  The eager
    // ALGO-3 warm (`prepack_n_tile`, the only producer of these stats)
    // is therefore skipped — so NO prepack invocation should be recorded.
    // That CK actually engaged on ALGO 3 is already guaranteed by the
    // `status_t::success` assertion above: the CK-only-or-fail guard fails
    // any prepacked call that would fall back to a non-CK executor.
    auto stats = prepack::test_api::get_last_invocation_stats();
    EXPECT_FALSE(stats.valid)
            << "eager ALGO-3 warm ran for a prepacked (mem_format_b='r') "
               "weight; "
               "it must be skipped — prepacked weights are consumed directly, "
               "never re-packed";

    // Reference: per-expert GEMM on the ORIGINAL (un-packed) weights.
    status_t ref_st = status_t::success;
    for (int e = 0; e < E && ref_st == status_t::success; ++e) {
        std::vector<post_op_type_t> ref_po;
        std::vector<tensor_t> bin;
        ref_st = matmul_kernel_test(inp[e], wt[e], bias[e], out_ref[e], ref_po,
                bin,
                /*use_LOWOHA=*/true, kAlgo,
                /*alpha=*/1.0f, /*beta=*/0.0f, /*use_reference=*/true);
    }
    ASSERT_EQ(ref_st, status_t::success) << "reference GEMM failed";

    bool ok = true;
    for (int e = 0; e < E && ok; ++e) {
        compare_tensor_2D_matrix(out[e], out_ref[e], M, N, K, rtol_bf16,
                epsilon_bf16, ok,
                /*enable_f32_relaxation=*/false, /*alpha=*/1.0f);
    }
    EXPECT_TRUE(ok)
            << "group_matmul output mismatch vs reference (prepacked weights)";

    for (int e = 0; e < E; ++e)
        zendnnl_aligned_free(prepacked[e]);
}

// ──────────────────────────────────────────────────────────────────
// FP16 sibling of the bf16 e2e above.  Same prepack-at-load → infer
// flow, but the weight family is native AVX-512-FP16 (plain
// [O/pack_nr][K][pack_nr] slab, no VNNI K-pair doubling).  Exercises
// the f16 external-prepack surface (`prepack_weight_into_f16` reached
// via group_reorder(moe_custom_kernel, wei_dtype=f16)) and the
// dispatcher's f16 caller-prepacked aliasing.
//
// Gated on `avx512f16_available()` (CPUID + toolchain FP16 intrinsics),
// NOT `bf16_isa_supported()` (which only checks bf16): a bf16-only host
// has no FP16 microkernel, so the CK f16 path cannot engage and the
// CK-only-or-fail guard would (correctly) fail the prepacked call.
// ──────────────────────────────────────────────────────────────────
TEST(GroupReorderModelE2E, F16WarmUpThenInferenceFetchesReorderedWeights) {
    if (!ck::avx512f16_available()) {
        GTEST_SKIP() << "AVX-512-FP16 not available (CPU or toolchain); the "
                        "custom-kernel FP16 pack path cannot run on this host";
    }
    prepack::clear_fingerprint_cache_for_test();
    reset_grp_matmul_caches();
    prepack::test_api::clear_last_invocation_stats();

    mt::AlgoEnvGuard algo3(3);
    mt::CustomKernelOverride ck_on(true);
    WeightCacheGuard wc_on(1);
    mt::LastInvocationCaptureGuard stats_capture;

    constexpr int E = 8; // experts
    constexpr int M = 16; // tokens routed to each expert
    constexpr int K = 256; // in features
    constexpr int N = 256; // out features (multiple of pack_nr=32)
    constexpr matmul_algo_t kAlgo = matmul_algo_t::aocl_dlp_blocked;

    // FP16 accumulates natively (`_mm512_fmadd_ph`), so the tolerance
    // band is wider than bf16 — mirror the f16 group basic test
    // (`test_basic.cpp`: 5x rtol_bf16 / 16x epsilon_bf16).
    const float f16_rtol = 5.0f * rtol_bf16;
    const float f16_eps = 16.0f * epsilon_bf16;

    tensor_factory_t tf {};
    std::vector<tensor_t> inp(E), wt(E), bias(E), out(E), out_ref(E);
    std::vector<const void *> wptr(E);
    for (int e = 0; e < E; ++e) {
        inp[e] = tf.uniform_dist_tensor({M, K}, data_type_t::f16, 2.0, false);
        wt[e] = tf.uniform_dist_tensor({K, N}, data_type_t::f16, 2.0, false);
        bias[e] = tensor_t {}; // no bias (CK f16 none-act path)
        out[e] = tf.uniform_dist_tensor({M, N}, data_type_t::f16, 2.0);
        fill_tensor_with_nan(out[e]);
        out_ref[e] = tf.uniform_dist_tensor({M, N}, data_type_t::f16, 2.0);
        wptr[e] = wt[e].get_raw_handle_unsafe();
    }

    // ── PREPACK: group_reorder → caller-owned FP16 VNNI slab. ──────────
    std::vector<rdr::reorder_params_t> rp(E);
    std::vector<const void *> src_w(E);
    std::vector<void *> prepacked(E, nullptr);
    for (int e = 0; e < E; ++e) {
        rp[e].is_prepack = true;
        rp[e].prepack.format_tag.format
                = zendnnl::lowoha::packed_format::moe_custom_kernel;
        rp[e].prepack.wei_dtype = data_type_t::f16;
        rp[e].prepack.src_dtype = data_type_t::f16;
        rp[e].prepack.K = K;
        rp[e].prepack.N = N;
        rp[e].prepack.ldb = N; // row-major [K, N]
        rp[e].prepack.transposed = false;
        rp[e].prepack.pack_nr = 0; // auto (plan_pack_nr)

        const size_t bytes = rdr::weight_prepack_size(rp[e]);
        ASSERT_GT(bytes, 0u)
                << "weight_prepack_size (f16) returned 0 for expert " << e;
        prepacked[e] = zendnnl_aligned_alloc(64, bytes);
        ASSERT_NE(prepacked[e], nullptr);
        src_w[e] = wptr[e];
    }
    ASSERT_EQ(rdr::group_reorder(src_w, prepacked, rp),
            zendnnl::memory::status_t::success)
            << "group_reorder (f16 memory-format change) failed";

    // ── INFERENCE over the prepacked f16 weights (mem_format_b='r'). ────
    std::vector<char> layouts(E, 'r');
    std::vector<bool> transAs(E, false), transBs(E, false);
    std::vector<int> Ms(E, M), Ns(E, N), Ks(E, K);
    std::vector<float> alphas(E, 1.0f), betas(E, 0.0f);
    std::vector<int> ldas(E, K), ldbs(E, N), ldcs(E, N);
    std::vector<bool> is_wc(E, true);

    std::vector<const void *> srcs(E), weis(E), biases(E, nullptr);
    std::vector<void *> dsts(E);
    std::vector<matmul_params> params(E);
    for (int e = 0; e < E; ++e) {
        srcs[e] = inp[e].get_raw_handle_unsafe();
        weis[e] = prepacked[e];
        dsts[e] = out[e].get_raw_handle_unsafe();
        params[e].dtypes.src = data_type_t::f16;
        params[e].dtypes.wei = data_type_t::f16;
        params[e].dtypes.dst = data_type_t::f16;
        params[e].dtypes.bias = data_type_t::none;
        params[e].mem_format_b = 'r';
        params[e].reorder_format = rp[e].prepack.format_tag;
        params[e].lowoha_algo = matmul_algo_t::moe_custom_kernel;
        params[e].num_threads = 0;
    }

    status_t st = group_matmul_direct(layouts, transAs, transBs, Ms, Ns, Ks,
            alphas, srcs, ldas, weis, ldbs, biases, betas, dsts, ldcs, is_wc,
            params, /*moe_postop=*/nullptr);
    ASSERT_EQ(st, status_t::success)
            << "group_matmul_direct (f16, mem_format_b='r') failed";

    // No re-pack: a prepacked weight is consumed directly, so the eager
    // ALGO-3 warm must be skipped.
    auto stats = prepack::test_api::get_last_invocation_stats();
    EXPECT_FALSE(stats.valid)
            << "eager ALGO-3 warm ran for a prepacked (f16, mem_format_b='r') "
               "weight; it must be skipped";

    // Reference: per-expert GEMM on the ORIGINAL (un-packed) f16 weights.
    status_t ref_st = status_t::success;
    for (int e = 0; e < E && ref_st == status_t::success; ++e) {
        std::vector<post_op_type_t> ref_po;
        std::vector<tensor_t> bin;
        ref_st = matmul_kernel_test(inp[e], wt[e], bias[e], out_ref[e], ref_po,
                bin,
                /*use_LOWOHA=*/true, kAlgo,
                /*alpha=*/1.0f, /*beta=*/0.0f, /*use_reference=*/true);
    }
    ASSERT_EQ(ref_st, status_t::success) << "reference GEMM (f16) failed";

    bool ok = true;
    for (int e = 0; e < E && ok; ++e) {
        compare_tensor_2D_matrix(out[e], out_ref[e], M, N, K, f16_rtol, f16_eps,
                ok,
                /*enable_f32_relaxation=*/false, /*alpha=*/1.0f);
    }
    EXPECT_TRUE(ok) << "group_matmul f16 output mismatch vs reference "
                       "(prepacked weights)";

    for (int e = 0; e < E; ++e)
        zendnnl_aligned_free(prepacked[e]);
}

// ===============================================================================
// Caller-prepacked CK weights select their corresponding executor.
//
// `mem_format_b == 'r'` plus the CK format tag means the caller handed us
// custom-kernel VNNI bytes. Only ALGO 3 can read that layout, so provenance
// overrides a pinned ALGO 5 scheduler and routes to the custom kernel.
//
// The execution-path assertion below prevents a non-CK kernel from
// accidentally consuming these bytes as raw row-major storage.
TEST(GroupReorderModelE2E, PrepackedCkWeightsRunFusedTightFlow) {
    using zendnnl::lowoha::matmul::group_matmul_direct;
    using zendnnl::ops::matmul_algo_t;

    constexpr int E = 4;
    constexpr int M = 8;
    constexpr int K = 32; // hidden
    constexpr int N = 64; // gate_up width (even: gated act halves it)

    reset_grp_matmul_caches();

    tensor_factory_t tf {};
    std::vector<tensor_t> inp(E), w13(E), w2(E), d2(E), d1_ref(E), d2_ref(E);
    std::vector<const void *> w13_raw(E), w2_raw(E);
    for (int e = 0; e < E; ++e) {
        inp[e] = tf.uniform_dist_tensor({M, K}, data_type_t::bf16, 2.0, false);
        w13[e] = tf.uniform_dist_tensor({K, N}, data_type_t::bf16, 2.0, false);
        // Down weight: consumes the post-activation width (N/2) -> hidden.
        w2[e] = tf.uniform_dist_tensor(
                {N / 2, K}, data_type_t::bf16, 2.0, false);
        d2[e] = tf.uniform_dist_tensor({M, K}, data_type_t::bf16, 2.0);
        d1_ref[e] = tf.zero_tensor({M, N}, data_type_t::bf16);
        d2_ref[e] = tf.zero_tensor({M, K}, data_type_t::bf16);
        w13_raw[e] = w13[e].get_raw_handle_unsafe();
        w2_raw[e] = w2[e].get_raw_handle_unsafe();
    }

    // Prepack W13 into caller-owned CK VNNI buffers. The public fused-MoE
    // struct has no independent Op2 format tag, so down_weight remains raw.
    auto prepack_half
            = [&](const std::vector<const void *> &src_w, int k_dim, int n_dim,
                      bool interleave, std::vector<void *> &out_bufs,
                      std::vector<zendnnl::lowoha::reorder_format_tag>
                              &out_tags) {
        std::vector<rdr::reorder_params_t> rp(E);
        for (int e = 0; e < E; ++e) {
            rp[e].is_prepack = true;
            rp[e].prepack.format_tag.format
                    = zendnnl::lowoha::packed_format::moe_custom_kernel;
            rp[e].prepack.wei_dtype = data_type_t::bf16;
            rp[e].prepack.src_dtype = data_type_t::bf16;
            rp[e].prepack.K = k_dim;
            rp[e].prepack.N = n_dim;
            rp[e].prepack.ldb = n_dim;
            rp[e].prepack.transposed = false;
            rp[e].prepack.interleave_split_halves = interleave;
            if (interleave) {
                rp[e].prepack.format_tag.format = zendnnl::lowoha::
                        packed_format::moe_custom_kernel_split_halves;
            }
            const size_t bytes = rdr::weight_prepack_size(rp[e]);
            ASSERT_GT(bytes, 0u);
            out_bufs[e] = zendnnl_aligned_alloc(64, bytes);
            ASSERT_NE(out_bufs[e], nullptr);
        }
        ASSERT_EQ(rdr::group_reorder(src_w, out_bufs, rp),
                zendnnl::memory::status_t::success);
        for (int e = 0; e < E; ++e)
            out_tags[e] = rp[e].prepack.format_tag;
    };

    std::vector<void *> pk13(E, nullptr);
    std::vector<zendnnl::lowoha::reorder_format_tag> pk13_tags(E);
    prepack_half(w13_raw, K, N, /*interleave=*/true, pk13, pk13_tags);

    std::vector<char> layouts(E, 'r');
    std::vector<bool> transAs(E, false), transBs(E, false), is_wc(E, true);
    std::vector<int> Ms(E, M), Ns(E, N), Ks(E, K);
    std::vector<float> alphas(E, 1.0f), betas(E, 0.0f);
    std::vector<int> ldas(E, K), ldbs(E, N), ldcs(E, 0);
    std::vector<const void *> srcs(E), weis(E), no_bias(E, nullptr);
    std::vector<void *> dsts(E, nullptr), dsts2(E), d1_ref_ptr(E),
            d2_ref_ptr(E);
    std::vector<matmul_params> params(E);
    for (int e = 0; e < E; ++e) {
        srcs[e] = inp[e].get_raw_handle_unsafe();
        weis[e] = pk13[e];
        dsts2[e] = d2[e].get_raw_handle_unsafe();
        d1_ref_ptr[e] = d1_ref[e].get_raw_handle_unsafe();
        d2_ref_ptr[e] = d2_ref[e].get_raw_handle_unsafe();
        params[e].dtypes.src = data_type_t::bf16;
        params[e].dtypes.wei = data_type_t::bf16;
        params[e].dtypes.dst = data_type_t::bf16;
        params[e].dtypes.bias = data_type_t::none;
        params[e].mem_format_b = 'r'; // caller-prepacked ...
        params[e].reorder_format = pk13_tags[e];
        params[e].lowoha_algo
                = matmul_algo_t::moe_custom_kernel; // ... as CK VNNI
        params[e].num_threads = 0;
    }

    // Fused MoE: W13 -> silu_and_mul -> W2, the shape ALGO 5 fuses.
    auto fused = mt::make_fused_moe_op2(E, K, w2_raw, no_bias);
    fused.dst_down = dsts2;
    fused.ldc_down = std::vector<int>(E, K);
    for (int e = 0; e < E; ++e) {
        fused.ldb_down[e] = K;
    }
    grp_matmul_gated_act_params act {};
    act.act = grp_matmul_gated_act_t::silu_and_mul;

    ASSERT_EQ(mt::run_legacy_2call_ref(std::vector<int>(E, M), K, N, N / 2, K,
                      data_type_t::bf16, act.act, srcs, w13_raw, w2_raw,
                      d1_ref_ptr, d2_ref_ptr),
            status_t::success);

    // The CK fused path supports a tight library-owned Op1 arena. A
    // caller-owned wide Op1 destination disables CK and cannot consume CK
    // bytes safely.
    mt::FusedMoeTightOverride tight_guard(true);
    mt::AlgoEnvGuard algo_guard(3);
    mt::ExecutionPathCaptureGuard mode_capture;
    const status_t st = group_matmul_direct(layouts, transAs, transBs, Ms, Ns,
            Ks, alphas, srcs, ldas, weis, ldbs, no_bias, betas, dsts, ldcs,
            is_wc, params, /*moe_postop=*/nullptr, &act, &fused);

    EXPECT_EQ(st, status_t::success);
    const char *mode = zendnnl::lowoha::matmul::test_api::
                               s_last_group_matmul_direct_execution_path.load(
                                       std::memory_order_relaxed);
    ASSERT_NE(mode, nullptr);
    EXPECT_NE(std::string(mode).find("custom"), std::string::npos) << mode;
    double reference_l1 = 0.0;
    for (int e = 0; e < E; ++e) {
        const auto *actual = static_cast<const mt::bfloat16_t *>(
                d2[e].get_raw_handle_unsafe());
        const auto *reference = static_cast<const mt::bfloat16_t *>(
                d2_ref[e].get_raw_handle_unsafe());
        for (int m = 0; m < M; ++m) {
            float row_peak = 0.0f;
            for (int n = 0; n < K; ++n) {
                const float expected = static_cast<float>(reference[m * K + n]);
                row_peak = std::max(row_peak, std::abs(expected));
                reference_l1 += std::abs(expected);
            }
            for (int n = 0; n < K; ++n) {
                const float expected = static_cast<float>(reference[m * K + n]);
                EXPECT_NEAR(static_cast<float>(actual[m * K + n]), expected,
                        0.03f * row_peak + 0.05f)
                        << "expert=" << e << " row=" << m << " col=" << n;
            }
        }
    }
    EXPECT_GT(reference_l1, 1.0e-3);

    std::vector<matmul_params> wrong_tags = params;
    for (auto &p : wrong_tags) {
        p.reorder_format.format
                = zendnnl::lowoha::packed_format::moe_custom_kernel;
    }
    std::vector<std::vector<uint8_t>> wrong_dst_before(E);
    for (int e = 0; e < E; ++e) {
        wrong_dst_before[e].resize(
                static_cast<size_t>(M) * K * sizeof(mt::bfloat16_t));
        std::memcpy(wrong_dst_before[e].data(), dsts2[e],
                wrong_dst_before[e].size());
    }
    EXPECT_EQ(group_matmul_direct(layouts, transAs, transBs, Ms, Ns, Ks, alphas,
                      srcs, ldas, weis, ldbs, no_bias, betas, dsts, ldcs, is_wc,
                      wrong_tags, /*moe_postop=*/nullptr, &act, &fused),
            status_t::failure)
            << "a canonical CK tag must not alias split-interleaved bytes";
    for (int e = 0; e < E; ++e) {
        EXPECT_EQ(std::memcmp(wrong_dst_before[e].data(), dsts2[e],
                          wrong_dst_before[e].size()),
                0)
                << "expert=" << e;
    }

    for (int e = 0; e < E; ++e)
        zendnnl_aligned_free(pk13[e]);
}

// ===============================================================================
// Caller-prepacked CK weights on shapes the N-tile planner used to send to
// Sequential, which runs every expert on AOCL from the weight buffer and so
// read these VNNI bytes as a plain weight.
//
// Runs one ALGO 3 call over `E` caller-prepacked bf16 experts and checks every
// output element against a double-precision reference on the raw weights.
enum class ck_tag_corruption_t { none, capacity, algorithm };

void expect_prepacked_ck_call_matches_reference(int E, int M, int K, int N,
        int num_threads,
        ck_tag_corruption_t corruption = ck_tag_corruption_t::none,
        int requested_pack_nr = 0) {
    using zendnnl::lowoha::matmul::group_matmul_direct;
    using zendnnl::ops::matmul_algo_t;

    std::vector<std::vector<bfloat16_t>> src(E), wei(E), dst(E);
    std::vector<const void *> raw(E);
    for (int e = 0; e < E; ++e) {
        src[e].resize(static_cast<size_t>(M) * K);
        wei[e].resize(static_cast<size_t>(K) * N);
        // beta == 0 must overwrite every element. A zero prefill passes
        // ASSERT_NEAR when the reference is within about 0.01.
        dst[e].assign(static_cast<size_t>(M) * N,
                bfloat16_t(std::numeric_limits<float>::quiet_NaN()));
        mt::fill_src(src[e], e, 0.5f);
        mt::fill_wei1(wei[e], e, 0.1f);
        raw[e] = wei[e].data();
    }

    std::vector<rdr::reorder_params_t> rp(E);
    std::vector<void *> packed(E, nullptr);
    for (int e = 0; e < E; ++e) {
        rp[e].is_prepack = true;
        rp[e].prepack.format_tag.format
                = zendnnl::lowoha::packed_format::moe_custom_kernel;
        rp[e].prepack.wei_dtype = data_type_t::bf16;
        rp[e].prepack.src_dtype = data_type_t::bf16;
        rp[e].prepack.K = K;
        rp[e].prepack.N = N;
        rp[e].prepack.ldb = N;
        rp[e].prepack.transposed = false;
        rp[e].prepack.pack_nr = requested_pack_nr;
        const size_t bytes = rdr::weight_prepack_size(rp[e]);
        ASSERT_GT(bytes, 0u);
        packed[e] = zendnnl_aligned_alloc(64, bytes);
        ASSERT_NE(packed[e], nullptr);
    }
    ASSERT_EQ(rdr::group_reorder(raw, packed, rp),
            zendnnl::memory::status_t::success);

    std::vector<char> layouts(E, 'r');
    std::vector<bool> transAs(E, false), transBs(E, false), is_wc(E, true);
    std::vector<int> Ms(E, M), Ns(E, N), Ks(E, K);
    std::vector<float> alphas(E, 1.0f), betas(E, 0.0f);
    std::vector<int> ldas(E, K), ldbs(E, N), ldcs(E, N);
    std::vector<const void *> srcs(E), weis(E), no_bias(E, nullptr);
    std::vector<void *> dsts(E);
    std::vector<matmul_params> params(E);
    for (int e = 0; e < E; ++e) {
        srcs[e] = src[e].data();
        weis[e] = packed[e];
        dsts[e] = dst[e].data();
        params[e].dtypes.src = data_type_t::bf16;
        params[e].dtypes.wei = data_type_t::bf16;
        params[e].dtypes.dst = data_type_t::bf16;
        params[e].dtypes.bias = data_type_t::none;
        params[e].mem_format_b = 'r';
        params[e].reorder_format = rp[e].prepack.format_tag;
        params[e].lowoha_algo = matmul_algo_t::moe_custom_kernel;
        params[e].num_threads = num_threads;
        if (corruption == ck_tag_corruption_t::capacity) {
            params[e].wei_buffer_capacity_bytes = 1;
        } else if (corruption == ck_tag_corruption_t::algorithm) {
            params[e].lowoha_algo = matmul_algo_t::aocl_dlp_blocked;
        }
    }
    const status_t st = group_matmul_direct(layouts, transAs, transBs, Ms, Ns,
            Ks, alphas, srcs, ldas, weis, ldbs, no_bias, betas, dsts, ldcs,
            is_wc, params, /*moe_postop=*/nullptr);
    if (corruption != ck_tag_corruption_t::none) {
        EXPECT_EQ(st, status_t::failure);
        for (int e = 0; e < E; ++e)
            zendnnl_aligned_free(packed[e]);
        return;
    }
    EXPECT_EQ(st, status_t::success);

    if (st == status_t::success) {
        for (int e = 0; e < E; ++e) {
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) {
                        ref += static_cast<double>(static_cast<float>(
                                       src[e][static_cast<size_t>(m) * K + k]))
                                * static_cast<float>(
                                        wei[e][static_cast<size_t>(k) * N + n]);
                    }
                    const float got = static_cast<float>(
                            dst[e][static_cast<size_t>(m) * N + n]);
                    ASSERT_NEAR(got, ref, std::abs(ref) * 0.01 + 0.01)
                            << "expert " << e << " row " << m << " col " << n;
                }
            }
        }
    }
    for (int e = 0; e < E; ++e)
        zendnnl_aligned_free(packed[e]);
}

// More experts than the planner holds run as slices on the custom kernel.
// Before, the custom kernel declined the call and it failed closed.
TEST(GroupReorderModelE2E, PrepackedCkWeightsPastPlanCapacity) {
    if (!ck::bf16_isa_supported()) {
        GTEST_SKIP() << "AVX-512 BF16 not available";
    }
    reset_grp_matmul_caches();
    mt::AlgoEnvGuard algo3(3);
    mt::CustomKernelOverride ck_on(true);
    expect_prepacked_ck_call_matches_reference(
            /*E=*/300, /*M=*/2, /*K=*/64, /*N=*/64, /*num_threads=*/0);
}

// A shape too thin to split N-wise keeps the custom kernel under
// N_TILE_STRATEGY=0.  Before, the planner sent it to Sequential, which
// returned success with output computed from the packed bytes.  Two experts
// on 16 threads leave a team of 8 per expert, and N=128 holds no full
// decode tile.
TEST(GroupReorderModelE2E, PrepackedCkWeightsThinNUnderAutoStrategy) {
    if (!ck::bf16_isa_supported()) {
        GTEST_SKIP() << "AVX-512 BF16 not available";
    }
    reset_grp_matmul_caches();
    mt::AlgoEnvGuard algo3(3);
    mt::CustomKernelOverride ck_on(true);
    mt::NTileStrategyOverride auto_strategy(0);
    expect_prepacked_ck_call_matches_reference(
            /*E=*/2, /*M=*/4, /*K=*/64, /*N=*/128, /*num_threads=*/16);
}

TEST(GroupReorderModelE2E, PrepackedCkExplicitPackWidthSelectsMatchingKernel) {
    if (!ck::bf16_isa_supported()) {
        GTEST_SKIP() << "AVX-512 BF16 not available";
    }
    reset_grp_matmul_caches();
    mt::AlgoEnvGuard algo3(3);
    mt::CustomKernelOverride ck_on(true);
    mt::CustomKernelNROverride nr64(64);
    expect_prepacked_ck_call_matches_reference(/*E=*/2, /*M=*/4, /*K=*/64,
            /*N=*/64, /*num_threads=*/2, ck_tag_corruption_t::none,
            /*requested_pack_nr=*/ck::kNRMax);
}

TEST(GroupReorderModelE2E, PrepackedCkRejectsCapacityAndAlgorithmMismatch) {
    if (!ck::bf16_isa_supported()) {
        GTEST_SKIP() << "AVX-512 BF16 not available";
    }
    reset_grp_matmul_caches();
    mt::AlgoEnvGuard algo3(3);
    mt::CustomKernelOverride ck_on(true);
    for (const ck_tag_corruption_t corruption :
            {ck_tag_corruption_t::capacity, ck_tag_corruption_t::algorithm}) {
        SCOPED_TRACE(static_cast<int>(corruption));
        expect_prepacked_ck_call_matches_reference(/*E=*/1, /*M=*/2, /*K=*/64,
                /*N=*/64, /*num_threads=*/1, corruption);
    }
}

TEST(GroupReorderModelE2E, NativeTagRejectsUnrepresentableGroupedWeight) {
    constexpr int M = 1, K = 8, N = 8;
    std::vector<float> src(static_cast<size_t>(M) * K, 1.0f);
    std::vector<int32_t> weight(static_cast<size_t>(K) * N, 1);
    std::vector<float> dst(static_cast<size_t>(M) * N, 7.0f);
    std::vector<char> layouts {'r'};
    std::vector<bool> transAs {false}, transBs {false}, is_wc {true};
    std::vector<int> Ms {M}, Ns {N}, Ks {K}, ldas {K}, ldbs {N}, ldcs {N};
    std::vector<float> alphas {1.0f}, betas {0.0f};
    std::vector<const void *> srcs {src.data()}, weights {weight.data()},
            biases {nullptr};
    std::vector<void *> dsts {dst.data()};
    std::vector<matmul_params> params(1);
    params[0].dtypes.src = data_type_t::f32;
    params[0].dtypes.wei = data_type_t::s32;
    params[0].dtypes.dst = data_type_t::f32;
    params[0].mem_format_b = 'r';
    params[0].reorder_format.format
            = zendnnl::lowoha::packed_format::native_brgemm;

    EXPECT_EQ(group_matmul_direct(layouts, transAs, transBs, Ms, Ns, Ks, alphas,
                      srcs, ldas, weights, ldbs, biases, betas, dsts, ldcs,
                      is_wc, params),
            status_t::failure);
    for (float value : dst)
        EXPECT_EQ(value, 7.0f);
}

TEST(GroupReorderModelE2E, ReorderedAndGgmlDescriptorsConflict) {
    constexpr int M = 1, K = 8, N = 8;
    std::vector<float> src(static_cast<size_t>(M) * K, 1.0f);
    std::vector<float> weight(static_cast<size_t>(K) * N, 1.0f);
    std::vector<float> dst(static_cast<size_t>(M) * N, 7.0f);
    std::vector<matmul_params> params(1);
    params[0].dtypes.src = data_type_t::f32;
    params[0].dtypes.wei = data_type_t::f32;
    params[0].dtypes.dst = data_type_t::f32;
    params[0].mem_format_b = 'r';
    params[0].reorder_format.format = zendnnl::lowoha::packed_format::aocl_dlp;
    params[0].packing.pack_format_b = 1;

    EXPECT_EQ(group_matmul_direct(/*layout=*/ {'r'}, /*transA=*/ {false},
                      /*transB=*/ {false}, /*M=*/ {M}, /*N=*/ {N}, /*K=*/ {K},
                      /*alpha=*/ {1.0f}, /*src=*/ {src.data()}, /*lda=*/ {K},
                      /*weight=*/ {weight.data()}, /*ldb=*/ {N},
                      /*bias=*/ {nullptr}, /*beta=*/ {0.0f},
                      /*dst=*/ {dst.data()}, /*ldc=*/ {N},
                      /*is_weights_const=*/ {true}, params),
            status_t::failure);
    for (float value : dst)
        EXPECT_EQ(value, 7.0f);
}

// Under AUTO with ZENDNNL_MATMUL_WEIGHT_CACHE=2 the prepack packs every expert
// of a call in place, so it must skip a call that carries a caller-prepacked
// expert, even an idle one, whose bytes would be packed a second time.
TEST(GroupReorderModelE2E, IdlePrepackedCkWeightsKeepTheirBytes) {
    using zendnnl::lowoha::matmul::group_matmul_direct;
    using zendnnl::ops::matmul_algo_t;
    if (!ck::bf16_isa_supported()) {
        GTEST_SKIP() << "AVX-512 BF16 not available";
    }
    reset_grp_matmul_caches();
    mt::AlgoEnvGuard auto_algo(0);
    mt::CustomKernelOverride ck_on(true);
    WeightCacheGuard wc_in_place(2);

    // Experts 0 and 1 are raw and active, 2 and 3 prepacked and idle.
    constexpr int E = 4, M = 8, K = 256, N = 256;
    std::vector<std::vector<bfloat16_t>> src(E), wei(E), dst(E);
    for (int e = 0; e < E; ++e) {
        src[e].resize(static_cast<size_t>(M) * K);
        wei[e].resize(static_cast<size_t>(K) * N);
        dst[e].assign(static_cast<size_t>(M) * N, bfloat16_t(0.0f));
        mt::fill_src(src[e], e, 0.5f);
        mt::fill_wei1(wei[e], e, 0.1f);
    }
    std::vector<rdr::reorder_params_t> rp(2);
    std::vector<const void *> raw {wei[2].data(), wei[3].data()};
    std::vector<void *> packed(2, nullptr);
    size_t bytes = 0;
    for (auto &r : rp) {
        r.is_prepack = true;
        r.prepack.format_tag.format
                = zendnnl::lowoha::packed_format::moe_custom_kernel;
        r.prepack.wei_dtype = data_type_t::bf16;
        r.prepack.src_dtype = data_type_t::bf16;
        r.prepack.K = K;
        r.prepack.N = N;
        r.prepack.ldb = N;
        r.prepack.transposed = false;
        r.prepack.pack_nr = 0;
        bytes = rdr::weight_prepack_size(r);
        ASSERT_GT(bytes, 0u);
    }
    for (auto &p : packed) {
        p = zendnnl_aligned_alloc(64, bytes);
        ASSERT_NE(p, nullptr);
    }
    ASSERT_EQ(rdr::group_reorder(raw, packed, rp),
            zendnnl::memory::status_t::success);
    std::vector<std::vector<char>> image(2);
    for (int i = 0; i < 2; ++i) {
        const char *p = static_cast<const char *>(packed[i]);
        image[i].assign(p, p + bytes);
    }

    std::vector<char> layouts(E, 'r');
    std::vector<bool> transAs(E, false), transBs(E, false), is_wc(E, true);
    std::vector<int> Ms {M, M, 0, 0}, Ns(E, N), Ks(E, K);
    std::vector<float> alphas(E, 1.0f), betas(E, 0.0f);
    std::vector<int> ldas(E, K), ldbs(E, N), ldcs(E, N);
    std::vector<const void *> srcs(E), no_bias(E, nullptr);
    std::vector<const void *> weis {
            wei[0].data(), wei[1].data(), packed[0], packed[1]};
    std::vector<void *> dsts(E);
    std::vector<matmul_params> params(E);
    for (int e = 0; e < E; ++e) {
        srcs[e] = src[e].data();
        dsts[e] = dst[e].data();
        params[e].dtypes.src = data_type_t::bf16;
        params[e].dtypes.wei = data_type_t::bf16;
        params[e].dtypes.dst = data_type_t::bf16;
        params[e].dtypes.bias = data_type_t::none;
        if (e >= 2) {
            params[e].mem_format_b = 'r';
            params[e].reorder_format = rp[e - 2].prepack.format_tag;
            params[e].lowoha_algo = matmul_algo_t::moe_custom_kernel;
        }
    }
    EXPECT_EQ(group_matmul_direct(layouts, transAs, transBs, Ms, Ns, Ks, alphas,
                      srcs, ldas, weis, ldbs, no_bias, betas, dsts, ldcs, is_wc,
                      params, /*moe_postop=*/nullptr),
            status_t::success);
    for (int i = 0; i < 2; ++i) {
        EXPECT_EQ(std::memcmp(packed[i], image[i].data(), bytes), 0)
                << "prepacked expert " << (i + 2);
        zendnnl_aligned_free(packed[i]);
    }
}

} // namespace
