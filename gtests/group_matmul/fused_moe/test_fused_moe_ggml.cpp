/********************************************************************************
# * Copyright (c) 2024-2026 Advanced Micro Devices, Inc. All rights reserved.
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

/// @file test_fused_moe_ggml.cpp
/// @brief Fused-MoE (Op1 → gated act → Op2 in one call) with GGML Q8_0
///        block-quantized weights on BOTH projections.
///
/// `params[i].packing.pack_format_b == 1` marks an expert's gate/up weight
/// (`weight[i]`) AND its down weight (`fused.down_weight[i]`) as GGML-packed;
/// `group_matmul_direct` unpacks + AOCL sym-quant-reorders both per active
/// expert, then runs the per-group dynamic-quant two-pass.
///
/// Strategy: the fused single call is compared against a 2-call **non-fused**
/// GGML reference (Op1+act, then Op2) built from the SAME packed weights.  That
/// isolates the new fused wiring (both-weights unpack + Op2 scale/format
/// plumbing); the GGML unpack's numerical correctness vs an f32 reference is
/// covered separately by test_ggml_per_group.cpp.  Sparse routing (inactive
/// experts with M=0) and several gated activations are exercised.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "gtest_utils.hpp"
#include "lowoha_operators/common/omp_thread_control.hpp"
#include "lowoha_operators/matmul/ggml_weight_unpack.hpp"
#include "lowoha_operators/matmul/group_matmul/common/group_matmul_parallel_common.hpp"
#include "lowoha_operators/matmul/group_matmul/prepack/prepack.hpp"
#include "moe_test_utils.hpp"

namespace {

using namespace moe_test_utils;
using zendnnl::error_handling::status_t;
using zendnnl::lowoha::matmul::group_matmul_direct;
using zendnnl::lowoha::matmul::grp_matmul_fused_moe_params;
using zendnnl::lowoha::matmul::grp_matmul_gated_act_params;
using zendnnl::lowoha::matmul::grp_matmul_gated_act_t;
using zendnnl::lowoha::matmul::matmul_params;
using data_type_t = zendnnl::common::data_type_t;

constexpr int kBlk = 32; // GGML Q8_0 group size
constexpr size_t kBlkBytes = 34; // fp16 scale + 32 int8 per block

// Pack a plain s8 [K, N] weight (+ its per-group {K/32, N} bf16 scale) into the
// GGML Q8_0 (N-major) byte layout the API unpacks.  Mirrors the single-matmul
// INT8_PER_GROUP_GGML_PACKED packing.
void pack_q8_0_from_s8(const int8_t *s8_kn, const uint16_t *scale_bf16,
        int64_t K, int64_t N, std::vector<uint8_t> &out) {
    const int64_t ng = K / kBlk;
    std::vector<int8_t> wt_nk(static_cast<size_t>(K) * N);
    for (int64_t ki = 0; ki < K; ++ki)
        for (int64_t ni = 0; ni < N; ++ni)
            wt_nk[ni * K + ki] = s8_kn[ki * N + ni];
    std::vector<float> scl(static_cast<size_t>(ng) * N);
    for (size_t i = 0; i < scl.size(); ++i) {
        uint32_t bits = static_cast<uint32_t>(scale_bf16[i])
                << 16; // bf16 -> f32
        std::memcpy(&scl[i], &bits, sizeof(float));
    }
    out.resize(static_cast<size_t>(N) * ng * kBlkBytes);
    repack_weights_q8_0(wt_nk.data(), scl.data(), N, K, out.data());
}

// Build the per-group dynamic-INT8 + GGML-packed params for one GEMM.
// src bf16 → s8 (dynamic, per-group {M, K/32}); weight GGML-packed s8.
matmul_params make_ggml_dyn_params(int M, int K) {
    matmul_params p;
    p.dtypes.src = data_type_t::bf16;
    p.dtypes.wei = data_type_t::s8;
    p.dtypes.dst = data_type_t::bf16;
    p.dtypes.compute = data_type_t::s8;
    p.dynamic_quant = true;
    p.packing.pack_format_b = 1; // GGML packed (both Op1 & Op2 by contract)
    p.num_threads = 0;
    p.quant_params.src_scale.buff = nullptr; // dynamic: group-DQ allocates
    // Must match the GGML weight scale dtype (bf16) — the AOCL sym-quant GEMM
    // requires the A (activation) and B (weight) scale factor types to agree.
    p.quant_params.src_scale.dt = data_type_t::bf16;
    // Per-group, group_size 32; dims[0] must equal this expert's row count.
    p.quant_params.src_scale.dims = {M, K / kBlk};
    return p;
}

/// One scenario: build E experts with GGML-packed gate/up + down weights, run
/// the fused single call, and compare against the 2-call non-fused GGML
/// reference.  `rows[e] == 0` => inactive expert (no routed tokens).
///
/// `use_vertical_fusion` selects how the fused call is dispatched:
///   * false (default) — ALGO 1 full-N AOCL sym-quant two-pass (the original
///     coverage: exercises the fused unpack + Op2 scale/format plumbing).
///   * true            — ALGO 2 + forced vertical fusion (M-tile pipeline).
///     The per-group / GGML-reordered weights flow through the single-pass
///     executor; the test additionally asserts the capture tag is
///     `kVerticalFusionDQINT8` (the executor really engaged, not a silent
///     fall-back) and still checks the result against the ALGO-1 reference.
void run_fused_ggml_scenario(const std::string &label,
        const std::vector<int> &rows, int H, int dim, int act_int,
        bool use_vertical_fusion = false, int ntile_algo_pin = -1) {
    ASSERT_EQ(H % kBlk, 0) << label << ": H must be a multiple of 32";
    ASSERT_GE(H / kBlk, 2) << label;
    const int N_gate_up = 2 * dim; // gate + up
    const int K_down = dim; // gated activation halves Op1 output
    ASSERT_EQ(K_down % kBlk, 0) << label << ": dim must be a multiple of 32";
    ASSERT_GE(K_down / kBlk, 2) << label;

    const auto act = static_cast<grp_matmul_gated_act_t>(act_int);
    ASSERT_NE(act, grp_matmul_gated_act_t::none) << label;

    // Every scenario allocates a fresh weight bank. Clear all pointer-keyed
    // group caches so allocator address reuse from an earlier parametrized
    // test cannot serve stale packed weights.
    reset_grp_matmul_caches();

    const int E = static_cast<int>(rows.size());
    int M_buf = 1;
    for (int r : rows)
        M_buf = std::max(M_buf, r);

    tensor_factory_t factory;
    const data_type_t dt = data_type_t::bf16; // fused Op2 quant is bf16-only
    const data_type_t scale_dt = data_type_t::bf16;

    std::vector<tensor_t> w1_s8(E), w1_scale(E), w1_zp(E);
    std::vector<tensor_t> w2_s8(E), w2_scale(E), w2_zp(E);
    std::vector<tensor_t> src_t(E), w1_pk_t(E), w2_pk_t(E);
    std::vector<std::vector<uint8_t>> w1_pk(E), w2_pk(E);
    std::vector<std::vector<uint8_t>> w1_before(E), w2_before(E);
    std::vector<const void *> srcs(E), w1_pk_p(E), w2_pk_p(E);

    // uniform_dist_tensor seeds from the global `seed`; bump it per expert for
    // independent data, then restore so the mutation does not leak into other
    // tests in the process.
    const int64_t saved_seed = seed;

    for (int e = 0; e < E; ++e) {
        // Independent data per expert so a routing/weight mix-up is detectable.
        seed = saved_seed + 1 + e;

        auto w1_ref = factory.uniform_dist_tensor(
                {static_cast<uint64_t>(H), static_cast<uint64_t>(N_gate_up)},
                dt, 2.0);
        ASSERT_EQ(quant_params_compute(factory, w1_ref, dt, data_type_t::s8,
                          {H / kBlk, N_gate_up}, scale_dt, w1_scale[e],
                          w1_zp[e], &w1_s8[e]),
                status_t::success)
                << label << ": w1 quant (e=" << e << ")";
        pack_q8_0_from_s8(
                static_cast<const int8_t *>(w1_s8[e].get_raw_handle_unsafe()),
                static_cast<const uint16_t *>(
                        w1_scale[e].get_raw_handle_unsafe()),
                H, N_gate_up, w1_pk[e]);
        w1_pk_t[e] = factory.copy_tensor(
                {static_cast<uint64_t>(H), static_cast<uint64_t>(N_gate_up)},
                data_type_t::s8,
                std::make_pair(
                        w1_pk[e].size(), static_cast<void *>(w1_pk[e].data())),
                /*trans=*/true, /*is_blocked=*/false);

        auto w2_ref = factory.uniform_dist_tensor(
                {static_cast<uint64_t>(K_down), static_cast<uint64_t>(H)}, dt,
                2.0);
        ASSERT_EQ(quant_params_compute(factory, w2_ref, dt, data_type_t::s8,
                          {K_down / kBlk, H}, scale_dt, w2_scale[e], w2_zp[e],
                          &w2_s8[e]),
                status_t::success)
                << label << ": w2 quant (e=" << e << ")";
        pack_q8_0_from_s8(
                static_cast<const int8_t *>(w2_s8[e].get_raw_handle_unsafe()),
                static_cast<const uint16_t *>(
                        w2_scale[e].get_raw_handle_unsafe()),
                K_down, H, w2_pk[e]);
        w2_pk_t[e] = factory.copy_tensor(
                {static_cast<uint64_t>(K_down), static_cast<uint64_t>(H)},
                data_type_t::s8,
                std::make_pair(
                        w2_pk[e].size(), static_cast<void *>(w2_pk[e].data())),
                /*trans=*/true, /*is_blocked=*/false);

        src_t[e] = factory.uniform_dist_tensor(
                {static_cast<uint64_t>(M_buf), static_cast<uint64_t>(H)}, dt,
                2.0);

        srcs[e] = src_t[e].get_raw_handle_unsafe();
        w1_pk_p[e] = w1_pk_t[e].get_raw_handle_unsafe();
        w2_pk_p[e] = w2_pk_t[e].get_raw_handle_unsafe();
        w1_before[e].assign(w1_pk[e].begin(), w1_pk[e].end());
        w2_before[e].assign(w2_pk[e].begin(), w2_pk[e].end());
    }
    seed = saved_seed; // restore global RNG seed

    const std::vector<int> Ms = rows;
    std::vector<char> layout(E, 'r');
    std::vector<bool> transA(E, false), transB(E, true), is_wc(E, true);
    std::vector<float> alpha(E, 1.0f), beta(E, 0.0f);
    std::vector<const void *> no_bias(E, nullptr);

    TypedBuffers d1_ref, d2_ref, d1_test, d2_test;
    d1_ref.alloc(E, static_cast<size_t>(M_buf) * N_gate_up, /*is_bf16=*/true);
    d2_ref.alloc(E, static_cast<size_t>(M_buf) * H, true);
    d1_test.alloc(E, static_cast<size_t>(M_buf) * N_gate_up, true);
    d2_test.alloc(E, static_cast<size_t>(M_buf) * H, true);

    grp_matmul_gated_act_params act_params {};
    act_params.act = act;

    // ── Reference: 2 separate non-fused GGML calls (Op1+act, then Op2) ──
    {
        // The per-group GGML reference always runs the full-N AOCL sym-quant
        // two-pass (ALGO 1) — the known-good baseline the fused result (whether
        // two-pass or vertical-fusion) is verified against.
        AlgoEnvGuard ref_algo(1);
        // Op1 (gate/up) + gated activation.
        std::vector<matmul_params> p1(E);
        for (int e = 0; e < E; ++e)
            p1[e] = make_ggml_dyn_params(Ms[e], H);
        std::vector<int> Ns(E, N_gate_up), Ks(E, H), lda(E, H), ldb(E, H),
                ldc(E, N_gate_up);
        auto d1_p = d1_ref.ptrs(true);
        ASSERT_EQ(group_matmul_direct(layout, transA, transB, Ms, Ns, Ks, alpha,
                          srcs, lda, w1_pk_p, ldb, no_bias, beta, d1_p, ldc,
                          is_wc, p1, nullptr, &act_params),
                status_t::success)
                << label << ": ref Op1";

        // Op2 (down): source is the activated Op1 output [M, K_down] read at the
        // gate+up stride.
        std::vector<matmul_params> p2(E);
        for (int e = 0; e < E; ++e)
            p2[e] = make_ggml_dyn_params(Ms[e], K_down);
        std::vector<int> Ns2(E, H), Ks2(E, K_down), lda2(E, N_gate_up),
                ldb2(E, K_down), ldc2(E, H);
        std::vector<const void *> srcs2(E);
        auto d1_cp = d1_ref.cptrs(true);
        for (int e = 0; e < E; ++e)
            srcs2[e] = d1_cp[e];
        auto d2_p = d2_ref.ptrs(true);
        ASSERT_EQ(group_matmul_direct(layout, transA, transB, Ms, Ns2, Ks2,
                          alpha, srcs2, lda2, w2_pk_p, ldb2, no_bias, beta,
                          d2_p, ldc2, is_wc, p2),
                status_t::success)
                << label << ": ref Op2";
    }

    // The pinned ALGO-1 reference reorders the unpacked GGML weights in place
    // (WEIGHT_CACHE=2).  One in-place buffer cannot serve two pinned
    // algorithms: an ALGO-3 call would pack that blocked image as raw weights.
    // The fused call therefore starts from fresh caches, as in a process that
    // never ran the reference.
    reset_grp_matmul_caches();

    // ── Test: single fused call (Op1 → act → Op2) with GGML weights ──
    int mtile_tag = 0;
    std::string fused_mode;
    {
        // Default: ALGO 1 two-pass.  Opt-in: ALGO 2 + FORCED vertical fusion with
        // a generous per-thread scratch budget so the GGML / per-group M-tile
        // pipeline engages on these shapes.  All guards restore on scope exit.
        std::unique_ptr<AlgoEnvGuard> fused_algo;
        std::unique_ptr<moe_test_utils::MoEVerticalFusionOverride> vf_guard;
        std::unique_ptr<moe_test_utils::MoEPipelineScratchKbOverride>
                scratch_guard;
        std::unique_ptr<moe_test_utils::LastInvocationCaptureGuard> prepack_cap;
        std::unique_ptr<WeightCacheGuard> ntile_wc;
        if (ntile_algo_pin >= 0) {
            // N-tile mode: pin ALGO 3 (or AUTO=0, which routes this decode-class
            // shape to ALGO 3) so the fused two-pass N-tiles each op's per-group
            // weight via execute_tile's per-tile repack.  Capture the prepack stats to
            // assert engagement (+ cross-warm under AUTO).
            //
            // Out-of-place (WC=1): in-place skips warmers so aocl.total_attempted
            // is 0. Pinned ALGO never clears WC=2 the way AUTO does. See
            // OutOfPlaceCacheFixture in test_prepack.cpp.
            ntile_wc = std::make_unique<WeightCacheGuard>(1);
            fused_algo = std::make_unique<AlgoEnvGuard>(ntile_algo_pin);
            prepack_cap = std::make_unique<
                    moe_test_utils::LastInvocationCaptureGuard>();
            namespace prepack = zendnnl::lowoha::matmul::group_matmul_prepack;
            prepack::clear_fingerprint_cache_for_test();
            prepack::test_api::clear_last_invocation_stats();
        } else if (use_vertical_fusion) {
            fused_algo = std::make_unique<AlgoEnvGuard>(2);
            vf_guard = std::make_unique<
                    moe_test_utils::MoEVerticalFusionOverride>(1);
            scratch_guard = std::make_unique<
                    moe_test_utils::MoEPipelineScratchKbOverride>(1024);
        } else {
            fused_algo = std::make_unique<AlgoEnvGuard>(1);
        }

        std::vector<matmul_params> pt(E);
        for (int e = 0; e < E; ++e) {
            pt[e] = make_ggml_dyn_params(Ms[e], H);
            // Pin the team size so the M-tile planner's wide-N / round-based gates
            // resolve deterministically regardless of host core count: the VF
            // scenarios below are sized so total_need > num_threads/2 at 32 threads
            // (same rationale as the per-token VF fixtures in test_fused_moe.cpp).
            // The Op2 (down) params inherit this via build_op2_dispatch_params.
            if (use_vertical_fusion) pt[e].num_threads = 32;
        }
        std::vector<int> Ns(E, N_gate_up), Ks(E, H), lda(E, H), ldb(E, H),
                ldc(E, N_gate_up);

        auto fused = make_fused_moe_op2(E, H, w2_pk_p, no_bias);
        fused.dst_down = d2_test.ptrs(true);
        fused.ldc_down = std::vector<int>(E, H);
        fused.ldb_down
                = std::vector<int>(E, K_down); // transB=true => ldb >= K_down
        // down_scale intentionally left empty: GGML scales are embedded in the
        // packed blocks; group_matmul_direct fills the unpacked {K_down/32, H}
        // scale per expert.

        auto d1_p = d1_test.ptrs(true);
        moe_test_utils::MTilePathCaptureGuard cap;
        ExecutionPathCaptureGuard mode_capture;
        ASSERT_EQ(
                group_matmul_direct(layout, transA, transB, Ms, Ns, Ks, alpha,
                        srcs, lda, w1_pk_p, ldb, no_bias, beta, d1_p, ldc,
                        is_wc, pt, /*moe_postop=*/nullptr, &act_params, &fused),
                status_t::success)
                << label << ": fused call";
        mtile_tag = zendnnl::lowoha::matmul::test_api::s_last_m_tile_path.load(
                std::memory_order_relaxed);
        const char *m = zendnnl::lowoha::matmul::test_api::
                                s_last_group_matmul_direct_execution_path.load(
                                        std::memory_order_relaxed);
        fused_mode = m != nullptr ? m : "";
        if (ntile_algo_pin >= 0) {
            namespace prepack = zendnnl::lowoha::matmul::group_matmul_prepack;
            const auto stats = prepack::test_api::get_last_invocation_stats();
            ASSERT_TRUE(stats.valid)
                    << label
                    << ": prepack must run for the fused GGML N-tile call";
            if (ntile_algo_pin == 3) {
                // Pinned ALGO 3: the fused two-pass N-tiles each op's per-group weight.
                // The LAST prepack captured is Op2 (act=none).  Its resolved
                // inner kernel may need no AOCL or custom-kernel weight warm.
                EXPECT_EQ(stats.group_schedule, 3)
                        << label
                        << ": fused GGML two-pass did NOT route to ALGO 3 "
                           "(N-tile)";
            } else { // ntile_algo_pin == 0 (AUTO)
                // AUTO runs this INT8 MoE layer on ALGO 3 with the custom
                // kernel, which serves Q8_0 per-group weights, and cross-warm
                // (AUTO-only) readies every expert's AOCL full-weight
                // sym-quant layout for a later ALGO-1 prompt call.
                EXPECT_EQ(stats.group_schedule, 3)
                        << label << ": AUTO did not run the layer on ALGO 3";
                EXPECT_EQ(stats.ck.cache_hits + stats.ck.cache_misses, E)
                        << label
                        << ": the custom-kernel pack did not cover every "
                           "expert";
                EXPECT_EQ(stats.cross_warm_regime,
                        prepack::CrossWarmRegime::aocl_full_weight_sym_quant)
                        << label
                        << ": cross-warm did not ready the ALGO-1 prompt "
                           "layout";
                EXPECT_EQ(stats.aocl.total_attempted, E)
                        << label
                        << ": the AOCL sym-quant warm did not cover every "
                           "expert";
            }
        }
    }

    // The opt-in path MUST have engaged the DQ-INT8 vertical-fusion executor on
    // the GGML / per-group weights — a silent fall-back to the two-pass would
    // still produce a correct result (and pass the numeric check below) but
    // defeat the single-pass fusion this scenario is here to cover.
    if (use_vertical_fusion) {
        EXPECT_EQ(mtile_tag,
                zendnnl::lowoha::matmul::test_api::m_tile_path_tag ::
                        kVerticalFusionDQINT8)
                << label << ": per-group GGML vertical fusion did NOT engage — "
                << "capture tag = " << mtile_tag
                << " (expected kVerticalFusionDQINT8 = "
                << zendnnl::lowoha::matmul::test_api::m_tile_path_tag ::
                           kVerticalFusionDQINT8
                << ")";
    }

    // ── Sanity: outputs are non-trivial (catch an all-zero short-circuit) ──
    double ref_sum = 0.0, test_sum = 0.0;
    for (int e = 0; e < E; ++e) {
        if (Ms[e] == 0) continue;
        for (int i = 0; i < Ms[e] * H; ++i) {
            ref_sum += std::abs(static_cast<float>(d2_ref.bf16[e][i]));
            test_sum += std::abs(static_cast<float>(d2_test.bf16[e][i]));
        }
    }
    bool any_active = false;
    for (int r : rows)
        any_active = any_active || (r > 0);
    if (any_active) {
        ASSERT_GT(ref_sum, 1e-3)
                << label << ": reference produced all-zero output";
        ASSERT_GT(test_sum, 1e-3)
                << label << ": fused produced all-zero output";
    }

    // ── Fused output must match the 2-call reference on every routed expert ──
    // The INT8 custom kernel rounds a few Op1 elements one bf16 ULP away from
    // the AOCL reference; Op2's per-group dynamic requantization scales that
    // difference to the row, so a near-zero element of a large row cannot meet
    // a per-element tolerance.  AOCL N-tiles match the reference bit for bit.
    if (fused_mode.find("custom") != std::string::npos) {
        verify_per_expert_2d_row_scaled(d2_test, static_cast<size_t>(H), d2_ref,
                static_cast<size_t>(H), Ms, H, dt, kInt8FusedActRowFrac,
                label + " mode=" + fused_mode);
    } else {
        verify_per_expert_2d(d2_test, static_cast<size_t>(H), d2_ref,
                static_cast<size_t>(H), Ms, H, /*is_bf16=*/true,
                tol_fused(true), label);
    }

    // ── Warm-all: the fused call must have unpacked + cached EVERY expert's
    //    gate/up AND down weight (2 entries per expert), not just the routed
    //    ones — so a later iteration that routes to a now-cold expert is a
    //    cache hit instead of a first-fire unpack spike.  (Every expert here
    //    owns valid const weights; the 2-call reference above only warmed the
    //    active subset via the active-only non-fused path, so reaching 2*E
    //    proves the fused call warmed the inactive experts too.) ──
    // In N-tile mode the ALGO-1 reference ('r' layout) and the ALGO-3/AUTO test
    // ('n' layout) cache under DISTINCT keys, so the total is not 2*E; the
    // full-pool warm invariant is already covered by the two-pass /
    // vertical-fusion modes above.
    if (ntile_algo_pin < 0) {
        EXPECT_EQ(zendnnl::lowoha::matmul::ggml_weight_unpack_cache_size(),
                static_cast<size_t>(2 * E))
                << label << ": expected all " << E
                << " experts warmed (gate/up + down = " << (2 * E)
                << " cache entries)";
    }

    // ── GGML packed weights are read-only on both passes ──
    for (int e = 0; e < E; ++e) {
        EXPECT_EQ(std::memcmp(w1_before[e].data(),
                          w1_pk_t[e].get_raw_handle_unsafe(),
                          w1_before[e].size()),
                0)
                << label << ": gate/up packed bytes mutated (e=" << e << ")";
        EXPECT_EQ(std::memcmp(w2_before[e].data(),
                          w2_pk_t[e].get_raw_handle_unsafe(),
                          w2_before[e].size()),
                0)
                << label << ": down packed bytes mutated (e=" << e << ")";
    }
}

} // namespace

// Dense: every expert routed, silu gate.
TEST(FusedMoEGgml, DenseSiluBF16) {
    run_fused_ggml_scenario("dense/4 silu", std::vector<int>(4, 16),
            /*H=*/64, /*dim=*/64, /*act=*/1);
}

// Sparse routing: 8 experts, only 4 fire (interleaved) — the MoE decode case
// that exercises the M==0 skip for both the unpack and the GEMM.
TEST(FusedMoEGgml, SparseSiluBF16) {
    std::vector<int> rows(8, 0);
    for (int e : {1, 3, 4, 6})
        rows[e] = 16;
    run_fused_ggml_scenario("8/4 sparse silu", rows, 64, 64, 1);
}

// Sparse with expert 0 inactive (stresses prepack representative skip).
TEST(FusedMoEGgml, SparseLastActiveGeluBF16) {
    std::vector<int> rows(6, 0);
    for (int e = 3; e < 6; ++e)
        rows[e] = 16;
    run_fused_ggml_scenario("6/3 last gelu", rows, 64, 64, 2);
}

// SwiGLU-OAI gate, dense.
TEST(FusedMoEGgml, DenseSwigluBF16) {
    run_fused_ggml_scenario(
            "dense/4 swiglu", std::vector<int>(4, 16), 64, 64, 3);
}

// Ragged per-expert token counts (incl. a single inactive) + larger groups.
TEST(FusedMoEGgml, VariedTokensSiluBF16) {
    std::vector<int> rows = {16, 0, 32, 16, 0, 24};
    run_fused_ggml_scenario("varied silu", rows, /*H=*/128, /*dim=*/64, 1);
}

// Single routed expert in the middle of an otherwise-cold layer.
TEST(FusedMoEGgml, SingleActiveSiluBF16) {
    std::vector<int> rows(8, 0);
    rows[5] = 16;
    run_fused_ggml_scenario("8/1 single silu", rows, 64, 64, 1);
}

// ── Vertical-fusion (ALGO 2, M-tile single-pass) coverage ──────────────────
// Same scenarios as above, but the fused call is forced through the
// per-group / GGML-reordered vertical-fusion pipeline instead of the ALGO-1
// two-pass.  Each asserts (a) the capture tag is `kVerticalFusionDQINT8` (the
// executor engaged) AND (b) the result matches the ALGO-1 two-pass reference.

// Dense: every expert routed, silu gate — the prompt-class M-tile case.
TEST(FusedMoEGgml, VerticalFusionDenseSiluBF16) {
    run_fused_ggml_scenario("VF dense/4 silu", std::vector<int>(4, 128),
            /*H=*/64, /*dim=*/64, /*act=*/1,
            /*use_vertical_fusion=*/true);
}

// Sparse routing: 8 experts, only 4 fire — vertical fusion must engage on the
// active subset while the warm-all still caches every expert.  M=128 keeps
// total_need = 4·ceil(128/16) = 32 > 16 (clears the wide-N gate at 32 threads).
TEST(FusedMoEGgml, VerticalFusionSparseSiluBF16) {
    std::vector<int> rows(8, 0);
    for (int e : {1, 3, 4, 6})
        rows[e] = 128;
    run_fused_ggml_scenario("VF 8/4 sparse silu", rows, 64, 64, 1,
            /*use_vertical_fusion=*/true);
}

// Larger K (4 groups per row at group_size 32) + gelu gate.
TEST(FusedMoEGgml, VerticalFusionVariedGeluBF16) {
    std::vector<int> rows = {128, 0, 96, 128};
    run_fused_ggml_scenario("VF varied gelu", rows, /*H=*/128, /*dim=*/128,
            /*act=*/2, /*use_vertical_fusion=*/true);
}

// SwiGLU-OAI gate, dense — exercises the third fused-activation arm.
TEST(FusedMoEGgml, VerticalFusionDenseSwigluBF16) {
    run_fused_ggml_scenario("VF dense/4 swiglu", std::vector<int>(4, 128), 64,
            64, 3, /*use_vertical_fusion=*/true);
}

// ── N-tile (ALGO 3) coverage for the fused-MoE flow ────────────────────────
// GGML is per-group, so the fused call always lands on the two-pass legacy
// dispatch (vertical fusion is per-token only).  With the Op1/Op2 unpack now
// handing back RAW s8 ('n') under ALGO 3 / AUTO, each op's per-group weight is
// N-tiled by `execute_tile` — exactly like a caller-provided per-group s8 weight.
// N is sized to the live thread team (`N >= stable * nr_align`) so both Op1
// (N=2*dim) and Op2 (N=H) clear the narrow-N escape and actually split;
// stable < 2 hosts can't demonstrate a split, so skip.  The fused result is
// validated against the ALGO-1 two-pass reference inside the scenario.
TEST(FusedMoEGgml, NtileDenseSiluBF16) {
    SKIP_GRP_MATMUL_TESTS_WITHOUT_AOCL_DLP();
    const int stable = zendnnl::lowoha::matmul::aocl_stable_n_thr(
            zendnnl::lowoha::thread_guard::max_threads(), /*N=*/0);
    if (stable < 2) {
        GTEST_SKIP() << "fused GGML N-tile needs stable >= 2 (stable=" << stable
                     << "); too few threads to split a single op's N.";
    }
    const int H = stable * 64; // Op2 N = H, and Op1 K = H (both wide)
    const int dim = stable * 32; // Op1 N = 2*dim = stable*64; Op2 K_down = dim
    run_fused_ggml_scenario("N-tile dense/4 silu", std::vector<int>(4, 16), H,
            dim,
            /*act=*/1, /*use_vertical_fusion=*/false,
            /*ntile_algo_pin=*/3);
}

// AUTO (env_algo=0) fused-MoE GGML: AOT prepack + cross-warm.  The per-group
// INT8 layer runs on ALGO 3 with the custom kernel, which serves the Q8_0
// per-group weights, and cross-warm (AUTO-only) readies the AOCL full-weight
// sym-quant layout for a later ALGO-1 prompt call.  This proves the prepack +
// cross-warm wiring on the fused GGML path; the N-tile executor itself is
// covered by `NtileDenseSiluBF16` above.
TEST(FusedMoEGgml, AutoCrossWarmDenseSiluBF16) {
    SKIP_GRP_MATMUL_TESTS_WITHOUT_AOCL_DLP();
    const int stable = zendnnl::lowoha::matmul::aocl_stable_n_thr(
            zendnnl::lowoha::thread_guard::max_threads(), /*N=*/0);
    if (stable < 2) {
        GTEST_SKIP() << "fused GGML AUTO cross-warm needs stable >= 2 (stable="
                     << stable << ").";
    }
    const int H = stable * 64;
    const int dim = stable * 32;
    run_fused_ggml_scenario("AUTO cross-warm dense/4 silu",
            std::vector<int>(4, 16), H, dim, /*act=*/1,
            /*use_vertical_fusion=*/false, /*ntile_algo_pin=*/0);
}

// Fused gate/up → SiLU → down, both projections Q4_K, with a different
// minimum on every group and output column.  The two-call reference applies
// S*q-M on each projection by itself; a dropped down offset or a gate/up
// offset left in the wrong half will not match.
TEST(FusedMoEGgml, Q4KSiluOffsetMatchesTwoCall) {
    SKIP_GRP_MATMUL_TESTS_WITHOUT_AOCL_DLP();
    if (!zendnnl::common::zendnnl_platform_info().get_avx512_vnni_status()) {
        GTEST_SKIP() << "Q4_K matmul requires AVX-512 VNNI";
    }
    constexpr int H = 256;
    constexpr int dim = 256;
    constexpr int E = 1;
    constexpr int M = 2;
    constexpr int N_gate = 2 * dim;
    struct block_q4_K {
        uint16_t d;
        uint16_t dmin;
        uint8_t scales[12];
        uint8_t qs[128];
    };
    auto fill = [](std::vector<uint8_t> &dst, int N, int K, int salt) {
        const int nblocks = K / 256;
        dst.assign(sizeof(block_q4_K) * static_cast<size_t>(N) * nblocks, 0);
        auto *blocks = reinterpret_cast<block_q4_K *>(dst.data());
        for (int row = 0; row < N; ++row) {
            for (int b = 0; b < nblocks; ++b) {
                block_q4_K &blk
                        = blocks[static_cast<size_t>(row) * nblocks + b];
                blk.d = 0x3C00; // fp16 1
                blk.dmin = static_cast<uint16_t>(0x3800 + ((row + salt) & 7));
                for (int sb = 0; sb < 8; ++sb) {
                    const int sc = 1 + ((row + sb + salt) % 15);
                    const int mn = 1 + ((row * 3 + sb + salt * 5 + b) % 15);
                    if (sb < 4) {
                        blk.scales[sb] = static_cast<uint8_t>(sc);
                        blk.scales[sb + 4] = static_cast<uint8_t>(mn);
                    } else {
                        blk.scales[sb + 4] = static_cast<uint8_t>(
                                (sc & 0x0F) | ((mn & 0x0F) << 4));
                    }
                }
                for (int c = 0; c < 4; ++c) {
                    for (int l = 0; l < 32; ++l) {
                        const int k0 = b * 256 + 64 * c + l;
                        const int k1 = k0 + 32;
                        const int lo = (row + k0 * 3 + salt) & 15;
                        const int hi = (row + k1 * 3 + salt) & 15;
                        blk.qs[32 * c + l]
                                = static_cast<uint8_t>(lo | (hi << 4));
                    }
                }
            }
        }
    };

    reset_grp_matmul_caches();
    std::vector<uint8_t> w1, w2;
    fill(w1, N_gate, H, 1);
    fill(w2, H, dim, 9);

    tensor_factory_t factory;
    tensor_t src_t = factory.uniform_dist_tensor(
            {static_cast<uint64_t>(M), static_cast<uint64_t>(H)},
            data_type_t::bf16, 1.5);
    const void *src = src_t.get_raw_handle_unsafe();
    const void *w1p = w1.data();
    const void *w2p = w2.data();

    auto make_p = [](int rows, int K) {
        matmul_params p;
        p.dtypes.src = data_type_t::bf16;
        p.dtypes.wei = data_type_t::s4;
        p.dtypes.dst = data_type_t::bf16;
        p.dtypes.compute = data_type_t::s8;
        p.dynamic_quant = true;
        p.packing.pack_format_b = 1;
        p.packing.ggml_type = 1;
        p.quant_params.src_scale.dt = data_type_t::bf16;
        p.quant_params.src_scale.dims = {rows, K / 32};
        return p;
    };

    const std::vector<int> Ms = {M};
    std::vector<char> layout(E, 'r');
    std::vector<bool> transA(E, false), transB(E, true), is_wc(E, true);
    std::vector<float> alpha(E, 1.f), beta(E, 0.f);
    std::vector<const void *> no_bias(E, nullptr);
    std::vector<const void *> srcs = {src};
    std::vector<const void *> w1ps = {w1p};
    std::vector<const void *> w2ps = {w2p};
    grp_matmul_gated_act_params act_params {};
    act_params.act = grp_matmul_gated_act_t::silu_and_mul;

    TypedBuffers d1_ref, d2_ref, d1_test, d2_test;
    d1_ref.alloc(E, static_cast<size_t>(M) * N_gate, /*is_bf16=*/true);
    d2_ref.alloc(E, static_cast<size_t>(M) * H, true);
    d1_test.alloc(E, static_cast<size_t>(M) * N_gate, true);
    d2_test.alloc(E, static_cast<size_t>(M) * H, true);

    {
        AlgoEnvGuard algo(1);
        std::vector<matmul_params> p1 = {make_p(M, H)};
        std::vector<int> Ns = {N_gate}, Ks = {H}, lda = {H}, ldb = {H},
                         ldc = {N_gate};
        auto d1_p = d1_ref.ptrs(true);
        ASSERT_EQ(group_matmul_direct(layout, transA, transB, Ms, Ns, Ks, alpha,
                          srcs, lda, w1ps, ldb, no_bias, beta, d1_p, ldc, is_wc,
                          p1, nullptr, &act_params),
                status_t::success);
        std::vector<matmul_params> p2 = {make_p(M, dim)};
        std::vector<int> Ns2 = {H}, Ks2 = {dim}, lda2 = {N_gate}, ldb2 = {dim},
                         ldc2 = {H};
        std::vector<const void *> src2 = {d1_ref.cptrs(true)[0]};
        auto d2_p = d2_ref.ptrs(true);
        ASSERT_EQ(group_matmul_direct(layout, transA, transB, Ms, Ns2, Ks2,
                          alpha, src2, lda2, w2ps, ldb2, no_bias, beta, d2_p,
                          ldc2, is_wc, p2),
                status_t::success);
    }
    {
        AlgoEnvGuard algo(1);
        std::vector<matmul_params> p1 = {make_p(M, H)};
        std::vector<int> Ns = {N_gate}, Ks = {H}, lda = {H}, ldb = {H},
                         ldc = {N_gate};
        auto fused = make_fused_moe_op2(E, H, w2ps, no_bias);
        fused.dst_down = d2_test.ptrs(true);
        fused.ldc_down = {H};
        fused.ldb_down = {dim};
        auto d1_p = d1_test.ptrs(true);
        ASSERT_EQ(group_matmul_direct(layout, transA, transB, Ms, Ns, Ks, alpha,
                          srcs, lda, w1ps, ldb, no_bias, beta, d1_p, ldc, is_wc,
                          p1, nullptr, &act_params, &fused),
                status_t::success);
    }
    double ref_sum = 0.0;
    for (int i = 0; i < M * H; ++i)
        ref_sum += std::abs(static_cast<float>(d2_ref.bf16[0][i]));
    ASSERT_GT(ref_sum, 1e-3);
    verify_per_expert_2d(d2_test, static_cast<size_t>(H), d2_ref,
            static_cast<size_t>(H), Ms, H, /*is_bf16=*/true, tol_fused(true),
            "q4k fused silu");
}
