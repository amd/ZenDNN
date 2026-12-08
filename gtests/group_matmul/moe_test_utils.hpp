/********************************************************************************
# * Copyright (c) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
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

/// @file moe_test_utils.hpp
/// @brief Shared test helpers for MoE / fused-MoE / group_matmul gtest
///        suites.  Was section [1] of test_group_matmul.cpp; lifted to
///        a sibling header so the .cpp stays focused on the test
///        bodies and so future test files (e.g. a dedicated prepack
///        gtest file) can reuse the same harness.
///
/// Contents:
///   * `make_value`, `fill_pattern`, `fill_src`, `fill_wei1`,
///     `fill_wei2` — deterministic test-data generators.
///   * `TypedBuffers` — bf16 + f32 storage with opaque pointer views.
///   * `make_uniform_params`, `make_mixed_params` — `matmul_params`
///     vector builders.
///   * `GemmVecs::uniform` — uniform per-call GEMM wrapper vectors.
///   * Reference activation math in the library's forms (`ref_silu_mul`,
///     `ref_gelu_mul`, `ref_swiglu_oai`, `ref_gated_act_scalar`,
///     `ref_gated_act_avx512`, `ref_gated_act`, `apply_ref_gated_act`,
///     `apply_ref_gated_act_tensor`, `pick_random_gated_act`,
///     `compare_activated_2D`).
///   * Tolerance presets (`Tol`, `tol_fused`, `tol_act`, `tol_moe`).
///   * Env-var RAII guards (`AlgoEnvGuard`, `EnvVarGuard`).
///   * Fused-MoE reference + verification helpers
///     (`make_fused_moe_op2`, `fill_moe_tensors`,
///     `run_legacy_2call_ref`, `verify_per_expert_2d`).

#ifndef ZENDNNL_GTESTS_MOE_TEST_UTILS_HPP
#define ZENDNNL_GTESTS_MOE_TEST_UTILS_HPP

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <type_traits>

#include <immintrin.h>

#include "common/bfloat16.hpp"
#include "common/float16.hpp"
#include "common/platform_info.hpp"
#include "gtest_utils.hpp"
#include "lowoha_operators/matmul/group_matmul/common/group_matmul_act_avx512.hpp"
#include "lowoha_operators/matmul/group_matmul/common/group_matmul_parallel_common.hpp"
#include "lowoha_operators/matmul/group_matmul/common/grp_matmul_env.hpp"
#include "lowoha_operators/matmul/group_matmul/executors/m_tile/group_matmul_m_tile.hpp"
#include "lowoha_operators/matmul/group_matmul/executors/n_tile/group_matmul_n_tile.hpp"
#include "lowoha_operators/matmul/group_matmul/executors/n_tile/prompt_tile/prompt_tile_tunables.hpp"
#include "lowoha_operators/matmul/group_matmul/group_matmul_direct.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/expert_parallel/group_matmul_expert_parallel_policy.hpp"
#include "lowoha_operators/matmul/group_matmul/prepack/prepack.hpp"
#include "lowoha_operators/matmul/group_matmul/single_expert/single_expert_policy.hpp"
#include "lowoha_operators/matmul/lowoha_matmul.hpp"

namespace moe_test_utils {

using bfloat16_t = zendnnl::common::bfloat16_t;
using float16_t = zendnnl::common::float16_t;
using data_type_t = zendnnl::common::data_type_t;

// ───────────────────────────────────────────────────────────────────
// F16 / BF16 / F32 dispatch
//
// The legacy harness used a `bool is_bf16` axis with the implicit
// "false ⇒ f32" mapping; F16 support adds a third floating-point
// storage type, so the dispatch axis is now `data_type_t` (restricted
// to {f32, bf16, f16}).  Legacy `bool is_bf16` overloads forward to
// the data_type_t variant so the BF16/F32 test bodies don't need to
// change at the call site.  New tests should pass `data_type_t`
// directly.
// ───────────────────────────────────────────────────────────────────

inline data_type_t bool_to_fp_dt(bool is_bf16) {
    return is_bf16 ? data_type_t::bf16 : data_type_t::f32;
}

using zendnnl::error_handling::status_t;
using zendnnl::lowoha::matmul::group_matmul_direct;
using zendnnl::lowoha::matmul::grp_matmul_fused_moe_params;
using zendnnl::lowoha::matmul::grp_matmul_gated_act_params;
using zendnnl::lowoha::matmul::grp_matmul_gated_act_t;
using zendnnl::lowoha::matmul::matmul_params;

// ───────────────────────────────────────────────────────────────────
// [1.a] Test data initialization
//
// Deterministic pattern: a[i] = scale * (int((i + e*seed_step) % mod) - shift).
// Multiply in size_t so e * seed_step cannot overflow int before the product
// is widened by the addition to i. Narrow the modulo result back to int
// before subtracting shift; a size_t subtraction wraps (~1.7e+35).
// ───────────────────────────────────────────────────────────────────

inline float make_value(
        size_t i, int e, int seed_step, int mod, int shift, float scale) {
    const size_t term = static_cast<size_t>(e) * static_cast<size_t>(seed_step);
    const int reduced
            = static_cast<int>((i + term) % static_cast<size_t>(mod)) - shift;
    return scale * static_cast<float>(reduced);
}

template <typename T>
inline void fill_pattern(std::vector<T> &vec, int e, int seed_step, int mod,
        int shift, float scale) {
    for (size_t i = 0; i < vec.size(); ++i) {
        const float v = make_value(i, e, seed_step, mod, shift, scale);
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            vec[i] = bfloat16_t(v);
        } else if constexpr (std::is_same_v<T, float16_t>) {
            vec[i] = float16_t(v);
        } else {
            vec[i] = static_cast<T>(v);
        }
    }
}

// Standard fill presets used across tests (picked so activation doesn't overflow).
inline void fill_src(std::vector<float> &v, int e, float s = 0.02f) {
    fill_pattern(v, e, 7, 11, 5, s);
}
inline void fill_src(std::vector<bfloat16_t> &v, int e, float s = 0.02f) {
    fill_pattern(v, e, 7, 11, 5, s);
}
inline void fill_src(std::vector<float16_t> &v, int e, float s = 0.02f) {
    fill_pattern(v, e, 7, 11, 5, s);
}
inline void fill_wei1(std::vector<float> &v, int e, float s = 0.005f) {
    fill_pattern(v, e, 3, 7, 3, s);
}
inline void fill_wei1(std::vector<bfloat16_t> &v, int e, float s = 0.005f) {
    fill_pattern(v, e, 3, 7, 3, s);
}
inline void fill_wei1(std::vector<float16_t> &v, int e, float s = 0.005f) {
    fill_pattern(v, e, 3, 7, 3, s);
}
inline void fill_wei2(std::vector<float> &v, int e, float s = 0.008f) {
    fill_pattern(v, e, 5, 9, 4, s);
}
inline void fill_wei2(std::vector<bfloat16_t> &v, int e, float s = 0.008f) {
    fill_pattern(v, e, 5, 9, 4, s);
}
inline void fill_wei2(std::vector<float16_t> &v, int e, float s = 0.008f) {
    fill_pattern(v, e, 5, 9, 4, s);
}

// ───────────────────────────────────────────────────────────────────
// [1.b] TypedBuffers: holds f32 / bf16 / f16 storage, exposes opaque pointers.
//
// Avoids the if/else maze around every buffer access.  Only the storage
// matching the requested data_type_t is resized; `is_mixed = true`
// additionally resizes the f32 side (used by TestFusedMoEAlgos for
// low-precision src ↔ f32-dst mixed precision).
// ───────────────────────────────────────────────────────────────────

struct TypedBuffers {
    std::vector<std::vector<float>> f32;
    std::vector<std::vector<bfloat16_t>> bf16;
    std::vector<std::vector<float16_t>> f16;
    bool store_f32 = false;
    bool store_bf16 = false;
    bool store_f16 = false;

    // ───── data_type_t-aware overloads (preferred) ─────
    void alloc(
            int num_ops, size_t elems, data_type_t fp, bool is_mixed = false) {
        // Mixed precision: low-precision inputs (bf16/f16), f32 outputs.
        // Caller selects which half to use for a given role by calling
        // cptrs/ptrs with the same dtype (or data_type_t::f32 for the
        // mixed-output side).  `fp` is restricted to {f32, bf16, f16}.
        //
        // Pairing rule when is_mixed = true:
        //   fp == bf16 -> bf16 (primary) + f32 (secondary)
        //   fp == f16  -> f16  (primary) + f32 (secondary)
        //   fp == f32  -> f32  (primary) + bf16 (secondary), matching the
        //                legacy `bool is_bf16` overload's contract where
        //                bf16 was the only low-precision pair for f32.
        store_bf16 = (fp == data_type_t::bf16)
                || (is_mixed && fp == data_type_t::f32);
        store_f16 = (fp == data_type_t::f16);
        store_f32 = (fp == data_type_t::f32) || is_mixed;
        if (store_f32) {
            f32.resize(num_ops);
            for (auto &v : f32) {
                v.assign(elems, 0.0f);
            }
        }
        if (store_bf16) {
            bf16.resize(num_ops);
            for (auto &v : bf16) {
                v.assign(elems, bfloat16_t(0.0f));
            }
        }
        if (store_f16) {
            f16.resize(num_ops);
            for (auto &v : f16) {
                v.assign(elems, float16_t(0.0f));
            }
        }
    }

    // Legacy bool is_bf16 overload (forwards to data_type_t variant).
    void alloc(int num_ops, size_t elems, bool is_bf16, bool is_mixed = false) {
        alloc(num_ops, elems, bool_to_fp_dt(is_bf16), is_mixed);
    }

    // Opaque pointer view selector.
    std::vector<const void *> cptrs(data_type_t fp) const {
        if (fp == data_type_t::bf16) {
            std::vector<const void *> out(bf16.size());
            for (size_t e = 0; e < bf16.size(); ++e) {
                out[e] = bf16[e].data();
            }
            return out;
        }
        if (fp == data_type_t::f16) {
            std::vector<const void *> out(f16.size());
            for (size_t e = 0; e < f16.size(); ++e) {
                out[e] = f16[e].data();
            }
            return out;
        }
        std::vector<const void *> out(f32.size());
        for (size_t e = 0; e < f32.size(); ++e) {
            out[e] = f32[e].data();
        }
        return out;
    }
    std::vector<void *> ptrs(data_type_t fp) {
        if (fp == data_type_t::bf16) {
            std::vector<void *> out(bf16.size());
            for (size_t e = 0; e < bf16.size(); ++e) {
                out[e] = bf16[e].data();
            }
            return out;
        }
        if (fp == data_type_t::f16) {
            std::vector<void *> out(f16.size());
            for (size_t e = 0; e < f16.size(); ++e) {
                out[e] = f16[e].data();
            }
            return out;
        }
        std::vector<void *> out(f32.size());
        for (size_t e = 0; e < f32.size(); ++e) {
            out[e] = f32[e].data();
        }
        return out;
    }
    // Legacy bool overloads: `pick_bf16 = true` picks bf16 storage.
    std::vector<const void *> cptrs(bool pick_bf16) const {
        return cptrs(bool_to_fp_dt(pick_bf16));
    }
    std::vector<void *> ptrs(bool pick_bf16) {
        return ptrs(bool_to_fp_dt(pick_bf16));
    }

    float at(int e, size_t i, data_type_t fp) const {
        if (fp == data_type_t::bf16) { return static_cast<float>(bf16[e][i]); }
        if (fp == data_type_t::f16) { return static_cast<float>(f16[e][i]); }
        return f32[e][i];
    }
    float at(int e, size_t i, bool is_bf16) const {
        return at(e, i, bool_to_fp_dt(is_bf16));
    }
};

// ───────────────────────────────────────────────────────────────────
// [1.c] matmul_params & GEMM wrapper vector builders
// ───────────────────────────────────────────────────────────────────

inline std::vector<matmul_params> make_uniform_params(
        int num_ops, data_type_t dt, data_type_t bias_dt = data_type_t::none) {
    std::vector<matmul_params> params(num_ops);
    for (auto &p : params) {
        p.dtypes.src = dt;
        p.dtypes.wei = dt;
        p.dtypes.dst = dt;
        p.dtypes.bias = bias_dt;
    }
    return params;
}

inline std::vector<matmul_params> make_mixed_params(int num_ops,
        data_type_t src_dt, data_type_t wei_dt, data_type_t dst_dt,
        data_type_t bias_dt = data_type_t::none) {
    std::vector<matmul_params> params(num_ops);
    for (auto &p : params) {
        p.dtypes.src = src_dt;
        p.dtypes.wei = wei_dt;
        p.dtypes.dst = dst_dt;
        p.dtypes.bias = bias_dt;
    }
    return params;
}

// Packs the uniform GEMM wrapper vectors (layouts, transposes, alphas, etc.)
// that every test initializes identically.
struct GemmVecs {
    std::vector<char> layout;
    std::vector<bool> transA, transB, is_wc;
    std::vector<float> alpha, beta;
    std::vector<int> Ms, Ns, Ks, lda, ldb, ldc;

    // `wc` defaults to `true` (constant weights — the typical LLM-
    // inference assumption used by every cache-warm probe in
    // test_prepack.cpp).  Tests that want to exercise the no-cache /
    // CK-refusal path explicitly override via `gv.is_wc.assign(N,
    // false)` after construction (see e.g. test_prepack.cpp around
    // line 1417 + the inline GemmVecs builder around line 556 of
    // this file).  The flip is symmetric with the public API
    // contract: `is_weights_const = false` means "this caller wants
    // the no-cache path", and the new CK runtime gate
    // (`custom_kernel/dispatch.cpp::prepare_for_call`) refuses CK
    // for any active expert flagged that way; tests that probe the
    // CK pack cache need `wc = true` for the cache to be populated
    // at all.
    static GemmVecs uniform(int num_ops, int M, int N, int K, float a = 1.0f,
            float b = 0.0f, bool wc = true, bool tA = false, bool tB = false) {
        GemmVecs v;
        v.layout.assign(num_ops, 'r');
        v.transA.assign(num_ops, tA);
        v.transB.assign(num_ops, tB);
        v.is_wc.assign(num_ops, wc);
        v.alpha.assign(num_ops, a);
        v.beta.assign(num_ops, b);
        v.Ms.assign(num_ops, M);
        v.Ns.assign(num_ops, N);
        v.Ks.assign(num_ops, K);
        v.lda.assign(num_ops, tA ? M : K);
        v.ldb.assign(num_ops, tB ? K : N);
        v.ldc.assign(num_ops, N);
        return v;
    }
};

// ───────────────────────────────────────────────────────────────────
// [1.d] Reference math for gated activations and weighted reduce
// ───────────────────────────────────────────────────────────────────
//
// The references evaluate each activation in the form the library does:
// on an AVX-512 CPU the shared `group_matmul_act_avx512` forms the
// ZENDNNL_GRP_MATMUL_GELU_TANH / ZENDNNL_GRP_MATMUL_FAST_ACT knobs select,
// and the exact scalar forms below elsewhere and on the last `dim % 16`
// columns of a row, which the library's separate pass computes in scalar.
// A test that requantizes the activated values (DQ-INT8 and W4A8 down
// projections) then sees no rounding step the activation form alone
// moved.  The accuracy of the forms themselves is tested in
// `e2e/test_gated_act_forms.cpp`.

inline float ref_silu_mul(float g, float u) {
    return g * (1.0f / (1.0f + std::exp(-g))) * u;
}
// The GELU form the library computes: tanh under
// ZENDNNL_GRP_MATMUL_GELU_TANH or ZENDNNL_GRP_MATMUL_FAST_ACT, erf otherwise.
inline float ref_gelu_mul(float g, float u) {
    if (zendnnl::lowoha::matmul::get_grp_matmul_gelu_is_tanh()) {
        const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
        return 0.5f * g * (1.0f + std::tanh(inner)) * u;
    }
    return g * 0.5f * (1.0f + std::erf(g * 0.7071067811865476f)) * u;
}
inline float ref_swiglu_oai(float g, float u) {
    constexpr float alpha = 1.702f;
    g = std::max(-7.0f, std::min(g, 7.0f));
    u = std::max(-7.0f, std::min(u, 7.0f));
    const float sig = 1.0f / (1.0f + std::exp(-g * alpha));
    return (1.0f + u) * g * sig;
}

inline float ref_gated_act_scalar(
        grp_matmul_gated_act_t act, float g_or_even, float u_or_odd) {
    switch (act) {
        case grp_matmul_gated_act_t::silu_and_mul:
            return ref_silu_mul(g_or_even, u_or_odd);
        case grp_matmul_gated_act_t::gelu_and_mul:
            return ref_gelu_mul(g_or_even, u_or_odd);
        case grp_matmul_gated_act_t::swiglu_oai_mul:
            return ref_swiglu_oai(g_or_even, u_or_odd);
        default: return 0.0f;
    }
}

ZENDNNL_TARGET("avx512f,avx512bw,avx512vl,avx512dq,fma")
inline float ref_gated_act_avx512(
        grp_matmul_gated_act_t act, float g_or_even, float u_or_odd) {
    namespace fa = zendnnl::lowoha::matmul::group_matmul_act_avx512;
    const fa::act_mode_t m = fa::act_mode();
    const __m512 g = _mm512_set1_ps(g_or_even);
    const __m512 u = _mm512_set1_ps(u_or_odd);
    switch (act) {
        case grp_matmul_gated_act_t::silu_and_mul:
            return _mm512_cvtss_f32(
                    _mm512_mul_ps(fa::silu_act_avx512(g, m), u));
        case grp_matmul_gated_act_t::gelu_and_mul:
            return _mm512_cvtss_f32(
                    _mm512_mul_ps(fa::gelu_act_avx512(g, m), u));
        case grp_matmul_gated_act_t::swiglu_oai_mul:
            return _mm512_cvtss_f32(fa::swiglu_oai_act_avx512(g, u, m));
        default: return 0.0f;
    }
}

inline bool ref_act_avx512() {
    static const bool v
            = zendnnl::common::zendnnl_platform_info().get_avx512f_status();
    return v;
}

// Reference activation of one (gate, up) pair in a vector column.
inline float ref_gated_act(
        grp_matmul_gated_act_t act, float g_or_even, float u_or_odd) {
    return ref_act_avx512() ? ref_gated_act_avx512(act, g_or_even, u_or_odd)
                            : ref_gated_act_scalar(act, g_or_even, u_or_odd);
}

// Apply activation in-place on dst[:, 0:dim].  dst has M rows with stride ldc.
// Matches the kernel semantics in group_matmul_moe_act.cpp.
template <typename T>
inline void apply_ref_gated_act(
        T *dst, int M, int N, int ldc, grp_matmul_gated_act_t act) {
    if (act == grp_matmul_gated_act_t::none) { return; }
    const int dim = N / 2;
    const bool swiglu = (act == grp_matmul_gated_act_t::swiglu_oai_mul);
    for (int m = 0; m < M; ++m) {
        T *row = dst + m * ldc;
        // Read raw values first (since we write to row[n] below, which may be read).
        std::vector<float> g(dim), u(dim);
        for (int n = 0; n < dim; ++n) {
            if (swiglu) {
                g[n] = static_cast<float>(row[2 * n]);
                u[n] = static_cast<float>(row[2 * n + 1]);
            } else {
                g[n] = static_cast<float>(row[n]);
                u[n] = static_cast<float>(row[dim + n]);
            }
        }
        const int vector_cols = dim - dim % 16;
        for (int n = 0; n < dim; ++n) {
            const float v = n < vector_cols
                    ? ref_gated_act(act, g[n], u[n])
                    : ref_gated_act_scalar(act, g[n], u[n]);
            if constexpr (std::is_same_v<T, bfloat16_t>) {
                row[n] = bfloat16_t(v);
            } else {
                row[n] = static_cast<T>(v);
            }
        }
    }
}

template <typename T>
inline void apply_ref_gated_act(std::vector<T> &dst, int M, int N, int ldc,
        grp_matmul_gated_act_t act) {
    apply_ref_gated_act<T>(dst.data(), M, N, ldc, act);
}

// Tensor-aware reference activation: dispatches on dtype and operates on the
// underlying contiguous buffer.  The reference activation only writes columns
// [0, N/2); columns [N/2, N) keep the raw GEMM output, matching the kernel
// contract that those positions are "don't care".
inline void apply_ref_gated_act_tensor(
        tensor_t &t, int M, int N, int ldc, grp_matmul_gated_act_t act) {
    if (act == grp_matmul_gated_act_t::none) { return; }
    const data_type_t dtype = t.get_data_type();
    if (dtype == data_type_t::f32) {
        apply_ref_gated_act<float>(
                static_cast<float *>(t.get_raw_handle_unsafe()), M, N, ldc,
                act);
    } else if (dtype == data_type_t::bf16) {
        apply_ref_gated_act<bfloat16_t>(
                static_cast<bfloat16_t *>(t.get_raw_handle_unsafe()), M, N, ldc,
                act);
    } else if (dtype == data_type_t::f16) {
        apply_ref_gated_act<float16_t>(
                static_cast<float16_t *>(t.get_raw_handle_unsafe()), M, N, ldc,
                act);
    }
    // Other dtypes intentionally unsupported — gated_act validation in
    // group_matmul_direct accepts only f32, bf16, and f16 dst.
}

// Pick a random gated activation type compatible with the given output width.
// Returns `none` when N is odd (gated activations require even N), otherwise
// uniformly samples from {none, silu_and_mul, gelu_and_mul, swiglu_oai_mul}.
// Uses the supplied RNG so the choice is reproducible per test parameter set.
inline grp_matmul_gated_act_t pick_random_gated_act(
        uint64_t n, std::mt19937 &rng) {
    if (n % 2 != 0 || n < 2) { return grp_matmul_gated_act_t::none; }
    return static_cast<grp_matmul_gated_act_t>(rng() % 4);
}

// Activation-aware comparison for the [0, N/2) columns of an activated
// kernel output against the post-`apply_ref_gated_act_tensor` reference.
// The gated activation `silu(g) * u` (or analogues) amplifies the per-row
// GEMM noise multiplicatively: an input pair (g, u) carrying error ~ε
// each produces output error roughly (|g| + |u|) · ε.  Both |g| and
// |u| can be O(alpha · k) — especially with quantization, where
// dequantized weights have a non-zero mean so the GEMM accumulator
// scales linearly in k rather than √k.  Combined with the alpha · k · ε
// per-element matmul noise, that yields an activated error budget on
// the order of alpha² · k² · ε for some configurations.  We use a
// generous mixed bound: 4 · alpha² · k · ε absolute (matches the
// loose-but-stable tolerance the gated MoE reference comparisons in
// this file already use) plus 30% relative.  These aren't tight bounds;
// they're "test does not regress on reasonable shapes" bounds.
// Three-regime tolerance envelope for the activated [0, N/2) comparison.
// Activation amplifies per-element kernel↔reference noise multiplicatively
// (silu(g) · u → output error ~2 · max(|g|, |u|) · ε where ε is the per-
// element GEMM noise).  A flat rel%+abs bound undershoots near-zero
// reference values (where the kernel sees milli-scale drift even when
// the reference rounds to exactly 0), so we max three regimes:
//
//   floor_abs   max(16·α²·k·ε, 0.5).  Hard 0.5 floor handles INT8 quant
//               outliers — `epsilon = ε_f32 ≈ 1e-7` would otherwise give
//               a sub-millis floor that doesn't bound INT8 noise near 0.
//   sqrt_term   16·α·k·ε · √|ref| — dominates the moderate-|ref| regime
//               where |g|, |u| ≈ √|ref|.
//   rel_term    30% · |ref| — takes over for very large |ref|.
//   gate_term   ill-conditioned gated-activation regime (see below).
//   up_term     large-|u|, near-zero gate amplification (see below).
//
// The bound is a "no order-of-magnitude regression" envelope, not a
// BF16-precise tracking bound.  When `ok` flips false the per-element
// fprintf prints the full breakdown (regime contributions) so the
// dominating term is obvious in the test log; only the FIRST miss is
// printed (subsequent ones short-circuit via `i < m && ok`).
//
// ── gate_term: ill-conditioned silu/gelu amplification ──
// For the concatenated silu/gelu layout the activated result is
// `r = act(g) · u`, where `g` (gate) and `u` (up) are two independent
// GEMM accumulations over the same K.  The reference leaves the raw `u`
// in the still-unactivated up-half of `out_ref` (columns [cmp_n, 2·cmp_n)),
// so the gate magnitude is recoverable as `|g| ≈ |act(g)| = |r| / |u|`.
// When `|u|` collapses toward the GEMM noise floor via catastrophic
// cancellation while `|g|` stays large, the per-element rounding of the
// up projection `δu ≈ ε · (accumulation scale) ≈ ε · |g|` is multiplied
// by the large `|act(g)| ≈ |g|`, giving an absolute error `≈ ε · |g|²`
// that the flat / √|r| / rel terms above never bound (they only see the
// moderate product `|r| = |g·u|`).  Add a `C · ε · |g|²` regime for it.
//
// ── up_term: large-|u|, near-zero gate ──
// The opposite cancellation also shows up on INT8 per-group GEMMs.  The
// gate can round to ~0 while the up projection stays O(10³).  Then
// `r = act(g)·u` is only a few units, so the 30% relative budget is
// sub-unit, but a δg of a few ULPs of that large accumulator is
// multiplied by `|u|` (`|act'(g)|` is O(1) near 0).  Budget δg with the
// same `16·α²·k·ε` GEMM envelope as `floor_abs` — not the hard 0.5
// output floor, which would accept an O(|u|) error — and scale it by
// `|u|`.
//
// Like every other regime this only widens `allowed` via `max`, so it can
// never tighten (and therefore never regress) any existing comparison.
inline void compare_activated_2D(const tensor_t &out, const tensor_t &out_ref,
        uint64_t m, uint64_t cmp_n, uint64_t k, float alpha, float epsilon,
        bool &ok) {
    if (!ok) { return; }
    const float kf = static_cast<float>(k);
    const float a_abs = std::fabs(alpha);
    const float floor_abs_formula = 16.0f * a_abs * a_abs * kf * epsilon;
    const float floor_abs = std::max(floor_abs_formula, 0.5f);
    const float sqrt_factor = 16.0f * a_abs * kf * epsilon;
    const float rel_bound = 0.30f;
    // Gate-amplification regime constant.  The modelled error is exactly
    // ε·|g|²; the 16× margin absorbs multi-ulp up-projection rounding and
    // cross-seed variation.
    const float gate_factor = 16.0f * a_abs * a_abs * epsilon;
    const float u_floor = 1e-6f; // guards |g| ≈ |r|/|u| against u → 0.
    for (uint64_t i = 0; i < m && ok; ++i) {
        for (uint64_t j = 0; j < cmp_n && ok; ++j) {
            const float a = const_cast<tensor_t &>(out).at({i, j});
            const float r = const_cast<tensor_t &>(out_ref).at({i, j});
            const float r_abs = std::fabs(r);
            const float sqrt_term = sqrt_factor * std::sqrt(r_abs);
            const float rel_term = rel_bound * r_abs;
            const float u_abs = std::fabs(
                    const_cast<tensor_t &>(out_ref).at({i, cmp_n + j}));
            const float gate_est = r_abs / std::max(u_abs, u_floor);
            const float gate_term = gate_factor * gate_est * gate_est;
            // δg ≤ 16·α²·k·ε, then |u|·|act'(g)| with |act'| = O(1).
            const float up_term = floor_abs_formula * u_abs;
            float allowed = floor_abs;
            if (sqrt_term > allowed) { allowed = sqrt_term; }
            if (rel_term > allowed) { allowed = rel_term; }
            if (gate_term > allowed) { allowed = gate_term; }
            if (up_term > allowed) { allowed = up_term; }
            const float abs_err = std::fabs(a - r);
            // A skipped store leaves the prefilled NaN. `NaN > allowed`
            // is false, so reject NaN directly. Finite values and
            // infinities keep the tolerance check: matching infinities
            // produce a NaN difference, which does not satisfy `>`.
            if (std::isnan(a) || std::isnan(r) || abs_err > allowed) {
                ok = false;
            }
        }
    }
}

// ───────────────────────────────────────────────────────────────────
// [1.e] Tolerance presets (bf16 / f32 / mixed)
// ───────────────────────────────────────────────────────────────────

struct Tol {
    float rel, abs;
};

// F16 tolerances are intentionally close to BF16. Depending on backend,
// F16 matmul may accumulate in native F16 or in F32 and then round to
// the destination type, so the overall error envelope is comparable to
// BF16 for these test shapes. Keeping F16 at the BF16 envelope avoids
// fragile per-dtype rebudgeting in every test body.
inline Tol tol_fused(data_type_t fp) {
    if (fp == data_type_t::bf16 || fp == data_type_t::f16) {
        return Tol {0.20f, 0.05f};
    }
    return Tol {5e-4f, 1e-4f};
}
inline Tol tol_act(data_type_t fp) {
    if (fp == data_type_t::bf16 || fp == data_type_t::f16) {
        return Tol {0.15f, 0.02f};
    }
    return Tol {2e-4f, 1e-5f};
}
inline Tol tol_moe(data_type_t fp) {
    if (fp == data_type_t::bf16 || fp == data_type_t::f16) {
        return Tol {0.15f, 0.02f};
    }
    return Tol {5e-4f, 1e-5f};
}
// Legacy bool overloads.
inline Tol tol_fused(bool is_bf16) {
    return tol_fused(bool_to_fp_dt(is_bf16));
}
inline Tol tol_act(bool is_bf16) {
    return tol_act(bool_to_fp_dt(is_bf16));
}
inline Tol tol_moe(bool is_bf16) {
    return tol_moe(bool_to_fp_dt(is_bf16));
}

// ───────────────────────────────────────────────────────────────────
// AOCL-DLP compile-time availability — use in gtests that exercise
// AOCL prepack / cross-warm / mixed in-place weight-cache paths.
// ───────────────────────────────────────────────────────────────────
#if ZENDNNL_DEPENDS_AOCLDLP
constexpr bool k_grp_matmul_aocl_dlp_compiled = true;
#else
constexpr bool k_grp_matmul_aocl_dlp_compiled = false;
#endif

// Call at the start of each TEST body that exercises AOCL-DLP prepack /
// cross-warm / mixed in-place weight-cache paths (GTEST_SKIP only returns
// from the function it is written in, so do not invoke from nested helpers).
#define SKIP_GRP_MATMUL_TESTS_WITHOUT_AOCL_DLP() \
    do { \
        if (!::moe_test_utils::k_grp_matmul_aocl_dlp_compiled) { \
            GTEST_SKIP() << "Group-matmul AOCL-DLP paths require AOCL-DLP " \
                            "(ZENDNNL_DEPENDS_AOCLDLP=ON)."; \
        } \
    } while (0)

// ───────────────────────────────────────────────────────────────────
// [1.f] ALGO env var RAII guard
// ───────────────────────────────────────────────────────────────────

// `get_grp_matmul_algo()` (in `group_matmul_parallel_common.hpp`)
// now caches its env value at first call AND consults the test_api
// override atomic `s_grp_matmul_algo_override` on every call (sentinel
// `-1` = no override).  We set both — `setenv` keeps subprocesses /
// any uncached readers honest, and the override atomic flips the
// effective algo for the cached production path without source-level
// changes at any of the dozens of `AlgoEnvGuard(N)` call sites.
struct AlgoEnvGuard {
    std::string prev_value;
    bool had_prev = false;
    int prev_override = -1;
    explicit AlgoEnvGuard(int algo) {
        if (const char *p = std::getenv("ZENDNNL_GRP_MATMUL_ALGO")) {
            prev_value = p;
            had_prev = true;
        }
        std::string s = std::to_string(algo);
        setenv("ZENDNNL_GRP_MATMUL_ALGO", s.c_str(), 1);
        prev_override
                = zendnnl::lowoha::matmul::test_api_algo_override().exchange(
                        algo, std::memory_order_relaxed);
    }
    ~AlgoEnvGuard() {
        zendnnl::lowoha::matmul::test_api_algo_override().store(
                prev_override, std::memory_order_relaxed);
        if (had_prev) {
            setenv("ZENDNNL_GRP_MATMUL_ALGO", prev_value.c_str(), 1);
        } else {
            unsetenv("ZENDNNL_GRP_MATMUL_ALGO");
        }
    }
};

// Pins whether `ZENDNNL_GRP_MATMUL_ALGO` reads as an explicit `0` (the
// single-expert prompt stays on AOCL-DLP) for the lifetime of a test.
struct AlgoLegacyOverride {
    int prev;
    explicit AlgoLegacyOverride(bool on) {
        prev = zendnnl::lowoha::matmul::test_api_algo_legacy_override()
                       .exchange(on ? 1 : 0, std::memory_order_relaxed);
    }
    ~AlgoLegacyOverride() {
        zendnnl::lowoha::matmul::test_api_algo_legacy_override().store(
                prev, std::memory_order_relaxed);
    }
    AlgoLegacyOverride(const AlgoLegacyOverride &) = delete;
    AlgoLegacyOverride &operator=(const AlgoLegacyOverride &) = delete;
};

// Generic RAII setter for any single env var (saves & restores prior
// value).  Used to flip optional feature flags ON for tests that must
// exercise the gated code path (e.g. ZENDNNL_GRP_MATMUL_N_TILE_FUSED_ACT for
// the ALGO 3 fused-swiglu_oai epilogue).
struct EnvVarGuard {
    const char *name;
    std::string prev_value;
    bool had_prev = false;
    EnvVarGuard(const char *env_name, const char *new_value) : name(env_name) {
        if (const char *p = std::getenv(name)) {
            prev_value = p;
            had_prev = true;
        }
        setenv(name, new_value, 1);
    }
    ~EnvVarGuard() {
        if (had_prev) {
            setenv(name, prev_value.c_str(), 1);
        } else {
            unsetenv(name);
        }
    }
};

// ───────────────────────────────────────────────────────────────────
// [1.f.1] Test-only overrides for cached env getters
//
// A handful of `ZENDNNL_GRP_MATMUL_*` getters cache their value at
// first call (see the `test_api` block in
// `group_matmul_parallel_common.hpp`).  An `EnvVarGuard` cannot
// flip those once cached — the getter returns the snapshot from
// the first call regardless of subsequent `setenv`.  These RAII
// guards write the override atomic on construction and restore it
// on scope exit, including on test failure / fixture teardown.
//
// Use these in any test that MUST observe a specific value of the
// cached env (e.g. Phase B remainder tests, which must see
// CUSTOM_KERNEL=ON and N_ROUNDS=1 to actually exercise the path).
// ───────────────────────────────────────────────────────────────────

// Each override guard owns the restoration of a single global atomic
// on scope exit.  Copying would call the destructor twice (or worse,
// after the original has already restored its `prev` snapshot) and
// silently restore a stale value — delete copy + assign so the
// compiler catches accidental copies (e.g., returning a guard by
// value, structured-binding patterns).  Move is also deleted to keep
// the lifetime exactly scope-bound; no test needs to transfer
// ownership.

// Same reason as `CustomKernelOverride`: both getters latch in a
// `static const`, so `setenv` after the first read is a no-op and an
// EnvVarGuard on these knobs silently compares a configuration against
// itself.  These write the override atom instead.
struct FusedMoeTightOverride {
    int prev;
    explicit FusedMoeTightOverride(bool value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_fused_moe_tight_override.exchange(
                               value ? 1 : 0, std::memory_order_relaxed);
    }
    ~FusedMoeTightOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_fused_moe_tight_override.store(
                        prev, std::memory_order_relaxed);
    }
    FusedMoeTightOverride(const FusedMoeTightOverride &) = delete;
    FusedMoeTightOverride &operator=(const FusedMoeTightOverride &) = delete;
};

struct NTileFusedActOverride {
    int prev;
    explicit NTileFusedActOverride(bool value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_n_tile_fused_act_override.exchange(
                               value ? 1 : 0, std::memory_order_relaxed);
    }
    ~NTileFusedActOverride() {
        zendnnl::lowoha::matmul::test_api ::s_grp_n_tile_fused_act_override
                .store(prev, std::memory_order_relaxed);
    }
    NTileFusedActOverride(const NTileFusedActOverride &) = delete;
    NTileFusedActOverride &operator=(const NTileFusedActOverride &) = delete;
};

struct CustomKernelOverride {
    int prev;
    explicit CustomKernelOverride(bool value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_custom_kernel_override.exchange(
                               value ? 1 : 0, std::memory_order_relaxed);
    }
    ~CustomKernelOverride() {
        zendnnl::lowoha::matmul::test_api ::s_grp_matmul_custom_kernel_override
                .store(prev, std::memory_order_relaxed);
    }
    CustomKernelOverride(const CustomKernelOverride &) = delete;
    CustomKernelOverride &operator=(const CustomKernelOverride &) = delete;
    CustomKernelOverride(CustomKernelOverride &&) = delete;
    CustomKernelOverride &operator=(CustomKernelOverride &&) = delete;
};

// RAII guard for `ZENDNNL_GRP_MATMUL_PROMPT_TILE` (on = the BF16 bit only).
struct PromptTileOverride {
    zendnnl::lowoha::matmul::prompt_tile::test_api::ScopedOverride guard;
    explicit PromptTileOverride(bool value)
        : guard(zendnnl::lowoha::matmul::prompt_tile::kEnable, value ? 1 : 0) {}
};

// RAII guard for the decode M-proportional A/B knob
// (`ZENDNNL_GRP_MATMUL_DECODE_PROPORTIONAL`).  `true` forces the
// proportional split ON, `false` forces uniform Phase B base+1.  The integer
// overload accepts the production sentinel `-1` (no override: the env, then
// the auto default, decides).
// Same save/restore-on-scope-exit contract as `CustomKernelOverride`.
struct DecodeProportionalOverride {
    int prev;
    explicit DecodeProportionalOverride(bool value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_decode_proportional_override.exchange(
                               value ? 1 : 0, std::memory_order_relaxed);
    }
    explicit DecodeProportionalOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_decode_proportional_override.exchange(
                               value, std::memory_order_relaxed);
    }
    ~DecodeProportionalOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_decode_proportional_override.store(
                        prev, std::memory_order_relaxed);
    }
    DecodeProportionalOverride(const DecodeProportionalOverride &) = delete;
    DecodeProportionalOverride &operator=(const DecodeProportionalOverride &)
            = delete;
    DecodeProportionalOverride(DecodeProportionalOverride &&) = delete;
    DecodeProportionalOverride &operator=(DecodeProportionalOverride &&)
            = delete;
};

// Sibling guard for the DQ-INT8 sub-knob — sets / restores
// `s_grp_matmul_custom_kernel_int8_override` over a single scope.
// Used by the int8 dispatch / pack / e2e gtests to flip the int8
// CK path on and off without disturbing the master CK switch.
struct CustomKernelInt8Override {
    int prev;
    explicit CustomKernelInt8Override(bool value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_custom_kernel_int8_override.exchange(
                               value ? 1 : 0, std::memory_order_relaxed);
    }
    ~CustomKernelInt8Override() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_custom_kernel_int8_override.store(
                        prev, std::memory_order_relaxed);
    }
    CustomKernelInt8Override(const CustomKernelInt8Override &) = delete;
    CustomKernelInt8Override &operator=(const CustomKernelInt8Override &)
            = delete;
    CustomKernelInt8Override(CustomKernelInt8Override &&) = delete;
    CustomKernelInt8Override &operator=(CustomKernelInt8Override &&) = delete;
};

// Sibling guard for the FP16 CK sub-knob — sets / restores
// `s_grp_matmul_custom_kernel_f16_override` over a single scope.
// Used by the FP16 dispatch / pack / e2e gtests to flip the native
// AVX-512-FP16 CK path on and off without disturbing the master CK
// switch or the bf16 / int8 sub-knobs.  Same save/restore-on-scope-
// exit contract as `CustomKernelOverride` / `CustomKernelInt8Override`.
struct CustomKernelF16Override {
    int prev;
    explicit CustomKernelF16Override(bool value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_custom_kernel_f16_override.exchange(
                               value ? 1 : 0, std::memory_order_relaxed);
    }
    ~CustomKernelF16Override() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_custom_kernel_f16_override.store(
                        prev, std::memory_order_relaxed);
    }
    CustomKernelF16Override(const CustomKernelF16Override &) = delete;
    CustomKernelF16Override &operator=(const CustomKernelF16Override &)
            = delete;
    CustomKernelF16Override(CustomKernelF16Override &&) = delete;
    CustomKernelF16Override &operator=(CustomKernelF16Override &&) = delete;
};

struct NRoundsModeOverride {
    int prev;
    explicit NRoundsModeOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::s_grp_n_rounds_mode_override
                       .exchange(value, std::memory_order_relaxed);
    }
    ~NRoundsModeOverride() {
        zendnnl::lowoha::matmul::test_api ::s_grp_n_rounds_mode_override.store(
                prev, std::memory_order_relaxed);
    }
    NRoundsModeOverride(const NRoundsModeOverride &) = delete;
    NRoundsModeOverride &operator=(const NRoundsModeOverride &) = delete;
    NRoundsModeOverride(NRoundsModeOverride &&) = delete;
    NRoundsModeOverride &operator=(NRoundsModeOverride &&) = delete;
};

// RAII guard for the ALGO 3 N-tile strategy knob (the test-only
// path over `ZENDNNL_GRP_MATMUL_N_TILE_STRATEGY`).  Use this — not
// an `EnvVarGuard` — when a test asserts behaviour that depends on
// `get_grp_n_tile_strategy()`'s decision, because the env getter
// caches its value via a `static const` lambda on first read and
// will ignore an env change made later in the same process.
//
// Accepted values: 0 (auto), 1 (decode-prefer), 2 (rounds-only).
// Other values are treated as 0 by the getter.
struct NTileStrategyOverride {
    int prev;
    explicit NTileStrategyOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_n_tile_strategy_override.exchange(
                               value, std::memory_order_relaxed);
    }
    ~NTileStrategyOverride() {
        zendnnl::lowoha::matmul::test_api ::s_grp_n_tile_strategy_override
                .store(prev, std::memory_order_relaxed);
    }
    NTileStrategyOverride(const NTileStrategyOverride &) = delete;
    NTileStrategyOverride &operator=(const NTileStrategyOverride &) = delete;
    NTileStrategyOverride(NTileStrategyOverride &&) = delete;
    NTileStrategyOverride &operator=(NTileStrategyOverride &&) = delete;
};

// RAII guard for the per-phase auto-select overrides (the test-only
// path over `ZENDNNL_GRP_MATMUL_AUTO_PROMPT_ALGO` /
// `ZENDNNL_GRP_MATMUL_AUTO_DECODE_ALGO`).  Same cache-bypass rationale
// as the other Override structs — the env getters cache via
// `static const` lambda, so flipping the env mid-process is invisible
// without this atomic.
//
// Accepted values:
//   * 0    — explicit legacy 3-rule cascade pin (equivalent to
//            setting the env to "0").  NOT equivalent to "unset env":
//            the env-unset / sentinel-`-1` path resolves to the
//            documented per-phase default (PROMPT=2, DECODE=3) via
//            the cached getter, NOT to 0.
//   * 1,2,3,5,6 — force the matching generic ALGO for that phase.
//   * 4    — request the N-tile flat-parallel MoE executor for
//            that phase's routed calls and grouped calls of two or more
//            operations.
//            Generic routing inherits the phase default policy; 4 itself
//            is never a generic pin.
//   * < 0  — sentinel "no override"; falls through to the cached env
//            path (which applies the documented defaults).
//   * > 6  — invalid; inherits the documented phase default and does not
//            count as an explicit policy pin.
struct AutoPromptAlgoOverride {
    int prev;
    explicit AutoPromptAlgoOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_auto_prompt_algo_override.exchange(
                               value, std::memory_order_relaxed);
    }
    ~AutoPromptAlgoOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_auto_prompt_algo_override.store(
                        prev, std::memory_order_relaxed);
    }
    AutoPromptAlgoOverride(const AutoPromptAlgoOverride &) = delete;
    AutoPromptAlgoOverride &operator=(const AutoPromptAlgoOverride &) = delete;
    AutoPromptAlgoOverride(AutoPromptAlgoOverride &&) = delete;
    AutoPromptAlgoOverride &operator=(AutoPromptAlgoOverride &&) = delete;
};

// Pins `ZENDNNL_GRP_MATMUL_SINGLE_EXPERT_PROMPT_KC` for the lifetime of a test.
struct SingleExpertPromptKcOverride {
    int prev;
    explicit SingleExpertPromptKcOverride(int kc) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_single_expert_prompt_kc_override.exchange(
                               kc, std::memory_order_relaxed);
    }
    ~SingleExpertPromptKcOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_single_expert_prompt_kc_override.store(
                        prev, std::memory_order_relaxed);
    }
    SingleExpertPromptKcOverride(const SingleExpertPromptKcOverride &) = delete;
    SingleExpertPromptKcOverride &operator=(
            const SingleExpertPromptKcOverride &)
            = delete;
};

// Arms the K-blocked-tile capture and clears the previous verdict, so a test
// can assert that the deep-K path actually ran rather than silently passing
// on the straight-line one.
struct KblockCaptureGuard {
    KblockCaptureGuard() {
        zendnnl::lowoha::matmul::test_api ::s_last_kblock_used.store(
                false, std::memory_order_relaxed);
        zendnnl::lowoha::matmul::test_api ::s_capture_kblock.store(
                true, std::memory_order_relaxed);
    }
    ~KblockCaptureGuard() {
        zendnnl::lowoha::matmul::test_api ::s_capture_kblock.store(
                false, std::memory_order_relaxed);
    }
    static bool used() {
        return zendnnl::lowoha::matmul::test_api ::s_last_kblock_used.load(
                std::memory_order_relaxed);
    }
    KblockCaptureGuard(const KblockCaptureGuard &) = delete;
    KblockCaptureGuard &operator=(const KblockCaptureGuard &) = delete;
    KblockCaptureGuard(KblockCaptureGuard &&) = delete;
    KblockCaptureGuard &operator=(KblockCaptureGuard &&) = delete;
};

// RAII guard for `ZENDNNL_GRP_MATMUL_KBLOCK`.  `0` = forced off, `1` =
// forced on, `2` = automatic policy, `-1` = restore the env path.  Same
// cache-bypass rationale as the other Override structs: the getter latches
// its env read, so A/B-ing the K-blocked kernel needs the atomic.
struct KblockOverride {
    int prev;
    explicit KblockOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::s_grp_matmul_kblock_override
                       .exchange(value, std::memory_order_relaxed);
    }
    ~KblockOverride() {
        zendnnl::lowoha::matmul::test_api ::s_grp_matmul_kblock_override.store(
                prev, std::memory_order_relaxed);
    }
    KblockOverride(const KblockOverride &) = delete;
    KblockOverride &operator=(const KblockOverride &) = delete;
    KblockOverride(KblockOverride &&) = delete;
    KblockOverride &operator=(KblockOverride &&) = delete;
};

struct AutoDecodeAlgoOverride {
    int prev;
    explicit AutoDecodeAlgoOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_auto_decode_algo_override.exchange(
                               value, std::memory_order_relaxed);
    }
    ~AutoDecodeAlgoOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_auto_decode_algo_override.store(
                        prev, std::memory_order_relaxed);
    }
    AutoDecodeAlgoOverride(const AutoDecodeAlgoOverride &) = delete;
    AutoDecodeAlgoOverride &operator=(const AutoDecodeAlgoOverride &) = delete;
    AutoDecodeAlgoOverride(AutoDecodeAlgoOverride &&) = delete;
    AutoDecodeAlgoOverride &operator=(AutoDecodeAlgoOverride &&) = delete;
};

// RAII guard for Rule 0.45's env gate
// (`ZENDNNL_GRP_MATMUL_DENSE_DECODE_NTILE`).  `1` = rule enabled (the
// production default), `0` = disabled, `-1` = restore the env path.
// Same cache-bypass rationale as the other Override structs.
struct DenseDecodeNTileOverride {
    int prev;
    explicit DenseDecodeNTileOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_dense_decode_ntile_override.exchange(
                               value, std::memory_order_relaxed);
    }
    ~DenseDecodeNTileOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_dense_decode_ntile_override.store(
                        prev, std::memory_order_relaxed);
    }
    DenseDecodeNTileOverride(const DenseDecodeNTileOverride &) = delete;
    DenseDecodeNTileOverride &operator=(const DenseDecodeNTileOverride &)
            = delete;
    DenseDecodeNTileOverride(DenseDecodeNTileOverride &&) = delete;
    DenseDecodeNTileOverride &operator=(DenseDecodeNTileOverride &&) = delete;
};

// Single-expert knob value for a test override: `1` = every dtype, `0` = none,
// `-1` = the env path.  `SingleExpertCkMasks` takes dtype masks instead (where
// `1` is BF16 only).
inline int single_expert_knob(int value) {
    return value == 1
            ? static_cast<int>(zendnnl::lowoha::matmul::kSingleExpertAll)
            : value;
}

// RAII guard for `ZENDNNL_GRP_MATMUL_SINGLE_EXPERT_PROMPT_TILE`.  `1` = on
// (the production default), `0` = off, `-1` = restore the env path.
struct SingleExpertPromptTileOverride {
    int prev;
    explicit SingleExpertPromptTileOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_single_expert_prompt_tile_override.exchange(
                               single_expert_knob(value),
                               std::memory_order_relaxed);
    }
    ~SingleExpertPromptTileOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_single_expert_prompt_tile_override.store(
                        prev, std::memory_order_relaxed);
    }
    SingleExpertPromptTileOverride(const SingleExpertPromptTileOverride &)
            = delete;
    SingleExpertPromptTileOverride &operator=(
            const SingleExpertPromptTileOverride &)
            = delete;
};

// RAII guard for `ZENDNNL_GRP_MATMUL_SINGLE_EXPERT_DECODE_TILE`.  `1` = on
// (the production default), `0` = off, `-1` = restore the env path.
struct SingleExpertDecodeTileOverride {
    int prev;
    explicit SingleExpertDecodeTileOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_single_expert_decode_tile_override.exchange(
                               single_expert_knob(value),
                               std::memory_order_relaxed);
    }
    ~SingleExpertDecodeTileOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_single_expert_decode_tile_override.store(
                        prev, std::memory_order_relaxed);
    }
    SingleExpertDecodeTileOverride(const SingleExpertDecodeTileOverride &)
            = delete;
    SingleExpertDecodeTileOverride &operator=(
            const SingleExpertDecodeTileOverride &)
            = delete;
};

// Sets all three single-expert CK knobs for a scope (`-1` = env path).
struct SingleExpertCkPolicy {
    SingleExpertPromptTileOverride prompt;
    SingleExpertDecodeTileOverride decode;
    struct Force {
        int prev;
        explicit Force(int value) {
            prev = zendnnl::lowoha::matmul::test_api ::
                           s_grp_matmul_single_expert_force_ck_override
                                   .exchange(single_expert_knob(value),
                                           std::memory_order_relaxed);
        }
        ~Force() {
            zendnnl::lowoha::matmul::test_api ::
                    s_grp_matmul_single_expert_force_ck_override.store(
                            prev, std::memory_order_relaxed);
        }
    } force;
    SingleExpertCkPolicy(int prompt_tile, int decode_tile, int force_ck)
        : prompt(prompt_tile), decode(decode_tile), force(force_ck) {}
    SingleExpertCkPolicy(const SingleExpertCkPolicy &) = delete;
    SingleExpertCkPolicy &operator=(const SingleExpertCkPolicy &) = delete;
};

// Sets the three single-expert knobs to dtype masks (`single_expert_dtype`).
struct SingleExpertCkMasks {
    std::array<int, 3> prev;
    SingleExpertCkMasks(
            unsigned prompt_tile, unsigned decode_tile, unsigned force_ck) {
        namespace ta = zendnnl::lowoha::matmul::test_api;
        prev = {ta::s_grp_matmul_single_expert_prompt_tile_override.exchange(
                        static_cast<int>(prompt_tile)),
                ta::s_grp_matmul_single_expert_decode_tile_override.exchange(
                        static_cast<int>(decode_tile)),
                ta::s_grp_matmul_single_expert_force_ck_override.exchange(
                        static_cast<int>(force_ck))};
    }
    ~SingleExpertCkMasks() {
        namespace ta = zendnnl::lowoha::matmul::test_api;
        ta::s_grp_matmul_single_expert_prompt_tile_override.store(prev[0]);
        ta::s_grp_matmul_single_expert_decode_tile_override.store(prev[1]);
        ta::s_grp_matmul_single_expert_force_ck_override.store(prev[2]);
    }
    SingleExpertCkMasks(const SingleExpertCkMasks &) = delete;
    SingleExpertCkMasks &operator=(const SingleExpertCkMasks &) = delete;
};

// Sets `ZENDNNL_GRP_MATMUL_SINGLE_EXPERT_{PROMPT,DECODE}_BALANCE` to dtype
// masks (`single_expert_dtype`) for a scope; `-1` uses the cached env value.
struct SingleExpertBalanceMasks {
    std::array<int, 2> prev;
    SingleExpertBalanceMasks(int prompt, int decode) {
        namespace ta = zendnnl::lowoha::matmul::test_api;
        prev = {ta::s_grp_matmul_single_expert_prompt_balance_override.exchange(
                        prompt),
                ta::s_grp_matmul_single_expert_decode_balance_override.exchange(
                        decode)};
    }
    ~SingleExpertBalanceMasks() {
        namespace ta = zendnnl::lowoha::matmul::test_api;
        ta::s_grp_matmul_single_expert_prompt_balance_override.store(prev[0]);
        ta::s_grp_matmul_single_expert_decode_balance_override.store(prev[1]);
    }
    SingleExpertBalanceMasks(const SingleExpertBalanceMasks &) = delete;
    SingleExpertBalanceMasks &operator=(const SingleExpertBalanceMasks &)
            = delete;
};

// Sets `ZENDNNL_GRP_MATMUL_N_TILE_FLOOR` for a scope; `-1` uses the cached
// env value.
struct NTileFloorOverride {
    int prev;
    explicit NTileFloorOverride(int value)
        : prev(zendnnl::lowoha::matmul::test_api::s_grp_n_tile_floor_override
                          .exchange(value)) {}
    ~NTileFloorOverride() {
        zendnnl::lowoha::matmul::test_api::s_grp_n_tile_floor_override.store(
                prev);
    }
    NTileFloorOverride(const NTileFloorOverride &) = delete;
    NTileFloorOverride &operator=(const NTileFloorOverride &) = delete;
};

// Sets `ZENDNNL_GRP_MATMUL_N_TILE_OVERSUB` for a scope; `-1` uses the cached
// env value.
struct NTileOversubOverride {
    int prev;
    explicit NTileOversubOverride(int value)
        : prev(zendnnl::lowoha::matmul::test_api::s_grp_n_tile_oversub_override
                          .exchange(value)) {}
    ~NTileOversubOverride() {
        zendnnl::lowoha::matmul::test_api::s_grp_n_tile_oversub_override.store(
                prev);
    }
    NTileOversubOverride(const NTileOversubOverride &) = delete;
    NTileOversubOverride &operator=(const NTileOversubOverride &) = delete;
};

// RAII override for the decode ALGO 5 pin QUALIFIER
// (`ZENDNNL_GRP_MATMUL_DECODE_ALGO5_GATE`).  `1` = gate ON (the production
// default: an `AUTO_DECODE_ALGO=5` pin is honoured only for an s8 +
// saturated-team decode frame), `0` = gate OFF (the pin is honoured verbatim for
// every decode call), `-1` = restore the env path.  Same cache-bypass rationale
// as the other
// Override structs: the getter latches its env read in a function-local
// `static const`, so setting the env var mid-process cannot A/B the two modes.
struct DecodeAlgo5GateOverride {
    int prev;
    explicit DecodeAlgo5GateOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_decode_algo5_gate_override.exchange(
                               value, std::memory_order_relaxed);
    }
    ~DecodeAlgo5GateOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_decode_algo5_gate_override.store(
                        prev, std::memory_order_relaxed);
    }
    DecodeAlgo5GateOverride(const DecodeAlgo5GateOverride &) = delete;
    DecodeAlgo5GateOverride &operator=(const DecodeAlgo5GateOverride &)
            = delete;
    DecodeAlgo5GateOverride(DecodeAlgo5GateOverride &&) = delete;
    DecodeAlgo5GateOverride &operator=(DecodeAlgo5GateOverride &&) = delete;
};

// RAII override for the grouped dynamic-quant pre-pass
// (`ZENDNNL_ENABLE_GROUP_DQ`).  `1` = grouped pre-pass (the production
// default), `0` = per-expert quantization inside `execute_expert_slice`,
// `-1` = restore the env path.
//
// Must be used instead of `EnvVarGuard` on this knob:
// `get_grp_matmul_enable_group_dq()` latches its env read in a function-local
// `static const`, so a `setenv` after any prior library call in the process is
// invisible and BOTH arms of an A/B would silently run the same path and still
// pass.  `reset_grp_matmul_caches()` cannot un-latch it either.
struct GroupDqOverride {
    int prev;
    explicit GroupDqOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_enable_group_dq_override.exchange(
                               value, std::memory_order_relaxed);
    }
    ~GroupDqOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_enable_group_dq_override.store(
                        prev, std::memory_order_relaxed);
    }
    GroupDqOverride(const GroupDqOverride &) = delete;
    GroupDqOverride &operator=(const GroupDqOverride &) = delete;
    GroupDqOverride(GroupDqOverride &&) = delete;
    GroupDqOverride &operator=(GroupDqOverride &&) = delete;
};

// RAII override for the ALGO 5 fused W13 -> act -> W2 pipeline
// (`ZENDNNL_GRP_MATMUL_ALGO5_VERTICAL_FUSION`).  `1` = fused executor (the
// production default), `0` = legacy two-pass, `-1` = restore the env path.
//
// The A/B handle for comparing the fused path against the two-pass over the
// same buffers.  What to assert depends on the regime: the FLOAT path differs
// from the two-pass only in where the barrier falls, so any output difference
// is a bug rather than a tolerance; DA8W8 additionally swaps W2's source
// quantization from the grouped AVX-512 kernel to the per-token ones driven a
// row at a time, which match it exactly (see the DA8W8 note on
// `try_fused_expert_parallel`).
struct Algo5VerticalFusionOverride {
    int prev;
    explicit Algo5VerticalFusionOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_algo5_vertical_fusion_override.exchange(
                               value, std::memory_order_relaxed);
    }
    ~Algo5VerticalFusionOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_algo5_vertical_fusion_override.store(
                        prev, std::memory_order_relaxed);
    }
    Algo5VerticalFusionOverride(const Algo5VerticalFusionOverride &) = delete;
    Algo5VerticalFusionOverride &operator=(const Algo5VerticalFusionOverride &)
            = delete;
    Algo5VerticalFusionOverride(Algo5VerticalFusionOverride &&) = delete;
    Algo5VerticalFusionOverride &operator=(Algo5VerticalFusionOverride &&)
            = delete;
};

// Prompt twin of the guard above, for the `AUTO_PROMPT_ALGO=5` pin qualifier
// (`ZENDNNL_GRP_MATMUL_PROMPT_ALGO5_GATE`).  `0` honours the prompt pin
// verbatim at any occupancy, `1` applies the occupancy qualifier, `-1`
// restores the env path.
struct PromptAlgo5GateOverride {
    int prev;
    explicit PromptAlgo5GateOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_prompt_algo5_gate_override.exchange(
                               value, std::memory_order_relaxed);
    }
    ~PromptAlgo5GateOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_prompt_algo5_gate_override.store(
                        prev, std::memory_order_relaxed);
    }
    PromptAlgo5GateOverride(const PromptAlgo5GateOverride &) = delete;
    PromptAlgo5GateOverride &operator=(const PromptAlgo5GateOverride &)
            = delete;
    PromptAlgo5GateOverride(PromptAlgo5GateOverride &&) = delete;
    PromptAlgo5GateOverride &operator=(PromptAlgo5GateOverride &&) = delete;
};

// RAII guard for the ALGO 3 N-tile heavy-threshold knob (the test-
// only path over `ZENDNNL_GRP_MATMUL_N_TILE_HEAVY_THRESHOLD`).  Same
// cache-bypass rationale as the other Override structs.
//
// Accepted values — mirror the production three-mode semantic
// documented on `s_grp_matmul_n_tile_heavy_threshold_override`
// in `group_matmul_parallel_common.hpp` (lines ~458-490):
//   * `INT_MIN`            — no override (falls through to cached
//                            env path).  Production state; tests
//                            should not pass this explicitly.
//   * `-1`                 — explicit DISABLED (same as unset env).
//   *  `0`                 — explicit AUTO; engages
//                            `apply_adaptive_tiers()` in the planner.
//   *  `> 0`               — explicit MANUAL single-threshold
//                            override.  Experts with `M[e] > value`
//                            are tagged heavy and receive water-fill
//                            thread allocation.
//   * `< -1` (excl. INT_MIN) — undefined; pass only documented values.
struct NTileHeavyThresholdOverride {
    int prev;
    explicit NTileHeavyThresholdOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_n_tile_heavy_threshold_override.exchange(
                               value, std::memory_order_relaxed);
    }
    ~NTileHeavyThresholdOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_n_tile_heavy_threshold_override.store(
                        prev, std::memory_order_relaxed);
    }
    NTileHeavyThresholdOverride(const NTileHeavyThresholdOverride &) = delete;
    NTileHeavyThresholdOverride &operator=(const NTileHeavyThresholdOverride &)
            = delete;
    NTileHeavyThresholdOverride(NTileHeavyThresholdOverride &&) = delete;
    NTileHeavyThresholdOverride &operator=(NTileHeavyThresholdOverride &&)
            = delete;
};

// RAII guard for the M-tile multi-tier hybrid env override
// (`ZENDNNL_GRP_MATMUL_M_TILE_HYBRID`).  Same save/restore pattern
// as `NTileHeavyThresholdOverride` above.  Settable values match
// the documented set on `test_api::s_grp_matmul_m_tile_hybrid_override`:
//
//   * -1  — DISABLED (force legacy single-tier).
//   *  0  — AUTO (engage multi-tier when shape gates pass).
//
// Any other value is undefined; tests should only use the
// documented set.  The `prev` field is the previously-stored value
// so a nested guard restores its caller's state correctly.
struct MTileHybridOverride {
    int prev;
    explicit MTileHybridOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_m_tile_hybrid_override.exchange(
                               value, std::memory_order_relaxed);
    }
    ~MTileHybridOverride() {
        zendnnl::lowoha::matmul::test_api ::s_grp_matmul_m_tile_hybrid_override
                .store(prev, std::memory_order_relaxed);
    }
    MTileHybridOverride(const MTileHybridOverride &) = delete;
    MTileHybridOverride &operator=(const MTileHybridOverride &) = delete;
    MTileHybridOverride(MTileHybridOverride &&) = delete;
    MTileHybridOverride &operator=(MTileHybridOverride &&) = delete;
};

// RAII guards for the four M-tile heuristic-constant knobs.
// Same save/restore pattern as `MTileHybridOverride` above.  Each
// guard flips its atomic test override (sentinel `-1` = no
// override) so unit tests can A/B the planner's thresholds
// (kSliceTarget / kHybridMinMaxM / kHybridMinSkewX /
// kLightsPerThread) without re-launching the process.  Production
// callers continue to read the cached env-driven value; the RAII
// drops back to that value when the guard goes out of scope.
//
// Accepted values: any positive int (≥ 1).  Negative / zero values
// reset to "no override" via the getter's sentinel branch.
struct MTileSliceTargetOverride {
    int prev;
    explicit MTileSliceTargetOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_m_tile_slice_target_override.exchange(
                               value, std::memory_order_relaxed);
    }
    ~MTileSliceTargetOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_m_tile_slice_target_override.store(
                        prev, std::memory_order_relaxed);
    }
    MTileSliceTargetOverride(const MTileSliceTargetOverride &) = delete;
    MTileSliceTargetOverride &operator=(const MTileSliceTargetOverride &)
            = delete;
    MTileSliceTargetOverride(MTileSliceTargetOverride &&) = delete;
    MTileSliceTargetOverride &operator=(MTileSliceTargetOverride &&) = delete;
};

struct MTileHybridMinMaxMOverride {
    int prev;
    explicit MTileHybridMinMaxMOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_m_tile_hybrid_min_max_m_override.exchange(
                               value, std::memory_order_relaxed);
    }
    ~MTileHybridMinMaxMOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_m_tile_hybrid_min_max_m_override.store(
                        prev, std::memory_order_relaxed);
    }
    MTileHybridMinMaxMOverride(const MTileHybridMinMaxMOverride &) = delete;
    MTileHybridMinMaxMOverride &operator=(const MTileHybridMinMaxMOverride &)
            = delete;
    MTileHybridMinMaxMOverride(MTileHybridMinMaxMOverride &&) = delete;
    MTileHybridMinMaxMOverride &operator=(MTileHybridMinMaxMOverride &&)
            = delete;
};

struct MTileHybridMinSkewOverride {
    int prev;
    explicit MTileHybridMinSkewOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_m_tile_hybrid_min_skew_override.exchange(
                               value, std::memory_order_relaxed);
    }
    ~MTileHybridMinSkewOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_m_tile_hybrid_min_skew_override.store(
                        prev, std::memory_order_relaxed);
    }
    MTileHybridMinSkewOverride(const MTileHybridMinSkewOverride &) = delete;
    MTileHybridMinSkewOverride &operator=(const MTileHybridMinSkewOverride &)
            = delete;
    MTileHybridMinSkewOverride(MTileHybridMinSkewOverride &&) = delete;
    MTileHybridMinSkewOverride &operator=(MTileHybridMinSkewOverride &&)
            = delete;
};

struct MTileHybridLightsPerThreadOverride {
    int prev;
    explicit MTileHybridLightsPerThreadOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_m_tile_hybrid_lights_per_thread_override
                               .exchange(value, std::memory_order_relaxed);
    }
    ~MTileHybridLightsPerThreadOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_m_tile_hybrid_lights_per_thread_override.store(
                        prev, std::memory_order_relaxed);
    }
    MTileHybridLightsPerThreadOverride(
            const MTileHybridLightsPerThreadOverride &)
            = delete;
    MTileHybridLightsPerThreadOverride &operator=(
            const MTileHybridLightsPerThreadOverride &)
            = delete;
    MTileHybridLightsPerThreadOverride(MTileHybridLightsPerThreadOverride &&)
            = delete;
    MTileHybridLightsPerThreadOverride &operator=(
            MTileHybridLightsPerThreadOverride &&)
            = delete;
};

// RAII guard for the vertical-fusion dispatch knob (the test-only
// path over `ZENDNNL_GRP_MATMUL_M_TILE_VERTICAL_FUSION`).  Same save
// / restore pattern as `MTileHybridOverride` above.
//
// Accepted values match
// `test_api::s_grp_matmul_m_tile_vertical_fusion_override`:
//
//   * std::numeric_limits<int>::min() — no override (env-cache).
//   * -1 — DISABLED (force legacy two-pass).
//   *  0 — AUTO (engage when eligibility gate passes).
//   *  1 — FORCED (engage even when AUTO would skip).
//
// Any other value is undefined; tests should only use the
// documented set.  `prev` is the previously-stored sentinel so a
// nested guard restores its caller's state correctly.
struct MoEVerticalFusionOverride {
    int prev;
    explicit MoEVerticalFusionOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_m_tile_vertical_fusion_override.exchange(
                               value, std::memory_order_relaxed);
    }
    ~MoEVerticalFusionOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_m_tile_vertical_fusion_override.store(
                        prev, std::memory_order_relaxed);
    }
    MoEVerticalFusionOverride(const MoEVerticalFusionOverride &) = delete;
    MoEVerticalFusionOverride &operator=(const MoEVerticalFusionOverride &)
            = delete;
    MoEVerticalFusionOverride(MoEVerticalFusionOverride &&) = delete;
    MoEVerticalFusionOverride &operator=(MoEVerticalFusionOverride &&) = delete;
};

// RAII guard for the vertical-fusion per-thread scratch budget knob
// (the test-only path over
// `ZENDNNL_GRP_MATMUL_M_TILE_PIPELINE_SCRATCH_KB`).  Accepted values:
//   * any positive int (in KB) — explicit budget;
//   * -1 (`kMTilePipelineScratchKbUnbounded`) — UNBOUNDED budget, the
//     scratch gate is disabled so vertical fusion always engages.
// Any other value (0, < -1) is treated by the getter as invalid and
// falls through to the cached default.  The guard restores the prior
// override value on destruction; the getter's "no override" sentinel
// is `std::numeric_limits<int>::min()`, so passing -1 now selects the
// UNBOUNDED budget rather than clearing the override.
struct MoEPipelineScratchKbOverride {
    int prev;
    explicit MoEPipelineScratchKbOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_m_tile_pipeline_scratch_kb_override
                               .exchange(value, std::memory_order_relaxed);
    }
    ~MoEPipelineScratchKbOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_m_tile_pipeline_scratch_kb_override.store(
                        prev, std::memory_order_relaxed);
    }
    MoEPipelineScratchKbOverride(const MoEPipelineScratchKbOverride &) = delete;
    MoEPipelineScratchKbOverride &operator=(
            const MoEPipelineScratchKbOverride &)
            = delete;
    MoEPipelineScratchKbOverride(MoEPipelineScratchKbOverride &&) = delete;
    MoEPipelineScratchKbOverride &operator=(MoEPipelineScratchKbOverride &&)
            = delete;
};

// RAII guard for the per-expert subtile_cols knob (the test-only
// path over `ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL_SUBTILE_PER_EXPERT`).
// Same rationale as the other overrides — the env getter caches
// its value via `static const` on first read, so a test that runs
// after another test has already snapshotted the env cannot use
// `EnvVarGuard` to flip the knob; this RAII bypasses the cache via
// the test-API atomic.
//
// Accepted values: 0 (per-expert subtile OFF), 1 (ON).  Negative
// values reset to "no override" via the getter's sentinel branch.
struct CustomKernelSubtilePerExpertOverride {
    int prev;
    explicit CustomKernelSubtilePerExpertOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_custom_kernel_subtile_per_expert_override
                               .exchange(value, std::memory_order_relaxed);
    }
    ~CustomKernelSubtilePerExpertOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_custom_kernel_subtile_per_expert_override.store(
                        prev, std::memory_order_relaxed);
    }
    CustomKernelSubtilePerExpertOverride(
            const CustomKernelSubtilePerExpertOverride &)
            = delete;
    CustomKernelSubtilePerExpertOverride &operator=(
            const CustomKernelSubtilePerExpertOverride &)
            = delete;
    CustomKernelSubtilePerExpertOverride(
            CustomKernelSubtilePerExpertOverride &&)
            = delete;
    CustomKernelSubtilePerExpertOverride &operator=(
            CustomKernelSubtilePerExpertOverride &&)
            = delete;
};

// RAII guard for the pack/microkernel NR knob (the test-only path
// over `ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL_NR`).  Use this — not an
// `EnvVarGuard` — when a test asserts behaviour that depends on
// `plan_pack_nr()`'s default truth-table, because the env getter
// caches its value via a `static const` lambda on first read and
// will ignore an env change made later in the same process.
//
// Accepted values: 0 (auto / unset), 32, 64.  Other values are
// clamped to 0 by the getter, matching env-parse behaviour.
struct CustomKernelNROverride {
    int prev;
    explicit CustomKernelNROverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_custom_kernel_nr_override.exchange(
                               value, std::memory_order_relaxed);
    }
    ~CustomKernelNROverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_custom_kernel_nr_override.store(
                        prev, std::memory_order_relaxed);
    }
    CustomKernelNROverride(const CustomKernelNROverride &) = delete;
    CustomKernelNROverride &operator=(const CustomKernelNROverride &) = delete;
    CustomKernelNROverride(CustomKernelNROverride &&) = delete;
    CustomKernelNROverride &operator=(CustomKernelNROverride &&) = delete;
};

struct CustomKernelNTileOverride {
    int prev;
    explicit CustomKernelNTileOverride(int value) {
        prev = zendnnl::lowoha::matmul::test_api ::
                       s_grp_matmul_custom_kernel_n_tile_override.exchange(
                               value, std::memory_order_relaxed);
    }
    ~CustomKernelNTileOverride() {
        zendnnl::lowoha::matmul::test_api ::
                s_grp_matmul_custom_kernel_n_tile_override.store(
                        prev, std::memory_order_relaxed);
    }
    CustomKernelNTileOverride(const CustomKernelNTileOverride &) = delete;
    CustomKernelNTileOverride &operator=(const CustomKernelNTileOverride &)
            = delete;
    CustomKernelNTileOverride(CustomKernelNTileOverride &&) = delete;
    CustomKernelNTileOverride &operator=(CustomKernelNTileOverride &&) = delete;
};

// RAII guard for the planner's `PhaseBSnapshot` capture hook.
// Resets `s_last_phase_b_snapshot` to its default-constructed
// state and arms `s_capture_phase_b` on construction.  On scope
// exit (including on test failure / `ASSERT_*` early-out)
// disarms the capture flag — without this, a `group_matmul_direct`
// call that fails or routes away before reaching `n_tile_execute`'s
// exchange would leak `s_capture_phase_b == true` into a later
// test, where an unrelated `n_tile_execute` invocation would
// overwrite the snapshot.
//
// Note: the destructor does NOT clear `s_last_phase_b_snapshot`
// itself — tests typically read the snapshot AFTER scope exit
// would also work, but in practice tests read it before the
// guard goes out of scope.  The flag-clear is the only safety
// requirement.
struct PhaseBCaptureGuard {
    PhaseBCaptureGuard() {
        zendnnl::lowoha::matmul::test_api::s_last_phase_b_snapshot
                = zendnnl::lowoha::matmul::test_api::PhaseBSnapshot {};
        zendnnl::lowoha::matmul::test_api::s_capture_phase_b.store(
                true, std::memory_order_release);
    }
    ~PhaseBCaptureGuard() {
        zendnnl::lowoha::matmul::test_api::s_capture_phase_b.store(
                false, std::memory_order_release);
    }
    PhaseBCaptureGuard(const PhaseBCaptureGuard &) = delete;
    PhaseBCaptureGuard &operator=(const PhaseBCaptureGuard &) = delete;
};

// RAII guard for the `s_last_group_matmul_direct_execution_path` test
// hook.  Resets the published-string atomic to `nullptr` (so a
// previous test's value cannot leak into the new assertion) and
// arms the `s_capture_execution_path` flag on construction; disarms on
// scope exit (including `ASSERT_*` early-out) so that subsequent
// `group_matmul_direct` calls do NOT keep paying the relaxed
// store + cache-line-Modified penalty.
//
// Use this around every block that reads
// `s_last_group_matmul_direct_execution_path` after a dispatcher
// invocation.  Construct BEFORE the call, read AFTER it, let the
// guard fall out of scope:
//
//   {
//     moe_test_utils::ExecutionPathCaptureGuard guard;
//     group_matmul_direct(...);
//     const char *mode = test_api::s_last_group_matmul_direct_execution_path
//         .load(std::memory_order_relaxed);
//     ASSERT_NE(mode, nullptr);
//     // ...
//   }
//
// The reset-on-construct semantic matches what tests previously
// did by hand via `s_last_group_matmul_direct_execution_path.store(
// nullptr, relaxed)`; replacing those manual resets with the
// guard collapses the test boilerplate AND gives the production
// store path its cache-line short-circuit (see the doc-block on
// `s_capture_execution_path` in `group_matmul_parallel_common.hpp`).
struct ExecutionPathCaptureGuard {
    ExecutionPathCaptureGuard() {
        zendnnl::lowoha::matmul::test_api ::
                s_last_group_matmul_direct_execution_path.store(
                        nullptr, std::memory_order_relaxed);
        zendnnl::lowoha::matmul::test_api::s_capture_execution_path.store(
                true, std::memory_order_release);
    }
    ~ExecutionPathCaptureGuard() {
        zendnnl::lowoha::matmul::test_api::s_capture_execution_path.store(
                false, std::memory_order_release);
    }
    ExecutionPathCaptureGuard(const ExecutionPathCaptureGuard &) = delete;
    ExecutionPathCaptureGuard &operator=(const ExecutionPathCaptureGuard &)
            = delete;
};

// ───────────────────────────────────────────────────────────────────
// RAII guard for the M-tile (ALGO 2) branch-tag capture hook.
//
// Mirrors `ExecutionPathCaptureGuard` for the four-branch dispatch inside
// `m_tile_execute` (round-based / multi-tier hybrid / shallow-M fallback /
// Phase 2 single-tier).  Resets `s_last_m_tile_path` to
// `m_tile_path_tag::kNone` and arms `s_capture_m_tile_path` on
// construction; disarms on scope exit (including `ASSERT_*` early-out).
//
// Use this around every block that reads
// `test_api::s_last_m_tile_path` after a dispatcher invocation that
// resolves to ALGO 2.  Construct BEFORE the call, read AFTER it, let
// the guard fall out of scope:
//
//   {
//     moe_test_utils::MTilePathCaptureGuard guard;
//     group_matmul_direct(...);   // resolves to ALGO 2
//     const int tag = test_api::s_last_m_tile_path.load(
//         std::memory_order_relaxed);
//     EXPECT_EQ(tag, test_api::m_tile_path_tag::kShallowMFallback);
//   }
//
// See the doc-block on `test_api::s_capture_m_tile_path` in
// `group_matmul_parallel_common.hpp` for the production-cost rationale
// (single relaxed-load of a cache-line-shared `false` bool, no
// coherence traffic — same pattern as `s_capture_execution_path`).
struct MTilePathCaptureGuard {
    MTilePathCaptureGuard() {
        zendnnl::lowoha::matmul::test_api::s_last_m_tile_path.store(
                zendnnl::lowoha::matmul::test_api::m_tile_path_tag::kNone,
                std::memory_order_relaxed);
        zendnnl::lowoha::matmul::test_api::s_capture_m_tile_path.store(
                true, std::memory_order_release);
    }
    ~MTilePathCaptureGuard() {
        zendnnl::lowoha::matmul::test_api::s_capture_m_tile_path.store(
                false, std::memory_order_release);
    }
    MTilePathCaptureGuard(const MTilePathCaptureGuard &) = delete;
    MTilePathCaptureGuard &operator=(const MTilePathCaptureGuard &) = delete;
};

// ───────────────────────────────────────────────────────────────────
// RAII guard for the prepack `LastInvocationStats` capture.
//
// Mirror of `ExecutionPathCaptureGuard` above, but for the prepack module's
// `log_pack_probe` stats accumulator (declared in
// `lowoha_operators/matmul/group_matmul/prepack/prepack.hpp`):
//
//   * `clear_last_invocation_stats()` on construction so the test sees
//     a deterministic baseline regardless of what the previous test
//     or fixture left behind (heap address reuse can otherwise sneak
//     a stale fingerprint through).
//   * Arms `s_capture_last_invocation` for the test's scope so the
//     mutex-protected struct write inside `log_pack_probe` actually
//     fires.  Production builds leave the atomic at `false` so the
//     write path short-circuits on a single relaxed load.
//   * Restores the prior capture state on destruction (typically
//     `false`, but the save/restore is correctness for nested
//     fixtures that share the same guard).
//
// Drop one of these onto any test fixture whose `TEST_F` bodies call
// `prepack::test_api::get_last_invocation_stats()` and the mutex +
// struct copy in `log_pack_probe` flips back on automatically for the
// fixture's scope.  Outside the fixture (the production hot path of
// `group_matmul_direct`) the capture stays off and the gated branch
// short-circuits.
//
// Usage in a fixture:
//
//   class TestPrepackXxx : public ::testing::Test {
//    protected:
//     moe_test_utils::LastInvocationCaptureGuard prepack_stats_guard_;
//   };
//
// And the existing `EXPECT_EQ(get_last_invocation_stats().valid, ...)`
// call sites in `TEST_F` bodies need no change — the guard makes the
// stats track the latest invocation exactly like they did before this
// commit's gating.
struct LastInvocationCaptureGuard {
    bool prev_capture = false;
    LastInvocationCaptureGuard() {
        zendnnl::lowoha::matmul::group_matmul_prepack::test_api ::
                clear_last_invocation_stats();
        prev_capture = zendnnl::lowoha::matmul::group_matmul_prepack::
                               test_api ::s_capture_last_invocation.exchange(
                                       true, std::memory_order_release);
    }
    ~LastInvocationCaptureGuard() {
        zendnnl::lowoha::matmul::group_matmul_prepack::test_api ::
                s_capture_last_invocation.store(
                        prev_capture, std::memory_order_release);
    }
    LastInvocationCaptureGuard(const LastInvocationCaptureGuard &) = delete;
    LastInvocationCaptureGuard &operator=(const LastInvocationCaptureGuard &)
            = delete;
};

// ───────────────────────────────────────────────────────────────────
// [1.g] Shared fused-MoE reference + verification helpers
//
// Every fused-MoE correctness suite below ([5], [5b], [5c], [6], [7],
// [7b], [10], [11], [12]) compares the fused dispatcher's output
// against the SAME 2-call legacy reference: Op1 + activation followed
// by Op2.  Extract that reference into a single helper so the test
// bodies focus on the buffer-source / shape layout that's actually
// under test.  The helper also encapsulates the GemmVecs construction
// (op1 reads src at lda=K, op2 reads d1_ref at lda=N_gate_up) so each
// caller passes only the dimensions, not the per-call vectors.
//
// `verify_per_expert_2d` is the symmetric comparison-loop helper —
// per-expert × per-row × per-col tolerance check with a single
// failure message that prints the location.
// ───────────────────────────────────────────────────────────────────

// Build the Op2 (down_proj) side of a fused-MoE param block.  Caller
// can append `dst_down` / `ldc_down` after for the caller-allocated
// case, or leave them empty to engage internal-alloc + src-reuse.
inline grp_matmul_fused_moe_params make_fused_moe_op2(int num_ops, int H,
        const std::vector<const void *> &wei2,
        const std::vector<const void *> &bias2) {
    grp_matmul_fused_moe_params f {};
    f.down_weight = wei2;
    f.N_down = std::vector<int>(num_ops, H);
    f.ldb_down = std::vector<int>(num_ops, H);
    f.bias_down = bias2;
    return f;
}

// Fill src/wei1/wei2 buffers with deterministic seeds.  Pass nullptr
// for any buffer the caller doesn't want filled (e.g. weights only).
inline void fill_moe_tensors(int num_ops, data_type_t fp, TypedBuffers *src,
        TypedBuffers *w1, TypedBuffers *w2) {
    for (int e = 0; e < num_ops; ++e) {
        if (fp == data_type_t::bf16) {
            if (src) { fill_src(src->bf16[e], e); }
            if (w1) { fill_wei1(w1->bf16[e], e); }
            if (w2) { fill_wei2(w2->bf16[e], e); }
        } else if (fp == data_type_t::f16) {
            if (src) { fill_src(src->f16[e], e); }
            if (w1) { fill_wei1(w1->f16[e], e); }
            if (w2) { fill_wei2(w2->f16[e], e); }
        } else {
            if (src) { fill_src(src->f32[e], e); }
            if (w1) { fill_wei1(w1->f32[e], e); }
            if (w2) { fill_wei2(w2->f32[e], e); }
        }
    }
}
inline void fill_moe_tensors(int num_ops, bool is_bf16, TypedBuffers *src,
        TypedBuffers *w1, TypedBuffers *w2) {
    fill_moe_tensors(num_ops, bool_to_fp_dt(is_bf16), src, w1, w2);
}

// Per-expert-M canonical form.  The dispatcher accepts a per-expert
// Ms vector (lengths that may include M=0 inactive experts), so this
// version covers every test case.  The uniform-M overload below
// delegates here.
inline status_t run_legacy_2call_ref(const std::vector<int> &Ms, int K_in,
        int N_gate_up, int K_down, int H, data_type_t dt,
        grp_matmul_gated_act_t act_type, const std::vector<const void *> &src,
        const std::vector<const void *> &wei1,
        const std::vector<const void *> &wei2,
        const std::vector<void *> &d1_ref, const std::vector<void *> &d2_ref) {
    using namespace zendnnl::lowoha::matmul;
    const int num_ops = static_cast<int>(Ms.size());

    GemmVecs gv1;
    gv1.layout.assign(num_ops, 'r');
    gv1.transA.assign(num_ops, false);
    gv1.transB.assign(num_ops, false);
    gv1.is_wc.assign(num_ops, false);
    gv1.alpha.assign(num_ops, 1.0f);
    gv1.beta.assign(num_ops, 0.0f);
    gv1.Ms = Ms;
    gv1.Ns.assign(num_ops, N_gate_up);
    gv1.Ks.assign(num_ops, K_in);
    gv1.lda.assign(num_ops, K_in);
    gv1.ldb.assign(num_ops, N_gate_up);
    gv1.ldc.assign(num_ops, N_gate_up);

    GemmVecs gv2 = gv1;
    gv2.Ns.assign(num_ops, H);
    gv2.Ks.assign(num_ops, K_down);
    gv2.lda.assign(num_ops, N_gate_up); // Op2 reads d1_ref at gate+up stride.
    gv2.ldb.assign(num_ops, H);
    gv2.ldc.assign(num_ops, H);

    std::vector<const void *> no_bias(num_ops, nullptr);
    auto params = make_uniform_params(num_ops, dt);

    grp_matmul_gated_act_params act {};
    act.act = act_type;
    auto act_ptr = (act_type != grp_matmul_gated_act_t::none) ? &act : nullptr;

    auto pr1 = params;
    status_t s1 = group_matmul_direct(gv1.layout, gv1.transA, gv1.transB,
            gv1.Ms, gv1.Ns, gv1.Ks, gv1.alpha, src, gv1.lda, wei1, gv1.ldb,
            no_bias, gv1.beta, d1_ref, gv1.ldc, gv1.is_wc, pr1, nullptr,
            act_ptr);
    if (s1 != status_t::success) { return s1; }

    std::vector<const void *> srcs2(num_ops);
    for (int e = 0; e < num_ops; ++e) {
        srcs2[e] = d1_ref[e];
    }
    auto pr2 = params;
    return group_matmul_direct(gv2.layout, gv2.transA, gv2.transB, gv2.Ms,
            gv2.Ns, gv2.Ks, gv2.alpha, srcs2, gv2.lda, wei2, gv2.ldb, no_bias,
            gv2.beta, d2_ref, gv2.ldc, gv2.is_wc, pr2);
}

inline status_t run_legacy_2call_ref(int num_ops, int M, int K_in,
        int N_gate_up, int K_down, int H, data_type_t dt,
        grp_matmul_gated_act_t act_type, const std::vector<const void *> &src,
        const std::vector<const void *> &wei1,
        const std::vector<const void *> &wei2,
        const std::vector<void *> &d1_ref, const std::vector<void *> &d2_ref) {
    return run_legacy_2call_ref(std::vector<int>(num_ops, M), K_in, N_gate_up,
            K_down, H, dt, act_type, src, wei1, wei2, d1_ref, d2_ref);
}

// Legacy bool overloads.
inline status_t run_legacy_2call_ref(const std::vector<int> &Ms, int K_in,
        int N_gate_up, int K_down, int H, bool is_bf16,
        grp_matmul_gated_act_t act_type, const std::vector<const void *> &src,
        const std::vector<const void *> &wei1,
        const std::vector<const void *> &wei2,
        const std::vector<void *> &d1_ref, const std::vector<void *> &d2_ref) {
    return run_legacy_2call_ref(Ms, K_in, N_gate_up, K_down, H,
            bool_to_fp_dt(is_bf16), act_type, src, wei1, wei2, d1_ref, d2_ref);
}
inline status_t run_legacy_2call_ref(int num_ops, int M, int K_in,
        int N_gate_up, int K_down, int H, bool is_bf16,
        grp_matmul_gated_act_t act_type, const std::vector<const void *> &src,
        const std::vector<const void *> &wei1,
        const std::vector<const void *> &wei2,
        const std::vector<void *> &d1_ref, const std::vector<void *> &d2_ref) {
    return run_legacy_2call_ref(num_ops, M, K_in, N_gate_up, K_down, H,
            bool_to_fp_dt(is_bf16), act_type, src, wei1, wei2, d1_ref, d2_ref);
}

/// Row-scaled tolerance of an INT8 fused MoE on the ALGO 3 custom kernel or
/// N-tile flat parallel against an AOCL two-call reference whose Op2 source
/// is requantized per token or per group: twice the worst row error of the
/// INT8 fused tests in test_fused_moe.cpp (1.5% of the row's peak).  The GGML
/// N-tile scenarios in test_fused_moe_ggml.cpp measure under 0.5%.
constexpr float kInt8FusedActRowFrac = 0.03f;

/// Per-row tolerance check: each element of a row may differ from the
/// reference by `row_frac` of that row's largest reference magnitude.  For
/// an INT8 fused MoE whose Op1 output is rounded differently from the
/// two-call reference: the custom kernel's in-register activation rounds the
/// gated pair once in FP32 where the reference rounds it to BF16 first, and
/// the custom kernel's INT8 GEMM can land one BF16 ULP away from AOCL's.
/// W2's dynamic requantization turns either into an error scaled to the row,
/// not to each element.  M=0 experts are skipped.
template <typename Label>
inline void verify_per_expert_2d_row_scaled(const TypedBuffers &got,
        size_t got_row_stride, const TypedBuffers &ref, size_t ref_row_stride,
        const std::vector<int> &Ms, int N, data_type_t fp, float row_frac,
        Label &&label) {
    float worst = 0.0f;
    for (int e = 0; e < (int)Ms.size(); ++e) {
        for (int r = 0; r < Ms[e]; ++r) {
            float peak = 0.0f;
            for (int c = 0; c < N; ++c)
                peak = std::max(peak,
                        std::abs(
                                ref.at(e, (size_t)r * ref_row_stride + c, fp)));
            for (int c = 0; c < N; ++c) {
                const float g = got.at(e, (size_t)r * got_row_stride + c, fp);
                const float f = ref.at(e, (size_t)r * ref_row_stride + c, fp);
                if (peak > 0.0f)
                    worst = std::max(worst, std::abs(g - f) / peak);
                ASSERT_NEAR(g, f, static_cast<double>(peak) * row_frac)
                        << label << " e=" << e << " M_e=" << Ms[e] << " r=" << r
                        << " c=" << c;
            }
        }
    }
    ::testing::Test::RecordProperty("worst_row_frac", std::to_string(worst));
}

// Per-expert × per-row × per-col tolerance check.  `got_row_stride`
// and `ref_row_stride` let the caller compare buffers with different
// row strides (e.g. in-place src reuse stride-K vs reference stride-H).
// Per-expert-M form skips M=0 experts (Op2 doesn't write that slot).
template <typename Label>
inline void verify_per_expert_2d(const TypedBuffers &got, size_t got_row_stride,
        const TypedBuffers &ref, size_t ref_row_stride,
        const std::vector<int> &Ms, int N, data_type_t fp, Tol tol,
        Label &&label) {
    for (int e = 0; e < (int)Ms.size(); ++e) {
        const int M_e = Ms[e];
        if (M_e == 0) { continue; }
        for (int r = 0; r < M_e; ++r) {
            for (int c = 0; c < N; ++c) {
                const float g = got.at(e, (size_t)r * got_row_stride + c, fp);
                const float f = ref.at(e, (size_t)r * ref_row_stride + c, fp);
                ASSERT_NEAR(g, f, std::abs(f) * tol.rel + tol.abs)
                        << label << " e=" << e << " M_e=" << M_e << " r=" << r
                        << " c=" << c;
            }
        }
    }
}

template <typename Label>
inline void verify_per_expert_2d(const TypedBuffers &got, size_t got_row_stride,
        const TypedBuffers &ref, size_t ref_row_stride, int num_ops, int M,
        int N, data_type_t fp, Tol tol, Label &&label) {
    verify_per_expert_2d(got, got_row_stride, ref, ref_row_stride,
            std::vector<int>(num_ops, M), N, fp, tol,
            std::forward<Label>(label));
}

// Legacy bool overloads.
template <typename Label>
inline void verify_per_expert_2d(const TypedBuffers &got, size_t got_row_stride,
        const TypedBuffers &ref, size_t ref_row_stride,
        const std::vector<int> &Ms, int N, bool is_bf16, Tol tol,
        Label &&label) {
    verify_per_expert_2d(got, got_row_stride, ref, ref_row_stride, Ms, N,
            bool_to_fp_dt(is_bf16), tol, std::forward<Label>(label));
}
template <typename Label>
inline void verify_per_expert_2d(const TypedBuffers &got, size_t got_row_stride,
        const TypedBuffers &ref, size_t ref_row_stride, int num_ops, int M,
        int N, bool is_bf16, Tol tol, Label &&label) {
    verify_per_expert_2d(got, got_row_stride, ref, ref_row_stride, num_ops, M,
            N, bool_to_fp_dt(is_bf16), tol, std::forward<Label>(label));
}

} // namespace moe_test_utils

#endif // ZENDNNL_GTESTS_MOE_TEST_UTILS_HPP
