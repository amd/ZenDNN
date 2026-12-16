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

/// @file test_grouped.cpp
/// @brief N-tile flat parallel on grouped `group_matmul_direct` calls: each
/// expert type, activation, fused down projection and weighted reduce against
/// the AUTO path; the phases it serves; the calls it refuses; its packs.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "common/float16.hpp"
#include "common/zendnnl_global.hpp"
#include "lowoha_operators/matmul/ggml_weight_unpack.hpp"
#include "lowoha_operators/matmul/group_matmul/common/group_matmul_parallel_common.hpp"
#include "lowoha_operators/matmul/group_matmul/common/grp_matmul_constants.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/ntile_flat_parallel.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/ntile_flat_parallel_config.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/pack/nr32_pack.hpp"
#include "lowoha_operators/matmul/lowoha_common.hpp"
#include "lowoha_operators/matmul/lowoha_matmul.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_pack.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_weight_cache.hpp"
#include "lowoha_operators/reorder/lowoha_reorder.hpp"
#include "matmul_native/native_brgemm_test_utils.hpp"
#include "moe_test_utils.hpp"

void reset_grp_matmul_caches();

namespace {

namespace mm = zendnnl::lowoha::matmul;
using data_type_t = zendnnl::common::data_type_t;
using status_t = zendnnl::error_handling::status_t;
using act_t = mm::grp_matmul_gated_act_t;
using moe_test_utils::AlgoEnvGuard;
using moe_test_utils::AutoDecodeAlgoOverride;
using moe_test_utils::AutoPromptAlgoOverride;
using moe_test_utils::ExecutionPathCaptureGuard;
using zendnnl::common::float16_t;

uint16_t to_bf16(const float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

float from_bf16(const uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bool fp16_host() {
    return zendnnl::common::zendnnl_platform_info().get_avx512_f16_status();
}

/// One grouped call: its experts' type and shapes and what it carries.
struct grouped_case {
    data_type_t wei = data_type_t::bf16;
    /// DA8W8 with the caller's s8 rows instead of bf16 rows.
    bool src_s8 = false;
    /// Quantized weights with bf16 rows: quantize them per token (else the
    /// call is weight-only).
    bool dynamic_quant = true;
    /// f32 rows, as llama.cpp gives them, in place of bf16 ones: the bf16
    /// rows' values before their rounding.
    bool f32_src = false;
    act_t act = act_t::silu_and_mul;
    bool trans = false;
    bool bias = false;
    std::vector<int> M {3, 0, 5, 1};
    int K = 192;
    int N = 256;
    /// Weights per scale group along K: s4 weights, and s8 weights with
    /// `s8_groups`.
    int group = 64;
    bool s8_groups = false;
    /// Source scales per (row, weight group) rather than per row.
    bool src_groups = false;
    bool fused = false;
    int N_down = 160;
    /// Op1 into the library's rows (fused calls only).
    bool op1_internal = false;
    /// Op2 into the caller's source rows (fused calls only).
    bool op2_internal = false;
    /// Tokens of a weighted reduce of the final rows, each routed to `topk`
    /// operations (which sets M); 0 for none.
    int tokens = 0;
    int topk = 2;
    /// Op1's output stride; 0 for N.
    int ldc = 0;
    std::vector<mm::matmul_post_op> post_ops;
    /// Every operation's `matmul_params::weight_cache_type`.
    int weight_cache = 1;
    /// Multiplies the source values and the quantized weights' scales.
    float magnitude = 1.0f;
    /// The call's team size; 0 for the default.
    int threads = 0;
    /// The call's outputs (Op1's, Op2's and the reduce's) are f32.
    bool f32_out = false;
    /// Operation i's destination scale, `dst_scale * (1 + i / 4)` (none at
    /// 0), and zero point, `dst_zp + i` (none at 0), which its Op1 takes;
    /// operation `dst_skip` has neither.  The scales are bf16 with
    /// `dst_bf16` (they hold the values exactly).
    float dst_scale = 0.0f;
    int dst_zp = 0;
    int dst_skip = -1;
    bool dst_bf16 = false;
};

/// Operation i's destination scale (0 for none) and zero point in `c`.
float dst_scale_of(const grouped_case &c, const int i) {
    if (i == c.dst_skip) return 0.0f;
    return c.dst_scale * (1.0f + 0.25f * static_cast<float>(i));
}
int32_t dst_zp_of(const grouped_case &c, const int i) {
    return c.dst_zp != 0 && i != c.dst_skip ? c.dst_zp + i : 0;
}

bool gated(const act_t act) {
    return act != act_t::none;
}

/// The weights' scale group size, 0 for one scale per column.
int weight_group(const grouped_case &c) {
    return c.wei == data_type_t::s4 || c.s8_groups ? c.group : 0;
}

/// Source scales per row of an operation.
int source_groups(const grouped_case &c) {
    return c.src_groups ? c.K / c.group : 1;
}

/// The type of the call's 16-bit source rows and biases.
data_type_t row_type(const grouped_case &c) {
    return c.wei == data_type_t::f16 ? data_type_t::f16 : data_type_t::bf16;
}

/// The call's output type.
data_type_t out_type(const grouped_case &c) {
    return c.f32_out ? data_type_t::f32 : row_type(c);
}

bool quantized(const grouped_case &c) {
    return c.wei == data_type_t::s8 || c.wei == data_type_t::s4;
}

/// An expert weight `[K, N]` (`[N, K]` when `trans`) with its scales.
struct weight_t {
    std::vector<uint8_t> data;
    std::vector<float> scale;
};

weight_t make_weight(std::mt19937 &rng, const data_type_t wei, const int K,
        const int N, const bool trans, const int group, const float magnitude) {
    weight_t w;
    const auto at = [&](const int k, const int n) {
        return trans ? static_cast<size_t>(n) * K + k
                     : static_cast<size_t>(k) * N + n;
    };
    std::uniform_real_distribution<float> real(-0.25f, 0.25f);
    if (wei == data_type_t::bf16 || wei == data_type_t::f16) {
        w.data.resize(static_cast<size_t>(K) * N * 2);
        auto *p = reinterpret_cast<uint16_t *>(w.data.data());
        for (int k = 0; k < K; ++k)
            for (int n = 0; n < N; ++n)
                p[at(k, n)] = wei == data_type_t::bf16
                        ? to_bf16(real(rng))
                        : float16_t::f32_to_f16_val(real(rng));
        return w;
    }
    std::uniform_real_distribution<float> scale(
            0.004f * magnitude, 0.012f * magnitude);
    if (wei == data_type_t::s8) {
        std::uniform_int_distribution<int> q(-127, 127);
        w.data.resize(static_cast<size_t>(K) * N);
        for (int k = 0; k < K; ++k)
            for (int n = 0; n < N; ++n)
                w.data[at(k, n)] = static_cast<uint8_t>(q(rng));
        w.scale.resize(static_cast<size_t>(group > 0 ? K / group : 1) * N);
        for (float &s : w.scale)
            s = scale(rng);
        return w;
    }
    std::uniform_int_distribution<int> q(-8, 7);
    w.data.assign(static_cast<size_t>(K) * N / 2, 0);
    for (int k = 0; k < K; ++k) {
        for (int n = 0; n < N; ++n) {
            const size_t i = at(k, n);
            const uint8_t v = static_cast<uint8_t>(q(rng) & 0xF);
            w.data[i / 2] |= (i % 2 == 0) ? v : static_cast<uint8_t>(v << 4);
        }
    }
    w.scale.resize(static_cast<size_t>(K / group) * N);
    for (float &s : w.scale)
        s = 4.0f * scale(rng);
    return w;
}

/// A bias row of `n` values in the call's output type.
std::vector<uint8_t> make_bias(
        std::mt19937 &rng, const data_type_t dt, const int n) {
    std::uniform_real_distribution<float> real(-0.5f, 0.5f);
    std::vector<uint8_t> b(static_cast<size_t>(n) * 2);
    auto *p = reinterpret_cast<uint16_t *>(b.data());
    for (int i = 0; i < n; ++i)
        p[i] = dt == data_type_t::f16 ? float16_t::f32_to_f16_val(real(rng))
                                      : to_bf16(real(rng));
    return b;
}

/// A grouped call's inputs, one entry per expert.
struct grouped_inputs {
    std::vector<int> M;
    int lda = 0;
    std::vector<std::vector<uint8_t>> src;
    /// One scale per row: the caller's for s8 rows, else written by the call.
    std::vector<std::vector<float>> src_scale;
    std::vector<weight_t> w13, w2;
    std::vector<std::vector<uint8_t>> bias13, bias2;
    /// Per (token, slot): the expert and its row.
    std::vector<std::pair<int, int>> slots;
    std::vector<float> topk_weights;
};

grouped_inputs make_inputs(const grouped_case &c, const unsigned seed = 7) {
    std::mt19937 rng(seed);
    grouped_inputs in;
    in.M = c.M;
    const int n = static_cast<int>(c.M.size());
    if (c.tokens > 0) {
        std::fill(in.M.begin(), in.M.end(), 0);
        std::uniform_real_distribution<float> w(0.1f, 1.0f);
        for (int t = 0; t < c.tokens; ++t) {
            for (int k = 0; k < c.topk; ++k) {
                const int e = (t + 2 * k) % n;
                in.slots.push_back({e, in.M[e]++});
                in.topk_weights.push_back(w(rng));
            }
        }
    }
    in.lda = std::max(c.K, c.op2_internal ? c.N_down : 0) + 8;
    const data_type_t dt = row_type(c);
    std::uniform_real_distribution<float> real(-c.magnitude, c.magnitude);
    std::uniform_int_distribution<int> q(-127, 127);
    std::uniform_real_distribution<float> row_scale(0.005f, 0.02f);
    const int K2 = gated(c.act) ? c.N / 2 : c.N;
    for (int e = 0; e < n; ++e) {
        const size_t elems = static_cast<size_t>(in.M[e]) * in.lda;
        in.src_scale.emplace_back(
                static_cast<size_t>(std::max(in.M[e], 1)) * source_groups(c));
        if (c.src_s8) {
            in.src.emplace_back(elems);
            for (uint8_t &v : in.src.back())
                v = static_cast<uint8_t>(q(rng));
            for (float &s : in.src_scale.back())
                s = row_scale(rng);
        } else if (c.f32_src) {
            in.src.emplace_back(elems * 4);
            auto *p = reinterpret_cast<float *>(in.src.back().data());
            for (size_t i = 0; i < elems; ++i)
                p[i] = real(rng);
        } else {
            in.src.emplace_back(elems * 2);
            auto *p = reinterpret_cast<uint16_t *>(in.src.back().data());
            for (size_t i = 0; i < elems; ++i)
                p[i] = dt == data_type_t::f16
                        ? float16_t::f32_to_f16_val(real(rng))
                        : to_bf16(real(rng));
        }
        in.w13.push_back(make_weight(
                rng, c.wei, c.K, c.N, c.trans, weight_group(c), c.magnitude));
        in.bias13.push_back(make_bias(rng, dt, c.N));
        if (c.fused) {
            in.w2.push_back(make_weight(rng, c.wei, K2, c.N_down, c.trans,
                    weight_group(c), c.magnitude));
            in.bias2.push_back(make_bias(rng, dt, c.N_down));
        }
    }
    return in;
}

/// What a call wrote: each operation's final rows (the columns Op1's
/// activation produced, or Op2's), then the reduce's rows.
struct grouped_result {
    status_t status = status_t::failure;
    std::string path;
    std::vector<float> values;
    /// The source scales a call that quantizes its rows wrote.
    std::vector<float> src_scales;
    /// A fused call's Op1 rows when they go to the caller's `dst`.
    std::vector<float> op1;
};

/// A grouped call's arguments, for a test to edit before the call.
struct call_args {
    std::vector<char> &layout;
    std::vector<bool> &transA, &transB, &wconst;
    std::vector<int> &M, &N, &K, &lda, &ldb, &ldc;
    std::vector<float> &alpha, &beta;
    std::vector<const void *> &src, &weight, &bias;
    std::vector<void *> &dst;
    std::vector<mm::matmul_params> &params;
    mm::grp_matmul_fused_moe_params &fused;
    /// Call N-tile flat parallel's grouped executor itself rather than the
    /// public API.
    bool &direct;
};

/// Sets a test hook for a scope.
template <typename T>
struct hook_pin {
    std::atomic<T> &hook;
    const T prev;
    hook_pin(std::atomic<T> &h, const T value)
        : hook(h), prev(h.exchange(value)) {}
    ~hook_pin() { hook.store(prev); }
    hook_pin(const hook_pin &) = delete;
    hook_pin &operator=(const hook_pin &) = delete;
};

/// Runs `c` on `in` under the current ALGO settings.  Operation i is expert
/// `order[i]` (every expert in turn when empty); operations from `active` on
/// are the call's prepack extras.  With `bare_extras`, the extras come as
/// frameworks pass them: their weights alone, without `params`, input-side
/// arguments or down scales.
grouped_result run(const grouped_case &c, const grouped_inputs &in,
        std::vector<int> order = {}, int active = -1,
        const bool bare_extras = false,
        const std::function<void(call_args &)> &mutate = {}) {
    if (order.empty()) {
        order.resize(in.M.size());
        std::iota(order.begin(), order.end(), 0);
    }
    const int all = static_cast<int>(order.size());
    const int n = active < 0 ? all : active;
    const data_type_t dt = out_type(c);
    const size_t oes = c.f32_out ? 4 : 2;
    const int out13 = gated(c.act) ? c.N / 2 : c.N;
    const int ldc = c.ldc > 0 ? c.ldc : c.N;
    const int D = c.fused ? c.N_down : out13;
    const int K2 = out13;
    const bool dynamic = quantized(c) && !c.src_s8 && c.dynamic_quant;

    std::vector<std::vector<uint8_t>> src(n), dst(n), dst_down(n);
    std::vector<std::vector<float>> src_scale(n);
    std::vector<char> layout(all, 'r');
    std::vector<bool> transA(all, false), transB(all, c.trans),
            wconst(all, true);
    std::vector<int> Mv(all, 0), Nv(all, c.N), Kv(all, c.K), lda(all, in.lda),
            ldb(all, c.trans ? c.K : c.N), ldcv(all, ldc);
    std::vector<float> alpha(all, 1.0f), beta(all, 0.0f);
    std::vector<const void *> srcv(all, nullptr), wei(all, nullptr),
            bias(all, nullptr);
    std::vector<void *> dstv;
    std::vector<mm::matmul_params> params(all);
    std::vector<float> dst_scales(all);
    std::vector<uint16_t> dst_scales_bf16(all);
    std::vector<int32_t> dst_zps(all);
    for (int i = 0; i < all; ++i) {
        const int e = order[i];
        if (i < n) {
            Mv[i] = in.M[e];
            src[i] = in.src[e];
            src_scale[i] = in.src_scale[e];
            srcv[i] = src[i].data();
        }
        wei[i] = in.w13[e].data.data();
        if (c.bias && i < n) bias[i] = in.bias13[e].data();
        mm::matmul_params &p = params[i];
        p.dtypes.wei = c.wei;
        p.dtypes.dst = dt;
        p.dtypes.src = c.src_s8 ? data_type_t::s8
                : c.f32_src     ? data_type_t::f32
                : quantized(c)  ? data_type_t::bf16
                                : c.wei;
        p.dtypes.bias = c.bias ? row_type(c) : data_type_t::none;
        p.weight_cache_type = c.weight_cache;
        p.num_threads = c.threads;
        p.postop_ = c.post_ops;
        if (quantized(c)) {
            p.dtypes.compute
                    = dynamic || c.src_s8 ? data_type_t::s8 : data_type_t::bf16;
            p.dynamic_quant = dynamic;
            p.quant_params.wei_scale.buff = in.w13[e].scale.data();
            p.quant_params.wei_scale.dt = data_type_t::f32;
            p.quant_params.wei_scale.dims = weight_group(c) > 0
                    ? std::vector<int64_t> {c.K / c.group, c.N}
                    : std::vector<int64_t> {1, c.N};
            if (i < n && (dynamic || c.src_s8)) {
                p.quant_params.src_scale.buff = src_scale[i].data();
                p.quant_params.src_scale.dt = data_type_t::f32;
                p.quant_params.src_scale.dims
                        = {std::max(in.M[e], 1), source_groups(c)};
            }
        }
        if (dst_scale_of(c, i) != 0.0f && i < n) {
            dst_scales[i] = dst_scale_of(c, i);
            dst_scales_bf16[i] = to_bf16(dst_scales[i]);
            p.quant_params.dst_scale.buff = c.dst_bf16
                    ? static_cast<const void *>(&dst_scales_bf16[i])
                    : &dst_scales[i];
            p.quant_params.dst_scale.dt
                    = c.dst_bf16 ? data_type_t::bf16 : data_type_t::f32;
            p.quant_params.dst_scale.dims = {1};
            if (c.dst_zp != 0) {
                dst_zps[i] = dst_zp_of(c, i);
                p.quant_params.dst_zp.buff = &dst_zps[i];
                p.quant_params.dst_zp.dt = data_type_t::s32;
                p.quant_params.dst_zp.dims = {1};
            }
        }
    }
    if (n < all) {
        params[0].active_matmul = static_cast<uint32_t>(n);
        params[0].total_matmul = static_cast<uint32_t>(all);
    }
    if (c.op1_internal) {
        ldcv.clear();
    } else {
        // A row even without rows: callers pass every operation a buffer.
        for (int i = 0; i < n; ++i) {
            dst[i].assign(
                    static_cast<size_t>(std::max(Mv[i], 1)) * ldc * oes, 0xFF);
            dstv.push_back(dst[i].data());
        }
    }

    mm::grp_matmul_fused_moe_params fused;
    if (c.fused) {
        const std::vector<int64_t> down_dims = weight_group(c) > 0
                ? std::vector<int64_t> {K2 / c.group, c.N_down}
                : std::vector<int64_t> {1, c.N_down};
        for (int i = 0; i < all; ++i) {
            const int e = order[i];
            fused.down_weight.push_back(in.w2[e].data.data());
            fused.N_down.push_back(c.N_down);
            fused.ldb_down.push_back(c.trans ? K2 : c.N_down);
            fused.bias_down.push_back(
                    c.bias && i < n ? in.bias2[e].data() : nullptr);
            if (quantized(c)) {
                mm::grp_matmul_fused_moe_params::down_weight_quant_t s;
                s.buff = in.w2[e].scale.data();
                s.dt = data_type_t::f32;
                s.dims = down_dims;
                fused.down_scale.push_back(s);
            }
        }
        fused.bias_dt_down = c.bias ? row_type(c) : data_type_t::none;
        if (!c.op2_internal) {
            for (int i = 0; i < n; ++i) {
                dst_down[i].assign(static_cast<size_t>(std::max(Mv[i], 1))
                                * c.N_down * oes,
                        0xFF);
                fused.dst_down.push_back(dst_down[i].data());
                fused.ldc_down.push_back(c.N_down);
            }
        }
    }

    // Row j of operation i's final output.
    const auto final_row = [&](const int i, const int j) -> uint8_t * {
        if (!c.fused) {
            return dst[i].data() + static_cast<size_t>(j) * ldc * oes;
        }
        if (c.op2_internal) {
            return src[i].data() + static_cast<size_t>(j) * in.lda * oes;
        }
        return dst_down[i].data() + static_cast<size_t>(j) * c.N_down * oes;
    };
    mm::group_matmul_moe_postop_params reduce;
    std::vector<const void *> row_ptrs;
    std::vector<uint8_t> reduced;
    if (c.tokens > 0) {
        for (const auto &slot : in.slots)
            row_ptrs.push_back(final_row(slot.first, slot.second));
        reduced.assign(static_cast<size_t>(c.tokens) * D * oes, 0xFF);
        reduce.num_tokens = c.tokens;
        reduce.topk = c.topk;
        reduce.output = reduced.data();
        reduce.ldc_output = D;
        reduce.topk_weights = in.topk_weights.data();
        reduce.row_ptrs = row_ptrs.data();
    }
    mm::grp_matmul_gated_act_params act;
    act.act = c.act;

    bool direct = false;
    if (mutate) {
        call_args args {layout, transA, transB, wconst, Mv, Nv, Kv, lda, ldb,
                ldcv, alpha, beta, srcv, wei, bias, dstv, params, fused,
                direct};
        mutate(args);
    }
    if (bare_extras) {
        layout.resize(n);
        transA.resize(n);
        Mv.resize(n);
        alpha.resize(n);
        beta.resize(n);
        srcv.resize(n);
        lda.resize(n);
        bias.resize(n);
        if (!ldcv.empty()) ldcv.resize(n);
        params.resize(n);
        if (c.fused && quantized(c)) fused.down_scale.resize(n);
    }
    grouped_result r;
    {
        ExecutionPathCaptureGuard capture;
        r.status = direct
                ? mm::ntile_flat_parallel::execute_grouped(Mv.size(), layout,
                          transA, transB, Mv, Nv, Kv, alpha, srcv, lda, wei,
                          ldb, bias, beta, dstv, ldcv, wconst, params, act.act,
                          c.fused ? &fused : nullptr,
                          c.tokens > 0 ? &reduce : nullptr, 1,
                          mm::ntile_flat_parallel::flush_count())
                : mm::group_matmul_direct(layout, transA, transB, Mv, Nv, Kv,
                          alpha, srcv, lda, wei, ldb, bias, beta, dstv, ldcv,
                          wconst, params, c.tokens > 0 ? &reduce : nullptr,
                          &act, c.fused ? &fused : nullptr);
        const char *path
                = mm::test_api::s_last_group_matmul_direct_execution_path.load(
                        std::memory_order_relaxed);
        r.path = path != nullptr ? path : "";
    }
    if (dynamic) {
        for (int i = 0; i < n; ++i) {
            r.src_scales.insert(r.src_scales.end(), src_scale[i].begin(),
                    src_scale[i].begin()
                            + static_cast<size_t>(Mv[i]) * source_groups(c));
        }
    }
    // Element d of an output row.
    const auto value = [&](const uint8_t *row, const size_t d) {
        if (dt == data_type_t::f32) {
            float v;
            std::memcpy(&v, row + d * 4, sizeof(v));
            return v;
        }
        uint16_t v;
        std::memcpy(&v, row + d * 2, sizeof(v));
        return dt == data_type_t::f16 ? float16_t::f16_to_f32_val(v)
                                      : from_bf16(v);
    };
    for (int i = 0; c.fused && !c.op1_internal && i < n; ++i) {
        for (int j = 0; j < Mv[i]; ++j) {
            const uint8_t *row
                    = dst[i].data() + static_cast<size_t>(j) * ldc * oes;
            for (int d = 0; d < out13; ++d)
                r.op1.push_back(value(row, d));
        }
    }
    for (int i = 0; i < n; ++i) {
        if (c.op1_internal && !c.fused) break;
        for (int j = 0; j < Mv[i]; ++j) {
            const uint8_t *row = final_row(i, j);
            for (int d = 0; d < D; ++d)
                r.values.push_back(value(row, d));
        }
    }
    for (size_t i = 0; i < reduced.size() / oes; ++i)
        r.values.push_back(value(reduced.data(), i));
    return r;
}

/// `got` is `want` within `tol` of `want`'s largest magnitude.
void expect_close(const grouped_result &got, const grouped_result &want,
        const double tol) {
    ASSERT_FALSE(want.values.empty());
    ASSERT_EQ(got.values.size(), want.values.size());
    double peak = 0.0, worst = 0.0;
    size_t at = 0;
    for (size_t i = 0; i < want.values.size(); ++i) {
        peak = std::max(peak, std::fabs(static_cast<double>(want.values[i])));
        const double err = std::fabs(
                static_cast<double>(got.values[i]) - want.values[i]);
        if (!(err <= worst)) {
            worst = std::isnan(err) ? INFINITY : err;
            at = i;
        }
    }
    EXPECT_LE(worst, tol * std::max(peak, 1e-3))
            << "value " << at << ": " << got.values[at] << " vs "
            << want.values[at] << " (peak " << peak << ")";
}

std::string activation_label(const act_t act) {
    switch (act) {
        case act_t::silu_and_mul: return "silu";
        case act_t::gelu_and_mul: return "gelu";
        case act_t::swiglu_oai_mul: return "swiglu_oai";
        default: return "none";
    }
}

/// Runs `c` under N-tile flat parallel and under AUTO, or the ALGO `reference`
/// names, and compares them.  FP16 needs AVX-512-FP16, without which the case
/// passes untested.
void check_against_auto(const grouped_case &c, const int reference = 0) {
    if (c.wei == data_type_t::f16 && !fp16_host()) return;
    const grouped_inputs in = make_inputs(c);
    reset_grp_matmul_caches();
    grouped_result requested;
    {
        AlgoEnvGuard pin(4);
        requested = run(c, in);
    }
    ASSERT_EQ(requested.status, status_t::success);
    EXPECT_EQ(requested.path, "ntile_flat_parallel");
    reset_grp_matmul_caches();
    grouped_result automatic;
    {
        AlgoEnvGuard pin(reference);
        automatic = run(c, in);
    }
    ASSERT_EQ(automatic.status, status_t::success);
    EXPECT_NE(automatic.path, "ntile_flat_parallel");
    // AUTO applies the activation to rows already rounded to bf16, so a
    // fused quantized call quantizes a slightly different intermediate.
    const bool requantized = c.fused && quantized(c);
    const double tol = c.wei == data_type_t::f16 || requantized ? 0.03 : 0.02;
    expect_close(requested, automatic, tol);
    if (!automatic.op1.empty()) {
        // Op1's rows in the caller's `dst` are AUTO's too.
        grouped_result got, want;
        got.values = requested.op1;
        want.values = automatic.op1;
        expect_close(got, want, 0.02);
    }
    // Rows the call quantizes get the scales AUTO gives them, per row or per
    // (row, group).
    ASSERT_EQ(requested.src_scales.size(), automatic.src_scales.size());
    for (size_t i = 0; i < requested.src_scales.size(); ++i) {
        EXPECT_NEAR(requested.src_scales[i], automatic.src_scales[i],
                1e-6f * std::fabs(automatic.src_scales[i]))
                << "source scale " << i;
    }
    reset_grp_matmul_caches();
}

struct type_case {
    data_type_t wei;
    bool src_s8;
    const char *name;
};

const type_case kTypes[] = {
        {data_type_t::bf16, false, "bf16"},
        {data_type_t::f16, false, "f16"},
        {data_type_t::s8, false, "da8w8"},
        {data_type_t::s8, true, "da8w8_s8_rows"},
        {data_type_t::s4, false, "w4a8"},
};

grouped_case case_of(const type_case &t) {
    grouped_case c;
    c.wei = t.wei;
    c.src_s8 = t.src_s8;
    return c;
}

/// Pins what these tests assume of the process, whatever its environment
/// sets: weight cache mode 1 and no phase setting.
class NTileFlatParallelGrouped : public ::testing::Test {
protected:
    zendnnl::common::matmul_config_t &config_
            = zendnnl::common::matmul_config_t::instance();
    const int32_t mode_ = config_.get_weight_cache();
    AutoDecodeAlgoOverride decode_ {7};
    AutoPromptAlgoOverride prompt_ {7};
    NTileFlatParallelGrouped() { config_.set_weight_cache(1); }
    ~NTileFlatParallelGrouped() override { config_.set_weight_cache(mode_); }
};

TEST_F(NTileFlatParallelGrouped, MatchesAutoForEachTypeAndActivation) {
    for (const type_case &t : kTypes) {
        for (const act_t act : {act_t::none, act_t::silu_and_mul,
                     act_t::gelu_and_mul, act_t::swiglu_oai_mul}) {
            for (const bool trans : {false, true}) {
                if (t.wei == data_type_t::s4 && trans) continue;
                SCOPED_TRACE(std::string(t.name) + " " + activation_label(act)
                        + (trans ? " trans" : ""));
                grouped_case c = case_of(t);
                c.act = act;
                c.trans = trans;
                ASSERT_NO_FATAL_FAILURE(check_against_auto(c));
            }
        }
    }
}

// An f32 output, Op1's alone, Op1's and the fused Op2's (Op1's rows the
// caller's or the library's), or the weighted reduce's of Op1's or Op2's
// rows, in decode and prompt calls of every type: N-tile flat parallel stores
// its kernels' f32 results, and requantizes or converts Op1's f32 rows for
// Op2, and matches AUTO.  AUTO leaves a fused BF16 call's f32 Op2 output
// unwritten, so there N-tile flat parallel's f32 output is checked against
// its BF16 output, from the same Op2 source rows: they differ by the BF16
// rounding of the result.  AUTO keeps Op1's rows itself only where they are
// the source's type (or the source is s8 rows), so a call that leaves them to
// the library writes what the call into the caller's rows writes.
TEST_F(NTileFlatParallelGrouped, MatchesAutoWithAnF32Output) {
    struct form_t {
        const char *name;
        bool fused, op1_internal, reduced;
    };
    const form_t forms[]
            = {{"plain", false, false, false}, {"fused", true, false, false},
                    {"fused, Op1 in the library's rows", true, true, false},
                    {"reduced", false, false, true},
                    {"fused and reduced", true, false, true}};
    const auto requested = [](const grouped_case &c, const grouped_inputs &in) {
        AlgoEnvGuard pin(4);
        reset_grp_matmul_caches();
        const grouped_result r = run(c, in);
        EXPECT_EQ(r.status, status_t::success);
        EXPECT_EQ(r.path, "ntile_flat_parallel");
        return r;
    };
    for (const type_case &t : kTypes) {
        if (t.wei == data_type_t::f16 && !fp16_host()) continue;
        for (const act_t act : {act_t::none, act_t::silu_and_mul}) {
            for (const bool prompt : {false, true}) {
                for (const form_t &form : forms) {
                    SCOPED_TRACE(std::string(t.name) + " "
                            + activation_label(act) + " " + form.name
                            + (prompt ? " prompt" : " decode"));
                    grouped_case c = case_of(t);
                    c.act = act;
                    c.f32_out = true;
                    c.bias = true;
                    if (prompt) c.M = {40, 70, 0, 33};
                    c.fused = form.fused;
                    c.op1_internal = form.op1_internal;
                    if (form.reduced) {
                        // Each operation gets tokens * topk / 4 rows.
                        c.tokens = prompt ? 150 : 4;
                        c.topk = 2;
                    }
                    const grouped_inputs in = make_inputs(c);
                    ASSERT_EQ(mm::classify_grp_matmul_phase(*std::max_element(
                                      in.M.begin(), in.M.end()))
                                    == mm::grp_matmul_phase::prompt,
                            prompt);
                    if (c.op1_internal) {
                        grouped_case into_callers = c;
                        into_callers.op1_internal = false;
                        const grouped_result got = requested(c, in);
                        const grouped_result want = requested(into_callers, in);
                        ASSERT_FALSE(want.values.empty());
                        EXPECT_EQ(got.values, want.values);
                        continue;
                    }
                    if (!(c.fused && t.wei == data_type_t::bf16)) {
                        ASSERT_NO_FATAL_FAILURE(check_against_auto(c));
                        continue;
                    }
                    grouped_case bf16 = c;
                    bf16.f32_out = false;
                    expect_close(requested(c, in), requested(bf16, in), 0.01);
                }
            }
        }
    }
}

TEST_F(NTileFlatParallelGrouped, MatchesAutoWithBiasAndPromptRows) {
    for (const type_case &t : kTypes) {
        SCOPED_TRACE(t.name);
        grouped_case c = case_of(t);
        c.bias = true;
        c.M = {70, 3, 0, 129};
        ASSERT_NO_FATAL_FAILURE(check_against_auto(c));
    }
}

TEST_F(NTileFlatParallelGrouped, FusedMatchesAutoInEveryOutputMode) {
    for (const type_case &t : kTypes) {
        // 0: the caller's rows for both outputs; 1: the library's Op1 rows;
        // 2: the library's Op1 rows and Op2 into the source rows.
        for (const int mode : {0, 1, 2}) {
            for (const act_t act : {act_t::none, act_t::silu_and_mul,
                         act_t::gelu_and_mul, act_t::swiglu_oai_mul}) {
                if (mode == 2 && t.src_s8) continue;
                SCOPED_TRACE(std::string(t.name) + " mode "
                        + std::to_string(mode) + " " + activation_label(act));
                grouped_case c = case_of(t);
                c.fused = true;
                c.bias = true;
                c.act = act;
                c.op1_internal = mode >= 1;
                c.op2_internal = mode == 2;
                ASSERT_NO_FATAL_FAILURE(check_against_auto(c));
                // Prompt-shaped rows: an operation's rows past its first.
                c.M = {70, 3, 0, 129};
                ASSERT_NO_FATAL_FAILURE(check_against_auto(c));
            }
        }
    }
}

TEST_F(NTileFlatParallelGrouped, WeightedReduceMatchesAuto) {
    for (const type_case &t : kTypes) {
        for (const bool fused : {false, true}) {
            SCOPED_TRACE(std::string(t.name) + (fused ? " fused" : ""));
            grouped_case c = case_of(t);
            c.fused = fused;
            c.M.assign(6, 0);
            c.tokens = 9;
            c.topk = 3;
            ASSERT_NO_FATAL_FAILURE(check_against_auto(c));
        }
    }
}

// Per-group weight scales on s8 and s4, against one source scale per row and
// one per (row, weight group), plain and fused, with 16-bit and f32 outputs.
// W13 has 6 groups and W2 4, in which a fused call quantizes Op1's bf16 or
// f32 rows.
TEST_F(NTileFlatParallelGrouped, MatchesAutoWithScaleGroups) {
    for (const type_case &t : kTypes) {
        if (t.wei != data_type_t::s8 && t.wei != data_type_t::s4) continue;
        for (const bool src_groups : {false, true}) {
            for (const bool fused : {false, true}) {
                for (const bool f32_out : {false, true}) {
                    SCOPED_TRACE(std::string(t.name)
                            + (src_groups ? " source groups" : " source rows")
                            + (fused ? " fused" : "")
                            + (f32_out ? " f32" : ""));
                    grouped_case c = case_of(t);
                    c.s8_groups = true;
                    c.src_groups = src_groups;
                    c.group = 32;
                    c.fused = fused;
                    c.bias = true;
                    c.f32_out = f32_out;
                    ASSERT_NO_FATAL_FAILURE(check_against_auto(c));
                }
            }
        }
    }
}

/// The source scales of `in`'s f32 rows of `K` values, quantized in runs of
/// `run`: each run's largest magnitude over 127, in the order a call writes
/// them.
std::vector<float> f32_row_scales(
        const grouped_inputs &in, const int K, const int run) {
    std::vector<float> scales;
    for (size_t e = 0; e < in.M.size(); ++e) {
        const auto *rows = reinterpret_cast<const float *>(in.src[e].data());
        for (int j = 0; j < in.M[e]; ++j) {
            const float *row = rows + static_cast<size_t>(j) * in.lda;
            for (int r0 = 0; r0 < K; r0 += run) {
                float amax = 0.0f;
                for (int k = r0; k < r0 + run; ++k)
                    amax = std::max(amax, std::fabs(row[k]));
                scales.push_back(std::max(amax, 1e-10f) / 127.0f);
            }
        }
    }
    return scales;
}

/// `in` with its bf16 rows as f32 rows of their values.
grouped_inputs widened(grouped_inputs in) {
    for (std::vector<uint8_t> &rows : in.src) {
        std::vector<uint8_t> wide(rows.size() * 2);
        const auto *from = reinterpret_cast<const uint16_t *>(rows.data());
        auto *to = reinterpret_cast<float *>(wide.data());
        for (size_t i = 0; i < rows.size() / 2; ++i)
            to[i] = from_bf16(from[i]);
        rows = std::move(wide);
    }
    return in;
}

// f32 rows, as llama.cpp gives them, of DA8W8 calls with scales per column
// and per group, with either source kernel, and of W4A8 calls: plain, fused
// (Op1 into the caller's rows or the library's, Op2 into the caller's rows
// or, into an f32 output, the source rows) and reduced, into bf16 and f32
// outputs, in decode and prompt calls.
// N-tile flat parallel quantizes their values unrounded, per row or per (row,
// group), to the source scales AUTO writes, and matches AUTO; and f32 rows
// holding bf16 rows' values write what those rows write, bit for bit.
TEST_F(NTileFlatParallelGrouped, QuantizesF32Rows) {
    struct form_t {
        const char *name;
        bool fused, op1_internal, op2_internal, reduced;
    };
    const form_t forms[] = {{"plain", false, false, false, false},
            {"fused", true, false, false, false},
            {"fused, Op1 in the library's rows", true, true, false, false},
            {"fused, Op2 into the source rows", true, true, true, false},
            {"reduced", false, false, false, true},
            {"fused and reduced", true, false, false, true}};
    struct quant_t {
        data_type_t wei;
        bool groups;
        const char *name;
    };
    const quant_t quants[] = {{data_type_t::s8, false, "da8w8"},
            {data_type_t::s8, true, "da8w8 per group"},
            {data_type_t::s4, false, "w4a8"}};
    const auto requested = [](const grouped_case &c, const grouped_inputs &in) {
        AlgoEnvGuard pin(4);
        reset_grp_matmul_caches();
        const grouped_result r = run(c, in);
        EXPECT_EQ(r.status, status_t::success);
        EXPECT_EQ(r.path, "ntile_flat_parallel");
        return r;
    };
    for (const quant_t &q : quants) {
        for (const int u8 : {0, 1}) {
            // W4A8 keeps the s8-source kernels.
            if (u8 && q.wei != data_type_t::s8) continue;
            hook_pin kernels(
                    mm::test_api::s_ntile_flat_parallel_u8_src_override, u8);
            for (const bool f32_out : {false, true}) {
                for (const bool prompt : {false, true}) {
                    for (const form_t &form : forms) {
                        // Op2 writes into the source rows in their type.
                        if (form.op2_internal && !f32_out) continue;
                        SCOPED_TRACE(std::string(q.name)
                                + (u8 ? " u8 kernels " : " ") + form.name
                                + (f32_out ? " f32" : " bf16")
                                + (prompt ? " prompt" : " decode"));
                        grouped_case c;
                        c.wei = q.wei;
                        c.s8_groups = q.groups;
                        c.src_groups = q.groups;
                        if (q.groups) c.group = 32;
                        c.f32_out = f32_out;
                        c.bias = true;
                        if (prompt) c.M = {40, 70, 0, 33};
                        c.fused = form.fused;
                        c.op1_internal = form.op1_internal;
                        c.op2_internal = form.op2_internal;
                        if (form.reduced) {
                            c.tokens = prompt ? 150 : 4;
                            c.topk = 2;
                        }
                        c.f32_src = true;
                        // AUTO keeps Op1's rows itself only where they are the
                        // source's type.
                        if (!c.op1_internal) {
                            ASSERT_NO_FATAL_FAILURE(check_against_auto(c));
                        }
                        grouped_case bf16 = c;
                        bf16.f32_src = false;
                        const grouped_inputs in = make_inputs(bf16);
                        // bf16 rows take Op2's f32 rows in the caller's.
                        bf16.op2_internal = false;
                        const grouped_result want = requested(bf16, in);
                        const grouped_result got = requested(c, widened(in));
                        ASSERT_FALSE(want.values.empty());
                        EXPECT_EQ(got.values, want.values);
                        EXPECT_EQ(got.op1, want.op1);
                        EXPECT_EQ(got.src_scales, want.src_scales);
                    }
                }
            }
        }
    }
    reset_grp_matmul_caches();
}

// A destination scale per operation, with and without a zero point and
// biases, of DA8W8 calls with scales per column and per group, on bf16 rows
// and on the caller's s8 rows, with either source kernel, and of W4A8 calls,
// plain, fused and reduced, into bf16 and f32 outputs, in decode and prompt
// calls: Op1's outputs take it before the activation and Op2's take none, as
// ALGO 1's (AOCL-DLP) do, which N-tile flat parallel matches, writing the
// rows' own source scales; and an ungated operation's outputs are the
// unscaled call's times its scale plus its zero point, with f32 or bf16
// scales and an operation that has none.  AUTO's custom kernel leaves a
// destination scale on float outputs unapplied.
TEST_F(NTileFlatParallelGrouped, AppliesADestinationScaleToOp1) {
    struct form_t {
        const char *name;
        bool fused, op1_internal, reduced;
    };
    const form_t forms[]
            = {{"plain", false, false, false}, {"fused", true, false, false},
                    {"fused, Op1 in the library's rows", true, true, false},
                    {"reduced", false, false, true}};
    struct quant_t {
        data_type_t wei;
        bool groups, s8_rows;
        const char *name;
    };
    const quant_t quants[] = {{data_type_t::s8, false, false, "da8w8"},
            {data_type_t::s8, true, false, "da8w8 per group"},
            {data_type_t::s8, false, true, "da8w8 s8 rows"},
            {data_type_t::s4, false, false, "w4a8"}};
    const auto requested = [](const grouped_case &c, const grouped_inputs &in) {
        AlgoEnvGuard pin(4);
        reset_grp_matmul_caches();
        const grouped_result r = run(c, in);
        EXPECT_EQ(r.status, status_t::success);
        EXPECT_EQ(r.path, "ntile_flat_parallel");
        return r;
    };
    const auto case_for = [](const quant_t &q, const bool f32_out) {
        grouped_case c;
        c.wei = q.wei;
        c.src_s8 = q.s8_rows;
        c.s8_groups = q.groups;
        c.src_groups = q.groups;
        if (q.groups) c.group = 32;
        c.f32_out = f32_out;
        return c;
    };
    for (const quant_t &q : quants) {
        for (const int u8 : {0, 1}) {
            // W4A8 keeps the s8-source kernels.
            if (u8 && q.wei != data_type_t::s8) continue;
            hook_pin kernels(
                    mm::test_api::s_ntile_flat_parallel_u8_src_override, u8);
            for (const form_t &form : forms) {
                for (const bool f32_out : {false, true}) {
                    for (const bool prompt : {false, true}) {
                        for (const int zp : {0, 3}) {
                            for (const bool bias : {false, true}) {
                                SCOPED_TRACE(std::string(q.name)
                                        + (u8 ? " u8 kernels " : " ")
                                        + form.name
                                        + (f32_out ? " f32" : " bf16")
                                        + (prompt ? " prompt" : " decode")
                                        + (zp != 0 ? " zero point" : "")
                                        + (bias ? " biases" : ""));
                                grouped_case c = case_for(q, f32_out);
                                c.bias = bias;
                                if (prompt) c.M = {40, 70, 0, 33};
                                c.fused = form.fused;
                                c.op1_internal = form.op1_internal;
                                if (form.reduced) {
                                    c.tokens = prompt ? 150 : 4;
                                    c.topk = 2;
                                }
                                c.dst_scale = 0.5f;
                                c.dst_zp = zp;
                                if (!c.op1_internal) {
                                    ASSERT_NO_FATAL_FAILURE(
                                            check_against_auto(c, 1));
                                    continue;
                                }
                                // The generic route keeps Op1's rows itself only
                                // where they are the source's type.
                                grouped_case into_callers = c;
                                into_callers.op1_internal = false;
                                const grouped_inputs in = make_inputs(c);
                                const grouped_result got = requested(c, in);
                                const grouped_result want
                                        = requested(into_callers, in);
                                ASSERT_FALSE(want.values.empty());
                                EXPECT_EQ(got.values, want.values);
                            }
                        }
                    }
                }
            }
        }
    }
    struct scales_t {
        const char *name;
        bool bf16;
        int skip;
    };
    const scales_t forms_of_scales[] = {{"f32 scales", false, -1},
            {"bf16 scales", true, -1}, {"operation 1 unscaled", false, 1}};
    for (const quant_t &q : quants) {
        for (const scales_t &sc : forms_of_scales) {
            for (const bool f32_out : {false, true}) {
                for (const int zp : {0, 3}) {
                    SCOPED_TRACE(std::string(q.name) + " ungated, " + sc.name
                            + (f32_out ? " f32" : " bf16")
                            + (zp != 0 ? " zero point" : ""));
                    grouped_case c = case_for(q, f32_out);
                    c.act = act_t::none;
                    c.bias = true;
                    const grouped_inputs in = make_inputs(c);
                    const grouped_result unscaled = requested(c, in);
                    c.dst_scale = 0.5f;
                    c.dst_zp = zp;
                    c.dst_bf16 = sc.bf16;
                    c.dst_skip = sc.skip;
                    const grouped_result scaled = requested(c, in);
                    ASSERT_EQ(scaled.values.size(), unscaled.values.size());
                    double peak = 0.0, worst = 0.0;
                    size_t at = 0;
                    for (int i = 0; i < static_cast<int>(c.M.size()); ++i) {
                        const double s = dst_scale_of(c, i) != 0.0f
                                ? dst_scale_of(c, i)
                                : 1.0;
                        const double z = dst_zp_of(c, i);
                        for (int v = 0; v < c.M[i] * c.N; ++v, ++at) {
                            const double want = unscaled.values[at] * s + z;
                            peak = std::max(peak, std::fabs(want));
                            worst = std::max(
                                    worst, std::fabs(scaled.values[at] - want));
                        }
                    }
                    ASSERT_EQ(at, scaled.values.size());
                    EXPECT_LE(worst, (f32_out ? 1e-5 : 1e-2) * peak);
                    EXPECT_EQ(scaled.src_scales, unscaled.src_scales);
                }
            }
        }
    }
    reset_grp_matmul_caches();
}

// Gate and up values past SwiGLU-OAI's clamp limit.
TEST_F(NTileFlatParallelGrouped, MatchesAutoWhereTheActivationClamps) {
    for (const type_case &t : kTypes) {
        for (const bool fused : {false, true}) {
            SCOPED_TRACE(std::string(t.name) + (fused ? " fused" : ""));
            grouped_case c = case_of(t);
            c.act = act_t::swiglu_oai_mul;
            c.K = 64;
            c.N = 64;
            c.N_down = 32;
            c.group = 32;
            c.M = {32, 32, 32, 32};
            c.magnitude = 2.0f;
            c.fused = fused;
            ASSERT_NO_FATAL_FAILURE(check_against_auto(c));
        }
    }
}

// Up halves that are not a multiple of 16 columns, and widths that are not a
// multiple of the 32-column blocks.
TEST_F(NTileFlatParallelGrouped, MatchesAutoOnUnalignedWidths) {
    for (const type_case &t : kTypes) {
        if (t.wei == data_type_t::s4) continue;
        for (const int N : {200, 104}) {
            SCOPED_TRACE(std::string(t.name) + " N=" + std::to_string(N));
            grouped_case c = case_of(t);
            c.N = N;
            c.N_down = 72;
            c.fused = true;
            ASSERT_NO_FATAL_FAILURE(check_against_auto(c));
        }
    }
}

// A tight Op1 output (stride N / 2) holds what a wide one holds in its first
// N / 2 columns.
TEST_F(NTileFlatParallelGrouped, TightOutputMatchesWide) {
    AlgoEnvGuard pin(4);
    for (const type_case &t : kTypes) {
        if (t.wei == data_type_t::f16 && !fp16_host()) continue;
        SCOPED_TRACE(t.name);
        grouped_case c = case_of(t);
        const grouped_inputs in = make_inputs(c);
        reset_grp_matmul_caches();
        const grouped_result wide = run(c, in);
        c.ldc = c.N / 2;
        const grouped_result tight = run(c, in);
        ASSERT_EQ(wide.status, status_t::success);
        ASSERT_EQ(tight.status, status_t::success);
        EXPECT_EQ(wide.path, "ntile_flat_parallel");
        EXPECT_EQ(tight.path, "ntile_flat_parallel");
        EXPECT_EQ(tight.values, wide.values);
    }
    reset_grp_matmul_caches();
}

// Each phase request sends that phase's calls, of one operation or more, to
// N-tile flat parallel and leaves the other phase's on AUTO.
TEST_F(NTileFlatParallelGrouped, RunsOnlyTheRequestedPhase) {
    grouped_case decode;
    decode.wei = data_type_t::s8;
    decode.M = {2, 1, 4, 3};
    grouped_case prompt = decode;
    prompt.M = {40, 70, 0, 33};
    grouped_case single = decode;
    single.M = {3};
    grouped_case single_prompt = decode;
    single_prompt.M = {90};
    const grouped_inputs din = make_inputs(decode), pin = make_inputs(prompt),
                         sin = make_inputs(single),
                         spin = make_inputs(single_prompt);
    AlgoEnvGuard global(0);
    reset_grp_matmul_caches();
    const auto served_only_by_request
            = [](const grouped_case &c, const grouped_inputs &in,
                      const bool requested) {
        const grouped_result r = run(c, in);
        EXPECT_EQ(r.status, status_t::success);
        EXPECT_EQ(r.path == "ntile_flat_parallel", requested) << r.path;
    };
    {
        AutoDecodeAlgoOverride phase(4);
        served_only_by_request(decode, din, true);
        served_only_by_request(single, sin, true);
        served_only_by_request(prompt, pin, false);
        served_only_by_request(single_prompt, spin, false);
    }
    {
        AutoPromptAlgoOverride phase(4);
        served_only_by_request(decode, din, false);
        served_only_by_request(single, sin, false);
        served_only_by_request(prompt, pin, true);
        served_only_by_request(single_prompt, spin, true);
    }
    reset_grp_matmul_caches();
}

// A grouped call of one operation, its Op1 rows alone, with a fused down
// projection or with a weighted reduce, in either phase, runs on N-tile flat
// parallel and matches AUTO.
TEST_F(NTileFlatParallelGrouped, CallsOfOneOperationMatchAuto) {
    for (const type_case &t : kTypes) {
        for (const act_t act : {act_t::none, act_t::silu_and_mul}) {
            for (const int rows : {5, 150}) {
                for (const char *form : {"plain", "fused", "reduced"}) {
                    SCOPED_TRACE(std::string(t.name) + " "
                            + activation_label(act) + " " + form
                            + " rows=" + std::to_string(rows));
                    grouped_case c = case_of(t);
                    c.act = act;
                    c.M = {rows};
                    c.fused = form == std::string("fused");
                    if (form == std::string("reduced")) {
                        c.tokens = rows;
                        c.topk = 1;
                    }
                    ASSERT_NO_FATAL_FAILURE(check_against_auto(c));
                }
            }
        }
    }
}

// Calls N-tile flat parallel cannot serve fail under it and leave their outputs
// as they were, next to a call it serves.
TEST_F(NTileFlatParallelGrouped, RefusesWhatItCannotServeWithoutWriting) {
    AlgoEnvGuard pin(4);
    reset_grp_matmul_caches();
    mm::matmul_post_op relu;
    relu.po_type = zendnnl::common::post_op_type_t::relu;
    int32_t zero_point = 1;
    float output_scale = 2.0f;
    std::vector<float> output_scales(256, 2.0f);
    using edit_t = std::function<void(call_args &)>;
    const auto second = [](void (*edit)(call_args &, int)) {
        return edit_t([edit](call_args &a) { edit(a, 1); });
    };
    grouped_case bf16;
    bf16.M = {2, 3};
    grouped_case s8 = bf16;
    s8.wei = data_type_t::s8;
    grouped_case post_op = s8;
    post_op.post_ops = {relu};
    grouped_case weight_only = bf16;
    weight_only.wei = data_type_t::s4;
    weight_only.dynamic_quant = false;
    grouped_case s4_rows = weight_only;
    s4_rows.src_s8 = true;
    grouped_case biased = s8;
    biased.bias = true;
    grouped_case in_source = s8;
    in_source.fused = true;
    in_source.op1_internal = true;
    in_source.op2_internal = true;
    grouped_case source_groups = s8;
    source_groups.s8_groups = true;
    source_groups.src_groups = true;
    source_groups.group = 32;
    grouped_case fused = s8;
    fused.fused = true;
    // Upstream checks refuse a gated call with a column-major source first.
    grouped_case plain = s8;
    plain.act = act_t::none;
    grouped_case one_operation = s8;
    one_operation.M = {3};
    grouped_case w4a8 = bf16;
    w4a8.wei = data_type_t::s4;
    w4a8.trans = true;
    grouped_case s8_rows_of_n = s8;
    s8_rows_of_n.trans = true;
    // Every operation's weights as GGML packs (the bytes are never read).
    const auto ggml = [](void (*edit)(call_args &, int)) {
        return edit_t([edit](call_args &a) {
            for (int i = 0; i < static_cast<int>(a.params.size()); ++i) {
                a.params[i].packing.pack_format_b = 1;
                a.params[i].quant_params.wei_scale.buff = nullptr;
                if (edit != nullptr) edit(a, i);
            }
        });
    };
    struct unserved {
        const char *name;
        grouped_case c;
        edit_t edit;
    };
    const unserved cases[] = {
            {"control", s8, {}},
            {"reordered source", s8, second([](call_args &a, int i) {
        a.params[i].mem_format_a = 'r';
    })},
            {"reordered source of one operation", one_operation,
                    [](call_args &a) { a.params[0].mem_format_a = 'r'; }},
            {"post-op", post_op, {}},
            {"weight-only s4", weight_only, {}},
            {"s4 weights with the caller's s8 rows", s4_rows, {}},
            {"alpha", s8,
                    second([](call_args &a, int i) { a.alpha[i] = 2.0f; })},
            {"beta", s8, second([](call_args &a, int i) { a.beta[i] = 1.0f; })},
            {"transposed source", s8,
                    second([](call_args &a, int i) { a.transA[i] = true; })},
            {"column-major", plain,
                    second([](call_args &a, int i) { a.layout[i] = 'c'; })},
            {"weight zero point", s8,
                    [&zero_point](call_args &a) {
        auto &zp = a.params[1].quant_params.wei_zp;
        zp.buff = &zero_point;
        zp.dt = data_type_t::s32;
        zp.dims = {1};
    }},
            {"destination scale per column", s8,
                    [&output_scales](call_args &a) {
        auto &scale = a.params[1].quant_params.dst_scale;
        scale.buff = output_scales.data();
        scale.dt = data_type_t::f32;
        scale.dims = {1, a.N[1]};
    }},
            {"destination scale of bf16 weights", bf16,
                    [&output_scale](call_args &a) {
        auto &scale = a.params[1].quant_params.dst_scale;
        scale.buff = &output_scale;
        scale.dt = data_type_t::f32;
        scale.dims = {1};
    }},
            {"destination zero point without a scale", s8,
                    [&zero_point](call_args &a) {
        auto &zp = a.params[1].quant_params.dst_zp;
        zp.buff = &zero_point;
        zp.dt = data_type_t::s32;
        zp.dims = {1};
    }},
            {"f32 destination zero point", s8,
                    [&output_scale](call_args &a) {
        auto &q = a.params[1].quant_params;
        q.dst_scale.buff = &output_scale;
        q.dst_scale.dt = data_type_t::f32;
        q.dst_scale.dims = {1};
        q.dst_zp.buff = &output_scale;
        q.dst_zp.dt = data_type_t::f32;
        q.dst_zp.dims = {1};
    }},
            {"prepacked weights", s8, second([](call_args &a, int i) {
        a.params[i].mem_format_b = 'r';
        a.params[i].reorder_format.format
                = zendnnl::lowoha::packed_format::aocl_dlp;
    })},
            {"custom-kernel prepacked weights", s8,
                    second([](call_args &a, int i) {
        a.params[i].mem_format_b = 'r';
        a.params[i].reorder_format.format
                = zendnnl::lowoha::packed_format::moe_custom_kernel;
    })},
            {"raw weights and native prepacks in one call", s8,
                    second([](call_args &a, int i) {
        a.params[i].mem_format_b = 'r';
        a.params[i].reorder_format.format
                = zendnnl::lowoha::packed_format::native_brgemm;
    })},
            {"GGML weights", s8, second([](call_args &a, int i) {
        a.params[i].packing.pack_format_b = 1;
    })},
            {"GGML Q4_K weights", w4a8, ggml([](call_args &a, int i) {
        a.params[i].packing.ggml_type = 1;
    })},
            {"GGML weights of K x N rows", s8, ggml(nullptr)},
            {"GGML weights a call may change", s8_rows_of_n,
                    ggml([](call_args &a, int i) { a.wconst[i] = false; })},
            {"GGML Q8_0 weights in superblocks", s8_rows_of_n,
                    ggml([](call_args &a, int i) {
        a.params[i].packing.is_superblock = true;
    })},
            {"a Q4_K selector on S8 GGML weights", s8_rows_of_n,
                    ggml([](call_args &a, int i) {
        a.params[i].packing.ggml_type = 1;
    })},
            {"operations differ in K", s8,
                    second([](call_args &a, int i) { a.K[i] -= 8; })},
            {"operations differ in N", s8,
                    second([](call_args &a, int i) { a.N[i] -= 32; })},
            {"operations differ in the weight stride", s8,
                    second([](call_args &a, int i) { a.ldb[i] += 32; })},
            {"operations differ in the weight type", s8,
                    second([](call_args &a, int i) {
        a.params[i].dtypes.wei = data_type_t::s4;
    })},
            {"s8 bias", biased,
                    [](call_args &a) {
        for (mm::matmul_params &p : a.params)
            p.dtypes.bias = data_type_t::s8;
    }},
            {"source rows as output with alpha", in_source,
                    second([](call_args &a, int i) { a.alpha[i] = 2.0f; })},
            {"source scales per row and per group", source_groups,
                    second([](call_args &a, int i) {
        a.params[i].quant_params.src_scale.dims[1] = 1;
    })},
            {"down global scale", fused,
                    [&output_scale](call_args &a) {
        a.fused.down_global_scale.resize(a.fused.down_weight.size());
        auto &global = a.fused.down_global_scale[1];
        global.buff = &output_scale;
        global.dt = data_type_t::f32;
        global.dims = {1};
    }},
            {"down global scale without its buffer", fused,
                    [](call_args &a) {
        a.fused.down_global_scale.resize(a.fused.down_weight.size());
        a.fused.down_global_scale[1].dt = data_type_t::f32;
    }},
            {"Op1 rows narrower than its output", fused,
                    [](call_args &a) {
        for (int &ld : a.ldc)
            ld = a.N[0] / 2 - 16;
    }},
    };
    for (const unserved &u : cases) {
        SCOPED_TRACE(u.name);
        const bool control = u.name == std::string("control");
        const grouped_inputs in = make_inputs(u.c);
        const grouped_result r = run(u.c, in, {}, -1, false, u.edit);
        ASSERT_FALSE(r.values.empty());
        if (control) {
            EXPECT_EQ(r.status, status_t::success);
            EXPECT_EQ(r.path, "ntile_flat_parallel");
            continue;
        }
        // N-tile flat parallel's own refusal, not an upstream check's.
        EXPECT_EQ(r.status, status_t::unimplemented);
        if (u.c.op2_internal) {
            // Op2 writes into the source rows: they hold the source still.
            std::vector<float> source;
            for (size_t i = 0; i < u.c.M.size(); ++i) {
                for (int j = 0; j < u.c.M[i]; ++j) {
                    const auto *row = reinterpret_cast<const uint16_t *>(
                                              in.src[i].data())
                            + static_cast<size_t>(j) * in.lda;
                    for (int d = 0; d < u.c.N_down; ++d)
                        source.push_back(from_bf16(row[d]));
                }
            }
            EXPECT_EQ(r.values, source) << "the refused call wrote its output";
            continue;
        }
        EXPECT_TRUE(std::all_of(
                r.values.begin(), r.values.end(), [](const float v) {
            return std::isnan(v);
        })) << "the refused call wrote its output";
        EXPECT_TRUE(std::all_of(r.op1.begin(), r.op1.end(), [](const float v) {
            return std::isnan(v);
        })) << "the refused call wrote Op1's rows";
        for (const float v : r.src_scales) {
            EXPECT_EQ(v, 0.0f) << "the refused call wrote its source scales";
        }
    }
    reset_grp_matmul_caches();
}

// f32 rows of weights a call does not quantize them for (bf16 weights, and
// weight-only s4), and of a fused call whose Op2 would write its bf16 output
// into them (which the public API refuses first, so its executor is called
// itself): N-tile flat parallel refuses them without writing anything.
TEST_F(NTileFlatParallelGrouped, RefusesF32RowsItDoesNotQuantize) {
    AlgoEnvGuard pin(4);
    reset_grp_matmul_caches();
    grouped_case bf16;
    bf16.M = {2, 3};
    bf16.f32_src = true;
    grouped_case weight_only = bf16;
    weight_only.wei = data_type_t::s4;
    weight_only.dynamic_quant = false;
    grouped_case in_source = bf16;
    in_source.wei = data_type_t::s8;
    in_source.fused = true;
    in_source.op1_internal = true;
    in_source.op2_internal = true;
    struct unserved {
        const char *name;
        grouped_case c;
        bool direct;
    };
    for (const unserved &u : {unserved {"bf16 weights", bf16, false},
                 unserved {"weight-only s4", weight_only, false},
                 unserved {"Op2's bf16 output into the source rows", in_source,
                         true}}) {
        SCOPED_TRACE(u.name);
        const grouped_inputs in = make_inputs(u.c);
        const grouped_result r = run(u.c, in, {}, -1, false,
                [&u](call_args &a) { a.direct = u.direct; });
        ASSERT_FALSE(r.values.empty());
        EXPECT_EQ(r.status, status_t::unimplemented) << r.path;
        for (const float v : r.src_scales) {
            EXPECT_EQ(v, 0.0f) << "the refused call wrote its source scales";
        }
        if (!u.c.op2_internal) {
            EXPECT_TRUE(std::all_of(
                    r.values.begin(), r.values.end(), [](const float v) {
                return std::isnan(v);
            })) << "the refused call wrote its output";
            continue;
        }
        // The rows read back as Op2's bf16 output hold the source's bytes.
        std::vector<float> source;
        for (size_t i = 0; i < u.c.M.size(); ++i) {
            for (int j = 0; j < u.c.M[i]; ++j) {
                const auto *row
                        = reinterpret_cast<const uint16_t *>(in.src[i].data())
                        + static_cast<size_t>(j) * in.lda;
                for (int d = 0; d < u.c.N_down; ++d)
                    source.push_back(from_bf16(row[d]));
            }
        }
        ASSERT_EQ(r.values.size(), source.size());
        EXPECT_EQ(std::memcmp(r.values.data(), source.data(),
                          source.size() * sizeof(float)),
                0)
                << "the refused call wrote the source rows";
    }
    reset_grp_matmul_caches();
}

/// The values of `w`, a `[N, K]` weight of `wei` (s8, or s4 two to a byte,
/// the low nibble first), one int8 each.
std::vector<int8_t> int8_values(
        const weight_t &w, const data_type_t wei, const int K, const int N) {
    const size_t count = static_cast<size_t>(K) * N;
    std::vector<int8_t> v(count);
    for (size_t i = 0; i < count; ++i) {
        if (wei == data_type_t::s8) {
            v[i] = static_cast<int8_t>(w.data[i]);
            continue;
        }
        const int nibble = (w.data[i / 2] >> (i % 2 == 0 ? 0 : 4)) & 0xF;
        v[i] = static_cast<int8_t>(nibble >= 8 ? nibble - 16 : nibble);
    }
    return v;
}

/// Rounds `in`'s weight scales to bf16, which a GGML pack's f16 block scales
/// and its unpack's bf16 scales hold exactly.
void round_scales_to_bf16(grouped_inputs &in) {
    for (std::vector<weight_t> *weights : {&in.w13, &in.w2}) {
        for (weight_t &w : *weights) {
            for (float &s : w.scale)
                s = from_bf16(to_bf16(s));
        }
    }
}

/// GGML packs of a case's expert weights: Q8_0 of s8 weights, Q4_0 of s4
/// ones, in 8-row superblocks with `superblock`.
struct ggml_weights_t {
    bool superblock = false;
    std::vector<std::vector<uint8_t>> w13, w2;
};

/// The GGML pack of `w`, a `[N, K]` weight of `wei` with `{K / 32, N}` scales.
std::vector<uint8_t> ggml_pack(const weight_t &w, const data_type_t wei,
        const int K, const int N, const bool superblock) {
    const std::vector<int8_t> v = int8_values(w, wei, K, N);
    const size_t blocks = static_cast<size_t>(N) * (K / 32);
    std::vector<uint8_t> out(blocks * (wei == data_type_t::s8 ? 34 : 18));
    if (wei == data_type_t::s8) {
        repack_weights_q8_0(v.data(), w.scale.data(), N, K, out.data());
    } else if (superblock) {
        repack_weights_q4_0_superblock(
                v.data(), w.scale.data(), N, K, out.data());
    } else {
        repack_weights_q4_0(v.data(), w.scale.data(), N, K, out.data());
    }
    return out;
}

ggml_weights_t ggml_weights_of(const grouped_case &c, const grouped_inputs &in,
        const bool superblock) {
    ggml_weights_t g;
    g.superblock = superblock;
    const int K2 = gated(c.act) ? c.N / 2 : c.N;
    for (size_t e = 0; e < in.w13.size(); ++e) {
        g.w13.push_back(ggml_pack(in.w13[e], c.wei, c.K, c.N, superblock));
        if (c.fused) {
            g.w2.push_back(
                    ggml_pack(in.w2[e], c.wei, K2, c.N_down, superblock));
        }
    }
    return g;
}

/// `run`'s edit that gives a call (operation i expert i) the GGML packs `g`
/// for its raw weights and their scales; with `library_scales`, the call's
/// bf16 source scales are left to the library, as llama.cpp leaves them.
std::function<void(call_args &)> with_ggml(
        const ggml_weights_t &g, const bool library_scales = false) {
    return [&g, library_scales](call_args &a) {
        for (size_t i = 0; i < a.weight.size(); ++i) {
            a.weight[i] = g.w13[i].data();
            if (!g.w2.empty()) a.fused.down_weight[i] = g.w2[i].data();
        }
        for (mm::matmul_params &p : a.params) {
            p.packing.pack_format_b = 1;
            p.packing.is_superblock = g.superblock;
            p.quant_params.wei_scale.buff = nullptr;
            p.quant_params.wei_scale.dims.clear();
            if (library_scales) {
                p.quant_params.src_scale.buff = nullptr;
                p.quant_params.src_scale.dt = data_type_t::bf16;
            }
        }
        a.fused.down_scale.clear();
    };
}

/// A GGML case of block format `name`: Q8_0 of s8 weights, Q4_0 of s4 ones,
/// in 8-row superblocks with `superblock`.
struct ggml_form_t {
    data_type_t wei;
    bool superblock;
    const char *name;
};

const ggml_form_t kGgmlForms[]
        = {{data_type_t::s8, false, "Q8_0"}, {data_type_t::s4, false, "Q4_0"},
                {data_type_t::s4, true, "Q4_0 superblocks"}};

grouped_case ggml_case(const ggml_form_t &f) {
    grouped_case c;
    c.wei = f.wei;
    c.trans = true;
    c.group = 32;
    c.s8_groups = true;
    return c;
}

// GGML packs of every block format, plain and fused, in decode and prompt
// calls with source scales per row and per (row, group): N-tile flat parallel
// reads them as their unpack holds them, and writes what it writes for the
// unpack's raw weights and scales; so does a call that reads the packs the
// first kept.
TEST_F(NTileFlatParallelGrouped, ReadsGgmlPacksAsTheirUnpack) {
    AlgoEnvGuard pin(4);
    for (const ggml_form_t &f : kGgmlForms) {
        for (const bool fused : {false, true}) {
            for (const bool src_groups : {false, true}) {
                for (const bool prompt : {false, true}) {
                    SCOPED_TRACE(std::string(f.name) + (fused ? " fused" : "")
                            + (src_groups ? " source groups" : " source rows")
                            + (prompt ? " prompt" : " decode"));
                    grouped_case c = ggml_case(f);
                    c.fused = fused;
                    c.src_groups = src_groups;
                    c.N_down = 192;
                    if (prompt) c.M = {40, 70, 0, 33};
                    grouped_inputs in = make_inputs(c);
                    round_scales_to_bf16(in);
                    const ggml_weights_t g
                            = ggml_weights_of(c, in, f.superblock);
                    reset_grp_matmul_caches();
                    const grouped_result want = run(c, in);
                    ASSERT_EQ(want.status, status_t::success);
                    reset_grp_matmul_caches();
                    for (int call = 0; call < 2; ++call) {
                        const grouped_result got
                                = run(c, in, {}, -1, false, with_ggml(g));
                        ASSERT_EQ(got.status, status_t::success);
                        EXPECT_EQ(got.path, "ntile_flat_parallel");
                        EXPECT_EQ(got.values, want.values);
                        EXPECT_EQ(got.src_scales, want.src_scales);
                    }
                }
            }
        }
    }
    reset_grp_matmul_caches();
}

// GGML packs, plain and fused, with bf16 source scales left to the library:
// N-tile flat parallel matches the generic route, which unpacks them too.
TEST_F(NTileFlatParallelGrouped, MatchesTheGenericRouteOnGgmlPacks) {
    for (const ggml_form_t &f : kGgmlForms) {
        for (const bool fused : {false, true}) {
            SCOPED_TRACE(std::string(f.name) + (fused ? " fused" : ""));
            grouped_case c = ggml_case(f);
            c.fused = fused;
            c.src_groups = true;
            c.N_down = 192;
            grouped_inputs in = make_inputs(c);
            round_scales_to_bf16(in);
            const ggml_weights_t g = ggml_weights_of(c, in, f.superblock);
            reset_grp_matmul_caches();
            grouped_result requested;
            {
                AlgoEnvGuard pin(4);
                requested = run(c, in, {}, -1, false, with_ggml(g, true));
            }
            ASSERT_EQ(requested.status, status_t::success);
            EXPECT_EQ(requested.path, "ntile_flat_parallel");
            reset_grp_matmul_caches();
            grouped_result generic;
            {
                AlgoEnvGuard pin(0);
                generic = run(c, in, {}, -1, false, with_ggml(g, true));
            }
            ASSERT_EQ(generic.status, status_t::success);
            EXPECT_NE(generic.path, "ntile_flat_parallel");
            expect_close(requested, generic, fused ? 0.03 : 0.02);
        }
    }
    reset_grp_matmul_caches();
}

// GGML packs of every block format, plain and fused, with f32 rows, as
// llama.cpp gives them: with bf16 source scales per (row, group) left to the
// library, N-tile flat parallel matches the generic route, which unpacks them
// too; it writes the caller's source scales of the rows' values unrounded;
// and with the caller's source scales per row or per (row, group), f32 rows
// holding bf16 rows' values write what those rows write, and the scales.
TEST_F(NTileFlatParallelGrouped, QuantizesF32RowsOverGgmlPacks) {
    for (const ggml_form_t &f : kGgmlForms) {
        for (const bool fused : {false, true}) {
            SCOPED_TRACE(std::string(f.name) + (fused ? " fused" : ""));
            grouped_case c = ggml_case(f);
            c.fused = fused;
            c.src_groups = true;
            c.N_down = 192;
            c.f32_src = true;
            grouped_inputs in = make_inputs(c);
            round_scales_to_bf16(in);
            const ggml_weights_t g = ggml_weights_of(c, in, f.superblock);
            reset_grp_matmul_caches();
            grouped_result requested;
            {
                AlgoEnvGuard pin(4);
                requested = run(c, in, {}, -1, false, with_ggml(g, true));
            }
            ASSERT_EQ(requested.status, status_t::success);
            EXPECT_EQ(requested.path, "ntile_flat_parallel");
            reset_grp_matmul_caches();
            grouped_result generic;
            {
                AlgoEnvGuard pin(0);
                generic = run(c, in, {}, -1, false, with_ggml(g, true));
            }
            ASSERT_EQ(generic.status, status_t::success);
            EXPECT_NE(generic.path, "ntile_flat_parallel");
            expect_close(requested, generic, fused ? 0.03 : 0.02);

            AlgoEnvGuard pin(4);
            reset_grp_matmul_caches();
            const grouped_result own = run(c, in, {}, -1, false, with_ggml(g));
            ASSERT_EQ(own.status, status_t::success);
            EXPECT_EQ(own.src_scales, f32_row_scales(in, c.K, c.group));
            for (const bool src_groups : {false, true}) {
                SCOPED_TRACE(src_groups ? "source groups" : "source rows");
                grouped_case bf16 = c;
                bf16.f32_src = false;
                bf16.src_groups = src_groups;
                grouped_case wide = c;
                wide.src_groups = src_groups;
                // The same weights: the rows draw as many values either way.
                grouped_inputs narrow = make_inputs(bf16);
                round_scales_to_bf16(narrow);
                reset_grp_matmul_caches();
                const grouped_result want
                        = run(bf16, narrow, {}, -1, false, with_ggml(g));
                ASSERT_EQ(want.status, status_t::success);
                reset_grp_matmul_caches();
                const grouped_result got = run(
                        wide, widened(narrow), {}, -1, false, with_ggml(g));
                ASSERT_EQ(got.status, status_t::success);
                EXPECT_EQ(got.path, "ntile_flat_parallel");
                EXPECT_EQ(got.values, want.values);
                EXPECT_EQ(got.src_scales, want.src_scales);
            }
        }
    }
    reset_grp_matmul_caches();
}

// GGML packs of every block format, plain and fused, with a destination
// scale and zero point per operation and biases: N-tile flat parallel writes
// what it writes for the unpack's raw weights and scales under the same
// destination scales, which `AppliesADestinationScaleToOp1` checks against
// ALGO 1.
TEST_F(NTileFlatParallelGrouped, AppliesADestinationScaleOverGgmlPacks) {
    AlgoEnvGuard pin(4);
    for (const ggml_form_t &f : kGgmlForms) {
        for (const bool fused : {false, true}) {
            SCOPED_TRACE(std::string(f.name) + (fused ? " fused" : ""));
            grouped_case c = ggml_case(f);
            c.fused = fused;
            c.src_groups = true;
            c.N_down = 192;
            c.bias = true;
            c.dst_scale = 0.5f;
            c.dst_zp = 3;
            grouped_inputs in = make_inputs(c);
            round_scales_to_bf16(in);
            const ggml_weights_t g = ggml_weights_of(c, in, f.superblock);
            reset_grp_matmul_caches();
            const grouped_result want = run(c, in);
            ASSERT_EQ(want.status, status_t::success);
            reset_grp_matmul_caches();
            const grouped_result got = run(c, in, {}, -1, false, with_ggml(g));
            ASSERT_EQ(got.status, status_t::success);
            EXPECT_EQ(got.path, "ntile_flat_parallel");
            ASSERT_FALSE(want.values.empty());
            EXPECT_EQ(got.values, want.values);
            EXPECT_EQ(got.src_scales, want.src_scales);
        }
    }
    reset_grp_matmul_caches();
}

// At weight cache mode 2, while N-tile flat parallel owns both phases, under
// the process-wide blocked native BRGEMM, a call on GGML packs has the native
// weight cache write the native image of each unpacked weight, s8 ones too,
// into the unpack's buffer, the library's: the buffer holds the image, and
// the call writes what a call at mode 1 writes.
TEST_F(NTileFlatParallelGrouped, WritesGgmlUnpacksInPlaceAtCacheMode2) {
    AlgoEnvGuard pin(4);
    const native_brgemm_test::algo_pin_t blocked(
            zendnnl::common::matmul_algo_t::native_brgemm_blocked);
    for (const ggml_form_t &f : kGgmlForms) {
        SCOPED_TRACE(f.name);
        grouped_case c = ggml_case(f);
        c.fused = true;
        c.src_groups = true;
        c.N_down = 192;
        grouped_inputs in = make_inputs(c);
        round_scales_to_bf16(in);
        const ggml_weights_t g = ggml_weights_of(c, in, f.superblock);
        reset_grp_matmul_caches();
        const grouped_result want = run(c, in, {}, -1, false, with_ggml(g));
        ASSERT_EQ(want.status, status_t::success);
        reset_grp_matmul_caches();
        config_.set_weight_cache(2);
        c.weight_cache = 2;
        const grouped_result got = run(c, in, {}, -1, false, with_ggml(g));
        config_.set_weight_cache(1);
        c.weight_cache = 1;
        ASSERT_EQ(got.status, status_t::success);
        EXPECT_EQ(got.values, want.values);
        const int K2 = c.N / 2;
        for (size_t e = 0; e < g.w13.size(); ++e) {
            for (const bool down : {false, true}) {
                SCOPED_TRACE("expert " + std::to_string(e)
                        + (down ? " W2" : " W13"));
                mm::matmul_params p;
                p.dtypes.wei = c.wei;
                p.packing.pack_format_b = 1;
                p.packing.is_superblock = f.superblock;
                const int K = down ? K2 : c.K, N = down ? c.N_down : c.N;
                const void *buffer = down ? g.w2[e].data() : g.w13[e].data();
                ASSERT_EQ(mm::unpack_ggml_weights_and_cache(
                                  buffer, N, K, K, 't', p),
                        status_t::success);
                EXPECT_TRUE(mm::native::native_weight_packed_in_place(
                        buffer, p.wei_buffer_capacity_bytes));
            }
        }
        // The generic route, which reads an unpack as the raw weight, fails
        // the call on those buffers (with the bf16 source scales it takes).
        AlgoEnvGuard generic(0);
        EXPECT_EQ(run(c, in, {}, -1, false, with_ggml(g, true)).status,
                status_t::failure);
    }
    reset_grp_matmul_caches();
}

// A GGML call's own weight cache mode caps N-tile flat parallel as any
// call's does, under a process at mode 2: at 1 it writes no image into the
// unpacks' buffers, and at 0 it keeps no pack.  The call writes what a call
// at mode 1 writes.
TEST_F(NTileFlatParallelGrouped, AGgmlCallsOwnCacheModeCapsIt) {
    AlgoEnvGuard pin(4);
    const native_brgemm_test::algo_pin_t blocked(
            zendnnl::common::matmul_algo_t::native_brgemm_blocked);
    grouped_case c = ggml_case(kGgmlForms[1]);
    c.src_groups = true;
    grouped_inputs in = make_inputs(c);
    round_scales_to_bf16(in);
    reset_grp_matmul_caches();
    const ggml_weights_t g = ggml_weights_of(c, in, false);
    const grouped_result want = run(c, in, {}, -1, false, with_ggml(g));
    ASSERT_EQ(want.status, status_t::success);
    config_.set_weight_cache(2);
    for (const int own : {1, 0}) {
        SCOPED_TRACE("weight_cache_type " + std::to_string(own));
        reset_grp_matmul_caches();
        c.weight_cache = own;
        const ggml_weights_t fresh = ggml_weights_of(c, in, false);
        const grouped_result got = run(c, in, {}, -1, false, with_ggml(fresh));
        ASSERT_EQ(got.status, status_t::success);
        EXPECT_EQ(got.path, "ntile_flat_parallel");
        EXPECT_EQ(got.values, want.values);
        EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(),
                own == 0 ? size_t {0} : c.M.size());
        for (size_t e = 0; e < fresh.w13.size(); ++e) {
            mm::matmul_params p;
            p.dtypes.wei = c.wei;
            p.packing.pack_format_b = 1;
            const void *buffer = fresh.w13[e].data();
            ASSERT_EQ(mm::unpack_ggml_weights_and_cache(
                              buffer, c.N, c.K, c.K, 't', p),
                    status_t::success);
            EXPECT_FALSE(mm::native::native_weight_packed_in_place(
                    buffer, p.wei_buffer_capacity_bytes))
                    << "expert " << e << "'s unpack holds an image";
        }
    }
    config_.set_weight_cache(1);
    reset_grp_matmul_caches();
}

// A GGML call leaves alone a prepack extra that comes without its params,
// which the compact extras contract makes a raw weight: unpacking its bytes
// as a GGML pack would read past them.
TEST_F(NTileFlatParallelGrouped, AGgmlCallLeavesBareExtrasAlone) {
    AlgoEnvGuard pin(4);
    grouped_case c = ggml_case(kGgmlForms[0]);
    c.M = {3, 2, 4, 1};
    const grouped_inputs in = make_inputs(c);
    const ggml_weights_t g = ggml_weights_of(c, in, false);
    const int active = static_cast<int>(c.M.size()) - 1;
    const auto ggml = with_ggml(g);
    reset_grp_matmul_caches();
    const grouped_result r = run(c, in, {}, active, true, [&](call_args &a) {
        ggml(a);
        a.weight[active] = in.w13[active].data.data();
    });
    ASSERT_EQ(r.status, status_t::success);
    EXPECT_EQ(r.path, "ntile_flat_parallel");
    EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(),
            static_cast<size_t>(active));
    reset_grp_matmul_caches();
}

// A prepack extra whose own params ask for weight cache mode 0 is not packed
// for later calls, as the generic route's warmers leave it.
TEST_F(NTileFlatParallelGrouped, KeepsNoExtraThatAsksForMode0) {
    AlgoEnvGuard pin(4);
    grouped_case c;
    c.M = {3, 2, 4, 1};
    const grouped_inputs in = make_inputs(c);
    const int active = static_cast<int>(c.M.size()) - 1;
    for (const int own : {0, 1}) {
        SCOPED_TRACE("extra's weight_cache_type " + std::to_string(own));
        reset_grp_matmul_caches();
        const grouped_result r
                = run(c, in, {}, active, false, [&](call_args &a) {
            a.params[active].weight_cache_type = own;
        });
        ASSERT_EQ(r.status, status_t::success);
        EXPECT_EQ(r.path, "ntile_flat_parallel");
        EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(),
                static_cast<size_t>(active + own));
    }
    reset_grp_matmul_caches();
}

// A GGML call leaves alone a prepack extra whose params name both a reordered
// weight and a GGML pack: decoding a native prepack as a GGML pack would read
// past its bytes.
TEST_F(NTileFlatParallelGrouped, AGgmlCallLeavesAnExtraOfTwoLayoutsAlone) {
    AlgoEnvGuard pin(4);
    grouped_case c = ggml_case(kGgmlForms[0]);
    c.M = {3, 2, 4, 1};
    const grouped_inputs in = make_inputs(c);
    const ggml_weights_t g = ggml_weights_of(c, in, false);
    const int active = static_cast<int>(c.M.size()) - 1;
    const auto ggml = with_ggml(g);
    reset_grp_matmul_caches();
    const grouped_result r = run(c, in, {}, active, false, [&](call_args &a) {
        ggml(a);
        a.weight[active] = in.w13[active].data.data();
        a.params[active].mem_format_b = 'r';
        a.params[active].reorder_format.format
                = zendnnl::lowoha::packed_format::native_brgemm;
    });
    ASSERT_EQ(r.status, status_t::success);
    EXPECT_EQ(r.path, "ntile_flat_parallel");
    EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(),
            static_cast<size_t>(active));
    reset_grp_matmul_caches();
}

// A clear of the matmul weight caches frees the GGML unpacks, the library's,
// and has the native weight cache forget the images recorded in them, so a
// buffer allocated at one of their addresses later is never taken for one:
// after the full and the native clears, which first make the records
// tombstones, and after the AOCL clear, which leaves them live.
TEST_F(NTileFlatParallelGrouped, ClearingGgmlUnpacksForgetsTheirImages) {
    AlgoEnvGuard pin(4);
    const native_brgemm_test::algo_pin_t blocked(
            zendnnl::common::matmul_algo_t::native_brgemm_blocked);
    grouped_case c = ggml_case(kGgmlForms[1]);
    c.src_groups = true;
    grouped_inputs in = make_inputs(c);
    round_scales_to_bf16(in);
    enum class clear_t { full, native, aocl };
    for (const clear_t how : {clear_t::full, clear_t::native, clear_t::aocl}) {
        if (how == clear_t::aocl
                && !moe_test_utils::k_grp_matmul_aocl_dlp_compiled)
            continue;
        SCOPED_TRACE(how == clear_t::full ? "clear_matmul_weight_caches"
                        : how == clear_t::native
                        ? "clear_matmul_native_weight_caches"
                        : "clear_matmul_aocl_weight_caches");
        reset_grp_matmul_caches();
        const ggml_weights_t g = ggml_weights_of(c, in, false);
        config_.set_weight_cache(2);
        c.weight_cache = 2;
        const grouped_result got = run(c, in, {}, -1, false, with_ggml(g));
        config_.set_weight_cache(1);
        c.weight_cache = 1;
        ASSERT_EQ(got.status, status_t::success);
        std::vector<const void *> unpacks;
        for (size_t e = 0; e < g.w13.size(); ++e) {
            mm::matmul_params p;
            p.dtypes.wei = c.wei;
            p.packing.pack_format_b = 1;
            const void *buffer = g.w13[e].data();
            ASSERT_EQ(mm::unpack_ggml_weights_and_cache(
                              buffer, c.N, c.K, c.K, 't', p),
                    status_t::success);
            ASSERT_TRUE(mm::native::native_weight_packed_in_place(
                    buffer, p.wei_buffer_capacity_bytes));
            unpacks.push_back(buffer);
        }
        if (how == clear_t::aocl) {
            mm::clear_matmul_aocl_weight_caches();
        } else if (how == clear_t::native) {
            mm::clear_matmul_native_weight_caches();
        } else {
            mm::clear_matmul_weight_caches();
        }
        for (const void *u : unpacks) {
            EXPECT_EQ(mm::native::native_weight_layouts(u), 0u);
            EXPECT_EQ(mm::native::native_weight_tombstones(u), 0u);
        }
    }
    reset_grp_matmul_caches();
}

// A call on the caller's native BRGEMM prepacks, which the native reorder
// makes one expert at a time as for the matmul, writes what the call on the
// raw weights writes: the packs are the same bytes, read in place.
TEST_F(NTileFlatParallelGrouped, ReadsNativePrepacksInPlace) {
    namespace reorder = zendnnl::lowoha::reorder;
    AlgoEnvGuard pin(4);
    for (const type_case &t : kTypes) {
        if (t.wei == data_type_t::f16 && !fp16_host()) continue;
        for (const act_t act : {act_t::none, act_t::silu_and_mul}) {
            for (const bool trans : {false, true}) {
                SCOPED_TRACE(std::string(t.name) + " " + activation_label(act)
                        + (trans ? " trans" : ""));
                grouped_case c = case_of(t);
                c.act = act;
                c.trans = trans;
                c.N = 200;
                const grouped_inputs in = make_inputs(c);
                std::vector<std::vector<uint8_t>> packs(in.w13.size());
                for (size_t e = 0; e < packs.size(); ++e) {
                    reorder::reorder_params_t rp;
                    rp.is_prepack = true;
                    rp.prepack.format_tag.format
                            = zendnnl::lowoha::packed_format::native_brgemm;
                    rp.prepack.wei_dtype = c.wei;
                    rp.prepack.src_dtype
                            = quantized(c) ? data_type_t::s8 : c.wei;
                    rp.prepack.K = c.K;
                    rp.prepack.N = c.N;
                    rp.prepack.ldb = trans ? c.K : c.N;
                    rp.prepack.transposed = trans;
                    packs[e].resize(reorder::weight_prepack_size(rp));
                    ASSERT_EQ(reorder::reorder_direct(in.w13[e].data.data(),
                                      packs[e].data(), rp),
                            status_t::success);
                }
                reset_grp_matmul_caches();
                const grouped_result raw = run(c, in);
                ASSERT_EQ(raw.status, status_t::success);
                EXPECT_EQ(raw.path, "ntile_flat_parallel");
                reset_grp_matmul_caches();
                const grouped_result packed
                        = run(c, in, {}, -1, false, [&](call_args &a) {
                    for (size_t i = 0; i < a.weight.size(); ++i) {
                        a.weight[i] = packs[i].data();
                        a.params[i].mem_format_b = 'r';
                        a.params[i].reorder_format.format
                                = zendnnl::lowoha::packed_format::native_brgemm;
                    }
                });
                ASSERT_EQ(packed.status, status_t::success);
                EXPECT_EQ(packed.path, "ntile_flat_parallel");
                EXPECT_EQ(packed.values, raw.values);
            }
        }
    }
    reset_grp_matmul_caches();
}

// A call packs as prepack extras only weights in its own layout: a call on
// native prepacks its native-tagged extras and not raw ones, and a call on
// raw weights its raw extras and not native prepacks.
TEST_F(NTileFlatParallelGrouped, PacksOnlyTheExtrasOfItsLayout) {
    namespace reorder = zendnnl::lowoha::reorder;
    AlgoEnvGuard pin(4);
    grouped_case c;
    c.wei = data_type_t::s8;
    c.M = {3, 2, 4, 1};
    const grouped_inputs in = make_inputs(c);
    std::vector<std::vector<uint8_t>> packs(in.w13.size());
    for (size_t e = 0; e < packs.size(); ++e) {
        reorder::reorder_params_t rp;
        rp.is_prepack = true;
        rp.prepack.format_tag.format
                = zendnnl::lowoha::packed_format::native_brgemm;
        rp.prepack.wei_dtype = c.wei;
        rp.prepack.src_dtype = data_type_t::s8;
        rp.prepack.K = c.K;
        rp.prepack.N = c.N;
        rp.prepack.ldb = c.N;
        rp.prepack.transposed = false;
        packs[e].resize(reorder::weight_prepack_size(rp));
        ASSERT_EQ(reorder::reorder_direct(
                          in.w13[e].data.data(), packs[e].data(), rp),
                status_t::success);
    }
    // The last operation is the extra.
    const int active = static_cast<int>(c.M.size()) - 1;
    for (const bool call_native : {true, false}) {
        for (const bool extra_native : {true, false}) {
            SCOPED_TRACE(std::string(call_native ? "native" : "raw") + " call, "
                    + (extra_native ? "native" : "raw") + " extra");
            reset_grp_matmul_caches();
            const grouped_result r
                    = run(c, in, {}, active, false, [&](call_args &a) {
                for (size_t i = 0; i < a.weight.size(); ++i) {
                    const bool native = static_cast<int>(i) < active
                            ? call_native
                            : extra_native;
                    if (!native) continue;
                    a.weight[i] = packs[i].data();
                    a.params[i].mem_format_b = 'r';
                    a.params[i].reorder_format.format
                            = zendnnl::lowoha::packed_format::native_brgemm;
                }
            });
            ASSERT_EQ(r.status, status_t::success);
            EXPECT_EQ(r.path, "ntile_flat_parallel");
            EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(),
                    static_cast<size_t>(active)
                            + (call_native == extra_native ? 1 : 0));
        }
    }

    // A raw extra that comes without its params, as the compact extras
    // contract allows: a call on raw weights packs it, and a call on native
    // prepacks, which cannot know its layout, leaves it alone rather than
    // read it as a native pack.
    for (const bool call_native : {true, false}) {
        SCOPED_TRACE(std::string(call_native ? "native" : "raw")
                + " call, raw extra without params");
        reset_grp_matmul_caches();
        const grouped_result r
                = run(c, in, {}, active, true, [&](call_args &a) {
            for (int i = 0; call_native && i < active; ++i) {
                a.weight[i] = packs[i].data();
                a.params[i].mem_format_b = 'r';
                a.params[i].reorder_format.format
                        = zendnnl::lowoha::packed_format::native_brgemm;
            }
        });
        ASSERT_EQ(r.status, status_t::success);
        EXPECT_EQ(r.path, "ntile_flat_parallel");
        EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(),
                static_cast<size_t>(active) + (call_native ? 0 : 1));
    }

    // A native extra whose declared buffer is smaller than its layout is left
    // alone: the entry checks only the operations with rows.
    for (const bool fits : {true, false}) {
        SCOPED_TRACE(fits ? "native extra within its buffer"
                          : "native extra larger than its buffer");
        reset_grp_matmul_caches();
        const grouped_result r
                = run(c, in, {}, active, false, [&](call_args &a) {
            for (size_t i = 0; i < a.weight.size(); ++i) {
                a.weight[i] = packs[i].data();
                a.params[i].mem_format_b = 'r';
                a.params[i].reorder_format.format
                        = zendnnl::lowoha::packed_format::native_brgemm;
                const bool short_buffer
                        = !fits && static_cast<int>(i) >= active;
                a.params[i].wei_buffer_capacity_bytes
                        = packs[i].size() - (short_buffer ? 64 : 0);
            }
        });
        ASSERT_EQ(r.status, status_t::success);
        EXPECT_EQ(r.path, "ntile_flat_parallel");
        EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(),
                static_cast<size_t>(active) + (fits ? 1 : 0));
    }

    // Raw weights, then their native prepacks in the same buffers, without
    // a flush: the second call warms its extra in the native layout too.
    std::vector<std::vector<uint8_t>> bufs(packs.size());
    for (size_t e = 0; e < bufs.size(); ++e) {
        bufs[e].assign(std::max(packs[e].size(), in.w13[e].data.size()), 0);
        std::copy(
                in.w13[e].data.begin(), in.w13[e].data.end(), bufs[e].begin());
    }
    const auto in_bufs = [&](call_args &a, const bool native) {
        for (size_t i = 0; i < a.weight.size(); ++i) {
            a.weight[i] = bufs[i].data();
            if (!native) continue;
            a.params[i].mem_format_b = 'r';
            a.params[i].reorder_format.format
                    = zendnnl::lowoha::packed_format::native_brgemm;
        }
    };
    reset_grp_matmul_caches();
    ASSERT_EQ(run(c, in, {}, active, false,
                      [&](call_args &a) {
        in_bufs(a, false);
    }).status,
            status_t::success);
    EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(),
            static_cast<size_t>(active) + 1);
    for (size_t e = 0; e < bufs.size(); ++e)
        std::copy(packs[e].begin(), packs[e].end(), bufs[e].begin());
    ASSERT_EQ(run(c, in, {}, active, false,
                      [&](call_args &a) {
        in_bufs(a, true);
    }).status,
            status_t::success);
    EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(),
            2 * (static_cast<size_t>(active) + 1));
    reset_grp_matmul_caches();
}

/// Expert weight `w` of `c`, `[K, N]` (`[N, K]` when `c.trans`), as the
/// native reorder prepacks it.
status_t native_prepack(const grouped_case &c, const weight_t &w, const int K,
        const int N, std::vector<uint8_t> &out) {
    namespace reorder = zendnnl::lowoha::reorder;
    reorder::reorder_params_t rp;
    rp.is_prepack = true;
    rp.prepack.format_tag.format
            = zendnnl::lowoha::packed_format::native_brgemm;
    rp.prepack.wei_dtype = c.wei;
    rp.prepack.src_dtype = quantized(c) ? data_type_t::s8 : c.wei;
    rp.prepack.K = K;
    rp.prepack.N = N;
    rp.prepack.ldb = c.trans ? K : N;
    rp.prepack.transposed = c.trans;
    out.resize(reorder::weight_prepack_size(rp));
    return reorder::reorder_direct(w.data.data(), out.data(), rp);
}

// A fused call's down weights have its gate/up weights' layout: on native
// prepacks of both, N-tile flat parallel writes what it writes on the raw
// weights, and AUTO what it writes on them within its tolerance.
TEST_F(NTileFlatParallelGrouped, FusedCallsReadNativePrepacksOfBothWeights) {
    for (const type_case &t : kTypes) {
        if (t.wei == data_type_t::f16 && !fp16_host()) continue;
        for (const act_t act : {act_t::none, act_t::silu_and_mul}) {
            for (const bool prompt : {false, true}) {
                SCOPED_TRACE(std::string(t.name) + " " + activation_label(act)
                        + (prompt ? " prompt" : " decode"));
                grouped_case c = case_of(t);
                c.act = act;
                c.fused = true;
                if (prompt) c.M = {40, 70, 0, 33};
                const grouped_inputs in = make_inputs(c);
                const int K2 = gated(act) ? c.N / 2 : c.N;
                std::vector<std::vector<uint8_t>> p13(in.w13.size()),
                        p2(in.w2.size());
                for (size_t e = 0; e < in.w13.size(); ++e) {
                    ASSERT_EQ(native_prepack(c, in.w13[e], c.K, c.N, p13[e]),
                            status_t::success);
                    ASSERT_EQ(native_prepack(c, in.w2[e], K2, c.N_down, p2[e]),
                            status_t::success);
                }
                const auto packed = [&](call_args &a) {
                    for (size_t i = 0; i < a.weight.size(); ++i) {
                        a.weight[i] = p13[i].data();
                        a.fused.down_weight[i] = p2[i].data();
                        a.params[i].mem_format_b = 'r';
                        a.params[i].reorder_format.format
                                = zendnnl::lowoha::packed_format::native_brgemm;
                    }
                };
                for (const int algo : {4, 0}) {
                    SCOPED_TRACE(algo == 4 ? "ALGO 4" : "AUTO");
                    AlgoEnvGuard pin(algo);
                    reset_grp_matmul_caches();
                    const grouped_result raw = run(c, in);
                    ASSERT_EQ(raw.status, status_t::success);
                    reset_grp_matmul_caches();
                    const grouped_result got
                            = run(c, in, {}, -1, false, packed);
                    ASSERT_EQ(got.status, status_t::success);
                    EXPECT_EQ(got.path == "ntile_flat_parallel", algo == 4);
                    if (algo == 4) {
                        EXPECT_EQ(got.values, raw.values);
                    } else {
                        expect_close(got, raw, 0.03);
                    }
                }
            }
        }
    }
    reset_grp_matmul_caches();
}

// A fused call's native down weights must fit their buffer: with a declared
// capacity smaller than their layout, the call fails before it runs, on N-tile
// flat parallel and AUTO alike; with exactly their size, it runs.
TEST_F(NTileFlatParallelGrouped, NativeDownWeightsMustFitTheirBuffer) {
    grouped_case c;
    c.wei = data_type_t::s8;
    c.fused = true;
    const grouped_inputs in = make_inputs(c);
    const int K2 = c.N / 2;
    std::vector<std::vector<uint8_t>> p13(in.w13.size()), p2(in.w2.size());
    for (size_t e = 0; e < in.w13.size(); ++e) {
        ASSERT_EQ(native_prepack(c, in.w13[e], c.K, c.N, p13[e]),
                status_t::success);
        ASSERT_EQ(native_prepack(c, in.w2[e], K2, c.N_down, p2[e]),
                status_t::success);
    }
    for (const int algo : {4, 0}) {
        for (const bool fits : {false, true}) {
            SCOPED_TRACE(std::string(algo == 4 ? "ALGO 4" : "AUTO")
                    + (fits ? ", exact capacity" : ", short capacity"));
            AlgoEnvGuard pin(algo);
            reset_grp_matmul_caches();
            const grouped_result r
                    = run(c, in, {}, -1, false, [&](call_args &a) {
                for (size_t i = 0; i < a.weight.size(); ++i) {
                    a.weight[i] = p13[i].data();
                    a.fused.down_weight[i] = p2[i].data();
                    a.params[i].mem_format_b = 'r';
                    a.params[i].reorder_format.format
                            = zendnnl::lowoha::packed_format::native_brgemm;
                }
                a.fused.down_wei_buffer_capacity_bytes
                        = p2[0].size() - (fits ? 0 : 64);
            });
            EXPECT_EQ(r.status == status_t::success, fits);
        }
    }
    reset_grp_matmul_caches();
}

// A transient call whose operations share a weight packs it once and gives
// each operation its own scales: it writes what the call writes at mode 1.
TEST_F(NTileFlatParallelGrouped, TransientCallsShareARepeatedWeight) {
    AlgoEnvGuard pin(4);
    for (const type_case &t : kTypes) {
        if (t.wei == data_type_t::f16 && !fp16_host()) continue;
        SCOPED_TRACE(t.name);
        grouped_case c = case_of(t);
        grouped_inputs in = make_inputs(c);
        // Operations 1 and 3 read operation 0's weight.
        const auto share = [](call_args &a) {
            a.weight[1] = a.weight[0];
            a.weight[3] = a.weight[0];
        };
        reset_grp_matmul_caches();
        const grouped_result kept = run(c, in, {}, -1, false, share);
        ASSERT_EQ(kept.status, status_t::success);
        grouped_case tc = c;
        tc.weight_cache = 0;
        reset_grp_matmul_caches();
        const grouped_result r = run(tc, in, {}, -1, false, share);
        ASSERT_EQ(r.status, status_t::success);
        EXPECT_EQ(r.path, "ntile_flat_parallel");
        EXPECT_EQ(r.values, kept.values);
        EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(), 0u);
    }
    reset_grp_matmul_caches();
}

// At weight cache mode 0, or on weights that may change between calls, a
// call packs its operations' weights for itself: it writes what the call
// writes at mode 1 and leaves no pack, call site or prepack extra behind, on
// raw weights and on native prepacks, plain or fused.
TEST_F(NTileFlatParallelGrouped, TransientCallsKeepNothing) {
    AlgoEnvGuard pin(4);
    for (const type_case &t : kTypes) {
        if (t.wei == data_type_t::f16 && !fp16_host()) continue;
        for (const char *form : {"plain", "fused", "native prepacks",
                     "fused native prepacks"}) {
            const std::string name = form;
            grouped_case c = case_of(t);
            c.fused = name.find("fused") != std::string::npos;
            const bool prepacked = name.find("native") != std::string::npos;
            const int K2 = gated(c.act) ? c.N / 2 : c.N;
            grouped_inputs in = make_inputs(c);
            const grouped_inputs other = make_inputs(c, 11);
            std::vector<std::vector<uint8_t>> p13(in.w13.size()),
                    p2(in.w2.size());
            // The weights of `from`, raw or native-prepacked, in the buffers
            // the calls read.
            const auto load = [&](const grouped_inputs &from) {
                for (size_t e = 0; e < in.w13.size(); ++e) {
                    std::copy(from.w13[e].data.begin(), from.w13[e].data.end(),
                            in.w13[e].data.begin());
                    if (c.fused) {
                        std::copy(from.w2[e].data.begin(),
                                from.w2[e].data.end(), in.w2[e].data.begin());
                    }
                    if (!prepacked) continue;
                    ASSERT_EQ(native_prepack(c, from.w13[e], c.K, c.N, p13[e]),
                            status_t::success);
                    if (!c.fused) continue;
                    ASSERT_EQ(
                            native_prepack(c, from.w2[e], K2, c.N_down, p2[e]),
                            status_t::success);
                }
            };
            const auto edit = [&](call_args &a, const bool constant) {
                for (size_t i = 0; i < a.weight.size(); ++i) {
                    if (!constant) a.wconst[i] = false;
                    if (!prepacked) continue;
                    a.weight[i] = p13[i].data();
                    if (c.fused) a.fused.down_weight[i] = p2[i].data();
                    a.params[i].mem_format_b = 'r';
                    a.params[i].reorder_format.format
                            = zendnnl::lowoha::packed_format::native_brgemm;
                }
            };
            // The last operation is a prepack extra.
            const int active = static_cast<int>(c.M.size()) - 1;
            for (const bool constant : {true, false}) {
                SCOPED_TRACE(name + " " + t.name
                        + (constant ? ", weight cache mode 0"
                                    : ", non-constant weights"));
                // A call that keeps its packs, then other weights at the
                // same addresses, without a flush.
                ASSERT_NO_FATAL_FAILURE(load(in));
                reset_grp_matmul_caches();
                ASSERT_EQ(run(c, in, {}, active, false,
                                  [&](call_args &a) {
                    edit(a, true);
                }).status,
                        status_t::success);
                const size_t packs = mm::test_api::ntile_flat_parallel_packs();
                const size_t sites
                        = mm::test_api::ntile_flat_parallel_call_sites();
                const int live
                        = mm::test_api::s_ntile_flat_parallel_live_packs.load();
                ASSERT_GT(packs, 0u);
                const grouped_inputs first = in;
                ASSERT_NO_FATAL_FAILURE(load(other));
                grouped_case tc = c;
                if (constant) tc.weight_cache = 0;
                const grouped_result r = run(tc, in, {}, active, false,
                        [&](call_args &a) { edit(a, constant); });
                ASSERT_EQ(r.status, status_t::success);
                EXPECT_EQ(r.path, "ntile_flat_parallel");
                EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(), packs);
                EXPECT_EQ(
                        mm::test_api::ntile_flat_parallel_call_sites(), sites);
                EXPECT_EQ(mm::test_api::s_ntile_flat_parallel_live_packs.load(),
                        live);
                // A fresh call on the other weights.
                reset_grp_matmul_caches();
                const grouped_result want = run(c, in, {}, active, false,
                        [&](call_args &a) { edit(a, true); });
                ASSERT_EQ(want.status, status_t::success);
                EXPECT_EQ(r.values, want.values);
                ASSERT_NO_FATAL_FAILURE(load(first));
            }
        }
    }
    reset_grp_matmul_caches();
}

// The first call packs its experts and the prepack extras; a call of other
// experts of the same weights packs nothing; the flush drops every pack.
TEST_F(NTileFlatParallelGrouped, PacksTheExtrasOnceAndFlushes) {
    grouped_case c;
    c.wei = data_type_t::s8;
    c.fused = true;
    c.M = {2, 3, 4, 1};
    const grouped_inputs in = make_inputs(c);
    AlgoEnvGuard pin(4);
    reset_grp_matmul_caches();
    ASSERT_EQ(mm::test_api::ntile_flat_parallel_packs(), 0u);
    const grouped_result first = run(c, in, {0, 1, 2, 3}, /*active=*/2);
    ASSERT_EQ(first.status, status_t::success);
    EXPECT_EQ(first.path, "ntile_flat_parallel");
    EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(), 8u);
    const grouped_result other = run(c, in, {3, 2, 1, 0}, /*active=*/2);
    ASSERT_EQ(other.status, status_t::success);
    EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(), 8u);
    // The packs a call made agree with the ones made for the whole set.
    reset_grp_matmul_caches();
    EXPECT_EQ(run(c, in, {3, 2, 1, 0}, /*active=*/2).values, other.values);
    mm::clear_grp_matmul_weight_caches();
    EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(), 0u);
    reset_grp_matmul_caches();
}

// Calls that name the same weights, in any order and with other experts
// given rows, share one call site, and write what calls through the store
// alone write.
TEST_F(NTileFlatParallelGrouped, CallsNamingTheSameWeightsShareOneSite) {
    for (const data_type_t wei : {data_type_t::bf16, data_type_t::s8}) {
        SCOPED_TRACE(wei == data_type_t::s8 ? "da8w8" : "bf16");
        grouped_case c;
        c.wei = wei;
        c.fused = true;
        c.M = {2, 3, 4, 1};
        const grouped_inputs in = make_inputs(c);
        AlgoEnvGuard pin(4);
        reset_grp_matmul_caches();
        const grouped_result first = run(c, in, {0, 1, 2, 3}, /*active=*/2);
        ASSERT_EQ(first.status, status_t::success);
        EXPECT_EQ(mm::test_api::ntile_flat_parallel_call_sites(), 1u);
        EXPECT_EQ(run(c, in, {0, 1, 2, 3}, 2).values, first.values);
        const grouped_result other = run(c, in, {3, 2, 1, 0}, 2);
        ASSERT_EQ(other.status, status_t::success);
        EXPECT_EQ(mm::test_api::ntile_flat_parallel_call_sites(), 1u);
        reset_grp_matmul_caches();
        EXPECT_EQ(run(c, in, {3, 2, 1, 0}, 2).values, other.values);
        mm::clear_grp_matmul_weight_caches();
        EXPECT_EQ(mm::test_api::ntile_flat_parallel_call_sites(), 0u);
    }
    reset_grp_matmul_caches();
}

// Extras named without their weight scales, as frameworks pass them, are
// packed on the first call all the same; an extra that later gets rows
// packs nothing more, and both calls write what AUTO writes.
TEST_F(NTileFlatParallelGrouped, PacksExtrasThatComeWithoutTheirScales) {
    for (const data_type_t wei : {data_type_t::s8, data_type_t::s4}) {
        SCOPED_TRACE(wei == data_type_t::s8 ? "da8w8" : "w4a8");
        grouped_case c;
        c.wei = wei;
        c.fused = true;
        c.M = {2, 3, 4, 1};
        const grouped_inputs in = make_inputs(c);
        reset_grp_matmul_caches();
        std::vector<grouped_result> requested;
        {
            AlgoEnvGuard pin(4);
            requested.push_back(run(c, in, {0, 1, 2, 3}, 2, true));
            ASSERT_EQ(requested.back().status, status_t::success);
            EXPECT_EQ(requested.back().path, "ntile_flat_parallel");
            EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(), 8u);
            requested.push_back(run(c, in, {2, 3, 0, 1}, 2, true));
            ASSERT_EQ(requested.back().status, status_t::success);
            EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(), 8u);
        }
        reset_grp_matmul_caches();
        AlgoEnvGuard pin(0);
        expect_close(requested[0], run(c, in, {0, 1, 2, 3}, 2, true), 0.03);
        expect_close(requested[1], run(c, in, {2, 3, 0, 1}, 2, true), 0.03);
        reset_grp_matmul_caches();
    }
}

/// Every value of `r` is NaN, Op1's rows in the caller's `dst` included: the
/// call wrote none of its rows.
bool unwritten(const grouped_result &r) {
    const auto nan = [](const float v) { return std::isnan(v); };
    return !r.values.empty()
            && std::all_of(r.values.begin(), r.values.end(), nan)
            && std::all_of(r.op1.begin(), r.op1.end(), nan);
}

// DA8W8 calls write what AUTO writes with either source kernel, and run the
// one pinned.
TEST_F(NTileFlatParallelGrouped, MatchesAutoWithEitherDa8w8SourceKernel) {
    auto &u8_calls = mm::test_api::s_ntile_flat_parallel_u8_src_calls;
    for (const bool src_s8 : {false, true}) {
        for (const int u8 : {0, 1}) {
            for (const bool fused : {false, true}) {
                SCOPED_TRACE(std::string(src_s8 ? "s8 rows" : "bf16 rows")
                        + (u8 ? " u8 kernels" : " s8 kernels")
                        + (fused ? " fused" : ""));
                hook_pin kernels(
                        mm::test_api::s_ntile_flat_parallel_u8_src_override,
                        u8);
                hook_pin capture(
                        mm::test_api::s_capture_ntile_flat_parallel, true);
                const uint64_t before = u8_calls.load();
                grouped_case c;
                c.wei = data_type_t::s8;
                c.src_s8 = src_s8;
                c.fused = fused;
                c.bias = true;
                ASSERT_NO_FATAL_FAILURE(check_against_auto(c));
                EXPECT_EQ(u8_calls.load() - before, u8 ? 1u : 0u);
            }
        }
    }
}

// Both decode schedules, at every team size, write the same bytes.
TEST_F(NTileFlatParallelGrouped, DecodeSchedulesAndTeamSizesWriteTheSameBytes) {
    AlgoEnvGuard pin(4);
    for (const type_case &t : kTypes) {
        if (t.wei == data_type_t::f16 && !fp16_host()) continue;
        SCOPED_TRACE(t.name);
        grouped_case c = case_of(t);
        c.fused = true;
        const grouped_inputs in = make_inputs(c);
        reset_grp_matmul_caches();
        std::vector<float> first;
        for (const int threads : {1, 3, 7}) {
            for (const int own : {0, 1}) {
                SCOPED_TRACE(std::to_string(threads) + " threads"
                        + (own ? " own units first" : " queue order"));
                hook_pin schedule(
                        mm::test_api::s_ntile_flat_parallel_own_units_override,
                        own);
                c.threads = threads;
                // Op1's rows are the scratch's: no call reads another's.
                mm::ntile_flat_parallel::reset_thread_local_scratch();
                const grouped_result r = run(c, in);
                ASSERT_EQ(r.status, status_t::success);
                EXPECT_EQ(r.path, "ntile_flat_parallel");
                if (first.empty()) {
                    first = r.values;
                } else {
                    EXPECT_EQ(r.values, first);
                }
            }
        }
    }
    reset_grp_matmul_caches();
}

/// Reads `text` as N-tile flat parallel's config and drops every plan made
/// under the last.
void use_ntile_flat_parallel_config(const char *text) {
    mm::test_api::set_ntile_flat_parallel_config(text);
    mm::ntile_flat_parallel::flush();
    reset_grp_matmul_caches();
}

void use_ntile_flat_parallel_tuning(const char *file) {
    mm::test_api::set_ntile_flat_parallel_tuning(nullptr, file);
    mm::ntile_flat_parallel::flush();
    reset_grp_matmul_caches();
}

/// Reads the environment's config again when it goes, as a test that
/// `ASSERT`s out of its loop still must.
struct config_restore {
    ~config_restore() { use_ntile_flat_parallel_config(nullptr); }
};

// Every N-tile flat parallel setting changes only how a call's work is cut,
// ordered and staged, so each writes the same bytes as the defaults, in both
// phases.
TEST_F(NTileFlatParallelGrouped, SettingsWriteTheSameBytes) {
    AlgoEnvGuard pin(4);
    const config_restore restore;
    const char *const configs[] = {
            "units=1,prompt_units=1",
            "units=8,prompt_units=12",
            "sweep_rows=1",
            "sweep_rows=100000",
            "unit_order=queue",
            "unit_order=own",
            "heavy_light=off",
            "l2_frac=0.25,subtile_rows=4",
            "l2_frac=1",
            "u8_src=on",
            "u8_src=off",
            "wait_spins=0",
            "share_mib=0",
            "share_mib=0,share_chunks=1024",
            "share_chunks=1",
            "share_mib=0,share_chunks=64,sweep_rows=100000",
            "share_min_steps=1",
            "share_min_steps=1024,share_mib=0,share_chunks=1024",
            "cost_wei_mult=0",
            "cost_wei_mult=100000",
            "chunk_rows=0",
            "chunk_rows=1048576",
            "e=1-100000,topk=1-64,h=1-100000,i=1-100000:units=1,prompt_units="
            "1,chunk_rows=8",
            "phase=decode,active=1-100000:units=1,cost_wei_mult=1;phase=prompt,"
            "max_rows=1-100000:prompt_units=1,chunk_rows=1024",
            "e=99999:units=1",
    };
    // A tuning file's entries, each taken whole by the calls it holds for.
    const char *const tuning = R"({
  "format": "zendnnl-grp-matmul-ntile-flat-parallel-tuning", "version": 1,
  "entries": [
    {"id": "prompt", "match": {"phase": "prompt"},
     "config": {"prompt_units": 1, "chunk_rows": 0, "cost_wei_mult": 0}},
    {"id": "any",
     "config": {"units": 1, "share_mib": 0, "share_chunks": 1024,
                "share_min_steps": 1}}]})";
    for (const type_case &t : kTypes) {
        if (t.wei == data_type_t::f16 && !fp16_host()) continue;
        for (const bool prompt : {false, true}) {
            SCOPED_TRACE(
                    std::string(t.name) + (prompt ? " prompt" : " decode"));
            grouped_case c = case_of(t);
            c.fused = true;
            if (prompt) c.M = {70, 3, 0, 129};
            const grouped_inputs in = make_inputs(c);
            use_ntile_flat_parallel_config("");
            // Op1's rows are the scratch's: no call reads another's.
            mm::ntile_flat_parallel::reset_thread_local_scratch();
            const grouped_result first = run(c, in);
            ASSERT_EQ(first.status, status_t::success);
            for (const char *config : configs) {
                SCOPED_TRACE(config);
                use_ntile_flat_parallel_config(config);
                EXPECT_TRUE(mm::test_api::ntile_flat_parallel_config_warnings()
                                    .empty());
                mm::ntile_flat_parallel::reset_thread_local_scratch();
                const grouped_result r = run(c, in);
                ASSERT_EQ(r.status, status_t::success);
                EXPECT_EQ(r.path, "ntile_flat_parallel");
                EXPECT_EQ(r.values, first.values);
            }
            {
                SCOPED_TRACE("tuning file");
                const std::string path = ::testing::TempDir() + "gmm_bytes."
                        + std::to_string(std::random_device {}()) + ".json";
                std::ofstream(path) << tuning;
                use_ntile_flat_parallel_tuning(path.c_str());
                const size_t warnings
                        = mm::test_api::ntile_flat_parallel_config_warnings()
                                  .size();
                mm::ntile_flat_parallel::reset_thread_local_scratch();
                const grouped_result r = run(c, in);
                std::remove(path.c_str());
                use_ntile_flat_parallel_config("");
                EXPECT_EQ(warnings, 0u);
                ASSERT_EQ(r.status, status_t::success);
                EXPECT_EQ(r.path, "ntile_flat_parallel");
                EXPECT_EQ(r.values, first.values);
            }
        }
    }
}

// The call settings reach the unit queue: units per thread in decode and in
// prompt, which follow the call's phase whatever sweeps, and the rows above
// which units sweep.
TEST_F(NTileFlatParallelGrouped, CallSettingsReachTheQueue) {
    AlgoEnvGuard pin(4);
    const config_restore restore;
    hook_pin capture(mm::test_api::s_capture_ntile_flat_parallel, true);
    const auto queue_of = [](const char *config, const grouped_case &c) {
        use_ntile_flat_parallel_config(config);
        const grouped_result r = run(c, make_inputs(c));
        EXPECT_EQ(r.status, status_t::success);
        return std::make_pair(
                mm::test_api::s_ntile_flat_parallel_last_units.load(),
                mm::test_api::s_ntile_flat_parallel_last_sweep.load());
    };
    grouped_case decode;
    decode.wei = data_type_t::bf16;
    decode.threads = 8;
    grouped_case prompt = decode;
    prompt.M = {70, 3, 0, 129};
    const auto d1 = queue_of("units=1", decode);
    const auto d8 = queue_of("units=8", decode);
    EXPECT_FALSE(d1.second);
    EXPECT_LT(d1.first, d8.first);
    EXPECT_TRUE(queue_of("sweep_rows=1", decode).second);
    const auto p1 = queue_of("prompt_units=1", prompt);
    const auto p12 = queue_of("prompt_units=12", prompt);
    EXPECT_TRUE(p1.second);
    EXPECT_LT(p1.first, p12.first);
    EXPECT_FALSE(queue_of("sweep_rows=1000", prompt).second);
    EXPECT_LT(queue_of("sweep_rows=1,units=1,prompt_units=12", decode).first,
            queue_of("sweep_rows=1,units=8,prompt_units=12", decode).first);
    EXPECT_LT(queue_of("sweep_rows=1000,units=12,prompt_units=1", prompt).first,
            queue_of("sweep_rows=1000,units=12,prompt_units=12", prompt).first);
}

// A compact call's `e` is its layer's experts, not the operations it runs, so
// an entry for the layer applies whatever the routing.
TEST_F(NTileFlatParallelGrouped, ACompactCallMatchesItsLayersExperts) {
    AlgoEnvGuard pin(4);
    const config_restore restore;
    hook_pin capture(mm::test_api::s_capture_ntile_flat_parallel, true);
    grouped_case c;
    c.wei = data_type_t::bf16;
    c.threads = 8;
    const grouped_inputs in = make_inputs(c);
    const int all = static_cast<int>(in.M.size());
    const auto sweeps = [&](const std::string &config) {
        use_ntile_flat_parallel_config(config.c_str());
        mm::test_api::s_ntile_flat_parallel_last_units.store(0);
        const grouped_result r = run(c, in, {}, all - 1);
        EXPECT_EQ(r.status, status_t::success);
        EXPECT_EQ(r.path, "ntile_flat_parallel");
        EXPECT_GT(mm::test_api::s_ntile_flat_parallel_last_units.load(), 0);
        return mm::test_api::s_ntile_flat_parallel_last_sweep.load();
    };
    ASSERT_FALSE(sweeps(""));
    ASSERT_TRUE(sweeps("sweep_rows=1"));
    EXPECT_TRUE(sweeps("e=" + std::to_string(all) + ":sweep_rows=1"));
    EXPECT_FALSE(sweeps("e=" + std::to_string(all - 1) + ":sweep_rows=1"));
}

// A call that does not sweep is planned shared from share_mib MiB of weights
// per thread, with more than one chunk a unit allowed; a sweeping call never
// is.
TEST_F(NTileFlatParallelGrouped, TheShareSettingsReachTheQueue) {
    AlgoEnvGuard pin(4);
    const config_restore restore;
    hook_pin capture(mm::test_api::s_capture_ntile_flat_parallel, true);
    const auto shared = [](const std::string &config, const grouped_case &c) {
        use_ntile_flat_parallel_config(config.c_str());
        // Values the call's plan must overwrite.
        mm::test_api::s_ntile_flat_parallel_last_shared.store(true);
        mm::test_api::s_ntile_flat_parallel_last_units.store(0);
        const grouped_result r = run(c, make_inputs(c));
        EXPECT_EQ(r.status, status_t::success);
        EXPECT_EQ(r.path, "ntile_flat_parallel");
        EXPECT_GT(mm::test_api::s_ntile_flat_parallel_last_units.load(), 0);
        return mm::test_api::s_ntile_flat_parallel_last_shared.load();
    };
    grouped_case decode;
    decode.wei = data_type_t::bf16;
    decode.threads = 8;
    grouped_case prompt = decode;
    prompt.M = {70, 3, 0, 129};
    // The decode call's weights per thread: three experts' N x K BF16
    // weights over its threads.
    const double mib
            = 3.0 * decode.N * decode.K * 2 / decode.threads / (1 << 20);
    EXPECT_TRUE(shared("share_mib=" + std::to_string(mib * 0.99), decode));
    EXPECT_FALSE(shared("share_mib=" + std::to_string(mib * 1.01), decode));
    EXPECT_FALSE(shared("", decode));
    EXPECT_FALSE(shared("share_mib=0,share_chunks=1", decode));
    EXPECT_FALSE(shared("share_mib=0", prompt));
    EXPECT_TRUE(shared("share_mib=0,sweep_rows=1000", prompt));
}

// At one, two and three threads a shared call's units are cut into several
// chunks, which the other threads take too, under both decode schedules:
// every planned chunk runs once, and each call writes the bytes of the
// unshared one.
TEST_F(NTileFlatParallelGrouped, SharedChunksWriteTheSameBytes) {
    AlgoEnvGuard pin(4);
    const config_restore restore;
    hook_pin capture(mm::test_api::s_capture_ntile_flat_parallel, true);
    for (const type_case &t : kTypes) {
        if (t.wei == data_type_t::f16 && !fp16_host()) continue;
        SCOPED_TRACE(t.name);
        grouped_case c = case_of(t);
        c.fused = true;
        const grouped_inputs in = make_inputs(c);
        for (const int threads : {1, 2, 3}) {
            c.threads = threads;
            use_ntile_flat_parallel_config("share_chunks=1");
            mm::ntile_flat_parallel::reset_thread_local_scratch();
            const grouped_result first = run(c, in);
            ASSERT_EQ(first.status, status_t::success);
            for (const char *config :
                    {"share_mib=0", "share_mib=0,share_chunks=1024"}) {
                for (const int own : {0, 1}) {
                    SCOPED_TRACE(std::string(config) + ", "
                            + std::to_string(threads) + " threads"
                            + (own ? ", own units first" : ", queue order"));
                    hook_pin schedule(
                            mm::test_api::
                                    s_ntile_flat_parallel_own_units_override,
                            own);
                    use_ntile_flat_parallel_config(config);
                    mm::ntile_flat_parallel::reset_thread_local_scratch();
                    mm::test_api::s_ntile_flat_parallel_chunks_run.store(0);
                    const grouped_result r = run(c, in);
                    ASSERT_EQ(r.status, status_t::success);
                    EXPECT_EQ(r.path, "ntile_flat_parallel");
                    EXPECT_TRUE(mm::test_api::s_ntile_flat_parallel_last_shared
                                        .load());
                    const uint64_t planned
                            = mm::test_api::s_ntile_flat_parallel_last_chunks
                                      .load();
                    EXPECT_GT(planned,
                            static_cast<uint64_t>(
                                    mm::test_api::
                                            s_ntile_flat_parallel_last_units
                                                    .load()));
                    EXPECT_EQ(mm::test_api::s_ntile_flat_parallel_chunks_run
                                      .load(),
                            planned);
                    EXPECT_EQ(r.values, first.values);
                }
            }
        }
    }
}

// A unit whose first chunk its thread holds unfinished is finished by
// another thread, which takes its chunks still free once every unit is
// taken, and the call writes the unshared bytes.  The call has no W2 units,
// so no other thread waits on the held unit's run before it gets there.
TEST_F(NTileFlatParallelGrouped, AHeldUnitIsFinishedByAnotherThread) {
    AlgoEnvGuard pin(4);
    const config_restore restore;
    hook_pin capture(mm::test_api::s_capture_ntile_flat_parallel, true);
    for (const type_case &t : kTypes) {
        if (t.wei == data_type_t::f16 && !fp16_host()) continue;
        SCOPED_TRACE(t.name);
        grouped_case c = case_of(t);
        c.fused = false;
        const grouped_inputs in = make_inputs(c);
        for (const int threads : {2, 3}) {
            c.threads = threads;
            use_ntile_flat_parallel_config("share_chunks=1");
            mm::ntile_flat_parallel::reset_thread_local_scratch();
            const grouped_result first = run(c, in);
            ASSERT_EQ(first.status, status_t::success);
            for (const int own : {0, 1}) {
                SCOPED_TRACE(std::to_string(threads) + " threads"
                        + (own ? ", own units first" : ", queue order"));
                hook_pin schedule(
                        mm::test_api::s_ntile_flat_parallel_own_units_override,
                        own);
                // The queue's first unit: with one unit per thread, the
                // heaviest expert's W13 columns, two chunks of 128.
                hook_pin hold(mm::test_api::s_ntile_flat_parallel_hold_unit, 0);
                use_ntile_flat_parallel_config(
                        "share_mib=0,share_chunks=1024,units=1");
                mm::ntile_flat_parallel::reset_thread_local_scratch();
                mm::test_api::s_ntile_flat_parallel_held_unit_shared.store(
                        false);
                mm::test_api::s_ntile_flat_parallel_chunks_run.store(0);
                const grouped_result r = run(c, in);
                ASSERT_EQ(r.status, status_t::success);
                EXPECT_EQ(r.path, "ntile_flat_parallel");
                EXPECT_TRUE(mm::test_api::s_ntile_flat_parallel_held_unit_shared
                                    .load());
                EXPECT_EQ(mm::test_api::s_ntile_flat_parallel_chunks_run.load(),
                        mm::test_api::s_ntile_flat_parallel_last_chunks.load());
                EXPECT_EQ(r.values, first.values);
            }
        }
    }
}

// Where no test pin does, the u8_src setting picks DA8W8's source kernels.
TEST_F(NTileFlatParallelGrouped, TheU8SourceSettingPicksTheKernels) {
    AlgoEnvGuard pin(4);
    const config_restore restore;
    auto &u8_calls = mm::test_api::s_ntile_flat_parallel_u8_src_calls;
    for (const bool on : {false, true}) {
        SCOPED_TRACE(on ? "u8_src=on" : "u8_src=off");
        use_ntile_flat_parallel_config(on ? "u8_src=on" : "u8_src=off");
        hook_pin capture(mm::test_api::s_capture_ntile_flat_parallel, true);
        const uint64_t before = u8_calls.load();
        grouped_case c;
        c.wei = data_type_t::s8;
        const grouped_result r = run(c, make_inputs(c));
        ASSERT_EQ(r.status, status_t::success);
        EXPECT_EQ(u8_calls.load() - before, on ? 1u : 0u);
    }
}

// New scale buffers for weights already packed give the call their values;
// the weights' packs stay.
TEST_F(NTileFlatParallelGrouped, MovedScalesKeepTheWeightPacks) {
    for (const type_case &t : kTypes) {
        if (!quantized(case_of(t))) continue;
        SCOPED_TRACE(t.name);
        grouped_case c = case_of(t);
        c.fused = true;
        const grouped_inputs in = make_inputs(c);
        std::vector<std::vector<float>> up, down;
        for (const auto &w : in.w13) {
            up.push_back(w.scale);
            for (float &v : up.back())
                v *= 1.25f;
        }
        for (const auto &w : in.w2) {
            down.push_back(w.scale);
            for (float &v : down.back())
                v *= 0.8f;
        }
        const auto moved = [&](call_args &a) {
            for (size_t i = 0; i < a.params.size(); ++i)
                a.params[i].quant_params.wei_scale.buff = up[i].data();
            for (size_t i = 0; i < a.fused.down_scale.size(); ++i)
                a.fused.down_scale[i].buff = down[i].data();
        };
        reset_grp_matmul_caches();
        grouped_result before, after;
        {
            AlgoEnvGuard pin(4);
            before = run(c, in);
            ASSERT_EQ(before.status, status_t::success);
            const size_t packs = mm::test_api::ntile_flat_parallel_packs();
            after = run(c, in, {}, -1, false, moved);
            ASSERT_EQ(after.status, status_t::success);
            EXPECT_EQ(after.path, "ntile_flat_parallel");
            EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(), packs);
        }
        EXPECT_NE(after.values, before.values);
        reset_grp_matmul_caches();
        AlgoEnvGuard pin(0);
        expect_close(after, run(c, in, {}, -1, false, moved), 0.03);
        reset_grp_matmul_caches();
    }
}

// A call site serves an expert only with the scales its pack holds: a call
// that moves one projection's scales, the other's staying, writes what it
// writes on fresh packs.
TEST_F(NTileFlatParallelGrouped, ACallSiteServesOnlyTheScalesItWasMadeWith) {
    for (const type_case &t : kTypes) {
        if (!quantized(case_of(t))) continue;
        // 0: a call without a down projection moves W13's scales; 1 and 2: a
        // fused call moves W13's and W2's alone.
        for (const int moves : {0, 1, 2}) {
            SCOPED_TRACE(std::string(t.name) + " moves "
                    + (moves == 0                ? "W13, not fused"
                                    : moves == 1 ? "W13"
                                                 : "W2"));
            grouped_case c = case_of(t);
            c.fused = moves > 0;
            const grouped_inputs in = make_inputs(c);
            std::vector<std::vector<float>> up, down;
            for (const auto &w : in.w13) {
                up.push_back(w.scale);
                for (float &v : up.back())
                    v *= 1.25f;
            }
            for (const auto &w : in.w2) {
                down.push_back(w.scale);
                for (float &v : down.back())
                    v *= 0.8f;
            }
            const auto moved = [&](call_args &a) {
                for (size_t i = 0; moves < 2 && i < a.params.size(); ++i)
                    a.params[i].quant_params.wei_scale.buff = up[i].data();
                for (size_t i = 0; moves == 2 && i < a.fused.down_scale.size();
                        ++i)
                    a.fused.down_scale[i].buff = down[i].data();
            };
            AlgoEnvGuard pin(4);
            reset_grp_matmul_caches();
            const grouped_result before = run(c, in);
            ASSERT_EQ(before.status, status_t::success);
            const grouped_result after = run(c, in, {}, -1, false, moved);
            ASSERT_EQ(after.status, status_t::success);
            EXPECT_EQ(after.path, "ntile_flat_parallel");
            EXPECT_NE(after.values, before.values);
            reset_grp_matmul_caches();
            const grouped_result fresh = run(c, in, {}, -1, false, moved);
            ASSERT_EQ(fresh.status, status_t::success);
            EXPECT_EQ(after.values, fresh.values)
                    << "the site served the old scales";
        }
    }
    reset_grp_matmul_caches();
}

// Calls that name only their experts with rows, each pair in turn, with the
// scales in other buffers every time: the store keeps one scaled pack per
// weight, and no call site keeps one the store replaced.
TEST_F(NTileFlatParallelGrouped, MovedScalesLeaveOneScaledPackPerWeight) {
    grouped_case c;
    c.wei = data_type_t::s8;
    c.fused = true;
    c.M = {2, 3, 4, 1};
    const int E = static_cast<int>(c.M.size());
    const grouped_inputs in = make_inputs(c);
    // Three buffers of each expert's scales.
    std::vector<std::vector<std::vector<float>>> up(3), down(3);
    for (int k = 0; k < 3; ++k) {
        for (int e = 0; e < E; ++e) {
            up[k].push_back(in.w13[e].scale);
            down[k].push_back(in.w2[e].scale);
        }
    }
    const auto &live = mm::test_api::s_ntile_flat_parallel_live_packs;
    AlgoEnvGuard pin(4);
    reset_grp_matmul_caches();
    ASSERT_EQ(live.load(), 0);
    for (int i = 0; i < 4 * E; ++i) {
        const std::vector<int> order {i % E, (i + 1) % E};
        const int k = i % 3;
        const grouped_result r
                = run(c, in, order, -1, false, [&](call_args &a) {
            for (size_t j = 0; j < order.size(); ++j) {
                a.params[j].quant_params.wei_scale.buff
                        = up[k][order[j]].data();
                a.fused.down_scale[j].buff = down[k][order[j]].data();
            }
        });
        ASSERT_EQ(r.status, status_t::success);
        EXPECT_EQ(r.path, "ntile_flat_parallel");
    }
    // A bare and a scaled pack of each W13 and W2 weight.
    EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(),
            static_cast<size_t>(2 * E));
    EXPECT_EQ(live.load(), 2 * 2 * E);
    reset_grp_matmul_caches();
    EXPECT_EQ(live.load(), 0);
}

// At most 1,024 call sites and 4,096 pools whose prepack extras were packed
// are kept: one more drops them all.
TEST_F(NTileFlatParallelGrouped, CallSitesAndPoolFingerprintsAreBounded) {
    grouped_case c;
    c.act = act_t::none;
    c.K = 32;
    c.N = 32;
    c.M.assign(48, 1);
    const int E = static_cast<int>(c.M.size());
    const grouped_inputs in = make_inputs(c);
    AlgoEnvGuard pin(4);
    reset_grp_matmul_caches();
    // Each pair of experts is a site of its own.
    size_t calls = 0;
    for (int a = 0; a < E && calls <= 1024; ++a) {
        for (int b = a + 1; b < E && calls <= 1024; ++b) {
            ASSERT_EQ(run(c, in, {a, b}).status, status_t::success);
            ++calls;
            if (calls == 1024) {
                ASSERT_EQ(
                        mm::test_api::ntile_flat_parallel_call_sites(), 1024u);
            }
        }
    }
    EXPECT_EQ(mm::test_api::ntile_flat_parallel_call_sites(), 1u);
    reset_grp_matmul_caches();
    // Each pair with a third expert as its extra is a pool of its own.
    calls = 0;
    for (int a = 0; a < E && calls <= 4096; ++a) {
        for (int b = a + 1; b < E && calls <= 4096; ++b) {
            for (int x = b + 1; x < E && calls <= 4096; ++x) {
                ASSERT_EQ(run(c, in, {a, b, x}, 2).status, status_t::success);
                ++calls;
                if (calls == 4096) {
                    ASSERT_EQ(mm::test_api::ntile_flat_parallel_warmed_pools(),
                            4096u);
                }
            }
        }
    }
    EXPECT_EQ(mm::test_api::ntile_flat_parallel_warmed_pools(), 1u);
    reset_grp_matmul_caches();
}

// A call site serves only calls of the tile plans it holds: the same weights
// with another activation, other source kernels or source scales of other
// groups make a second site, and the second call writes what it writes on
// fresh packs.
TEST_F(NTileFlatParallelGrouped, ACallSiteServesOnlyTheCallsOfItsPlans) {
    auto &u8 = mm::test_api::s_ntile_flat_parallel_u8_src_override;
    for (const int change : {0, 1, 2}) {
        SCOPED_TRACE(change == 0      ? "activation"
                        : change == 1 ? "source kernels"
                                      : "source scale groups");
        grouped_case first;
        first.wei = data_type_t::s8;
        first.s8_groups = change == 2;
        grouped_case second = first;
        int u8_first = 0, u8_second = 0;
        if (change == 0) second.act = act_t::gelu_and_mul;
        if (change == 1) u8_second = 1;
        if (change == 2) second.src_groups = true;
        const grouped_inputs in = make_inputs(second);
        AlgoEnvGuard pin(4);
        reset_grp_matmul_caches();
        {
            hook_pin kernels(u8, u8_first);
            ASSERT_EQ(run(first, in).status, status_t::success);
        }
        grouped_result again, fresh;
        {
            hook_pin kernels(u8, u8_second);
            again = run(second, in);
            ASSERT_EQ(again.status, status_t::success);
            EXPECT_EQ(mm::test_api::ntile_flat_parallel_call_sites(), 2u);
            reset_grp_matmul_caches();
            fresh = run(second, in);
            ASSERT_EQ(fresh.status, status_t::success);
        }
        EXPECT_EQ(again.values, fresh.values)
                << "the second call ran on the first call's plans";
    }
    reset_grp_matmul_caches();
}

// One set of weight buffers read at two shapes, [K, N] and then [N, K] with K
// and N swapped, makes two call sites: the second call writes what it writes
// on fresh packs.
TEST_F(NTileFlatParallelGrouped, OneSetOfBuffersAtTwoShapesMakesTwoCallSites) {
    grouped_case wide;
    wide.K = 192;
    wide.N = 256;
    grouped_case tall = wide;
    tall.K = 256;
    tall.N = 192;
    tall.trans = true;
    const grouped_inputs in = make_inputs(wide);
    const grouped_inputs in_tall = make_inputs(tall);
    const auto same_buffers = [&](call_args &a) {
        for (size_t i = 0; i < a.weight.size(); ++i)
            a.weight[i] = in.w13[i].data.data();
    };
    AlgoEnvGuard pin(4);
    reset_grp_matmul_caches();
    ASSERT_EQ(run(wide, in).status, status_t::success);
    const grouped_result second
            = run(tall, in_tall, {}, -1, false, same_buffers);
    ASSERT_EQ(second.status, status_t::success);
    EXPECT_EQ(second.path, "ntile_flat_parallel");
    EXPECT_EQ(mm::test_api::ntile_flat_parallel_call_sites(), 2u);
    reset_grp_matmul_caches();
    const grouped_result fresh
            = run(tall, in_tall, {}, -1, false, same_buffers);
    ASSERT_EQ(fresh.status, status_t::success);
    EXPECT_EQ(second.values, fresh.values)
            << "the second shape ran on the first one's packs";
    reset_grp_matmul_caches();
}

// A pack that runs out of memory fails its call with a memory status and
// writes nothing; the next call packs and runs.
TEST_F(NTileFlatParallelGrouped,
        RunningOutOfMemoryWhilePackingFailsOnlyThatCall) {
    grouped_case c;
    c.wei = data_type_t::s8;
    c.fused = true;
    const grouped_inputs in = make_inputs(c);
    AlgoEnvGuard pin(4);
    reset_grp_matmul_caches();
    {
        hook_pin fails(mm::ntile_flat_parallel::nr32::test_api::
                               s_pack_allocation_fails,
                true);
        const grouped_result r = run(c, in);
        EXPECT_EQ(r.status, status_t::memory_bad_storage);
        ASSERT_FALSE(r.op1.empty());
        EXPECT_TRUE(unwritten(r));
        EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(), 0u);
    }
    const grouped_result r = run(c, in);
    EXPECT_EQ(r.status, status_t::success);
    EXPECT_EQ(r.path, "ntile_flat_parallel");
    reset_grp_matmul_caches();
}

// At weight cache mode 2, while N-tile flat parallel is requested for a phase,
// the calls it does not serve (the other phase's, of one operation or more)
// leave the caller's weights raw, and its own calls are served.
// A plain call of one operation, with a gated activation or none, in the
// phase N-tile flat parallel is not requested for, runs at weight cache mode
// 2 and leaves its weights raw: N-tile flat parallel's call in its own phase
// then writes, on what the call left, what it writes on untouched copies.
TEST_F(NTileFlatParallelGrouped,
        CallsOfOneOperationOfTheOtherPhaseLeaveTheWeightsRaw) {
    config_.set_weight_cache(2);
    AlgoEnvGuard global(0);
    AutoDecodeAlgoOverride decode_phase(4);
    for (const type_case &t : kTypes) {
        if (t.wei == data_type_t::f16 && !fp16_host()) continue;
        for (const act_t act : {act_t::none, act_t::silu_and_mul}) {
            SCOPED_TRACE(std::string(t.name) + " " + activation_label(act));
            grouped_case prompt = case_of(t);
            prompt.act = act;
            prompt.weight_cache = 2;
            prompt.M = {300};
            grouped_case decode = prompt;
            decode.M = {5};
            grouped_inputs in = make_inputs(prompt);
            grouped_inputs din = make_inputs(decode);
            const std::vector<weight_t> untouched = in.w13;
            reset_grp_matmul_caches();
            const grouped_result p = run(prompt, in);
            ASSERT_EQ(p.status, status_t::success);
            EXPECT_NE(p.path, "ntile_flat_parallel");
            EXPECT_TRUE(in.w13[0].data == untouched[0].data)
                    << "the call packed its weight in place";
            din.w13 = in.w13;
            const grouped_result got = run(decode, din);
            ASSERT_EQ(got.status, status_t::success);
            EXPECT_EQ(got.path, "ntile_flat_parallel");
            reset_grp_matmul_caches();
            din.w13 = untouched;
            const grouped_result want = run(decode, din);
            ASSERT_EQ(want.status, status_t::success);
            EXPECT_EQ(got.values, want.values);
        }
    }
    mm::clear_grp_matmul_weight_caches();
    reset_grp_matmul_caches();
}

// At weight cache mode 2, while N-tile flat parallel owns one phase, neither
// its calls nor the other phase's write the weights in place; while it owns
// both, under the process-wide blocked native BRGEMM, its calls write the
// native images of the bf16 weights into their buffers, and under another
// matmul algorithm, whose calls read weights raw, they do not.
TEST_F(NTileFlatParallelGrouped, OtherCallsLeaveTheWeightsRawAtCacheMode2) {
    config_.set_weight_cache(2);
    struct setting {
        const char *name;
        int algo;
        int decode;
        bool prompt_served;
        bool in_place;
        bool blocked_native;
    };
    const setting settings[] = {
            {"ALGO=4 under the blocked native BRGEMM", 4, 7, true, true, true},
            {"ALGO=4", 4, 7, true, false, false},
            {"AUTO_DECODE_ALGO=4", 0, 4, false, false, false},
            {"ALGO=3 and AUTO_DECODE_ALGO=4", 3, 4, false, false, false},
    };
    for (const setting &st : settings) {
        SCOPED_TRACE(st.name);
        AlgoEnvGuard algo(st.algo);
        AutoDecodeAlgoOverride decode(st.decode);
        // The blocked native BRGEMM, or another matmul algorithm whatever the
        // environment sets.
        const native_brgemm_test::algo_pin_t backend(st.blocked_native
                        ? zendnnl::common::matmul_algo_t::native_brgemm_blocked
                        : zendnnl::common::matmul_algo_t::aocl_dlp_blocked);
        grouped_case c;
        c.fused = true;
        c.weight_cache = 2;
        c.M = {2, 1, 4, 3};
        grouped_case prompt = c;
        prompt.M = {40, 70, 33, 50};
        grouped_case one = c;
        one.M = {3};
        grouped_case one_prompt = c;
        one_prompt.M = {300};
        // One operation whose only MoE part is the weighted reduce.
        grouped_case one_reduce = c;
        one_reduce.fused = false;
        one_reduce.act = act_t::none;
        one_reduce.M.assign(1, 0);
        one_reduce.tokens = 3;
        one_reduce.topk = 1;
        const grouped_inputs in = make_inputs(c),
                             prompt_in = make_inputs(prompt, 11),
                             one_in = make_inputs(one, 13),
                             one_prompt_in = make_inputs(one_prompt, 17),
                             one_reduce_in = make_inputs(one_reduce, 19);
        const auto weights = [](const grouped_inputs &i) {
            std::vector<std::vector<uint8_t>> w;
            for (const auto &x : i.w13)
                w.push_back(x.data);
            for (const auto &x : i.w2)
                w.push_back(x.data);
            return w;
        };
        const auto raw = weights(in), prompt_raw = weights(prompt_in),
                   one_raw = weights(one_in),
                   one_prompt_raw = weights(one_prompt_in),
                   one_reduce_raw = weights(one_reduce_in);
        reset_grp_matmul_caches();

        grouped_result r = run(one, one_in);
        EXPECT_EQ(r.status, status_t::success);
        EXPECT_EQ(r.path, "ntile_flat_parallel");
        r = run(one_prompt, one_prompt_in);
        EXPECT_EQ(r.status, status_t::success);
        EXPECT_EQ(r.path == "ntile_flat_parallel", st.prompt_served);
        r = run(one_reduce, one_reduce_in);
        EXPECT_EQ(r.status, status_t::success);
        EXPECT_EQ(r.path, "ntile_flat_parallel");
        r = run(c, in, {0, 1, 2, 3}, /*active=*/1);
        EXPECT_EQ(r.status, status_t::success);
        EXPECT_EQ(r.path, "ntile_flat_parallel");
        r = run(prompt, prompt_in);
        EXPECT_EQ(r.status, status_t::success);
        EXPECT_EQ(r.path == "ntile_flat_parallel", st.prompt_served);
        r = run(c, in);
        EXPECT_EQ(r.status, status_t::success);
        EXPECT_EQ(r.path, "ntile_flat_parallel");

        EXPECT_EQ(weights(in) == raw, !st.in_place);
        EXPECT_EQ(weights(prompt_in) == prompt_raw, !st.in_place);
        EXPECT_EQ(weights(one_in) == one_raw, !st.in_place);
        EXPECT_EQ(weights(one_prompt_in) == one_prompt_raw, !st.in_place);
        EXPECT_EQ(weights(one_reduce_in) == one_reduce_raw, !st.in_place);
        mm::clear_grp_matmul_weight_caches();
        reset_grp_matmul_caches();
    }
}

/// Rewrites expert weight `w` of `c` (bf16 `[K, N]`) in place under a
/// process-wide oneDNN selection at weight cache mode 2.  An explicit oneDNN
/// call with no process selection now stays out of place so it can safely
/// share the raw weight with BF16's implicit native default.
void rewrite_with_onednn(const grouped_case &c, std::vector<uint8_t> &w) {
    const native_brgemm_test::algo_pin_t process_onednn(
            zendnnl::common::matmul_algo_t::onednn_blocked);
    hook_pin custom_kernel(
            mm::test_api::s_grp_matmul_custom_kernel_override, 0);
    const int M = 32;
    std::vector<uint16_t> src(static_cast<size_t>(M) * c.K, to_bf16(0.5f));
    std::vector<uint16_t> dst(static_cast<size_t>(M) * c.N);
    mm::matmul_params p;
    p.dtypes.src = data_type_t::bf16;
    p.dtypes.wei = data_type_t::bf16;
    p.dtypes.dst = data_type_t::bf16;
    p.lowoha_algo = zendnnl::common::matmul_algo_t::onednn_blocked;
    p.weight_cache_type = 2;
    mm::matmul_batch_params_t batch;
    ASSERT_EQ(mm::matmul_direct('r', false, false, M, c.N, c.K, 1.0f,
                      src.data(), c.K, w.data(), c.N, nullptr, 0.0f, dst.data(),
                      c.N, true, batch, p),
            status_t::success);
}

/// The same with the native BRGEMM's layout.
void rewrite_with_native(const grouped_case &c, std::vector<uint8_t> &w) {
    namespace nv = mm::native;
    nv::native_raw_weight_t r;
    r.wei_dt = data_type_t::bf16;
    r.weight = w.data();
    r.K = c.K;
    r.N = c.N;
    r.ldb = c.N;
    r.transB = false;
    r.pack_nr = 32;
    nv::native_layout_t layout;
    ASSERT_EQ(nv::get_native_layout(r, 2, 0, 4, layout), status_t::success);
    ASSERT_EQ(layout.data, static_cast<const void *>(w.data()));
}

/// Rewrites `w`, a bf16 weight of K x N, into the native image of the
/// `[N, K]` weight of those bytes: a layout of other rows than a call of
/// `[K, N]` weights reads.
void rewrite_native_transposed(
        std::vector<uint8_t> &w, const int K, const int N) {
    namespace nv = mm::native;
    nv::native_raw_weight_t r;
    r.wei_dt = data_type_t::bf16;
    r.weight = w.data();
    r.K = K;
    r.N = N;
    r.ldb = K;
    r.transB = true;
    r.pack_nr = 32;
    nv::native_layout_t layout;
    ASSERT_EQ(nv::get_native_layout(r, 2, 0, 4, layout), status_t::success);
    ASSERT_EQ(layout.data, static_cast<const void *>(w.data()));
}

// Weights another path rewrote into the caller's buffers in another layout no
// longer hold the operation's weights: N-tile flat parallel refuses them
// rather than read them, also after another backend's weight cache is
// cleared.
TEST_F(NTileFlatParallelGrouped, RefusesWeightsPackedInPlace) {
    enum class rewriter { aocl, custom_kernel, onednn };
    const std::pair<const char *, rewriter> rewriters[] = {
            {"AOCL-DLP", rewriter::aocl},
            {"custom kernel", rewriter::custom_kernel},
            {"oneDNN", rewriter::onednn},
    };
    config_.set_weight_cache(2);
    for (const auto &[name, by] : rewriters) {
        SCOPED_TRACE(name);
        grouped_case c;
        c.fused = true;
        c.weight_cache = 2;
        c.M = {40, 70, 33, 50};
        // A shape whose oneDNN blocked layout fills the raw weight's bytes.
        c.K = 256;
        grouped_inputs in = make_inputs(c);
        const std::vector<uint8_t> raw = in.w13[0].data;
        reset_grp_matmul_caches();
        if (by == rewriter::onednn) {
            rewrite_with_onednn(c, in.w13[0].data);
        } else {
            AlgoEnvGuard algo(by == rewriter::aocl ? 1 : 3);
            hook_pin custom_kernel(
                    mm::test_api::s_grp_matmul_custom_kernel_override,
                    by == rewriter::aocl ? 0 : 1);
            ASSERT_EQ(run(c, in).status, status_t::success);
        }
        ASSERT_NE(in.w13[0].data, raw) << "the weight must be rewritten";
        if (by == rewriter::aocl) mm::clear_matmul_onednn_weight_caches();
        if (by == rewriter::onednn) mm::clear_matmul_aocl_weight_caches();
        AlgoEnvGuard pin(4);
        const grouped_result r = run(c, in);
        EXPECT_EQ(r.status, status_t::unimplemented);
        EXPECT_TRUE(unwritten(r));
        mm::clear_grp_matmul_weight_caches();
        reset_grp_matmul_caches();
    }
}

// At weight cache mode 2, while N-tile flat parallel may write images, a call
// that finds one buffer holding bytes another layout rewrote, the last
// expert's W13 or, past every W13, its W2, is refused before it writes any
// weight: every other buffer keeps its raw bytes.
TEST_F(NTileFlatParallelGrouped, ARefusedCallWritesNoWeight) {
    AlgoEnvGuard pin(4);
    const native_brgemm_test::algo_pin_t blocked(
            zendnnl::common::matmul_algo_t::native_brgemm_blocked);
    config_.set_weight_cache(2);
    for (const bool down : {false, true}) {
        SCOPED_TRACE(down ? "a W2 buffer" : "a W13 buffer");
        reset_grp_matmul_caches();
        grouped_case c;
        c.fused = true;
        c.weight_cache = 2;
        c.M = {40, 70, 33, 50};
        grouped_inputs in = make_inputs(c);
        if (down) {
            rewrite_native_transposed(in.w2.back().data, c.N / 2, c.N_down);
        } else {
            rewrite_native_transposed(in.w13.back().data, c.K, c.N);
        }
        const grouped_inputs before = in;
        const grouped_result r = run(c, in);
        EXPECT_EQ(r.status, status_t::unimplemented);
        EXPECT_TRUE(unwritten(r));
        for (size_t e = 0; e < in.w13.size(); ++e) {
            EXPECT_EQ(in.w13[e].data, before.w13[e].data)
                    << "the refused call wrote expert " << e << "'s W13";
            EXPECT_EQ(in.w2[e].data, before.w2[e].data)
                    << "the refused call wrote expert " << e << "'s W2";
        }
    }
    reset_grp_matmul_caches();
}

// At weight cache mode 2, while N-tile flat parallel may write images, a call
// writes none into the buffers of the prepack extras whose own params ask for
// weight cache mode 1 (read-only weights, say), while it writes its
// operations'; extras that come without params follow the call.  It writes
// what a call at mode 1 writes.
TEST_F(NTileFlatParallelGrouped, WritesNoImageForExtrasThatAskForMode1) {
    AlgoEnvGuard pin(4);
    const native_brgemm_test::algo_pin_t blocked(
            zendnnl::common::matmul_algo_t::native_brgemm_blocked);
    config_.set_weight_cache(2);
    for (const bool bare : {false, true}) {
        SCOPED_TRACE(bare ? "bare extras" : "extras at mode 1");
        reset_grp_matmul_caches();
        grouped_case c;
        c.fused = true;
        c.weight_cache = 1;
        c.M = {3, 2, 5, 1};
        const grouped_inputs raw = make_inputs(c);
        const grouped_result want = run(c, raw, {}, 2, bare);
        ASSERT_EQ(want.status, status_t::success);
        reset_grp_matmul_caches();
        c.weight_cache = 2;
        grouped_inputs in = make_inputs(c);
        const grouped_result got = run(c, in, {}, 2, bare, [](call_args &a) {
            for (size_t i = 2; i < a.params.size(); ++i)
                a.params[i].weight_cache_type = 1;
        });
        ASSERT_EQ(got.status, status_t::success);
        EXPECT_EQ(got.values, want.values);
        for (size_t e = 0; e < in.w13.size(); ++e) {
            SCOPED_TRACE("expert " + std::to_string(e));
            const bool rewritten = e < 2 || bare;
            EXPECT_EQ(in.w13[e].data != raw.w13[e].data, rewritten);
            EXPECT_EQ(in.w2[e].data != raw.w2[e].data, rewritten);
        }
    }
    reset_grp_matmul_caches();
}

// At weight cache mode 2, while N-tile flat parallel may write images, two
// first calls on the same weights at once both run and write the same
// bytes: a call that finds a rewrite of a buffer under way waits for it and
// reads the image.
TEST_F(NTileFlatParallelGrouped, ConcurrentFirstCallsShareTheImages) {
    AlgoEnvGuard pin(4);
    const native_brgemm_test::algo_pin_t blocked(
            zendnnl::common::matmul_algo_t::native_brgemm_blocked);
    config_.set_weight_cache(2);
    grouped_case c;
    c.fused = true;
    c.weight_cache = 2;
    c.M = {40, 70, 33, 50};
    for (unsigned round = 0; round < 4; ++round) {
        SCOPED_TRACE("round " + std::to_string(round));
        reset_grp_matmul_caches();
        grouped_inputs in = make_inputs(c, 31 + round);
        grouped_result first, second;
        std::thread other([&] { first = run(c, in); });
        second = run(c, in);
        other.join();
        EXPECT_EQ(first.status, status_t::success);
        EXPECT_EQ(second.status, status_t::success);
        EXPECT_EQ(first.values, second.values);
    }
    reset_grp_matmul_caches();
}

// At weight cache mode 2, while N-tile flat parallel may write images, a call
// whose weight buffers overlap (one view starting inside another's) writes
// no image, as one would rewrite the other weight's bytes: it packs them out
// of place and writes what a call at mode 1 writes.
TEST_F(NTileFlatParallelGrouped, OverlappingWeightBuffersArePackedOutOfPlace) {
    AlgoEnvGuard pin(4);
    const native_brgemm_test::algo_pin_t blocked(
            zendnnl::common::matmul_algo_t::native_brgemm_blocked);
    grouped_case c;
    c.M = {3, 2};
    c.K = 64;
    c.N = 64;
    const grouped_inputs in = make_inputs(c);
    // Operation 1's weight starts halfway through operation 0's.
    const size_t bytes = static_cast<size_t>(c.K) * c.N * 2;
    std::vector<uint8_t> shared(in.w13[0].data);
    shared.insert(shared.end(), in.w13[1].data.begin(),
            in.w13[1].data.begin() + bytes / 2);
    const auto on = [bytes](std::vector<uint8_t> &buffer) {
        return [&buffer, bytes](call_args &a) {
            a.weight[0] = buffer.data();
            a.weight[1] = buffer.data() + bytes / 2;
        };
    };
    reset_grp_matmul_caches();
    c.weight_cache = 1;
    std::vector<uint8_t> at_mode1 = shared;
    const grouped_result want = run(c, in, {}, -1, false, on(at_mode1));
    ASSERT_EQ(want.status, status_t::success);
    reset_grp_matmul_caches();
    config_.set_weight_cache(2);
    c.weight_cache = 2;
    std::vector<uint8_t> at_mode2 = shared;
    const grouped_result got = run(c, in, {}, -1, false, on(at_mode2));
    ASSERT_EQ(got.status, status_t::success);
    EXPECT_EQ(got.values, want.values);
    EXPECT_EQ(at_mode2, shared) << "a call wrote overlapping buffers";
    reset_grp_matmul_caches();
}

// At weight cache mode 2, while N-tile flat parallel may write images, a
// fused call whose expert names one buffer as its W13 of K x N and its W2 of
// another shape of the same bytes writes no image, as W13's would leave W2
// unreadable: it packs both out of place, keeps the buffer's bytes and writes
// what a call at mode 1 writes.
TEST_F(NTileFlatParallelGrouped, OneBufferOfTwoLayoutsIsPackedOutOfPlace) {
    AlgoEnvGuard pin(4);
    const native_brgemm_test::algo_pin_t blocked(
            zendnnl::common::matmul_algo_t::native_brgemm_blocked);
    grouped_case c;
    c.fused = true;
    c.act = act_t::none;
    c.M = {3, 2};
    c.K = 64;
    c.N = 128;
    c.N_down = 64;
    const grouped_inputs in = make_inputs(c);
    // Expert 0's W13 [64, 128] and W2 [128, 64]: 16 KiB each.
    const std::vector<uint8_t> shared = in.w13[0].data;
    const auto on = [](std::vector<uint8_t> &buffer) {
        return [&buffer](call_args &a) {
            a.weight[0] = buffer.data();
            a.fused.down_weight[0] = buffer.data();
        };
    };
    reset_grp_matmul_caches();
    c.weight_cache = 1;
    std::vector<uint8_t> at_mode1 = shared;
    const grouped_result want = run(c, in, {}, -1, false, on(at_mode1));
    ASSERT_EQ(want.status, status_t::success);
    reset_grp_matmul_caches();
    config_.set_weight_cache(2);
    c.weight_cache = 2;
    std::vector<uint8_t> at_mode2 = shared;
    const grouped_result got = run(c, in, {}, -1, false, on(at_mode2));
    ASSERT_EQ(got.status, status_t::success);
    EXPECT_EQ(got.values, want.values);
    EXPECT_EQ(at_mode2, shared) << "a call wrote the shared buffer";
    reset_grp_matmul_caches();
}

// A call on raw weights that names a weight it does not pack, here a native
// prepack among its extras at the address of one of its raw weights, writes
// no image: the overlap check sees only the weights a call packs.
TEST_F(NTileFlatParallelGrouped, ACallNamingAWeightItSkipsWritesNoImage) {
    AlgoEnvGuard pin(4);
    const native_brgemm_test::algo_pin_t blocked(
            zendnnl::common::matmul_algo_t::native_brgemm_blocked);
    grouped_case c;
    c.M = {3, 2, 4, 1};
    const grouped_inputs in = make_inputs(c);
    const int active = static_cast<int>(c.M.size()) - 1;
    const std::vector<uint8_t> shared = in.w13[0].data;
    const auto on = [active](std::vector<uint8_t> &buffer) {
        return [&buffer, active](call_args &a) {
            a.weight[0] = buffer.data();
            a.weight[active] = buffer.data();
            a.params[active].mem_format_b = 'r';
            a.params[active].reorder_format.format
                    = zendnnl::lowoha::packed_format::native_brgemm;
        };
    };
    reset_grp_matmul_caches();
    std::vector<uint8_t> at_mode1 = shared;
    const grouped_result want = run(c, in, {}, active, false, on(at_mode1));
    ASSERT_EQ(want.status, status_t::success);
    reset_grp_matmul_caches();
    config_.set_weight_cache(2);
    c.weight_cache = 2;
    std::vector<uint8_t> at_mode2 = shared;
    const grouped_result got = run(c, in, {}, active, false, on(at_mode2));
    config_.set_weight_cache(1);
    ASSERT_EQ(got.status, status_t::success);
    EXPECT_EQ(got.path, "ntile_flat_parallel");
    EXPECT_EQ(got.values, want.values);
    EXPECT_EQ(at_mode2, shared) << "a call wrote a buffer it does not pack";
    reset_grp_matmul_caches();
}

// A prepack extra whose buffer holds bytes another layout rewrote leaves the
// call served: the extras are packed for later calls, and the call writes
// what it writes without that extra.
TEST_F(NTileFlatParallelGrouped, AnExtraThatCannotBePackedLeavesTheCallServed) {
    AlgoEnvGuard pin(4);
    const native_brgemm_test::algo_pin_t blocked(
            zendnnl::common::matmul_algo_t::native_brgemm_blocked);
    config_.set_weight_cache(2);
    grouped_case c;
    c.fused = true;
    c.weight_cache = 2;
    c.M = {3, 2, 5, 1};
    reset_grp_matmul_caches();
    const grouped_inputs raw = make_inputs(c);
    const grouped_result want = run(c, raw, {}, 2);
    ASSERT_EQ(want.status, status_t::success);
    reset_grp_matmul_caches();
    grouped_inputs in = make_inputs(c);
    rewrite_native_transposed(in.w13.back().data, c.K, c.N);
    const std::vector<uint8_t> foreign = in.w13.back().data;
    const grouped_result got = run(c, in, {}, 2);
    ASSERT_EQ(got.status, status_t::success);
    EXPECT_EQ(got.values, want.values);
    EXPECT_EQ(in.w13.back().data, foreign);
    reset_grp_matmul_caches();
}

// A weight the native weight cache rewrote in place holds the native image of
// its layout, the layout of N-tile flat parallel's packs: N-tile flat parallel
// reads it there, at every weight cache mode, and writes what the call on the
// raw weight writes.
TEST_F(NTileFlatParallelGrouped, ReadsNativeImagesWrittenInPlace) {
    grouped_case c;
    c.fused = true;
    c.M = {40, 70, 33, 50};
    c.K = 256;
    const grouped_inputs raw_in = make_inputs(c);
    AlgoEnvGuard pin(4);
    reset_grp_matmul_caches();
    const grouped_result want = run(c, raw_in);
    ASSERT_EQ(want.status, status_t::success);
    for (const int mode : {0, 1, 2}) {
        SCOPED_TRACE("weight cache mode " + std::to_string(mode));
        // A clear of the native weight cache would leave the image a
        // tombstone, which no call reads.
        reset_grp_matmul_caches();
        grouped_inputs in = make_inputs(c);
        rewrite_with_native(c, in.w13[0].data);
        ASSERT_NE(in.w13[0].data, raw_in.w13[0].data);
        c.weight_cache = mode;
        const grouped_result r = run(c, in);
        ASSERT_EQ(r.status, status_t::success);
        EXPECT_EQ(r.path, "ntile_flat_parallel");
        EXPECT_EQ(r.values, want.values);
        mm::clear_grp_matmul_weight_caches();
    }
    reset_grp_matmul_caches();
}

// At weight cache mode 2, while N-tile flat parallel owns both phases, under
// the process-wide blocked native BRGEMM, a call writes the native image of
// each bf16, f16 or s4 weight into its buffer, as the native weight cache
// rewrites weights in place, and reads it there: the buffer holds the native
// packer's image of the weight, the call writes what a call at mode 1
// writes, and so does a call after N-tile flat parallel's flush.  The native
// weight cache never rewrites a caller's s8 weight, which stays raw; and
// under another matmul algorithm, whose calls read weights raw, no weight is
// rewritten.
TEST_F(NTileFlatParallelGrouped, WritesNativeImagesInPlaceAtCacheMode2) {
    namespace nv = mm::native;
    AlgoEnvGuard pin(4);
    config_.set_weight_cache(2);
    for (const type_case &t : kTypes) {
        if (t.wei == data_type_t::f16 && !fp16_host()) continue;
        SCOPED_TRACE(t.name);
        grouped_case c = case_of(t);
        c.fused = true;
        c.M = {3, 2, 5, 1};
        reset_grp_matmul_caches();
        const grouped_inputs raw_in = make_inputs(c);
        c.weight_cache = 1;
        const grouped_result want = run(c, raw_in);
        ASSERT_EQ(want.status, status_t::success);
        reset_grp_matmul_caches();
        c.weight_cache = 2;
        {
            // Under another matmul algorithm, whatever the environment sets.
            const native_brgemm_test::algo_pin_t other(
                    zendnnl::common::matmul_algo_t::aocl_dlp_blocked);
            grouped_inputs unguarded = make_inputs(c);
            const grouped_result u = run(c, unguarded);
            ASSERT_EQ(u.status, status_t::success);
            EXPECT_EQ(u.values, want.values);
            for (size_t e = 0; e < unguarded.w13.size(); ++e) {
                EXPECT_EQ(unguarded.w13[e].data, raw_in.w13[e].data);
                EXPECT_EQ(unguarded.w2[e].data, raw_in.w2[e].data);
            }
            reset_grp_matmul_caches();
        }
        const native_brgemm_test::algo_pin_t blocked(
                zendnnl::common::matmul_algo_t::native_brgemm_blocked);
        grouped_inputs in = make_inputs(c);
        grouped_result r = run(c, in);
        ASSERT_EQ(r.status, status_t::success);
        EXPECT_EQ(r.path, "ntile_flat_parallel");
        EXPECT_EQ(r.values, want.values);
        const auto image_of
                = [&](const std::vector<uint8_t> &w, const int K, const int N) {
            std::vector<uint8_t> image(
                    nv::native_packed_bytes(t.wei, K, N, 32));
            EXPECT_EQ(nv::native_pack_weight(t.wei, w.data(), K, N, N, 32,
                              false, image.data(), 1),
                    status_t::success);
            return image;
        };
        const bool rewritten = t.wei != data_type_t::s8;
        for (size_t e = 0; e < in.w13.size(); ++e) {
            SCOPED_TRACE("expert " + std::to_string(e));
            EXPECT_EQ(in.w13[e].data,
                    rewritten ? image_of(raw_in.w13[e].data, c.K, c.N)
                              : raw_in.w13[e].data);
            EXPECT_EQ(in.w2[e].data,
                    rewritten ? image_of(raw_in.w2[e].data, c.N / 2, c.N_down)
                              : raw_in.w2[e].data);
        }
        mm::clear_grp_matmul_weight_caches();
        r = run(c, in);
        ASSERT_EQ(r.status, status_t::success);
        EXPECT_EQ(r.values, want.values);
        // A clear of the native weight cache forgets the images: the calls
        // on their buffers fail until they hold the raw weights again.
        reset_grp_matmul_caches();
        EXPECT_EQ(run(c, in).status == status_t::success, !rewritten);
    }
    reset_grp_matmul_caches();
}

// FP16 calls on a host without AVX512-FP16 fail before anything is packed.
TEST_F(NTileFlatParallelGrouped, RefusesFp16WithoutItsKernelsBeforePacking) {
    if (fp16_host()) GTEST_SKIP() << "this host has the FP16 kernels";
    AlgoEnvGuard pin(4);
    reset_grp_matmul_caches();
    for (const bool fused : {false, true}) {
        SCOPED_TRACE(fused ? "fused" : "plain");
        grouped_case c;
        c.wei = data_type_t::f16;
        c.fused = fused;
        const grouped_result r = run(c, make_inputs(c));
        EXPECT_NE(r.status, status_t::success);
        EXPECT_TRUE(unwritten(r));
        EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(), 0u);
    }
}

// A W4A8 down projection whose depth is not whole octets, with one scale per
// column, has no kernel: the call fails before anything is packed.
TEST_F(NTileFlatParallelGrouped, RefusesW4a8ScalesNoKernelReadsBeforePacking) {
    AlgoEnvGuard pin(4);
    reset_grp_matmul_caches();
    grouped_case c;
    c.wei = data_type_t::s4;
    c.fused = true;
    c.N = 72;
    const grouped_inputs in = make_inputs(c);
    std::vector<float> per_column(static_cast<size_t>(c.N_down), 0.01f);
    const grouped_result r = run(c, in, {}, -1, false, [&](call_args &a) {
        for (auto &s : a.fused.down_scale) {
            s.buff = per_column.data();
            s.dims = {1, c.N_down};
        }
    });
    EXPECT_EQ(r.status, status_t::unimplemented);
    EXPECT_TRUE(unwritten(r));
    EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(), 0u);
}

// A fused call without its down widths or an output's strides fails rather
// than read past them, whether or not the public API's diagnostics check it
// first.  The emptied vectors own no storage, so a read past them faults.
TEST_F(NTileFlatParallelGrouped, RefusesAFusedCallWithoutItsWidthsOrStrides) {
    AlgoEnvGuard pin(4);
    reset_grp_matmul_caches();
    grouped_case c;
    c.wei = data_type_t::s8;
    c.fused = true;
    const grouped_inputs in = make_inputs(c);
    using edit_t = std::function<void(call_args &)>;
    const std::pair<const char *, edit_t> edits[] = {
            {"no down widths",
                    [](call_args &a) {
        std::vector<int>().swap(a.fused.N_down);
    }},
            {"no Op1 strides",
                    [](call_args &a) {
        a.dst[1] = nullptr;
        std::vector<int>().swap(a.ldc);
    }},
            {"no Op2 strides",
                    [](call_args &a) {
        std::vector<int>().swap(a.fused.ldc_down);
    }},
    };
    for (const auto &entry : edits) {
        const char *const name = entry.first;
        const edit_t &edit = entry.second;
        for (const bool direct : {false, true}) {
            SCOPED_TRACE(std::string(name)
                    + (direct ? ", grouped executor" : ", public API"));
            const grouped_result r
                    = run(c, in, {}, -1, false, [&edit, direct](call_args &a) {
                a.direct = direct;
                edit(a);
            });
            EXPECT_NE(r.status, status_t::success);
            EXPECT_TRUE(unwritten(r));
        }
    }
    reset_grp_matmul_caches();
}

// The caller's s8 rows with one source scale, in a buffer of that scale
// alone, write what they write with that scale given to every row.
TEST_F(NTileFlatParallelGrouped, OneSourceScaleForS8RowsMatchesThePerRowForm) {
    AlgoEnvGuard pin(4);
    for (const bool fused : {false, true}) {
        SCOPED_TRACE(fused ? "fused" : "plain");
        grouped_case c;
        c.wei = data_type_t::s8;
        c.src_s8 = true;
        c.fused = fused;
        grouped_inputs in = make_inputs(c);
        // Per operation: its scale, then NaN past it.
        std::vector<float> one(2 * c.M.size());
        for (size_t i = 0; i < c.M.size(); ++i) {
            auto &scales = in.src_scale[i];
            std::fill(scales.begin(), scales.end(), scales.front());
            one[2 * i] = scales.front();
            one[2 * i + 1] = std::numeric_limits<float>::quiet_NaN();
        }
        reset_grp_matmul_caches();
        const grouped_result rows = run(c, in);
        ASSERT_EQ(rows.status, status_t::success);
        const grouped_result single
                = run(c, in, {}, -1, false, [&one](call_args &a) {
            for (size_t i = 0; i < a.params.size(); ++i) {
                auto &q = a.params[i].quant_params.src_scale;
                q.buff = &one[2 * i];
                q.dims = {1};
            }
        });
        ASSERT_EQ(single.status, status_t::success);
        EXPECT_EQ(single.path, "ntile_flat_parallel");
        EXPECT_EQ(single.values, rows.values);
    }
    reset_grp_matmul_caches();
}

// A dense projection's gated call is no MoE call: requesting N-tile flat
// parallel does not change whether its selected dense backend owns the weight
// in place.
TEST_F(NTileFlatParallelGrouped,
        DenseGatedProjectionsPackAsWithoutNTileFlatParallel) {
    config_.set_weight_cache(2);
    const int M = 1, K = 512, N = 2048;
    std::mt19937 rng(23);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::vector<uint16_t> src(static_cast<size_t>(M) * K),
            raw(static_cast<size_t>(N) * K);
    for (uint16_t &v : src)
        v = to_bf16(unit(rng));
    for (uint16_t &v : raw)
        v = to_bf16(0.05f * unit(rng));
    std::vector<bool> in_place;
    for (const int algo : {0, 4}) {
        SCOPED_TRACE("ALGO=" + std::to_string(algo));
        AlgoEnvGuard pin(algo);
        reset_grp_matmul_caches();
        std::vector<uint16_t> w = raw;
        std::vector<uint16_t> dst(static_cast<size_t>(M) * N / 2);
        mm::matmul_params p;
        p.dtypes.src = data_type_t::bf16;
        p.dtypes.wei = data_type_t::bf16;
        p.dtypes.dst = data_type_t::bf16;
        p.weight_cache_type = 2;
        mm::matmul_gated_act_params gated;
        gated.act = mm::matmul_gated_act_t::silu_and_mul;
        mm::matmul_batch_params_t batch;
        ASSERT_EQ(mm::matmul_direct('r', false, true, M, N, K, 1.0f, src.data(),
                          K, w.data(), K, nullptr, 0.0f, dst.data(), N / 2,
                          true, batch, p, &gated),
                status_t::success);
        in_place.push_back(w != raw);
        reset_grp_matmul_caches();
    }
    EXPECT_EQ(in_place[1], in_place[0]);
}

// Calls of one layer that give rows to other experts, named as zentorch
// names them (those with rows first, the rest as extras without their
// scales), keep one pool per projection and one call site.
TEST_F(NTileFlatParallelGrouped, RotatingActiveExpertsKeepOnePoolEach) {
    grouped_case c;
    c.wei = data_type_t::s8;
    c.fused = true;
    c.M = {2, 3, 4, 1};
    const grouped_inputs in = make_inputs(c);
    AlgoEnvGuard pin(4);
    reset_grp_matmul_caches();
    const std::vector<std::vector<int>> orders
            = {{0, 1, 2, 3}, {2, 3, 0, 1}, {1, 3, 0, 2}, {3, 0, 2, 1}};
    for (const std::vector<int> &order : orders) {
        ASSERT_EQ(run(c, in, order, /*active=*/2, /*bare_extras=*/true).status,
                status_t::success);
    }
    EXPECT_EQ(mm::test_api::ntile_flat_parallel_warmed_pools(), 2u);
    EXPECT_EQ(mm::test_api::ntile_flat_parallel_call_sites(), 1u);
    reset_grp_matmul_caches();
}

// Per-tensor and F16 weight scales write what per-column F32 scales of the
// same values write, and one buffer given as per-tensor scales and then as
// per-column ones gives the per-column result.
TEST_F(NTileFlatParallelGrouped, PerTensorAndF16ScalesMatchPerColumnF32Scales) {
    AlgoEnvGuard pin(4);
    for (const data_type_t wei : {data_type_t::s8, data_type_t::s4}) {
        for (const bool fused : {false, true}) {
            SCOPED_TRACE(std::string(wei == data_type_t::s8 ? "da8w8" : "w4a8")
                    + (fused ? " fused" : ""));
            grouped_case c;
            c.wei = wei;
            c.fused = fused;
            const grouped_inputs in = make_inputs(c);
            const int n = static_cast<int>(c.M.size());
            // Per operation and projection: one value, exact in F16, as F32
            // per tensor and per column and as F16 per column; and a buffer
            // whose columns differ.
            std::vector<float> t13(n), t2(n);
            std::vector<std::vector<float>> col13(n), col2(n), vary13(n),
                    vary2(n);
            std::vector<std::vector<uint16_t>> h13(n), h2(n);
            for (int i = 0; i < n; ++i) {
                t13[i] = std::ldexp(1.0f + 0.25f * (i % 4), -7);
                t2[i] = std::ldexp(1.0f + 0.25f * ((i + 1) % 4), -7);
                col13[i].assign(c.N, t13[i]);
                col2[i].assign(c.N_down, t2[i]);
                h13[i].assign(c.N, float16_t::f32_to_f16_val(t13[i]));
                h2[i].assign(c.N_down, float16_t::f32_to_f16_val(t2[i]));
                vary13[i].resize(c.N);
                for (int j = 0; j < c.N; ++j)
                    vary13[i][j] = t13[i] * (1 + j % 3);
                vary2[i].resize(c.N_down);
                for (int j = 0; j < c.N_down; ++j)
                    vary2[i][j] = t2[i] * (1 + j % 3);
            }
            // 0: F32 per tensor, 1: F32 per column, 2: F16 per column, 3: F16
            // per tensor, 4: the varying buffer per tensor, 5: per column.
            const auto form = [&](const int f) {
                return [&, f](call_args &a) {
                    const auto set =
                            [f](mm::matmul_quantization_params_t::matmul_quant_t
                                            &q,
                                    float *t, float *col, uint16_t *h,
                                    float *vary, const int cols) {
                        const bool tensor = f == 0 || f == 3 || f == 4;
                        q.dt = f == 2 || f == 3 ? data_type_t::f16
                                                : data_type_t::f32;
                        q.buff = f == 0  ? static_cast<void *>(t)
                                : f == 1 ? static_cast<void *>(col)
                                : f >= 4 ? static_cast<void *>(vary)
                                         : static_cast<void *>(h);
                        q.dims = tensor ? std::vector<int64_t> {1}
                                        : std::vector<int64_t> {1, cols};
                    };
                    for (int i = 0; i < n; ++i) {
                        set(a.params[i].quant_params.wei_scale, &t13[i],
                                col13[i].data(), h13[i].data(),
                                vary13[i].data(), c.N);
                    }
                    for (int i = 0; fused && i < n; ++i) {
                        auto &d = a.fused.down_scale[i];
                        mm::matmul_quantization_params_t::matmul_quant_t q;
                        set(q, &t2[i], col2[i].data(), h2[i].data(),
                                vary2[i].data(), c.N_down);
                        d.buff = q.buff;
                        d.dt = q.dt;
                        d.dims = q.dims;
                    }
                };
            };
            reset_grp_matmul_caches();
            const grouped_result per_column
                    = run(c, in, {}, -1, false, form(1));
            ASSERT_EQ(per_column.status, status_t::success);
            for (const int f : {0, 2, 3}) {
                SCOPED_TRACE("form " + std::to_string(f));
                reset_grp_matmul_caches();
                const grouped_result r = run(c, in, {}, -1, false, form(f));
                ASSERT_EQ(r.status, status_t::success);
                EXPECT_EQ(r.values, per_column.values);
            }
            reset_grp_matmul_caches();
            const grouped_result fresh = run(c, in, {}, -1, false, form(5));
            ASSERT_EQ(fresh.status, status_t::success);
            reset_grp_matmul_caches();
            ASSERT_EQ(run(c, in, {}, -1, false, form(4)).status,
                    status_t::success);
            const grouped_result after = run(c, in, {}, -1, false, form(5));
            ASSERT_EQ(after.status, status_t::success);
            EXPECT_EQ(after.values, fresh.values)
                    << "the per-column call read the per-tensor call's pack";
        }
    }
    reset_grp_matmul_caches();
}

// A flush during a call, right after the call read the flush count on
// entering the API or between finding its weights and publishing their
// packs, leaves the call packs of its own: it succeeds, writing what it
// writes alone, and leaves no pack or call site behind, so the host may
// reload the weights in place once both return.
TEST_F(NTileFlatParallelGrouped, AFlushDuringACallLeavesNothingBehind) {
    for (const bool after_entry : {false, true}) {
        SCOPED_TRACE(after_entry ? "flush after the call read the flush count"
                                 : "flush before the call publishes");
        grouped_case c;
        c.wei = data_type_t::s8;
        c.fused = true;
        grouped_inputs in = make_inputs(c);
        std::vector<std::vector<float>> up, down;
        for (const auto &w : in.w13)
            up.push_back(w.scale);
        for (const auto &w : in.w2)
            down.push_back(w.scale);
        const auto moved = [&](call_args &a) {
            for (size_t i = 0; i < a.params.size(); ++i)
                a.params[i].quant_params.wei_scale.buff = up[i].data();
            for (size_t i = 0; i < a.fused.down_scale.size(); ++i)
                a.fused.down_scale[i].buff = down[i].data();
        };
        AlgoEnvGuard pin(4);
        reset_grp_matmul_caches();
        const grouped_result first = run(c, in);
        ASSERT_EQ(first.status, status_t::success);
        auto &flush = after_entry
                ? mm::test_api::s_ntile_flat_parallel_flush_after_entry
                : mm::test_api::s_ntile_flat_parallel_flush_before_publish;
        {
            hook_pin armed(flush, true);
            const grouped_result r = run(c, in, {}, -1, false, moved);
            EXPECT_FALSE(flush.load()) << "the flush did not run";
            EXPECT_EQ(r.status, status_t::success);
            EXPECT_EQ(r.values, first.values);
        }
        EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(), 0u);
        EXPECT_EQ(mm::test_api::ntile_flat_parallel_call_sites(), 0u);
        EXPECT_EQ(mm::test_api::s_ntile_flat_parallel_live_packs.load(), 0);
        const grouped_inputs reload = make_inputs(c, 11);
        for (size_t e = 0; e < in.w13.size(); ++e) {
            std::copy(reload.w13[e].data.begin(), reload.w13[e].data.end(),
                    in.w13[e].data.begin());
            std::copy(reload.w2[e].data.begin(), reload.w2[e].data.end(),
                    in.w2[e].data.begin());
            std::copy(reload.w13[e].scale.begin(), reload.w13[e].scale.end(),
                    up[e].begin());
            std::copy(reload.w2[e].scale.begin(), reload.w2[e].scale.end(),
                    down[e].begin());
        }
        const grouped_result reloaded = run(c, in, {}, -1, false, moved);
        ASSERT_EQ(reloaded.status, status_t::success);
        EXPECT_NE(reloaded.values, first.values);
        reset_grp_matmul_caches();
        const grouped_result fresh = run(c, in, {}, -1, false, moved);
        ASSERT_EQ(fresh.status, status_t::success);
        EXPECT_EQ(reloaded.values, fresh.values)
                << "the call ran on packs of the weights before the reload";
    }
    reset_grp_matmul_caches();
}

/// What `call_during_flush` runs.
std::function<void()> g_during_flush;
void call_during_flush() {
    g_during_flush();
}

// A call made while a flush runs, after the flush has dropped the store,
// packs its weights for itself: it writes what it writes alone and leaves no
// pack or call site behind.
TEST_F(NTileFlatParallelGrouped, ACallDuringAFlushLeavesNothingBehind) {
    grouped_case c;
    c.wei = data_type_t::s8;
    c.fused = true;
    const grouped_inputs in = make_inputs(c);
    AlgoEnvGuard pin(4);
    reset_grp_matmul_caches();
    grouped_result during;
    g_during_flush = [&] { during = run(c, in); };
    {
        hook_pin armed(mm::test_api::s_ntile_flat_parallel_during_flush,
                &call_during_flush);
        reset_grp_matmul_caches();
        EXPECT_EQ(mm::test_api::s_ntile_flat_parallel_during_flush.load(),
                nullptr)
                << "the flush did not make the call";
    }
    g_during_flush = nullptr;
    ASSERT_EQ(during.status, status_t::success);
    EXPECT_EQ(mm::test_api::ntile_flat_parallel_packs(), 0u);
    EXPECT_EQ(mm::test_api::ntile_flat_parallel_call_sites(), 0u);
    EXPECT_EQ(mm::test_api::s_ntile_flat_parallel_live_packs.load(), 0);
    const grouped_result after = run(c, in);
    ASSERT_EQ(after.status, status_t::success);
    EXPECT_EQ(during.values, after.values);
    reset_grp_matmul_caches();
}

} // namespace
