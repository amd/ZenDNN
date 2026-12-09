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
 ******************************************************************************/

// The calls a framework's quantized linear makes through oneDNN's matmul,
// on the native BRGEMM: the sum and hardswish post-ops, a clip with an
// infinite bound, leaky relu, an s8 source with a zero point, a per-tensor
// source scale over per-channel weight scales at one row, an f16
// destination and bias, and an s8 destination with a zero point.  Each over
// the raw weight (under ZENDNNL_MATMUL_ALGO=3, and with lowoha_algo
// native_brgemm_blocked) and over the weight prepacked for the native BRGEMM,
// against the reference kernel.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "common/zendnnl_global.hpp"
#include "gtest_utils.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/int8/native_int8_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_pack.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"
#include "lowoha_operators/matmul/matmul_native/native_matmul.hpp"
#include "lowoha_operators/reorder/lowoha_reorder.hpp"
#include "native_brgemm_test_utils.hpp"

namespace {

namespace mm = zendnnl::lowoha::matmul;
namespace nat = zendnnl::lowoha::matmul::native;
namespace nt = native_brgemm_test;
namespace ro = zendnnl::lowoha::reorder;
using zendnnl::common::matmul_algo_t;
using zendnnl::common::post_op_type_t;
using zendnnl::memory::data_type_t;
using zendnnl::memory::status_t;

const char *dt_name(data_type_t dt) {
    switch (dt) {
        case data_type_t::f32: return "f32";
        case data_type_t::bf16: return "bf16";
        case data_type_t::f16: return "f16";
        case data_type_t::s8: return "s8";
        case data_type_t::u8: return "u8";
        case data_type_t::s32: return "s32";
        default: return "?";
    }
}

bool integer_dt(data_type_t dt) {
    return dt == data_type_t::s8 || dt == data_type_t::u8
            || dt == data_type_t::s32;
}

/// The process-wide matmul algorithm that keeps a call off the native
/// BRGEMM unless the call names it: ZENDNNL_MATMUL_ALGO=1, the AOCL-DLP
/// blocked route.
constexpr matmul_algo_t kAlgoOffNative = matmul_algo_t::aocl_dlp_blocked;

/// How a call reaches the native BRGEMM.
enum class route_t {
    /// The raw weight under ZENDNNL_MATMUL_ALGO=3, the call naming no
    /// algorithm.
    process,
    per_call, ///< the raw weight, lowoha_algo native_brgemm_blocked
    /// The weight prepacked for the native BRGEMM (a reorder_direct prepack
    /// of format native_brgemm), passed with blocked native execution.
    prepacked,
};

const route_t kRoutes[]
        = {route_t::process, route_t::per_call, route_t::prepacked};

const char *route_name(route_t r) {
    return r == route_t::process     ? "ZENDNNL_MATMUL_ALGO=3"
            : r == route_t::per_call ? "per call"
                                     : "prepacked";
}

/// One linear call: an [M, K] source, a [K, N] weight and a bias.  An s8
/// weight takes per-column weight scales, a per-tensor source scale, the
/// zero points given, and for an integer destination a destination scale.
struct linear_t {
    int M, N, K;
    data_type_t src_dt, wei_dt, dst_dt, bias_dt;
    nt::buffer_t src, wei, bias, wei_scale, held;
    float src_scale = 0.0625f;
    int32_t src_zp = 0;
    float dst_scale = 0.75f;
    int32_t dst_zp = 0;
    int wei_scale_groups = 1;
    int threads = 4;
    std::vector<mm::matmul_post_op> ops;

    linear_t(int M_, int N_, int K_, data_type_t src_, data_type_t wei_,
            data_type_t dst_, uint32_t seed,
            data_type_t bias_ = data_type_t::f32)
        : M(M_)
        , N(N_)
        , K(K_)
        , src_dt(src_)
        , wei_dt(wei_)
        , dst_dt(dst_)
        , bias_dt(bias_) {
        const bool int8 = wei_dt == data_type_t::s8;
        src = nt::random_buffer(src_dt, static_cast<size_t>(M) * K, seed,
                int8 ? (src_dt == data_type_t::u8 ? 0.0f : -90.0f) : -1.0f,
                int8 ? 90.0f : 1.0f);
        wei = nt::random_buffer(wei_dt, static_cast<size_t>(K) * N, seed + 1,
                int8 ? -127.0f : -1.0f, int8 ? 127.0f : 1.0f);
        bias = nt::random_buffer(bias_dt, N, seed + 2, -1.0f, 1.0f);
        // The values of dst before the call, which a sum reads: in an
        // integer type the whole range but its ends.
        held = nt::random_buffer(dst_dt, static_cast<size_t>(M) * N, seed + 3,
                integer_dt(dst_dt)
                        ? (dst_dt == data_type_t::u8 ? 3.0f : -100.0f)
                        : -2.0f,
                integer_dt(dst_dt) ? 100.0f : 2.0f);
        // Products of a few hundred after the scales, whatever K.
        const float scale = 4.0f / std::sqrt(static_cast<float>(K));
        wei_scale = nt::random_buffer(
                data_type_t::f32, N, seed + 4, 0.004f * scale, 0.012f * scale);
    }

    size_t dst_bytes() const {
        return static_cast<size_t>(M) * N * nt::dt_bytes(dst_dt);
    }

    nt::call_t call(void *dst) const {
        nt::call_t c;
        c.M = M;
        c.N = N;
        c.K = K;
        c.src = src.get();
        c.wei = wei.get();
        c.bias = bias.get();
        c.dst = dst;
        c.params.dtypes.src = src_dt;
        c.params.dtypes.wei = wei_dt;
        c.params.dtypes.dst = dst_dt;
        c.params.dtypes.bias = bias_dt;
        c.params.num_threads = threads;
        c.params.postop_ = ops;
        if (wei_dt == data_type_t::s8) {
            auto &q = c.params.quant_params;
            q.src_scale.buff = &src_scale;
            q.src_scale.dt = data_type_t::f32;
            q.src_scale.dims = {1};
            q.wei_scale.buff = wei_scale.get();
            q.wei_scale.dt = data_type_t::f32;
            q.wei_scale.dims = {wei_scale_groups, N};
            if (src_zp != 0) {
                q.src_zp.buff = &src_zp;
                q.src_zp.dt = data_type_t::s32;
                q.src_zp.dims = {1};
            }
            if (integer_dt(dst_dt)) {
                q.dst_scale.buff = &dst_scale;
                q.dst_scale.dt = data_type_t::f32;
                q.dst_scale.dims = {1};
                if (dst_zp != 0) {
                    q.dst_zp.buff = &dst_zp;
                    q.dst_zp.dt = data_type_t::s32;
                    q.dst_zp.dims = {1};
                }
            }
        }
        return c;
    }

    /// The weight prepacked for the native BRGEMM, for a u8 source as a
    /// framework packs an s8 weight before it knows the source of its calls:
    /// the layout is the weight's, whatever source multiplies it.
    nt::buffer_t prepacked() const {
        ro::reorder_params_t rp;
        rp.is_prepack = true;
        rp.prepack.format_tag.format
                = zendnnl::lowoha::packed_format::native_brgemm;
        rp.prepack.src_dtype
                = wei_dt == data_type_t::s8 ? data_type_t::u8 : wei_dt;
        rp.prepack.wei_dtype = wei_dt;
        rp.prepack.K = K;
        rp.prepack.N = N;
        rp.prepack.ldb = N;
        const size_t bytes = ro::weight_prepack_size(rp);
        if (bytes == 0) return {};
        nt::buffer_t out = nt::make_buffer(bytes);
        if (ro::reorder_direct(wei.get(), out.get(), rp) != status_t::success)
            return {};
        return out;
    }

    /// dst as the call finds it: the held values.
    nt::buffer_t fresh_dst() const {
        nt::buffer_t d = nt::make_buffer(dst_bytes());
        std::memcpy(d.get(), held.get(), dst_bytes());
        return d;
    }

    /// Runs the call on route into dst; served says whether the native
    /// BRGEMM ran it (a layout of the weight in its cache; a prepacked
    /// weight has no other kernel).
    status_t run(route_t route, void *dst, bool *served = nullptr) const {
        nt::call_t c = call(dst);
        // A call that names its algorithm, or its prepack, runs so under any
        // process algorithm: under the one that keeps other calls off the
        // native BRGEMM here.
        const nt::algo_pin_t pin(route == route_t::process
                        ? matmul_algo_t::native_brgemm_blocked
                        : kAlgoOffNative);
        nt::buffer_t packed;
        bool prepacked_served = false;
        if (route == route_t::prepacked) {
            packed = prepacked();
            if (packed.get() == nullptr) return status_t::failure;
            c.wei = packed.get();
            c.params.mem_format_b = 'r';
            c.params.reorder_format.format
                    = zendnnl::lowoha::packed_format::native_brgemm;
            c.params.lowoha_algo = matmul_algo_t::native_brgemm_blocked;
            status_t checked = status_t::success;
            const char *why = nullptr;
            prepacked_served
                    = nat::native_layout_check('r', c.transA, c.transB, c.M,
                              c.N, c.K, c.alpha, c.src, c.lda_or_tight(), c.wei,
                              c.ldb_or_tight(), c.bias, c.beta, c.dst,
                              c.ldc_or_tight(), c.is_weights_const,
                              /*batch_count=*/1, /*num_threads=*/1, c.gated,
                              c.params, checked, why)
                    && checked == status_t::success;
        } else if (route == route_t::per_call) {
            c.params.lowoha_algo = matmul_algo_t::native_brgemm_blocked;
        }
        const WeightCacheGuard cache(1);
        c.params.weight_cache_type = 1;
        mm::clear_matmul_native_weight_caches();
        const status_t st = nt::run_matmul(c);
        if (served != nullptr)
            *served = route == route_t::prepacked
                    ? prepacked_served
                    : nt::native_layouts(wei.get()) > 0;
        mm::clear_matmul_native_weight_caches();
        return st;
    }

    /// The reference kernel's result from the same dst.  It reads and
    /// writes f16 values only with AVX512-FP16: on a CPU without it, an f16
    /// destination no post-op reads is its f32 result rounded to f16.
    nt::buffer_t reference() const {
        const bool widen = dst_dt == data_type_t::f16
                && !zendnnl::common::zendnnl_platform_info()
                            .get_avx512_f16_status();
        if (!widen) {
            nt::buffer_t d = fresh_dst();
            const nt::call_t c = call(d.get());
            EXPECT_EQ(nt::run_reference(c, wei.get(), d.get()),
                    status_t::success);
            return d;
        }
        const size_t n = static_cast<size_t>(M) * N;
        nt::buffer_t wide = nt::make_buffer(n * sizeof(float));
        for (size_t i = 0; i < n; ++i)
            wide.as<float>()[i] = nt::load_f32(held.get(), data_type_t::f16, i);
        nt::call_t c = call(wide.get());
        c.params.dtypes.dst = data_type_t::f32;
        EXPECT_EQ(
                nt::run_reference(c, wei.get(), wide.get()), status_t::success);
        nt::buffer_t d = nt::make_buffer(dst_bytes());
        for (size_t i = 0; i < n; ++i)
            nt::store_f32(d.get(), data_type_t::f16, i, wide.as<float>()[i]);
        return d;
    }

    /// got against the reference: an integer destination within one step,
    /// a float one within the band of its type.
    ::testing::AssertionResult matches(
            const nt::buffer_t &got, const nt::buffer_t &ref) const {
        if (integer_dt(dst_dt))
            return nt::within_steps(
                    got.get(), N, ref.get(), N, dst_dt, M, N, 1);
        const bool narrow = dst_dt != data_type_t::f32
                || src_dt == data_type_t::bf16 || src_dt == data_type_t::f16;
        return nt::within_band(got.get(), N, ref.get(), N, dst_dt, M, N,
                narrow ? 1e-2f : 2e-4f, narrow ? 4e-2f : 2e-3f);
    }
};

/// The CPU runs the native BRGEMM over weights of dt: its base ISA, and
/// AVX512-BF16 for a bf16 weight, AVX512-VNNI for an s8 one.
bool runs_here(data_type_t wei_dt) {
    if (!nat::native_base_isa()) return false;
    const nat::UarchParams &u = nat::detect_uarch();
    if (wei_dt == data_type_t::bf16) return u.avx512bf16;
    if (wei_dt == data_type_t::s8) return u.avx512vnni;
    return wei_dt == data_type_t::f32 || wei_dt == data_type_t::f16;
}

// Not inlined: GCC 13 at -O3 otherwise constant-folds the empty dims of the
// returned post-op into a vector copy and reports -Wnonnull, which -Werror
// turns into a build error.
ZENDNNL_NOINLINE mm::matmul_post_op op_of(post_op_type_t type,
        float alpha = std::numeric_limits<float>::quiet_NaN(),
        float beta = 0.0f) {
    mm::matmul_post_op po;
    po.po_type = type;
    po.alpha = alpha;
    po.beta = beta;
    return po;
}

/// The reference backend retains its finite-bounds contract.  Give it the
/// finite representation equivalent to native's open clip sides.
nt::buffer_t reference_with_open_clips(const linear_t &l) {
    linear_t reference = l;
    const bool int_dst = l.dst_dt == data_type_t::s32
            || l.dst_dt == data_type_t::s8 || l.dst_dt == data_type_t::u8;
    const float top
            = int_dst ? 2147483520.0f : std::numeric_limits<float>::max();
    const float bottom
            = int_dst ? -2147483648.0f : std::numeric_limits<float>::lowest();
    for (mm::matmul_post_op &po : reference.ops) {
        if (po.po_type != post_op_type_t::clip) continue;
        if (std::isinf(po.alpha)) po.alpha = po.alpha > 0 ? top : bottom;
        if (std::isinf(po.beta)) po.beta = po.beta > 0 ? top : bottom;
    }
    return reference.reference();
}

/// Runs l on every route and compares each result with the reference; the
/// native BRGEMM serves every one.
void expect_native_matches_reference(const linear_t &l) {
    const nt::buffer_t ref = reference_with_open_clips(l);
    for (const route_t route : kRoutes) {
        SCOPED_TRACE(route_name(route));
        nt::buffer_t dst = l.fresh_dst();
        bool served = false;
        ASSERT_EQ(l.run(route, dst.get(), &served), status_t::success);
        EXPECT_TRUE(served) << "not on the native BRGEMM";
        EXPECT_TRUE(l.matches(dst, ref));
    }
}

struct types_t {
    data_type_t src, wei, dst;
};

/// The INT8 calls of a quantized linear, and a float call of each type.
const types_t kTypes[] = {
        {data_type_t::u8, data_type_t::s8, data_type_t::f32},
        {data_type_t::u8, data_type_t::s8, data_type_t::u8},
        {data_type_t::s8, data_type_t::s8, data_type_t::s8},
        {data_type_t::s8, data_type_t::s8, data_type_t::bf16},
        {data_type_t::f32, data_type_t::f32, data_type_t::f32},
        {data_type_t::bf16, data_type_t::bf16, data_type_t::bf16},
        {data_type_t::bf16, data_type_t::bf16, data_type_t::f32},
};

std::string types_name(const types_t &t) {
    return std::string(dt_name(t.src)) + " x " + dt_name(t.wei) + " -> "
            + dt_name(t.dst);
}

// A sum post-op adds scale * (dst - zero point) of the values the call
// finds in dst, at its place in the chain: alone, before and after an
// activation, and after a binary operand; at one row (the GEMV kernels),
// at rows of one kernel call and of several tiles, on one thread and on
// several, over N of whole blocks and not.  An s8 / u8 destination takes
// the sum's zero point.
TEST(NativeQuantizedLinear, SumPostOp) {
    using P = post_op_type_t;
    const std::vector<std::vector<P>> chains = {{P::sum}, {P::sum, P::relu},
            {P::relu, P::sum}, {P::binary_add, P::sum, P::clip}};
    uint32_t seed = 21000;
    std::vector<types_t> sum_types(std::begin(kTypes), std::end(kTypes));
    sum_types.push_back({data_type_t::u8, data_type_t::s8, data_type_t::f16});
    sum_types.push_back({data_type_t::s8, data_type_t::s8, data_type_t::s32});
    bool ran = false;
    for (const types_t &t : sum_types) {
        if (!runs_here(t.wei)) continue;
        ran = true;
        for (const auto &chain : chains)
            for (const int M : {1, 7, 40})
                for (const int N : {31, 96}) {
                    linear_t l(M, N, 100, t.src, t.wei, t.dst, seed += 7);
                    l.threads = M == 7 ? 1 : 4;
                    const bool int_dst = integer_dt(t.dst);
                    l.src_zp = t.src == data_type_t::u8 ? 11 : 0;
                    l.dst_zp = t.dst == data_type_t::u8 ? 5 : 0;
                    const nt::buffer_t operand = nt::random_buffer(
                            data_type_t::f32, static_cast<size_t>(M) * N,
                            seed + 5, -1.0f, 1.0f);
                    std::string name;
                    for (const P p : chain) {
                        mm::matmul_post_op po = op_of(p);
                        if (p == P::sum) {
                            po.alpha = 0.375f;
                            po.beta = int_dst && t.dst != data_type_t::s32
                                    ? 3.0f
                                    : 0.0f;
                        } else if (p == P::clip) {
                            po.alpha = -30.0f;
                            po.beta = 40.0f;
                        } else if (p == P::binary_add) {
                            po.buff = operand.get();
                            po.dtype = data_type_t::f32;
                            po.dims = {M, N};
                            po.leading_dim = N;
                        }
                        l.ops.push_back(po);
                        name += " " + std::to_string(static_cast<int>(p));
                    }
                    SCOPED_TRACE(types_name(t) + " chain" + name + " M "
                            + std::to_string(M) + " N " + std::to_string(N));
                    expect_native_matches_reference(l);
                }
    }
    if (!ran) GTEST_SKIP() << "no native ISA for any tested weight type";
}

// The sum's scale defaults to 1 (alpha left NaN), and a scale of 0 adds
// nothing.
TEST(NativeQuantizedLinear, SumScaleDefaultsAndZero) {
    if (!runs_here(data_type_t::f32)) GTEST_SKIP() << "no AVX-512";
    linear_t l(5, 70, 64, data_type_t::f32, data_type_t::f32, data_type_t::f32,
            21900);
    l.ops = {op_of(post_op_type_t::sum)};
    expect_native_matches_reference(l);
    // Scale 1: the call's own result plus what dst held.
    linear_t plain = l;
    plain.ops.clear();
    const nt::buffer_t without = plain.reference();
    nt::buffer_t with = l.fresh_dst();
    ASSERT_EQ(l.run(route_t::process, with.get()), status_t::success);
    for (size_t i = 0; i < static_cast<size_t>(l.M) * l.N; ++i)
        ASSERT_NEAR(with.as<float>()[i],
                without.as<float>()[i] + l.held.as<float>()[i], 1e-3f)
                << "element " << i;

    l.ops = {op_of(post_op_type_t::sum, 0.0f)};
    nt::buffer_t zero = l.fresh_dst();
    ASSERT_EQ(l.run(route_t::process, zero.get()), status_t::success);
    EXPECT_TRUE(nt::within_band(zero.get(), l.N, without.get(), l.N,
            data_type_t::f32, l.M, l.N, 2e-4f, 2e-3f));
}

// A sum before a softmax reads dst as the tile runs, one after it as the
// row finishes: either way the values the call found.
TEST(NativeQuantizedLinear, SumAroundASoftmax) {
    using P = post_op_type_t;
    if (!runs_here(data_type_t::f32)) GTEST_SKIP() << "no AVX-512";
    uint32_t seed = 22000;
    for (const auto &chain : std::vector<std::vector<P>> {{P::sum, P::softmax},
                 {P::softmax, P::sum},
                 {P::relu, P::sum, P::softmax, P::tanh}}) {
        for (const int M : {1, 9}) {
            linear_t l(M, 70, 48, data_type_t::f32, data_type_t::f32,
                    data_type_t::f32, seed += 7);
            std::string name;
            for (const P p : chain) {
                l.ops.push_back(op_of(p,
                        p == P::sum ? 0.5f
                                    : std::numeric_limits<float>::quiet_NaN()));
                name += " " + std::to_string(static_cast<int>(p));
            }
            SCOPED_TRACE("chain" + name + " M " + std::to_string(M));
            expect_native_matches_reference(l);
        }
    }
}

// The native BRGEMM does not apply a sum under a gated activation: the
// call that asks for it returns unimplemented and writes nothing, and under
// ZENDNNL_MATMUL_ALGO=3 the call returns what it returns off the native
// BRGEMM.
TEST(NativeQuantizedLinear, SumWithAGatedActivation) {
    if (!runs_here(data_type_t::bf16)) GTEST_SKIP() << "no AVX512-BF16";
    linear_t l(4, 64, 64, data_type_t::bf16, data_type_t::bf16,
            data_type_t::bf16, 22500);
    l.ops = {op_of(post_op_type_t::sum)};
    const WeightCacheGuard cache(1);
    const auto run = [&](matmul_algo_t process, matmul_algo_t per_call,
                             nt::buffer_t &dst) {
        const nt::algo_pin_t pin(process);
        nt::call_t c = l.call(dst.get());
        c.gated = mm::matmul_gated_act_t::silu_and_mul;
        c.params.lowoha_algo = per_call;
        c.params.weight_cache_type = 1;
        return nt::run_matmul(c);
    };
    nt::buffer_t asked = l.fresh_dst();
    EXPECT_EQ(run(kAlgoOffNative, matmul_algo_t::native_brgemm_blocked, asked),
            status_t::unimplemented);
    EXPECT_EQ(std::memcmp(asked.get(), l.held.get(), l.dst_bytes()), 0);

    nt::buffer_t off = l.fresh_dst();
    const status_t off_status = run(kAlgoOffNative, matmul_algo_t::none, off);
    nt::buffer_t process = l.fresh_dst();
    EXPECT_EQ(run(matmul_algo_t::native_brgemm_blocked, matmul_algo_t::none,
                      process),
            off_status);
    EXPECT_EQ(std::memcmp(process.get(), off.get(), l.dst_bytes()), 0);
    mm::clear_matmul_weight_caches();
}

/// x * max(0, min(1, alpha * x + beta)).
float hardswish(float x, float alpha, float beta) {
    const float v = alpha * x + beta;
    return v <= 0.0f ? 0.0f : v >= 1.0f ? x : x * v;
}

// The hardswish post-op is x * max(0, min(1, alpha * x + beta)): with alpha
// unset the standard one (1 / 6, 1 / 2, whatever beta holds), else alpha
// and beta as given.  On the native BRGEMM and on the reference kernel,
// each against the formula over the call's result without the post-op.
TEST(NativeQuantizedLinear, Hardswish) {
    struct form_t {
        float alpha, beta, want_alpha, want_beta;
    };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const form_t forms[]
            = {{nan, 0.0f, 1.0f / 6.0f, 0.5f}, {nan, 9.0f, 1.0f / 6.0f, 0.5f},
                    {1.0f / 6.0f, 0.5f, 1.0f / 6.0f, 0.5f},
                    {0.25f, 0.0f, 0.25f, 0.0f}, {0.02f, 0.3f, 0.02f, 0.3f}};
    uint32_t seed = 23000;
    bool ran = false;
    for (const types_t &t : kTypes) {
        if (!runs_here(t.wei) || integer_dt(t.dst)) continue;
        ran = true;
        for (const form_t &f : forms)
            for (const int M : {1, 13}) {
                SCOPED_TRACE(types_name(t) + " alpha " + std::to_string(f.alpha)
                        + " beta " + std::to_string(f.beta) + " M "
                        + std::to_string(M));
                linear_t l(M, 70, 96, t.src, t.wei, t.dst, seed += 7);
                // Results around the knees of the function.
                l.src_scale = 0.004f;
                const nt::buffer_t pre = l.reference();
                l.ops = {op_of(post_op_type_t::hardswish, f.alpha, f.beta)};
                expect_native_matches_reference(l);

                nt::buffer_t want = nt::make_buffer(l.dst_bytes());
                const size_t n = static_cast<size_t>(M) * l.N;
                for (size_t i = 0; i < n; ++i)
                    nt::store_f32(want.get(), t.dst, i,
                            hardswish(nt::load_f32(pre.get(), t.dst, i),
                                    f.want_alpha, f.want_beta));
                nt::buffer_t got = l.fresh_dst();
                ASSERT_EQ(
                        l.run(route_t::process, got.get()), status_t::success);
                // The post-op runs before the result is rounded to dst's
                // type; the formula here runs after.
                const bool narrow = t.dst != data_type_t::f32;
                EXPECT_TRUE(nt::within_band(got.get(), l.N, want.get(), l.N,
                        t.dst, M, l.N, narrow ? 2e-2f : 2e-4f,
                        narrow ? 6e-2f : 2e-3f));

                // Off the native BRGEMM the AOCL-DLP chain does not map the
                // post-op: the call runs on the reference kernel.
                const nt::algo_pin_t off(kAlgoOffNative);
                nt::buffer_t elsewhere = l.fresh_dst();
                nt::call_t c = l.call(elsewhere.get());
                c.params.weight_cache_type = 0;
                ASSERT_EQ(nt::run_matmul(c), status_t::success);
                EXPECT_EQ(nt::native_layouts(l.wei.get()), 0u);
                EXPECT_TRUE(nt::within_band(elsewhere.get(), l.N, want.get(),
                        l.N, t.dst, M, l.N, narrow ? 2e-2f : 2e-4f,
                        narrow ? 6e-2f : 2e-3f));
            }
    }
    mm::clear_matmul_weight_caches();
    if (!ran) GTEST_SKIP() << "no native ISA for a float destination";
}

// A hardswish whose alpha or beta is not finite is no post-op.
TEST(NativeQuantizedLinear, HardswishTakesFiniteParameters) {
    if (!runs_here(data_type_t::f32)) GTEST_SKIP() << "no AVX-512";
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (const auto &ab : std::vector<std::pair<float, float>> {
                 {inf, 0.5f}, {0.5f, inf}, {0.5f, nan}, {-inf, 0.0f}}) {
        linear_t l(3, 32, 32, data_type_t::f32, data_type_t::f32,
                data_type_t::f32, 23900);
        l.ops = {op_of(post_op_type_t::hardswish, ab.first, ab.second)};
        nt::buffer_t dst = l.fresh_dst();
        EXPECT_EQ(l.run(route_t::process, dst.get()), status_t::failure);
        EXPECT_EQ(std::memcmp(dst.get(), l.held.get(), l.dst_bytes()), 0);
    }
}

// A clip with an infinite bound leaves that side open: clip(0, +inf) is
// relu, clip(-inf, b) the minimum with b, and clip(-inf, +inf) nothing, on
// the native BRGEMM bit for bit.  A NaN bound is refused.
TEST(NativeQuantizedLinear, ClipWithAnInfiniteBound) {
    const float inf = std::numeric_limits<float>::infinity();
    uint32_t seed = 24000;
    bool ran = false;
    for (const types_t &t : kTypes) {
        if (!runs_here(t.wei)) continue;
        ran = true;
        for (const int M : {1, 11}) {
            SCOPED_TRACE(types_name(t) + " M " + std::to_string(M));
            linear_t l(M, 70, 96, t.src, t.wei, t.dst, seed += 7);
            l.src_zp = t.src == data_type_t::u8 ? 4 : 0;
            const auto result = [&](std::vector<mm::matmul_post_op> ops) {
                l.ops = std::move(ops);
                nt::buffer_t d = l.fresh_dst();
                EXPECT_EQ(l.run(route_t::process, d.get()), status_t::success);
                return d;
            };
            const auto same
                    = [&](const nt::buffer_t &a, const nt::buffer_t &b) {
                return nt::within_steps(
                        a.get(), l.N, b.get(), l.N, t.dst, M, l.N, 0);
            };
            EXPECT_TRUE(same(result({op_of(post_op_type_t::clip, 0.0f, inf)}),
                    result({op_of(post_op_type_t::relu)})));
            EXPECT_TRUE(same(result({op_of(post_op_type_t::clip, -inf, inf)}),
                    result({})));
            // A finite bound no result reaches is no bound either.
            EXPECT_TRUE(same(result({op_of(post_op_type_t::clip, -inf, 2.0f)}),
                    result({op_of(post_op_type_t::clip, -1e30f, 2.0f)})));
            // Compare every native selection with the reference kernel's
            // equivalent finite-bound representation.
            const nt::algo_pin_t on(matmul_algo_t::native_brgemm_blocked);
            l.ops = {op_of(post_op_type_t::clip, -inf, 2.0f)};
            expect_native_matches_reference(l);
            l.ops = {op_of(post_op_type_t::clip, -1.5f, inf)};
            expect_native_matches_reference(l);
        }
    }
    if (!runs_here(data_type_t::f32)) {
        if (!ran) GTEST_SKIP() << "no native ISA for any tested weight type";
        return;
    }
    linear_t l(3, 32, 32, data_type_t::f32, data_type_t::f32, data_type_t::f32,
            24900);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (const bool lower : {true, false}) {
        mm::matmul_post_op po = op_of(post_op_type_t::clip, 0.0f, 6.0f);
        (lower ? po.alpha : po.beta) = nan;
        // An unset alpha is the default lower bound, 0: only an explicit
        // NaN upper bound names none.
        l.ops = {po};
        nt::buffer_t dst = l.fresh_dst();
        EXPECT_EQ(l.run(route_t::process, dst.get()),
                lower ? status_t::success : status_t::failure);
    }
}

// The same clips off the native BRGEMM.  A non-native call is held to finite
// bounds and writes nothing on failure.  An explicit AOCL API selection keeps
// that contract even under ZENDNNL_MATMUL_ALGO=3 because API policy outranks
// the process environment.
TEST(NativeQuantizedLinear, ClipWithAnInfiniteBoundOffTheNativeBrgemm) {
    const float inf = std::numeric_limits<float>::infinity();
    uint32_t seed = 25000;
    const types_t types[]
            = {{data_type_t::f32, data_type_t::f32, data_type_t::f32},
                    {data_type_t::u8, data_type_t::s8, data_type_t::f32},
                    {data_type_t::u8, data_type_t::s8, data_type_t::u8}};
    for (const types_t &t : types) {
        SCOPED_TRACE(types_name(t));
        linear_t l(6, 64, 64, t.src, t.wei, t.dst, seed += 7);
        l.src_zp = t.src == data_type_t::u8 ? 4 : 0;
        for (const auto &bounds : std::vector<std::pair<float, float>> {
                     {0.0f, inf}, {-inf, 2.0f}, {-inf, inf}}) {
            SCOPED_TRACE("clip " + std::to_string(bounds.first) + " .. "
                    + std::to_string(bounds.second));
            l.ops = {op_of(post_op_type_t::clip, bounds.first, bounds.second)};
            for (const matmul_algo_t process :
                    std::vector<matmul_algo_t> {kAlgoOffNative}) {
                const nt::algo_pin_t off(process);
                nt::buffer_t dst = l.fresh_dst();
                nt::call_t c = l.call(dst.get());
                c.params.weight_cache_type = 0;
                EXPECT_EQ(nt::run_matmul(c), status_t::failure);
                EXPECT_EQ(
                        std::memcmp(dst.get(), l.held.get(), l.dst_bytes()), 0);
            }
            const nt::algo_pin_t on(matmul_algo_t::native_brgemm_blocked);
            nt::buffer_t dst = l.fresh_dst();
            nt::call_t c = l.call(dst.get());
            c.params.weight_cache_type = 0;
            c.params.lowoha_algo = matmul_algo_t::aocl_dlp_blocked;
            EXPECT_EQ(nt::run_matmul(c), status_t::failure);
            EXPECT_EQ(std::memcmp(dst.get(), l.held.get(), l.dst_bytes()), 0);
            EXPECT_EQ(nt::native_layouts(l.wei.get()), 0u);
        }
    }
    mm::clear_matmul_weight_caches();
}

// A call that explicitly asks for native may still take a safe single-call
// fallback.  Its open clip side is converted to the fallback representation
// before that route applies its finite-bound validation.
TEST(NativeQuantizedLinear, InfiniteClipSurvivesNativeHandback) {
    if (!ZENDNNL_DEPENDS_AOCLDLP) GTEST_SKIP() << "needs AOCL-DLP fallback";
    if (!runs_here(data_type_t::f32)) GTEST_SKIP() << "no AVX-512";
    const int M = 3, N = 32, K = 24;
    linear_t l(M, N, K, data_type_t::f32, data_type_t::f32, data_type_t::f32,
            25500);
    l.ops = {op_of(post_op_type_t::clip, 0.0f,
            std::numeric_limits<float>::infinity())};
    const auto run
            = [&](matmul_algo_t algo, nt::buffer_t &dst, bool finite = false) {
        mm::matmul_params p = l.call(dst.get()).params;
        p.lowoha_algo = algo;
        p.weight_cache_type = 0;
        if (finite) p.postop_[0].beta = std::numeric_limits<float>::max();
        mm::matmul_batch_params_t batch;
        return mm::matmul_direct('c', false, false, M, N, K, 1.0f, l.src.get(),
                M, l.wei.get(), K, l.bias.get(), 0.0f, dst.get(), M,
                /*is_weights_const=*/false, batch, p);
    };
    nt::buffer_t want = l.fresh_dst();
    nt::buffer_t got = l.fresh_dst();
    ASSERT_EQ(run(kAlgoOffNative, want, true), status_t::success);
    ASSERT_EQ(
            run(matmul_algo_t::native_brgemm_blocked, got), status_t::success);
    EXPECT_EQ(std::memcmp(got.get(), want.get(), l.dst_bytes()), 0);
}

// Leaky relu on an INT8 call, into a float and into a quantized destination.
TEST(NativeQuantizedLinear, LeakyRelu) {
    uint32_t seed = 26000;
    bool ran = false;
    for (const types_t &t : kTypes) {
        if (!runs_here(t.wei) || t.wei != data_type_t::s8) continue;
        ran = true;
        for (const int M : {1, 16}) {
            SCOPED_TRACE(types_name(t) + " M " + std::to_string(M));
            linear_t l(M, 96, 128, t.src, t.wei, t.dst, seed += 7);
            l.src_zp = t.src == data_type_t::u8 ? 128 : 0;
            l.dst_zp = t.dst == data_type_t::u8 ? 20 : 0;
            l.ops = {op_of(post_op_type_t::leaky_relu, 0.1f)};
            expect_native_matches_reference(l);
        }
    }
    if (!ran) GTEST_SKIP() << "no AVX512-VNNI";
}

// An s8 source with a source zero point, and a u8 one: one weight, and one
// prepack of it, serves both.
TEST(NativeQuantizedLinear, SourceZeroPointOfEitherSource) {
    if (!runs_here(data_type_t::s8)) GTEST_SKIP() << "no AVX512-VNNI";
    uint32_t seed = 27000;
    for (const data_type_t src : {data_type_t::s8, data_type_t::u8})
        for (const data_type_t dst : {data_type_t::f32, data_type_t::bf16,
                     data_type_t::s8, data_type_t::u8, data_type_t::s32})
            for (const int32_t zp : {-7, 0, 19})
                for (const int M : {1, 9, 33}) {
                    if (src == data_type_t::u8 && zp < 0) continue;
                    SCOPED_TRACE(std::string(dt_name(src)) + " -> "
                            + dt_name(dst) + " zp " + std::to_string(zp) + " M "
                            + std::to_string(M));
                    linear_t l(
                            M, 70, 200, src, data_type_t::s8, dst, seed += 7);
                    l.src_zp = zp;
                    expect_native_matches_reference(l);
                }
}

// An s8 source of one row with a per-tensor source scale over per-channel
// weight scales, at a K past one panel of the AOCL-DLP kernels, into a
// float destination: the call a framework's symmetric static W8A8 linear
// makes when it decodes one sequence.
TEST(NativeQuantizedLinear, PerTensorSourceScaleAtOneRow) {
    if (!runs_here(data_type_t::s8)) GTEST_SKIP() << "no AVX512-VNNI";
    uint32_t seed = 28000;
    for (const data_type_t dst : {data_type_t::bf16, data_type_t::f32})
        for (const int K : {2048, 4096})
            for (const int N : {2, 64, 100}) {
                SCOPED_TRACE(std::string("-> ") + dt_name(dst) + " K "
                        + std::to_string(K) + " N " + std::to_string(N));
                linear_t l(1, N, K, data_type_t::s8, data_type_t::s8, dst,
                        seed += 7);
                expect_native_matches_reference(l);
            }
}

// An f16 destination and an f16 bias on an INT8 call, on a CPU with
// AVX512-FP16 or without: the native BRGEMM widens and rounds f16 values
// with AVX-512 F.
TEST(NativeQuantizedLinear, F16DestinationAndBias) {
    if (!runs_here(data_type_t::s8)) GTEST_SKIP() << "no AVX512-VNNI";
    uint32_t seed = 29000;
    for (const data_type_t src : {data_type_t::s8, data_type_t::u8})
        for (const data_type_t bias :
                {data_type_t::f16, data_type_t::f32, data_type_t::bf16})
            for (const int M : {1, 12}) {
                SCOPED_TRACE(std::string(dt_name(src)) + " bias "
                        + dt_name(bias) + " M " + std::to_string(M));
                linear_t l(M, 70, 128, src, data_type_t::s8, data_type_t::f16,
                        seed += 7, bias);
                l.src_zp = src == data_type_t::u8 ? 3 : 0;
                expect_native_matches_reference(l);
            }
}

// An s8 destination with a destination zero point, and a u8 one.
TEST(NativeQuantizedLinear, DestinationZeroPointOfEitherType) {
    if (!runs_here(data_type_t::s8)) GTEST_SKIP() << "no AVX512-VNNI";
    uint32_t seed = 30000;
    for (const data_type_t dst : {data_type_t::s8, data_type_t::u8})
        for (const data_type_t src : {data_type_t::s8, data_type_t::u8})
            for (const int32_t zp : {-30, 0, 17})
                for (const int M : {1, 21}) {
                    if (dst == data_type_t::u8 && zp < 0) continue;
                    SCOPED_TRACE(std::string(dt_name(src)) + " -> "
                            + dt_name(dst) + " dst zp " + std::to_string(zp)
                            + " M " + std::to_string(M));
                    linear_t l(
                            M, 70, 128, src, data_type_t::s8, dst, seed += 7);
                    l.src_zp = src == data_type_t::u8 ? 9 : 0;
                    l.dst_zp = zp;
                    l.ops = {op_of(post_op_type_t::relu)};
                    expect_native_matches_reference(l);
                }
}

/// max(0, min(1, alpha * x + beta)).
float hardsigmoid(float x, float alpha, float beta) {
    const float v = alpha * x + beta;
    return v <= 0.0f ? 0.0f : v >= 1.0f ? 1.0f : v;
}

// The hardsigmoid post-op is max(0, min(1, alpha * x + beta)): with alpha
// unset the standard one (1 / 6, 1 / 2, whatever beta holds), else alpha
// and beta as given.  On the native BRGEMM and on the reference kernel,
// each against the formula over the call's result without the post-op.
TEST(NativeQuantizedLinear, Hardsigmoid) {
    struct form_t {
        float alpha, beta, want_alpha, want_beta;
    };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const form_t forms[]
            = {{nan, 0.0f, 1.0f / 6.0f, 0.5f}, {nan, 9.0f, 1.0f / 6.0f, 0.5f},
                    {1.0f / 6.0f, 0.5f, 1.0f / 6.0f, 0.5f},
                    {0.25f, 0.0f, 0.25f, 0.0f}, {0.02f, 0.3f, 0.02f, 0.3f}};
    uint32_t seed = 31000;
    bool ran = false;
    for (const types_t &t : kTypes) {
        if (!runs_here(t.wei) || integer_dt(t.dst)) continue;
        ran = true;
        for (const form_t &f : forms)
            for (const int M : {1, 13}) {
                SCOPED_TRACE(types_name(t) + " alpha " + std::to_string(f.alpha)
                        + " beta " + std::to_string(f.beta) + " M "
                        + std::to_string(M));
                linear_t l(M, 70, 96, t.src, t.wei, t.dst, seed += 7);
                // Results around the knees of the function.
                l.src_scale = 0.004f;
                const nt::buffer_t pre = l.reference();
                l.ops = {op_of(post_op_type_t::hardsigmoid, f.alpha, f.beta)};
                expect_native_matches_reference(l);

                nt::buffer_t want = nt::make_buffer(l.dst_bytes());
                const size_t n = static_cast<size_t>(M) * l.N;
                for (size_t i = 0; i < n; ++i)
                    nt::store_f32(want.get(), t.dst, i,
                            hardsigmoid(nt::load_f32(pre.get(), t.dst, i),
                                    f.want_alpha, f.want_beta));
                nt::buffer_t got = l.fresh_dst();
                ASSERT_EQ(
                        l.run(route_t::process, got.get()), status_t::success);
                // The post-op runs before the result is rounded to dst's
                // type; the formula here runs after.
                const bool narrow = t.dst != data_type_t::f32;
                EXPECT_TRUE(nt::within_band(got.get(), l.N, want.get(), l.N,
                        t.dst, M, l.N, narrow ? 2e-2f : 2e-4f,
                        narrow ? 6e-2f : 2e-3f));

                // Off the native BRGEMM the AOCL-DLP chain does not map the
                // post-op: the call runs on the reference kernel.
                const nt::algo_pin_t off(kAlgoOffNative);
                nt::buffer_t elsewhere = l.fresh_dst();
                nt::call_t c = l.call(elsewhere.get());
                c.params.weight_cache_type = 0;
                ASSERT_EQ(nt::run_matmul(c), status_t::success);
                EXPECT_EQ(nt::native_layouts(l.wei.get()), 0u);
                EXPECT_TRUE(nt::within_band(elsewhere.get(), l.N, want.get(),
                        l.N, t.dst, M, l.N, narrow ? 2e-2f : 2e-4f,
                        narrow ? 6e-2f : 2e-3f));
            }
    }
    mm::clear_matmul_weight_caches();
    if (!ran) GTEST_SKIP() << "no native ISA for a float destination";
}

// The two hard activations on every non-native backend that claims them.
// This coverage does not depend on AVX-512.
TEST(NativeQuantizedLinear, HardActivationsOnReferenceAndOnednn) {
    const int M = 5, N = 17, K = 13;
    linear_t l(M, N, K, data_type_t::f32, data_type_t::f32, data_type_t::f32,
            31800);
    const nt::buffer_t pre = l.reference();
    struct form_t {
        post_op_type_t op;
        float (*formula)(float, float, float);
    };
    const form_t forms[] = {
            {post_op_type_t::hardswish, hardswish},
            {post_op_type_t::hardsigmoid, hardsigmoid},
    };
    const auto run = [&](matmul_algo_t algo) {
        for (const form_t &f : forms) {
            l.ops = {op_of(f.op, 0.25f, 0.1f)};
            SCOPED_TRACE(std::to_string(static_cast<int>(f.op)) + " algo "
                    + std::to_string(static_cast<int>(algo)));
            const nt::algo_pin_t off(kAlgoOffNative);
            nt::buffer_t got = l.fresh_dst();
            nt::call_t c = l.call(got.get());
            c.params.lowoha_algo = algo;
            c.params.weight_cache_type = 0;
            ASSERT_EQ(nt::run_matmul(c), status_t::success);
            for (size_t i = 0; i < static_cast<size_t>(M) * N; ++i) {
                const float want = f.formula(pre.as<float>()[i], 0.25f, 0.1f);
                ASSERT_NEAR(got.as<float>()[i], want,
                        2e-4f + 2e-4f * std::fabs(want))
                        << "element " << i;
            }
        }
    };
    run(matmul_algo_t::reference);
    if (!ZENDNNL_DEPENDS_ONEDNN) GTEST_SKIP() << "oneDNN is not built";
    run(matmul_algo_t::onednn);
}

// A hardsigmoid on a quantized destination, and one whose alpha or beta is
// not finite, which is no post-op.
TEST(NativeQuantizedLinear, HardsigmoidIntoAQuantizedDestination) {
    uint32_t seed = 31900;
    bool ran = false;
    for (const types_t &t : kTypes) {
        if (!runs_here(t.wei) || !integer_dt(t.dst)) continue;
        ran = true;
        for (const int M : {1, 16}) {
            SCOPED_TRACE(types_name(t) + " M " + std::to_string(M));
            linear_t l(M, 96, 128, t.src, t.wei, t.dst, seed += 7);
            l.src_zp = t.src == data_type_t::u8 ? 128 : 0;
            l.dst_zp = t.dst == data_type_t::u8 ? 20 : 0;
            // A destination scale that spreads [0, 1] over the type.
            l.dst_scale = 100.0f;
            l.ops = {op_of(post_op_type_t::hardsigmoid)};
            expect_native_matches_reference(l);
        }
    }
    if (!runs_here(data_type_t::f32)) {
        if (!ran) GTEST_SKIP() << "no native ISA for any tested weight type";
        return;
    }
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (const auto &ab : std::vector<std::pair<float, float>> {
                 {inf, 0.5f}, {0.5f, inf}, {0.5f, nan}, {-inf, 0.0f}}) {
        linear_t l(3, 32, 32, data_type_t::f32, data_type_t::f32,
                data_type_t::f32, 31990);
        l.ops = {op_of(post_op_type_t::hardsigmoid, ab.first, ab.second)};
        nt::buffer_t dst = l.fresh_dst();
        EXPECT_EQ(l.run(route_t::process, dst.get()), status_t::failure);
        EXPECT_EQ(std::memcmp(dst.get(), l.held.get(), l.dst_bytes()), 0);
    }
}

// binary_sub subtracts a tensor from the result and binary_div divides the
// result by one, as binary_add adds and binary_mul multiplies: over an
// operand of the result's shape and over one row broadcast to every row,
// alone and in a chain, at one row and at several.  On the native BRGEMM,
// and off it on the reference kernel, which the AOCL-DLP chain hands the
// call to.
TEST(NativeQuantizedLinear, BinarySubAndDiv) {
    using P = post_op_type_t;
    const std::vector<std::vector<P>> chains
            = {{P::binary_sub}, {P::binary_div}, {P::binary_sub, P::relu},
                    {P::relu, P::binary_div}, {P::binary_add, P::binary_sub},
                    {P::binary_mul, P::binary_div, P::tanh}};
    uint32_t seed = 32000;
    bool ran = false;
    for (const types_t &t : kTypes) {
        if (!runs_here(t.wei)) continue;
        ran = true;
        for (const auto &chain : chains)
            for (const int M : {1, 7, 40})
                for (const bool row : {false, true}) {
                    const int N = M == 7 ? 31 : 96;
                    linear_t l(M, N, 100, t.src, t.wei, t.dst, seed += 7);
                    l.threads = M == 7 ? 1 : 4;
                    l.src_zp = t.src == data_type_t::u8 ? 11 : 0;
                    l.dst_zp = t.dst == data_type_t::u8 ? 5 : 0;
                    // One operand per binary post-op, none near zero: a
                    // divisor is one of them.
                    std::vector<nt::buffer_t> operands;
                    std::string name;
                    for (const P p : chain) {
                        mm::matmul_post_op po = op_of(p);
                        if (zendnnl::common::is_binary_post_op(p)) {
                            operands.push_back(nt::random_buffer(
                                    data_type_t::f32,
                                    static_cast<size_t>(row ? 1 : M) * N,
                                    seed + 5 + operands.size(), 0.5f, 2.0f));
                            po.buff = operands.back().get();
                            po.dtype = data_type_t::f32;
                            po.dims.push_back(row ? 1 : M);
                            po.dims.push_back(N);
                            po.leading_dim = N;
                        }
                        l.ops.push_back(po);
                        name += " " + std::to_string(static_cast<int>(p));
                    }
                    SCOPED_TRACE(types_name(t) + " chain" + name + " M "
                            + std::to_string(M) + " N " + std::to_string(N)
                            + (row ? " row operand" : " full operand"));
                    expect_native_matches_reference(l);

                    const nt::buffer_t ref = l.reference();
                    const nt::algo_pin_t off(kAlgoOffNative);
                    nt::buffer_t elsewhere = l.fresh_dst();
                    nt::call_t c = l.call(elsewhere.get());
                    c.params.weight_cache_type = 0;
                    ASSERT_EQ(nt::run_matmul(c), status_t::success);
                    EXPECT_EQ(nt::native_layouts(l.wei.get()), 0u);
                    EXPECT_TRUE(l.matches(elsewhere, ref));
                }
    }
    mm::clear_matmul_weight_caches();
    if (!ran) GTEST_SKIP() << "no native ISA for any tested weight type";
}

// What a binary_sub and a binary_div compute, against the call's result
// without them.
TEST(NativeQuantizedLinear, BinarySubAndDivAgainstTheFormula) {
    if (!runs_here(data_type_t::f32)) GTEST_SKIP() << "no AVX-512";
    const int M = 9, N = 70, K = 64;
    linear_t l(M, N, K, data_type_t::f32, data_type_t::f32, data_type_t::f32,
            32900);
    const nt::buffer_t pre = l.reference();
    const nt::buffer_t operand = nt::random_buffer(
            data_type_t::f32, static_cast<size_t>(M) * N, 32901, 0.5f, 2.0f);
    for (const post_op_type_t p :
            {post_op_type_t::binary_sub, post_op_type_t::binary_div}) {
        mm::matmul_post_op po = op_of(p);
        po.buff = operand.get();
        po.dtype = data_type_t::f32;
        po.dims = {M, N};
        po.leading_dim = N;
        l.ops = {po};
        for (const route_t route : kRoutes) {
            SCOPED_TRACE(std::string(route_name(route)) + " post-op "
                    + std::to_string(static_cast<int>(p)));
            nt::buffer_t got = l.fresh_dst();
            ASSERT_EQ(l.run(route, got.get()), status_t::success);
            for (size_t i = 0; i < static_cast<size_t>(M) * N; ++i) {
                const float x = pre.as<float>()[i];
                const float y = operand.as<float>()[i];
                const float want
                        = p == post_op_type_t::binary_sub ? x - y : x / y;
                ASSERT_NEAR(got.as<float>()[i], want,
                        2e-3f + 2e-4f * std::fabs(want))
                        << "element " << i;
            }
        }
    }
}

// An s8 weight of K past the K whose int32 sums no byte values overflow
// (kMaxSafeInt8AccumK), whole quads and not: every route serves it on the
// native BRGEMM with the reference kernel's results, at one row (the GEMV
// kernels) and at several, for a u8 and an s8 source, with a source zero
// point and without.  Dot, column-sum and zero-point arithmetic has matching
// modulo-2^32 semantics at such a K.  The sums of random values fit int32 by
// far.
TEST(NativeQuantizedLinear, AKPastTheInt32BoundOfByteValues) {
    if (!runs_here(data_type_t::s8)) GTEST_SKIP() << "needs AVX512-VNNI";
    uint32_t seed = 33000;
    for (const types_t &t : kTypes) {
        if (t.wei != data_type_t::s8) continue;
        for (const int M : {1, 6})
            for (const int K : {nat::kMaxSafeInt8AccumK + 1,
                         nat::kMaxSafeInt8AccumK + 7}) {
                linear_t l(M, 40, K, t.src, t.wei, t.dst, seed += 7);
                l.src_zp = t.src == data_type_t::u8 ? 11
                        : t.dst == data_type_t::s8  ? -3
                                                    : 0;
                l.dst_zp = t.dst == data_type_t::u8 ? 5 : 0;
                SCOPED_TRACE(types_name(t) + " M " + std::to_string(M) + " K "
                        + std::to_string(K) + " zp "
                        + std::to_string(l.src_zp));
                expect_native_matches_reference(l);
            }
    }
}

// A public BF16-to-S8 dynamic quantization at a K past the universal int32
// byte-dot bound runs natively and agrees with the independently selected
// reference route.
TEST(NativeQuantizedLinear, DynamicQuantizationPastTheInt32Bound) {
    if (!runs_here(data_type_t::s8)) GTEST_SKIP() << "needs AVX512-VNNI";
    const int M = 2, N = 16, K = nat::kMaxSafeInt8AccumK + 4;
    linear_t l(M, N, K, data_type_t::bf16, data_type_t::s8, data_type_t::f32,
            33500);
    const auto call = [&](void *dst, matmul_algo_t algo) {
        nt::call_t c = l.call(dst);
        c.params.dynamic_quant = true;
        c.params.dtypes.compute = data_type_t::s8;
        c.params.quant_params.src_scale.dims = {1, 1};
        c.params.lowoha_algo = algo;
        c.params.weight_cache_type = 1;
        return c;
    };
    nt::buffer_t expected = l.fresh_dst();
    {
        const nt::algo_pin_t off(kAlgoOffNative);
        ASSERT_EQ(
                nt::run_matmul(call(expected.get(), matmul_algo_t::reference)),
                status_t::success);
    }
    nt::buffer_t got = l.fresh_dst();
    {
        const nt::algo_pin_t on(matmul_algo_t::native_brgemm_blocked);
        ASSERT_EQ(nt::run_matmul(call(got.get(), matmul_algo_t::none)),
                status_t::success);
    }
    EXPECT_GT(nt::native_layouts(l.wei.get()), 0u);
    EXPECT_TRUE(l.matches(got, expected));
    mm::clear_matmul_weight_caches();
}

// At such a K a dot product that does not fit int32 wraps, as on oneDNN's
// brgemm: a source of 255s on a weight of 127s over K = 70000 sums to
// 2266950000, which the int32 sum holds as 2266950000 - 2^32.  The same on
// the raw weight and on the native prepack, at one row and at several.
TEST(NativeQuantizedLinear, AnInt32SumThatDoesNotFitWraps) {
    if (!runs_here(data_type_t::s8)) GTEST_SKIP() << "needs AVX512-VNNI";
    const int K = 70000, N = 40;
    static_assert(K > nat::kMaxSafeInt8AccumK, "a K past the bound");
    const int64_t exact = int64_t {255} * 127 * K;
    const float want = static_cast<float>(
            static_cast<int32_t>(static_cast<uint32_t>(exact)));
    ASSERT_LT(want, 0.0f);
    for (const int M : {1, 3}) {
        linear_t l(M, N, K, data_type_t::u8, data_type_t::s8, data_type_t::f32,
                33900 + M);
        std::memset(l.src.get(), 0xFF, static_cast<size_t>(M) * K);
        std::memset(l.wei.get(), 0x7F, static_cast<size_t>(K) * N);
        std::memset(l.bias.get(), 0, static_cast<size_t>(N) * sizeof(float));
        l.src_scale = 1.0f;
        for (int n = 0; n < N; ++n)
            l.wei_scale.as<float>()[n] = 1.0f;
        for (const route_t route : {route_t::process, route_t::prepacked}) {
            SCOPED_TRACE(
                    std::string(route_name(route)) + " M " + std::to_string(M));
            nt::buffer_t got = l.fresh_dst();
            bool served = false;
            ASSERT_EQ(l.run(route, got.get(), &served), status_t::success);
            EXPECT_TRUE(served) << "not on the native BRGEMM";
            for (size_t i = 0; i < static_cast<size_t>(M) * N; ++i)
                ASSERT_EQ(got.as<float>()[i], want) << "element " << i;
        }
        // The dot and its zero-point correction both wrap modulo 2^32:
        // when every source value equals its zero point they cancel to zero,
        // even though each term on its own is past the int32 bound.
        l.src_zp = 255;
        for (const route_t route : {route_t::process, route_t::prepacked}) {
            SCOPED_TRACE(std::string(route_name(route))
                    + " with a zero point M " + std::to_string(M));
            nt::buffer_t got = l.fresh_dst();
            bool served = false;
            ASSERT_EQ(l.run(route, got.get(), &served), status_t::success);
            EXPECT_TRUE(served) << "not on the native BRGEMM";
            for (size_t i = 0; i < static_cast<size_t>(M) * N; ++i)
                ASSERT_EQ(got.as<float>()[i], 0.0f) << "element " << i;
        }
    }
}

// The signed-source correction of a per-group call uses the same defined
// modulo-2^32 arithmetic as its VNNI dot.  Each 70,000-element group makes
// the old scalar `sum * -128` overflow signed int32.
TEST(NativeQuantizedLinear, LargeSignedPerGroupCorrectionIsDefined) {
    if (!runs_here(data_type_t::s8)) GTEST_SKIP() << "needs AVX512-VNNI";
    const int M = 3, N = 40, groups = 2, group_k = 70000;
    const int K = groups * group_k;
    linear_t l(
            M, N, K, data_type_t::s8, data_type_t::s8, data_type_t::f32, 34000);
    std::memset(l.src.get(), 0xFF, static_cast<size_t>(M) * K); // s8 -1
    std::memset(l.wei.get(), 1, static_cast<size_t>(K) * N);
    std::memset(l.bias.get(), 0, static_cast<size_t>(N) * sizeof(float));
    l.src_scale = 1.0f;
    l.wei_scale_groups = groups;
    l.wei_scale
            = nt::make_buffer(static_cast<size_t>(groups) * N * sizeof(float));
    std::fill(l.wei_scale.as<float>(),
            l.wei_scale.as<float>() + static_cast<size_t>(groups) * N, 1.0f);
    const float want = -static_cast<float>(K);
    for (const route_t route : {route_t::process, route_t::prepacked}) {
        SCOPED_TRACE(route_name(route));
        nt::buffer_t got = l.fresh_dst();
        bool served = false;
        ASSERT_EQ(l.run(route, got.get(), &served), status_t::success);
        EXPECT_TRUE(served) << "not on the native BRGEMM";
        for (size_t i = 0; i < static_cast<size_t>(M) * N; ++i)
            ASSERT_EQ(got.as<float>()[i], want) << "element " << i;
    }
}

} // namespace
