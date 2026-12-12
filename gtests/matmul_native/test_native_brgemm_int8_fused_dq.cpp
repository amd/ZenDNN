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

// INT8 calls of a bf16 / f32 source quantized per token to s8, whose tile
// region may quantize the source (int8_dq_fuse, native_int8_plan_t::dq):
// each worker the whole source into buffers of its own (worker), or every
// thread of the region a share of the rows into the call's buffers before
// one barrier (shared).  Every mode gives the bytes of the separate pass,
// in the destination and in the source scales the call writes back, over
// s8 weights with per-channel scales (DA8W8) and s4 weights with group
// scales or one group over K (DA8W4).  The reference is a call of a batched
// call's tiles (quiet), which always quantizes first; the process planner
// reads ZENDNNL_MATMUL_NATIVE_CONFIG once, so the modes the keys force run
// in child processes.  Also the rule of the plan field, the keys' parsing,
// and the separate pass of a call that finds no memory for the region's
// buffers.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include <omp.h>

#include <gtest/gtest.h>

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_call.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_brgemm_looper.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_weight_cache.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"
#include "matmul_native/native_brgemm_test_utils.hpp"

namespace {

namespace nt = native_brgemm_test;
namespace mm = zendnnl::lowoha::matmul;
namespace nat = zendnnl::lowoha::matmul::native;
using nt::buffer_t;
using dq_t = nat::native_int8_dq_t;
using zendnnl::memory::data_type_t;
using zendnnl::memory::status_t;

constexpr data_type_t kF32 = data_type_t::f32;
constexpr data_type_t kBf16 = data_type_t::bf16;
constexpr data_type_t kF16 = data_type_t::f16;
constexpr data_type_t kS8 = data_type_t::s8;
constexpr data_type_t kU8 = data_type_t::u8;
constexpr data_type_t kS4 = data_type_t::s4;
constexpr data_type_t kNone = data_type_t::none;

constexpr const char *kConfig = "ZENDNNL_MATMUL_NATIVE_CONFIG";

/// The rule's bound (int8_plan.cpp): the most rows a region quantizes.
constexpr int kRuleMaxM = 256;

bool vnni() {
    return nat::detect_uarch().avx512vnni;
}

const char *dt_name(data_type_t dt) {
    switch (dt) {
        case kF32: return "f32";
        case kBf16: return "bf16";
        case kF16: return "f16";
        case kS8: return "s8";
        case kS4: return "s4";
        default: return "none";
    }
}

/// The weights of the calls: s8 with per-channel f32 scales, s4 with {G, N}
/// bf16 scales over groups of K / G values, s4 of one group over K.
enum class wei_t { s8, s4_groups, s4_one };

const char *wei_name(wei_t w) {
    return w == wei_t::s8 ? "s8" : w == wei_t::s4_groups ? "s4g" : "s4one";
}

/// One call: an M x K source of src quantized per token to s8 with scales
/// of scale_dt (into the caller's buffer, or one the call allocates), on
/// threads threads, times an [N, K] weight of kind wei.
struct case_t {
    int M = 8, N = 96, K = 512;
    data_type_t src = kBf16;
    wei_t wei = wei_t::s8;
    int G = 1; ///< the s4 weight's groups
    data_type_t scale_dt = kF32;
    bool scale_buffer = true;
    data_type_t dst = kBf16, bias = kNone;
    float alpha = 1.0f, beta = 0.0f;
    int threads = 8;

    bool s4() const { return wei != wei_t::s8; }
    /// K of whole words of the weight's format: quads, or octets of s4.
    bool whole_words() const { return K % (s4() ? 8 : 4) == 0; }
    std::string name() const {
        std::string s = std::string(wei_name(wei)) + " " + dt_name(src) + " M "
                + std::to_string(M) + " K " + std::to_string(K) + " N "
                + std::to_string(N) + " threads " + std::to_string(threads);
        if (wei == wei_t::s4_groups) s += " G " + std::to_string(G);
        s += std::string(" scales ") + dt_name(scale_dt)
                + (scale_buffer ? "" : " (the call's)");
        s += std::string(" dst ") + dt_name(dst);
        if (bias != kNone) s += std::string(" bias ") + dt_name(bias);
        if (alpha != 1.0f || beta != 0.0f) s += " alpha/beta";
        return s;
    }
};

/// The mode the plan of c takes under int8_dq_fuse mode and
/// int8_dq_fuse_max_m max_m (-1 each: the rule), on a call the region can
/// quantize.
dq_t expected_mode(const case_t &c, int mode, int max_m) {
    const int most = max_m < 0 ? kRuleMaxM : max_m;
    if (!c.whole_words() || c.M < 2 || c.M > most || mode == 0)
        return dq_t::separate;
    return mode == 1 ? dq_t::worker : dq_t::shared;
}

/// A weight and its scales.
struct weight_t {
    buffer_t wei, scale;
};

/// The weight of c's shape, made once and kept: the native weight cache
/// keeps layouts by the weight's address, which no later weight may take.
const weight_t &weight_of(const case_t &c) {
    static std::map<std::tuple<int, int, int, int>, weight_t> weights;
    const auto key = std::make_tuple(static_cast<int>(c.wei), c.K, c.N, c.G);
    const auto it = weights.find(key);
    if (it != weights.end()) return it->second;
    const uint32_t seed = static_cast<uint32_t>(c.K * 31 + c.N * 7 + c.G);
    weight_t w;
    if (c.s4()) {
        w.wei = nt::random_buffer(kU8,
                nat::native_raw_weight_bytes(kS4, c.K, c.N, c.K, true), seed, 0,
                255);
        w.scale = nt::random_buffer(
                kBf16, static_cast<size_t>(c.G) * c.N, seed + 1, 0.002f, 0.01f);
    } else {
        w.wei = nt::random_buffer(
                kS8, static_cast<size_t>(c.N) * c.K, seed, -128, 127);
        w.scale = nt::random_buffer(kF32, c.N, seed + 1, 0.001f, 0.05f);
    }
    return weights.emplace(key, w).first->second;
}

/// The source, the bias and the destination's values before the call,
/// which beta reads.
struct operands_t {
    buffer_t src, bias, init;
};

operands_t operands_of(const case_t &c) {
    const uint32_t seed = static_cast<uint32_t>(c.M * 131 + c.K * 7 + c.N * 3
            + c.G + static_cast<int>(c.src) * 17 + static_cast<int>(c.wei) * 29
            + c.threads);
    operands_t o;
    o.src = nt::random_buffer(
            c.src, static_cast<size_t>(c.M) * c.K, seed, -3.0f, 5.0f);
    if (c.bias != kNone)
        o.bias = nt::random_buffer(c.bias, c.N, seed + 1, -2.0f, 2.0f);
    o.init = nt::random_buffer(
            c.dst, static_cast<size_t>(c.M) * c.N, seed + 2, -2.0f, 2.0f);
    return o;
}

/// The modes of the calls the calling thread made, by mode.
std::vector<uint64_t> dq_counts() {
    return {nat::native_int8_dq_calls(dq_t::separate),
            nat::native_int8_dq_calls(dq_t::worker),
            nat::native_int8_dq_calls(dq_t::shared)};
}

/// What a call gave: its status, its destination, the source scales it
/// wrote back (none without the caller's buffer) and the mode it took (the
/// one whose count rose by one; separate with any other change).
struct result_t {
    status_t status = status_t::failure;
    buffer_t dst, scales;
    dq_t dq = dq_t::separate;
    bool counted = false;
};

/// The call through native_brgemm_execute, over its weight's layout in the
/// native weight cache; quiet: as a tile of a batched call.
result_t run(const case_t &c, bool quiet = false) {
    const weight_t &w = weight_of(c);
    const operands_t o = operands_of(c);
    result_t r;
    r.dst = nt::make_buffer(o.init.bytes);
    std::memcpy(r.dst.get(), o.init.get(), o.init.bytes);
    if (c.scale_buffer)
        r.scales = nt::make_buffer(
                static_cast<size_t>(c.M) * nt::dt_bytes(c.scale_dt));
    mm::matmul_params p;
    p.dtypes.src = c.src;
    p.dtypes.wei = c.s4() ? kS4 : kS8;
    p.dtypes.dst = c.dst;
    p.dtypes.bias = c.bias;
    p.dtypes.compute = kS8;
    p.dynamic_quant = true;
    p.num_threads = c.threads;
    auto &qp = p.quant_params;
    qp.src_scale.buff = r.scales.get();
    qp.src_scale.dt = c.scale_dt;
    qp.src_scale.dims = {c.M, 1};
    qp.wei_scale.buff = w.scale.get();
    qp.wei_scale.dt = c.s4() ? kBf16 : kF32;
    qp.wei_scale.dims = {c.s4() ? c.G : 1, c.N};
    nat::GemmDescriptor d;
    d.M = c.M;
    d.N = c.N;
    d.K = c.K;
    d.lda = c.K;
    d.ldb = c.K;
    d.ldc = c.N;
    d.transA = false;
    d.transB = true;
    d.alpha = c.alpha;
    d.beta = c.beta;
    d.src_dt = c.src;
    d.wei_dt = p.dtypes.wei;
    d.dst_dt = c.dst;
    d.bias_dt = c.bias;
    d.bias = o.bias.get();
    d.is_weights_const = true;
    d.num_threads = c.threads;
    nat::native_weight_ref_t ref;
    ref.weight = w.wei.get();
    ref.pack_nr = nat::kNativeLayoutPackNr;
    ref.weight_cache_mode = 1;
    const std::vector<uint64_t> before = dq_counts();
    r.status = nat::native_brgemm_execute(
            d, ref, o.src.get(), r.dst.get(), o.bias.get(), p, nullptr, quiet);
    const std::vector<uint64_t> after = dq_counts();
    int rose = 0;
    for (int i = 0; i < 3; ++i) {
        if (after[i] == before[i] + 1) {
            r.dq = static_cast<dq_t>(i);
            ++rose;
        } else if (after[i] != before[i]) {
            rose = 2;
        }
    }
    r.counted = rose == 1;
    return r;
}

::testing::AssertionResult same_bytes(
        const buffer_t &got, const buffer_t &want) {
    if (got.bytes != want.bytes)
        return ::testing::AssertionFailure()
                << got.bytes << " bytes, not " << want.bytes;
    const uint8_t *g = got.as<uint8_t>(), *w = want.as<uint8_t>();
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < got.bytes; ++i)
        if (g[i] != w[i] && bad++ == 0) first = i;
    if (bad == 0) return ::testing::AssertionSuccess();
    return ::testing::AssertionFailure()
            << bad << " of " << got.bytes << " bytes differ, the first at "
            << first;
}

/// The failures of a call against the reference's bytes and the mode it
/// should take, described on stderr: a child reports them so.
int failures_of(const case_t &c, const result_t &got, const buffer_t &dst,
        const buffer_t &scales, dq_t want) {
    int bad = 0;
    const auto fail = [&](const std::string &what) {
        std::fprintf(stderr, "%s: %s\n", c.name().c_str(), what.c_str());
        ++bad;
    };
    if (got.status != status_t::success) fail("not served");
    if (!got.counted || got.dq != want)
        fail(std::string("mode ")
                + (got.counted ? nat::native_int8_dq_name(got.dq) : "uncounted")
                + ", not " + nat::native_int8_dq_name(want));
    const ::testing::AssertionResult d = same_bytes(got.dst, dst);
    if (!d) fail(std::string("the destination: ") + d.message());
    if (c.scale_buffer) {
        const ::testing::AssertionResult s = same_bytes(got.scales, scales);
        if (!s) fail(std::string("the source scales: ") + s.message());
    }
    return bad;
}

/// The calls of the comparison: every weight kind and source type, over row
/// counts around the bounds of the rule (2, the rule's worker-to-shared
/// change at M * K = 256 values a thread, 256) and past them, K odd
/// multiples of the words or groups, N of padded columns and of whole
/// blocks, teams of 1, 2, 7 and 32 threads, each type of the scales, in the
/// caller's buffer and in the call's own, bias, alpha and beta, and an f32
/// destination; then calls of one row (the GEMV kernels) and of K not whole
/// words (a copy pads their rows), which quantize first in every mode.
std::vector<case_t> comparison_cases() {
    std::vector<case_t> v;
    const int rows[] = {2, 3, 5, 8, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 72,
            255, 256, 257};
    const int teams[] = {1, 2, 7, 32};
    const int ns[] = {100, 96, 40, 72};
    const data_type_t scales[] = {kF32, kBf16, kF16};
    int i = 0;
    for (const wei_t wei : {wei_t::s8, wei_t::s4_groups, wei_t::s4_one})
        for (const data_type_t src : {kBf16, kF32})
            for (const int M : rows) {
                case_t c;
                c.M = M;
                c.src = src;
                c.wei = wei;
                // K odd multiples of quads, of groups of 32, of octets.
                if (wei == wei_t::s8) {
                    c.K = (i % 2 == 0 ? 129 : 257) * 4;
                } else if (wei == wei_t::s4_groups) {
                    c.G = i % 2 == 0 ? 17 : 9;
                    c.K = c.G * (i % 2 == 0 ? 32 : 128);
                } else {
                    c.K = (i % 2 == 0 ? 65 : 129) * 8;
                }
                c.N = ns[i % 4];
                c.threads = teams[(i / 2) % 4];
                c.scale_dt = scales[i % 3];
                c.scale_buffer = i % 5 != 2;
                c.bias = i % 4 == 1 ? kF32 : i % 4 == 3 ? kBf16 : kNone;
                c.dst = i % 6 == 4 ? kF32 : kBf16;
                v.push_back(c);
                ++i;
            }
    for (const wei_t wei : {wei_t::s8, wei_t::s4_groups, wei_t::s4_one}) {
        case_t c;
        c.wei = wei;
        c.K = 1024;
        c.G = wei == wei_t::s4_groups ? 8 : 1;
        // alpha and beta (the reference order), into bf16 and f32.
        for (const data_type_t dst : {kBf16, kF32}) {
            case_t ab = c;
            ab.M = 12;
            ab.dst = dst;
            ab.alpha = 0.5f;
            ab.beta = 0.75f;
            v.push_back(ab);
        }
        // A wide team over a call of more rows than threads, and of fewer.
        for (const int M : {4, 40}) {
            case_t t = c;
            t.M = M;
            t.N = 256;
            t.threads = 32;
            v.push_back(t);
        }
        // One row, and K not whole words.
        case_t one = c;
        one.M = 1;
        v.push_back(one);
        case_t odd = c;
        odd.M = 6;
        odd.K = wei == wei_t::s8 ? 1022 : 1020;
        odd.G = 1;
        if (wei == wei_t::s4_groups) odd.wei = wei_t::s4_one;
        v.push_back(odd);
    }
    return v;
}

/// The settings of the children and the modes their calls take, as
/// int8_dq_fuse and int8_dq_fuse_max_m (-1: unset).
struct setting_t {
    const char *config;
    int mode;
    int max_m;
};

class NativeBrgemmInt8FusedDq : public ::testing::Test {
protected:
    static void SetUpTestSuite() { mm::clear_matmul_weight_caches(); }
    static void TearDownTestSuite() { mm::clear_matmul_weight_caches(); }
    void SetUp() override {
        if (!vnni()) GTEST_SKIP() << "needs AVX-512 VNNI";
    }
};

// The calls give the reference's bytes in the mode the rule takes, and in
// each mode the keys force, also past the rule's rows.
TEST_F(NativeBrgemmInt8FusedDq, EveryModeGivesTheBytesOfTheSeparatePass) {
    const std::vector<case_t> cases = comparison_cases();
    nt::child_buffers_t shared;
    if (!nt::in_child()) {
        std::vector<buffer_t> refs;
        for (const case_t &c : cases) {
            SCOPED_TRACE(c.name());
            const result_t ref = run(c, true);
            ASSERT_EQ(ref.status, status_t::success);
            EXPECT_TRUE(ref.counted && ref.dq == dq_t::separate)
                    << "a tile of a batched call quantizes first";
            const result_t rule = run(c);
            EXPECT_EQ(failures_of(c, rule, ref.dst, ref.scales,
                              expected_mode(c, -1, -1)),
                    0);
            refs.push_back(ref.dst);
            refs.push_back(c.scale_buffer ? ref.scales : buffer_t {});
        }
        shared.publish(refs);
    }
    const setting_t settings[] = {{"int8_dq_fuse=0", 0, -1},
            {"int8_dq_fuse=1,int8_dq_fuse_max_m=1024", 1, 1024},
            {"int8_dq_fuse=2,int8_dq_fuse_max_m=1024", 2, 1024},
            {"int8_dq_fuse_max_m=8", -1, 8}, {"int8_dq_fuse_max_m=0", -1, 0}};
    for (const setting_t &s : settings)
        nt::expect_in_child({{kConfig, s.config}}, [&] {
            const std::vector<buffer_t> &refs = shared.buffers();
            if (refs.size() != 2 * cases.size()) {
                std::fprintf(stderr, "%zu reference buffers\n", refs.size());
                return 1;
            }
            int bad = 0;
            for (size_t i = 0; i < cases.size(); ++i)
                bad += failures_of(cases[i], run(cases[i]), refs[2 * i],
                        refs[2 * i + 1],
                        expected_mode(cases[i], s.mode, s.max_m));
            return bad;
        }, std::string(kConfig) + "=" + s.config);
}

// A call that finds no memory for the buffers of its region quantizes its
// source before the region, and gives the bytes of the separate pass; the
// next call takes its mode again.
TEST_F(NativeBrgemmInt8FusedDq, NoMemoryForTheBuffersQuantizesFirst) {
    for (const int mode : {1, 2}) {
        nt::expect_in_child(
                {{kConfig, mode == 1 ? "int8_dq_fuse=1" : "int8_dq_fuse=2"}},
                [mode] {
            int bad = 0;
            for (const wei_t wei : {wei_t::s8, wei_t::s4_groups}) {
                case_t c;
                c.wei = wei;
                c.M = 6;
                c.K = 1024;
                c.G = wei == wei_t::s4_groups ? 8 : 1;
                c.scale_buffer = wei == wei_t::s8;
                const result_t ref = run(c, true);
                nat::native_fail_next_dq_buffers(1);
                const result_t refused = run(c);
                bad += failures_of(
                        c, refused, ref.dst, ref.scales, dq_t::separate);
                const dq_t want = mode == 1 ? dq_t::worker : dq_t::shared;
                bad += failures_of(c, run(c), ref.dst, ref.scales, want);
            }
            return bad;
        }, mode == 1 ? "worker buffers refused" : "shared buffers refused");
    }
}

// Calls the region does not quantize under any setting, which give the
// reference's bytes: one inside a parallel region, and, in a child, one
// whose quantization ZENDNNL_DYNAMIC_QUANT_ALGO 2 moves to other kernels.
TEST_F(NativeBrgemmInt8FusedDq, KeepsCallsOfOtherQuantizations) {
    case_t c;
    c.M = 8;
    c.K = 512;
    const result_t ref = run(c, true);
    ASSERT_EQ(ref.status, status_t::success);
    result_t inside;
#pragma omp parallel num_threads(2)
    {
#pragma omp single
        inside = run(c);
    }
    EXPECT_EQ(failures_of(c, inside, ref.dst, ref.scales, dq_t::separate), 0);
    nt::expect_in_child(
            {{kConfig, "int8_dq_fuse=2"}, {"ZENDNNL_DYNAMIC_QUANT_ALGO", "2"}},
            [&] {
        const result_t first = run(c, true);
        const result_t other = run(c);
        return failures_of(c, other, first.dst, first.scales, dq_t::separate);
    }, "ZENDNNL_DYNAMIC_QUANT_ALGO=2");
}

// The verbose line of each call names the mode it took (int8_dq), also in
// a call whose region found no memory for its buffers: by the rule the
// workers' shares, forced (int8_dq_fuse 1) each worker the whole source.
TEST_F(NativeBrgemmInt8FusedDq, ThePlanLineNamesTheMode) {
    const struct {
        const char *config;
        const char *fused;
    } settings[] = {{nullptr, " int8_dq=shared "},
            {"int8_dq_fuse=1", " int8_dq=worker "}};
    for (const auto &s : settings)
        nt::expect_in_child(
                {{"ZENDNNL_API_LOG_LEVEL", "4"}, {kConfig, s.config}}, [&] {
            case_t few;
            few.M = 4;
            few.K = 512;
            case_t many = few;
            many.M = 40;
            case_t one = few;
            one.M = 1;
            const struct {
                const case_t *c;
                bool refuse;
                const char *want;
            } calls[] = {{&few, false, s.fused}, {&many, false, s.fused},
                    {&many, true, " int8_dq=separate "},
                    {&one, false, " int8_dq=separate "}};
            int bad = 0;
            for (const auto &k : calls) {
                if (k.refuse) nat::native_fail_next_dq_buffers(1);
                ::testing::internal::CaptureStdout();
                const result_t r = run(*k.c);
                const std::string out
                        = ::testing::internal::GetCapturedStdout();
                const size_t at = out.find("[MATMUL.NATIVE_BRGEMM] ");
                const size_t end = out.find('\n', at);
                const std::string line = at == std::string::npos
                        ? std::string()
                        : out.substr(at, end - at) + " ";
                if (r.status != status_t::success
                        || line.find(k.want) == std::string::npos) {
                    std::fprintf(stderr, "M %d: wanted%s in '%s'\n", k.c->M,
                            k.want, line.c_str());
                    ++bad;
                }
            }
            return bad;
        }, "the mode in the plan line");
}

/// The problem of a call of M x K over the weight kind wei on threads
/// threads, its bf16 source quantized in the call.
nat::native_problem_t problem_of(wei_t wei, int M, int K, int threads = 32) {
    nat::native_problem_t p;
    p.M = M;
    p.N = 4096;
    p.K = K;
    p.pack_nr = nat::kNativeLayoutPackNr;
    p.threads = threads;
    p.src_dt = kBf16;
    p.wei_dt = wei == wei_t::s8 ? kS8 : kS4;
    p.dst_dt = kBf16;
    p.dynamic_quant = true;
    p.int8_scheme = wei == wei_t::s8 ? nat::native_int8_scheme_t::per_channel
                                     : nat::native_int8_scheme_t::per_group;
    if (wei != wei_t::s8) {
        p.wei_group_size = wei == wei_t::s4_one ? K : 128;
        p.wei_scale_bytes = 2;
    }
    return p;
}

/// The mode of the plan of p under settings.
dq_t planned_mode(const nat::native_problem_t &p, const char *settings = "") {
    nat::native_config_t cfg;
    std::string why;
    EXPECT_TRUE(nat::parse_native_config(settings, cfg, why)) << why;
    const nat::heuristic_params_t hp
            = nat::apply_native_config(nat::heuristic_params_t {}, cfg);
    return nat::heuristic_plan(p, nt::native_example_uarch(), hp).int8.dq;
}

// A call whose workers' buffers exceed what a thread keeps
// (kInt8DqWorkerKeepBytes: here 32 workers of a 256 x 4096 source each)
// takes buffers of its own, freed with it: it gives the bytes of the
// separate pass, and the calling thread keeps no more than the bound.  The
// u8 view stays off: a machine of int8_wide_dot takes it for this call,
// which then quantizes its source first.
TEST_F(NativeBrgemmInt8FusedDq, LargeWorkerBuffersAreTheCallsOwn) {
    nt::expect_in_child(
            {{kConfig, "int8_dq_fuse=1,int8_dq_fuse_max_m=1024,int8_u8_src=0"}},
            [] {
        case_t big;
        big.M = 256;
        big.K = 4096;
        big.N = 1024;
        big.threads = 32;
        const result_t ref = run(big, true);
        const result_t got = run(big);
        int bad = failures_of(big, got, ref.dst, ref.scales, dq_t::worker);
        const size_t kept = nat::native_int8_dq_worker_bytes_kept();
        if (kept > nat::kInt8DqWorkerKeepBytes) {
            std::fprintf(stderr, "the thread keeps %zu bytes\n", kept);
            ++bad;
        }
        return bad;
    }, "the workers' buffers of a large call");
}

// A region whose workers each quantize the source takes buffers for the
// workers of the call's units, not for its team: one worker (threads_cap 1)
// of a team of 32 keeps one worker's rows and scales, and the call gives
// the bytes of the separate pass.
TEST_F(NativeBrgemmInt8FusedDq, WorkerBuffersFollowTheWorkers) {
    nt::expect_in_child(
            {{kConfig,
                    "int8_dq_fuse=1,int8_dq_fuse_max_m=1024,int8_u8_src=0,"
                    "threads_cap=1"}},
            [] {
        case_t c;
        c.M = 256;
        c.K = 4096;
        c.N = 1024;
        c.threads = 32;
        const result_t ref = run(c, true);
        const result_t got = run(c);
        int bad = failures_of(c, got, ref.dst, ref.scales, dq_t::worker);
        // 256 x 4096 rows, then 256 f32 scales, in whole cache lines.
        const size_t lines = size_t {256} * 4096
                + ((size_t {256} * sizeof(float) + 63) & ~size_t {63});
        const size_t kept = nat::native_int8_dq_worker_bytes_kept();
        if (kept != lines) {
            std::fprintf(stderr, "the thread keeps %zu bytes, not %zu\n", kept,
                    lines);
            ++bad;
        }
        return bad;
    }, "the buffers of one worker");
}

// The rule: from 2 rows to 256 the workers share the rows of the source;
// one row (the GEMV kernels), more rows than 256 and the problems of other
// sources, weights and routes quantize first.  The keys force a mode and
// bound the rows.
TEST(NativeBrgemmInt8FusedDqRule, TheModeOfEachRowCountAndK) {
    for (const wei_t wei : {wei_t::s8, wei_t::s4_groups, wei_t::s4_one})
        for (const int K : {512, 2048, 4096, 14336})
            for (int M = 1; M <= 264; ++M) {
                SCOPED_TRACE(std::string(wei_name(wei)) + " M "
                        + std::to_string(M) + " K " + std::to_string(K));
                const nat::native_problem_t p = problem_of(wei, M, K);
                const dq_t rule = M < 2 || M > kRuleMaxM ? dq_t::separate
                                                         : dq_t::shared;
                EXPECT_EQ(planned_mode(p), rule);
                const bool fused = M >= 2 && M <= 128;
                EXPECT_EQ(planned_mode(p, "int8_dq_fuse=0"), dq_t::separate);
                EXPECT_EQ(planned_mode(
                                  p, "int8_dq_fuse=1,int8_dq_fuse_max_m=128"),
                        fused ? dq_t::worker : dq_t::separate);
                EXPECT_EQ(planned_mode(
                                  p, "int8_dq_fuse=2,int8_dq_fuse_max_m=128"),
                        fused ? dq_t::shared : dq_t::separate);
                EXPECT_EQ(planned_mode(p, "int8_dq_fuse_max_m=0"),
                        dq_t::separate);
                EXPECT_EQ(planned_mode(p, "int8_dq_fuse_max_m=16"),
                        M <= 16 ? rule : dq_t::separate);
            }
    // Not a source the call quantizes, a transposed one, a per-group s8
    // weight, a GGML weight, a bf16 weight: none whatever the keys say.
    const char *const forced = "int8_dq_fuse=2";
    nat::native_problem_t given = problem_of(wei_t::s8, 8, 4096);
    given.src_dt = kS8;
    given.dynamic_quant = false;
    EXPECT_EQ(planned_mode(given, forced), dq_t::separate);
    nat::native_problem_t trans = problem_of(wei_t::s8, 8, 4096);
    trans.trans_a = true;
    EXPECT_EQ(planned_mode(trans, forced), dq_t::separate);
    nat::native_problem_t group = problem_of(wei_t::s8, 8, 4096);
    group.int8_scheme = nat::native_int8_scheme_t::per_group;
    EXPECT_EQ(planned_mode(group, forced), dq_t::separate);
    nat::native_problem_t ggml = problem_of(wei_t::s4_groups, 8, 4096);
    ggml.ggml = nat::native_ggml_t::q4_0;
    ggml.wei_group_size = 32;
    EXPECT_EQ(planned_mode(ggml, forced), dq_t::separate);
    nat::native_problem_t bf16 = problem_of(wei_t::s8, 8, 4096);
    bf16.wei_dt = kBf16;
    bf16.dynamic_quant = false;
    EXPECT_EQ(planned_mode(bf16, forced), dq_t::separate);
    // The team does not move it.
    for (const int threads : {1, 2, 7, 128})
        EXPECT_EQ(planned_mode(problem_of(wei_t::s8, 8, 4096, threads)),
                dq_t::shared)
                << threads;
}

// The keys: int8_dq_fuse -1 .. 2 and int8_dq_fuse_max_m -1 .. 2^30, each
// back as it was written; anything else is refused.
TEST(NativeBrgemmInt8FusedDqRule, TheKeysParse) {
    for (const char *good : {"int8_dq_fuse=-1", "int8_dq_fuse=0",
                 "int8_dq_fuse=1", "int8_dq_fuse=2", "int8_dq_fuse_max_m=-1",
                 "int8_dq_fuse_max_m=0", "int8_dq_fuse_max_m=128",
                 "int8_dq_fuse_max_m=1073741824",
                 "int8_dq_fuse=2,int8_dq_fuse_max_m=96"}) {
        nat::native_config_t cfg;
        std::string why;
        ASSERT_TRUE(nat::parse_native_config(good, cfg, why))
                << good << ": " << why;
        EXPECT_EQ(nat::format_native_config(cfg), good);
    }
    nat::native_config_t cfg;
    std::string why;
    ASSERT_TRUE(nat::parse_native_config(
            "int8_dq_fuse=1,int8_dq_fuse_max_m=96", cfg, why));
    const nat::heuristic_params_t hp
            = nat::apply_native_config(nat::heuristic_params_t {}, cfg);
    EXPECT_EQ(hp.int8.dq_fuse, 1);
    EXPECT_EQ(hp.int8.dq_fuse_max_m, 96);
    EXPECT_EQ(nat::heuristic_params_t {}.int8.dq_fuse, -1);
    EXPECT_EQ(nat::heuristic_params_t {}.int8.dq_fuse_max_m, -1);
    for (const char *bad : {"int8_dq_fuse=3", "int8_dq_fuse=-2",
                 "int8_dq_fuse=shared", "int8_dq_fuse_max_m=-2",
                 "int8_dq_fuse_max_m=1073741825", "int8_dq_fuse_max_m=x"}) {
        nat::native_config_t c;
        std::string w;
        EXPECT_FALSE(nat::parse_native_config(bad, c, w)) << bad;
    }
    // An s4 call (per group) keeps both: neither is a per-channel key.
    nat::native_config_t s4 = nat::native_config_for_scheme(
            cfg, nat::native_int8_scheme_t::per_group, nullptr);
    EXPECT_TRUE(s4 == cfg);
}

} // namespace
