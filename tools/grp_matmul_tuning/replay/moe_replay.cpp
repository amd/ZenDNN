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

// Op-level replay of one routed MoE layer: times routed_fused_moe_direct as
// vLLM's zentorch plugin calls it (run_zendnn_routed_moe in FusedMoE.cpp), for
// the offline tuner of group matmul ALGO 4 (N-tile flat parallel).
//
// The call: layout 'r', source not transposed, a [T, H] source and output of
// the activation type (bf16; f16 for --dtype f16), both with leading dimension
// H; topk_ids [T, topk] int32 and topk_weights [T, topk] f32, rows topk apart,
// no expert map, skip_weighted false, reduce_output true; the primary
// projection W13 [E, 2I, H] (output 2I, input H, trans_weight, ldb H) and the
// secondary W2 [E, H, I] (output H, input I, trans_weight, ldb I), each one
// tight [E, ...] tensor; each projection's matmul_params with its dtypes and
// the plugin's op name, everything else (num_threads 0, weight cache type 2,
// no buffer capacity) at its default; the gated activation silu_and_mul or
// gelu_and_mul (W13 rows [gate | up]) or swiglu_oai_mul (interleaved
// (gate, up) row pairs).
//   bf16 / f16: weights of the activation type, compute none, no scales.
//   s8 (DA8W8): s8 weights, compute s8, dynamic_quant, wei_scale {E, 2I} and
//     {E, H} (f32, bf16 with --scale-dt bf16), src_scale {nullptr, scale dt,
//     {T, 1}}.
//   s4 (W4A8): two's complement nibbles, the even k in the low nibble, so
//     [E, 2I, H / 2] and [E, H, I / 2] bytes with ldb in values; wei_scale per
//     --group K values, {E, H / g, 2I} and {E, I / g, H}; the rest as s8.
// act=swiglu_oai adds GPT-OSS's expert biases, of the activation type ([E, 2I]
// and [E, H]); the other activations have none.
//
// Data: every value is drawn from a counter-based generator keyed by --seed,
// the tensor and the element, so the data does not depend on the thread
// count, on --layers or on the other routings of the run.  Weights are about
// 1/sqrt(fan-in) (after their scales), so gates stay O(1) and outputs finite.
//
// Routings: uniform (each token draws topk distinct experts), zipf:<s>
// (expert popularity 1/rank^s over a seeded permutation, topk distinct experts
// per token by popularity), or profiled:<file>, a benchdnn grouped MoE input
// whose every routing line (a k-means medoid of real routing, weighted by its
// `# freq=N`) gives the per-expert row counts M of one call: T = sum(M) / topk
// tokens, the active experts spread over E by a seeded permutation, slot i of
// the expert-major slot list given to token i mod T.
//
// Timing: --warmup passes, then --iters timed passes; a pass calls every
// routing on every layer (routing-major, the layers round-robin, so each
// layer's weights come back cold, as in a model), and its figure is the mean
// call time, weighted by the routings' freq.  RESULT reports the passes'
// median, mean, min, p90 and median absolute deviation in microseconds.  CHECK
// is the 64-bit FNV-1a hash of the outputs of the first timed pass.
//
// Usage: moe_replay --shape E=..,H=..,I=..,topk=..,act=silu|gelu|swiglu_oai
//                   --dtype bf16|f16|s8|s4 [--group 128] --tokens T
//                   --routing uniform|zipf:<s>|profiled:<file> [--layers 4]
//                   [--iters 30] [--warmup 3] [--threads t] [--check 0|1]
//                   [--name tag] [--seed 1] [--routings 1]
//                   [--scale-dt f32|bf16] [--compare]
// --routings draws that many synthetic routings; --compare runs the first call
// (layer 0, first routing) against a scalar FP32 reference instead of timing.
#include <omp.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "zendnnl.hpp"

#include "lowoha_operators/matmul/group_matmul/common/grp_matmul_env.hpp"

namespace mm = zendnnl::lowoha::matmul;
using zendnnl::common::data_type_t;
using zendnnl::error_handling::status_t;

namespace {

/// zentorch's op name, longer than the small-string buffer, so each call
/// copies it as the plugin's does.
constexpr const char *kPluginOp = "zentorch::zentorch_fused_moe";

/// The ERROR status of a failure outside the API, whose statuses are status_t
/// values (success = 1).
constexpr int kHarnessStatus = -100;

constexpr uint64_t kGamma = 0x9E3779B97F4A7C15ull;
constexpr uint64_t kFnvOffset = 1469598103934665603ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;

/// A NaN in both bf16 and f16: --compare's mark of an unwritten output.
constexpr uint16_t kPoison = 0x7fc1u;

/// --compare passes when both errors stay within these.
constexpr double kTolMaxRel = 3e-2;
constexpr double kTolRelMae = 1e-2;

/// Tags of the seeded data streams.
enum : uint64_t {
    kWeightStream = 1,
    kRouteStream,
    kSourceStream,
    kRouterStream,
    kZipfStream,
    kProfileStream
};

enum class wei_t { bf16, f16, s8, s4 };
enum class act_t { silu, gelu, swiglu_oai };
enum class route_t { uniform, zipf, profiled };

std::string g_name = "moe_replay";

/// `s` with spaces as %20 and other blanks and controls as %XX, so a value
/// never splits a line's fields.
std::string encode(const std::string &s) {
    std::string out;
    for (const unsigned char c : s) {
        if (c <= 0x20 || c == 0x7f) {
            char hex[4];
            std::snprintf(hex, sizeof(hex), "%%%02X", c);
            out += hex;
        } else {
            out += static_cast<char>(c);
        }
    }
    return out;
}

[[noreturn]] void fail(int status, const std::string &what, int code = 1) {
    std::fflush(stdout);
    std::printf("ERROR name=%s status=%d what=%s\n", encode(g_name).c_str(),
            status, encode(what).c_str());
    std::fflush(stdout);
    std::exit(code);
}

const char *status_name(status_t s) {
    switch (s) {
        case status_t::success: return "success";
        case status_t::failure: return "failure";
        case status_t::unimplemented: return "unimplemented";
        case status_t::bad_object: return "bad_object";
        case status_t::op_bad_context: return "op_bad_context";
        case status_t::op_bad_io: return "op_bad_io";
        case status_t::op_bad_forced_kernel: return "op_bad_forced_kernel";
        case status_t::utils_bad_module_name: return "utils_bad_module_name";
        case status_t::utils_bad_dynamic_module:
            return "utils_bad_dynamic_module";
        case status_t::memory_bad_size: return "memory_bad_size";
        case status_t::memory_bad_aligned_size:
            return "memory_bad_aligned_size";
        case status_t::memory_bad_order: return "memory_bad_order";
        case status_t::memory_bad_stride: return "memory_bad_stride";
        case status_t::memory_bad_base: return "memory_bad_base";
        case status_t::memory_bad_index: return "memory_bad_index";
        case status_t::memory_bad_storage: return "memory_bad_storage";
        case status_t::config_bad_json_file: return "config_bad_json_file";
        case status_t::memory_bad_meta: return "memory_bad_meta";
        case status_t::memory_bad_quant: return "memory_bad_quant";
        case status_t::lru_node_not_found: return "lru_node_not_found";
        case status_t::lru_node_exists: return "lru_node_exists";
        case status_t::bad_hash_object: return "bad_hash_object";
        case status_t::isa_unsupported: return "isa_unsupported";
    }
    return "unknown";
}

// ── Seeded data ─────────────────────────────────────────────────────────────

uint64_t fmix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/// Word i of `stream` (splitmix64), computable in any order.
uint64_t word_at(uint64_t stream, uint64_t i) {
    return fmix(stream + (i + 1) * kGamma);
}

uint64_t stream_seed(uint64_t seed, uint64_t tag, uint64_t index) {
    return fmix(
            fmix(fmix(seed + kGamma) + tag * kGamma) + (index + 1) * kGamma);
}

struct rng_t {
    uint64_t s;
    uint64_t next() {
        s += kGamma;
        return fmix(s);
    }
    /// Uniform in [0, 1).
    double unit() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
    /// Uniform in [0, n).
    uint32_t below(uint32_t n) {
        return static_cast<uint32_t>(((next() >> 32) * n) >> 32);
    }
};

/// f(i, word i of `stream`) for i < n, in parallel.
template <typename F>
void par_words(size_t n, uint64_t stream, F &&f) {
    const int64_t count = static_cast<int64_t>(n);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < count; ++i)
        f(static_cast<size_t>(i), word_at(stream, static_cast<uint64_t>(i)));
}

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float bf16_to_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t to_half(float v, bool f16) {
    return f16 ? zendnnl::common::float16_t::f32_to_f16_val(v) : f32_to_bf16(v);
}

float from_half(uint16_t h, bool f16) {
    return f16 ? zendnnl::common::float16_t::f16_to_f32_val(h) : bf16_to_f32(h);
}

/// 64-byte aligned memory, freed with the object.
struct buf_t {
    void *p = nullptr;
    size_t bytes = 0;
    buf_t() = default;
    explicit buf_t(size_t n) : bytes(n) {
        if (posix_memalign(
                    &p, 64, std::max<size_t>(64, (n + 63) & ~size_t {63}))
                != 0) {
            p = nullptr;
        }
        if (p == nullptr) {
            fail(kHarnessStatus,
                    "out_of_memory:" + std::to_string(n) + "_bytes");
        }
    }
    buf_t(buf_t &&o) noexcept : p(o.p), bytes(o.bytes) {
        o.p = nullptr;
        o.bytes = 0;
    }
    buf_t &operator=(buf_t &&o) noexcept {
        if (this != &o) {
            std::free(p);
            p = o.p;
            bytes = o.bytes;
            o.p = nullptr;
            o.bytes = 0;
        }
        return *this;
    }
    buf_t(const buf_t &) = delete;
    buf_t &operator=(const buf_t &) = delete;
    ~buf_t() { std::free(p); }
    template <typename T>
    T *as() const {
        return static_cast<T *>(p);
    }
};

/// n bf16 or f16 values uniform in (-amp, amp).
void fill_half(uint16_t *dst, size_t n, uint64_t stream, float amp, bool f16) {
    par_words((n + 3) / 4, stream, [=](size_t i, uint64_t w) {
        for (size_t q = 0; q < 4 && 4 * i + q < n; ++q) {
            const float u
                    = (static_cast<float>((w >> (16 * q)) & 0xffffu) + 0.5f)
                    * (1.0f / 65536.0f);
            dst[4 * i + q] = to_half((2.0f * u - 1.0f) * amp, f16);
        }
    });
}

/// n int8 values in [-127, 127].
void fill_s8(int8_t *dst, size_t n, uint64_t stream) {
    par_words((n + 7) / 8, stream, [=](size_t i, uint64_t w) {
        for (size_t q = 0; q < 8 && 8 * i + q < n; ++q) {
            const int b = static_cast<int>((w >> (8 * q)) & 0xffu);
            dst[8 * i + q] = static_cast<int8_t>(((b * 255) >> 8) - 127);
        }
    });
}

/// n random bytes: as s4 pairs, every nibble uniform in [-8, 7].
void fill_bytes(uint8_t *dst, size_t n, uint64_t stream) {
    par_words((n + 7) / 8, stream, [=](size_t i, uint64_t w) {
        for (size_t q = 0; q < 8 && 8 * i + q < n; ++q)
            dst[8 * i + q] = static_cast<uint8_t>(w >> (8 * q));
    });
}

/// n scales uniform in [0.75, 1.25) * base, as f32 or bf16.
void fill_scales(void *dst, size_t n, uint64_t stream, float base, bool bf16) {
    par_words(n, stream, [=](size_t i, uint64_t w) {
        const float v = base
                * (0.75f
                        + 0.5f
                                * static_cast<float>(
                                        static_cast<double>(w >> 11)
                                        * 0x1.0p-53));
        if (bf16)
            static_cast<uint16_t *>(dst)[i] = f32_to_bf16(v);
        else
            static_cast<float *>(dst)[i] = v;
    });
}

// ── Options ─────────────────────────────────────────────────────────────────

struct options_t {
    int E = 0, H = 0, I = 0, topk = 0;
    act_t act = act_t::silu;
    std::string act_name;
    wei_t wei = wei_t::bf16;
    std::string dtype;
    int group = 128;
    int tokens = 0;
    std::string routing;
    route_t route = route_t::uniform;
    double zipf_s = 0.0;
    std::string profile;
    int layers = 4, iters = 30, warmup = 3, threads = 0;
    bool check = true;
    std::string name;
    uint64_t seed = 1;
    int draws = 1;
    bool scale_bf16 = false;
    bool compare = false;

    bool quantized() const { return wei == wei_t::s8 || wei == wei_t::s4; }
    bool f16() const { return wei == wei_t::f16; }
    bool biased() const { return act == act_t::swiglu_oai; }
    data_type_t act_dt() const {
        return f16() ? data_type_t::f16 : data_type_t::bf16;
    }
    data_type_t wei_dt() const {
        switch (wei) {
            case wei_t::bf16: return data_type_t::bf16;
            case wei_t::f16: return data_type_t::f16;
            case wei_t::s8: return data_type_t::s8;
            case wei_t::s4: return data_type_t::s4;
        }
        return data_type_t::none;
    }
    data_type_t scale_dt() const {
        return scale_bf16 ? data_type_t::bf16 : data_type_t::f32;
    }
    int act_code() const {
        return act == act_t::silu ? 1 : act == act_t::gelu ? 2 : 3;
    }
};

void usage() {
    std::fprintf(stderr,
            "usage: moe_replay --shape E=<experts>,H=<hidden>,"
            "I=<intermediate>,topk=<k>,act=<silu|gelu|swiglu_oai>\n"
            "         --dtype <bf16|f16|s8|s4> [--group <s4 K group, 128>]\n"
            "         --tokens <T> --routing uniform|zipf:<s>|profiled:<file>\n"
            "         [--layers 4] [--iters 30] [--warmup 3] [--threads <t>]\n"
            "         [--check 0|1] [--name <tag>] [--seed 1]\n"
            "         [--routings <synthetic draws, 1>] [--scale-dt f32|bf16]\n"
            "         [--compare]\n");
}

[[noreturn]] void bad(const std::string &what, const std::string &msg) {
    std::fprintf(stderr, "moe_replay: %s\n", msg.c_str());
    usage();
    fail(kHarnessStatus, "bad_argument:" + what, 2);
}

bool parse_int(const std::string &s, long long lo, long long hi, int &out) {
    if (s.empty()) return false;
    char *end = nullptr;
    errno = 0;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || *end != '\0' || v < lo || v > hi) return false;
    out = static_cast<int>(v);
    return true;
}

bool parse_real(const std::string &s, double &out) {
    if (s.empty()) return false;
    char *end = nullptr;
    errno = 0;
    out = std::strtod(s.c_str(), &end);
    return errno == 0 && *end == '\0' && std::isfinite(out);
}

std::vector<std::string> split(const std::string &s, char c) {
    std::vector<std::string> out;
    size_t p = 0;
    for (;;) {
        const size_t q = s.find(c, p);
        out.push_back(s.substr(p, q == std::string::npos ? q : q - p));
        if (q == std::string::npos) return out;
        p = q + 1;
    }
}

std::string trim(const std::string &s) {
    const size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    return s.substr(b, s.find_last_not_of(" \t\r\n") - b + 1);
}

void parse_shape(const std::string &text, options_t &o) {
    bool seen[5] = {};
    for (const auto &item : split(text, ',')) {
        const size_t eq = item.find('=');
        const std::string k = trim(item.substr(0, eq));
        const std::string v
                = eq == std::string::npos ? "" : trim(item.substr(eq + 1));
        const int kMax = std::numeric_limits<int>::max();
        if (k == "E" && parse_int(v, 1, kMax, o.E)) {
            seen[0] = true;
        } else if (k == "H" && parse_int(v, 1, kMax, o.H)) {
            seen[1] = true;
        } else if (k == "I" && parse_int(v, 1, kMax, o.I)) {
            seen[2] = true;
        } else if (k == "topk" && parse_int(v, 1, kMax, o.topk)) {
            seen[3] = true;
        } else if (k == "act"
                && (v == "silu" || v == "gelu" || v == "swiglu_oai")) {
            o.act = v == "silu"   ? act_t::silu
                    : v == "gelu" ? act_t::gelu
                                  : act_t::swiglu_oai;
            o.act_name = v;
            seen[4] = true;
        } else {
            bad("--shape", "bad --shape item '" + item + "'");
        }
    }
    if (!std::all_of(
                std::begin(seen), std::end(seen), [](bool b) { return b; }))
        bad("--shape", "--shape needs E, H, I, topk and act");
    if (o.topk > o.E) bad("--shape", "topk exceeds E");
}

std::string base_name(const std::string &path) {
    std::string b = path.substr(path.find_last_of('/') + 1);
    const size_t dot = b.rfind('.');
    return dot == std::string::npos || dot == 0 ? b : b.substr(0, dot);
}

void parse_args(int argc, char **argv, options_t &o) {
    std::string shape;
    bool have_tokens = false;
    const int kMax = std::numeric_limits<int>::max();
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            usage();
            std::exit(0);
        }
        if (a.compare(0, 2, "--") != 0)
            bad("unexpected", "unexpected argument '" + a + "'");
        std::string key = a.substr(2), val;
        const size_t eq = key.find('=');
        const bool inline_val = eq != std::string::npos;
        if (inline_val) {
            val = key.substr(eq + 1);
            key = key.substr(0, eq);
        }
        if (key == "compare") {
            o.compare = !inline_val || val == "1";
            if (inline_val && val != "0" && val != "1")
                bad("--compare", "--compare takes no value, 0 or 1");
            continue;
        }
        if (!inline_val) {
            if (i + 1 >= argc) bad("--" + key, "missing value for --" + key);
            val = argv[++i];
        }
        const auto bad_value = [&] {
            bad("--" + key, "bad value '" + val + "' for --" + key);
        };
        if (key == "shape") {
            shape = val;
        } else if (key == "dtype") {
            if (val == "bf16")
                o.wei = wei_t::bf16;
            else if (val == "f16")
                o.wei = wei_t::f16;
            else if (val == "s8")
                o.wei = wei_t::s8;
            else if (val == "s4")
                o.wei = wei_t::s4;
            else
                bad_value();
            o.dtype = val;
        } else if (key == "group") {
            if (!parse_int(val, 1, kMax, o.group)) bad_value();
        } else if (key == "tokens") {
            if (!parse_int(val, 1, kMax, o.tokens)) bad_value();
            have_tokens = true;
        } else if (key == "routing") {
            o.routing = val;
        } else if (key == "layers") {
            if (!parse_int(val, 1, kMax, o.layers)) bad_value();
        } else if (key == "iters") {
            if (!parse_int(val, 1, kMax, o.iters)) bad_value();
        } else if (key == "warmup") {
            if (!parse_int(val, 0, kMax, o.warmup)) bad_value();
        } else if (key == "threads") {
            if (!parse_int(val, 1, kMax, o.threads)) bad_value();
        } else if (key == "check") {
            if (val != "0" && val != "1") bad_value();
            o.check = val == "1";
        } else if (key == "name") {
            if (val.empty()) bad_value();
            o.name = val;
        } else if (key == "seed") {
            char *end = nullptr;
            errno = 0;
            const unsigned long long s = std::strtoull(val.c_str(), &end, 10);
            if (val.empty() || val[0] == '-' || errno != 0 || *end != '\0')
                bad_value();
            o.seed = s;
        } else if (key == "routings") {
            if (!parse_int(val, 1, kMax, o.draws)) bad_value();
        } else if (key == "scale-dt") {
            if (val != "f32" && val != "bf16") bad_value();
            o.scale_bf16 = val == "bf16";
        } else {
            bad("--" + key, "unknown option --" + key);
        }
    }
    if (shape.empty()) bad("--shape", "--shape is required");
    parse_shape(shape, o);
    if (o.dtype.empty()) bad("--dtype", "--dtype is required");
    if (o.routing.empty()) bad("--routing", "--routing is required");
    if (o.routing == "uniform") {
        o.route = route_t::uniform;
    } else if (o.routing.compare(0, 5, "zipf:") == 0) {
        o.route = route_t::zipf;
        if (!parse_real(o.routing.substr(5), o.zipf_s) || o.zipf_s < 0.0)
            bad("--routing", "zipf:<s> takes a finite s >= 0");
    } else if (o.routing.compare(0, 9, "profiled:") == 0) {
        o.route = route_t::profiled;
        o.profile = o.routing.substr(9);
        if (o.profile.empty()) bad("--routing", "profiled:<file> needs a file");
    } else {
        bad("--routing",
                "--routing takes uniform, zipf:<s> or profiled:<file>");
    }
    if (o.route != route_t::profiled && !have_tokens)
        bad("--tokens", "--tokens is required for synthetic routing");
    if (o.wei == wei_t::s4
            && (o.H % 2 != 0 || o.I % 2 != 0 || o.H % o.group != 0
                    || o.I % o.group != 0)) {
        bad("--group",
                "s4 needs even H and I that --group " + std::to_string(o.group)
                        + " divides");
    }
    if (o.name.empty()) {
        std::string route_tag;
        if (o.route == route_t::profiled)
            route_tag = "prof_" + base_name(o.profile);
        else
            route_tag = (o.route == route_t::zipf ? "zipf" + o.routing.substr(5)
                                                  : std::string("uniform"))
                    + "_T" + std::to_string(o.tokens);
        o.name = o.dtype
                + (o.wei == wei_t::s4 ? "g" + std::to_string(o.group) : "")
                + "_E" + std::to_string(o.E) + "_H" + std::to_string(o.H) + "_I"
                + std::to_string(o.I) + "_k" + std::to_string(o.topk) + "_"
                + o.act_name + "_" + route_tag;
    }
    g_name = o.name;
}

// ── Routings ────────────────────────────────────────────────────────────────

/// One call's routing and source rows.
struct routing_t {
    int T = 0;
    double freq = 1.0;
    std::vector<int32_t> ids; ///< [T, topk]
    std::vector<float> weights; ///< [T, topk], each row summing to 1
    buf_t src; ///< [T, H] of the activation type
};

/// Router weights and source rows of routing `index`.
void fill_call_data(const options_t &o, routing_t &r, uint64_t index) {
    rng_t g {stream_seed(o.seed, kRouterStream, index)};
    r.weights.resize(r.ids.size());
    for (int t = 0; t < r.T; ++t) {
        float *w = r.weights.data() + static_cast<size_t>(t) * o.topk;
        float sum = 0.0f;
        for (int k = 0; k < o.topk; ++k) {
            w[k] = 0.05f + 0.95f * static_cast<float>(g.unit());
            sum += w[k];
        }
        for (int k = 0; k < o.topk; ++k)
            w[k] /= sum;
    }
    const size_t n = static_cast<size_t>(r.T) * o.H;
    r.src = buf_t(n * sizeof(uint16_t));
    fill_half(r.src.as<uint16_t>(), n,
            stream_seed(o.seed, kSourceStream, index), 1.0f, o.f16());
}

/// T tokens of topk distinct experts each: uniform over E when `popularity` is
/// empty, else drawn by popularity without replacement.
void draw_routing(const options_t &o, const std::vector<double> &popularity,
        routing_t &r, uint64_t index) {
    rng_t g {stream_seed(o.seed, kRouteStream, index)};
    r.T = o.tokens;
    r.ids.resize(static_cast<size_t>(r.T) * o.topk);
    std::vector<int32_t> perm(static_cast<size_t>(o.E));
    std::iota(perm.begin(), perm.end(), 0);
    std::vector<double> left;
    for (int t = 0; t < r.T; ++t) {
        int32_t *ids = r.ids.data() + static_cast<size_t>(t) * o.topk;
        if (popularity.empty()) {
            for (int k = 0; k < o.topk; ++k) {
                const uint32_t j = static_cast<uint32_t>(k)
                        + g.below(static_cast<uint32_t>(o.E - k));
                std::swap(perm[static_cast<size_t>(k)], perm[j]);
                ids[k] = perm[static_cast<size_t>(k)];
            }
            continue;
        }
        left = popularity;
        for (int k = 0; k < o.topk; ++k) {
            double total = 0.0;
            for (const double p : left)
                total += p;
            const double u = g.unit() * total;
            double acc = 0.0;
            int pick = -1;
            for (int e = 0; e < o.E; ++e) {
                if (left[static_cast<size_t>(e)] <= 0.0) continue;
                acc += left[static_cast<size_t>(e)];
                pick = e;
                if (u < acc) break;
            }
            ids[k] = pick;
            left[static_cast<size_t>(pick)] = 0.0;
        }
    }
}

/// The call of a profiled line's per-expert row counts M: T = sum(M) / topk,
/// active expert a mapped to a seeded permutation's a-th expert, slot i of the
/// expert-major slot list given to token i mod T (distinct experts per token
/// since every M <= T).
void profiled_routing(const options_t &o, const std::vector<int> &M,
        routing_t &r, uint64_t index) {
    const int64_t S = std::accumulate(M.begin(), M.end(), int64_t {0});
    r.T = static_cast<int>(S / o.topk);
    rng_t g {stream_seed(o.seed, kProfileStream, index)};
    std::vector<int32_t> perm(static_cast<size_t>(o.E));
    std::iota(perm.begin(), perm.end(), 0);
    for (size_t a = 0; a < M.size(); ++a) {
        const size_t j = a
                + g.below(static_cast<uint32_t>(static_cast<size_t>(o.E) - a));
        std::swap(perm[a], perm[j]);
    }
    std::vector<int32_t> slots;
    slots.reserve(static_cast<size_t>(S));
    for (size_t a = 0; a < M.size(); ++a)
        slots.insert(slots.end(), static_cast<size_t>(M[a]), perm[a]);
    r.ids.resize(static_cast<size_t>(S));
    for (int t = 0; t < r.T; ++t)
        for (int k = 0; k < o.topk; ++k)
            r.ids[static_cast<size_t>(t) * o.topk + k]
                    = slots[static_cast<size_t>(t)
                            + static_cast<size_t>(k) * r.T];
    std::vector<int> rows(static_cast<size_t>(o.E), 0);
    for (int t = 0; t < r.T; ++t) {
        const int32_t *ids = r.ids.data() + static_cast<size_t>(t) * o.topk;
        for (int k = 0; k < o.topk; ++k) {
            ++rows[static_cast<size_t>(ids[k])];
            if (std::find(ids, ids + k, ids[k]) != ids + k)
                fail(kHarnessStatus, "internal:repeated_expert_in_a_token");
        }
    }
    for (size_t a = 0; a < M.size(); ++a)
        if (rows[static_cast<size_t>(perm[a])] != M[a])
            fail(kHarnessStatus, "internal:expert_rows_differ_from_the_line");
}

/// A positive number at the start of `s` (the value of a `freq=`).
bool leading_freq(const std::string &s, double &f) {
    char *end = nullptr;
    f = std::strtod(s.c_str(), &end);
    return end != s.c_str() && std::isfinite(f) && f > 0.0;
}

/// The routings of a benchdnn grouped MoE input file: one per routing line
/// that matches the shape, weighted by its `# freq=N` (inline, or on the
/// comment line before it).
std::vector<routing_t> read_profile(const options_t &o) {
    std::ifstream in(o.profile);
    if (!in) fail(kHarnessStatus, "cannot_open_profile:" + o.profile);
    std::vector<routing_t> out;
    std::string line;
    int line_no = 0, data_lines = 0, skipped = 0;
    double pending_freq = 0.0;
    const auto skip = [&](const std::string &why) {
        if (++skipped <= 5)
            std::fprintf(stderr, "moe_replay: %s:%d: skipped (%s)\n",
                    o.profile.c_str(), line_no, why.c_str());
    };
    while (std::getline(in, line)) {
        ++line_no;
        const std::string s = trim(line);
        if (s.empty()) continue;
        if (s[0] == '#') {
            const size_t p = s.find_first_not_of("# \t");
            double f = 0.0;
            if (p != std::string::npos && s.compare(p, 5, "freq=") == 0
                    && leading_freq(s.substr(p + 5), f))
                pending_freq = f;
            continue;
        }
        const uint64_t ordinal = static_cast<uint64_t>(data_lines++);
        const size_t hash = s.find('#');
        const std::string data = s.substr(0, hash);
        double freq = pending_freq > 0.0 ? pending_freq : 1.0;
        pending_freq = 0.0;
        if (hash != std::string::npos) {
            const size_t p = s.find("freq=", hash);
            double f = 0.0;
            if (p != std::string::npos && leading_freq(s.substr(p + 5), f))
                freq = f;
        }
        std::vector<std::string> fields = split(data, ',');
        for (auto &f : fields)
            f = trim(f);
        const int kMax = std::numeric_limits<int>::max();
        const auto field = [&](size_t i, int &v) {
            v = 0;
            return i >= fields.size() || fields[i].empty()
                    || parse_int(fields[i], 0, kMax, v);
        };
        int num_ops = 0, K = 0, N = 0, line_topk = 0, gated = 0, n_down = 0,
            total = 0;
        if (fields.size() < 4 || !parse_int(fields[0], 1, kMax, num_ops)
                || !parse_int(fields[2], 1, kMax, K)
                || !parse_int(fields[3], 1, kMax, N) || !field(8, line_topk)
                || !field(9, gated) || !field(10, n_down)
                || !field(12, total)) {
            skip("unparsable line");
            continue;
        }
        std::vector<int> M;
        bool m_ok = true;
        for (const auto &m : split(fields[1], ':')) {
            int v = 0;
            m_ok = m_ok && parse_int(trim(m), 1, kMax, v);
            M.push_back(v);
        }
        if (!m_ok) {
            skip("bad M list");
            continue;
        }
        // benchdnn's M: one value for every expert, or a list padded with its
        // last value.
        if (M.size() < static_cast<size_t>(num_ops))
            M.resize(static_cast<size_t>(num_ops), M.back());
        const int64_t S = std::accumulate(M.begin(), M.end(), int64_t {0});
        const int max_m = *std::max_element(M.begin(), M.end());
        std::string why;
        if (M.size() != static_cast<size_t>(num_ops))
            why = "M list longer than num_ops";
        else if (K != o.H)
            why = "K=" + std::to_string(K) + " is not H=" + std::to_string(o.H);
        else if (static_cast<int64_t>(N) != 2 * static_cast<int64_t>(o.I))
            why = "N=" + std::to_string(N) + " is not 2I";
        else if (n_down > 0 && n_down != o.H)
            why = "N_down=" + std::to_string(n_down) + " is not H";
        else if (line_topk > 0 && line_topk != o.topk)
            why = "topk=" + std::to_string(line_topk) + " is not "
                    + std::to_string(o.topk);
        else if (gated > 0 && gated != o.act_code())
            why = "gated_act=" + std::to_string(gated)
                    + " is not act=" + o.act_name;
        else if (total > 0 && total != o.E)
            why = "total_experts=" + std::to_string(total) + " is not E";
        else if (num_ops > o.E)
            why = "num_ops exceeds E";
        else if (S % o.topk != 0)
            why = "sum(M) not a multiple of topk";
        else if (max_m > S / o.topk)
            why = "an expert has more rows than tokens";
        if (!why.empty()) {
            skip(why);
            continue;
        }
        routing_t r;
        r.freq = freq;
        profiled_routing(o, M, r, ordinal);
        fill_call_data(o, r, ordinal);
        out.push_back(std::move(r));
    }
    if (skipped > 0)
        std::fprintf(stderr, "moe_replay: %s: %zu of %d routing lines used\n",
                o.profile.c_str(), out.size(), data_lines);
    if (out.empty())
        fail(kHarnessStatus, "no_usable_routing_lines:" + o.profile);
    return out;
}

std::vector<routing_t> make_routings(const options_t &o) {
    if (o.route == route_t::profiled) return read_profile(o);
    std::vector<double> popularity;
    if (o.route == route_t::zipf) {
        // Rank a of a seeded permutation of the experts has popularity
        // 1 / (a + 1)^s, kept above zero so that every expert can be drawn.
        rng_t g {stream_seed(o.seed, kZipfStream, 0)};
        std::vector<int32_t> perm(static_cast<size_t>(o.E));
        std::iota(perm.begin(), perm.end(), 0);
        for (int i = o.E - 1; i > 0; --i)
            std::swap(perm[static_cast<size_t>(i)],
                    perm[g.below(static_cast<uint32_t>(i + 1))]);
        popularity.resize(static_cast<size_t>(o.E));
        for (int a = 0; a < o.E; ++a)
            popularity[static_cast<size_t>(perm[static_cast<size_t>(a)])]
                    = std::max(std::pow(static_cast<double>(a + 1), -o.zipf_s),
                            1e-300);
    }
    std::vector<routing_t> out(static_cast<size_t>(o.draws));
    for (int d = 0; d < o.draws; ++d) {
        draw_routing(o, popularity, out[static_cast<size_t>(d)],
                static_cast<uint64_t>(d));
        fill_call_data(
                o, out[static_cast<size_t>(d)], static_cast<uint64_t>(d));
    }
    return out;
}

// ── Layers and the call ─────────────────────────────────────────────────────

struct layer_t {
    buf_t w13, w2; ///< [E, 2I, H] and [E, H, I]
    buf_t s13, s2; ///< weight scales (s8, s4)
    buf_t b13, b2; ///< [E, 2I] and [E, H] biases (swiglu_oai)
};

layer_t make_layer(const options_t &o, int l) {
    const size_t E = static_cast<size_t>(o.E), H = static_cast<size_t>(o.H),
                 I = static_cast<size_t>(o.I);
    const size_t n13 = E * 2 * I * H, n2 = E * H * I;
    const auto seed = [&](uint64_t tensor) {
        return stream_seed(
                o.seed, kWeightStream, static_cast<uint64_t>(l) * 8 + tensor);
    };
    const float rh = 1.0f / std::sqrt(static_cast<float>(o.H));
    const float ri = 1.0f / std::sqrt(static_cast<float>(o.I));
    const size_t scale_bytes = o.scale_bf16 ? 2 : 4;
    layer_t L;
    switch (o.wei) {
        case wei_t::bf16:
        case wei_t::f16:
            L.w13 = buf_t(n13 * 2);
            L.w2 = buf_t(n2 * 2);
            fill_half(L.w13.as<uint16_t>(), n13, seed(0), 1.7f * rh, o.f16());
            fill_half(L.w2.as<uint16_t>(), n2, seed(1), 1.7f * ri, o.f16());
            break;
        case wei_t::s8:
            // q * scale has the 1.7 / sqrt(K) range of the 16-bit weights.
            L.w13 = buf_t(n13);
            L.w2 = buf_t(n2);
            fill_s8(L.w13.as<int8_t>(), n13, seed(0));
            fill_s8(L.w2.as<int8_t>(), n2, seed(1));
            L.s13 = buf_t(E * 2 * I * scale_bytes);
            L.s2 = buf_t(E * H * scale_bytes);
            fill_scales(L.s13.p, E * 2 * I, seed(2), 1.7f / 127.0f * rh,
                    o.scale_bf16);
            fill_scales(
                    L.s2.p, E * H, seed(3), 1.7f / 127.0f * ri, o.scale_bf16);
            break;
        case wei_t::s4: {
            // q * scale has the RMS of the 16-bit weights: q in [-8, 7] has an
            // RMS of 4.64.
            const size_t g = static_cast<size_t>(o.group);
            L.w13 = buf_t(n13 / 2);
            L.w2 = buf_t(n2 / 2);
            fill_bytes(L.w13.as<uint8_t>(), n13 / 2, seed(0));
            fill_bytes(L.w2.as<uint8_t>(), n2 / 2, seed(1));
            L.s13 = buf_t(E * (H / g) * 2 * I * scale_bytes);
            L.s2 = buf_t(E * (I / g) * H * scale_bytes);
            const float k = 1.7f / std::sqrt(3.0f) / 4.64f;
            fill_scales(L.s13.p, E * (H / g) * 2 * I, seed(2), k * rh,
                    o.scale_bf16);
            fill_scales(L.s2.p, E * (I / g) * H, seed(3), k * ri, o.scale_bf16);
            break;
        }
    }
    if (o.biased()) {
        L.b13 = buf_t(E * 2 * I * 2);
        L.b2 = buf_t(E * H * 2);
        fill_half(L.b13.as<uint16_t>(), E * 2 * I, seed(4), 0.25f, o.f16());
        fill_half(L.b2.as<uint16_t>(), E * H, seed(5), 0.25f, o.f16());
    }
    return L;
}

mm::group_matmul_projection_params projection(const options_t &o, int out,
        int in, const buf_t &w, const buf_t &scale, const buf_t &bias, int T) {
    mm::group_matmul_projection_params p;
    p.output_size = out;
    p.input_size = in;
    p.trans_weight = true;
    p.weight = w.p;
    p.ldb = in;
    p.bias = bias.p;
    mm::matmul_params &q = p.params;
    q.dtypes.src = o.act_dt();
    q.dtypes.wei = o.wei_dt();
    q.dtypes.dst = o.act_dt();
    q.dtypes.bias = bias.p != nullptr ? o.act_dt() : data_type_t::none;
    q.dtypes.compute = o.quantized() ? data_type_t::s8 : data_type_t::none;
    q.dynamic_quant = o.quantized();
    q.plugin_op = kPluginOp;
    if (o.quantized()) {
        q.quant_params.src_scale.buff = nullptr;
        q.quant_params.src_scale.dt = o.scale_dt();
        q.quant_params.src_scale.dims = {T, 1};
        q.quant_params.wei_scale.buff = scale.p;
        q.quant_params.wei_scale.dt = o.scale_dt();
        if (o.wei == wei_t::s4)
            q.quant_params.wei_scale.dims = {o.E, in / o.group, out};
        else
            q.quant_params.wei_scale.dims = {o.E, out};
    }
    return p;
}

status_t run_call(
        const options_t &o, const layer_t &L, const routing_t &r, void *out) {
    const auto primary = projection(o, 2 * o.I, o.H, L.w13, L.s13, L.b13, r.T);
    const auto secondary = projection(o, o.H, o.I, L.w2, L.s2, L.b2, r.T);
    mm::group_matmul_routing_params routing;
    routing.topk_ids = r.ids.data();
    routing.topk_ids_stride = o.topk;
    routing.topk_weights = r.weights.data();
    routing.topk_weights_stride = o.topk;
    routing.skip_weighted = false;
    routing.reduce_output = true;
    mm::grp_matmul_gated_act_params gated;
    gated.act = o.act == act_t::silu ? mm::grp_matmul_gated_act_t::silu_and_mul
            : o.act == act_t::gelu   ? mm::grp_matmul_gated_act_t::gelu_and_mul
                                   : mm::grp_matmul_gated_act_t::swiglu_oai_mul;
    return mm::routed_fused_moe_direct('r', false, r.src.p, o.H, r.T, o.E,
            o.topk, out, o.H, primary, routing, &secondary, &gated);
}

std::string call_failure(status_t st, const char *phase, int l, size_t r) {
    return std::string("routed_fused_moe_direct:") + status_name(st) + ":"
            + phase + ":layer" + std::to_string(l) + ":routing"
            + std::to_string(r);
}

// ── Reference ───────────────────────────────────────────────────────────────

/// v per-row quantized to int8 as the API does: scale max|v| / 127, values
/// rounded to nearest even and clamped to [-127, 127].
float quantize_row(const float *v, size_t n, int8_t *q) {
    float amax = 0.0f;
    for (size_t i = 0; i < n; ++i)
        amax = std::max(amax, std::fabs(v[i]));
    if (amax == 0.0f) {
        std::fill(q, q + n, int8_t {0});
        return 0.0f;
    }
    const float inv = 127.0f / amax;
    for (size_t i = 0; i < n; ++i)
        q[i] = static_cast<int8_t>(std::max(
                -127.0f, std::min(127.0f, std::nearbyint(v[i] * inv))));
    return amax / 127.0f;
}

float gated_ref(act_t act, float g, float u, bool gelu_tanh) {
    switch (act) {
        case act_t::silu: return g / (1.0f + std::exp(-g)) * u;
        case act_t::gelu: {
            const float x = gelu_tanh ? std::tanh(0.7978845608028654f
                                                * (g + 0.044715f * g * g * g))
                                      : std::erf(g * 0.70710678118654752f);
            return 0.5f * g * (1.0f + x) * u;
        }
        case act_t::swiglu_oai: {
            g = std::max(-7.0f, std::min(g, 7.0f));
            u = std::max(-7.0f, std::min(u, 7.0f));
            return (1.0f + u) * g / (1.0f + std::exp(-1.702f * g));
        }
    }
    return 0.0f;
}

/// Scalar FP32 reference of one call, [T, H]: W13 (+ bias), the gated
/// activation, the intermediate rounded to the activation type, W2 (+ bias)
/// and the router-weighted sum of the slots, rounded to the output type.  For
/// s8 and s4 it quantizes as the API does: each token's source and each
/// slot's intermediate per row to int8, int32 dot products dequantized by the
/// row and weight (group) scales.
std::vector<float> reference(
        const options_t &o, const layer_t &L, const routing_t &r) {
    const size_t H = static_cast<size_t>(o.H), I = static_cast<size_t>(o.I);
    const size_t K = static_cast<size_t>(o.topk), T = static_cast<size_t>(r.T);
    const bool f16 = o.f16(), quant = o.quantized(), s4 = o.wei == wei_t::s4;
    const bool gelu_tanh = mm::get_grp_matmul_gelu_is_tanh();
    const size_t G13 = s4 ? H / static_cast<size_t>(o.group) : 1;
    const size_t G2 = s4 ? I / static_cast<size_t>(o.group) : 1;
    const auto scale_at = [&](const buf_t &b, size_t i) {
        return o.scale_bf16 ? bf16_to_f32(b.as<uint16_t>()[i])
                            : b.as<float>()[i];
    };
    const auto bias_at = [&](const buf_t &b, size_t i) {
        return b.p != nullptr ? from_half(b.as<uint16_t>()[i], f16) : 0.0f;
    };

    // Each token's source, and its int8 rows for s8 and s4.
    std::vector<float> x(T * H);
    std::vector<int8_t> qx(quant ? T * H : 0);
    std::vector<float> sx(T, 0.0f);
    for (size_t i = 0; i < T * H; ++i)
        x[i] = from_half(r.src.as<uint16_t>()[i], f16);
    if (quant)
        for (size_t t = 0; t < T; ++t)
            sx[t] = quantize_row(&x[t * H], H, &qx[t * H]);

    std::vector<std::vector<size_t>> slots(static_cast<size_t>(o.E));
    for (size_t i = 0; i < T * K; ++i)
        slots[static_cast<size_t>(r.ids[i])].push_back(i);
    std::vector<float> slot_out(T * K * H, 0.0f);

#pragma omp parallel for schedule(dynamic)
    for (int e = 0; e < o.E; ++e) {
        const auto &mine = slots[static_cast<size_t>(e)];
        if (mine.empty()) continue;
        const size_t ue = static_cast<size_t>(e);
        // Expert e's weights: int8 values, or floats for 16-bit weights.
        std::vector<int8_t> q13, q2;
        std::vector<float> f13, f2;
        const auto unpack
                = [&](const buf_t &w, size_t n, std::vector<int8_t> &q,
                          std::vector<float> &f) {
            const size_t base = ue * n;
            if (o.wei == wei_t::s8) {
                q.assign(w.as<int8_t>() + base, w.as<int8_t>() + base + n);
            } else if (s4) {
                q.resize(n);
                for (size_t i = 0; i < n; ++i) {
                    const uint8_t b = w.as<uint8_t>()[(base + i) / 2];
                    const int nib = (i & 1) != 0 ? b >> 4 : b & 15;
                    q[i] = static_cast<int8_t>(nib < 8 ? nib : nib - 16);
                }
            } else {
                f.resize(n);
                for (size_t i = 0; i < n; ++i)
                    f[i] = from_half(w.as<uint16_t>()[base + i], f16);
            }
        };
        unpack(L.w13, 2 * I * H, q13, f13);
        unpack(L.w2, H * I, q2, f2);

        // Integer dot products of a K-wide int8 row and weight row `row`,
        // dequantized by the row scale and the weight's channel (s8) or
        // group (s4) scales: scale(g) gives the scale of group g.
        const auto qdot = [&](const int8_t *a, const std::vector<int8_t> &w,
                                  size_t row, size_t width, size_t groups,
                                  float row_scale, auto scale) {
            const size_t gs = width / groups;
            if (!s4) {
                int32_t acc = 0;
                for (size_t k = 0; k < width; ++k)
                    acc += static_cast<int32_t>(a[k]) * w[row * width + k];
                return static_cast<float>(acc) * row_scale * scale(0);
            }
            float v = 0.0f;
            for (size_t g = 0; g < groups; ++g) {
                int32_t acc = 0;
                for (size_t k = g * gs; k < (g + 1) * gs; ++k)
                    acc += static_cast<int32_t>(a[k]) * w[row * width + k];
                v += static_cast<float>(acc) * scale(g);
            }
            return v * row_scale;
        };
        // W13 row n against token t.
        const auto dot13 = [&](size_t n, size_t t) {
            if (!quant) {
                double acc = 0.0;
                for (size_t k = 0; k < H; ++k)
                    acc += static_cast<double>(x[t * H + k]) * f13[n * H + k];
                return static_cast<float>(acc);
            }
            return qdot(&qx[t * H], q13, n, H, G13, sx[t], [&](size_t g) {
                return scale_at(L.s13, (ue * G13 + g) * 2 * I + n);
            });
        };

        std::vector<float> inter(I);
        std::vector<int8_t> qi(I);
        for (const size_t slot : mine) {
            const size_t t = slot / K;
            for (size_t n = 0; n < I; ++n) {
                const size_t gr = o.act == act_t::swiglu_oai ? 2 * n : n;
                const size_t ur
                        = o.act == act_t::swiglu_oai ? 2 * n + 1 : I + n;
                const float g = dot13(gr, t) + bias_at(L.b13, ue * 2 * I + gr);
                const float u = dot13(ur, t) + bias_at(L.b13, ue * 2 * I + ur);
                inter[n] = from_half(
                        to_half(gated_ref(o.act, g, u, gelu_tanh), f16), f16);
            }
            const float si
                    = quant ? quantize_row(inter.data(), I, qi.data()) : 0.0f;
            for (size_t h = 0; h < H; ++h) {
                float d = 0.0f;
                if (!quant) {
                    double acc = 0.0;
                    for (size_t n = 0; n < I; ++n)
                        acc += static_cast<double>(inter[n]) * f2[h * I + n];
                    d = static_cast<float>(acc);
                } else {
                    d = qdot(qi.data(), q2, h, I, G2, si, [&](size_t g) {
                        return scale_at(L.s2, (ue * G2 + g) * H + h);
                    });
                }
                // The engine stages each slot's W2 row in the output type
                // before the weighted reduce.
                slot_out[slot * H + h] = from_half(
                        to_half(d + bias_at(L.b2, ue * H + h), f16), f16);
            }
        }
    }

    std::vector<float> ref(T * H);
    for (size_t t = 0; t < T; ++t)
        for (size_t h = 0; h < H; ++h) {
            float acc = 0.0f;
            for (size_t k = 0; k < K; ++k)
                acc += r.weights[t * K + k] * slot_out[(t * K + k) * H + h];
            ref[t * H + h] = from_half(to_half(acc, f16), f16);
        }
    return ref;
}

/// --compare: the first call against the reference, as a COMPARE line.
int run_compare(const options_t &o, const layer_t &L, const routing_t &r,
        const buf_t &out) {
    // Before the call: at weight cache mode 2 the call may pack the weights
    // into their own buffers.
    const std::vector<float> ref = reference(o, L, r);
    uint16_t *y = out.as<uint16_t>();
    const size_t n = static_cast<size_t>(r.T) * o.H;
    std::fill(y, y + n, kPoison);
    const status_t st = run_call(o, L, r, y);
    if (st != status_t::success)
        fail(static_cast<int>(st), call_failure(st, "compare", 0, 0));
    size_t unwritten = 0, nonfinite = 0;
    double max_abs = 0.0, ref_max = 0.0, sum_abs = 0.0, sum_ref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        ref_max = std::max(ref_max, static_cast<double>(std::fabs(ref[i])));
        sum_ref += std::fabs(ref[i]);
        if (y[i] == kPoison) {
            ++unwritten;
            continue;
        }
        const float v = from_half(y[i], o.f16());
        if (!std::isfinite(v)) {
            ++nonfinite;
            continue;
        }
        const double d = std::fabs(static_cast<double>(v) - ref[i]);
        max_abs = std::max(max_abs, d);
        sum_abs += d;
    }
    const double max_rel = ref_max > 0.0 ? max_abs / ref_max : max_abs;
    const double rel_mae = sum_ref > 0.0 ? sum_abs / sum_ref : sum_abs;
    const bool ok = unwritten == 0 && nonfinite == 0 && max_rel <= kTolMaxRel
            && rel_mae <= kTolRelMae;
    std::printf(
            "COMPARE name=%s tokens=%d elems=%zu unwritten=%zu nonfinite=%zu "
            "max_abs=%.3e ref_max=%.3e max_rel=%.3e rel_mae=%.3e "
            "tol_max_rel=%.0e tol_rel_mae=%.0e ok=%d\n",
            encode(o.name).c_str(), r.T, n, unwritten, nonfinite, max_abs,
            ref_max, max_rel, rel_mae, kTolMaxRel, kTolRelMae, ok ? 1 : 0);
    std::fflush(stdout);
    return ok ? 0 : 3;
}

// ── Statistics ──────────────────────────────────────────────────────────────

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 != 0 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/// The q-quantile, interpolated between the closest ranks.
double quantile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    const double pos = q * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(pos);
    const size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (pos - static_cast<double>(lo)) * (v[hi] - v[lo]);
}

} // namespace

int main(int argc, char **argv) {
    options_t o;
    parse_args(argc, argv, o);
    if (o.threads > 0) omp_set_num_threads(o.threads);
    const int threads = omp_get_max_threads();

    std::vector<routing_t> routings = make_routings(o);
    double freq_sum = 0.0, tokens = 0.0, active_sum = 0.0;
    int min_tokens = std::numeric_limits<int>::max(), max_tokens = 0;
    int min_active = o.E, max_active = 0, max_rows = 0;
    for (const auto &r : routings) {
        freq_sum += r.freq;
        tokens += r.freq * r.T;
        min_tokens = std::min(min_tokens, r.T);
        max_tokens = std::max(max_tokens, r.T);
        std::vector<int> rows(static_cast<size_t>(o.E), 0);
        for (const int32_t e : r.ids)
            ++rows[static_cast<size_t>(e)];
        const int active = static_cast<int>(rows.size())
                - static_cast<int>(std::count(rows.begin(), rows.end(), 0));
        active_sum += r.freq * active;
        min_active = std::min(min_active, active);
        max_active = std::max(max_active, active);
        max_rows = std::max(
                max_rows, *std::max_element(rows.begin(), rows.end()));
    }
    tokens /= freq_sum;
    std::fprintf(stderr,
            "moe_replay: %zu routings: tokens %d..%d (mean %.2f), active "
            "experts %d..%d (mean %.2f), max rows per expert %d, freq sum %g\n",
            routings.size(), min_tokens, max_tokens, tokens, min_active,
            max_active, active_sum / freq_sum, max_rows, freq_sum);

    const int layers = o.compare ? 1 : o.layers;
    const char *algo = std::getenv("ZENDNNL_GRP_MATMUL_ALGO");
    const char *config
            = std::getenv("ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG");
    std::printf(
            "CONFIG name=%s algo=%s config=%s threads=%d dtype=%s E=%d H=%d "
            "I=%d topk=%d act=%s routing=%s layers=%d routings=%zu "
            "tokens=%.2f\n",
            encode(o.name).c_str(), algo ? encode(algo).c_str() : "unset",
            config ? encode(config).c_str() : "unset", threads, o.dtype.c_str(),
            o.E, o.H, o.I, o.topk, o.act_name.c_str(),
            encode(o.routing).c_str(), layers, routings.size(), tokens);
    std::fflush(stdout);

    std::vector<layer_t> weights;
    for (int l = 0; l < layers; ++l)
        weights.push_back(make_layer(o, l));
    const buf_t out(static_cast<size_t>(max_tokens) * o.H * sizeof(uint16_t));
    std::memset(out.p, 0, out.bytes);

    if (o.compare) return run_compare(o, weights[0], routings[0], out);

    const size_t R = routings.size();
    for (int w = 0; w < o.warmup; ++w)
        for (size_t r = 0; r < R; ++r)
            for (int l = 0; l < layers; ++l) {
                const status_t st = run_call(
                        o, weights[static_cast<size_t>(l)], routings[r], out.p);
                if (st != status_t::success)
                    fail(static_cast<int>(st),
                            call_failure(st, "warmup", l, r));
            }

    std::vector<double> pass_us;
    uint64_t hash = kFnvOffset;
    for (int it = 0; it < o.iters; ++it) {
        double sum = 0.0, weight = 0.0;
        for (size_t r = 0; r < R; ++r)
            for (int l = 0; l < layers; ++l) {
                const auto t0 = std::chrono::steady_clock::now();
                const status_t st = run_call(
                        o, weights[static_cast<size_t>(l)], routings[r], out.p);
                const auto t1 = std::chrono::steady_clock::now();
                if (st != status_t::success)
                    fail(static_cast<int>(st), call_failure(st, "timed", l, r));
                sum += routings[r].freq
                        * std::chrono::duration<double, std::micro>(t1 - t0)
                                  .count();
                weight += routings[r].freq;
                if (it == 0 && o.check) {
                    const auto *b = out.as<const uint8_t>();
                    const size_t bytes = static_cast<size_t>(routings[r].T)
                            * o.H * sizeof(uint16_t);
                    for (size_t i = 0; i < bytes; ++i)
                        hash = (hash ^ b[i]) * kFnvPrime;
                }
            }
        pass_us.push_back(sum / weight);
    }

    const double med = median(pass_us);
    std::vector<double> dev(pass_us.size());
    for (size_t i = 0; i < pass_us.size(); ++i)
        dev[i] = std::fabs(pass_us[i] - med);
    std::printf(
            "RESULT name=%s passes=%d median_us=%.2f mean_us=%.2f min_us=%.2f "
            "p90_us=%.2f mad_us=%.2f\n",
            encode(o.name).c_str(), o.iters, med,
            std::accumulate(pass_us.begin(), pass_us.end(), 0.0)
                    / static_cast<double>(pass_us.size()),
            *std::min_element(pass_us.begin(), pass_us.end()),
            quantile(pass_us, 0.9), median(dev));
    if (o.check)
        std::printf("CHECK name=%s hash=%016llx\n", encode(o.name).c_str(),
                static_cast<unsigned long long>(hash));
    std::fflush(stdout);
    return 0;
}
