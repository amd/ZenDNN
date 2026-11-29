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

#include "conv_benchdnn.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <vector>

#include "common/bfloat16.hpp"
#include "common/zendnnl_compat.hpp"
#include "lowoha_operators/conv/lowoha_conv.hpp"

namespace zendnnl {
namespace benchdnn {
namespace conv {

namespace {

using zendnnl::common::bfloat16_t;
using zendnnl::common::post_op_type_t;
using zendnnl::lowoha::conv::conv_algo_t;
using zendnnl::lowoha::conv::conv_params;
using zendnnl::lowoha::conv::conv_postop;
using zendnnl::lowoha::conv::conv_weight_layout_t;

struct ConvConfig {
    std::string name;
    int64_t n = 1, ic = 0, ih = 0, iw = 0, oc = 0, kh = 1, kw = 1;
    int64_t sh = 1, sw = 1, ph = 0, pw = 0;
    std::string dt = "u8s8u8", post = "relu", algo, layout = "oihw";
    int threads = 0, iters = 100, warmup = 20;

    int64_t oh() const { return (ih + 2 * ph - kh) / sh + 1; }
    int64_t ow() const { return (iw + 2 * pw - kw) / sw + 1; }
    double gflop() const {
        return 2.0 * n * oh() * ow() * oc * ic * kh * kw * 1e-9;
    }
};

struct ConvResult {
    double avg_ms = 0.0, min_ms = 0.0;
    bool ok = false;
};

/// The data types of a dt string: input, filter, output.
bool parse_dt(const std::string &s, data_type_t &src, data_type_t &wei,
        data_type_t &dst) {
    struct entry {
        const char *name;
        data_type_t src, dst;
    };
    static const entry table[] = {
            {"u8s8u8", data_type_t::u8, data_type_t::u8},
            {"u8s8s8", data_type_t::u8, data_type_t::s8},
            {"u8s8f32", data_type_t::u8, data_type_t::f32},
            {"u8s8bf16", data_type_t::u8, data_type_t::bf16},
            {"s8s8s8", data_type_t::s8, data_type_t::s8},
            {"s8s8u8", data_type_t::s8, data_type_t::u8},
            {"bf16", data_type_t::bf16, data_type_t::bf16},
            {"bf16f32", data_type_t::bf16, data_type_t::f32},
            {"f32", data_type_t::f32, data_type_t::f32},
    };
    for (const entry &e : table) {
        if (s == e.name) {
            src = e.src;
            dst = e.dst;
            wei = (src == data_type_t::u8 || src == data_type_t::s8)
                    ? data_type_t::s8
                    : src;
            return true;
        }
    }
    return false;
}

size_t elem_size(data_type_t dt) {
    switch (dt) {
        case data_type_t::f32: return 4;
        case data_type_t::bf16: return 2;
        default: return 1;
    }
}

/// A 64-byte aligned buffer of `bytes`.
struct buffer {
    std::unique_ptr<uint8_t, void (*)(void *)> p {
            nullptr, &zendnnl_aligned_free};
    size_t bytes = 0;
    size_t offset = 0;
    /// offset_env names an environment variable of a byte offset (a multiple
    /// of 64) at which the data starts after a page-aligned base: placement
    /// experiments.
    explicit buffer(size_t n, const char *offset_env = nullptr) : bytes(n) {
        if (offset_env && std::getenv(offset_env))
            offset = std::strtoul(std::getenv(offset_env), nullptr, 10) / 64
                    * 64;
        p.reset(static_cast<uint8_t *>(zendnnl_aligned_alloc(4096,
                (std::max<size_t>(64, n) + offset + 4095) / 4096 * 4096)));
    }
    uint8_t *data() const { return p.get() + offset; }
};

void fill(buffer &b, data_type_t dt, std::mt19937 &rng) {
    const size_t n = b.bytes / elem_size(dt);
    std::uniform_int_distribution<int> u8(0, 255), s8(-127, 127);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    for (size_t i = 0; i < n; ++i) {
        switch (dt) {
            case data_type_t::u8:
                b.data()[i] = static_cast<uint8_t>(u8(rng));
                break;
            case data_type_t::s8:
                b.data()[i]
                        = static_cast<uint8_t>(static_cast<int8_t>(s8(rng)));
                break;
            case data_type_t::bf16: {
                const bfloat16_t v(uf(rng));
                std::memcpy(b.data() + 2 * i, &v, 2);
                break;
            }
            default: {
                const float v = uf(rng);
                std::memcpy(b.data() + 4 * i, &v, 4);
                break;
            }
        }
    }
}

conv_algo_t parse_algo(const std::string &s) {
    if (s == "native" || s == "native_direct")
        return conv_algo_t::native_direct;
    if (s == "onednn") return conv_algo_t::onednn;
    if (s == "reference") return conv_algo_t::reference;
    return conv_algo_t::none;
}

conv_weight_layout_t parse_layout(const std::string &s) {
    if (s == "ohwi") return conv_weight_layout_t::ohwi;
    if (s == "hwio") return conv_weight_layout_t::hwio;
    return conv_weight_layout_t::oihw;
}

std::string trim(const std::string &s) {
    const size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    const size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

void parse_file(std::ifstream &in, std::vector<ConvConfig> &configs,
        const global_options &options) {
    std::string line;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> f;
        for (const std::string &x : split(line, ','))
            f.push_back(trim(x));
        if (f.size() < 12) {
            commonlog_error(
                    "conv: expected at least 12 fields (name, n, ic, "
                    "ih, iw, oc, kh, kw, sh, sw, ph, pw): ",
                    line);
            continue;
        }
        ConvConfig c;
        try {
            size_t i = 0;
            c.name = f[i++];
            c.n = std::stoll(f[i++]);
            c.ic = std::stoll(f[i++]);
            c.ih = std::stoll(f[i++]);
            c.iw = std::stoll(f[i++]);
            c.oc = std::stoll(f[i++]);
            c.kh = std::stoll(f[i++]);
            c.kw = std::stoll(f[i++]);
            c.sh = std::stoll(f[i++]);
            c.sw = std::stoll(f[i++]);
            c.ph = std::stoll(f[i++]);
            c.pw = std::stoll(f[i++]);
            const auto has
                    = [&](size_t k) { return k < f.size() && !f[k].empty(); };
            if (has(i)) c.dt = f[i];
            ++i;
            if (has(i)) c.post = f[i];
            ++i;
            if (has(i)) c.algo = f[i];
            ++i;
            if (has(i)) c.layout = f[i];
            ++i;
            c.threads = has(i) ? std::stoi(f[i]) : options.num_threads;
            ++i;
            c.iters = has(i) ? std::stoi(f[i]) : options.iters;
            ++i;
            c.warmup = has(i)                   ? std::stoi(f[i])
                    : options.warmup_iters >= 0 ? options.warmup_iters
                                                : c.iters / 5;
        } catch (const std::exception &e) {
            commonlog_error("conv: bad line '", line, "': ", e.what());
            continue;
        }
        configs.push_back(c);
    }
}

ConvResult run_one(
        const ConvConfig &c, const global_options &options, size_t cache_size) {
    ConvResult r;
    data_type_t src_dt, wei_dt, dst_dt;
    if (!parse_dt(c.dt, src_dt, wei_dt, dst_dt)) {
        commonlog_error("conv: unknown dt '", c.dt, "'");
        return r;
    }
    const bool int8 = src_dt == data_type_t::u8 || src_dt == data_type_t::s8;
    const bool quantized_dst
            = dst_dt == data_type_t::u8 || dst_dt == data_type_t::s8;
    const int64_t OH = c.oh(), OW = c.ow();
    std::mt19937 rng(7);
    buffer input(c.n * c.ih * c.iw * c.ic * elem_size(src_dt),
            "CONV_BENCH_OFFSET_IN");
    buffer filter(c.oc * c.ic * c.kh * c.kw * elem_size(wei_dt),
            "CONV_BENCH_OFFSET_WEI");
    buffer bias(c.oc * 4);
    buffer output(
            c.n * OH * OW * c.oc * elem_size(dst_dt), "CONV_BENCH_OFFSET_OUT");
    const bool residual = c.post != "none" && c.post != "relu";
    buffer res(residual ? output.bytes : 64);
    fill(input, src_dt, rng);
    fill(filter, wei_dt, rng);
    fill(bias, data_type_t::f32, rng);
    if (residual) fill(res, dst_dt, rng);

    conv_params p;
    p.stride_h = static_cast<uint32_t>(c.sh);
    p.stride_w = static_cast<uint32_t>(c.sw);
    p.pad_top = p.pad_bottom = static_cast<uint32_t>(c.ph);
    p.pad_left = p.pad_right = static_cast<uint32_t>(c.pw);
    p.dims.batch = c.n;
    p.dims.in_height = c.ih;
    p.dims.in_width = c.iw;
    p.dims.in_channels = c.ic;
    p.dims.filter_height = c.kh;
    p.dims.filter_width = c.kw;
    p.dims.out_channels = c.oc;
    p.dims.out_height = OH;
    p.dims.out_width = OW;
    p.algo = parse_algo(c.algo);
    p.dtypes.input = src_dt;
    p.dtypes.filter = wei_dt;
    p.dtypes.output = dst_dt;
    p.dtypes.bias = data_type_t::f32;
    p.weight_layout = parse_layout(c.layout);
    p.num_threads = c.threads;
    std::vector<float> src_scale = {0.0125f}, dst_scale = {0.05f};
    std::vector<float> wei_scale(c.oc);
    std::uniform_real_distribution<float> ws(0.002f, 0.01f);
    for (float &s : wei_scale)
        s = ws(rng);
    std::vector<int32_t> src_zp = {src_dt == data_type_t::u8 ? 117 : 0};
    std::vector<int32_t> dst_zp = {dst_dt == data_type_t::u8 ? 3 : 0};
    if (int8) {
        p.quant.src_scale = {src_scale.data(), data_type_t::f32, {1}};
        p.quant.wei_scale = {wei_scale.data(), data_type_t::f32, {c.oc}};
        p.quant.src_zp = {src_zp.data(), data_type_t::s32, {1}};
        if (quantized_dst) {
            p.quant.dst_scale = {dst_scale.data(), data_type_t::f32, {1}};
            p.quant.dst_zp = {dst_zp.data(), data_type_t::s32, {1}};
        }
    }
    const float res_scale = quantized_dst ? 0.03f : 1.0f;
    const int32_t res_zp = dst_dt == data_type_t::u8 ? 9 : 0;
    if (c.post == "add" || c.post == "add_relu") {
        conv_postop po;
        po.po_type = post_op_type_t::binary_add;
        po.buff = res.data();
        po.dtype = dst_dt;
        po.scale = res_scale;
        po.zero_point = res_zp;
        p.postop_.push_back(po);
    } else if (c.post == "sum" || c.post == "sum_relu") {
        conv_postop po;
        po.po_type = post_op_type_t::sum;
        po.scale = res_scale;
        po.zero_point = res_zp;
        p.postop_.push_back(po);
    } else if (c.post != "none" && c.post != "relu") {
        commonlog_error("conv: unknown post '", c.post, "'");
        return r;
    }
    if (c.post == "relu" || c.post == "add_relu" || c.post == "sum_relu") {
        conv_postop po;
        po.po_type = post_op_type_t::relu;
        p.postop_.push_back(po);
    }
    const auto call = [&]() {
        conv_params q = p;
        return zendnnl::lowoha::conv::conv_direct(input.data(), filter.data(),
                bias.data(), output.data(), true, q);
    };
    // CONV_BENCH_PLAN_ONLY=1: the native plan of each line, untimed.
    if (const char *plan_only = std::getenv("CONV_BENCH_PLAN_ONLY");
            plan_only && std::string(plan_only) == "1") {
        conv_params q = p;
        if (q.algo == conv_algo_t::none)
            q.algo = zendnnl::lowoha::conv::conv_configured_algo();
        std::cout << c.name << ": "
                  << zendnnl::lowoha::conv::conv_native_plan_line(q)
                  << std::endl;
        r.ok = true;
        return r;
    }
    // A sum reads the output as the call finds it: the residual, the first
    // time; each later call adds to the one before, as an in-place residual
    // layer run again would.
    if (c.post == "sum" || c.post == "sum_relu")
        std::memcpy(output.data(), res.data(), output.bytes);
    for (int i = 0; i < c.warmup; ++i) {
        if (call() != status_t::success) {
            testlog_error("conv: conv_direct failed in warm-up: ", c.name);
            return r;
        }
    }
    double total = 0.0, best = 1e30;
    for (int i = 0; i < c.iters; ++i) {
        if (options.cache_mode == CacheMode::COLD) flush_cache(cache_size);
        const auto t0 = std::chrono::high_resolution_clock::now();
        const status_t s = call();
        const auto t1 = std::chrono::high_resolution_clock::now();
        if (s != status_t::success) {
            testlog_error("conv: conv_direct failed: ", c.name);
            return r;
        }
        const double ms
                = std::chrono::duration<double, std::milli>(t1 - t0).count();
        total += ms;
        best = std::min(best, ms);
    }
    r.avg_ms = c.iters > 0 ? total / c.iters : 0.0;
    r.min_ms = c.iters > 0 ? best : 0.0;
    r.ok = true;
    return r;
}

std::vector<std::string> headers() {
    return {"name", "n", "ic", "ih", "iw", "oc", "oh", "ow", "kh", "kw", "sh",
            "sw", "ph", "pw", "dt", "post", "algo", "layout", "threads",
            "iters", "avg_ms", "min_ms", "gflops"};
}

std::vector<std::string> row(const ConvConfig &c, const ConvResult &r) {
    std::ostringstream a, m, g;
    a << std::fixed << std::setprecision(4) << r.avg_ms;
    m << std::fixed << std::setprecision(4) << r.min_ms;
    g << std::fixed << std::setprecision(1)
      << (r.avg_ms > 0 ? c.gflop() / (r.avg_ms * 1e-3) : 0.0);
    return {c.name, std::to_string(c.n), std::to_string(c.ic),
            std::to_string(c.ih), std::to_string(c.iw), std::to_string(c.oc),
            std::to_string(c.oh()), std::to_string(c.ow()),
            std::to_string(c.kh), std::to_string(c.kw), std::to_string(c.sh),
            std::to_string(c.sw), std::to_string(c.ph), std::to_string(c.pw),
            c.dt, c.post, c.algo.empty() ? "env" : c.algo, c.layout,
            std::to_string(c.threads), std::to_string(c.iters),
            r.ok ? a.str() : "fail", r.ok ? m.str() : "fail",
            r.ok ? g.str() : "fail"};
}

} // namespace

int bench(const std::string &in_filename, const std::string &out_filename,
        const InputMode inputMode, const global_options &options,
        const bool isLOWOHA, size_t cache_size) {
    if (!isLOWOHA) {
        testlog_error(
                "--op=conv runs LOWOHA conv_direct only (--lowoha=true).");
        return NOT_OK;
    }
    if (inputMode == InputMode::COMMAND_LINE) {
        testlog_error("--op=conv requires --input_file=<...>.");
        return NOT_OK;
    }
    std::ifstream in(in_filename);
    if (!in.is_open()) {
        testlog_error("Error: Cannot open file ", in_filename);
        return NOT_OK;
    }
    std::vector<ConvConfig> configs;
    parse_file(in, configs, options);
    if (configs.empty()) {
        testlog_error("No valid conv configurations to benchmark.");
        return NOT_OK;
    }
    std::vector<std::pair<ConvConfig, ConvResult>> results;
    for (const ConvConfig &c : configs) {
        results.emplace_back(c, run_one(c, options, cache_size));
    }
    const auto h = headers();
    std::vector<size_t> w(h.size());
    for (size_t i = 0; i < h.size(); ++i)
        w[i] = h[i].size() + 2;
    std::vector<std::vector<std::string>> rows;
    for (const auto &x : results) {
        rows.push_back(row(x.first, x.second));
        for (size_t i = 0; i < w.size(); ++i)
            w[i] = std::max(w[i], rows.back()[i].size() + 2);
    }
    std::cout << std::left;
    for (size_t i = 0; i < h.size(); ++i)
        std::cout << std::setw(w[i]) << h[i];
    std::cout << "\n";
    for (const auto &rw : rows) {
        for (size_t i = 0; i < rw.size(); ++i)
            std::cout << std::setw(w[i]) << rw[i];
        std::cout << "\n";
    }
    std::ofstream out(out_filename);
    if (!out.is_open()) {
        testlog_error("Error: Cannot write to output file ", out_filename);
        return NOT_OK;
    }
    for (size_t i = 0; i < h.size(); ++i)
        out << h[i] << (i + 1 < h.size() ? ", " : "\n");
    for (const auto &rw : rows)
        for (size_t i = 0; i < rw.size(); ++i)
            out << rw[i] << (i + 1 < rw.size() ? ", " : "\n");
    std::cout << "Timing results written to " << out_filename << std::endl;
    bool all_ok = true;
    for (const auto &x : results)
        all_ok = all_ok && x.second.ok;
    return all_ok ? OK : NOT_OK;
}

} // namespace conv
} // namespace benchdnn
} // namespace zendnnl
