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
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <vector>
#include <string_view>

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
    int64_t sh = 1, sw = 1;
    /// The padding of each side: the ph field "P" or "T:B", pw "P" or "L:R".
    int64_t pt = 0, pb = 0, pl = 0, pr = 0;
    /// dil=D or dil=DH:DW; 1 is a dense filter.
    int64_t dh = 1, dw = 1;
    /// groups=G: G groups of IC / G input and OC / G output channels;
    /// depthwise=1: one group per input channel, of OC / IC outputs.
    int64_t groups = 1;
    bool depthwise = false;
    /// wcache=0|1|2: the calls' weight_cache_type; -1 keeps conv_params'.
    int wcache = -1;
    /// inplace=1: the filter in a buffer that holds its packed layout, which
    /// the calls state (wei_buffer_capacity_bytes), so that weight cache
    /// mode 2 rewrites it in place.
    bool inplace = false;
    std::string dt = "u8s8u8", post = "relu", algo, layout = "oihw";
    int threads = 0, iters = 100, warmup = 20;

    int64_t filter_groups() const { return depthwise ? ic : groups; }
    int64_t oh() const { return (ih + pt + pb - (kh - 1) * dh - 1) / sh + 1; }
    int64_t ow() const { return (iw + pl + pr - (kw - 1) * dw - 1) / sw + 1; }
    double gflop() const {
        return 2.0 * n * oh() * ow() * oc * (ic / filter_groups()) * kh * kw
                * 1e-9;
    }
};

/// The text of a plan line before why native declined the call.
constexpr std::string_view kDeclined = "declined: ";

struct ConvResult {
    double avg_ms = 0.0, min_ms = 0.0;
    bool ok = false;
    /// Why the native convolution declined a call asked of it ("" when it
    /// takes it): the call ran on the fallback, whose time this is.
    std::string declined;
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

/// The activation a line's post ends in (type none for none); false for an
/// unknown post.
bool post_activation(const std::string &post, conv_postop &po) {
    po = conv_postop {};
    if (post == "none" || post == "add" || post == "sum") return true;
    if (post == "relu" || post == "add_relu" || post == "sum_relu") {
        po.po_type = post_op_type_t::relu;
    } else if (post == "relu6") {
        po.po_type = post_op_type_t::clip;
        po.beta = 6.0f;
    } else if (post == "silu") {
        po.po_type = post_op_type_t::swish;
    } else if (post == "gelu_erf") {
        po.po_type = post_op_type_t::gelu_erf;
    } else if (post == "gelu_tanh") {
        po.po_type = post_op_type_t::gelu_tanh;
    } else if (post == "sigmoid") {
        po.po_type = post_op_type_t::sigmoid;
    } else if (post == "hardswish") {
        po.po_type = post_op_type_t::hardswish;
    } else if (post == "hardsigmoid") {
        po.po_type = post_op_type_t::hardsigmoid;
    } else {
        return false;
    }
    return true;
}

std::string trim(const std::string &s) {
    const size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    const size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

/// The integer s, all of it.
int64_t to_int(const std::string &s) {
    size_t used = 0;
    int64_t v = 0;
    try {
        v = std::stoll(s, &used);
    } catch (const std::exception &) { used = std::string::npos; }
    if (used != s.size())
        throw std::invalid_argument("'" + s + "' is not an integer");
    return v;
}

/// a and b of "A:B", or both of "A".
void parse_pair(const std::string &s, int64_t &a, int64_t &b) {
    const size_t colon = s.find(':');
    a = to_int(trim(s.substr(0, colon)));
    b = colon == std::string::npos ? a : to_int(trim(s.substr(colon + 1)));
}

/// The count s of a threads, iters or warmup_iters field: an integer of lo to
/// INT32_MAX.
int count_of(const std::string &s, int64_t lo, const char *what) {
    const int64_t v = to_int(s);
    if (v < lo || v > std::numeric_limits<int32_t>::max())
        throw std::invalid_argument(std::string(what) + " " + s
                + " is out of range (" + std::to_string(lo) + " to "
                + std::to_string(std::numeric_limits<int32_t>::max()) + ")");
    return static_cast<int>(v);
}

/// The comma-separated fields of line, each without its leading and
/// trailing blanks (a blank inside a field stays, and refuses the field).
std::vector<std::string> fields_of(const std::string &line) {
    std::vector<std::string> f;
    size_t start = 0;
    for (size_t comma; (comma = line.find(',', start)) != std::string::npos;
            start = comma + 1)
        f.push_back(trim(line.substr(start, comma - start)));
    f.push_back(trim(line.substr(start)));
    return f;
}

/// "A", or "A:B" when the two differ.
std::string pair_text(int64_t a, int64_t b) {
    return a == b ? std::to_string(a)
                  : std::to_string(a) + ":" + std::to_string(b);
}

/// a * b into out; false when it overflows (a, b at least 0).
bool mul_ok(int64_t a, int64_t b, int64_t &out) {
    if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) return false;
    out = a * b;
    return true;
}

/// Why c is no convolution this driver runs; empty when it is one.
std::string config_error(const ConvConfig &c) {
    if (c.name.empty() || c.name.find_first_of(" \t\r\n") != std::string::npos)
        return "the name is empty or holds a blank";
    if (c.n < 1 || c.ic < 1 || c.ih < 1 || c.iw < 1 || c.oc < 1 || c.kh < 1
            || c.kw < 1 || c.sh < 1 || c.sw < 1)
        return "sizes and strides must be at least 1";
    if (c.pt < 0 || c.pb < 0 || c.pl < 0 || c.pr < 0)
        return "pads must not be negative";
    if (c.dh < 1 || c.dw < 1) return "dil must be at least 1";
    if (c.groups < 1) return "groups must be at least 1";
    // The library's dims and strides are 32-bit.
    for (const int64_t v : {c.n, c.ic, c.ih, c.iw, c.oc, c.kh, c.kw, c.sh, c.sw,
                 c.pt, c.pb, c.pl, c.pr, c.dh, c.dw, c.groups})
        if (v > std::numeric_limits<int32_t>::max())
            return "a size, stride, pad, dil or groups is past INT32_MAX";
    if (!c.algo.empty() && c.algo != "native" && c.algo != "native_direct"
            && c.algo != "onednn" && c.algo != "reference")
        return "unknown algo '" + c.algo + "' (native, onednn, reference)";
    if (c.layout != "oihw" && c.layout != "ohwi" && c.layout != "hwio")
        return "unknown layout '" + c.layout + "' (oihw, ohwi, hwio)";
    if (c.depthwise && c.groups != 1)
        return "depthwise sets the groups (one per input channel)";
    if (c.depthwise && c.oc % c.ic != 0)
        return "a depthwise oc must be a multiple of ic";
    if (c.ic % c.groups != 0 || c.oc % c.groups != 0)
        return "groups must divide ic and oc";
    // Before the output's size, whose division truncates toward zero.
    if (c.ih + c.pt + c.pb < (c.kh - 1) * c.dh + 1
            || c.iw + c.pl + c.pr < (c.kw - 1) * c.dw + 1)
        return "the filter is larger than the padded input";
    if (c.oh() < 1 || c.ow() < 1) return "the output has no pixels";
    // Elements of the input, filter and output, 4 bytes each at most: their
    // bytes must not wrap.
    int64_t in_px = 0, in = 0, out_hw = 0, out_px = 0, out = 0, k = 0, w = 0;
    const bool fits = mul_ok(c.n, c.ih * c.iw, in_px)
            && mul_ok(in_px, c.ic * 4, in) && mul_ok(c.oh(), c.ow(), out_hw)
            && mul_ok(c.n, out_hw, out_px) && mul_ok(out_px, c.oc * 4, out)
            && mul_ok(c.kh * c.kw, c.ic / c.filter_groups(), k)
            && mul_ok(k, c.oc * 4, w);
    if (!fits) return "the tensors' bytes do not fit 64 bits";
    return "";
}

void parse_file(std::ifstream &in, std::vector<ConvConfig> &configs,
        const global_options &options) {
    std::string line;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#') continue;
        const std::vector<std::string> f = fields_of(line);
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
            c.n = to_int(f[i++]);
            c.ic = to_int(f[i++]);
            c.ih = to_int(f[i++]);
            c.iw = to_int(f[i++]);
            c.oc = to_int(f[i++]);
            c.kh = to_int(f[i++]);
            c.kw = to_int(f[i++]);
            c.sh = to_int(f[i++]);
            c.sw = to_int(f[i++]);
            parse_pair(f[i++], c.pt, c.pb);
            parse_pair(f[i++], c.pl, c.pr);
            // The fields after the twelfth: key=value ones in any order, the
            // others in the order dt, post, algo, layout, threads, iters,
            // warmup.
            std::vector<std::string> o, keys;
            for (; i < f.size(); ++i) {
                const size_t eq = f[i].find('=');
                if (eq == std::string::npos) {
                    o.push_back(f[i]);
                    continue;
                }
                const std::string key = trim(f[i].substr(0, eq));
                const std::string value = trim(f[i].substr(eq + 1));
                if (std::find(keys.begin(), keys.end(), key) != keys.end())
                    throw std::invalid_argument(key + " is given twice");
                keys.push_back(key);
                if (key == "dil")
                    parse_pair(value, c.dh, c.dw);
                else if (key == "groups")
                    c.groups = to_int(value);
                else if (key == "depthwise" && (value == "0" || value == "1"))
                    c.depthwise = value == "1";
                else if (key == "wcache"
                        && (value == "0" || value == "1" || value == "2"))
                    c.wcache = static_cast<int>(to_int(value));
                else if (key == "inplace" && (value == "0" || value == "1"))
                    c.inplace = value == "1";
                else
                    throw std::invalid_argument("unknown field '" + f[i]
                            + "' (dil=D[:D], groups=G, depthwise=0|1, "
                              "wcache=0|1|2, inplace=0|1)");
            }
            if (o.size() > 7)
                throw std::invalid_argument(
                        "more than 7 fields after pw (dt, post, algo, layout, "
                        "threads, iters, warmup_iters)");
            const auto has
                    = [&](size_t k) { return k < o.size() && !o[k].empty(); };
            if (has(0)) c.dt = o[0];
            if (has(1)) c.post = o[1];
            if (has(2)) c.algo = o[2];
            // A grouped or depthwise filter is hwio unless the line says.
            if (has(3))
                c.layout = o[3];
            else if (c.groups > 1 || c.depthwise)
                c.layout = "hwio";
            c.threads = has(4) ? count_of(o[4], 0, "threads")
                               : options.num_threads;
            c.iters = has(5) ? count_of(o[5], 1, "iters") : options.iters;
            c.warmup = has(6) ? count_of(o[6], 0, "warmup_iters")
                    : options.warmup_iters >= 0 ? options.warmup_iters
                                                : c.iters / 5;
        } catch (const std::exception &e) {
            commonlog_error("conv: bad line '", line, "': ", e.what());
            continue;
        }
        if (const std::string why = config_error(c); !why.empty()) {
            commonlog_error("conv: bad line '", line, "': ", why);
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
    buffer filter(
            c.oc * (c.ic / c.filter_groups()) * c.kh * c.kw * elem_size(wei_dt),
            "CONV_BENCH_OFFSET_WEI");
    buffer bias(c.oc * 4);
    buffer output(
            c.n * OH * OW * c.oc * elem_size(dst_dt), "CONV_BENCH_OFFSET_OUT");
    const bool residual = c.post == "add" || c.post == "add_relu"
            || c.post == "sum" || c.post == "sum_relu";
    buffer res(residual ? output.bytes : 64);
    if (!input.p || !filter.p || !bias.p || !output.p || !res.p) {
        testlog_error("conv: cannot allocate the buffers of ", c.name);
        return r;
    }
    fill(input, src_dt, rng);
    fill(filter, wei_dt, rng);
    fill(bias, data_type_t::f32, rng);
    if (residual) fill(res, dst_dt, rng);

    conv_params p;
    p.stride_h = static_cast<uint32_t>(c.sh);
    p.stride_w = static_cast<uint32_t>(c.sw);
    p.pad_top = static_cast<uint32_t>(c.pt);
    p.pad_bottom = static_cast<uint32_t>(c.pb);
    p.pad_left = static_cast<uint32_t>(c.pl);
    p.pad_right = static_cast<uint32_t>(c.pr);
    p.dilation_h = static_cast<uint32_t>(c.dh);
    p.dilation_w = static_cast<uint32_t>(c.dw);
    p.depthwise.groups = static_cast<uint32_t>(c.filter_groups());
    p.depthwise.is_depthwise = c.depthwise;
    p.depthwise.depth_multiplier
            = static_cast<uint32_t>(c.depthwise ? c.oc / c.ic : 1);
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
    }
    conv_postop act;
    if (!post_activation(c.post, act)) {
        commonlog_error("conv: unknown post '", c.post, "'");
        return r;
    }
    if (act.po_type != post_op_type_t::none) p.postop_.push_back(act);
    if (c.wcache >= 0) p.weight_cache_type = c.wcache;
    // inplace: the filter copied into a buffer that holds its packed layout,
    // at the filter's offset.
    const size_t wide_bytes = c.inplace
            ? std::max(filter.bytes,
                      zendnnl::lowoha::conv::conv_native_packed_bytes(p))
            : 0;
    buffer wide(wide_bytes, "CONV_BENCH_OFFSET_WEI");
    const void *wei = filter.data();
    if (c.inplace) {
        if (!wide.p) {
            testlog_error(
                    "conv: cannot allocate the filter buffer of ", c.name);
            return r;
        }
        std::memcpy(wide.data(), filter.data(), filter.bytes);
        p.wei_buffer_capacity_bytes = wide_bytes;
        wei = wide.data();
    }
    const auto call = [&]() {
        conv_params q = p;
        return zendnnl::lowoha::conv::conv_direct(
                input.data(), wei, bias.data(), output.data(), true, q);
    };
    // A call asked of the native convolution that it declines runs on
    // another algorithm: its plan line says why (an empty one: no native
    // kernels of these types).
    conv_params planned = p;
    if (planned.algo == conv_algo_t::none)
        planned.algo = zendnnl::lowoha::conv::conv_default_algo();
    const bool native = planned.algo == conv_algo_t::native_direct;
    const char *plan_env = std::getenv("CONV_BENCH_PLAN_ONLY");
    const bool plan_only = plan_env != nullptr && std::string(plan_env) == "1";
    // The native plan of a native line, and in plan-only mode of every line
    // whatever it runs. Planning keeps it in the plan cache, so the line's
    // first call does not log it: a timed native line logs it here.
    std::string plan;
    if (native || plan_only)
        plan = zendnnl::lowoha::conv::conv_native_plan_line(planned);
    if (native) {
        const size_t at = plan.find(kDeclined);
        if (plan.empty())
            r.declined = "no native kernels of these types";
        else if (at != std::string::npos)
            r.declined = plan.substr(at + kDeclined.size());
    }
    // CONV_BENCH_PLAN_ONLY=1: the native plan of each line, untimed.
    if (plan_only) {
        std::cout
                << c.name << ": "
                << (plan.empty() ? "[CONV.NATIVE] declined: no native kernels "
                                   "of these types"
                                 : plan)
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
    if (!r.declined.empty())
        std::cerr << "conv: " << c.name << ": native declined (" << r.declined
                  << "); timed on the fallback" << std::endl;
    else if (native && !plan.empty())
        commonlog_info(c.name, ": ", plan);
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
            "sw", "ph", "pw", "dil", "groups", "dt", "post", "algo", "layout",
            "threads", "iters", "avg_ms", "min_ms", "gflops"};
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
            std::to_string(c.sw), pair_text(c.pt, c.pb), pair_text(c.pl, c.pr),
            pair_text(c.dh, c.dw),
            c.depthwise ? std::string("depthwise") : std::to_string(c.groups),
            c.dt, c.post,
            (c.algo.empty() ? std::string("env") : c.algo)
                    + (r.declined.empty() ? "" : "(declined)"),
            c.layout + (c.inplace ? "+inplace" : "")
                    + (c.wcache >= 0 ? "+wcache" + std::to_string(c.wcache)
                                     : ""),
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
