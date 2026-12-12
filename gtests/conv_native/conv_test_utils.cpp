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

#include "conv_test_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <sstream>
#include <utility>

#include "common/bfloat16.hpp"

namespace conv_test {

using zendnnl::common::bfloat16_t;
using zendnnl::common::post_op_type_t;
using zendnnl::error_handling::status_t;
using zendnnl::lowoha::conv::conv_postop;

namespace {

size_t elem_size(data_type_t dt) {
    switch (dt) {
        case data_type_t::f32:
        case data_type_t::s32: return 4;
        case data_type_t::bf16: return 2;
        default: return 1;
    }
}

double load(const bytes_t &v, data_type_t dt, size_t i) {
    switch (dt) {
        case data_type_t::f32: {
            float f;
            std::memcpy(&f, v.data() + 4 * i, 4);
            return f;
        }
        case data_type_t::bf16: {
            bfloat16_t b;
            std::memcpy(&b, v.data() + 2 * i, 2);
            return static_cast<float>(b);
        }
        case data_type_t::u8: return v[i];
        case data_type_t::s8: return static_cast<int8_t>(v[i]);
        default: return 0.0;
    }
}

void put(bytes_t &v, data_type_t dt, size_t i, double x) {
    switch (dt) {
        case data_type_t::f32: {
            const float f = static_cast<float>(x);
            std::memcpy(v.data() + 4 * i, &f, 4);
            break;
        }
        case data_type_t::bf16: {
            const bfloat16_t b(static_cast<float>(x));
            std::memcpy(v.data() + 2 * i, &b, 2);
            break;
        }
        case data_type_t::u8:
            v[i] = static_cast<uint8_t>(std::lround(x));
            break;
        case data_type_t::s8:
            v[i] = static_cast<uint8_t>(static_cast<int8_t>(std::lround(x)));
            break;
        default: break;
    }
}

bool quantized(data_type_t dt) {
    return dt == data_type_t::u8 || dt == data_type_t::s8;
}

bool has_residual(fusion_t f) {
    return f == fusion_t::add || f == fusion_t::add_relu || f == fusion_t::sum
            || f == fusion_t::sum_relu;
}

bool has_relu(fusion_t f) {
    return f == fusion_t::relu || f == fusion_t::add_relu
            || f == fusion_t::sum_relu;
}

bool binary(post_op_type_t t) {
    return t == post_op_type_t::binary_add || t == post_op_type_t::binary_mul;
}

/// Activation po of v, in f64, as the post-ops are defined (swish of alpha
/// 0 is of alpha 1; hardswish and hardsigmoid of alpha 0 or NaN are of alpha
/// 1 / 6 and beta 1 / 2).
double activation(const post_t &po, double v) {
    const double a = po.alpha, b = po.beta;
    const bool standard = a == 0.0 || std::isnan(a);
    const double hard = std::min(
            std::max(
                    (standard ? 1.0 / 6.0 : a) * v + (standard ? 0.5 : b), 0.0),
            1.0);
    switch (po.type) {
        case post_op_type_t::relu: return std::max(0.0, v);
        case post_op_type_t::leaky_relu: return v >= 0.0 ? v : v * a;
        case post_op_type_t::clip: return std::min(std::max(v, a), b);
        case post_op_type_t::elu: return v >= 0.0 ? v : a * std::expm1(v);
        case post_op_type_t::gelu_tanh: {
            const double k = std::sqrt(2.0 / 3.14159265358979323846);
            return 0.5 * v * (1.0 + std::tanh(k * (v + 0.044715 * v * v * v)));
        }
        case post_op_type_t::gelu_erf:
            return 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0)));
        case post_op_type_t::swish:
            return v / (1.0 + std::exp(-(a == 0.0 ? 1.0 : a) * v));
        case post_op_type_t::sigmoid: return 1.0 / (1.0 + std::exp(-v));
        case post_op_type_t::tanh: return std::tanh(v);
        case post_op_type_t::hardswish: return v * hard;
        case post_op_type_t::hardsigmoid: return hard;
        default: return v;
    }
}

} // namespace

std::string conv_case::name() const {
    std::ostringstream s;
    s << "n" << n << "_ic" << ic << "ih" << ih << "iw" << iw << "_oc" << oc
      << "_k" << kh << "x" << kw << "_s" << sh << "x" << sw << "_p" << pt << pl
      << pb << pr << "_" << zendnnl::common::dtype_info(src) << "to"
      << zendnnl::common::dtype_info(dst) << "_L" << static_cast<int>(layout)
      << (dh * dw > 1 ? "_d" + std::to_string(dh) + "x" + std::to_string(dw)
                      : std::string())
      << (depthwise                   ? std::string("_dw")
                         : groups > 1 ? "_g" + std::to_string(groups)
                                      : std::string())
      << (per_channel ? "_pc" : "_pt") << "_f" << static_cast<int>(fusion)
      << "_b" << static_cast<int>(bias_dt);
    for (size_t i = 0; i < chain.size(); ++i)
        s << (i == 0 ? "_c" : "x") << static_cast<int>(chain[i].type);
    return s.str();
}

conv_data make_data(const conv_case &c) {
    conv_data d;
    std::mt19937 rng(c.seed);
    const int64_t OH = c.oh(), OW = c.ow();
    const int64_t icg = c.ic / c.g(), ocg = c.oc / c.g();
    const size_t n_in = static_cast<size_t>(c.n * c.ih * c.iw * c.ic);
    const size_t n_w = static_cast<size_t>(c.oc * icg * c.kh * c.kw);
    const size_t n_out = static_cast<size_t>(c.n * OH * OW * c.oc);
    const data_type_t wei_dt = c.int8() ? data_type_t::s8 : c.src;
    d.input.resize(n_in * elem_size(c.src));
    d.filter.resize(n_w * elem_size(wei_dt));
    std::uniform_int_distribution<int> u8(0, 255), s8(-127, 127);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    std::vector<double> x(n_in), w(n_w);
    for (size_t i = 0; i < n_in; ++i) {
        double v = c.src == data_type_t::u8 ? u8(rng)
                : c.src == data_type_t::s8  ? s8(rng)
                                            : uf(rng);
        put(d.input, c.src, i, v);
        x[i] = load(d.input, c.src, i);
    }
    for (size_t i = 0; i < n_w; ++i) {
        const double v = c.int8() ? s8(rng) : uf(rng);
        put(d.filter, wei_dt, i, v);
        w[i] = load(d.filter, wei_dt, i);
    }
    // Quantization: the input's, then per channel (or one) weight scales.
    double src_scale = 1.0, src_zp = 0.0;
    std::vector<double> wscale(c.oc, 1.0);
    if (c.int8()) {
        src_scale = 0.0125;
        src_zp = c.src == data_type_t::u8 ? 117 : 0;
        d.src_scale = {static_cast<float>(src_scale)};
        d.src_zp = {static_cast<int32_t>(src_zp)};
        std::uniform_real_distribution<float> ws(0.002f, 0.01f);
        d.wei_scale.resize(c.per_channel ? c.oc : 1);
        for (auto &s : d.wei_scale)
            s = ws(rng);
        for (int64_t oc = 0; oc < c.oc; ++oc)
            wscale[oc] = d.wei_scale[c.per_channel ? oc : 0];
    }
    const data_type_t bias_dt = c.bias_dt;
    if (bias_dt != data_type_t::none) {
        d.bias.resize(c.oc * elem_size(bias_dt));
        for (int64_t oc = 0; oc < c.oc; ++oc)
            put(d.bias, bias_dt, oc, 0.5 * uf(rng));
    }
    // The oracle before post-ops and requantization, in f64. Its filter
    // index is its own, not the library's: element (kh, kw, i) of output
    // channel oc, i the input channel within oc's group.
    const auto filter_at
            = [&c, icg, ocg](int64_t kh, int64_t kw, int64_t i, int64_t oc) {
        const int64_t g = oc / ocg, o = oc % ocg;
        switch (c.layout) {
            case conv_weight_layout_t::oihw:
                return ((oc * icg + i) * c.kh + kh) * c.kw + kw;
            case conv_weight_layout_t::ohwi:
                return ((oc * c.kh + kh) * c.kw + kw) * icg + i;
            default:
                if (c.depthwise) return ((kh * c.kw + kw) * c.ic + g) * ocg + o;
                return (((g * c.kh + kh) * c.kw + kw) * icg + i) * ocg + o;
        }
    };
    std::vector<double> y(n_out, 0.0);
    for (int64_t n = 0; n < c.n; ++n)
        for (int64_t oh = 0; oh < OH; ++oh)
            for (int64_t ow = 0; ow < OW; ++ow)
                for (int64_t oc = 0; oc < c.oc; ++oc) {
                    double acc = 0.0;
                    for (int64_t kh = 0; kh < c.kh; ++kh) {
                        const int64_t ih = oh * c.sh + kh * c.dh - c.pt;
                        if (ih < 0 || ih >= c.ih) continue;
                        for (int64_t kw = 0; kw < c.kw; ++kw) {
                            const int64_t iw = ow * c.sw + kw * c.dw - c.pl;
                            if (iw < 0 || iw >= c.iw) continue;
                            for (int64_t i = 0; i < icg; ++i) {
                                const int64_t ic = oc / ocg * icg + i;
                                const size_t xi = static_cast<size_t>(
                                        ((n * c.ih + ih) * c.iw + iw) * c.ic
                                        + ic);
                                const size_t wi = static_cast<size_t>(
                                        filter_at(kh, kw, i, oc));
                                acc += (x[xi] - src_zp) * w[wi];
                            }
                        }
                    }
                    double v = acc * src_scale * wscale[oc];
                    if (bias_dt != data_type_t::none) {
                        v += load(d.bias, bias_dt, oc);
                    }
                    y[static_cast<size_t>(
                            ((n * OH + oh) * OW + ow) * c.oc + oc)]
                            = v;
                }
    // The residual: its own quantization when quantized.
    const data_type_t res_dt
            = c.residual == data_type_t::none ? c.dst : c.residual;
    if (has_residual(c.fusion)) {
        d.residual.resize(n_out * elem_size(res_dt));
        if (quantized(res_dt)) {
            d.residual_scale = 0.03f;
            d.residual_zp = res_dt == data_type_t::u8 ? 9 : 0;
        }
        for (size_t i = 0; i < n_out; ++i) {
            const double v = quantized(res_dt)
                    ? (res_dt == data_type_t::u8 ? u8(rng) : s8(rng))
                    : uf(rng);
            put(d.residual, res_dt, i, v);
            y[i] += (load(d.residual, res_dt, i) - d.residual_zp)
                    * d.residual_scale;
        }
    }
    if (has_relu(c.fusion)) {
        for (double &v : y)
            v = std::max(0.0, v);
    }
    // The chain after the fusion, in order: a binary operand of the
    // output's type (quantized of its own scale and zero point), a
    // multiplier around 1.
    for (const post_t &po : c.chain) {
        if (!binary(po.type)) {
            for (double &v : y)
                v = activation(po, v);
            continue;
        }
        const bool mul = po.type == post_op_type_t::binary_mul;
        bytes_t buf(n_out * elem_size(c.dst));
        float scale = 1.0f;
        int32_t zp = 0;
        if (quantized(c.dst)) {
            scale = mul ? 0.01f : 0.02f;
            zp = c.dst == data_type_t::u8 ? (mul ? 20 : 7) : (mul ? -90 : 5);
        } else if (po.alpha != 0.0f) {
            scale = po.alpha;
            zp = static_cast<int32_t>(po.beta);
        }
        for (size_t i = 0; i < n_out; ++i) {
            const double v = quantized(c.dst)
                    ? (c.dst == data_type_t::u8 ? u8(rng) : s8(rng))
                    : (mul ? 1.0 + 0.5 * uf(rng) : uf(rng));
            put(buf, c.dst, i, v);
            const double o = (load(buf, c.dst, i) - zp) * scale;
            y[i] = mul ? y[i] * o : y[i] + o;
        }
        d.operands.push_back(std::move(buf));
        d.operand_scale.push_back(scale);
        d.operand_zp.push_back(zp);
    }
    // The output's quantization from the result's range.
    if (quantized(c.dst)) {
        double lo = 0.0, hi = 0.0;
        for (double v : y) {
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        const double range = std::max(hi - lo, 1e-3);
        const double scale = range / (c.dst == data_type_t::u8 ? 230.0 : 115.0);
        d.dst_scale = {static_cast<float>(scale)};
        const int32_t zp = c.dst == data_type_t::u8
                ? static_cast<int32_t>(std::lround(-lo / scale)) + 8
                : 0;
        d.dst_zp = {zp};
    }
    d.expected = y;
    reset_output(c, d);
    return d;
}

void reset_output(const conv_case &c, conv_data &d) {
    const size_t bytes = d.expected.size() * elem_size(c.dst);
    d.output.assign(bytes + kGuardBytes, kGuardByte);
    // A sum reads the residual from the output; any other call writes every
    // element over the canary.
    if (c.fusion == fusion_t::sum || c.fusion == fusion_t::sum_relu)
        std::copy(d.residual.begin(), d.residual.begin() + bytes,
                d.output.begin());
    else
        std::fill(d.output.begin(), d.output.begin() + bytes, kCanaryByte);
}

conv_params make_params(const conv_case &c, conv_data &d, conv_algo_t algo) {
    conv_params p;
    p.stride_h = static_cast<uint32_t>(c.sh);
    p.stride_w = static_cast<uint32_t>(c.sw);
    p.pad_top = static_cast<uint32_t>(c.pt);
    p.pad_left = static_cast<uint32_t>(c.pl);
    p.pad_bottom = static_cast<uint32_t>(c.pb);
    p.pad_right = static_cast<uint32_t>(c.pr);
    p.dilation_h = static_cast<uint32_t>(c.dh);
    p.dilation_w = static_cast<uint32_t>(c.dw);
    p.depthwise.groups = static_cast<uint32_t>(c.g());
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
    p.dims.out_height = c.oh();
    p.dims.out_width = c.ow();
    p.algo = algo;
    if (c.threads > 0) p.num_threads = c.threads;
    p.dtypes.input = c.src;
    p.dtypes.filter = c.int8() ? data_type_t::s8 : c.src;
    p.dtypes.output = c.dst;
    p.dtypes.bias = c.bias_dt;
    p.weight_layout = c.layout;
    if (c.int8()) {
        p.quant.src_scale = {d.src_scale.data(), data_type_t::f32, {1}};
        p.quant.wei_scale = {d.wei_scale.data(), data_type_t::f32,
                {static_cast<int64_t>(d.wei_scale.size())}};
        p.quant.src_zp = {d.src_zp.data(), data_type_t::s32, {1}};
        if (quantized(c.dst)) {
            p.quant.dst_scale = {d.dst_scale.data(), data_type_t::f32, {1}};
            p.quant.dst_zp = {d.dst_zp.data(), data_type_t::s32, {1}};
        }
    }
    const data_type_t res_dt
            = c.residual == data_type_t::none ? c.dst : c.residual;
    if (c.fusion == fusion_t::add || c.fusion == fusion_t::add_relu) {
        conv_postop po;
        po.po_type = post_op_type_t::binary_add;
        po.buff = d.residual.data();
        po.dtype = res_dt;
        po.scale = d.residual_scale;
        po.zero_point = d.residual_zp;
        p.postop_.push_back(po);
    }
    if (c.fusion == fusion_t::sum || c.fusion == fusion_t::sum_relu) {
        conv_postop po;
        po.po_type = post_op_type_t::sum;
        po.scale = d.residual_scale;
        po.zero_point = d.residual_zp;
        p.postop_.push_back(po);
    }
    if (has_relu(c.fusion)) {
        conv_postop po;
        po.po_type = post_op_type_t::relu;
        p.postop_.push_back(po);
    }
    size_t operand = 0;
    for (const post_t &step : c.chain) {
        conv_postop po;
        po.po_type = step.type;
        po.alpha = step.alpha;
        po.beta = step.beta;
        if (binary(step.type)) {
            po.buff = d.operands[operand].data();
            po.dtype = c.dst;
            po.scale = d.operand_scale[operand];
            po.zero_point = d.operand_zp[operand];
            ++operand;
        }
        p.postop_.push_back(po);
    }
    return p;
}

status_t run_conv(const conv_case &c, conv_data &d, conv_algo_t algo,
        bool weights_const) {
    reset_output(c, d);
    conv_params p = make_params(c, d, algo);
    return zendnnl::lowoha::conv::conv_direct(d.input.data(), d.filter.data(),
            c.bias_dt == data_type_t::none ? nullptr : d.bias.data(),
            d.output.data(), weights_const, p);
}

double output_value(const conv_case &c, const bytes_t &out, size_t i) {
    return load(out, c.dst, i);
}

/// Whether the guard after the output's bytes holds; "" when it does (or
/// out has none).
static std::string check_guard(const bytes_t &out, size_t bytes) {
    if (out.size() < bytes + kGuardBytes) return "";
    for (size_t i = bytes; i < bytes + kGuardBytes; ++i)
        if (out[i] != kGuardByte) {
            std::ostringstream s;
            s << "a write past the output, at byte " << i - bytes
              << " after its end";
            return s.str();
        }
    return "";
}

std::string check_output(const conv_case &c, const conv_data &d, double tol) {
    const size_t n = d.expected.size();
    const std::string guard = check_guard(d.output, n * elem_size(c.dst));
    if (!guard.empty()) return guard;
    if (quantized(c.dst)) {
        const double inv = 1.0 / d.dst_scale[0];
        const double lo = c.dst == data_type_t::u8 ? 0 : -128;
        const double hi = c.dst == data_type_t::u8 ? 255 : 127;
        const auto clamp
                = [&](double v) { return std::min(hi, std::max(lo, v)); };
        size_t bad = 0, first = n;
        for (size_t i = 0; i < n; ++i) {
            const double x = d.expected[i] * inv + d.dst_zp[0];
            const double got = output_value(c, d.output, i);
            // The kernels' f32 arithmetic may round either way only this
            // close to a half step.
            const bool near_half
                    = std::abs(x - std::floor(x) - 0.5) < kNearHalfStep;
            const bool ok = got == clamp(std::nearbyint(x))
                    || (near_half
                            && (got == clamp(std::floor(x))
                                    || got == clamp(std::ceil(x))));
            if (!ok && bad++ == 0) first = i;
        }
        if (bad == 0) return "";
        std::ostringstream s;
        s << bad << " of " << n << " outputs not the oracle's rounding; first "
          << first << ": got " << output_value(c, d.output, first)
          << ", oracle " << d.expected[first] * inv + d.dst_zp[0];
        return s.str();
    }
    double peak = 0.0;
    for (double v : d.expected)
        peak = std::max(peak, std::abs(v));
    // A bf16 output rounds each element to 8 bits of mantissa.
    const double bound = std::max(tol, c.dst == data_type_t::bf16 ? 8e-3 : tol)
            * std::max(peak, 1.0);
    for (size_t i = 0; i < n; ++i) {
        const double got = output_value(c, d.output, i);
        if (!(std::abs(got - d.expected[i]) <= bound)) {
            std::ostringstream s;
            s << "output " << i << ": got " << got << ", oracle "
              << d.expected[i] << " (bound " << bound << ")";
            return s.str();
        }
    }
    return "";
}

std::string compare_outputs(
        const conv_case &c, const bytes_t &a, const bytes_t &b, double tol) {
    const size_t bytes = a.size() >= kGuardBytes ? a.size() - kGuardBytes : 0;
    const size_t n = bytes / elem_size(c.dst);
    for (const bytes_t *out : {&a, &b}) {
        const std::string guard = check_guard(*out, bytes);
        if (!guard.empty()) return guard;
    }
    double peak = 0.0;
    for (size_t i = 0; i < n; ++i)
        peak = std::max(peak, std::abs(output_value(c, a, i)));
    const double bound = quantized(c.dst) ? 1.0 : tol * std::max(peak, 1.0);
    // Two quantized runs may round a value at a half step apart: one step,
    // in at most one element of a thousand.
    size_t steps = 0;
    for (size_t i = 0; i < n; ++i) {
        const double x = output_value(c, a, i), y = output_value(c, b, i);
        if (quantized(c.dst) && x != y) ++steps;
        if (!(std::abs(x - y) <= bound)
                || steps > std::max<size_t>(1, n / 1000)) {
            std::ostringstream s;
            s << "output " << i << ": " << x << " against " << y << " (bound "
              << bound << ", " << steps << " differ by a step)";
            return s.str();
        }
    }
    return "";
}

std::vector<conv_case> int8_cases() {
    std::vector<conv_case> v;
    const auto add = [&v](conv_case c) {
        c.seed = static_cast<uint32_t>(v.size() + 1);
        v.push_back(c);
    };
    conv_case base;
    for (const auto layout : {conv_weight_layout_t::oihw,
                 conv_weight_layout_t::ohwi, conv_weight_layout_t::hwio}) {
        for (const auto fusion : {fusion_t::none, fusion_t::relu,
                     fusion_t::add_relu, fusion_t::sum_relu}) {
            conv_case c = base;
            c.layout = layout;
            c.fusion = fusion;
            add(c);
        }
    }
    // Shapes: 1x1 at strides 1 and 2, 3x3 stride 2, the 7x7 stem, 5x5,
    // asymmetric padding, odd channels.
    conv_case c = base;
    c.kh = c.kw = 1;
    c.pt = c.pl = c.pb = c.pr = 0;
    c.ic = 64;
    c.oc = 64;
    add(c);
    c.sh = c.sw = 2;
    c.ih = c.iw = 9;
    add(c);
    c = base;
    c.sh = c.sw = 2;
    c.ih = c.iw = 11;
    add(c);
    c = base;
    c.kh = c.kw = 7;
    c.sh = c.sw = 2;
    c.pt = c.pl = c.pb = c.pr = 3;
    c.ic = 3;
    c.oc = 64;
    c.ih = c.iw = 20;
    add(c);
    c = base;
    c.kh = c.kw = 5;
    c.pt = c.pl = c.pb = c.pr = 2;
    c.ic = 37;
    c.oc = 50;
    add(c);
    c = base;
    c.pt = c.pl = 0;
    c.pb = c.pr = 1;
    c.ih = 7;
    c.iw = 10;
    c.ic = 20;
    c.oc = 24;
    add(c);
    // Strides 2 along the height and 1 along the width (no flat plan).
    c = base;
    c.sh = 2;
    c.ih = 12;
    c.iw = 9;
    add(c);
    // Dilation: 2 x 3, and the folded stem dilated along the height.
    c = base;
    c.dh = 2;
    c.dw = 3;
    c.pt = c.pb = 2;
    c.pl = c.pr = 3;
    c.ih = 11;
    c.iw = 13;
    add(c);
    c = base;
    c.kh = c.kw = 7;
    c.sh = c.sw = 2;
    c.dh = 2;
    c.pt = c.pl = c.pb = c.pr = 3;
    c.ic = 3;
    c.oc = 64;
    c.ih = c.iw = 21;
    add(c);
    // Types: s8 input, s8 / f32 / bf16 output, per-tensor scales, no bias, a
    // bf16 bias, a residual of another type.
    c = base;
    c.src = data_type_t::s8;
    add(c);
    c = base;
    c.dst = data_type_t::s8;
    c.fusion = fusion_t::add;
    add(c);
    c = base;
    c.dst = data_type_t::f32;
    c.fusion = fusion_t::add_relu;
    c.residual = data_type_t::u8;
    add(c);
    c = base;
    c.dst = data_type_t::bf16;
    add(c);
    c = base;
    c.per_channel = false;
    c.bias_dt = data_type_t::none;
    add(c);
    c = base;
    c.bias_dt = data_type_t::bf16;
    c.fusion = fusion_t::sum;
    add(c);
    c = base;
    c.n = 3;
    c.ih = 6;
    c.iw = 5;
    c.oc = 96;
    c.fusion = fusion_t::add_relu;
    add(c);
    return v;
}

std::vector<conv_case> bf16_cases() {
    std::vector<conv_case> v;
    for (conv_case c : int8_cases()) {
        if (c.src == data_type_t::s8 || c.residual != data_type_t::none
                || c.dst != data_type_t::u8) {
            continue;
        }
        c.src = data_type_t::bf16;
        c.dst = v.size() % 2 == 0 ? data_type_t::bf16 : data_type_t::f32;
        if (c.bias_dt == data_type_t::f32 && v.size() % 3 == 0) {
            c.bias_dt = data_type_t::bf16;
        }
        v.push_back(c);
    }
    return v;
}

std::vector<conv_case> chain_cases() {
    using t = post_op_type_t;
    struct chain_t {
        fusion_t fusion;
        std::vector<post_t> steps;
    };
    const chain_t chains[] = {{fusion_t::none, {{t::leaky_relu, 0.1f}}},
            {fusion_t::none, {{t::clip, -0.5f, 2.0f}}},
            {fusion_t::none, {{t::clip, 0.0f, 6.0f}}}, // relu6
            {fusion_t::none, {{t::elu, 0.5f}}},
            {fusion_t::none, {{t::gelu_tanh}}},
            {fusion_t::none, {{t::gelu_erf}}},
            {fusion_t::none, {{t::swish, 1.5f}}},
            {fusion_t::none, {{t::swish, 0.0f}}}, // alpha 0 is 1
            {fusion_t::none, {{t::sigmoid}}}, {fusion_t::none, {{t::tanh}}},
            {fusion_t::none, {{t::binary_mul}}},
            // A float operand of its own scale and zero point.
            {fusion_t::none, {{t::binary_add, 0.5f, 2.0f}}},
            // Chains no kernel fuses.
            {fusion_t::relu, {{t::binary_add}}},
            {fusion_t::add, {{t::gelu_erf}}},
            {fusion_t::none, {{t::binary_mul}, {t::binary_add}}},
            {fusion_t::add_relu, {{t::sigmoid}}},
            {fusion_t::none, {{t::leaky_relu, 0.2f}, {t::clip, -1.0f, 1.0f}}}};
    const std::pair<data_type_t, data_type_t> types[]
            = {{data_type_t::u8, data_type_t::u8},
                    {data_type_t::u8, data_type_t::f32},
                    {data_type_t::s8, data_type_t::s8},
                    {data_type_t::bf16, data_type_t::bf16},
                    {data_type_t::bf16, data_type_t::f32}};
    // Hardswish and hardsigmoid of PyTorch's alpha and beta (alpha 0), of
    // their own, and after a residual.
    const chain_t hard[] = {{fusion_t::none, {{t::hardswish}}},
            {fusion_t::none, {{t::hardsigmoid}}},
            {fusion_t::none, {{t::hardswish, 0.25f, 0.375f}}},
            {fusion_t::add, {{t::hardsigmoid, 0.125f, 0.375f}}}};
    std::vector<conv_case> v;
    const auto add = [&v](data_type_t src, data_type_t dst, const chain_t &ch) {
        conv_case c;
        c.src = src;
        c.dst = dst;
        c.oc = 48; // a block and a part
        c.fusion = ch.fusion;
        c.chain = ch.steps;
        c.seed = static_cast<uint32_t>(500 + v.size());
        v.push_back(c);
    };
    for (const auto &[src, dst] : types)
        for (const chain_t &ch : chains)
            add(src, dst, ch);
    for (const auto &[src, dst] : types)
        for (const chain_t &ch : hard)
            add(src, dst, ch);
    return v;
}

std::vector<conv_case> bf16_row_cases() {
    struct row_t {
        data_type_t src;
        int64_t oc;
        fusion_t fusion;
    };
    const row_t rows[] = {{data_type_t::bf16, 128, fusion_t::add_relu},
            {data_type_t::bf16, 128, fusion_t::sum_relu},
            {data_type_t::bf16, 96, fusion_t::add_relu},
            {data_type_t::u8, 64, fusion_t::add_relu}};
    std::vector<conv_case> v;
    for (const row_t &r : rows) {
        conv_case c;
        c.src = r.src;
        c.dst = data_type_t::bf16;
        c.oc = r.oc;
        c.fusion = r.fusion;
        c.seed = static_cast<uint32_t>(1200 + v.size());
        v.push_back(c);
    }
    return v;
}

std::vector<conv_case> grouped_cases() {
    struct shape_t {
        int64_t ic, oc, groups;
        bool depthwise;
        int64_t k, s, d;
    };
    // ResNeXt's and RegNet's grouped 3x3, ShuffleNet's grouped 1x1,
    // MobileNet's and EfficientNet's depthwise 3x3 and 5x5 (of stride 2 and
    // a multiplier of 2), and a dilated depthwise one.
    const shape_t shapes[] = {{16, 32, 4, false, 3, 1, 1},
            {32, 32, 2, false, 1, 1, 1}, {24, 24, 1, true, 3, 1, 1},
            {16, 32, 1, true, 5, 2, 1}, {12, 12, 1, true, 3, 1, 2}};
    const std::pair<data_type_t, data_type_t> types[]
            = {{data_type_t::u8, data_type_t::u8},
                    {data_type_t::s8, data_type_t::f32},
                    {data_type_t::u8, data_type_t::bf16},
                    {data_type_t::bf16, data_type_t::bf16},
                    {data_type_t::f32, data_type_t::f32}};
    const conv_weight_layout_t layouts[] = {conv_weight_layout_t::hwio,
            conv_weight_layout_t::oihw, conv_weight_layout_t::ohwi};
    std::vector<conv_case> v;
    for (const shape_t &s : shapes)
        for (const auto &[src, dst] : types)
            for (const conv_weight_layout_t layout : layouts) {
                conv_case c;
                c.ic = s.ic;
                c.oc = s.oc;
                c.groups = s.groups;
                c.depthwise = s.depthwise;
                c.kh = c.kw = s.k;
                c.sh = c.sw = s.s;
                c.dh = c.dw = s.d;
                c.pt = c.pl = c.pb = c.pr = s.d * (s.k - 1) / 2;
                c.src = src;
                c.dst = dst;
                c.layout = layout;
                // A residual, as an inverted residual block's projection
                // adds it, on every other case.
                c.fusion = v.size() % 2 == 0 ? fusion_t::relu
                                             : fusion_t::add_relu;
                c.seed = static_cast<uint32_t>(900 + v.size());
                v.push_back(c);
            }
    return v;
}

} // namespace conv_test
