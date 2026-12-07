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

#include "matmul_prepack.hpp"

#include <cmath>
#include <cstring>
#include <sstream>

#include "common/bfloat16.hpp"
#include "common/float16.hpp"
#include "common/op_config.hpp"
#include "common/platform_info.hpp"
#include "common/zendnnl_compat.hpp"
#include "common/zendnnl_global.hpp"
#include "lowoha_operators/matmul/lowoha_quant_layout.hpp"

#include <memory>
#include "matmul_utils.hpp"

namespace zendnnl {
namespace benchdnn {
namespace matmul {

using zendnnl::lowoha::packed_format_name;
using zendnnl::lowoha::reorder::reorder_params_t;
using zendnnl::lowoha::reorder::weight_prepack_size;

std::string prepack_request_t::describe() const {
    // The format reorder and the call resolve any to: the process selection,
    // else the weight type, where a BF16 weight falls back to AOCL-DLP on a
    // CPU without the native BF16 ISA.
    const auto algo = static_cast<matmul_algo_t>(
            zendnnl::common::matmul_config_t::instance().get_algo());
    packed_format resolved = zendnnl::lowoha::resolve_packed_format(
            reorder_format_tag {format}, wei, algo);
    if (format == packed_format::any
            && zendnnl::lowoha::packed_format_for_matmul_algo(algo)
                    == packed_format::unspecified
            && wei == data_type_t::bf16) {
        const auto &isa = zendnnl::common::zendnnl_platform_info();
        if (!(isa.get_avx512f_status() && isa.get_avx512_bw_vl_status()
                    && isa.get_avx512_bf16_status())) {
            resolved = packed_format::aocl_dlp;
        }
    }
    std::ostringstream out;
    out << packed_format_name(resolved) << ", src " << datatypeToStr(src);
    if (sym_group_size > 0) { out << ", group " << sym_group_size; }
    return out.str();
}

packed_weight_t::~packed_weight_t() {
    reset();
}

packed_weight_t::packed_weight_t(packed_weight_t &&other) noexcept
    : data_(other.data_), bytes_(other.bytes_), request_(other.request_) {
    other.data_ = nullptr;
    other.bytes_ = 0;
}

packed_weight_t &packed_weight_t::operator=(packed_weight_t &&other) noexcept {
    if (this != &other) {
        reset();
        data_ = other.data_;
        bytes_ = other.bytes_;
        request_ = other.request_;
        other.data_ = nullptr;
        other.bytes_ = 0;
    }
    return *this;
}

void packed_weight_t::reset() {
    if (data_ != nullptr) { zendnnl_aligned_free(data_); }
    data_ = nullptr;
    bytes_ = 0;
}

bool packed_weight_t::pack(
        const void *raw, const prepack_request_t &request, std::string &why) {
    reset();
    reorder_params_t rp;
    rp.is_prepack = true;
    rp.prepack.format_tag.format = request.format;
    rp.prepack.wei_dtype = request.wei;
    rp.prepack.src_dtype = request.src;
    rp.prepack.K = request.K;
    rp.prepack.N = request.N;
    rp.prepack.ldb = request.ldb;
    rp.prepack.transposed = request.transposed;
    rp.prepack.sym_group_size = request.sym_group_size;
    const size_t bytes = weight_prepack_size(rp);
    if (bytes == 0) {
        why = "weight_prepack_size refused " + request.describe();
        return false;
    }
    // Owned here until published, also if reorder_direct throws.
    std::unique_ptr<void, void (*)(void *)> data(
            zendnnl_aligned_alloc(64, bytes), zendnnl_aligned_free);
    if (data == nullptr) {
        why = "could not allocate " + std::to_string(bytes) + " bytes";
        return false;
    }
    if (zendnnl::lowoha::reorder::reorder_direct(raw, data.get(), rp)
            != status_t::success) {
        why = "reorder_direct refused " + request.describe();
        return false;
    }
    data_ = data.release();
    bytes_ = bytes;
    request_ = request;
    return true;
}

matmul_algo_t packed_weight_t::reader(matmul_algo_t requested) const {
    switch (request_.format) {
        case packed_format::aocl_dlp: return matmul_algo_t::aocl_dlp_blocked;
        case packed_format::native_brgemm:
            return matmul_algo_t::native_brgemm_blocked;
        default: return requested;
    }
}

void packed_weight_t::apply(matmul_params &params) const {
    params.mem_format_b = 'r';
    params.reorder_format.format = request_.format;
    params.wei_buffer_capacity_bytes = bytes_;
    // The reader must be the layout's format-directed one: an AOCL-DLP pair
    // stays on AOCL-DLP under a process-wide native selection, and a native
    // prepack is read only by the blocked native reader.
    params.lowoha_algo = reader(params.lowoha_algo);
    // Nothing of a caller prepack is cached or converted: the call reads the
    // buffer BenchDNN flushes, never a copy of it.
    params.weight_cache_type = 0;
}

namespace {

bool is_float_type(data_type_t dt) {
    return dt == data_type_t::f32 || dt == data_type_t::bf16
            || dt == data_type_t::f16;
}

// The source type the kernel multiplies a weight with.
data_type_t effective_src(const matmul_params &params) {
    const data_type_t wei = params.dtypes.wei;
    if (is_float_type(wei)) { return wei; }
    if (params.dynamic_quant) {
        return params.quant_params.src_zp.buff != nullptr ? data_type_t::u8
                                                          : data_type_t::s8;
    }
    return params.dtypes.src;
}

double element(const void *data, data_type_t dt, size_t i) {
    switch (dt) {
        case data_type_t::f32: return static_cast<const float *>(data)[i];
        case data_type_t::bf16:
            return static_cast<float>(static_cast<const bfloat16_t *>(data)[i]);
        case data_type_t::f16:
            return static_cast<float>(static_cast<const float16_t *>(data)[i]);
        case data_type_t::s8: return static_cast<const int8_t *>(data)[i];
        case data_type_t::u8: return static_cast<const uint8_t *>(data)[i];
        case data_type_t::s32: return static_cast<const int32_t *>(data)[i];
        default: return 0.0;
    }
}

} // namespace

std::string prepack_refusal(const MatmulConfig &cfg,
        const global_options &options, const matmul_params &params) {
    if (!options.weights_prepack) { return "--weights_prepack=false"; }
    if (!cfg.is_weights_const) { return "weights not constant"; }
    if (options.ndims > 2) { return "batched call"; }
    const std::string &kernel = cfg.kernel_name;
    if (!(kernel.empty() || kernel == "none" || kernel == "aocl_dlp_blocked"
                || kernel == "native_brgemm"
                || kernel == "native_brgemm_blocked")) {
        return "kernel " + kernel + " reads raw weights";
    }
    switch (params.dtypes.wei) {
        case data_type_t::f32:
        case data_type_t::bf16:
        case data_type_t::f16:
        case data_type_t::s8:
        case data_type_t::s4:
        case data_type_t::u4: break;
        default:
            return std::string("weight type ")
                    + datatypeToStr(params.dtypes.wei);
    }
    return "";
}

std::vector<prepack_request_t> prepack_candidates(const MatmulConfig &cfg,
        const matmul_params &params, int64_t K, int64_t N, int64_t ldb) {
    prepack_request_t base;
    base.wei = params.dtypes.wei;
    base.src = effective_src(params);
    base.K = K;
    base.N = N;
    base.ldb = ldb;
    base.transposed = cfg.isTransB;

    const bool int4
            = base.wei == data_type_t::s4 || base.wei == data_type_t::u4;
    const bool weight_only = int4 && base.src != data_type_t::s8
            && base.src != data_type_t::u8;
    std::vector<packed_format> formats;
    if (weight_only || base.wei == data_type_t::u4
            || cfg.kernel_name == "aocl_dlp_blocked") {
        formats = {packed_format::aocl_dlp};
    } else if (cfg.kernel_name == "native_brgemm"
            || cfg.kernel_name == "native_brgemm_blocked") {
        formats = {packed_format::native_brgemm, packed_format::aocl_dlp};
    } else {
        formats = {packed_format::any, packed_format::aocl_dlp};
    }

    // An S8 / S4 weight over an S8 source: the group the symmetric reader
    // takes (from the weight scale's shape, else the source scale's), then
    // none. A U8 source takes no group.
    std::vector<int> groups = {0};
    const bool grouped = !weight_only && base.src == data_type_t::s8
            && (base.wei == data_type_t::s8 || base.wei == data_type_t::s4);
    if (grouped) {
        const int64_t group = zendnnl::lowoha::matmul::sym_quant_group_size(
                params.quant_params, static_cast<int>(cfg.m),
                static_cast<int>(N), static_cast<int>(K));
        if (group > 0 && group <= K) { groups = {static_cast<int>(group), 0}; }
    }

    std::vector<prepack_request_t> out;
    for (const packed_format format : formats) {
        for (const int group : groups) {
            prepack_request_t r = base;
            r.format = format;
            r.sym_group_size = group;
            out.push_back(r);
        }
    }
    return out;
}

bool outputs_agree(const void *out, const void *ref, data_type_t dt, size_t n) {
    if (n == 0) { return true; }
    // Relative bound of one element: two units in the last place of the
    // destination type, and as much again of the output's magnitude for
    // sums that cancel; accumulation order moves an F32 output a little
    // more than its own rounding. Integer sums are exact; a quantized
    // destination rounds to the next integer.
    double rel = 0.0, abs_int = 0.0;
    switch (dt) {
        case data_type_t::bf16: rel = std::ldexp(1.0, -7); break;
        case data_type_t::f16: rel = std::ldexp(1.0, -10); break;
        case data_type_t::f32: rel = std::ldexp(1.0, -16); break;
        case data_type_t::s8:
        case data_type_t::u8: abs_int = 1.0; break;
        case data_type_t::s32: break;
        default: return std::memcmp(out, ref, n * size_of(dt)) == 0;
    }
    double scale = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double r = element(ref, dt, i);
        if (std::isfinite(r)) { scale = std::max(scale, std::fabs(r)); }
    }
    size_t off = 0;
    for (size_t i = 0; i < n; ++i) {
        const double a = element(out, dt, i);
        const double r = element(ref, dt, i);
        if (std::isnan(a) || std::isnan(r)) { return false; }
        if (std::isinf(a) || std::isinf(r)) {
            if (a != r) { return false; }
            continue;
        }
        const double tol = abs_int + rel * (std::fabs(r) + scale);
        const double err = std::fabs(a - r);
        // An integer output rounds by at most its allowance, with no outliers.
        if (rel == 0.0) {
            if (err > abs_int) { return false; }
            continue;
        }
        // Rounding moves an element by a tolerance or so; a wrong layout or
        // parameter moves it far more, even in a single N tail.
        if (err > 16.0 * tol) { return false; }
        if (err > tol) { ++off; }
    }
    return off <= n / 1000;
}

} // namespace matmul
} // namespace benchdnn
} // namespace zendnnl
