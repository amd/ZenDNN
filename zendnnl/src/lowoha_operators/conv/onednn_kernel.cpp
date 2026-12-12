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

#include "lowoha_operators/conv/onednn_kernel.hpp"
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <sstream>
#include <vector>
#include "common/bfloat16.hpp"
#include "common/zendnnl_compat.hpp"
#include "common/zendnnl_global.hpp"
#include "lowoha_operators/common/omp_thread_control.hpp"
#include "lowoha_operators/conv/conv_cache_key.hpp"
#include "lowoha_operators/matmul/lru_cache/lru_cache.hpp"
#include <unordered_map>

namespace zendnnl {
namespace lowoha {
namespace conv {

#if ZENDNNL_DEPENDS_ONEDNN

/**
 * @brief Reorder and cache convolution weights
 *
 * Similar to matmul's reorderAndCacheWeights pattern.
 * Handles both cached and non-cached reordering based on is_weights_const flag
 * and ZENDNNL_CONV_WEIGHT_CACHE environment variable.
 *
 * @param key               Cache key for weight identification
 * @param src_weights_mem   Source weights in their caller's layout
 * @param dst_weights_mem   Destination weights in OneDNN blocked format
 * @param eng               OneDNN engine
 * @param is_weights_const  If true, enable caching; if false, reorder directly
 * @return true on success
 */
namespace {

/// The reordered constant filters. Never destroyed, as every cache of this
/// file: a convolution run from an exit handler, or by a thread still
/// running at exit, finds them.
struct weight_cache_t {
    std::mutex m; // the whole check-reorder-add of a filter
    matmul::lru_cache_t<Key_conv, dnnl::memory> cache {
            std::numeric_limits<uint32_t>::max()};
};

weight_cache_t &weight_cache() {
    static auto *c = new weight_cache_t;
    return *c;
}

} // namespace

bool reorderAndCacheWeights(const Key_conv &key, dnnl::memory &src_weights_mem,
        dnnl::memory &dst_weights_mem, const dnnl::engine &eng,
        const bool is_weights_const) {
    weight_cache_t &wc = weight_cache();
    auto &conv_weight_cache = wc.cache;
    std::mutex &weight_cache_mutex = wc.m;

    // If cache is disabled via env variable or weights are not constant, reorder directly
    if (!conv_weight_cache_enabled() || !is_weights_const) {
        apilog_info("onednn conv reorder weights (WEIGHT_CACHE_DISABLE)");
        dnnl::stream eng_stream(eng);
        dnnl::reorder(src_weights_mem, dst_weights_mem)
                .execute(eng_stream, src_weights_mem, dst_weights_mem);
        eng_stream.wait();
    } else {
        // Use lock guard to protect the entire check-compute-cache operation
        std::lock_guard<std::mutex> lock(weight_cache_mutex);
        if (conv_weight_cache.try_get(key, dst_weights_mem)) {
            apilog_info(
                    "Read onednn conv cached weights "
                    "WEIGHT_CACHE_OUT_OF_PLACE");
        } else {
            apilog_info(
                    "onednn conv reorder weights WEIGHT_CACHE_OUT_OF_PLACE");
            dnnl::stream eng_stream(eng);
            dnnl::reorder(src_weights_mem, dst_weights_mem)
                    .execute(eng_stream, src_weights_mem, dst_weights_mem);
            eng_stream.wait();
            conv_weight_cache.add(key, dst_weights_mem);
        }
    }

    return true;
}

namespace {

using dt = dnnl::memory::data_type;
using tag = dnnl::memory::format_tag;

bool to_dnnl(data_type_t t, dt &out) {
    switch (t) {
        case data_type_t::f32: out = dt::f32; return true;
        case data_type_t::bf16: out = dt::bf16; return true;
        case data_type_t::u8: out = dt::u8; return true;
        case data_type_t::s8: out = dt::s8; return true;
        case data_type_t::s32: out = dt::s32; return true;
        default: return false;
    }
}

/// A primitive descriptor and its primitive, built once per configuration
/// in the user scratchpad mode, and the scratchpad its runs take (0 bytes:
/// none).
struct onednn_conv_entry {
    dnnl::convolution_forward::primitive_desc pd;
    dnnl::convolution_forward prim;
    dnnl::memory::desc scratchpad_md;
    size_t scratchpad_bytes = 0;
};

/// The bit pattern of f, for keys that tell every float apart.
uint32_t bits_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

/// The configurations whose primitives are kept at once.
constexpr size_t kMaxPrimitives = 4096;

struct primitive_cache_t {
    std::mutex m;
    std::unordered_map<std::string, std::shared_ptr<onednn_conv_entry>> entries;
};

primitive_cache_t &primitive_cache() {
    static auto *c = new primitive_cache_t;
    return *c;
}

/// The primitives built so far, by configuration (conv_primitive_key).
std::shared_ptr<onednn_conv_entry> cached_primitive(const std::string &key,
        const std::function<std::shared_ptr<onednn_conv_entry>()> &make) {
    primitive_cache_t &c = primitive_cache();
    {
        std::lock_guard<std::mutex> lock(c.m);
        auto it = c.entries.find(key);
        if (it != c.entries.end()) { return it->second; }
    }
    std::shared_ptr<onednn_conv_entry> e = make();
    std::lock_guard<std::mutex> lock(c.m);
    // A cap that keeps a model's convolutions and drops the rest of a sweep.
    if (c.entries.size() >= kMaxPrimitives) { c.entries.clear(); }
    c.entries.emplace(key, e);
    return e;
}

/// The CPU engine of every call: the cached primitives and the cached
/// weights belong to it, and oneDNN takes only arguments of the stream's
/// engine.
const dnnl::engine &conv_engine() {
    static const auto *eng = new dnnl::engine(dnnl::engine::kind::cpu, 0);
    return *eng;
}

/// Set on a thread once the thread's end freed its scratchpad.
thread_local bool t_scratchpad_freed = false;

/// The calling thread's scratchpad for the cached primitives' runs: one
/// buffer, grown to the largest a run on the thread takes, which no run on
/// another thread shares, with a memory object over it per scratchpad size
/// (a scratchpad's descriptor is its bytes), for up to as many sizes as the
/// primitives' cache keeps, then from none again.
class thread_scratchpad_t {
public:
    thread_scratchpad_t() = default;
    thread_scratchpad_t(const thread_scratchpad_t &) = delete;
    thread_scratchpad_t &operator=(const thread_scratchpad_t &) = delete;
    ~thread_scratchpad_t() {
        release();
        t_scratchpad_freed = true;
    }

    /// The scratchpad of md, of bytes bytes.
    dnnl::memory get(const dnnl::memory::desc &md, size_t bytes,
            const dnnl::engine &eng) {
        if (bytes > bytes_) {
            release();
            buf_ = zendnnl_aligned_alloc(
                    kAlign, (bytes + kAlign - 1) / kAlign * kAlign);
            if (buf_ == nullptr) throw std::bad_alloc();
            bytes_ = bytes;
        }
        auto it = by_size_.find(bytes);
        if (it == by_size_.end()) {
            if (by_size_.size() >= kMaxPrimitives) by_size_.clear();
            it = by_size_.emplace(bytes, dnnl::memory(md, eng, buf_)).first;
        }
        return it->second;
    }

    void release() {
        by_size_.clear();
        zendnnl_aligned_free(buf_);
        buf_ = nullptr;
        bytes_ = 0;
    }

    /// The bytes the buffer holds for runs (0: none).
    size_t bytes() const { return bytes_; }

private:
    static constexpr size_t kAlign = 4096;
    void *buf_ = nullptr;
    size_t bytes_ = 0;
    std::unordered_map<size_t, dnnl::memory> by_size_;
};

/// The calling thread's scratchpad, or nullptr once the thread's end freed
/// it: a run from an exit handler then takes its own.
thread_scratchpad_t *thread_scratchpad() {
    if (t_scratchpad_freed) return nullptr;
    thread_local thread_scratchpad_t t;
    return &t;
}

} // namespace

status_t conv_onednn_wrapper(const void *input, const void *filter,
        const void *bias, void *output, const bool is_weights_const,
        conv_params &params, bool rebuilt_filter) {
    try {
        const conv_dims_t &dims = params.dims;
        const conv_data_types &dtypes = params.dtypes;
        const bool int8 = conv_is_int8(dtypes);
        // A grouped filter (not depthwise), a depthwise one of another
        // layout than hwio and an INT8 one of either run on the reference:
        // this wrapper describes only dense filters and float depthwise
        // hwio ones.
        if (params.depthwise.groups > 1 && !params.depthwise.is_depthwise) {
            log_info("Conv OneDNN: a grouped convolution; using the reference");
            return status_t::unimplemented;
        }
        if (params.depthwise.is_depthwise
                && (int8
                        || params.weight_layout
                                != conv_weight_layout_t::hwio)) {
            log_info(
                    "Conv OneDNN: an INT8 depthwise convolution or a "
                    "depthwise filter outside hwio; using the reference");
            return status_t::unimplemented;
        }
        const bool quantized_dst = dtypes.output == data_type_t::u8
                || dtypes.output == data_type_t::s8;

        const dnnl::engine &eng = conv_engine();
        dnnl::stream strm(eng);

        dt src_dt, wei_dt, dst_dt, bias_dt = dt::f32;
        if (!to_dnnl(dtypes.input, src_dt) || !to_dnnl(dtypes.filter, wei_dt)
                || !to_dnnl(dtypes.output, dst_dt)) {
            log_error("Conv OneDNN: Unsupported data type");
            return status_t::failure;
        }
        if (bias != nullptr) {
            const data_type_t b = dtypes.bias == data_type_t::none
                    ? dtypes.input
                    : dtypes.bias;
            if (!to_dnnl(b, bias_dt)) {
                log_error("Conv OneDNN: Unsupported bias data type");
                return status_t::failure;
            }
        }

        // Define memory dimensions
        // Input: NHWC -> need to describe as [N, C, H, W] for OneDNN
        dnnl::memory::dims src_dims
                = {static_cast<dnnl::memory::dim>(dims.batch),
                        static_cast<dnnl::memory::dim>(dims.in_channels),
                        static_cast<dnnl::memory::dim>(dims.in_height),
                        static_cast<dnnl::memory::dim>(dims.in_width)};

        // Filter dimensions depend on whether this is depthwise or standard convolution
        dnnl::memory::dims weights_dims;

        if (params.depthwise.is_depthwise) {
            // DepthwiseConv2D: Use grouped convolution
            // TF Filter: [KH, KW, C_in, depth_multiplier] (HWIO format)
            // OneDNN grouped: [groups, OC_per_group, IC_per_group, KH, KW]
            // For depthwise: groups = C_in, IC_per_group = 1, OC_per_group = depth_multiplier
            weights_dims = {static_cast<dnnl::memory::dim>(
                                    params.depthwise.groups), // groups = C_in
                    static_cast<dnnl::memory::dim>(
                            params.depthwise.depth_multiplier), // OC per group
                    static_cast<dnnl::memory::dim>(1), // IC per group = 1
                    static_cast<dnnl::memory::dim>(dims.filter_height),
                    static_cast<dnnl::memory::dim>(dims.filter_width)};
            log_info("Conv OneDNN: Depthwise convolution with groups=",
                    params.depthwise.groups,
                    ", depth_multiplier=", params.depthwise.depth_multiplier);
        } else {
            // Standard Conv2D: OneDNN describes the filter as [C_out, C_in, KH, KW]
            weights_dims = {static_cast<dnnl::memory::dim>(dims.out_channels),
                    static_cast<dnnl::memory::dim>(dims.in_channels),
                    static_cast<dnnl::memory::dim>(dims.filter_height),
                    static_cast<dnnl::memory::dim>(dims.filter_width)};
        }

        // Bias: [C_out]
        dnnl::memory::dims bias_dims
                = {static_cast<dnnl::memory::dim>(dims.out_channels)};

        // Output: NHWC -> [N, C, H, W]
        dnnl::memory::dims dst_dims
                = {static_cast<dnnl::memory::dim>(dims.batch),
                        static_cast<dnnl::memory::dim>(dims.out_channels),
                        static_cast<dnnl::memory::dim>(dims.out_height),
                        static_cast<dnnl::memory::dim>(dims.out_width)};

        // Strides and padding
        dnnl::memory::dims strides
                = {static_cast<dnnl::memory::dim>(params.stride_h),
                        static_cast<dnnl::memory::dim>(params.stride_w)};

        dnnl::memory::dims padding_l
                = {static_cast<dnnl::memory::dim>(params.pad_top),
                        static_cast<dnnl::memory::dim>(params.pad_left)};

        dnnl::memory::dims padding_r
                = {static_cast<dnnl::memory::dim>(params.pad_bottom),
                        static_cast<dnnl::memory::dim>(params.pad_right)};

        dnnl::memory::dims dilations
                = {static_cast<dnnl::memory::dim>(params.dilation_h - 1),
                        static_cast<dnnl::memory::dim>(params.dilation_w - 1)};

        auto src_md = dnnl::memory::desc(src_dims, src_dt, tag::nhwc);
        auto weights_md = dnnl::memory::desc(weights_dims, wei_dt, tag::any);
        auto dst_md = dnnl::memory::desc(dst_dims, dst_dt, tag::nhwc);
        dnnl::memory::desc bias_md;
        if (bias != nullptr) {
            bias_md = dnnl::memory::desc(bias_dims, bias_dt, tag::x);
        }

        // The post-op chain: eltwise ops, binary ops of a float operand
        // taken as it is, and the sum. An INT8 call's binary_add of a u8 or
        // s8 operand of the output's type (a quantized residual) becomes a
        // sum over a copy of the operand in the output, which oneDNN
        // dequantizes with the operand's scale and zero point.
        using namespace zendnnl::common;
        dnnl::primitive_attr conv_attr;
        dnnl::post_ops pops;
        std::ostringstream key;
        std::vector<std::pair<int, const conv_postop *>> binaries;
        const void *residual = nullptr;
        const auto eltwise_alg = [](post_op_type_t t, dnnl::algorithm &alg) {
            switch (t) {
                case post_op_type_t::relu:
                case post_op_type_t::leaky_relu:
                    alg = dnnl::algorithm::eltwise_relu;
                    return true;
                case post_op_type_t::clip:
                    alg = dnnl::algorithm::eltwise_clip;
                    return true;
                case post_op_type_t::elu:
                    alg = dnnl::algorithm::eltwise_elu;
                    return true;
                case post_op_type_t::gelu_tanh:
                    alg = dnnl::algorithm::eltwise_gelu_tanh;
                    return true;
                case post_op_type_t::gelu_erf:
                    alg = dnnl::algorithm::eltwise_gelu_erf;
                    return true;
                case post_op_type_t::tanh:
                    alg = dnnl::algorithm::eltwise_tanh;
                    return true;
                case post_op_type_t::sigmoid:
                    alg = dnnl::algorithm::eltwise_logistic;
                    return true;
                case post_op_type_t::swish:
                    alg = dnnl::algorithm::eltwise_swish;
                    return true;
                case post_op_type_t::hardswish:
                    alg = dnnl::algorithm::eltwise_hardswish;
                    return true;
                case post_op_type_t::hardsigmoid:
                    alg = dnnl::algorithm::eltwise_hardsigmoid;
                    return true;
                default: return false;
            }
        };
        // A sum of a nonzero zero point into a float output (dropped by
        // oneDNN's sum, or refused at primitive creation), and an INT8 chain
        // of a sum beside a quantized residual (which would become a second
        // sum over the output it overwrites), go to the reference.
        bool has_sum = false, has_residual = false;
        for (const auto &po : params.postop_) {
            if (po.po_type == post_op_type_t::sum) {
                if (!quantized_dst && po.zero_point != 0) {
                    log_info(
                            "Conv OneDNN: a sum with a zero point into a "
                            "float output; using the reference");
                    return status_t::unimplemented;
                }
                has_sum = true;
            }
            if (int8 && po.po_type == post_op_type_t::binary_add
                    && (po.dtype == data_type_t::u8
                            || po.dtype == data_type_t::s8)
                    && po.dtype == dtypes.output) {
                has_residual = true;
            }
        }
        if (has_sum && has_residual) {
            log_info(
                    "Conv OneDNN: a sum beside a quantized residual; using the "
                    "reference");
            return status_t::unimplemented;
        }
        int post_op_index = 0;
        for (const auto &po : params.postop_) {
            dnnl::algorithm alg;
            if (eltwise_alg(po.po_type, alg)) {
                float alpha = po.alpha, beta = po.beta;
                if (po.po_type == post_op_type_t::relu) { alpha = beta = 0.0f; }
                if (po.po_type == post_op_type_t::swish && alpha == 0.0f) {
                    alpha = 1.0f;
                }
                pops.append_eltwise(alg, alpha, beta);
                key << "e" << static_cast<int>(alg) << ":" << bits_of(alpha)
                    << ":" << bits_of(beta) << ";";
            } else if (po.po_type == post_op_type_t::sum) {
                pops.append_sum(po.scale, int8 ? po.zero_point : 0);
                key << "s" << bits_of(po.scale) << ":" << po.zero_point << ";";
            } else if (po.po_type == post_op_type_t::binary_add
                    || po.po_type == post_op_type_t::binary_mul) {
                const bool quantized_operand = po.dtype == data_type_t::u8
                        || po.dtype == data_type_t::s8;
                if (int8 && quantized_operand
                        && po.po_type == post_op_type_t::binary_add
                        && po.dtype == dtypes.output && residual == nullptr) {
                    residual = po.buff;
                    pops.append_sum(po.scale, po.zero_point);
                    key << "r" << bits_of(po.scale) << ":" << po.zero_point
                        << ";";
                } else if (!quantized_operand && po.scale == 1.0f
                        && po.zero_point == 0) {
                    dt bdt = dst_dt;
                    to_dnnl(po.dtype == data_type_t::none ? dtypes.output
                                                          : po.dtype,
                            bdt);
                    dnnl::memory::desc binary_md(dst_dims, bdt, tag::nhwc);
                    pops.append_binary(po.po_type == post_op_type_t::binary_add
                                    ? dnnl::algorithm::binary_add
                                    : dnnl::algorithm::binary_mul,
                            binary_md);
                    binaries.emplace_back(post_op_index, &po);
                    key << "b" << static_cast<int>(po.po_type) << ":"
                        << static_cast<int>(bdt) << ";";
                } else {
                    log_info(
                            "Conv OneDNN: a dequantized binary operand "
                            "oneDNN does not take; using the reference");
                    return status_t::unimplemented;
                }
            } else {
                log_error("Conv2D OneDNN: Unsupported post-op type: ",
                        static_cast<int>(po.po_type));
                return status_t::unimplemented;
            }
            post_op_index++;
        }
        if (pops.len() > 0) { conv_attr.set_post_ops(pops); }
        // The library's scratchpad of a primitive is its own or its
        // creating thread's (oneDNN's build and implementation decide),
        // which runs on other threads, or two at once, cannot share: a run
        // passes its thread's (thread_scratchpad).
        conv_attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);

        const conv_quantization_params_t &q = params.quant;
        const bool wei_per_oc = int8
                && conv_quant_per_channel(q.wei_scale, dims.out_channels);
        const bool has_src_zp = int8 && conv_zp_value(q.src_zp) != 0;
        const bool has_dst_zp
                = int8 && quantized_dst && conv_zp_value(q.dst_zp) != 0;
        if (int8) {
            conv_attr.set_scales_mask(DNNL_ARG_SRC, 0);
            conv_attr.set_scales_mask(DNNL_ARG_WEIGHTS, wei_per_oc ? 1 : 0);
            if (quantized_dst) { conv_attr.set_scales_mask(DNNL_ARG_DST, 0); }
            if (has_src_zp) { conv_attr.set_zero_points_mask(DNNL_ARG_SRC, 0); }
            if (has_dst_zp) { conv_attr.set_zero_points_mask(DNNL_ARG_DST, 0); }
        }

        key << "|" << dims.batch << "x" << dims.in_height << "x"
            << dims.in_width << "x" << dims.in_channels << "|"
            << dims.out_channels << "|" << dims.filter_height << "x"
            << dims.filter_width << "|" << params.stride_h << ","
            << params.stride_w << "|" << params.pad_top << ","
            << params.pad_left << "," << params.pad_bottom << ","
            << params.pad_right << "|" << params.dilation_h << ","
            << params.dilation_w << "|" << params.depthwise.groups << ","
            << params.depthwise.depth_multiplier << "|"
            << static_cast<int>(src_dt) << "," << static_cast<int>(wei_dt)
            << "," << static_cast<int>(dst_dt) << ","
            << (bias != nullptr ? static_cast<int>(bias_dt) : -1) << "|"
            << wei_per_oc << has_src_zp << has_dst_zp << quantized_dst << "|t"
            << omp_get_max_threads();

        auto entry = cached_primitive(key.str(), [&]() {
            auto pd = bias != nullptr
                    ? dnnl::convolution_forward::primitive_desc(eng,
                              dnnl::prop_kind::forward_inference,
                              dnnl::algorithm::convolution_direct, src_md,
                              weights_md, bias_md, dst_md, strides, dilations,
                              padding_l, padding_r, conv_attr)
                    : dnnl::convolution_forward::primitive_desc(eng,
                              dnnl::prop_kind::forward_inference,
                              dnnl::algorithm::convolution_direct, src_md,
                              weights_md, dst_md, strides, dilations, padding_l,
                              padding_r, conv_attr);
            auto e = std::make_shared<onednn_conv_entry>();
            e->pd = pd;
            e->prim = dnnl::convolution_forward(pd);
            e->scratchpad_md = pd.scratchpad_desc();
            e->scratchpad_bytes = e->scratchpad_md.get_size();
            return e;
        });
        const auto &conv_pd = entry->pd;

        // Create hash for blocking format
        auto hash_blocking_desc
                = [](const dnnl::memory::desc &mem_desc) -> size_t {
            size_t hash_value = 0;
            const size_t prime = 31;

            const auto strides = mem_desc.get_strides();
            for (const auto &stride : strides) {
                hash_value = hash_value * prime + std::hash<int64_t> {}(stride);
            }

            const int inner_nblks = mem_desc.get_inner_nblks();
            hash_value = hash_value * prime + std::hash<int> {}(inner_nblks);

            const auto inner_blks = mem_desc.get_inner_blks();
            const auto inner_idxs = mem_desc.get_inner_idxs();
            for (int i = 0; i < inner_nblks; ++i) {
                hash_value = hash_value * prime
                        + std::hash<int64_t> {}(inner_blks[i]);
                hash_value = hash_value * prime
                        + std::hash<int64_t> {}(inner_idxs[i]);
            }
            hash_value = hash_value * prime
                    + std::hash<size_t> {}(mem_desc.get_size());
            return hash_value;
        };

        // Create cache key
        Key_conv cache_key;
        cache_key.filter_ptr = filter;
        cache_key.in_channels = dims.in_channels;
        cache_key.out_channels = dims.out_channels;
        cache_key.filter_height = dims.filter_height;
        cache_key.filter_width = dims.filter_width;
        cache_key.dtype = !int8                   ? (src_dt == dt::f32 ? 0 : 1)
                : dtypes.input == data_type_t::u8 ? 2
                                                  : 3;
        cache_key.layout = static_cast<uint32_t>(params.weight_layout);
        cache_key.blocking_hash = hash_blocking_desc(conv_pd.weights_desc());
        cache_key.rebuilt = rebuilt_filter;

        // Reorder weights from their layout into the primitive's
        const int64_t filt_w = static_cast<int64_t>(dims.filter_width);
        auto weights_mem = dnnl::memory(conv_pd.weights_desc(), eng);

        if (params.depthwise.is_depthwise) {
            // Depthwise convolution: HWIO -> GOIHW using OneDNN reorder
            const int64_t groups
                    = static_cast<int64_t>(params.depthwise.groups);
            const int64_t dm
                    = static_cast<int64_t>(params.depthwise.depth_multiplier);

            dnnl::memory::dims hwio_strides_5d = {
                    dm, // stride for G (maps to I in HWIO)
                    static_cast<dnnl::memory::dim>(
                            1), // stride for O_per_group (maps to O in HWIO)
                    static_cast<dnnl::memory::dim>(
                            1), // stride for I_per_group (trivial, size=1)
                    filt_w * groups * dm, // stride for H
                    groups * dm // stride for W
            };

            auto weights_hwio_md
                    = dnnl::memory::desc(weights_dims, wei_dt, hwio_strides_5d);
            auto weights_hwio_mem = dnnl::memory(
                    weights_hwio_md, eng, const_cast<void *>(filter));
            reorderAndCacheWeights(cache_key, weights_hwio_mem, weights_mem,
                    eng, is_weights_const);
        } else {
            dnnl::memory::desc weights_src_md;
            if (params.weight_layout == conv_weight_layout_t::oihw) {
                weights_src_md
                        = dnnl::memory::desc(weights_dims, wei_dt, tag::oihw);
            } else if (params.weight_layout == conv_weight_layout_t::ohwi) {
                weights_src_md
                        = dnnl::memory::desc(weights_dims, wei_dt, tag::ohwi);
            } else {
                const int64_t out_ch = static_cast<int64_t>(dims.out_channels);
                const int64_t in_ch = static_cast<int64_t>(dims.in_channels);
                dnnl::memory::dims hwio_strides_4d = {
                        static_cast<dnnl::memory::dim>(
                                1), // stride for O (innermost in HWIO)
                        out_ch, // stride for I
                        filt_w * in_ch * out_ch, // stride for H
                        in_ch * out_ch // stride for W
                };
                weights_src_md = dnnl::memory::desc(
                        weights_dims, wei_dt, hwio_strides_4d);
            }
            auto weights_src_mem = dnnl::memory(
                    weights_src_md, eng, const_cast<void *>(filter));
            reorderAndCacheWeights(cache_key, weights_src_mem, weights_mem, eng,
                    is_weights_const);
        }

        // A quantized residual enters through the output, as a sum.
        const size_t dst_bytes = dst_md.get_size();
        if (residual != nullptr && residual != output) {
            std::memcpy(output, residual, dst_bytes);
        }

        auto src_mem = dnnl::memory(src_md, eng, const_cast<void *>(input));
        auto dst_mem = dnnl::memory(dst_md, eng, output);
        std::unordered_map<int, dnnl::memory> conv_args;
        conv_args.insert({DNNL_ARG_SRC, src_mem});
        conv_args.insert({DNNL_ARG_WEIGHTS, weights_mem});
        conv_args.insert({DNNL_ARG_DST, dst_mem});
        if (bias != nullptr) {
            conv_args.insert({DNNL_ARG_BIAS,
                    dnnl::memory(bias_md, eng, const_cast<void *>(bias))});
        }
        for (const auto &b : binaries) {
            dt bdt = dst_dt;
            to_dnnl(b.second->dtype == data_type_t::none ? dtypes.output
                                                         : b.second->dtype,
                    bdt);
            dnnl::memory::desc binary_md(dst_dims, bdt, tag::nhwc);
            conv_args.insert(
                    {DNNL_ARG_ATTR_MULTIPLE_POST_OP(b.first) | DNNL_ARG_SRC_1,
                            dnnl::memory(binary_md, eng, b.second->buff)});
        }

        // Scales (f32) and zero points (s32) of an INT8 call.
        std::vector<float> src_scale, wei_scale, dst_scale;
        std::vector<int32_t> src_zp, dst_zp;
        if (int8) {
            const int64_t n_wei = wei_per_oc ? dims.out_channels : 1;
            src_scale = {conv_scale_value(q.src_scale, 0)};
            wei_scale.resize(n_wei);
            for (int64_t i = 0; i < n_wei; ++i) {
                wei_scale[i] = conv_scale_value(q.wei_scale, i);
            }
            const auto f32_mem = [&](std::vector<float> &v) {
                return dnnl::memory({{static_cast<dnnl::memory::dim>(v.size())},
                                            dt::f32, tag::x},
                        eng, v.data());
            };
            const auto s32_mem = [&](std::vector<int32_t> &v) {
                return dnnl::memory({{1}, dt::s32, tag::x}, eng, v.data());
            };
            conv_args.insert(
                    {DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, f32_mem(src_scale)});
            conv_args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS,
                    f32_mem(wei_scale)});
            if (quantized_dst) {
                dst_scale = {conv_scale_value(q.dst_scale, 0)};
                conv_args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_DST,
                        f32_mem(dst_scale)});
            }
            if (has_src_zp) {
                src_zp = {conv_zp_value(q.src_zp)};
                conv_args.insert({DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_SRC,
                        s32_mem(src_zp)});
            }
            if (has_dst_zp) {
                dst_zp = {conv_zp_value(q.dst_zp)};
                conv_args.insert({DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_DST,
                        s32_mem(dst_zp)});
            }
        }

        if (entry->scratchpad_bytes > 0) {
            thread_scratchpad_t *sp = thread_scratchpad();
            conv_args.insert({DNNL_ARG_SCRATCHPAD,
                    sp != nullptr ? sp->get(entry->scratchpad_md,
                                            entry->scratchpad_bytes, eng)
                                  : dnnl::memory(entry->scratchpad_md, eng)});
        }
        entry->prim.execute(strm, conv_args);
        strm.wait();

        apilog_info("Conv OneDNN: Execution completed successfully");
        return status_t::success;

    } catch (const dnnl::error &e) {
        log_error("Conv OneDNN error: ", e.what(), " (status: ", e.status, ")");
        return status_t::failure;
    } catch (const std::exception &e) {
        log_error("Conv OneDNN exception: ", e.what());
        return status_t::failure;
    }
}

void clear_onednn_conv_caches() {
    {
        weight_cache_t &wc = weight_cache();
        std::lock_guard<std::mutex> lock(wc.m);
        wc.cache.clear();
    }
    {
        primitive_cache_t &c = primitive_cache();
        std::lock_guard<std::mutex> lock(c.m);
        c.entries.clear();
    }
    if (thread_scratchpad_t *sp = thread_scratchpad()) sp->release();
}

size_t conv_onednn_thread_scratchpad_bytes() {
    const thread_scratchpad_t *sp = thread_scratchpad();
    return sp != nullptr ? sp->bytes() : 0;
}

#else

status_t conv_onednn_wrapper(const void *input, const void *filter,
        const void *bias, void *output, const bool is_weights_const,
        conv_params &params, bool rebuilt_filter) {
    log_error(
            "Conv: OneDNN backend not available (ZENDNNL_DEPENDS_ONEDNN not "
            "defined)");
    return status_t::failure;
}

#endif

} // namespace conv
} // namespace lowoha
} // namespace zendnnl
