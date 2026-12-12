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

#include "lowoha_operators/conv/conv_native/native_conv.hpp"

#include <algorithm>
#include <atomic>
#include <memory>
#include <omp.h>
#include <vector>
#include "common/bfloat16.hpp"
#include "common/zendnnl_compat.hpp"
#include "lowoha_operators/conv/conv_native/common/conv_native_epilogue.hpp"
#include "lowoha_operators/conv/conv_native/common/conv_native_families.hpp"
#include "lowoha_operators/conv/conv_native/common/conv_native_pack.hpp"
#include "lowoha_operators/conv/conv_native/families/bf16/bf16_call.hpp"
#include "lowoha_operators/conv/conv_native/families/int8/int8_call.hpp"
#include "lowoha_operators/conv/conv_native/kernel/conv_native_kernels.hpp"
#include "lowoha_operators/conv/conv_native/looper/conv_native_looper.hpp"
#include "lowoha_operators/conv/conv_native/planner/conv_native_planner.hpp"
#include "lowoha_operators/conv/lowoha_conv_utils.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/int8/native_int8_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

namespace {

/// The calling thread's native runs, which only tests read: per thread, so
/// that concurrent calls share no line for it.
thread_local uint64_t t_native_runs = 0;

/// The calling thread's epilogue, its op list kept between calls; reached
/// through a trivially destructible pointer, freed by an owner at the
/// thread's exit (a call from an exit hook takes a new one).
thread_local conv_epilogue_t *t_epilogue = nullptr;

struct epilogue_owner_t {
    ~epilogue_owner_t() {
        delete t_epilogue;
        t_epilogue = nullptr;
    }
};

conv_epilogue_t &thread_epilogue() {
    static thread_local epilogue_owner_t owner;
    (void)owner;
    if (t_epilogue == nullptr) t_epilogue = new conv_epilogue_t;
    return *t_epilogue;
}

/// The type of the input the kernels read: the one an f32 input is quantized
/// to, else the input's.
data_type_t kernel_input_dt(const conv_params &params) {
    return conv_quantizes_input(params) ? params.quant.src_dt
                                        : params.dtypes.input;
}

/// The call's steps of each family, its module's row; indexed by
/// conv_family_t.
constexpr conv_family_call_t kFamilyCalls[]
        = {conv_bf16_call(), conv_int8_call()};

constexpr bool calls_in_order() {
    if (std::size(kFamilyCalls) != kConvFamilyCount) return false;
    for (size_t i = 0; i < std::size(kFamilyCalls); ++i)
        if (static_cast<size_t>(kFamilyCalls[i].family) != i
                || kFamilyCalls[i].bias_dt == nullptr
                || (kFamilyCalls[i].quantization != nullptr)
                        != conv_family(kFamilyCalls[i].family).src_zp)
            return false;
    return true;
}
static_assert(calls_in_order(),
        "a call row per family, in the families' order, quantizing where the "
        "family takes a zero point");

/// The family of params' types: the family whose kernels read the input
/// (the type an f32 input is quantized to) over the filter's type.
bool family_of(const conv_params &params, conv_family_t &f) {
    return conv_family_of(kernel_input_dt(params), params.dtypes.filter, f);
}

/// Why no packed filter serves params' filter, whatever the call around it;
/// nullptr when one does.
const char *filter_refusal(const conv_params &params, conv_family_t family,
        const conv_pack_geom_t &g) {
    if (params.depthwise.groups != 1 || params.depthwise.is_depthwise)
        return "a grouped or depthwise convolution";
    if (g.fold_kw && params.dilation_w != 1)
        return "a filter of few input channels with a width dilation";
    const conv_family_desc_t &fam = conv_family(family);
    if (fam.max_k > 0 && g.taps * g.k_tap > fam.max_k) return fam.max_k_refusal;
    return nullptr;
}

/// Why the native convolution does not take the call; nullptr when it does.
const char *refusal(const conv_params &params, conv_family_t family,
        const conv_pack_geom_t &g) {
    const conv_dims_t &d = params.dims;
    const auto &hw = matmul::native::native_hw();
    const conv_family_desc_t &fam = conv_family(family);
    if (!hw.base_isa) return "no AVX-512 F / BW / VL / DQ or FMA";
    if (fam.isa.flag != nullptr && !(hw.uarch.*fam.isa.flag))
        return fam.isa.refusal;
    if (!conv_family_offered(family, hw))
        return "no engine that runs the family's kernels";
    if (const char *why = filter_refusal(params, family, g)) return why;
    if (params.stride_h < 1 || params.stride_w < 1 || params.dilation_h < 1
            || params.dilation_w < 1)
        return "a stride or dilation below 1";
    if (d.batch < 1 || d.out_height < 1 || d.out_width < 1)
        return "an empty output";
    const data_type_t out = params.dtypes.output;
    const conv_route_desc_t &route = conv_route(conv_route_of(family));
    if (route.dst_refusal != nullptr
            && (route.dst_types & conv_type_bit(out)) == 0)
        return route.dst_refusal;
    if (fam.src_zp) {
        const int32_t zp = conv_zp_value(params.quant.src_zp);
        const bool s8 = kernel_input_dt(params) == data_type_t::s8;
        if (zp < (s8 ? -128 : 0) || zp > (s8 ? 127 : 255))
            return "an input zero point outside the input type";
    }
    // The finishes add an output's zero point in 32 bits before they clamp.
    if (out == data_type_t::u8 || out == data_type_t::s8) {
        const int32_t zp = conv_zp_value(params.quant.dst_zp);
        const bool s8 = out == data_type_t::s8;
        if (zp < (s8 ? -128 : 0) || zp > (s8 ? 127 : 255))
            return "an output zero point outside the output type";
    }
    const int64_t elems = static_cast<int64_t>(
            d.batch * d.out_height * d.out_width * d.out_channels);
    for (const conv_postop &po : params.postop_) {
        if (!conv_epilogue_takes(po.po_type)) return "an unsupported post-op";
        if (po.po_type != post_op_type_t::binary_add
                && po.po_type != post_op_type_t::binary_mul)
            continue;
        int64_t n = 1;
        for (int64_t v : po.dims)
            n *= v;
        if (!po.dims.empty() && n != elems)
            return "a binary operand other than the whole output";
    }
    return nullptr;
}

/// params' post-ops, appended to e's.
void append_postops(const conv_params &params, conv_epilogue_t &e) {
    for (const conv_postop &po : params.postop_)
        e.ops.push_back({po.po_type, po.alpha, po.beta, po.buff, po.dtype,
                po.scale, po.zero_point});
}

/// The planner's problem of params, of family and packed geometry g, on
/// threads threads; fuses: whether conv_fuse_epilogue takes its post-ops.
conv_problem_t make_problem(const conv_params &params, conv_family_t family,
        const conv_pack_geom_t &g, int threads, bool fuses) {
    const conv_dims_t &d = params.dims;
    conv_problem_t p;
    p.family = family;
    p.src_signed = kernel_input_dt(params) == data_type_t::s8;
    p.dst_dt = params.dtypes.output;
    p.n = static_cast<int64_t>(d.batch);
    p.ih = static_cast<int64_t>(d.in_height);
    p.iw = static_cast<int64_t>(d.in_width);
    p.ic = static_cast<int64_t>(d.in_channels);
    p.oh = static_cast<int64_t>(d.out_height);
    p.ow = static_cast<int64_t>(d.out_width);
    p.oc = static_cast<int64_t>(d.out_channels);
    p.kh = static_cast<int64_t>(d.filter_height);
    p.kw = static_cast<int64_t>(d.filter_width);
    p.sh = params.stride_h;
    p.sw = params.stride_w;
    p.dh = params.dilation_h;
    p.dw = params.dilation_w;
    p.pt = params.pad_top;
    p.pl = params.pad_left;
    p.pb = params.pad_bottom;
    p.pr = params.pad_right;
    p.fold_kw = g.fold_kw;
    p.ic_pad = g.ic_pad;
    p.threads = threads;
    // The bytes the call reads (an f32 input it quantizes is read as f32;
    // an operand of no type at the type conv_direct gives it; a sum reads
    // the output, which the planner counts already).
    p.src_bytes = static_cast<int64_t>(common::size_of(params.dtypes.input));
    for (const conv_postop &po : params.postop_)
        if (po.po_type == post_op_type_t::binary_add
                || po.po_type == post_op_type_t::binary_mul)
            p.operand_bytes += static_cast<int64_t>(
                    common::size_of(conv_operand_dt(params, po)));
    p.fuses = fuses;
    return p;
}

constexpr const char *kDamagedImage
        = "conv native: the filter's buffer holds a packed filter the call "
          "cannot read (another filter's, one overwritten in part, one packed "
          "from another raw layout, or one past the buffer the call states): "
          "give it its raw filter again, describe it in the layout it was "
          "packed from, or state the buffer's capacity";

/// The bytes of params' filter in its raw layout: dense, grouped ([G][KH]
/// [KW][IC / G][OC / G]) or depthwise ([KH][KW][IC][OC / IC]).
int64_t raw_filter_bytes(const conv_params &params) {
    const conv_dims_t &d = params.dims;
    const int64_t groups = params.depthwise.is_depthwise
            ? static_cast<int64_t>(d.in_channels)
            : std::max<int64_t>(params.depthwise.groups, 1);
    return static_cast<int64_t>(d.filter_height) * d.filter_width
            * (static_cast<int64_t>(d.in_channels) / groups) * d.out_channels
            * static_cast<int64_t>(common::size_of(params.dtypes.filter));
}

/// The packed filter of a call on a natively packed filter (weight_layout
/// native): a prepacked filter, or an image a call wrote in place, read by
/// its digest as in a raw layout. Out of line, off the raw filters' path.
ZENDNNL_NOINLINE status_t acquire_native_layout(const void *filter,
        const conv_pack_geom_t &g, conv_packed_view_t &view) {
    if (conv_image_at(filter, static_cast<size_t>(g.total_bytes()), g,
                conv_weight_layout_t::native, view)
            != conv_image_t::image) {
        log_error(
                "conv native: the filter is not a packed filter of the "
                "call's types and dims, or its packed lines changed");
        return status_t::failure;
    }
    return status_t::success;
}

/// The packed filter of the call: params' prepacked buffer; an image a call
/// wrote in the filter's own buffer (conv_native_inplace.hpp), which serves
/// every later call on it at every mode; the filter rewritten in place to
/// its image (a constant filter at weight cache mode 2 whose buffer,
/// wei_buffer_capacity_bytes, holds the image); the cache's (a constant
/// filter at mode 1, or at 2 where the buffer does not hold the image); or a
/// pack of its own. view points into it.
status_t acquire_filter(const void *filter, bool is_weights_const,
        const conv_params &params, const conv_pack_geom_t &g, int threads,
        conv_packed_view_t &view,
        std::shared_ptr<const conv_packed_buffer_t> &held) {
    if (params.weight_layout == conv_weight_layout_t::native)
        return acquire_native_layout(filter, g, view);
    const int64_t raw = conv_filter_bytes(g);
    const size_t buffer = std::max(
            static_cast<size_t>(raw), params.wei_buffer_capacity_bytes);
    const bool holds_image = buffer >= static_cast<size_t>(g.total_bytes());
    const int32_t mode
            = is_weights_const ? conv_effective_weight_cache_type(params) : 0;
    // A cached copy: its lookup reads sampled raw words, under a raw read
    // that keeps a rewrite off them. A rewrite drops the filter's copies, so
    // one found is the raw filter's; for a buffer that cannot hold an image,
    // it is looked for before the records are.
    const auto cached = [&] {
        const conv_raw_read_t read(filter, raw);
        held = conv_cached_find(filter, params.weight_layout, g);
        if (held == nullptr) return false;
        view.g = g;
        view.base = held->data + kConvPackHeaderBytes;
        return true;
    };
    if (mode >= 1 && !holds_image && cached()) return status_t::success;
    switch (conv_image_at(filter, buffer, g, params.weight_layout, view)) {
        case conv_image_t::image: return status_t::success;
        case conv_image_t::damaged:
            log_error(kDamagedImage);
            return status_t::failure;
        case conv_image_t::raw: break;
    }
    if (mode >= 2 && holds_image) {
        switch (conv_rewrite_in_place(const_cast<void *>(filter),
                params.weight_layout, g, threads, view)) {
            case conv_rewrite_t::written:
            case conv_rewrite_t::found: return status_t::success;
            case conv_rewrite_t::refused: return status_t::failure;
            case conv_rewrite_t::none: break;
        }
    }
    if (mode >= 1 && holds_image && cached()) return status_t::success;
    // The raw bytes, held from rewrites while they are packed.
    conv_raw_hold_t hold(filter, raw, buffer, &g, params.weight_layout);
    switch (hold.state()) {
        case conv_image_t::image: view = hold.view(); return status_t::success;
        case conv_image_t::damaged:
            log_error(kDamagedImage);
            return status_t::failure;
        case conv_image_t::raw: break;
    }
    if (hold.refusal() != nullptr) {
        log_error("conv native: ", hold.refusal());
        return status_t::failure;
    }
    if (mode >= 1) {
        held = conv_cached_pack(filter, params.weight_layout, g, threads);
    } else {
        std::shared_ptr<conv_packed_buffer_t> buf = conv_alloc_packed(g);
        if (buf != nullptr)
            conv_pack_filter(
                    filter, params.weight_layout, g, buf->data, threads);
        held = buf;
    }
    if (held == nullptr) {
        log_error("conv native: cannot allocate the packed filter");
        return status_t::failure;
    }
    view.g = g;
    view.base = held->data + kConvPackHeaderBytes;
    return status_t::success;
}

} // namespace

status_t native_conv(const void *input, const void *filter, const void *bias,
        void *output, bool is_weights_const, const conv_params &params) {
    const conv_dims_t &d = params.dims;
    conv_family_t family;
    if (!family_of(params, family)) {
        apilog_info(
                "conv native: declined: types other than bf16, or u8 / s8 "
                "(or f32 it quantizes) over s8");
        return status_t::unimplemented;
    }
    conv_pack_geom_t g;
    if (!conv_pack_geom(family, static_cast<int64_t>(d.in_channels),
                static_cast<int64_t>(d.out_channels),
                static_cast<int64_t>(d.filter_height),
                static_cast<int64_t>(d.filter_width), g)) {
        apilog_info("conv native: declined: no packed filter of these dims");
        return status_t::unimplemented;
    }
    if (const char *why = refusal(params, family, g)) {
        apilog_info("conv native: declined: ", why);
        return status_t::unimplemented;
    }
    const int threads = conv_threads(params);

    conv_packed_view_t view;
    std::shared_ptr<const conv_packed_buffer_t> held;
    const status_t got = acquire_filter(
            filter, is_weights_const, params, g, threads, view, held);
    if (got != status_t::success) return got;

    const conv_family_call_t &calls = kFamilyCalls[static_cast<size_t>(family)];
    const int64_t oc = static_cast<int64_t>(d.out_channels);
    conv_exec_args_t args;
    args.src = input;
    args.w = view;

    conv_epilogue_t &epi = thread_epilogue();
    epi = conv_epilogue_t {std::move(epi.ops)};
    epi.ops.clear();
    epi.dst = output;
    epi.dst_dt = params.dtypes.output;
    epi.ld = oc;
    if (epi.dst_dt == data_type_t::u8 || epi.dst_dt == data_type_t::s8) {
        epi.inv_scale = static_cast<float>(
                1.0 / conv_scale_value(params.quant.dst_scale, 0));
        epi.zp = conv_zp_value(params.quant.dst_zp);
    }
    append_postops(params, epi);
    args.epi = &epi;

    // fused is read only where the plan's kernel fuses it (fuse below).
    conv_fused_epi_t fused;
    const bool fusable = conv_fuse_epilogue(epi, fused);
    const conv_problem_t p = make_problem(params, family, g, threads, fusable);
    bool created = false;
    const conv_plan_t plan = conv_native_plan(p, &created);
    if (created) log_info(conv_native_plan_line(p, plan));

    // The per-channel factors, which the threads compute for their blocks.
    const bool fuse = plan.kernel == conv_kernel_kind_t::brgemm && fusable;
    fused.stream = plan.stream;
    conv_channels_t &ch = args.ch;
    if (fuse) conv_fold_factors(fused, ch.inv, ch.shift);
    if (calls.quantization != nullptr) calls.quantization(params, args);
    ch.kernel_bias = bias != nullptr || fuse;
    if (bias != nullptr) {
        data_type_t bdt = params.dtypes.bias;
        if (bdt == data_type_t::none) bdt = calls.bias_dt(params);
        ch.bias = bias;
        ch.bias_dt = bdt;
    }
    if (fuse) {
        conv_fold_chain(fused);
        args.fused = &fused;
    }
    // quantize_per_tensor's 1 / scale, rounded to f32.
    const auto inv_scale = [&args] {
        return static_cast<float>(1.0 / static_cast<double>(args.src_scale));
    };
    switch (conv_a_prep(conv_quantizes_input(params), plan.staged)) {
        case conv_a_prep_t::none:
        case conv_a_prep_t::stage: break;
        case conv_a_prep_t::quantize_stage:
            args.src_f32 = true;
            args.src_inv_scale = inv_scale();
            break;
        case conv_a_prep_t::quantize: {
            const float inv = inv_scale();
            const int64_t pixels
                    = static_cast<int64_t>(d.batch * d.in_height * d.in_width);
            const int ic = static_cast<int>(d.in_channels);
            auto *q = static_cast<uint8_t *>(
                    conv_kept_buffer(conv_kept_t::quantized_input,
                            static_cast<size_t>(pixels * ic)));
            if (q == nullptr) {
                log_error("conv native: cannot allocate the quantized input");
                return status_t::failure;
            }
            const float *x = static_cast<const float *>(input);
            const int32_t zp = args.src_zp;
            const bool sgn = p.src_signed;
#pragma omp parallel num_threads(threads)
            {
                const int64_t T = omp_get_num_threads();
                const int64_t t = omp_get_thread_num();
                const int64_t x0 = pixels * t / T, x1 = pixels * (t + 1) / T;
                conv_quantize_pixels(x + x0 * ic, x1 - x0, ic, ic, q + x0 * ic,
                        inv, zp, sgn);
            }
            args.src = q;
            break;
        }
    }
    const status_t ran = conv_native_execute(p, plan, args);
    if (ran == status_t::success) ++t_native_runs;
    return ran;
}

uint64_t native_conv_runs() {
    return t_native_runs;
}

std::string native_plan_line(const conv_params &params) {
    conv_family_t family;
    conv_pack_geom_t g;
    const conv_dims_t &d = params.dims;
    if (!family_of(params, family)
            || !conv_pack_geom(family, static_cast<int64_t>(d.in_channels),
                    static_cast<int64_t>(d.out_channels),
                    static_cast<int64_t>(d.filter_height),
                    static_cast<int64_t>(d.filter_width), g))
        return "";
    if (const char *why = refusal(params, family, g))
        return std::string("[CONV.NATIVE] declined: ") + why;
    const int threads = conv_threads(params);
    conv_epilogue_t chain;
    append_postops(params, chain);
    conv_fused_epi_t fused;
    const conv_problem_t p = make_problem(
            params, family, g, threads, conv_fuse_epilogue(chain, fused));
    return conv_native_plan_line(p, conv_native_plan(p));
}

size_t native_packed_bytes(const conv_params &params) {
    conv_family_t family;
    conv_pack_geom_t g;
    const conv_dims_t &d = params.dims;
    if (!family_of(params, family)
            || !conv_pack_geom(family, static_cast<int64_t>(d.in_channels),
                    static_cast<int64_t>(d.out_channels),
                    static_cast<int64_t>(d.filter_height),
                    static_cast<int64_t>(d.filter_width), g)
            || filter_refusal(params, family, g) != nullptr)
        return 0;
    return static_cast<size_t>(g.total_bytes());
}

status_t native_prepack(
        const void *filter, void *dst, const conv_params &params) {
    conv_family_t family;
    conv_pack_geom_t g;
    const conv_dims_t &d = params.dims;
    if (filter == nullptr || dst == nullptr
            || params.weight_layout == conv_weight_layout_t::native
            || !family_of(params, family)
            || !conv_pack_geom(family, static_cast<int64_t>(d.in_channels),
                    static_cast<int64_t>(d.out_channels),
                    static_cast<int64_t>(d.filter_height),
                    static_cast<int64_t>(d.filter_width), g)
            || filter_refusal(params, family, g) != nullptr)
        return status_t::failure;
    const int threads = conv_threads(params);
    // The raw bytes, held from a rewrite in place while they are packed; a
    // rewrite that came first left its image, copied as a prepacked filter.
    const int64_t bytes = conv_filter_bytes(g);
    const size_t buffer = std::max(
            static_cast<size_t>(bytes), params.wei_buffer_capacity_bytes);
    conv_raw_hold_t hold(filter, bytes, buffer, &g, params.weight_layout);
    switch (hold.state()) {
        case conv_image_t::image: {
            std::memcpy(dst, filter, static_cast<size_t>(g.total_bytes()));
            conv_pack_header_t h;
            std::memcpy(&h, dst, sizeof(h));
            h.origin = 0;
            h.digest = 0;
            std::memcpy(dst, &h, sizeof(h));
            return status_t::success;
        }
        case conv_image_t::damaged:
            log_error(kDamagedImage);
            return status_t::failure;
        case conv_image_t::raw: break;
    }
    if (hold.refusal() != nullptr) {
        log_error("conv native: ", hold.refusal());
        return status_t::failure;
    }
    conv_pack_filter(filter, params.weight_layout, g, dst, threads);
    return status_t::success;
}

void native_cache_clear() {
    conv_native_cache_clear();
}

void conv_raw_filter_t::free_t::operator()(void *p) const {
    zendnnl_aligned_free(p);
}

status_t native_raw_filter(const conv_params &params, const void *filter,
        bool keep, conv_raw_filter_t &raw) {
    raw.filter = filter;
    conv_family_t family;
    conv_pack_geom_t g;
    const conv_dims_t &d = params.dims;
    if (filter == nullptr
            || params.weight_layout == conv_weight_layout_t::native)
        return status_t::success;
    // No call rewrites a grouped filter, or one of no packed layout, in
    // place: its bytes are held from the rewrites of other calls' buffers,
    // and a packed filter in them is not its own.
    if (params.depthwise.groups != 1 || params.depthwise.is_depthwise
            || !family_of(params, family)
            || !conv_pack_geom(family, static_cast<int64_t>(d.in_channels),
                    static_cast<int64_t>(d.out_channels),
                    static_cast<int64_t>(d.filter_height),
                    static_cast<int64_t>(d.filter_width), g)) {
        const int64_t bytes = raw_filter_bytes(params);
        raw.hold.emplace(filter, bytes, static_cast<size_t>(bytes), nullptr,
                params.weight_layout);
        if (raw.hold->state() == conv_image_t::damaged) {
            log_error(kDamagedImage);
            return status_t::failure;
        }
        if (raw.hold->refusal() != nullptr) {
            log_error("conv: ", raw.hold->refusal());
            return status_t::failure;
        }
        return status_t::success;
    }
    const int64_t bytes = conv_filter_bytes(g);
    const size_t buffer = std::max(
            static_cast<size_t>(bytes), params.wei_buffer_capacity_bytes);
    conv_packed_view_t view;
    conv_image_t at
            = conv_image_at(filter, buffer, g, params.weight_layout, view);
    if (at == conv_image_t::raw) {
        raw.hold.emplace(filter, bytes, buffer, &g, params.weight_layout);
        if (raw.hold->refusal() != nullptr) {
            log_error("conv: ", raw.hold->refusal());
            return status_t::failure;
        }
        at = raw.hold->state();
        if (at == conv_image_t::raw) return status_t::success;
        view = raw.hold->view();
        raw.hold.reset();
    }
    if (at == conv_image_t::damaged) {
        log_error(kDamagedImage);
        return status_t::failure;
    }
    const int threads = conv_threads(params);
    raw.rebuilt = true;
    // An image written in place has a digest, which tells a later one at
    // the address apart; one conv_native_prepack wrote is rebuilt per call.
    conv_pack_header_t h;
    std::memcpy(&h, filter, sizeof(h));
    conv_weight_layout_t from;
    if (keep && conv_inplace_origin_of(h.origin, from)) {
        raw.kept = conv_cached_unpack(
                filter, view, params.weight_layout, threads);
        if (raw.kept != nullptr) {
            raw.filter = raw.kept.get();
            return status_t::success;
        }
    }
    void *buf = zendnnl_aligned_alloc(
            64, static_cast<size_t>((bytes + 63) / 64 * 64));
    if (buf == nullptr) {
        log_error(
                "conv: cannot allocate the raw filter rebuilt from a "
                "filter packed in place");
        return status_t::failure;
    }
    raw.owned.reset(buf);
    conv_unpack_filter(view, params.weight_layout, buf, threads);
    raw.filter = buf;
    return status_t::success;
}

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl
