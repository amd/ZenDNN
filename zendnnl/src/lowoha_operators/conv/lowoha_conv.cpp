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

#include "lowoha_conv.hpp"
#include <atomic>
#include <cmath>
#include <memory>
#include <thread>
#include <vector>
#include "lowoha_operators/common/omp_thread_control.hpp"
#include "lowoha_operators/conv/conv_native/common/conv_native_pack.hpp"
#include "lowoha_operators/conv/conv_native/native_conv.hpp"
#include "lowoha_operators/conv/onednn_kernel.hpp"
#include "lowoha_operators/conv/reference_kernel.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {

#if ZENDNNL_DEPENDS_ONEDNN
namespace {
thread_local uint64_t t_onednn_runs = 0;
thread_local uint64_t t_onednn_refusals = 0;
} // namespace

uint64_t conv_onednn_runs() {
    return t_onednn_runs;
}

uint64_t conv_onednn_refusals() {
    return t_onednn_refusals;
}
#endif

namespace {

/// The algorithms other than the native one, on the raw filter
/// native_raw_filter gave.
status_t other_kernels(const void *input, const void *filter, const void *bias,
        void *output, const bool weights_const, conv_params &params,
        bool rebuilt_filter = false) {
    // The other kernels take the u8 or s8 input an f32 one quantizes to, on
    // a copy of params: the caller's keep describing its f32 input.
    if (conv_quantizes_input(params)) {
        const conv_dims_t &d = params.dims;
        auto *buf = static_cast<uint8_t *>(native::conv_kept_buffer(
                native::conv_kept_t::wrapper_quantized_input,
                static_cast<size_t>(
                        d.batch * d.in_height * d.in_width * d.in_channels)));
        if (buf == nullptr) {
            log_error("Conv: cannot allocate the quantized input");
            return status_t::failure;
        }
        conv_params quantized = params;
        const void *q = conv_quantize_input(input, quantized, buf);
        const status_t status = other_kernels(q, filter, bias, output,
                weights_const, quantized, rebuilt_filter);
        params.algo = quantized.algo;
        return status;
    }

#if ZENDNNL_DEPENDS_ONEDNN
    // Handle OneDNN implementation (when available)
    if (params.algo == conv_algo_t::onednn
            || params.algo == conv_algo_t::onednn_blocked) {
        log_info("Using OneDNN kernel for Conv");
        status_t status = conv_onednn_wrapper(input, filter, bias, output,
                weights_const, params, rebuilt_filter);
        if (status == status_t::success) ++t_onednn_runs;
        if (status == status_t::unimplemented) ++t_onednn_refusals;
        if (status != status_t::success) {
            if (status != status_t::unimplemented) {
                log_error("Conv: OneDNN kernel execution failed");
            }
            // Fallback to reference implementation
            log_info("Conv: Falling back to reference implementation");
            params.algo = conv_algo_t::reference;
            return conv_reference_wrapper(
                    input, filter, bias, output, weights_const, params);
        }
        return status;
    }
#else
    if (params.algo == conv_algo_t::reference) {
        log_info("Using Reference kernel for Conv");
        status_t status = conv_reference_wrapper(
                input, filter, bias, output, weights_const, params);
        if (status != status_t::success) {
            log_error("Conv: Reference kernel execution failed");
        }
        return status;
    }
#endif

    // If we reach here, no backend was explicitly selected or available
    // Use reference as universal fallback
    log_info("Conv: Using reference implementation as fallback");
    params.algo = conv_algo_t::reference;
    return conv_reference_wrapper(
            input, filter, bias, output, weights_const, params);
}

} // namespace

status_t conv_kernel_wrapper(const void *input, const void *filter,
        const void *bias, void *output, const bool is_weights_const,
        conv_params &params) {

    if (params.algo == conv_algo_t::native_direct) {
        const status_t status = native::native_conv(
                input, filter, bias, output, is_weights_const, params);
        if (status == status_t::success) { return status; }
        if (params.weight_layout == conv_weight_layout_t::native) {
            log_error(
                    "Conv: the native direct convolution refused a call "
                    "over a natively packed filter");
            return status;
        }
        // The native direct convolution hands the calls it refuses to the
        // reference.
        params.algo = conv_algo_t::reference;
    }

    // The other kernels read the raw filter: a filter's buffer that a native
    // call rewrote in place gives them its raw filter rebuilt out of the
    // image, and a raw filter's bytes are held from such a rewrite while
    // they read them. A constant filter, and the raw filter rebuilt out of
    // its image, are cached at the call's weight cache mode.
    const bool keep
            = is_weights_const && conv_effective_weight_cache_type(params) >= 1;
    native::conv_raw_filter_t raw;
    const status_t got = native::native_raw_filter(params, filter, keep, raw);
    if (got != status_t::success) return got;
    return other_kernels(input, raw.filter, bias, output,
            keep && (!raw.rebuilt || raw.kept != nullptr), params,
            raw.kept != nullptr);
}

status_t conv_direct(const void *input, const void *filter, const void *bias,
        void *output, const bool is_weights_const, conv_params &params) {
    const conv_dims_t &dims = params.dims;
    // The call resolves its algorithm, and the one that runs, in params; the
    // caller finds its own choice there again, so that a call of none stays
    // one of none whatever ran.
    struct algo_restore_t {
        conv_params &p;
        const conv_algo_t algo;
        ~algo_restore_t() { p.algo = algo; }
    } restore {params, params.algo};

    // Create profiler instance for timing
    zendnnl::profile::profiler_t profiler;
    bool is_profile = is_profile_enabled();
    if (is_profile) { profiler.tbp_start(); }

    // Validate inputs
    if (validate_conv_inputs(input, filter, output, params)
            != status_t::success) {
        return status_t::failure;
    }

    // Additional validation for depthwise convolution
    if (params.depthwise.is_depthwise) {
        if (validate_depthwise_params(params) != status_t::success) {
            return status_t::failure;
        }
    }

    // A float filter or output of no type takes the input's.
    conv_data_types &dtypes = params.dtypes;
    if (!conv_is_int8(dtypes)) {
        if (dtypes.filter == data_type_t::none) {
            dtypes.filter = dtypes.input;
        }
        if (dtypes.output == data_type_t::none) {
            dtypes.output = dtypes.input;
        }
    }
    // Omitted types, resolved once for every algorithm: a binary operand is
    // of the input's type in a float convolution (as before INT8 support)
    // and of the output's in an INT8 one; a bias is f32 in an INT8
    // convolution and of the input's type in a float one. Post-ops of no
    // type are dropped, and a hardswish or hardsigmoid of alpha 0 or NaN is
    // the standard one, alpha 1 / 6 and beta 1 / 2.
    const bool int8 = conv_is_int8(dtypes) || conv_quantizes_input(params);
    for (conv_postop &po : params.postop_) {
        if (po.po_type == post_op_type_t::binary_add
                || po.po_type == post_op_type_t::binary_mul) {
            po.dtype = conv_operand_dt(params, po);
        }
        if ((po.po_type == post_op_type_t::hardswish
                    || po.po_type == post_op_type_t::hardsigmoid)
                && (po.alpha == 0.0f || std::isnan(po.alpha))) {
            po.alpha = 1.0f / 6.0f;
            po.beta = 0.5f;
        }
    }
    params.postop_.erase(
            std::remove_if(params.postop_.begin(), params.postop_.end(),
                    [](const conv_postop &po) {
        return po.po_type == post_op_type_t::none;
    }),
            params.postop_.end());
    if (bias != nullptr && dtypes.bias == data_type_t::none) {
        dtypes.bias = int8 ? data_type_t::f32 : dtypes.input;
    }
    if (params.algo == conv_algo_t::none) { params.algo = conv_default_algo(); }
    if (validate_conv_types(params) != status_t::success) {
        return status_t::failure;
    }

    // Log API call; the line is built only for an enabled log.
    std::string call_info;
    if (apilog_info_enabled() || is_profile) {
        std::ostringstream ss;
        ss << "LOWOHA conv_direct";
        if (params.depthwise.is_depthwise) { ss << " (DEPTHWISE)"; }
        ss << ": batch=" << dims.batch << ", in_h=" << dims.in_height
           << ", in_w=" << dims.in_width << ", in_c=" << dims.in_channels
           << ", out_h=" << dims.out_height << ", out_w=" << dims.out_width
           << ", out_c=" << dims.out_channels
           << ", filter_h=" << dims.filter_height
           << ", filter_w=" << dims.filter_width
           << ", stride_h=" << params.stride_h
           << ", stride_w=" << params.stride_w << ", pad_t=" << params.pad_top
           << ", pad_l=" << params.pad_left << ", pad_b=" << params.pad_bottom
           << ", pad_r=" << params.pad_right
           << ", dilation_h=" << params.dilation_h
           << ", dilation_w=" << params.dilation_w;
        // Print post-ops list
        ss << ", post_ops=[";
        for (size_t i = 0; i < params.postop_.size(); ++i) {
            if (i > 0) ss << ",";
            switch (params.postop_[i].po_type) {
                case zendnnl::common::post_op_type_t::none: ss << "none"; break;
                case zendnnl::common::post_op_type_t::elu: ss << "elu"; break;
                case zendnnl::common::post_op_type_t::relu: ss << "relu"; break;
                case zendnnl::common::post_op_type_t::leaky_relu:
                    ss << "leaky_relu";
                    break;
                case zendnnl::common::post_op_type_t::gelu_tanh:
                    ss << "gelu_tanh";
                    break;
                case zendnnl::common::post_op_type_t::gelu_erf:
                    ss << "gelu_erf";
                    break;
                case zendnnl::common::post_op_type_t::sigmoid:
                    ss << "sigmoid";
                    break;
                case zendnnl::common::post_op_type_t::swish:
                    ss << "swish";
                    break;
                case zendnnl::common::post_op_type_t::tanh: ss << "tanh"; break;
                case zendnnl::common::post_op_type_t::softmax:
                    ss << "softmax";
                    break;
                case zendnnl::common::post_op_type_t::pooling:
                    ss << "pooling";
                    break;
                case zendnnl::common::post_op_type_t::square:
                    ss << "square";
                    break;
                case zendnnl::common::post_op_type_t::abs: ss << "abs"; break;
                case zendnnl::common::post_op_type_t::sqrt: ss << "sqrt"; break;
                case zendnnl::common::post_op_type_t::exp: ss << "exp"; break;
                case zendnnl::common::post_op_type_t::log: ss << "log"; break;
                case zendnnl::common::post_op_type_t::clip: ss << "clip"; break;
                case zendnnl::common::post_op_type_t::binary_add:
                    ss << "binary_add";
                    break;
                case zendnnl::common::post_op_type_t::binary_mul:
                    ss << "binary_mul";
                    break;
                case zendnnl::common::post_op_type_t::mish: ss << "mish"; break;
                case zendnnl::common::post_op_type_t::hardswish:
                    ss << "hardswish";
                    break;
                case zendnnl::common::post_op_type_t::hardsigmoid:
                    ss << "hardsigmoid";
                    break;
                case zendnnl::common::post_op_type_t::sum: ss << "sum"; break;
                default: ss << "unknown"; break;
            }
        }
        ss << "]";
        ss << ", dtypes=" << dtype_info(dtypes.input) << ":"
           << dtype_info(dtypes.filter) << ":" << dtype_info(dtypes.output)
           << ", bias_dt=" << dtype_info(dtypes.bias)
           << ", weight_layout=" << static_cast<int>(params.weight_layout)
           << ", algo=" << static_cast<int>(params.algo);

        if (params.depthwise.is_depthwise) {
            ss << ", groups=" << params.depthwise.groups
               << ", depth_multiplier=" << params.depthwise.depth_multiplier;
        } else if (params.depthwise.groups > 1) {
            ss << ", groups=" << params.depthwise.groups;
        }
        ss << ", bias=" << (bias != nullptr ? "true" : "false")
           << ", is_weights_const=" << (is_weights_const ? "true" : "false");
        call_info = ss.str();
        apilog_info(call_info);
    }

    // Execute convolution on the call's threads; the guard restores the
    // calling task's own budget, which a call nested in a parallel region
    // holds apart from the process's.
    const int32_t current = effective_num_threads();
    thread_guard guard(
            params.num_threads > 0 ? params.num_threads : current, current);
    status_t exec_status = conv_kernel_wrapper(
            input, filter, bias, output, is_weights_const, params);

    if (is_profile) {
        profiler.tbp_stop();
        // algo= names the algorithm the call asked; ran= the one that ran
        // (the reference, for a call the native convolution declines).
        profilelog_verbose(call_info, ", ran=", static_cast<int>(params.algo),
                ", time=", profiler.tbp_elapsedtime(), profiler.get_res_str());
    }

    return exec_status;
}

size_t conv_native_packed_bytes(const conv_params &params) {
    return native::native_packed_bytes(params);
}

status_t conv_native_prepack(
        const void *filter, void *dst, const conv_params &params) {
    return native::native_prepack(filter, dst, params);
}

std::string conv_native_plan_line(const conv_params &params) {
    return native::native_plan_line(params);
}

void clear_conv_native_weight_caches() {
    native::native_cache_clear();
}

void clear_conv_onednn_weight_caches() {
    // The raw filters kept for the other algorithms leave their cache first,
    // and are freed only once no call reads them and oneDNN's reorders of
    // them, keyed by their addresses, are gone: a call that took one before
    // this may still reorder it.
    const std::vector<std::shared_ptr<const void>> kept
            = native::conv_cached_unpack_take();
    // Until oneDNN's reorders are gone, the filters rebuilt meanwhile are
    // not kept either.
    struct end_clear_t {
        ~end_clear_t() { native::conv_cached_unpack_end_clear(); }
    } end_clear;
    for (const std::shared_ptr<const void> &k : kept)
        while (k.use_count() > 1)
            std::this_thread::yield();
    std::atomic_thread_fence(std::memory_order_acquire);
#if ZENDNNL_DEPENDS_ONEDNN
    clear_onednn_conv_caches();
#endif
}

} // namespace conv
} // namespace lowoha
} // namespace zendnnl
