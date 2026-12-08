/********************************************************************************
# * Copyright (c) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "matmul_lowoha.hpp"
#include "common/op_config.hpp"
#include "common/zendnnl_global.hpp"
#include "matmul_prepack.hpp"
#include "utils/perf_counters.hpp"

#include <cstring>
#include <fstream>
#include <new>
#include <sstream>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace zendnnl {
namespace benchdnn {
namespace matmul {

void set_woq_params(matmul_params &params, const tensor_t &weight_tensor) {
    // Extract weight scale
    const void *scale_buff = weight_tensor.get_quant_scale_raw_handle_const();
    params.quant_params.wei_scale.buff = scale_buff;
    params.quant_params.wei_scale.dt
            = weight_tensor.get_quant_scale_data_type();
    auto scale_size = weight_tensor.get_quant_scale_size();
    params.quant_params.wei_scale.dims.assign(
            scale_size.begin(), scale_size.end());
    log_info("LOWOHA WOQ: Weight scale extracted, dims: [",
            params.quant_params.wei_scale.dims.size() > 0
                    ? params.quant_params.wei_scale.dims[0]
                    : 0,
            params.quant_params.wei_scale.dims.size() > 1
                    ? params.quant_params.wei_scale.dims[1]
                    : 0,
            "]");

    // Extract weight zero point (if asymmetric quantization)
    if (weight_tensor.get_quant_subtype() == quant_subtype_t::asymmetric) {
        const void *zp_buff = weight_tensor.get_quant_zero_raw_handle_const();
        if (zp_buff) {
            params.quant_params.wei_zp.buff = zp_buff;
            params.quant_params.wei_zp.dt
                    = weight_tensor.get_quant_zero_data_type();
            auto zp_size = weight_tensor.get_quant_zero_size();
            params.quant_params.wei_zp.dims.assign(
                    zp_size.begin(), zp_size.end());
            log_info("LOWOHA WOQ: Weight zero point extracted");
        }
    }
}

// Pull src scale (and src zp for asymmetric) from a quantized input tensor
// into params. No-op when the tensor is not quantized.
static void set_src_int8_params(
        matmul_params &params, const tensor_t &input_tensor) {
    if (!input_tensor.is_quantized()) { return; }
    const void *src_scale_buff
            = input_tensor.get_quant_scale_raw_handle_const();
    if (src_scale_buff) {
        params.quant_params.src_scale.buff = src_scale_buff;
        params.quant_params.src_scale.dt
                = input_tensor.get_quant_scale_data_type();
        auto src_scale_size = input_tensor.get_quant_scale_size();
        params.quant_params.src_scale.dims.assign(
                src_scale_size.begin(), src_scale_size.end());
        log_info("LOWOHA INT8: Source scale extracted");
    }
    if (input_tensor.get_quant_subtype() == quant_subtype_t::asymmetric) {
        const void *src_zp_buff
                = input_tensor.get_quant_zero_raw_handle_const();
        if (src_zp_buff) {
            params.quant_params.src_zp.buff = src_zp_buff;
            params.quant_params.src_zp.dt
                    = input_tensor.get_quant_zero_data_type();
            auto src_zp_size = input_tensor.get_quant_zero_size();
            params.quant_params.src_zp.dims.assign(
                    src_zp_size.begin(), src_zp_size.end());
            log_info("LOWOHA INT8: Source zero-point extracted");
        }
    }
}

// Pull weight scale (and weight zp for asymmetric) from a quantized weight
// tensor into params. No-op when the tensor is not quantized.
static void set_wei_int8_params(
        matmul_params &params, const tensor_t &weight_tensor) {
    if (!weight_tensor.is_quantized()) { return; }
    const void *wei_scale_buff
            = weight_tensor.get_quant_scale_raw_handle_const();
    if (wei_scale_buff) {
        params.quant_params.wei_scale.buff = wei_scale_buff;
        params.quant_params.wei_scale.dt
                = weight_tensor.get_quant_scale_data_type();
        auto wei_scale_size = weight_tensor.get_quant_scale_size();
        params.quant_params.wei_scale.dims.assign(
                wei_scale_size.begin(), wei_scale_size.end());
        log_info("LOWOHA INT8: Weight scale extracted");
    }
    if (weight_tensor.get_quant_subtype() == quant_subtype_t::asymmetric) {
        const void *wei_zp_buff
                = weight_tensor.get_quant_zero_raw_handle_const();
        if (wei_zp_buff) {
            params.quant_params.wei_zp.buff = wei_zp_buff;
            params.quant_params.wei_zp.dt
                    = weight_tensor.get_quant_zero_data_type();
            auto wei_zp_size = weight_tensor.get_quant_zero_size();
            params.quant_params.wei_zp.dims.assign(
                    wei_zp_size.begin(), wei_zp_size.end());
            log_info("LOWOHA INT8: Weight zero-point extracted");
        }
    }
}

// Pull destination scale (and dst zp for asymmetric) from a quantized output
// tensor into params. No-op when the tensor is not quantized.
static void set_dst_int8_params(
        matmul_params &params, const tensor_t &output_tensor) {
    if (!output_tensor.is_quantized()) { return; }
    const void *dst_scale_buff
            = output_tensor.get_quant_scale_raw_handle_const();
    if (dst_scale_buff) {
        params.quant_params.dst_scale.buff = dst_scale_buff;
        params.quant_params.dst_scale.dt
                = output_tensor.get_quant_scale_data_type();
        auto dst_scale_size = output_tensor.get_quant_scale_size();
        params.quant_params.dst_scale.dims.assign(
                dst_scale_size.begin(), dst_scale_size.end());
        log_info("LOWOHA INT8: Destination scale extracted");
    }
    if (output_tensor.get_quant_subtype() == quant_subtype_t::asymmetric) {
        const void *dst_zp_buff
                = output_tensor.get_quant_zero_raw_handle_const();
        if (dst_zp_buff) {
            params.quant_params.dst_zp.buff = dst_zp_buff;
            params.quant_params.dst_zp.dt
                    = output_tensor.get_quant_zero_data_type();
            auto dst_zp_size = output_tensor.get_quant_zero_size();
            params.quant_params.dst_zp.dims.assign(
                    dst_zp_size.begin(), dst_zp_size.end());
            log_info("LOWOHA INT8: Destination zero-point extracted");
        }
    }
}

void set_int8_params(matmul_params &params, const tensor_t &input_tensor,
        const tensor_t &weight_tensor, const tensor_t &output_tensor) {
    set_src_int8_params(params, input_tensor);
    set_wei_int8_params(params, weight_tensor);
    set_dst_int8_params(params, output_tensor);
}

// Configure dynamic source quantization for W8A8 and W4A8 paths. The src
// tensor must already carry a properly-shaped scale tensor (created by
// create_input_tensor); the runtime fills the scale buffer during the
// dynamic-quant pass.
void set_dyn_quant_src_params(matmul_params &params,
        const tensor_t &input_tensor, const tensor_t &weight_tensor) {
    params.dynamic_quant = true;
    params.dtypes.compute = data_type_t::s8;
    set_src_int8_params(params, input_tensor);
    set_wei_int8_params(params, weight_tensor);
    log_info("LOWOHA dyn-quant: enabled (src=",
            datatypeToStr(input_tensor.get_data_type()),
            ", wei=", datatypeToStr(weight_tensor.get_data_type()),
            ", compute=s8)");
}

// W8A8: src in {bf16,f32} + wei=s8
// W4A8: is_w4a8_dynamic_dtype
static bool is_dynamic_quant_dtype(const tensor_t &input_tensor,
        const tensor_t &weight_tensor, const tensor_t &output_tensor) {
    const auto src_dt = input_tensor.get_data_type();
    const auto wei_dt = weight_tensor.get_data_type();
    const auto dst_dt = output_tensor.get_data_type();
    bool w8a8 = wei_dt == data_type_t::s8
            && (src_dt == data_type_t::bf16 || src_dt == data_type_t::f32);
    bool w4a8 = is_w4a8_dynamic_dtype(src_dt, wei_dt, dst_dt);
    return w8a8 || w4a8;
}

void set_lowoha_matmul_params(matmul_params &params, int &lda, int &ldb,
        int &ldc, const tensor_t &input_tensor, const tensor_t &weight_tensor,
        const tensor_t &output_tensor, const tensor_t &bias,
        const std::vector<tensor_t> &binary_post_ops_tensors,
        const MatmulConfig &cfg) {

    auto input_dim = input_tensor.get_dim();
    auto weight_dim = weight_tensor.get_dim();
    auto output_dim = output_tensor.get_dim();

    lda = cfg.isTransA ? input_tensor.get_stride(input_dim - 1)
                       : input_tensor.get_stride(input_dim - 2);
    ldb = cfg.isTransB ? weight_tensor.get_stride(weight_dim - 1)
                       : weight_tensor.get_stride(weight_dim - 2);
    ldc = output_tensor.get_stride(output_dim - 2);

    matmul_data_types matmul_dtypes;
    matmul_dtypes.src = input_tensor.get_data_type();
    matmul_dtypes.wei = weight_tensor.get_data_type();
    matmul_dtypes.dst = output_tensor.get_data_type();
    if (cfg.isBiasEnabled) { matmul_dtypes.bias = bias.get_data_type(); }
    matmul_dtypes.compute = data_type_t::none;
    params.dtypes = matmul_dtypes;

    // Route --kernel_name to the library. matmul_params::lowoha_algo is
    // default-constructed to matmul_algo_t::none, so without this assignment
    // the requested kernel is ignored. While it stays none, library selection
    // uses AOCL-DLP for batched matmul and aocl_dlp_blocked for non-batched
    // matmul. An unrecognized name, and "none", map back to none.
    // Process-wide native BMM is selected only while lowoha_algo stays unset;
    // cfg.kernel_name still names it in BenchDNN output and deduplication.
    auto &config = zendnnl::common::matmul_config_t::instance();
    const matmul_algo_t bmm_algo
            = static_cast<matmul_algo_t>(config.get_bmm_algo());
    const bool native_bmm = input_dim > 2
            && (bmm_algo == matmul_algo_t::native_brgemm_blocked
                    || bmm_algo == matmul_algo_t::native_brgemm
                    || (bmm_algo == matmul_algo_t::none
                            && zendnnl::common::matmul_config_t::
                                    is_native_brgemm_algo()));
    params.lowoha_algo
            = native_bmm ? matmul_algo_t::none : strToAlgo(cfg.kernel_name);

    // Check if this is INT8 quantization
    bool is_int8 = (input_tensor.get_data_type() == data_type_t::u8
                           || input_tensor.get_data_type() == data_type_t::s8)
            && weight_tensor.get_data_type() == data_type_t::s8;

    // Dynamic source quantization (W8A8 / W4A8).
    // Mirrors the runtime gate in reorder_quantization.cpp. Mutually exclusive
    // with the static int8 (s8/u8 src) path above. We additionally require the
    // source tensor to (a) be 2D and (b) carry an attached src-scale buffer.
    // Pipeline layers (i > 0) feed the previous layer's bf16 output as input;
    // those tensors have no src-scale, so without this gate
    // set_dyn_quant_src_params() would leave params.quant_params.src_scale.buff
    // unset and crash at runtime.
    const bool dyn_quant_src_dtype_match = is_dynamic_quant_dtype(
            input_tensor, weight_tensor, output_tensor);
    const bool dyn_quant_src_is_2d = input_tensor.get_dim() == 2;
    // Guard the scale-buffer probe with is_quantized() first; otherwise the
    // tensor API logs an apilog_error every time we ask a non-quantized input
    // (e.g. plain bf16/f32 src) for its scale handle.
    const bool dyn_quant_src_has_scale = input_tensor.is_quantized()
            && input_tensor.get_quant_scale_raw_handle_const() != nullptr;
    bool is_dyn_quant_src = cfg.src_dynamic_quant && dyn_quant_src_dtype_match
            && dyn_quant_src_is_2d && dyn_quant_src_has_scale;

    // WOQ (Weight-Only Quantization): BF16 src + S4/U4 weights without W4A8
    // dynamic source quantization.
    bool is_woq = (input_tensor.get_data_type() == data_type_t::bf16
            && (weight_tensor.get_data_type() == data_type_t::s4
                    || weight_tensor.get_data_type() == data_type_t::u4)
            && !is_dyn_quant_src);

    if (cfg.src_dynamic_quant && dyn_quant_src_dtype_match
            && !is_dyn_quant_src) {
        commonlog_warning(
                "LOWOHA: disabling dynamic source quantization for this layer; "
                "source tensor is missing quant-scale metadata or has "
                "unsupported "
                "shape (ndims=",
                input_tensor.get_dim(),
                ", has_src_scale=", dyn_quant_src_has_scale ? 1 : 0, ").");
    }

    if (is_woq) { set_woq_params(params, weight_tensor); }

    // For INT8: Extract quantization parameters from all tensors
    if (is_int8) {
        set_int8_params(params, input_tensor, weight_tensor, output_tensor);
    }

    if (is_dyn_quant_src) {
        set_dyn_quant_src_params(params, input_tensor, weight_tensor);
    }

    const auto &binary_post_op = binary_post_ops_tensors;
    for (auto k = 0; k < cfg.post_ops.size(); k++) {
        zendnnl::lowoha::matmul::matmul_post_op postop_item;
        postop_item.po_type = cfg.post_ops[k];
        for (auto l = 0; l < binary_post_op.size(); l++) {
            if (k == cfg.binary_post_ops_pos[l]) {
                postop_item.buff = binary_post_op[l].get_raw_handle_unsafe();
                postop_item.dtype = binary_post_op[l].get_data_type();
                auto binary_tensor_dims = binary_post_op[l].get_size();
                postop_item.dims.assign(
                        binary_tensor_dims.begin(), binary_tensor_dims.end());
                break;
            }
        }
        if (postop_item.buff == nullptr) {
            postop_item.dtype = output_tensor.get_data_type();
        }
        if (cfg.post_ops[k] == zendnnl::common::post_op_type_t::clip) {
            postop_item.alpha = -0.5f;
            postop_item.beta = 0.5f;
        }
        params.postop_.push_back(postop_item);
    }
}

// Width of the elements the kernel multiplies: a dynamically quantized
// source is multiplied as s8, a 4-bit weight with a bf16 source as bf16.
// Zen 4/5 have no AVX512-FP16, so the f16 kernels widen f16 to f32.
// 0 when it is not one known width.
static int compute_op_bits(const MatmulConfig &cfg, int ndims) {
    const data_type_t src = cfg.dt[0], wei = cfg.dt[1];
    if (src == data_type_t::s8 || src == data_type_t::u8) return 8;
    if (cfg.src_dynamic_quant
            && (wei == data_type_t::s8 || wei == data_type_t::s4)) {
        // Dynamic quantization takes a 2D source with its scales (see
        // set_lowoha_matmul_params): a 3D source runs without it, a 4-bit
        // weight then as bf16 weight-only, and later pipeline layers have
        // no source scales, so a pipeline mixes widths.
        if (ndims > 2)
            return wei == data_type_t::s4 && src == data_type_t::bf16 ? 16 : 0;
        return cfg.n_values.size() > 1 ? 0 : 8;
    }
    if (src == data_type_t::bf16) return 16;
    return 32;
}

static double counted_flops(const MatmulConfig &cfg) {
    double flops = 0.0;
    for (size_t i = 0; i < cfg.n_values.size(); ++i) {
        const size_t k = i == 0 ? cfg.k : cfg.n_values[i - 1];
        flops += 2.0 * cfg.bs * cfg.m * k * cfg.n_values[i];
    }
    return flops * cfg.iters;
}

static void append_perf_csv(const std::string &path, const MatmulConfig &cfg,
        const PerfCounterGroup &ctrs, const PerfCounterDerived &d,
        double elapsed_sec, int nt) {
    std::ostringstream header;
    header << "BS,M,K,N,Data_type,Kernel_name,Cache_mode,Threads,Profile,"
              "Elapsed_s";
    ctrs.csv_header(header);
    std::string existing;
    std::ifstream probe(path);
    const bool fresh = !std::getline(probe, existing) || existing.empty();
    probe.close();
    if (!fresh && existing != header.str()) {
        commonlog_warning("--perf-csv ", path,
                " has other columns (another profile?); row not written");
        return;
    }
    std::ofstream out(path, std::ios::app);
    if (!out) {
        commonlog_warning("Cannot open --perf-csv file ", path);
        return;
    }
    if (fresh) out << header.str() << "\n";
    std::string n_list;
    for (size_t i = 0; i < cfg.n_values.size(); ++i)
        n_list += (i ? ":" : "") + std::to_string(cfg.n_values[i]);
    out << cfg.bs << "," << cfg.m << "," << cfg.k << "," << n_list << ","
        << datatypeToStr(cfg.dt[0]) << ":" << datatypeToStr(cfg.dt[1]) << ":"
        << datatypeToStr(cfg.dt[2]) << "," << cfg.kernel_name << ","
        << cache_mode_to_str(cfg.cache_mode) << "," << nt << ","
        << perf_profile_name(ctrs.profile()) << "," << elapsed_sec;
    ctrs.csv_values(out, d);
    out << "\n";
}

int matmul_lowoha_benchdnn(std::vector<MatmulConfig> configs,
        std::vector<std::pair<MatmulConfig, std::vector<TimingStats>>>
                &matmul_results,
        const global_options &options, size_t cache_size) {

    bool skip;
    for (auto &cfg : configs) {
        try {
            skip = false;
            // The weights of the previous line are freed: what the library
            // keeps about them goes too. A native in-place image whose ends
            // lie outside a new weight at its address cannot be told from
            // the image and fails that weight's calls; an AOCL in-place
            // record would describe a new weight at its address; and the
            // packed copies of a warm pool would otherwise pile up over a
            // sweep.
            zendnnl::lowoha::matmul::clear_matmul_weight_caches();

            tensor_factory_t tensor_factory;
            tensor_t input_tensor;
            int num_weight_buffers = 1;
            std::vector<std::vector<tensor_t>> weights_buffer_pool(
                    num_weight_buffers);
            std::vector<tensor_t> bias, output_tensor;
            std::vector<std::vector<tensor_t>> binary_post_ops_tensors;

            // true indicates LOWOHA mode for weight tensor creation
            int ret = create_weights_tensor(
                    tensor_factory, cfg, weights_buffer_pool[0], options, true);
            if (ret != OK) {
                testlog_error("create_weights_tensor failed");
                log_benchmark_failure(cfg);
                continue;
            }

            if (cfg.cache_mode == CacheMode::WARM) {
                // Warm: each call reads a different weight set from the
                // calls just before it, as a model's layer reads weights no
                // other layer read.
                num_weight_buffers = warm_weight_sets(
                        weight_set_bytes(weights_buffer_pool[0]), options);
                if (fill_weight_pool(tensor_factory, cfg, weights_buffer_pool,
                            num_weight_buffers, options, true)
                        != OK) {
                    testlog_error("create_weights_tensor failed");
                    log_benchmark_failure(cfg);
                    continue;
                }
            }

            ret = create_bias_tensor(tensor_factory, cfg, bias, options);
            if (ret != OK) {
                testlog_error("create_bias_tensor failed");
                log_benchmark_failure(cfg);
                continue;
            }

            ret = create_input_tensor(tensor_factory, cfg, input_tensor,
                    options,
                    /* isLOWOHA = */ true);
            if (ret != OK) {
                testlog_error("create_input_tensor failed");
                log_benchmark_failure(cfg);
                continue;
            }

            ret = create_output_tensor(
                    tensor_factory, cfg, output_tensor, options);
            if (ret != OK) {
                testlog_error("create_output_tensor failed");
                log_benchmark_failure(cfg);
                continue;
            }

            ret = create_binary_post_ops_tensors(
                    tensor_factory, cfg, binary_post_ops_tensors);
            if (ret != OK) {
                testlog_error("create_binary_post_ops_tensors failed");
                log_benchmark_failure(cfg);
                continue;
            }

            float alpha = cfg.alpha, beta = cfg.beta;
            bool is_weights_const = cfg.is_weights_const;

            const int batchA = cfg.bs;
            const int batchB = cfg.bs;
            const int M = cfg.m;

            matmul_batch_params_t batch_params;
            batch_params.Batch_A = batchA;
            batch_params.Batch_B = batchB;

            TimingStats time_stats;

            PerfProfile perf_profile
                    = parse_perf_profile(options.perf_profile_str.c_str());
            PerfCounterGroup perf_ctrs(perf_profile);
            const bool use_perf
                    = options.perf_counters && perf_ctrs.is_available();
            if (use_perf) {
                if (!perf_ctrs.open()) {
                    commonlog_warning(
                            "HW perf counters unavailable; continuing without "
                            "them.");
                }
            }

            const size_t layers = cfg.n_values.size();
            // [set][layer]: the packed weight a call reads, empty for raw.
            std::vector<std::vector<packed_weight_t>> packed(
                    num_weight_buffers);
            for (auto &set : packed) {
                set.resize(layers);
            }

            const tensor_t no_bias;
            // cache_cap >= 0 caps the call's weight cache (0: none).
            auto call_layer = [&](int weight_idx, size_t i, bool use_packed,
                                      int cache_cap) -> status_t {
                const int K = (i == 0) ? cfg.k : cfg.n_values[i - 1];
                const int N = cfg.n_values[i];
                const tensor_t &input_tensor_
                        = (i == 0) ? input_tensor : output_tensor[i - 1];
                const tensor_t &weight_tensor_
                        = weights_buffer_pool[weight_idx][i];
                const tensor_t &output_tensor_ = output_tensor[i];
                const tensor_t &bias_tensor
                        = cfg.isBiasEnabled ? bias[i] : no_bias;

                int lda, ldb, ldc;
                matmul_params params;
                set_lowoha_matmul_params(params, lda, ldb, ldc, input_tensor_,
                        weight_tensor_, output_tensor_, bias_tensor,
                        binary_post_ops_tensors[i], cfg);
                if (cache_cap >= 0) { params.weight_cache_type = cache_cap; }
                const void *weights = weight_tensor_.get_raw_handle_unsafe();
                const packed_weight_t &pw = packed[weight_idx][i];
                if (use_packed && !pw.empty()) {
                    pw.apply(params);
                    weights = pw.data();
                }

                void *bias_data = cfg.isBiasEnabled
                        ? bias_tensor.get_raw_handle_unsafe()
                        : nullptr;
                return matmul_direct('r', // layout: row-major
                        cfg.isTransA, cfg.isTransB, static_cast<int>(M), N, K,
                        alpha, input_tensor_.get_raw_handle_unsafe(), lda,
                        weights, ldb, bias_data, beta,
                        output_tensor_.get_raw_handle_unsafe(), ldc,
                        is_weights_const, batch_params, params);
            };
            auto run_layer = [&](int weight_idx, size_t i) -> status_t {
                return call_layer(weight_idx, i, true, -1);
            };

            // Prepack: each layer's weights go into buffers BenchDNN owns,
            // which the call reads where they lie, so the flushes reach
            // every weight byte the call reads. A prepack must match the
            // call exactly, so each is checked against the same call on the
            // raw weights; a layer none matches runs on its raw weights.
            std::vector<std::string> weight_notes(layers);
            // The outputs as created, put back once every layer is checked:
            // a call that accumulates into its output must start from them.
            std::vector<std::vector<unsigned char>> out_start(layers);
            for (size_t i = 0; i < layers; ++i) {
                const int K = (i == 0) ? cfg.k : cfg.n_values[i - 1];
                const int N = cfg.n_values[i];
                tensor_t &raw = weights_buffer_pool[0][i];
                tensor_t &out = output_tensor[i];
                int lda, ldb, ldc;
                matmul_params raw_params;
                set_lowoha_matmul_params(raw_params, lda, ldb, ldc,
                        (i == 0) ? input_tensor : output_tensor[i - 1], raw,
                        out, cfg.isBiasEnabled ? bias[i] : no_bias,
                        binary_post_ops_tensors[i], cfg);
                const std::string refusal
                        = prepack_refusal(cfg, options, raw_params);
                if (!refusal.empty()) {
                    weight_notes[i] = "raw (" + refusal + ")";
                    continue;
                }
                unsigned char *raw_data = static_cast<unsigned char *>(
                        raw.get_raw_handle_unsafe());
                const size_t raw_bytes = raw.get_buffer_sz_bytes();
                unsigned char *out_data = static_cast<unsigned char *>(
                        out.get_raw_handle_unsafe());
                const size_t out_bytes = out.get_buffer_sz_bytes();
                const size_t out_elems
                        = out_bytes / size_of(out.get_data_type());
                std::string tried;
                // The reference call caches nothing and leaves the raw
                // weights as they are. A route that runs only with the
                // weight cache gets a second try with it, from a backup:
                // weight cache mode 2 rewrites raw weights in place.
                std::vector<unsigned char> raw_copy;
                try {
                    out_start[i].assign(out_data, out_data + out_bytes);
                    status_t ref_st = call_layer(0, i, false, 0);
                    if (ref_st != status_t::success) {
                        raw_copy.assign(raw_data, raw_data + raw_bytes);
                        std::memcpy(out_data, out_start[i].data(), out_bytes);
                        ref_st = call_layer(0, i, false, -1);
                    }
                    // A call that wrote nothing cannot tell a right prepack
                    // from a wrong one, which would write nothing either.
                    if (ref_st == status_t::success
                            && std::memcmp(
                                       out_data, out_start[i].data(), out_bytes)
                                    == 0) {
                        tried = "raw call left its output unchanged";
                    } else if (ref_st == status_t::success) {
                        const std::vector<unsigned char> reference(
                                out_data, out_data + out_bytes);
                        const void *source = raw_copy.empty()
                                ? static_cast<const void *>(raw_data)
                                : raw_copy.data();
                        for (const auto &request : prepack_candidates(
                                     cfg, raw_params, K, N, ldb)) {
                            std::string why;
                            if (!packed[0][i].pack(source, request, why)) {
                                tried += why + "; ";
                                continue;
                            }
                            std::memcpy(
                                    out_data, out_start[i].data(), out_bytes);
                            const status_t st = call_layer(0, i, true, -1);
                            if (st == status_t::success
                                    && outputs_agree(out_data, reference.data(),
                                            out.get_data_type(), out_elems)) {
                                break;
                            }
                            tried += std::string(st == status_t::success
                                                     ? "output differs for "
                                                     : "call refused ")
                                    + request.describe() + "; ";
                            packed[0][i].reset();
                        }
                        // The next layer is checked on this output: a real
                        // one, so its check cannot pass on a zero source.
                        std::memcpy(out_data, reference.data(), out_bytes);
                    } else {
                        tried = "raw call failed";
                    }
                } catch (const std::bad_alloc &) {
                    packed[0][i].reset();
                    tried += "out of memory; ";
                }
                if (!raw_copy.empty()) {
                    std::memcpy(raw_data, raw_copy.data(), raw_bytes);
                }
                if (packed[0][i].empty()) {
                    weight_notes[i] = "raw (" + tried + ")";
                    commonlog_warning("LOWOHA: layer ", i,
                            " runs on raw weights: no prepack matched (", tried,
                            ")");
                    continue;
                }
                weight_notes[i]
                        = "prepacked " + packed[0][i].request().describe();
            }
            for (size_t i = 0; i < layers; ++i) {
                if (!out_start[i].empty()) {
                    std::memcpy(output_tensor[i].get_raw_handle_unsafe(),
                            out_start[i].data(), out_start[i].size());
                }
            }
            std::vector<std::vector<unsigned char>>().swap(out_start);
            // A raw call retried with the weight cache left a packed copy.
            zendnnl::lowoha::matmul::clear_matmul_weight_caches();

            // The warm pool's cap counts each set's packed weights too: a
            // native layout pads N to whole blocks of 32 columns.
            size_t packed_set_bytes = 0;
            for (const auto &w : packed[0]) {
                packed_set_bytes += w.bytes();
            }
            if (cfg.cache_mode == CacheMode::WARM && packed_set_bytes > 0) {
                const int sets = warm_weight_sets(
                        weight_set_bytes(weights_buffer_pool[0])
                                + packed_set_bytes,
                        options);
                if (sets < num_weight_buffers) {
                    num_weight_buffers = sets;
                    weights_buffer_pool.resize(sets);
                    packed.resize(sets);
                }
            }
            for (size_t i = 0; i < layers; ++i) {
                if (packed[0][i].empty()) { continue; }
                const prepack_request_t request = packed[0][i].request();
                for (int s = 1; s < num_weight_buffers; ++s) {
                    std::string why;
                    if (!packed[s][i].pack(weights_buffer_pool[s][i]
                                                   .get_raw_handle_unsafe(),
                                request, why)) {
                        for (auto &set : packed) {
                            set[i].reset();
                        }
                        weight_notes[i] = "raw (" + why + ")";
                        commonlog_warning("LOWOHA: layer ", i,
                                " runs on raw weights: weight set ", s,
                                " could not be prepacked (", why, ")");
                        break;
                    }
                }
            }
            for (size_t i = 0; i < layers; ++i) {
                std::cout << "[WEIGHTS] "
                          << (layers > 1 ? "layer " + std::to_string(i) + ": "
                                         : std::string())
                          << weight_notes[i] << std::endl;
            }
            const size_t raw_layers = static_cast<size_t>(std::count_if(
                    packed[0].begin(), packed[0].end(),
                    [](const packed_weight_t &w) { return w.empty(); }));
            // The result rows name the kernel that read the first layer.
            MatmulConfig result_cfg = cfg;
            if (!packed[0][0].empty()) {
                result_cfg.kernel_name = algoToStr(
                        packed[0][0].reader(strToAlgo(cfg.kernel_name)));
            }

            if (cfg.cache_mode == CacheMode::WARM && is_weights_const
                    && raw_layers > 0) {
                // Raw weights live in the library's weight cache: it must
                // keep every set's packed copy.
                // Ensure environment/JSON configuration has populated the
                // process-wide matmul cache settings before inspecting them.
                (void)zendnnl::common::zendnnl_global_block();
                auto &runtime_config
                        = zendnnl::common::matmul_config_t::instance();
                const uint64_t required_entries
                        = static_cast<uint64_t>(num_weight_buffers)
                        * raw_layers;
                if (runtime_config.get_weight_cache() == 0) {
                    commonlog_error(
                            "--cache_mode=warm requires persistent weight "
                            "caching; ZENDNNL_MATMUL_WEIGHT_CACHE=0 is "
                            "incompatible.");
                    log_benchmark_failure(cfg);
                    return NOT_OK;
                }
                if (static_cast<uint64_t>(
                            runtime_config.get_lru_cache_capacity())
                        < required_entries) {
                    commonlog_error(
                            "--cache_mode=warm requires "
                            "ZENDNNL_LRU_CACHE_CAPACITY >= ",
                            required_entries, " for ", num_weight_buffers,
                            " weight buffers x ", raw_layers,
                            " raw-weight layer(s).");
                    log_benchmark_failure(cfg);
                    return NOT_OK;
                }
            }

            // Cold: every byte a timed call touches comes from memory. The
            // operands, prepacked weights included, are flushed by address,
            // which holds however the allocator placed them; the sweep then
            // evicts what BenchDNN cannot address: the library's packed
            // copies of raw weights and its per-call buffers.
            std::vector<std::pair<const void *, size_t>> cold_ranges;
            if (cfg.cache_mode == CacheMode::COLD) {
                add_tensor_ranges(cold_ranges, input_tensor);
                for (size_t i = 0; i < cfg.n_values.size(); ++i) {
                    add_weight_ranges(cold_ranges, weights_buffer_pool[0][i],
                            packed[0][i].data(), packed[0][i].bytes());
                    add_tensor_ranges(cold_ranges, output_tensor[i]);
                    if (cfg.isBiasEnabled) {
                        add_tensor_ranges(cold_ranges, bias[i]);
                    }
                    for (const auto &t : binary_post_ops_tensors[i]) {
                        add_tensor_ranges(cold_ranges, t);
                    }
                }
            }

            // Warm: a model runs other ops between two of its matmuls, so a
            // call finds its operands out of cache and every cache holding
            // other data. Before each timed call, its operands and the weight
            // set it reads are flushed by address and every team thread reads
            // its share of the caches. The sets rotate as well, so no two
            // consecutive calls read the same weights.
            std::vector<std::vector<std::pair<const void *, size_t>>>
                    warm_ranges;
            // [set][layer]
            std::vector<
                    std::vector<std::vector<std::pair<const void *, size_t>>>>
                    weight_ranges;
            if (cfg.cache_mode == CacheMode::WARM) {
                const std::vector<tensor_t> no_biases;
                for (size_t i = 0; i < cfg.n_values.size(); ++i) {
                    warm_ranges.push_back(layer_operand_ranges(input_tensor,
                            output_tensor, cfg.isBiasEnabled ? bias : no_biases,
                            binary_post_ops_tensors, i));
                }
                weight_ranges.resize(num_weight_buffers);
                for (int s = 0; s < num_weight_buffers; ++s) {
                    weight_ranges[s].resize(cfg.n_values.size());
                    for (size_t i = 0; i < cfg.n_values.size(); ++i) {
                        add_weight_ranges(weight_ranges[s][i],
                                weights_buffer_pool[s][i], packed[s][i].data(),
                                packed[s][i].bytes());
                    }
                }
            }

            // warm-up iterations
            for (auto j = 0; j < cfg.warmup_iters && !skip; j++) {
                for (size_t i = 0; i < cfg.n_values.size(); ++i) {
                    if (run_layer(/*weight_idx=*/0, i) != status_t::success) {
                        testlog_error("LOWOHA: Matmul execution failed.");
                        skip = true;
                        break;
                    }
                }
                if (skip) {
                    log_benchmark_failure(cfg);
                    break;
                }
            }
            if (skip) { continue; }

            // Warm mode rotates distinct weight pointers during measurement.
            // Run every weight buffer twice outside the timed/perf-counter
            // region: a weight's first two calls still pay for setting up
            // its cached form, which a model's later calls never do. Follow
            // the measured rotation order and finish on buffer 0; buffer 1 is
            // then the least recently touched entry and remains the first
            // buffer used by the timed loop.
            if (cfg.cache_mode == CacheMode::WARM) {
                for (int p = 0; p < 2 * num_weight_buffers && !skip; ++p) {
                    const int weight_idx = (1 + p) % num_weight_buffers;
                    for (size_t i = 0; i < cfg.n_values.size(); ++i) {
                        if (run_layer(weight_idx, i) != status_t::success) {
                            testlog_error(
                                    "LOWOHA: weight-pool prewarm failed.");
                            skip = true;
                            break;
                        }
                    }
                }
                if (skip) {
                    log_benchmark_failure(cfg);
                    continue;
                }
            }

            std::vector<TimingStats> time_stats_layer(cfg.n_values.size());
            std::vector<double> elapsed_ms_layer(cfg.n_values.size(), 0.0);
            std::vector<std::vector<double>> layer_samples(cfg.n_values.size());
            std::vector<double> iteration_samples;
            iteration_samples.reserve(cfg.iters > 0 ? cfg.iters : 0);

            const bool counting = use_perf && perf_ctrs.is_available();
            if (counting) {
                perf_ctrs.reset();
                perf_ctrs.enable();
            }

            for (auto j = 0; j < cfg.iters && !skip; j++) {
                if (cfg.cache_mode == CacheMode::COLD) {
                    // The flush is not the call's traffic: keep it out of
                    // the counters as well as the timer.
                    if (counting) { perf_ctrs.disable(); }
                    flush_ranges(cold_ranges);
                    flush_cache(cache_size);
                    if (counting) { perf_ctrs.enable(); }
                }
                double iteration_ms = 0.0;
                for (size_t i = 0; i < cfg.n_values.size(); ++i) {
                    const int weight_idx = (cfg.cache_mode == CacheMode::WARM)
                            ? (1 + j) % num_weight_buffers
                            : 0;
                    if (cfg.cache_mode == CacheMode::WARM) {
                        if (counting) { perf_ctrs.disable(); }
                        flush_ranges(warm_ranges[i]);
                        flush_ranges(weight_ranges[weight_idx][i]);
                        flush_cache(cache_size);
                        if (counting) { perf_ctrs.enable(); }
                    }
                    auto start_layer
                            = std::chrono::high_resolution_clock::now();
                    if (run_layer(weight_idx, i) != status_t::success) {
                        testlog_error("LOWOHA: Matmul execution failed.");
                        skip = true;
                        break;
                    }

                    auto end_layer = std::chrono::high_resolution_clock::now();
                    double time_taken
                            = (std::chrono::duration<double, std::milli>(
                                    end_layer - start_layer)
                                            .count());
                    elapsed_ms_layer[i] += time_taken;
                    layer_samples[i].push_back(time_taken);
                    iteration_ms += time_taken;
                }
                if (skip) {
                    log_benchmark_failure(cfg);
                    break;
                }
                iteration_samples.push_back(iteration_ms);
            }

            if (counting) {
                perf_ctrs.disable();
                perf_ctrs.read();
            }

            if (skip) { continue; }

            const SampleStats pipeline_samples
                    = summarize_samples(iteration_samples);
            for (size_t i = 0; i < cfg.n_values.size(); i++) {
                time_stats_layer[i].total_time_ms = elapsed_ms_layer[i];
                time_stats_layer[i].samples
                        = summarize_samples(layer_samples[i]);
                time_stats_layer[i].pipeline_samples = pipeline_samples;
            }
            print_matmul_execution_summary(
                    result_cfg, time_stats_layer, options);

            if (use_perf && perf_ctrs.is_available()) {
                double elapsed_sec = 0;
                for (auto &ts : time_stats_layer) {
                    elapsed_sec += ts.total_time_ms / 1000.0;
                }
                int nt = 1;
#ifdef _OPENMP
                nt = omp_get_max_threads();
#endif
                if (nt < 1) { nt = 1; }
                auto derived
                        = perf_ctrs.derive(elapsed_sec, nt, counted_flops(cfg),
                                compute_op_bits(cfg, options.ndims));
                printf("  [PERF]");
                perf_ctrs.print_header(false);
                printf("\n  [PERF]");
                perf_ctrs.print_values(derived, false);
                printf("\n");
                perf_ctrs.print_raw_counters();
                if (!options.perf_csv.empty()) {
                    append_perf_csv(options.perf_csv, result_cfg, perf_ctrs,
                            derived, elapsed_sec, nt);
                }
            }
            matmul_results.emplace_back(result_cfg, time_stats_layer);
        } catch (const exception_t &ex) {
            std::cout << ex.what() << std::endl;
            return NOT_OK;
        }
    }

    if (skip) { return NOT_OK; }
    return OK;
}

} // namespace matmul
} // namespace benchdnn
} // namespace zendnnl
