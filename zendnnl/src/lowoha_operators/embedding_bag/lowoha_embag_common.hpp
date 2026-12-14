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

#ifndef _LOWOHA_EMBAG_COMMON_HPP
#define _LOWOHA_EMBAG_COMMON_HPP

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "common/op_config.hpp"
#include "common/zendnnl_global.hpp"
#include "memory/memory_utils.hpp"

namespace zendnnl {
namespace lowoha {
namespace embag {

using namespace zendnnl::memory;

/** @brief Default number of threads per CCD (Core Complex Die) */
constexpr int CCD_NUM_THREADS = 8;

// Use the same embag_algo_t, embag_kernel_t, eb_thread_algo_t from common namespace
using embag_algo_t = zendnnl::common::embag_algo_t;
using embag_kernel_t = zendnnl::common::embag_kernel_t;
using eb_thread_algo_t = zendnnl::common::eb_thread_algo_t;

/**
 * @brief Structure to hold data types for embedding bag operands
 */
struct embag_data_types_t {
    data_type_t table = data_type_t::none; // Embedding table data type
    data_type_t output = data_type_t::none; // Output tensor data type
    data_type_t indices
            = data_type_t::none; // Data type of indices (s32 or s64)
    data_type_t offsets
            = data_type_t::none; // Data type of offsets (s32 or s64)
    data_type_t scale = data_type_t::none; // Data type of scale(f32 or f16)
    data_type_t bias = data_type_t::none; // Data type of bias(f32 or f16)

    /**
   * @brief Default constructor for embag_data_types_t
   */
    embag_data_types_t()
        : table(data_type_t::none)
        , output(data_type_t::none)
        , indices(data_type_t::s64)
        , offsets(data_type_t::s64)
        , scale(data_type_t::f32)
        , bias(data_type_t::f32) {}
};

/**
 * @struct embag_params_t
 * @brief Main parameter structure for LOWOHA embedding bag operation
 *
 * This structure aggregates all configuration parameters needed for
 * embedding bag computation, including data types, algorithm selection,
 * and threading configuration.
 */
struct embag_params_t {
    embag_data_types_t dtypes; // Data types for operands
    embag_algo_t algo; // Reduction algorithm (sum/mean/max/none)
    uint64_t num_embeddings; // Number of rows in the embedding table
    uint64_t embedding_dim; // Dimension of each embedding vector
    int32_t num_threads; // Number of threads (0 = auto)
    uint64_t num_indices; // Total number of indices
    uint64_t num_bags; // Number of bags (output rows)
    bool is_weights; // Whether weights are present
    bool include_last_offset; // Whether offsets includes the last offset (num_indices)
    int64_t padding_idx; // Index to ignore during lookup (-1 means no padding)
    bool fp16_scale_bias; // Whether data type of scale and bias is fp16
    uint64_t dst_stride; // Destination tensor stride value
    embag_kernel_t kernel; // Embag kernel
    /**
   * @brief Default constructor for embag_params_t
   */
    embag_params_t()
        : dtypes()
        , algo(embag_algo_t::sum)
        , num_embeddings(0)
        , embedding_dim(0)
        , num_threads(0)
        , num_indices(0)
        , num_bags(0)
        , is_weights(false)
        , include_last_offset(false)
        , padding_idx(-1)
        , fp16_scale_bias(true)
        , dst_stride(0)
        , kernel(embag_kernel_t::none) {}
};

/**
 * @brief Select embedding bag kernel based on parameters and environment variable
 *
 * This function selects the appropriate kernel for embedding bag operation based on:
 * 1. The kernel specified in params (if not none)
 * 2. The ZENDNNL_EMBAG_ALGO environment variable
 *
 * @param params The embedding bag parameters
 * @return embag_kernel_t The selected kernel
 */
inline static embag_kernel_t kernel_select(embag_params_t &params) {
    using namespace zendnnl::common;

    // Read ZENDNNL_EMBAG_ALGO only when the caller has not already chosen a
    // kernel. set_env_config() writes the process-wide embag_config_t
    // (kernel, thread algorithm, and accum_type). group_embedding_bag_direct
    // resolves every table on the calling thread, then re-enters this
    // function from dispatch_avx512_kernel inside an OpenMP region; that
    // re-entry must not write the singleton.
    int32_t algo = static_cast<int32_t>(params.kernel);
    if (params.kernel == embag_kernel_t::none) {
        embag_config_t &embag_config = embag_config_t::instance();
        embag_config.set_env_kernel_config();
        algo = embag_config.get_kernel();
    }

    // Default to native kernel if none specified
    embag_kernel_t kernel = (algo == static_cast<int32_t>(embag_kernel_t::none))
            ? embag_kernel_t::native
            : static_cast<embag_kernel_t>(algo);

    if (kernel == embag_kernel_t::dynamic_dispatch) {
        kernel = embag_kernel_t::native;
    }

    // Update params with selected kernel
    params.kernel = kernel;
    return kernel;
}

/**
 * @brief Select embedding bag thread algorithm based on parameters and environment variable
 *
 * This function selects the appropriate thread algorithm for embedding bag operation based on:
 * 1. The thread algorithm specified in params (if not none)
 * 2. The ZENDNNL_EMBAG_THREAD_ALGO environment variable
 *
 * @param params The embedding bag parameters
 * @return eb_thread_algo_t The selected thread algorithm
 */
inline static eb_thread_algo_t thread_algo_select() {
    using namespace zendnnl::common;

    // Get config instance and initialize from environment
    embag_config_t &embag_config = embag_config_t::instance();
    embag_config.set_env_thread_config();

    int32_t algo = static_cast<int32_t>(embag_config.get_thread_algo());

    // Default algorithm is table_threaded
    eb_thread_algo_t thread_algo = static_cast<eb_thread_algo_t>(algo);

    // TODO: Add auto_tuner thread algorithm selection
    if (thread_algo == eb_thread_algo_t::auto_tuner
            || thread_algo == eb_thread_algo_t::dynamic_dispatch) {
        thread_algo = eb_thread_algo_t::table_threaded;
    }
    return thread_algo;
}

/**
 * @brief Validate embedding bag input parameters
 */
inline static status_t validate_embag_inputs(const void *table,
        const void *indices, void *dst, const embag_params_t &params) {

    if (table == nullptr) {
        log_error("embedding_bag_direct: table pointer is null");
        return status_t::failure;
    }
    if (indices == nullptr) {
        log_error("embedding_bag_direct: indices pointer is null");
        return status_t::failure;
    }
    if (dst == nullptr) {
        log_error("embedding_bag_direct: destination pointer is null");
        return status_t::failure;
    }

    if (params.num_embeddings == 0) {
        log_error("embedding_bag_direct: num_embeddings cannot be zero");
        return status_t::failure;
    }
    if (params.embedding_dim == 0) {
        log_error("embedding_bag_direct: embedding_dim cannot be zero");
        return status_t::failure;
    }
    if (params.num_indices == 0) {
        log_error("embedding_bag_direct: num_indices cannot be zero");
        return status_t::failure;
    }
    if (params.num_bags == 0 && params.algo != embag_algo_t::none) {
        log_error(
                "embedding_bag_direct: num_bags cannot be zero for reduction "
                "ops");
        return status_t::failure;
    }
    if (params.dtypes.table == data_type_t::none) {
        log_error("embedding_bag_direct: table data type not specified");
        return status_t::failure;
    }
    if (params.dtypes.output == data_type_t::none) {
        log_error("embedding_bag_direct: output data type not specified");
        return status_t::failure;
    }

    return status_t::success;
}

/**
 * @brief Check every index against [0, num_embeddings)
 *
 * An index equal to a non-negative params.padding_idx is skipped by every
 * kernel and never reads the table, so it is accepted outside the row range.
 * A negative padding_idx (default -1) means padding is disabled, so negative
 * indices are always rejected.
 */
template <typename IndexType>
static bool embag_indices_in_range(
        const IndexType *indices, const embag_params_t &params) {
    const uint64_t num_embeddings = params.num_embeddings;
    const int64_t padding_idx = params.padding_idx;
    bool ok = true;
    for (uint64_t i = 0; i < params.num_indices; ++i) {
        const int64_t idx = static_cast<int64_t>(indices[i]);
        // A negative index fails the unsigned compare too.
        ok &= (padding_idx >= 0 && idx == padding_idx)
                || (idx >= 0 && static_cast<uint64_t>(idx) < num_embeddings);
    }
    return ok;
}

/**
 * @brief Check that the offsets split [0, num_indices) into num_bags
 *        non-overlapping, ordered bags
 *
 * Without include_last_offset the last bag implicitly ends at num_indices, so
 * only the num_bags leading offsets exist. With it, offsets[num_bags] is the
 * end of the last bag and may fall short of num_indices; indices past it
 * belong to no bag and are ignored.
 */
template <typename OffsetType>
static bool embag_offsets_valid(
        const OffsetType *offsets, const embag_params_t &params) {
    const int64_t num_indices = static_cast<int64_t>(params.num_indices);
    const uint64_t num_offsets
            = params.num_bags + (params.include_last_offset ? 1 : 0);
    int64_t prev = 0;
    bool ok = true;
    for (uint64_t i = 0; i < num_offsets; ++i) {
        const int64_t off = static_cast<int64_t>(offsets[i]);
        ok &= (off >= prev) && (off <= num_indices);
        prev = off;
    }
    return ok;
}

/**
 * @brief Reject indices and bag boundaries that the native kernels would
 *        use to read outside the table or the indices array
 *
 * The native kernels do not check their inputs. Call this before dispatching
 * to them, once per table in a grouped call and before any table writes its
 * output. It covers the index and offset types the native kernels accept
 * (s32 and s64); other types are left for the dispatch to reject as
 * unimplemented.
 *
 * @return status_t::success when every index lies in [0, num_embeddings)
 *         (or equals a non-negative padding_idx) and, for a reduction, the
 *         offsets are non-decreasing and bounded by num_indices (a final
 *         offset below num_indices is allowed with include_last_offset);
 *         status_t::failure otherwise. A negative index, including -1 with
 *         the default padding_idx = -1, is a failure.
 */
inline static status_t validate_embag_index_data(const void *indices,
        const void *offsets, const embag_params_t &params) {
    if (indices == nullptr) {
        log_error("embedding_bag_direct: indices pointer is null");
        return status_t::failure;
    }
    // The native kernels consume offsets whenever the pointer is non-null,
    // whatever the algo, so validate any supplied buffer. A reduction
    // additionally requires one.
    const bool has_offsets
            = (offsets != nullptr) || params.algo != embag_algo_t::none;
    if (has_offsets && offsets == nullptr) {
        log_error(
                "embedding_bag_direct: offsets required for reduction "
                "operations");
        return status_t::failure;
    }

    // Neither kernel family handles an index and offset pair of different
    // types. The reference kernel would silently drop the offsets.
    if (has_offsets && params.dtypes.indices != params.dtypes.offsets) {
        log_error(
                "embedding_bag_direct: indices and offsets must have the "
                "same data type");
        return status_t::failure;
    }

    bool indices_ok = true;
    if (params.dtypes.indices == data_type_t::s64) {
        indices_ok = embag_indices_in_range(
                static_cast<const int64_t *>(indices), params);
    } else if (params.dtypes.indices == data_type_t::s32) {
        indices_ok = embag_indices_in_range(
                static_cast<const int32_t *>(indices), params);
    }
    if (!indices_ok) {
        log_error(
                "embedding_bag_direct: an index is outside "
                "[0, num_embeddings)");
        return status_t::failure;
    }

    if (!has_offsets) { return status_t::success; }

    bool offsets_ok = true;
    if (params.dtypes.offsets == data_type_t::s64) {
        offsets_ok = embag_offsets_valid(
                static_cast<const int64_t *>(offsets), params);
    } else if (params.dtypes.offsets == data_type_t::s32) {
        offsets_ok = embag_offsets_valid(
                static_cast<const int32_t *>(offsets), params);
    }
    if (!offsets_ok) {
        log_error(
                "embedding_bag_direct: offsets must be non-decreasing and lie "
                "within [0, num_indices]");
        return status_t::failure;
    }
    return status_t::success;
}

/**
 * @brief Convert embag_algo_t to string for logging
 */
inline static const char *algo_to_string(embag_algo_t algo) {
    switch (algo) {
        case embag_algo_t::none: return "none";
        case embag_algo_t::sum: return "sum";
        case embag_algo_t::mean: return "mean";
        case embag_algo_t::max: return "max";
        default: return "unknown";
    }
}

/**
 * @brief Convert data_type_t to string for logging
 */
inline static const char *dtype_to_string(data_type_t dtype) {
    switch (dtype) {
        case data_type_t::none: return "none";
        case data_type_t::f32: return "f32";
        case data_type_t::f16: return "f16";
        case data_type_t::bf16: return "bf16";
        case data_type_t::s8: return "s8";
        case data_type_t::s4: return "s4";
        case data_type_t::u4: return "u4";
        default: return "unknown";
    }
}

/**
 * @brief Convert embag_kernel_t to string for logging
 *
 * @param kernel The kernel enum value
 * @return const char* string representation
 */
inline static const char *kernel_to_string(embag_kernel_t kernel) {
    switch (kernel) {
        case embag_kernel_t::none: return "none";
        case embag_kernel_t::dynamic_dispatch: return "dynamic_dispatch";
        case embag_kernel_t::native: return "native";
        case embag_kernel_t::reference: return "reference";
        default: return "unknown";
    }
}

/**
 * @brief Convert eb_thread_algo_t to string for logging
 *
 * @param algo The thread algorithm enum value
 * @return const char* string representation
 */
inline static const char *thread_algo_to_string(eb_thread_algo_t algo) {
    switch (algo) {
        case eb_thread_algo_t::none: return "none";
        case eb_thread_algo_t::dynamic_dispatch: return "dynamic_dispatch";
        case eb_thread_algo_t::auto_tuner: return "auto_tuner";
        case eb_thread_algo_t::table_threaded: return "table_threaded";
        case eb_thread_algo_t::batch_threaded: return "batch_threaded";
        case eb_thread_algo_t::ccd_threaded: return "ccd_threaded";
        case eb_thread_algo_t::hybrid_threaded: return "hybrid_threaded";
        default: return "unknown";
    }
}

/**
 * @brief Whether the native F16 FMA kernels may be used
 *
 * Local copy of the probe the reorder and normalization LOWOHA operators
 * keep in their own common headers. Callers guard the call site with
 * __GNUC__ >= 12 because the F16 intrinsics need GCC 12 or newer.
 */
inline bool can_use_f16_fma_kernel() {
#if !defined(ZENDNNL_NATIVE_F32_ACCUM)
    return zendnnl::common::zendnnl_platform_info().get_avx512_f16_status();
#else
    return false;
#endif
}

/**
 * @brief Whether an FP32-table, FP16-output sum must accumulate in FP32
 *
 * Unpadded sums of this type accumulate in FP32. The F16 FMA kernel
 * accumulates in FP16, and an FP32 value outside the FP16 range (for
 * example 70000) narrows to inf, so two rows of +70000 and -70000 would
 * sum to NaN. Such sums use the FP32-accumulating native kernel instead,
 * and the reference kernel follows the same choice. Padded sums keep the
 * F16 FMA kernel.
 */
inline bool f32_to_f16_sum_accumulates_f32(const embag_params_t &params) {
    return params.dtypes.table == data_type_t::f32
            && params.dtypes.output == data_type_t::f16
            && params.algo == embag_algo_t::sum && params.padding_idx < 0;
}

/**
 * @brief Whether this CPU can run the native AVX-512 kernels
 *
 * The kernels are compiled with avx512bw and avx512vl as well. Every CPU
 * with AVX-512F and AVX512-BF16 also has BW and VL, so those two are not
 * checked separately.
 */
inline bool can_use_avx512_embag_kernel() {
    const auto &platform = zendnnl::common::zendnnl_platform_info();
    return platform.get_avx512f_status() && platform.get_avx512_bf16_status();
}

/**
 * @brief Whether this CPU can run embag_avx2_kernel
 *
 * Covers FP32 and BF16 tables and outputs. The kernel is compiled for avx2
 * and fma. FMA3 is implied by AVX2, so the AVX2 status is the runtime gate.
 */
inline bool can_use_avx2_embag_kernel() {
    return zendnnl::common::zendnnl_platform_info().get_avx2_status();
}

/**
 * @brief Whether ZENDNNL_EMBAG_ISA=avx2 asks for the AVX2 kernel
 *
 * Lets the path that CPUs without AVX-512 take run on AVX-512 hosts for
 * testing. Read on every call.
 */
inline bool embag_isa_env_requests_avx2() {
    const char *env = std::getenv("ZENDNNL_EMBAG_ISA");
    if (env == nullptr) { return false; }
    std::string isa(env);
    std::transform(isa.begin(), isa.end(), isa.begin(),
            [](unsigned char c) { return std::tolower(c); });
    return isa == "avx2";
}

/**
 * @brief Integer division rounding up
 * @param x Dividend
 * @param y Divisor
 * @return Ceiling of x/y
 */
inline int64_t divup(int64_t x, int64_t y) {
    return (x + y - 1) / y;
}

/** Convert float16 (stored as uint16_t) to float32. */
inline float half_to_float(uint16_t h) {
    uint32_t sign = (h >> 15) & 0x1;
    uint32_t exponent = (h >> 10) & 0x1F;
    uint32_t mantissa = h & 0x3FF;
    uint32_t f_bits;

    if (exponent == 0) {
        if (mantissa == 0) {
            f_bits = sign << 31; // Zero
        } else {
            int32_t exp_signed = 1;

            while ((mantissa & 0x400) == 0) {
                mantissa <<= 1;
                exp_signed--;
            }
            mantissa &= 0x3FF;
            exp_signed += 127 - 15; // Add bias

            exponent = static_cast<uint32_t>(exp_signed);
            f_bits = (sign << 31) | (exponent << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1F) {
        f_bits = (sign << 31) | (0xFF << 23) | (mantissa << 13);
    } else {
        exponent += 127 - 15;
        f_bits = (sign << 31) | (exponent << 23) | (mantissa << 13);
    }

    float result;
    std::memcpy(&result, &f_bits, sizeof(result));
    return result;
}

} // namespace embag
} // namespace lowoha
} // namespace zendnnl

#endif // _LOWOHA_EMBAG_COMMON_HPP
