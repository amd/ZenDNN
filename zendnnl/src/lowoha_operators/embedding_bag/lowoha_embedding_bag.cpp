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

#include "lowoha_embedding_bag.hpp"
#include "dispatch_kernel.hpp"
#include "lowoha_embag_ref_kernel.hpp"
#include "lowoha_operators/common/omp_thread_control.hpp"
#include "lowoha_operators/matmul/lowoha_matmul_utils.hpp"

#include <atomic>
#include <cstdint>
#include <sstream>
#include <vector>

namespace zendnnl {
namespace lowoha {
namespace embag {

using namespace ::zendnnl::common;
using namespace ::zendnnl::profile;

status_t embedding_bag_direct(const void *table, const void *indices,
        const void *offsets, const float *weights, void *dst,
        embag_params_t params) {
    // Create profiler instance for timing
    profiler_t profiler;
    bool is_profile = is_profile_enabled();
    if (is_profile) { profiler.tbp_start(); }

    status_t status = status_t::success;
    int32_t num_threads = params.num_threads;
    // Apply params.kernel or ZENDNNL_EMBAG_ALGO before dispatch so the
    // reference and native paths both see the resolved backend.
    kernel_select(params);
    // Reference kernel implementation
    if (params.kernel == embag_kernel_t::reference) {
        if (params.algo != embag_algo_t::none && offsets == nullptr) {
            log_error(
                    "embedding_bag_direct: offsets required for reduction "
                    "operations");
            return status_t::failure;
        }
        status = embedding_bag_ref_direct(
                table, indices, offsets, weights, dst, params);
    } else {
        if (validate_embag_inputs(table, indices, dst, params)
                != status_t::success) {
            return status_t::failure;
        }

        const bool is_f16 = (params.dtypes.table == data_type_t::f16
                || params.dtypes.output == data_type_t::f16);
        if (is_f16 && !zendnnl_platform_info().get_avx512_f16_status()) {
            apilog_warning(
                    "F16 data type is not supported on this platform "
                    "(requires AVX512-FP16).");
            return status_t::isa_unsupported;
        }

        if (params.algo != embag_algo_t::none && offsets == nullptr) {
            log_error(
                    "embedding_bag_direct: offsets required for reduction "
                    "operations");
            return status_t::failure;
        }

        // The native kernels read the table and indices without bounds
        // checks.
        if (params.is_weights && weights == nullptr) {
            log_error(
                    "embedding_bag_direct: weights required when is_weights is "
                    "true");
            return status_t::failure;
        }
        if (validate_embag_index_data(indices, offsets, params)
                != status_t::success) {
            return status_t::failure;
        }

        const embag_backend_t backend
                = select_embag_backend(params, embag_avx512_allowed());

        const int32_t omp_mt = thread_guard::max_threads();
        num_threads = resolve_num_threads(num_threads, omp_mt);
        thread_guard tg(num_threads, omp_mt);

        // Dispatch to the appropriate kernel
        status = dispatch_avx512_kernel(
                table, indices, offsets, weights, dst, params, backend);
    }

    if (is_profile) { profiler.tbp_stop(); }

    if (apilog_info_enabled() || is_profile) {
        [[maybe_unused]] std::ostringstream ss;
        ss << "LOWOHA embedding_bag_direct: "
           << "num_embeddings=" << params.num_embeddings
           << ", embedding_dim=" << params.embedding_dim
           << ", num_indices=" << params.num_indices
           << ", num_bags=" << params.num_bags
           << ", algo=" << algo_to_string(params.algo)
           << ", table_dtype=" << dtype_to_string(params.dtypes.table)
           << ", output_dtype=" << dtype_to_string(params.dtypes.output)
           << ", num_threads=" << num_threads
           << ", kernel=" << kernel_to_string(params.kernel);
        apilog_info(ss.str());
        if (is_profile) {
            profilelog_verbose(ss.str(), ", time=", profiler.tbp_elapsedtime(),
                    profiler.get_res_str());
        }
    }
    return status;
}

// Embedding bag direct implementation
status_t embedding_direct(const void *table, const void *indices,
        const float *weights, void *dst, embag_params_t params) {

    params.algo = embag_algo_t::none;
    return embedding_bag_direct(table, indices, nullptr, weights, dst, params);
}

// Success does not touch the atomic. The first failure to arrive is kept.
static void record_first_failure(
        std::atomic<int32_t> &combined, status_t op_status) {
    if (op_status == status_t::success) { return; }
    int32_t expected = static_cast<int32_t>(status_t::success);
    combined.compare_exchange_strong(expected, static_cast<int32_t>(op_status),
            std::memory_order_relaxed);
}

// Group embedding bag direct implementation
status_t group_embedding_bag_direct(const std::vector<const void *> &tables,
        const std::vector<const void *> &indices,
        const std::vector<const void *> &offsets,
        const std::vector<const float *> &weights,
        const std::vector<void *> &dsts,
        const std::vector<embag_params_t> &params) {

    // Create profiler instance for timing
    profiler_t profiler;
    bool is_profile = is_profile_enabled();
    if (is_profile) { profiler.tbp_start(); }

    const int num_tables = static_cast<int>(tables.size());

    // Validate that all vectors have the same size
    if (indices.size() != static_cast<size_t>(num_tables)
            || offsets.size() != static_cast<size_t>(num_tables)
            || weights.size() != static_cast<size_t>(num_tables)
            || dsts.size() != static_cast<size_t>(num_tables)
            || params.size() != static_cast<size_t>(num_tables)) {
        log_error(
                "group_embedding_bag_direct: all input vectors must have the "
                "same size");
        return status_t::failure;
    }

    // Resolve each table and pick its kernel before running any of them, so
    // a table that no kernel this CPU can run covers fails the call before
    // other tables write their output. The scalar reference kernel does not
    // use AVX512-FP16 (embedding_bag_direct already skips this gate for it).
    // Native F16 does.
    std::vector<embag_params_t> mutable_params = params;
    std::vector<embag_backend_t> backends(num_tables);
    const bool has_f16_isa = zendnnl_platform_info().get_avx512_f16_status();
    const bool avx512_allowed = embag_avx512_allowed();
    for (int i = 0; i < num_tables; ++i) {
        kernel_select(mutable_params[i]);
        const bool is_f16 = (mutable_params[i].dtypes.table == data_type_t::f16
                || mutable_params[i].dtypes.output == data_type_t::f16);
        if (is_f16 && !has_f16_isa
                && mutable_params[i].kernel != embag_kernel_t::reference) {
            apilog_warning(
                    "group_embedding_bag_direct: F16 data type is not "
                    "supported "
                    "on this platform (requires AVX512-FP16). Failing table "
                    "index = ",
                    i);
            return status_t::isa_unsupported;
        }
        backends[i] = select_embag_backend(mutable_params[i], avx512_allowed);
        if (backends[i] == embag_backend_t::unsupported) {
            log_error("group_embedding_bag_direct: no kernel for ",
                    dtype_to_string(mutable_params[i].dtypes.table),
                    " table with ",
                    dtype_to_string(mutable_params[i].dtypes.output),
                    " output on this platform. Failing table index = ", i);
            return status_t::isa_unsupported;
        }
        // Neither the native nor the reference kernels bounds-check the
        // table, indices or offsets. Reject bad indices and offsets here,
        // before any table writes its output.
        if (validate_embag_inputs(
                    tables[i], indices[i], dsts[i], mutable_params[i])
                != status_t::success) {
            log_error(
                    "group_embedding_bag_direct: invalid input. Failing table "
                    "index = ",
                    i);
            return status_t::failure;
        }
        if (mutable_params[i].is_weights && weights[i] == nullptr) {
            log_error(
                    "group_embedding_bag_direct: weights required when "
                    "is_weights is true. Failing table index = ",
                    i);
            return status_t::failure;
        }
        if (validate_embag_index_data(indices[i], offsets[i], mutable_params[i])
                != status_t::success) {
            log_error(
                    "group_embedding_bag_direct: invalid indices or "
                    "offsets. Failing table index = ",
                    i);
            return status_t::failure;
        }
    }

    // Read environment configuration
    using namespace zendnnl::common;
    embag_config_t &embag_config = embag_config_t::instance();
    embag_config.set_env_thread_config();

    const int32_t omp_mt = thread_guard::max_threads();
    const int32_t eb_thread_qty
            = resolve_num_threads(params[0].num_threads, omp_mt);
    thread_guard tg(eb_thread_qty, omp_mt);
    eb_thread_algo_t thread_algo = thread_algo_select();
    const char *thread_type = thread_algo_to_string(thread_algo);

    // Touched only when an operation fails, so the success path stays local.
    std::atomic<int32_t> group_status {static_cast<int32_t>(status_t::success)};

    // Thread algorithm dispatch
    if (thread_algo == eb_thread_algo_t::ccd_threaded) {
        // CCD-aware threading with nested parallelism
        scoped_active_levels active_levels_guard(2);
        int ccd_num_threads = CCD_NUM_THREADS;
        int32_t outer_threads = (eb_thread_qty % ccd_num_threads) == 0
                ? eb_thread_qty / ccd_num_threads
                : ((eb_thread_qty / ccd_num_threads) + 1);
        int32_t rem = (eb_thread_qty % ccd_num_threads) == 0
                ? ccd_num_threads
                : eb_thread_qty % ccd_num_threads;
        int32_t loopCount = (num_tables % outer_threads) == 0
                ? num_tables / outer_threads
                : ((num_tables / outer_threads) + 1);

#pragma omp parallel num_threads(outer_threads)
        {
            int32_t inner_threads = ccd_num_threads;
            int32_t thid = omp_get_thread_num();
            if (thid == outer_threads - 1) { inner_threads = rem; }

            const int32_t task_max = omp_get_max_threads();
            for (int32_t i = 0; i < loopCount; i++) {
                int threadOffset = thid + (i * outer_threads);
                if (threadOffset >= num_tables) { break; }

                thread_guard inner_guard(inner_threads, task_max);
                record_first_failure(group_status,
                        dispatch_avx512_kernel(tables[threadOffset],
                                indices[threadOffset], offsets[threadOffset],
                                weights[threadOffset], dsts[threadOffset],
                                mutable_params[threadOffset],
                                backends[threadOffset]));
            }
        }
    } else if (num_tables < eb_thread_qty
            && thread_algo == eb_thread_algo_t::hybrid_threaded) {
        // Hybrid threading when tables < threads
        int32_t outer_threads = num_tables;
        int32_t rem = eb_thread_qty % num_tables;

#pragma omp parallel num_threads(outer_threads)
        {
            int32_t inner_threads = eb_thread_qty / num_tables;
            int32_t threadOffset = omp_get_thread_num();
            if (threadOffset < rem) { inner_threads++; }

            thread_guard inner_guard(inner_threads);
            record_first_failure(group_status,
                    dispatch_avx512_kernel(tables[threadOffset],
                            indices[threadOffset], offsets[threadOffset],
                            weights[threadOffset], dsts[threadOffset],
                            mutable_params[threadOffset],
                            backends[threadOffset]));
        }
    } else if (thread_algo == eb_thread_algo_t::table_threaded) {
        // Thread-per-table parallelism
        int32_t loopCount = (num_tables % eb_thread_qty) == 0
                ? num_tables / eb_thread_qty
                : ((num_tables / eb_thread_qty) + 1);

#pragma omp parallel num_threads(eb_thread_qty)
        {
            for (int32_t i = 0; i < loopCount; i++) {
                int32_t threadOffset
                        = omp_get_thread_num() + (i * eb_thread_qty);
                if (threadOffset >= num_tables) { break; }

                record_first_failure(group_status,
                        dispatch_avx512_kernel(tables[threadOffset],
                                indices[threadOffset], offsets[threadOffset],
                                weights[threadOffset], dsts[threadOffset],
                                mutable_params[threadOffset],
                                backends[threadOffset]));
            }
        }
    }

    else {
        // Default: batch_threaded - Sequential tables with batch-level threading
        for (int32_t i = 0; i < num_tables; i++) {
            record_first_failure(group_status,
                    dispatch_avx512_kernel(tables[i], indices[i], offsets[i],
                            weights[i], dsts[i], mutable_params[i],
                            backends[i]));
        }
    }

    if (is_profile) { profiler.tbp_stop(); }

    if (apilog_info_enabled() || is_profile) {
        [[maybe_unused]] std::ostringstream ss;
        ss << "LOWOHA group_embedding_bag_direct: "
           << "num_tables=" << num_tables << ", eb_thread_qty=" << eb_thread_qty
           << ", thread_algo=" << thread_type;
        apilog_info(ss.str());
        if (is_profile) {
            profilelog_verbose(ss.str(), ", time=", profiler.tbp_elapsedtime(),
                    profiler.get_res_str());
        }
    }

    return static_cast<status_t>(group_status.load(std::memory_order_relaxed));
}

} // namespace embag
} // namespace lowoha
} // namespace zendnnl
