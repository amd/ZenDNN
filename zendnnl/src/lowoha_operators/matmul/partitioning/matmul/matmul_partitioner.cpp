/*******************************************************************************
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

#include "matmul_partitioner.hpp"

#include "lowoha_operators/matmul/backends/onednn/onednn_kernel.hpp"
#include "lowoha_operators/matmul/backends/reference/reference_kernel.hpp"
#include "lowoha_operators/matmul/lowoha_matmul.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {

void execute_partitioned_matmul(const char layout, const char trans_input,
        const char trans_weight, const void *src, const void *weight, void *dst,
        const void *bias, matmul_partition_config_t &config,
        matmul_params &params, matmul_batch_params_t &batch_params,
        bool is_weights_const, float alpha, float beta) {
#if ZENDNNL_DEPENDS_ONEDNN
    if (config.kernel == matmul_algo_t::onednn
            || config.kernel == matmul_algo_t::onednn_blocked) {
        apilog_info(
                "Given combination is not supported for matmul parallel "
                "primitive, executing matmul LOWOHA kernel with OneDNN "
                "fallback, algo: ",
                static_cast<int>(config.kernel));
        matmul_onednn_wrapper(trans_input, trans_weight, config.M, config.N,
                config.K, alpha, src, config.lda, weight, config.ldb, beta, dst,
                config.ldc, params, batch_params, bias, config.kernel,
                is_weights_const);
        return;
    }
#endif

    if (config.kernel == matmul_algo_t::reference) {
        apilog_info(
                "Given combination is not supported for matmul parallel "
                "primitive, executing matmul LOWOHA kernel with reference "
                "fallback, algo: ",
                static_cast<int>(config.kernel));
        reference_matmul_execute(layout, trans_input == 't',
                trans_weight == 't', config.M, config.N, config.K, alpha, src,
                config.lda, weight, config.ldb, bias, beta, dst, config.ldc,
                is_weights_const, batch_params, params);
        return;
    }

#if !ZENDNNL_DEPENDS_AOCLDLP
    config.kernel = matmul_algo_t::reference;
    apilog_info(
            "Given combination is not supported for matmul parallel "
            "primitive, executing matmul LOWOHA kernel with reference "
            "fallback, algo: ",
            static_cast<int>(config.kernel));
    reference_matmul_execute(layout, trans_input == 't', trans_weight == 't',
            config.M, config.N, config.K, alpha, src, config.lda, weight,
            config.ldb, bias, beta, dst, config.ldc, is_weights_const,
            batch_params, params);
#else
    config.kernel = matmul_algo_t::aocl_dlp;
    apilog_info(
            "Given combination is not supported for matmul parallel primitive, "
            "executing matmul LOWOHA kernel with DLP fallback, algo: ",
            static_cast<int>(config.kernel));
    matmul_kernel_wrapper(layout, trans_input, trans_weight, config.M, config.N,
            config.K, alpha, src, config.lda, weight, config.ldb, beta, dst,
            config.ldc, params.dtypes, config.kernel, params.mem_format_a,
            params.mem_format_b, params, batch_params, bias, is_weights_const);
#endif
}

} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
