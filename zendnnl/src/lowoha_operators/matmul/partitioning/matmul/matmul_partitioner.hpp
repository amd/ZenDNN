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

#ifndef MATMUL_PARTITIONER_HPP
#define MATMUL_PARTITIONER_HPP

#include "lowoha_operators/matmul/lowoha_common.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {

/**
 * @brief Configuration for the optional 2D matrix-multiplication partitioner.
 */
struct matmul_partition_config_t {
    int M;
    int N;
    int K;
    int num_threads;
    matmul_algo_t kernel;
    size_t src_type_size;
    size_t out_type_size;
    int lda;
    int ldb;
    int ldc;
    bool transA;
    bool transB;
    matmul_data_types dtypes;
};

/**
 * @brief Execute a 2D matmul through the explicitly selected backend.
 */
void execute_partitioned_matmul(const char layout, const char trans_input,
        const char trans_weight, const void *src, const void *weight, void *dst,
        const void *bias, matmul_partition_config_t &config,
        matmul_params &params, matmul_batch_params_t &batch_params,
        bool is_weights_const, float alpha, float beta);

} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_PARTITIONER_HPP
