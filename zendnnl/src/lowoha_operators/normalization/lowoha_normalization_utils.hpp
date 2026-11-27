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

#ifndef _LOWOHA_NORMALIZATION_UTILS_HPP
#define _LOWOHA_NORMALIZATION_UTILS_HPP

#include <cstdint>
#include <string>
#include "common/logging.hpp"
#include "common/zendnnl_global.hpp"
#include "lowoha_operators/normalization/lowoha_normalization_common.hpp"

namespace zendnnl {
namespace lowoha {
namespace normalization {

using namespace zendnnl::common;

/**
 * @brief Validate normalization inputs
 *
 * Checks that input, output, and optional parameter pointers are valid,
 * that data types are supported, and that dimensions are consistent
 * for the selected normalization type.
 *
 * For BatchNorm inference, running_mean and running_var are required.
 * For FusedAddRMSNorm, a non-null writable residual buffer is required.
 * For FusedLayerNormAdd, a non-null read-only residual buffer is required and
 * must not alias the output buffer.
 *
 * @param input         Input tensor pointer (read-only)
 * @param output        Output tensor pointer
 * @param gamma         Gamma (scale) parameter pointer (may be nullptr if !use_scale)
 * @param beta          Beta (shift) parameter pointer (may be nullptr if !use_shift
 *                      or RMSNorm/FusedAddRMSNorm)
 * @param running_mean  Pre-computed running mean (required for BatchNorm, nullptr otherwise)
 * @param running_var   Pre-computed running variance (required for BatchNorm, nullptr otherwise)
 * @param residual      Residual buffer (required for FUSED_ADD_RMS_NORM and
 *                      FUSED_LAYER_NORM_ADD, nullptr otherwise).
 *                      - FUSED_ADD_RMS_NORM: writable; updated in-place
 *                        (residual[i] += input[i]); same shape and element type as
 *                        the input (params.src_dt).
 *                      - FUSED_LAYER_NORM_ADD: read-only addend in the output domain
 *                        (element type params.dst_dt); must not alias the output.
 * @param params        Normalization parameters
 * @return status_t::success if valid, status_t::failure otherwise
 */
status_t validate_normalization_inputs(const void *input, const void *output,
        const void *gamma, const void *beta, const void *running_mean,
        const void *running_var, const void *residual,
        const norm_params &params);

/**
 * @brief Validate the row strides and the gated-LayerNorm parameters.
 *
 * O(1) checks run on every call (not diagnostics-gated): non-zero strides are
 * only meaningful for FUSED_GATED_LAYER_NORM and must be >= norm_size, every
 * norm_params::gated field must keep its default on the other types, and the
 * gated type needs a non-null gate of type f32, bf16 or f16.
 *
 * @return status_t::success or status_t::failure
 */
status_t validate_gated_norm_params(const norm_params &params);

/**
 * @brief Validate the optional S8 plus per-token-scale RMSNorm output mode.
 *
 * Quantized output is supported only for RMS_NORM and FUSED_ADD_RMS_NORM with
 * BF16 source storage, S8 destination storage, and an f32 or bf16 scale buffer.
 * The checks are O(1) and run on every call so invalid production calls cannot
 * silently enter a floating-point output kernel with an S8 destination.
 */
status_t validate_quantized_norm_params(const norm_params &params);

/**
 * @brief Convert norm_type_t to a string
 *
 * @param type  The normalization type enum value
 * @return A string representation (e.g. "LayerNorm", "RMSNorm", "BatchNorm",
 *         "FusedAddRMSNorm", "FusedLayerNormAdd", "RMSNormAddRMSNorm")
 */
std::string norm_type_to_str(norm_type_t type);

/**
 * @brief Convert norm_algo_t enum to string representation.
 */
const char *algo_to_string(norm_algo_t algo);

/**
 * @brief Resolve the normalization algorithm (none -> dynamic_dispatch).
 *
 * Writes the resolved value back to params.algorithm. Unknown values are
 * left unchanged and returned as-is so the caller fails the dispatch.
 */
norm_algo_t algo_select(norm_params &params);

} // namespace normalization
} // namespace lowoha
} // namespace zendnnl

#endif // _LOWOHA_NORMALIZATION_UTILS_HPP
