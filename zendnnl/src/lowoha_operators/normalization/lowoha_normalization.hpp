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

#ifndef _LOWOHA_NORMALIZATION_HPP
#define _LOWOHA_NORMALIZATION_HPP

#include <cmath>
#include <cstring>
#include "common/zendnnl_api.hpp"
#include "lowoha_operators/normalization/lowoha_normalization_utils.hpp"

namespace zendnnl {
namespace lowoha {
namespace normalization {

/**
 * @brief Execute normalization (LayerNorm / RMSNorm / BatchNorm /
 *        FusedAddRMSNorm / FusedLayerNormAdd / FusedGatedLayerNorm /
 *        RMSNormAddRMSNorm) via the unified LOWOHA low-overhead API.
 *
 * This is the user API for all normalization
 * variants. The caller supplies already-flattened dimensions in @c params,
 * together with the norm type, data types, and other configuration; this
 * function validates the request and dispatches to the appropriate kernel.
 *
 * Required fields in @c params before calling:
 *   - norm_type   : LAYER_NORM, RMS_NORM, BATCH_NORM, FUSED_ADD_RMS_NORM,
 *                   FUSED_LAYER_NORM_ADD, FUSED_GATED_LAYER_NORM, or
 *                   RMS_NORM_ADD_RMS_NORM
 *   - batch       : product of outer (non-normalized) dimensions
 *   - norm_size   : product of normalized trailing dimensions
 *   - num_channels: channel count for BatchNorm
 *   - src_dt      : source data type (f32, bf16, or f16)
 *   - dst_dt      : destination data type (f32, bf16, or f16; cannot mix
 *                   f16 with bf16 between src and dst)
 *   - epsilon     : numerical-stability constant (e.g. 1e-5f)
 *   - use_scale   : whether gamma is applied (and, for RMSNormAddRMSNorm,
 *                   beta as the second scale)
 *   - use_shift   : whether beta is applied (ignored by RMSNorm /
 *                   FusedAddRMSNorm / RMSNormAddRMSNorm)
 *   - algorithm   : norm_algo_t::none for auto-select, or a specific backend
 *
 * Inference formulas:
 *
 *   LayerNorm:        y = gamma * (x - mean) / sqrt(var + eps) + beta
 *                     (mean, var computed on-the-fly from the input per sample)
 *
 *   RMSNorm:          y = gamma * x / sqrt(mean(x^2) + eps)
 *                     (RMS computed on-the-fly from the input per sample)
 *
 *   BatchNorm:        y = gamma * (x - running_mean) / sqrt(running_var + eps) + beta
 *                     (uses pre-computed running statistics from training)
 *
 *   FusedAddRMSNorm:  residual[i] += input[i]          (in-place)
 *                     y = gamma * residual / sqrt(mean(residual^2) + eps)
 *                     (fuses residual addition with RMSNorm in a single call)
 *
 *   FusedLayerNormAdd: y = gamma * (x - mean) / sqrt(var + eps) + beta + residual[i]
 *                     (LayerNorm followed by a residual add; residual is a
 *                      read-only addend in the output domain, element type
 *                      dst_dt, added right before the store)
 *
 *   RMSNormAddRMSNorm: residual[i] += gamma * x / sqrt(mean(x^2) + eps)
 *                      y = beta * residual / sqrt(mean(residual^2) + eps)
 *                      (sandwich-norm boundary: post-norm, residual add and
 *                      pre-norm in a single call; beta is the second scale)
 *
 * Optional normalization dynamic-quant output:
 *   For LAYER_NORM, FUSED_GATED_LAYER_NORM, RMS_NORM or
 *   FUSED_ADD_RMS_NORM, set
 *   params.quantized_output.enabled=true, params.dst_dt=s8, and provide
 *   params.quantized_output.scale. The output buffer then receives symmetric
 *   per-token S8 values and scale[b] receives one scale for row b. For
 *   FUSED_GATED_LAYER_NORM one scale covers every requested output slice:
 *     scale[b] = max(abs(norm_output(row_b))) / 127
 *     output[b,i] = nearbyint(norm_output(row_b)[i] / scale[b])
 *   norm_output is the FP32 normalized value: it is not rounded to BF16
 *   before quantization, and no intermediate normalized tensor is written.
 *   The scale buffer must not overlap any other buffer used by the call.
 *
 * @param input             Pointer to input tensor data (read-only).
 *                          Element type must match params.src_dt.
 * @param output            Pointer to output tensor data (same shape as input).
 *                          Element type must match params.dst_dt. In quantized
 *                          normalization output mode this is an S8 buffer.
 *                          RMSNormAddRMSNorm: may alias input when
 *                          params.src_dt == params.dst_dt.
 * @param gamma             Pointer to scale (gamma) parameters (read-only)
 *                          - LayerNorm / RMSNorm / FusedAddRMSNorm / FusedLayerNormAdd /
 *                            RMSNormAddRMSNorm: shape = [norm_size]
 *                          - BatchNorm:           shape = [num_channels]
 *                          May be nullptr if params.use_scale == false.
 * @param beta              Pointer to shift (beta) parameters (read-only)
 *                          - LayerNorm / FusedLayerNormAdd:  shape = [norm_size]
 *                          - BatchNorm:  shape = [num_channels]
 *                          - RMSNorm / FusedAddRMSNorm: unused (may be nullptr)
 *                          May be nullptr if params.use_shift == false, except:
 *                          - RMSNormAddRMSNorm: the second norm's scale,
 *                            shape = [norm_size], element type params.beta_dt.
 *                            Required if params.use_scale == true, regardless
 *                            of params.use_shift.
 * @param running_mean      (BatchNorm only) Pre-computed per-channel mean from
 *                          training, shape = [num_channels]. Required for BatchNorm.
 *                          nullptr for all other norm types.
 * @param running_var       (BatchNorm only) Pre-computed per-channel variance from
 *                          training, shape = [num_channels]. Required for BatchNorm.
 *                          nullptr for all other norm types.
 * @param residual          Residual buffer. Semantics depend on norm_type:
 *                          - FUSED_ADD_RMS_NORM: updated in-place; on return
 *                            residual[i] = old_residual[i] + input[i], and the
 *                            normalized output is computed from it. Same shape
 *                            and element type as the input (params.src_dt).
 *                          - FUSED_LAYER_NORM_ADD: read-only addend applied to
 *                            the LayerNorm output (y += residual). Same shape as
 *                            the output and element type params.dst_dt. Must not
 *                            alias the output buffer.
 *                          - RMS_NORM_ADD_RMS_NORM: updated in-place; on return
 *                            residual[i] = old_residual[i]
 *                            + rms_norm(input, gamma)[i], and the output is
 *                            rms_norm(residual, beta). Element type
 *                            params.dst_dt. Must not alias input or output.
 *                          Required for the three fused types; nullptr
 *                          otherwise.
 * @param params            Normalization parameters (type, flattened dims,
 *                          data types, and optional quantized-output scale).
 *                          Must have batch, norm_size, and norm_type populated.
 *
 * @return status_t::success on success,
 *         status_t::isa_unsupported if an f16 buffer is used on a host
 *         without AVX512-FP16 (except for the reference-only paths —
 *         algorithm == norm_algo_t::reference or BatchNorm — which convert f16
 *         in software, or when built with -DZENDNNL_NATIVE_F32_ACCUM=ON, where
 *         f16 storage is converted via F16C in the FP32 kernel),
 *         or status_t::failure otherwise.
 */
ZENDNNL_API status_t normalization_direct(const void *input, void *output,
        const void *gamma, const void *beta, const void *running_mean,
        const void *running_var, void *residual, norm_params &params);

/**
 * @brief Kernel dispatcher – selects and invokes the appropriate backend
 *        for the requested normalization type.
 *
 * @param input             Input tensor data (read-only)
 * @param output            Output tensor data
 * @param gamma             Scale parameter data (read-only, may be nullptr)
 * @param beta              Shift parameter data (read-only, may be nullptr);
 *                          the second scale for RMSNormAddRMSNorm
 * @param running_mean      Pre-computed running mean (BatchNorm only, read-only)
 * @param running_var       Pre-computed running variance (BatchNorm only, read-only)
 * @param residual          Residual buffer. FusedAddRMSNorm: modified in-place,
 *                          same shape/element type as input. FusedLayerNormAdd:
 *                          read-only addend, element type dst_dt.
 *                          RMSNormAddRMSNorm: modified in-place, element type
 *                          dst_dt. nullptr otherwise.
 * @param params            Normalization parameters
 *
 * @return status_t::success, status_t::failure, or status_t::unimplemented
 *         (consumed internally to fall through to the FP32 AVX-512 kernel).
 */
status_t normalization_kernel_wrapper(const void *input, void *output,
        const void *gamma, const void *beta, const void *running_mean,
        const void *running_var, void *residual, norm_params &params);

} // namespace normalization
} // namespace lowoha
} // namespace zendnnl

#endif // _LOWOHA_NORMALIZATION_HPP
