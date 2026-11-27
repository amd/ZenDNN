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

#ifndef _RMSNORM_DYNAMIC_QUANT_AVX512_KERNEL_HPP
#define _RMSNORM_DYNAMIC_QUANT_AVX512_KERNEL_HPP

#include "lowoha_operators/normalization/lowoha_normalization_utils.hpp"

namespace zendnnl {
namespace lowoha {
namespace normalization {

/**
 * @brief BF16 RMSNorm / FusedAddRMSNorm with direct symmetric S8 output.
 *
 * Writes one scale per row through params.quantized_output.scale. The
 * normalized value is quantized directly from FP32: it is neither rounded to
 * BF16 nor written to memory before the absmax reduction and quantization.
 */
status_t rms_norm_dynamic_quant_avx512(const void *input, void *output,
        void *residual, const void *gamma, norm_params &params);

} // namespace normalization
} // namespace lowoha
} // namespace zendnnl

#endif // _RMSNORM_DYNAMIC_QUANT_AVX512_KERNEL_HPP
