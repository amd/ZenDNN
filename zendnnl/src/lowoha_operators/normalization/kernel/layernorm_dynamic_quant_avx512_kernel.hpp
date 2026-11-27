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

#ifndef _LAYERNORM_DYNAMIC_QUANT_AVX512_KERNEL_HPP
#define _LAYERNORM_DYNAMIC_QUANT_AVX512_KERNEL_HPP

#include "lowoha_operators/normalization/lowoha_normalization_utils.hpp"

namespace zendnnl {
namespace lowoha {
namespace normalization {

/// BF16 LayerNorm / GatedLayerNorm with direct per-row S8 output and scales.
/// The normalized value is quantized directly from FP32; it is not rounded to
/// BF16 first.
status_t layer_norm_dynamic_quant_avx512(const void *input, void *output,
        const void *gamma, const void *beta, norm_params &params);

} // namespace normalization
} // namespace lowoha
} // namespace zendnnl

#endif // _LAYERNORM_DYNAMIC_QUANT_AVX512_KERNEL_HPP
