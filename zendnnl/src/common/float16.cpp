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

#include "float16.hpp"

namespace zendnnl {
namespace common {

void float16_t::f16_to_f32_buf(
        const uint16_t *f16_buf, float *f32_buf, int64_t size_) {
    for (int64_t j = 0; j < size_; ++j) {
        f32_buf[j] = float16_t::f16_to_f32_val(f16_buf[j]);
    }
}

void float16_t::f32_to_f16(
        const float *f32_buf, uint16_t *f16_buf, int64_t size_) {
    for (int64_t j = 0; j < size_; ++j) {
        f16_buf[j] = f32_to_f16_val(f32_buf[j]);
    }
}

void float16_t::f32_to_f16(
        const float *f32_buf, float16_t *f16_buf, int64_t size_) {
    for (int64_t j = 0; j < size_; ++j) {
        f16_buf[j] = float16_t::from_bits(f32_to_f16_val(f32_buf[j]));
    }
}

} //namespace common
} //namespace zendnnl
