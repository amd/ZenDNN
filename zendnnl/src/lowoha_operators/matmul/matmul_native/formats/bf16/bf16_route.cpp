/*******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 ******************************************************************************/

#include "lowoha_operators/matmul/matmul_native/formats/bf16/bf16_route.hpp"

#include "lowoha_operators/matmul/lowoha_common.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

bool native_bf16_default_call(const matmul_params &params) {
    return params.dtypes.src == data_type_t::bf16;
}

bool native_bf16_default_kernel(data_type_t src, data_type_t dst) {
    return src == data_type_t::bf16
            && (dst == data_type_t::f32 || dst == data_type_t::bf16);
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
