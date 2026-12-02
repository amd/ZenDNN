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

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config_fields.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

namespace {

template <auto Cfg, auto Params>
constexpr native_key_field_t field() {
    return native_bind<&native_config_t::bf16, Cfg, &heuristic_params_t::bf16,
            Params>();
}

using c = native_bf16_config_t;
using p = native_bf16_params_t;

} // namespace

const native_key_field_t kNativeBf16KeyFields[] = {
        field<&c::narrow_n, &p::narrow_n>(),
        field<&c::narrow_n_min_m, &p::narrow_n_min_m>(),
        field<&c::traversal, &p::traversal>(),
        field<&c::superblock, &p::superblock>(),
        field<&c::sb_kib, &p::sb_kib>(),
};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
