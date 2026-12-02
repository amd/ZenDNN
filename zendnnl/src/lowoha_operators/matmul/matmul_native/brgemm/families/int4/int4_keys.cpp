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
    return native_bind<&native_config_t::int4, Cfg, &heuristic_params_t::int4,
            Params>();
}

using c = native_int4_config_t;
using p = native_int4_params_t;

} // namespace

const native_key_field_t kNativeInt4KeyFields[] = {
        field<&c::l1_pct, &p::l1_pct>(),
        field<&c::cm_min_m, &p::cm_min_m>(),
};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
