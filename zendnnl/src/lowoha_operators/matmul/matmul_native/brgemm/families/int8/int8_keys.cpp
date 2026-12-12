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
    return native_bind<&native_config_t::int8, Cfg, &heuristic_params_t::int8,
            Params>();
}

using c = native_int8_config_t;
using p = native_int8_params_t;

} // namespace

const native_key_field_t kNativeInt8KeyFields[] = {
        field<&c::mr, &p::mr>(),
        field<&c::cw_mask, &p::cw_mask>(),
        field<&c::l2_pct, &p::l2_pct>(),
        field<&c::kc, &p::kc>(),
        field<&c::direct_store, &p::direct_store>(),
        field<&c::bias_in_dequant, &p::bias_in_dequant>(),
        field<&c::copy_par_min, &p::copy_par_min>(),
        field<&c::blocks_min_m, &p::blocks_min_m>(),
        field<&c::cm_l1_pct, &p::cm_l1_pct>(),
        field<&c::wide_min_m, &p::wide_min_m>(),
        field<&c::u8_src, &p::u8_src>(),
        field<&c::dq_fuse, &p::dq_fuse>(),
        field<&c::dq_fuse_max_m, &p::dq_fuse_max_m>(),
};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
