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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_F16_F16_KEYS_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_F16_F16_KEYS_HPP

#include <optional>

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_keys.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The parameters of the F16 and F16_PH rules (heuristic_params_t::f16).
struct native_f16_params_t {
    /// f16_wide_min_m: F16_PH tiles of 64 columns, two pack blocks of 32
    /// under one source broadcast, from these rows where N is whole tiles of
    /// 64; tiles of 32 below.  Narrowing for the threads applies to both.
    int wide_min_m = 192;
};

/// What a source sets of native_f16_params_t (native_config_t::f16).
struct native_f16_config_t {
    std::optional<int> wide_min_m;
};

/// The keys of the F16 and F16_PH rules.
inline constexpr native_key_entry_t kNativeF16Keys[] = {
        {47,
                {"f16_wide_min_m", native_key_type_t::int32, 1, kNativeKeyBig30,
                        1, false}},
};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_F16_F16_KEYS_HPP
