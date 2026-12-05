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

#ifndef LOWOHA_CONV_NATIVE_FAMILIES_BF16_PLAN_HPP
#define LOWOHA_CONV_NATIVE_FAMILIES_BF16_PLAN_HPP

#include "lowoha_operators/conv/conv_native/planner/conv_native_family_plan.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

/// The BF16 row of the planner: tiles of 32 columns (its family's wide
/// tile), twice the filter bytes per product of INT8's, which a wider tile
/// would double again per broadcast.
constexpr conv_family_plan_t conv_bf16_family_plan() {
    return {conv_family_t::bf16, &conv_wide_tile_nr};
}

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_FAMILIES_BF16_PLAN_HPP
