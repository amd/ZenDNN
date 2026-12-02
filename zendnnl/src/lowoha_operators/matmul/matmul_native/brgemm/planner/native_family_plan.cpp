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

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_family_plan.hpp"

#include <iterator>

#include "lowoha_operators/matmul/matmul_native/brgemm/families/bf16/bf16_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/f16/f16_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/f32/f32_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int4/int4_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_plan.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

namespace {

/// Indexed by native_kernel_kind_t.
constexpr native_family_plan_t kNativeFamilyPlans[]
        = {native_bf16_family_plan(), native_int8_family_plan(),
                native_f32_family_plan(), native_int4_family_plan(),
                native_f16_family_plan(), native_f16_ph_family_plan()};
static_assert(std::size(kNativeFamilyPlans) == std::size(kNativeFamilies),
        "a planning row per family");

constexpr bool rows_in_order() {
    for (size_t i = 0; i < std::size(kNativeFamilyPlans); ++i) {
        const native_family_plan_t &f = kNativeFamilyPlans[i];
        if (static_cast<size_t>(f.kind) != i
                || f.engine != native_family_engine(f.kind).engine)
            return false;
    }
    return true;
}
static_assert(rows_in_order(),
        "the rows follow native_kernel_kind_t, each on its family's engine");

constexpr bool rows_give_their_reasons() {
    for (const native_route_desc_t &r : kNativeRoutes) {
        if (r.cls != native_route_class_t::rows) continue;
        const native_rows_reasons_t &why
                = kNativeFamilyPlans[static_cast<size_t>(r.family)]
                          .rows_reasons;
        if (why.no_kernel == nullptr || why.kc == nullptr
                || (why.k_block != nullptr)
                        != (kNativeFamilies[static_cast<size_t>(r.family)]
                                        .k_block
                                > 0))
            return false;
    }
    return true;
}
static_assert(rows_give_their_reasons(),
        "the family of a route of rows calls gives validate_native_plan its "
        "reasons, of the K block where its kernels accumulate blocks");

} // namespace

const native_family_plan_t &native_family_plan(native_kernel_kind_t kind) {
    return kNativeFamilyPlans[static_cast<int>(kind)];
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
