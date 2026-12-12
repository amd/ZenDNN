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
#include "lowoha_operators/matmul/matmul_native/brgemm/families/ggml/q4_0/q4_0_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/ggml/q4_k/q4_k_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/ggml/q8_0/q8_0_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int4/int4_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/ggml/native_ggml_formats.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

namespace {

/// Indexed by native_kernel_kind_t, then by native_ggml_t from its first
/// format: the families of the kernels, then those of the GGML formats.
constexpr native_family_plan_t kNativeFamilyPlans[]
        = {native_bf16_family_plan(), native_int8_family_plan(),
                native_f32_family_plan(), native_int4_family_plan(),
                native_f16_family_plan(), native_f16_ph_family_plan(),
                native_q4_0_family_plan(), native_q8_0_family_plan(),
                native_q4_k_family_plan()};

/// The rows of the families of the kernels.
constexpr size_t kKindRows = std::size(kNativeFamilies);
static_assert(std::size(kNativeFamilyPlans)
                == kKindRows + std::size(kNativeGgmlFormats),
        "a planning row per family of kernels and per GGML format");

constexpr bool same_name(const char *a, const char *b) {
    for (; *a != '\0' && *a == *b; ++a, ++b) {}
    return *a == *b;
}

constexpr bool rows_in_order() {
    for (size_t i = 0; i < kKindRows; ++i) {
        const native_family_plan_t &f = kNativeFamilyPlans[i];
        if (static_cast<size_t>(f.kind) != i || f.name != nullptr
                || f.engine != native_family_engine(f.kind).engine)
            return false;
    }
    return true;
}
static_assert(rows_in_order(),
        "the rows follow native_kernel_kind_t, each on its family's engine");

/// A GGML format's row is its format's by name, plans the kernels of every
/// route of its storage format (each computes a route of the row's kind) on
/// their engine, and sets no plan-line member: the plan line takes the fields
/// of the kernels' row (native_plan_line.cpp).
constexpr bool ggml_rows_in_order() {
    for (size_t i = 0; i < std::size(kNativeGgmlFormats); ++i) {
        const native_ggml_desc_t &g = kNativeGgmlFormats[i];
        const native_family_plan_t &f = kNativeFamilyPlans[kKindRows + i];
        if (f.name == nullptr || !same_name(f.name, g.name)
                || !native_routes_on_family(g.storage, f.kind)
                || f.engine != native_family_engine(f.kind).engine
                || f.plan_line_pass != nullptr || f.plan_line_tile != nullptr)
            return false;
    }
    return true;
}
static_assert(ggml_rows_in_order(),
        "a row per GGML format after the kernels' rows, in native_ggml_t "
        "order, on the kernels of every route of its storage format");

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

const native_family_plan_t &native_kernel_family_plan(
        native_kernel_kind_t kind) {
    return kNativeFamilyPlans[static_cast<int>(kind)];
}

const native_family_plan_t &native_family_plan(
        const native_problem_t &p, native_kernel_kind_t kind) {
    return p.ggml == native_ggml_t::none
            ? kNativeFamilyPlans[static_cast<int>(kind)]
            : kNativeFamilyPlans[kKindRows + static_cast<size_t>(p.ggml) - 1];
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
