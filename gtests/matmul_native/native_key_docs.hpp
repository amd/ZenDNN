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

#ifndef MATMUL_NATIVE_NATIVE_KEY_DOCS_HPP
#define MATMUL_NATIVE_NATIVE_KEY_DOCS_HPP

#include <cstdint>

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"

// The docs of the keys that the schema dump gives (NativeConfigSchema): the
// generic keys' in test_native_config.cpp, each family's in
// families/native_<type>_key_docs.hpp.

namespace native_brgemm_test {
namespace key_docs {

using zendnnl::lowoha::matmul::native::heuristic_params_t;
using zendnnl::lowoha::matmul::native::kNativeRoutes;
using zendnnl::lowoha::matmul::native::native_format;
using zendnnl::lowoha::matmul::native::native_route_desc_t;
using hp_t = heuristic_params_t;

/// heuristic_params_t's value of field, as an integer.
template <typename T, T heuristic_params_t::*field>
int64_t field_value(const heuristic_params_t &p) {
    return static_cast<int64_t>(p.*field);
}

/// heuristic_params_t's value of field of its part part, as an integer.
template <auto part, auto field>
int64_t part_value(const heuristic_params_t &p) {
    return static_cast<int64_t>((p.*part).*field);
}

/// The families of the routes of the float formats (the rules of BF16) or of
/// the quantized ones (the INT8 tile), a mask of bits 1 << family.
constexpr uint32_t route_families(bool quantized) {
    uint32_t families = 0;
    for (const native_route_desc_t &r : kNativeRoutes)
        if (native_format(r.format).quantized() == quantized)
            families |= 1u << static_cast<int>(r.family);
    return families;
}

inline constexpr uint32_t kFloatFamilies = route_families(false);
inline constexpr uint32_t kInt8Families = route_families(true);
inline constexpr uint32_t kAllFamilies = kFloatFamilies | kInt8Families;

/// The family kind's bit of a mask of families.
constexpr uint32_t family_bit(
        zendnnl::lowoha::matmul::native::native_kernel_kind_t kind) {
    return 1u << static_cast<int>(kind);
}

/// What the schema dump says of a key besides its type and range: the
/// families of the problems it applies to, whether every value keeps the
/// output bits of the built-in plan, whether it pins a decision (else it is
/// a constant of a rule), and its built-in value as text and in
/// heuristic_params_t.
struct key_doc_t {
    const char *name;
    uint32_t families;
    bool same_bits;
    bool pin;
    const char *builtin;
    int64_t (*value)(const heuristic_params_t &);
};

} // namespace key_docs
} // namespace native_brgemm_test

#endif // MATMUL_NATIVE_NATIVE_KEY_DOCS_HPP
