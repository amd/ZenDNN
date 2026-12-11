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

#ifndef MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_CONFIG_FIELDS_HPP
#define MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_CONFIG_FIELDS_HPP

#include <cstdint>
#include <iterator>
#include <optional>
#include <variant>
#include <type_traits>

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The field of a generic key of type T: its slot, a member of
/// native_config_t, and its value, a member of heuristic_params_t.
template <typename T>
struct native_key_binding_t {
    std::optional<T> native_config_t::*cfg;
    T heuristic_params_t::*params;
};

/// The field of a key of type T of a module's part: the accessors of its
/// slot and value.
template <typename T>
struct native_part_binding_t {
    std::optional<T> &(*slot)(native_config_t &);
    const std::optional<T> &(*cslot)(const native_config_t &);
    T &(*value)(heuristic_params_t &);
};

using native_key_field_t = std::variant<native_key_binding_t<int>,
        native_key_binding_t<int64_t>, native_key_binding_t<bool>,
        native_key_binding_t<native_schedule_t>,
        native_key_binding_t<native_traversal_t>,
        native_key_binding_t<native_kc_split_t>, native_part_binding_t<int>,
        native_part_binding_t<int64_t>, native_part_binding_t<bool>,
        native_part_binding_t<uint8_t>>;

template <typename T>
std::optional<T> &native_key_slot(
        const native_key_binding_t<T> &b, native_config_t &c) {
    return c.*b.cfg;
}
template <typename T>
const std::optional<T> &native_key_slot(
        const native_key_binding_t<T> &b, const native_config_t &c) {
    return c.*b.cfg;
}
template <typename T>
T &native_key_value(const native_key_binding_t<T> &b, heuristic_params_t &p) {
    return p.*b.params;
}
template <typename T>
std::optional<T> &native_key_slot(
        const native_part_binding_t<T> &b, native_config_t &c) {
    return b.slot(c);
}
template <typename T>
const std::optional<T> &native_key_slot(
        const native_part_binding_t<T> &b, const native_config_t &c) {
    return b.cslot(c);
}
template <typename T>
T &native_key_value(const native_part_binding_t<T> &b, heuristic_params_t &p) {
    return b.value(p);
}

template <typename M>
struct native_member_type;
template <typename S, typename T>
struct native_member_type<T S::*> {
    using type = T;
};

/// The field of a generic key, member Cfg of native_config_t and member
/// Params of heuristic_params_t.
template <auto Cfg, auto Params>
constexpr native_key_field_t native_bind() {
    using T = typename native_member_type<decltype(Params)>::type;
    return native_key_binding_t<T> {Cfg, Params};
}

/// The field of a key of a module's part: member Cfg of the part CfgPart of
/// native_config_t and member Params of the part ParamsPart of
/// heuristic_params_t.
template <auto CfgPart, auto Cfg, auto ParamsPart, auto Params>
constexpr native_key_field_t native_bind() {
    using T = typename native_member_type<decltype(Params)>::type;
    static_assert(std::is_same_v<std::optional<T>,
                          typename native_member_type<decltype(Cfg)>::type>,
            "a key's slot and value are of one type");
    return native_part_binding_t<T> {
            [](native_config_t &c) -> std::optional<T> & {
        return (c.*CfgPart).*Cfg;
    }, [](const native_config_t &c) -> const std::optional<T> & {
        return (c.*CfgPart).*Cfg;
    }, [](heuristic_params_t &p) -> T & { return (p.*ParamsPart).*Params; }};
}

/// The fields of the keys of each module's key table, in its order.
extern const native_key_field_t
        kNativeBf16KeyFields[std::size(kNativeBf16Keys)];
extern const native_key_field_t kNativeF16KeyFields[std::size(kNativeF16Keys)];
extern const native_key_field_t
        kNativeInt8KeyFields[std::size(kNativeInt8Keys)];
extern const native_key_field_t
        kNativeInt4KeyFields[std::size(kNativeInt4Keys)];
extern const native_key_field_t
        kNativeQ4_0KeyFields[std::size(kNativeQ4_0Keys)];
extern const native_key_field_t
        kNativeQ4_KKeyFields[std::size(kNativeQ4_KKeys)];

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_CONFIG_FIELDS_HPP
