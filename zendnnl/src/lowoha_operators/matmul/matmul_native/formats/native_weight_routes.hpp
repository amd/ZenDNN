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

#ifndef MATMUL_NATIVE_FORMATS_NATIVE_WEIGHT_ROUTES_HPP
#define MATMUL_NATIVE_FORMATS_NATIVE_WEIGHT_ROUTES_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>

#include "lowoha_operators/matmul/matmul_native/common/native_format_desc.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/bf16/bf16_route.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/f16/f16_route.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/f32/f32_route.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/native_formats.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/s4/s4_route.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/s8/s8_route.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The routes of each weight type besides the native BRGEMM, from the
/// modules of the formats (formats/<fmt>/<fmt>_route.hpp): a row per format
/// in native_format_t order, of the weight type it stores, then the rows of
/// the weight types no format stores, each in the module of the format of its
/// layout (u4, in the s4 module's).  The process default
/// (is_default_native_matmul), its instruction set (native_default_isa) and
/// the calls handed to the default route (kept_from_default_route) read it.
inline constexpr native_weight_route_t kNativeWeightRoutes[]
        = {kNativeBf16Route, kNativeS8Route, kNativeS4Route, kNativeF32Route,
                kNativeF16Route, kNativeU4Route};

/// Whether row i of kNativeWeightRoutes is the route of format i's weight
/// type over its layout, for each format; every later row is of a type no
/// format stores, over a format's layout; each row is of a type of its own
/// and names the default route's kernels.
constexpr bool native_weight_routes_agree() {
    constexpr size_t formats = std::size(kNativeFormats);
    if (std::size(kNativeWeightRoutes) < formats) return false;
    for (size_t i = 0; i < std::size(kNativeWeightRoutes); ++i) {
        const native_weight_route_t &r = kNativeWeightRoutes[i];
        if (r.default_kernel == nullptr) return false;
        if (i < formats
                && (r.storage != static_cast<native_format_t>(i)
                        || r.wei_dt != kNativeFormats[i].wei_dt))
            return false;
        if (i >= formats) {
            if (static_cast<size_t>(r.storage) >= formats) return false;
            for (const native_format_desc_t &f : kNativeFormats)
                if (f.wei_dt == r.wei_dt) return false;
        }
        for (size_t j = 0; j < i; ++j)
            if (kNativeWeightRoutes[j].wei_dt == r.wei_dt) return false;
    }
    return true;
}
static_assert(native_weight_routes_agree(),
        "a route per weight format in native_format_t order, of its weight "
        "type, then the routes of the weight types no format stores, each of "
        "a type of its own");

/// Row index of each weight type's route by its data_type_t value, -1 for a
/// type without one.
constexpr std::array<int8_t, 32> native_weight_route_rows() {
    std::array<int8_t, 32> rows {};
    for (int8_t &r : rows)
        r = -1;
    for (size_t i = 0; i < std::size(kNativeWeightRoutes); ++i)
        rows[static_cast<size_t>(kNativeWeightRoutes[i].wei_dt)]
                = static_cast<int8_t>(i);
    return rows;
}
inline constexpr std::array<int8_t, 32> kNativeWeightRouteRows
        = native_weight_route_rows();

/// The routes of weight type wei_dt; null for a type without one.
constexpr const native_weight_route_t *native_weight_route(data_type_t wei_dt) {
    const size_t type = static_cast<size_t>(wei_dt);
    if (type >= kNativeWeightRouteRows.size()) return nullptr;
    const int row = kNativeWeightRouteRows[type];
    return row < 0 ? nullptr : &kNativeWeightRoutes[row];
}

/// The weight type of the format each weight type's route stores it as
/// (native_weight_route_t::storage), by its data_type_t value; the type
/// itself for a type without a route.
constexpr std::array<data_type_t, 32> native_storage_types() {
    std::array<data_type_t, 32> types {};
    for (size_t t = 0; t < types.size(); ++t)
        types[t] = static_cast<data_type_t>(t);
    for (const native_weight_route_t &r : kNativeWeightRoutes)
        types[static_cast<size_t>(r.wei_dt)]
                = kNativeFormats[static_cast<size_t>(r.storage)].wei_dt;
    return types;
}
inline constexpr std::array<data_type_t, 32> kNativeStorageTypes
        = native_storage_types();

/// The weight type of the layout a weight of type wei_dt is stored in: that
/// of the format of its route's storage, wei_dt itself for a type without a
/// route.
constexpr data_type_t native_storage_weight_dtype(data_type_t wei_dt) {
    const size_t type = static_cast<size_t>(wei_dt);
    return type < kNativeStorageTypes.size() ? kNativeStorageTypes[type]
                                             : wei_dt;
}

/// kNativeWeightRouteIsas of a weight type without a route.
inline constexpr uint8_t kNativeNoRouteIsa = 0xff;

/// The instruction set of each weight type's layout (its route's storage
/// format's contract.isa), at every value of data_type_t so that the check of
/// every call reads it without a bound; kNativeNoRouteIsa for a type without
/// a route.
constexpr std::array<uint8_t, 256> native_weight_route_isas() {
    std::array<uint8_t, 256> isas {};
    for (uint8_t &i : isas)
        i = kNativeNoRouteIsa;
    for (const native_weight_route_t &r : kNativeWeightRoutes)
        isas[static_cast<uint8_t>(r.wei_dt)] = static_cast<uint8_t>(
                kNativeFormats[static_cast<size_t>(r.storage)].contract.isa);
    return isas;
}
inline constexpr std::array<uint8_t, 256> kNativeWeightRouteIsas
        = native_weight_route_isas();

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_FORMATS_NATIVE_WEIGHT_ROUTES_HPP
