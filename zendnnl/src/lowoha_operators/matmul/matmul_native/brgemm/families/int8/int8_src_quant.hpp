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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_SRC_QUANT_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_SRC_QUANT_HPP

#include <cstddef>
#include <cstdint>
#include <iterator>

#include "lowoha_operators/matmul/lowoha_common.hpp"
#include "lowoha_operators/matmul/lowoha_quant_layout.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_operator_bridge.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The quantizers of a bf16 / f32 source that the INT8 tile region runs
/// (native_int8_call_t::dq), by the scales and zero points the call's source
/// asks for.  Each runs the separate pass's kernels of its scales, so the
/// region gives the pass's bytes; a source of none of them (a scale per
/// tensor) keeps the pass.
enum class native_src_quant_t : uint8_t {
    /// To s8, one scale a row: a source scale of {M, 1}.
    per_token,
    /// To s8, a scale per group of a row, of the call's groups: {M, G},
    /// G > 1.
    per_group,
    /// To u8, one scale and one s32 zero point a row: a source scale and a
    /// source zero point of {M, 1}.
    per_token_u8,
    /// No quantizer of the region: the separate pass.
    none
};

/// quantize_rows_per_token in the signature of the table's units: rows u0
/// .. u1.
inline void native_token_units(const void *src, data_type_t src_dt, int K, int,
        int64_t u0, int64_t u1, uint8_t *dst, float *scale, int32_t *) {
    const size_t esz = src_dt == data_type_t::bf16 ? 2 : 4;
    const size_t at = static_cast<size_t>(u0) * static_cast<size_t>(K);
    quantize_rows_per_token(static_cast<const uint8_t *>(src) + at * esz,
            src_dt, static_cast<int>(u1 - u0), K,
            reinterpret_cast<int8_t *>(dst + at), scale + u0);
}

/// quantize_groups in the signature of the table's units.
inline void native_group_units(const void *src, data_type_t src_dt, int K,
        int groups, int64_t u0, int64_t u1, uint8_t *dst, float *scale,
        int32_t *) {
    quantize_groups(src, src_dt, K, groups, u0, u1,
            reinterpret_cast<int8_t *>(dst), scale);
}

/// quantize_rows_per_token_u8 in the signature of the table's units: rows
/// u0 .. u1.
inline void native_token_u8_units(const void *src, data_type_t src_dt, int K,
        int, int64_t u0, int64_t u1, uint8_t *dst, float *scale, int32_t *zp) {
    const size_t esz = src_dt == data_type_t::bf16 ? 2 : 4;
    const size_t at = static_cast<size_t>(u0) * static_cast<size_t>(K);
    quantize_rows_per_token_u8(static_cast<const uint8_t *>(src) + at * esz,
            src_dt, static_cast<int>(u1 - u0), K, dst + at, scale + u0,
            zp + u0);
}

/// A quantizer of the region: the scales of a row, its zero points, and its
/// kernels.
struct native_src_quant_desc_t {
    native_src_quant_t id;
    /// Its name in the tuner's schema (src_quants).
    const char *name;
    /// A scale per group of the call a row, else one.
    bool grouped;
    /// To u8 with an s32 zero point a unit, else to s8 with none.
    bool zero_points;
    /// Units u0 .. u1 of a source of K values of src_dt (bf16 or f32) a row,
    /// rows K apart, in the call's groups groups: a unit is the values one
    /// scale scales, a row (one scale a row) or a group (unit m * groups + g
    /// is group g of row m).  src, dst, scale and zp are those of row 0; the
    /// units go into rows K apart at dst (s8, or u8 with zero_points), the
    /// f32 scale of unit u into scale[u] and its zero point, with
    /// zero_points, into zp[u] (zp is not read without): the separate
    /// pass's kernels of these scales, on the calling thread.
    void (*units)(const void *src, data_type_t src_dt, int K, int groups,
            int64_t u0, int64_t u1, uint8_t *dst, float *scale, int32_t *zp);
};

/// The region's quantizers: a row per native_src_quant_t before none, in
/// its order.
inline constexpr native_src_quant_desc_t kNativeSrcQuants[]
        = {{native_src_quant_t::per_token, "per_token", false, false,
                   &native_token_units},
                {native_src_quant_t::per_group, "per_group", true, false,
                        &native_group_units},
                {native_src_quant_t::per_token_u8, "per_token_u8", false, true,
                        &native_token_u8_units}};

/// Whether row i of kNativeSrcQuants is quantizer i, for every row.
constexpr bool native_src_quants_in_order() {
    for (size_t i = 0; i < std::size(kNativeSrcQuants); ++i)
        if (kNativeSrcQuants[i].id != static_cast<native_src_quant_t>(i)
                || kNativeSrcQuants[i].name == nullptr
                || kNativeSrcQuants[i].units == nullptr)
            return false;
    return true;
}
static_assert(native_src_quants_in_order()
                && std::size(kNativeSrcQuants)
                        == static_cast<size_t>(native_src_quant_t::none),
        "a row of kNativeSrcQuants per quantizer of native_src_quant_t, in "
        "its order");

/// The descriptor of quantizer id, which is not none.
constexpr const native_src_quant_desc_t &native_src_quant(
        native_src_quant_t id) {
    return kNativeSrcQuants[static_cast<size_t>(id)];
}

/// The scales, and so the units, a row of a call of groups groups takes from
/// quantizer id, which is not none.
constexpr int native_src_quant_row_scales(native_src_quant_t id, int groups) {
    return native_src_quant(id).grouped ? groups : 1;
}

/// The quantizer of the region that makes the source scales and zero points
/// of a call with params of M rows and groups groups (decide_int8_call's)
/// asks for, of f32, bf16 or f16 scales: to s8 (compute s8), per_token for
/// a scale a row and per_group for {M, groups} of them (groups > 1); to u8
/// (compute u8), per_token_u8 for a scale and an s32 zero point a row; none
/// for any other.
inline native_src_quant_t native_src_quant_of(
        const matmul_params &params, int M, int groups) {
    const auto &qp = params.quant_params;
    const auto &sc = qp.src_scale;
    if (sc.dt != data_type_t::f32 && sc.dt != data_type_t::bf16
            && sc.dt != data_type_t::f16)
        return native_src_quant_t::none;
    if (params.dtypes.compute == data_type_t::u8)
        return quant_param_is_per_token(sc, M)
                        && quant_param_is_per_token(qp.src_zp, M)
                        && qp.src_zp.dt == data_type_t::s32
                ? native_src_quant_t::per_token_u8
                : native_src_quant_t::none;
    if (params.dtypes.compute != data_type_t::s8)
        return native_src_quant_t::none;
    if (quant_param_is_per_token(sc, M)) return native_src_quant_t::per_token;
    if (quant_param_is_per_group_src(sc, M, groups))
        return native_src_quant_t::per_group;
    return native_src_quant_t::none;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_SRC_QUANT_HPP
