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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_TILE_PLAN_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_TILE_PLAN_HPP

#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/native_kernel_registry.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// INT8 tile helpers; the INT8 tile calls these instead of its constants.
/// The widest INT8 call width, which the tiles' per-call buffers hold.
inline constexpr int kNativeInt8MaxCallCols = 32;
/// Widest allowed width <= remaining (remaining is a multiple of 16).
inline int native_int8_col_width(const native_plan_t &p, int remaining) {
    if ((p.int8.cw_mask & kNativeInt8Cw32) != 0
            && remaining >= kNativeInt8MaxCallCols)
        return kNativeInt8MaxCallCols;
    return 16;
}
/// Rows per INT8 call at NR = 16 * nv, nv 1 or 2.
inline int native_int8_call_rows(const native_plan_t &p, int nv) {
    return nv == 2 ? p.int8.rows_nv2 : p.int8.rows_nv1;
}
/// The columns of a wide per-channel call (native_int8_plan_t::wide_rows):
/// two pack blocks under one broadcast of each source quad.
inline constexpr int kNativeInt8WideCols = 2 * kNativeInt8MaxCallCols;
/// The widest call of a plain per-channel tile within remaining columns: a
/// wide call's where the plan takes them, else native_int8_col_width.  A
/// tile that takes no wide call (a paired or a tail tile, and the tiles of
/// the other routes) takes native_int8_col_width.
inline int native_int8_wide_col_width(const native_plan_t &p, int remaining) {
    if (p.int8.wide_rows > 0 && remaining >= kNativeInt8WideCols)
        return kNativeInt8WideCols;
    return native_int8_col_width(p, remaining);
}
/// Rows per call of such a tile at NR = 16 * nv: nv 4, a wide call's; nv 1
/// or 2, native_int8_call_rows.
inline int native_int8_wide_call_rows(const native_plan_t &p, int nv) {
    if (nv == kNativeInt8WideCols / 16) return p.int8.wide_rows;
    return native_int8_call_rows(p, nv);
}
/// Columns of one K pass of an INT8 tile of p: its call width, or the
/// tile's for a tile of several slabs, whose calls take each row call in
/// turn, paired or not, unless the pairing widened the plan's tiles
/// (paired_wider).
inline int native_int8_pass_cols(const native_plan_t &p) {
    return p.nr > native_slab_cols(p.kind) && !p.int8.paired_wider
            ? p.nr
            : native_int8_col_width(p, p.nr);
}
/// Quads per K pass of a tile cw columns wide and rows tall, max_mr rows per
/// call, with the pass budget of the plan.
int native_int8_pass_quads(
        const native_plan_t &p, int k_quads, int cw, int rows, int max_mr);

/// Quads per K pass of the one group (group_quads quads) of an s4 tile cw
/// columns wide and rows tall, max_mr rows per call: the whole group while
/// the tile takes one row call or the group's slab and one call's source
/// rows fit the pass budget of the plan; else equal passes of whole octets
/// within it, so every row call after the first reads a pass's slab again.
int native_int4_pass_quads(
        const native_plan_t &p, int group_quads, int cw, int rows, int max_mr);

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_TILE_PLAN_HPP
