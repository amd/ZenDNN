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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_PLAN_FIELDS_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_PLAN_FIELDS_HPP

#include <cstdint>

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_keys.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_int8_scheme.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// Where a call that quantizes a bf16 / f32 source to s8, per token or per
/// group, quantizes it (int8_dq_fuse): separate, a pass before the tile
/// region, which opens regions of its own; worker, in the tile region, each
/// worker the whole source into buffers of its own before its units;
/// shared, in the tile region, every thread of the region a share of the
/// source (rows, or groups of a source scaled per group) into the call's
/// buffers, then one barrier before any unit.  Each gives the bits of the
/// others.
enum class native_int8_dq_t : uint8_t { separate, worker, shared };

/// The mode's name in the plan line and the plan dump.
inline constexpr const char *native_int8_dq_name(native_int8_dq_t dq) {
    return dq == native_int8_dq_t::shared    ? "shared"
            : dq == native_int8_dq_t::worker ? "worker"
                                             : "separate";
}

/// The INT8 tile's fields of a plan (native_plan_t::int8), which the INT8
/// and INT4 kernels read.  Every plan carries them.
struct native_int8_plan_t {
    /// The tiles pair a gated call's halves at a width above the plan's
    /// (native_paired_plan): the plan's INT8 K pass is one call's.
    bool paired_wider = false;
    // The two fields of the per-channel tile below lie in the bytes the
    // alignment leaves free after paired_wider and cw_mask, so the struct
    // keeps its size and the offsets of its other fields.
    /// > 0: the calls of a plain per-channel tile of kNativeInt8WideCols
    /// columns or more take that many columns, two pack blocks under one
    /// broadcast of each source quad, and at most this many rows
    /// (int8_wide_min_m).
    uint8_t wide_rows = 0;
    int rows_nv1 = 12; ///< rows per INT8 call at NR 16
    int rows_nv2 = 12; ///< at NR 32
    uint8_t cw_mask = kNativeInt8CwAll;
    /// The per-channel tiles of an s8 source read it as the call rewrites it,
    /// each byte s8 + 128, on the kernels of a u8 source (int8_u8_src);
    /// permission: the call needs an s8 source on the tiles.
    bool src_u8 = false;
    /// Bytes for one pass's B slab and one call's A rows.
    int64_t pass_budget = 0;
    int pass_quads = 0; ///< > 0: quads per pass, replacing the rule
    bool direct_store = true; ///< permission; the call needs the gate
    bool bias_in_dequant = true; ///< permission; the call needs the gate
    /// The problem's: which INT8 keys the plan applies.
    native_int8_scheme_t scheme = native_int8_scheme_t::per_channel;
    /// Where the call quantizes a bf16 / f32 source with a quantizer of the
    /// region (kNativeSrcQuants, int8_dq_fuse); in the byte the alignment
    /// leaves free after scheme.
    /// Permission: the call needs a source its tile region quantizes
    /// (native_int8_fuses_dq) and the memory of its buffers, else it
    /// quantizes first.
    native_int8_dq_t dq = native_int8_dq_t::separate;
};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_PLAN_FIELDS_HPP
