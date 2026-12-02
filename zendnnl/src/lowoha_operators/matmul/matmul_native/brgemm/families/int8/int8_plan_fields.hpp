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

/// The INT8 tile's fields of a plan (native_plan_t::int8), which the INT8
/// and INT4 kernels read.  Every plan carries them.
struct native_int8_plan_t {
    /// The tiles pair a gated call's halves at a width above the plan's
    /// (native_paired_plan): the plan's INT8 K pass is one call's.
    bool paired_wider = false;
    int rows_nv1 = 12; ///< rows per INT8 call at NR 16
    int rows_nv2 = 12; ///< at NR 32
    uint8_t cw_mask = kNativeInt8CwAll;
    /// Bytes for one pass's B slab and one call's A rows.
    int64_t pass_budget = 0;
    int pass_quads = 0; ///< > 0: quads per pass, replacing the rule
    bool direct_store = true; ///< permission; the call needs the gate
    bool bias_in_dequant = true; ///< permission; the call needs the gate
    /// The problem's: which INT8 keys the plan applies.
    native_int8_scheme_t scheme = native_int8_scheme_t::per_channel;
};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_PLAN_FIELDS_HPP
