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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_INT4_INT4_KEYS_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_INT4_INT4_KEYS_HPP

#include <optional>

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_keys.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The parameters of the s4 rules (heuristic_params_t::int4); the s4 tile
/// takes the INT8 tile's (native_int8_params_t) besides.
struct native_int4_params_t {
    /// int4_l1_pct: percent of L1 one batch of an s4 tile's groups (its B
    /// slab and one call's source rows) takes in a plan of at most decode_m
    /// rows, where the tile's later row calls read each batch again; 0:
    /// batches of the int8_l2_pct share of L2; -1: 50 where the weight fits
    /// the L2 of the plan's threads (one L2 a physical core) and the source
    /// rows of its row block fit one L2, else 125.  One group over K takes K
    /// passes of that share without the cost model; with it, of the
    /// int8_l2_pct share of L2 (one pass where the group's slab fits it).
    int l1_pct = -1;
    /// cm_int4_min_m: rows from which a single s4 row block whose slice does
    /// not divide its column tiles over the threads takes M blocks of
    /// ceil(M / b) rows, b 2 to 4 (at least tile_rows each), where the cost
    /// model rates them more than cm_gain_pct percent faster: the row blocks
    /// divide the slice more evenly.  0: no such rule.
    int cm_min_m = 48;
};

/// What a source sets of native_int4_params_t (native_config_t::int4).
struct native_int4_config_t {
    std::optional<int> l1_pct, cm_min_m;
};

/// The keys of the s4 rules.
inline constexpr native_key_entry_t kNativeInt4Keys[] = {
        {26,
                {"int4_l1_pct", native_key_type_t::int32, -1, 1000, 1, false,
                        kNativeKeyPerGroup}},
        {76,
                {"cm_int4_min_m", native_key_type_t::int32, 0, kNativeKeyBig30,
                        1, false, kNativeKeyPerGroup}},
};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_INT4_INT4_KEYS_HPP
