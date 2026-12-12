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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_GGML_Q4_0_Q4_0_KEYS_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_GGML_Q4_0_Q4_0_KEYS_HPP

#include <optional>

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_keys.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The parameters of the Q4_0 rules (heuristic_params_t::q4_0): the rules of
/// the INT8 tile over an s4 weight (int8_s4_plan.hpp) at values of the
/// family's own; the tile takes the INT8 tile's (native_int8_params_t)
/// besides.
struct native_q4_0_params_t {
    /// q4_0_l1_pct: percent of L1 one batch of a Q4_0 tile's groups takes in
    /// a plan of at most decode_m rows; 0: batches of the int8_l2_pct share of
    /// L2; -1: 50 where the weight fits the L2 of the plan's threads and the
    /// source rows of its row block fit one L2, else 125.
    int l1_pct = -1;
    /// cm_q4_0_min_m: rows from which a single Q4_0 row block whose slice
    /// does not divide its column tiles over the threads takes M blocks of
    /// ceil(M / b) rows, b 2 to 4 (at least tile_rows each), where the cost
    /// model rates them more than cm_gain_pct percent faster.  0: no such
    /// rule.
    int cm_min_m = 48;
};

/// What a source sets of native_q4_0_params_t (native_config_t::q4_0).
struct native_q4_0_config_t {
    std::optional<int> l1_pct, cm_min_m;
};

/// The keys of the Q4_0 rules.
inline constexpr native_key_entry_t kNativeQ4_0Keys[] = {
        {82,
                {"q4_0_l1_pct", native_key_type_t::int32, -1, 1000, 1, false,
                        kNativeKeyPerGroup}},
        {83,
                {"cm_q4_0_min_m", native_key_type_t::int32, 0, kNativeKeyBig30,
                        1, false, kNativeKeyPerGroup}},
};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_GGML_Q4_0_Q4_0_KEYS_HPP
