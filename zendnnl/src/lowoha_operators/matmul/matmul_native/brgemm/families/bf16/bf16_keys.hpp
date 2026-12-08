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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_BF16_BF16_KEYS_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_BF16_BF16_KEYS_HPP

#include <optional>

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_keys.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The parameters of the BF16 rules (heuristic_params_t::bf16).
struct native_bf16_params_t {
    /// bf16_narrow_n: BF16 tiles of 64 or 128 columns from
    /// bf16_narrow_n_min_m rows when the plan of 32-column tiles is the
    /// slice with fewer than two column tiles per L3 domain of the team, and
    /// the wider tiles are fewer than the domains: fewer domains then read
    /// each source row from memory.  The busiest worker of the wider tiles
    /// has at most min_gain_pct percent more work; the wider plan, planned by
    /// every rule at its width, may take the blocks schedule and is weighed
    /// as the slice of its grid.
    int narrow_n = 1;
    int narrow_n_min_m = 1024;
    /// bf16_traversal: a BF16 slice above decode_m of no more columns than
    /// rows, of several row blocks and column tiles and K at most 8192, walks
    /// the columns of each row block (n_inner) where an L3 domain does not
    /// keep its source (a quarter of one at K up to 1024, two at any K) or
    /// where N is at most 2048 from 4096 rows.  So does a BF16 slice of
    /// several row blocks and column tiles and K at most 8192 from 8192 rows,
    /// of any N, whose output rows are not whole cache lines apart (an N not a
    /// multiple of the layout's blocks), on a team of several threads inside
    /// one L3 domain of more than 16 cores.  The rule reads traversal at
    /// m_inner, its default: such a call keeps m_inner only with
    /// bf16_traversal=0.  Where an L3 domain holds more than 16 cores, a BF16
    /// slice that walks the columns (n_inner, by the rule or pinned) in one K
    /// pass, whose row block's source rows exceed 75 percent of L2 over the
    /// threads that share one L2 (one a physical core), also takes row blocks
    /// of the most whole calls that fit it, unless mb is pinned; row groups
    /// and the blocks schedule keep their rows.
    int traversal = 1;
    /// bf16_superblock: a BF16 slice above decode_m that walks the rows of
    /// each column tile (m_inner) takes its row blocks in superblocks of
    /// sb_kib KiB of source rows, at least one row block, where those are
    /// fewer than its row blocks and the source and a domain's B slabs exceed
    /// the l3_pct share of a domain's L3, or a domain's share of the weight
    /// and one superblock fit half of its L3: the team splits each
    /// superblock's tiles evenly (the tiles left over in turn) and walks the
    /// superblocks in turn, so every thread reads the rows of the one
    /// superblock its L3 domain holds, where each thread would otherwise
    /// start at a row of its own and read all the source's rows again for
    /// each of its column tiles.  Each superblock reads the domain's share of
    /// the weight again.
    int superblock = 1;
    int sb_kib = 16384;
};

/// What a source sets of native_bf16_params_t (native_config_t::bf16).
struct native_bf16_config_t {
    std::optional<int> narrow_n, narrow_n_min_m, traversal, superblock, sb_kib;
};

/// The keys of the BF16 rules.
inline constexpr native_key_entry_t kNativeBf16Keys[] = {
        {42, {"bf16_narrow_n", native_key_type_t::int32, 0, 1, 1, false}},
        {43,
                {"bf16_narrow_n_min_m", native_key_type_t::int32, 1,
                        kNativeKeyBig30, 1, false}},
        {44, {"bf16_traversal", native_key_type_t::int32, 0, 1, 1, false}},
        {45, {"bf16_superblock", native_key_type_t::int32, 0, 1, 1, false}},
        {46,
                {"sb_kib", native_key_type_t::int32, 1, kNativeKeyBig30, 1,
                        false}},
};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_BF16_BF16_KEYS_HPP
