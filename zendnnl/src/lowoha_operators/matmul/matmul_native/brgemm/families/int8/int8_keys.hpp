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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_KEYS_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_KEYS_HPP

#include <cstdint>
#include <optional>

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_keys.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// INT8 call widths as a mask.
inline constexpr uint8_t kNativeInt8Cw16 = 1;
inline constexpr uint8_t kNativeInt8Cw32 = 2;
inline constexpr uint8_t kNativeInt8CwAll = 3;

/// The parameters of the INT8 tile (heuristic_params_t::int8), which the
/// INT4 kernels run in too.
struct native_int8_params_t {
    int mr = 12; ///< int8_mr: rows per call, at most
    uint8_t cw_mask = kNativeInt8CwAll; ///< int8_cw
    /// int8_l2_pct: L2 share of one pass's B slab and A rows.
    int l2_pct = 50;
    int kc = 0; ///< int8_kc: pin; 0: the L2 rule
    bool direct_store = true; ///< direct_store
    bool bias_in_dequant = true; ///< bias_in_dequant
    /// int8_copy_par_min: INT8 copy goes parallel at M * K >= this.
    int64_t copy_par_min = 65536;
    /// int8_blocks_min_m: the rows from which an INT8 plan takes the blocks
    /// schedule (heuristic_params_t::blocks); at -1, or 0, 2048 rows where
    /// the tile's B slab over all of K fills L1 and an L3 domain holds at
    /// most kNativeWideDomainCores cores, 3072 otherwise.
    int blocks_min_m = -1;
    /// cm_int8_l1_pct: percent of L1 the INT8 L1 pass of tile_rows rows per
    /// call takes where the cost model gives a single INT8 row block of three
    /// calls those rows; 0: no such rule.
    int cm_l1_pct = 0;
};

/// What a source sets of native_int8_params_t (native_config_t::int8).
struct native_int8_config_t {
    std::optional<int> mr;
    std::optional<uint8_t> cw_mask;
    std::optional<int> l2_pct, kc;
    std::optional<bool> direct_store, bias_in_dequant;
    std::optional<int64_t> copy_par_min;
    std::optional<int> blocks_min_m, cm_l1_pct;
};

/// The keys of the INT8 tile.
inline constexpr native_key_entry_t kNativeInt8Keys[] = {
        {22, {"int8_mr", native_key_type_t::int32, 1, 12, 1, false}},
        {23, {"int8_cw", native_key_type_t::cw_list, 0, 0, 1, false}},
        {24,
                {"int8_l2_pct", native_key_type_t::int32, 1, 1000, 1, false,
                        kNativeKeyPerChannel}},
        {25,
                {"int8_kc", native_key_type_t::int32, 4, kNativeKeyBig20, 4,
                        false, kNativeKeyPerChannel}},
        {27, {"direct_store", native_key_type_t::boolean, 0, 1, 1, false}},
        // The bias then follows the dequantization instead of fusing with
        // it in one FMA.
        {28,
                {"bias_in_dequant", native_key_type_t::boolean, 0, 1, 1, false,
                        kNativeKeyPerChannel}},
        {31,
                {"int8_copy_par_min", native_key_type_t::int64, 0,
                        kNativeKeyBig40, 1, false}},
        {50,
                {"int8_blocks_min_m", native_key_type_t::int32, -1,
                        kNativeKeyBig30, 1, false}},
        {75,
                {"cm_int8_l1_pct", native_key_type_t::int32, 0, 1000, 1, false,
                        kNativeKeyPerChannel}},
};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_KEYS_HPP
