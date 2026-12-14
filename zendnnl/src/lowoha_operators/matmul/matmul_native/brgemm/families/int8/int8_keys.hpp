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
    /// int8_wide_min_m: rows from which a per-channel INT8 plan (not of a
    /// gated call) over an N of whole tiles of 64 columns takes them, their
    /// calls 64 columns wide: two pack blocks of 32 under one broadcast of
    /// each source quad, at most 6 rows a call (int8_mr), where a call of 32
    /// columns broadcasts each quad for half as many dot products.  A pinned
    /// nr below 64 and an int8_cw without 32 keep the calls inside one block;
    /// tiles of 128 take two such calls in turn.  0: none; -1: 32 where the machine
    /// issues INT8 dot products faster than the calls of 32 columns keep up
    /// with (the flag int8_wide_dot, int8_uarch.hpp), a call of at most
    /// l1_pass_max_mb rows only where the wide tiles lengthen the busiest
    /// thread's share of the columns by at most an eighth; none elsewhere.
    int wide_min_m = -1;
    /// int8_u8_src: 1: the per-channel tiles read an s8 source as the call
    /// rewrites it once, each byte s8 + 128, on the kernels of a u8 source,
    /// where the kernels of an s8 one flip every broadcast; the bytes are
    /// flipped in place where the call owns them (a source it quantized or
    /// copied), else in a copy.  Not for a call on the GEMV kernels.  0:
    /// never; -1: on the machines of int8_wide_min_m -1 from 64 rows, where
    /// the call's products (M * N * K) are at least 30 Mi per thread (the
    /// rewrite is one more pass over the source); never elsewhere.
    int u8_src = -1;
    /// int8_dq_fuse: where a call that quantizes a bf16 / f32 source with a
    /// quantizer of the region (kNativeSrcQuants: to s8 per token or per
    /// group, to u8 per token), quantizes it
    /// (native_int8_dq_t): 0 in a pass before its tile region; 1 in the
    /// region, each worker the whole source into buffers of its own before
    /// its units; 2 in the region, every thread a share of the source (rows,
    /// or groups of a source scaled per group) into the call's buffers, then
    /// one barrier before any unit; -1: 2.  Only a call of 2 to
    /// dq_fuse_max_m rows on the routes the region quantizes for
    /// (native_int8_plan_t::dq); the others quantize first.  Every value
    /// gives the bits of the pass.
    int dq_fuse = -1;
    /// int8_dq_fuse_max_m: the most rows of a call whose tile region
    /// quantizes its source; 0: none; -1: kInt8DqFuseMaxM.
    int dq_fuse_max_m = -1;
};

/// What a source sets of native_int8_params_t (native_config_t::int8).
struct native_int8_config_t {
    std::optional<int> mr;
    std::optional<uint8_t> cw_mask;
    std::optional<int> l2_pct, kc;
    std::optional<bool> direct_store, bias_in_dequant;
    std::optional<int64_t> copy_par_min;
    std::optional<int> blocks_min_m, cm_l1_pct;
    std::optional<int> wide_min_m, u8_src;
    std::optional<int> dq_fuse, dq_fuse_max_m;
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
        // The per-channel tile's wide calls and u8 view of an s8 source;
        // -1: each by its rule.
        {80,
                {"int8_wide_min_m", native_key_type_t::int32, -1,
                        kNativeKeyBig30, 1, false, kNativeKeyPerChannel}},
        {81,
                {"int8_u8_src", native_key_type_t::int32, -1, 1, 1, false,
                        kNativeKeyPerChannel}},
        // Where a call quantizes a bf16 / f32 source with a quantizer of the
        // region, for the calls of every INT8 route alike, GGML formats
        // included;
        // -1: each by its rule.
        {86, {"int8_dq_fuse", native_key_type_t::int32, -1, 2, 1, false}},
        {87,
                {"int8_dq_fuse_max_m", native_key_type_t::int32, -1,
                        kNativeKeyBig30, 1, false}},
};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_KEYS_HPP
