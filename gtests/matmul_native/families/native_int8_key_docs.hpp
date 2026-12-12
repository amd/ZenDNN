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

#ifndef MATMUL_NATIVE_FAMILIES_NATIVE_INT8_KEY_DOCS_HPP
#define MATMUL_NATIVE_FAMILIES_NATIVE_INT8_KEY_DOCS_HPP

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_keys.hpp"
#include "matmul_native/native_key_docs.hpp"

namespace native_brgemm_test {
namespace key_docs {

using zendnnl::lowoha::matmul::native::native_int8_params_t;

/// The docs of the int8 table's keys (kNativeInt8Keys), in its order.
inline constexpr key_doc_t kNativeInt8KeyDocs[] = {
        {"int8_mr", kInt8Families, true, false, "12",
                &part_value<&hp_t::int8, &native_int8_params_t::mr>},
        {"int8_cw", kInt8Families, true, false, "32/16",
                &part_value<&hp_t::int8, &native_int8_params_t::cw_mask>},
        {"int8_l2_pct", kInt8Families, true, false, "50",
                &part_value<&hp_t::int8, &native_int8_params_t::l2_pct>},
        {"int8_kc", kInt8Families, true, true, "auto",
                &part_value<&hp_t::int8, &native_int8_params_t::kc>},
        {"direct_store", kInt8Families, true, false, "1",
                &part_value<&hp_t::int8, &native_int8_params_t::direct_store>},
        // The bias then follows the dequantization instead of fusing with
        // it in one multiply-add.
        {"bias_in_dequant", kInt8Families, false, false, "1",
                &part_value<&hp_t::int8,
                        &native_int8_params_t::bias_in_dequant>},
        {"int8_copy_par_min", kInt8Families, true, false, "65536",
                &part_value<&hp_t::int8, &native_int8_params_t::copy_par_min>},
        {"int8_blocks_min_m", kInt8Families, true, false, "slab_l1",
                &part_value<&hp_t::int8, &native_int8_params_t::blocks_min_m>},
        {"cm_int8_l1_pct", kInt8Families, true, false, "0",
                &part_value<&hp_t::int8, &native_int8_params_t::cm_l1_pct>},
        // The per-channel tile's wide calls and u8 view of an s8 source:
        // each by its rule on a machine of wide INT8 dot products, none
        // elsewhere.
        {"int8_wide_min_m", kInt8Families, true, false, "int8_dot",
                &part_value<&hp_t::int8, &native_int8_params_t::wide_min_m>},
        {"int8_u8_src", kInt8Families, true, false, "int8_dot",
                &part_value<&hp_t::int8, &native_int8_params_t::u8_src>},
        // Where a call quantizes a bf16 / f32 source per token: in shares
        // of the region, in calls of up to the rule's decode rows.
        {"int8_dq_fuse", kInt8Families, true, false, "shared",
                &part_value<&hp_t::int8, &native_int8_params_t::dq_fuse>},
        {"int8_dq_fuse_max_m", kInt8Families, true, false, "decode_rows",
                &part_value<&hp_t::int8, &native_int8_params_t::dq_fuse_max_m>},
};

} // namespace key_docs
} // namespace native_brgemm_test

#endif // MATMUL_NATIVE_FAMILIES_NATIVE_INT8_KEY_DOCS_HPP
