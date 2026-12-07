/*******************************************************************************
# * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# *
# * Licensed under the Apache License, Version 2.0 (the "License");
# * you may not use this file except in compliance with the License.
# * You may obtain a copy of the License at
# *
# *     http://www.apache.org/licenses/LICENSE-2.0
# *
# * Unless required by applicable law or agreed to in writing, software
# * distributed under the License is distributed on an "AS IS" BASIS,
# * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# * See the License for the specific language governing permissions and
# * limitations under the License.
# *******************************************************************************/

#ifndef ZENDNNL_LOWOHA_MATMUL_UNREORDER_CACHE_HPP
#define ZENDNNL_LOWOHA_MATMUL_UNREORDER_CACHE_HPP

#include <cstdint>
#include <memory>

#include "lowoha_operators/matmul/lowoha_common.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {

/**
 * Convert an AOCL-DLP-blocked BF16 weight into the CK VNNI layout and retain
 * one final derived arena. The FP16 and INT8 siblings below provide the same
 * ownership contract for their respective packs.
 *
 * On a miss, AOCL unreorders into temporary strided raw storage and CK packs
 * directly into a right-sized final arena. The temporary raw representation
 * is never published or retained, and no full-size CK memcpy is required.
 *
 * The returned shared pointer is a call-scoped lease, so eviction or an
 * explicit cache clear cannot release the CK buffer while its caller uses it.
 */
status_t get_or_cache_aocl_ck_weight(const void *aocl_packed, int K, int N,
        int ldb, bool transB, int32_t num_threads, int pack_nr,
        bool interleave_split_halves, std::shared_ptr<void> &ck_weight,
        bool *was_hit = nullptr, int32_t weight_cache_mode = -1);

/**
 * FP16 sibling of `get_or_cache_aocl_ck_weight`. AOCL unreorders its blocked
 * FP16 layout into temporary raw storage, then the custom-kernel FP16 packer
 * writes the final `[O/pack_nr][K][pack_nr]` arena.
 */
status_t get_or_cache_aocl_ck_weight_f16(const void *aocl_packed, int K, int N,
        int ldb, bool transB, int32_t num_threads, int pack_nr,
        bool interleave_split_halves, std::shared_ptr<void> &ck_weight,
        bool *was_hit = nullptr, int32_t weight_cache_mode = -1);

/**
 * Convert a pure static U8xS8 AOCL-DLP-blocked weight into the CK INT8
 * VNNI-quad layout (including CK's per-column compensation row). The source
 * dtype is fixed to U8 so the inverse exactly matches
 * `aocl_reorder_u8s8s32os32`.
 */
status_t get_or_cache_aocl_ck_weight_int8(const void *aocl_packed, int K, int N,
        int ldb, bool transB, int32_t num_threads, int pack_nr,
        bool interleave_split_halves, std::shared_ptr<void> &ck_weight,
        bool *was_hit = nullptr, int32_t weight_cache_mode = -1);

/**
 * Symmetric-quantized S8 sibling. Uses
 * `aocl_unreorder_s8s8s32os32_sym_quant` with the B-side K group size that
 * produced the blocked image, then writes the normal CK INT8 pack.
 */
status_t get_or_cache_aocl_ck_weight_int8_sym(const void *aocl_packed, int K,
        int N, int ldb, bool transB, int32_t num_threads, int pack_nr,
        bool interleave_split_halves, int group_size,
        std::shared_ptr<void> &ck_weight, bool *was_hit = nullptr,
        int32_t weight_cache_mode = -1);

/**
 * Native W4A8 S4 sibling. Uses `aocl_unreorder_s8s4s32os32` to recover the
 * nibble-packed raw S4 matrix, then writes the CK S4 pack for the same group
 * size.
 */
status_t get_or_cache_aocl_ck_weight_s4(const void *aocl_packed, int K, int N,
        int ldb, bool transB, int32_t num_threads, int pack_nr,
        bool interleave_split_halves, int group_size,
        std::shared_ptr<void> &ck_weight, bool *was_hit = nullptr,
        int32_t weight_cache_mode = -1);

/** Native-packed siblings of the AOCL-to-CK adapters above. */
status_t get_or_cache_native_ck_weight(const void *native_packed, int K, int N,
        int ldb, bool transB, int32_t num_threads, int pack_nr,
        bool interleave_split_halves, std::shared_ptr<void> &ck_weight,
        bool *was_hit = nullptr, int32_t weight_cache_mode = -1);

status_t get_or_cache_native_ck_weight_f16(const void *native_packed, int K,
        int N, int ldb, bool transB, int32_t num_threads, int pack_nr,
        bool interleave_split_halves, std::shared_ptr<void> &ck_weight,
        bool *was_hit = nullptr, int32_t weight_cache_mode = -1);

status_t get_or_cache_native_ck_weight_int8(const void *native_packed, int K,
        int N, int ldb, bool transB, int32_t num_threads, int pack_nr,
        bool interleave_split_halves, std::shared_ptr<void> &ck_weight,
        bool *was_hit = nullptr, int32_t weight_cache_mode = -1);

status_t get_or_cache_native_ck_weight_s4(const void *native_packed, int K,
        int N, int ldb, bool transB, int32_t num_threads, int pack_nr,
        bool interleave_split_halves, int group_size,
        std::shared_ptr<void> &ck_weight, bool *was_hit = nullptr,
        int32_t weight_cache_mode = -1);

/**
 * Convert caller-owned native weights to an AOCL-DLP prepack. Direct/BMM
 * callers admit only A16W4 WOQ; group MatMul may opt into its existing
 * full-width fallback when CK is ineligible. Native unreorder writes temporary
 * raw storage and the AOCL prepack API writes the retained final arena. The
 * returned shared pointer is a call-scoped lease.
 */
status_t get_or_cache_native_aocl_weight(const void *native_packed, int K,
        int N, int ldb, bool transB, int32_t num_threads,
        const matmul_params &params, bool is_weights_const,
        std::shared_ptr<void> &aocl_weight, bool *was_hit = nullptr,
        bool allow_group_fallback = false, int M = 1);

/** Clear every AOCL-derived custom-kernel weight. */
void clear_aocl_ck_weight_cache();

/** Clear every native-derived AOCL-DLP weight. */
void clear_native_aocl_weight_cache();

} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // ZENDNNL_LOWOHA_MATMUL_UNREORDER_CACHE_HPP
