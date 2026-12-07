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

#ifndef MATMUL_NATIVE_COMMON_NATIVE_PACK_HPP
#define MATMUL_NATIVE_COMMON_NATIVE_PACK_HPP

#include <cstddef>
#include <cstdint>

#include "common/error_status.hpp"
#include "lowoha_operators/matmul/lowoha_common.hpp"
#include "lowoha_operators/matmul/matmul_native/common/kernel_cache.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_block.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

using zendnnl::error_handling::status_t;

/// Physical native storage for a weight dtype. U4 has no native execution
/// family, but its raw nibbles can round-trip through the signed-S4 encoding
/// and later be converted to an AOCL U4 pack.
inline data_type_t native_storage_weight_dtype(data_type_t wei_dt) {
    return wei_dt == data_type_t::u4 ? data_type_t::s4 : wei_dt;
}

/// K values of an s4 weight in one K group of the layout: an octet, whose
/// 4 bytes per column hold two K quads.
inline constexpr int kNativeS4Octet
        = native_format(native_format_t::s4).geometry.k_per_word;

/// K groups of a weight in the layout: K pairs for bf16, K quads for s8, K
/// octets for s4, K rows for f32 and f16.
inline int native_k_groups(data_type_t wei_dt, int K) {
    return native_k_groups(native_geometry(wei_dt), K);
}

/// Bytes of one block of pack_nr columns of a weight of format b and
/// geometry g over K (native_block_col_bytes).
inline size_t native_block_bytes(const native_block_desc_t &b,
        const native_geometry_t &g, int K, int pack_nr) {
    return native_block_col_bytes(b, g, K) * pack_nr;
}

/// Bytes of one block of pack_nr columns of a weight of wei_dt, from its
/// format's description: the K groups, then the block-tail sides (for s8
/// the pack_nr int32 column sums).
inline size_t native_block_bytes(data_type_t wei_dt, int K, int pack_nr) {
    return native_block_bytes(native_geometry(wei_dt), wei_dt, K, pack_nr);
}

/// The columns the layout holds for a weight of N columns: N rounded up to
/// whole blocks of pack_nr (N itself when pack_nr is not positive).  The
/// columns from N on hold zeros.
inline int native_padded_n(int N, int pack_nr) {
    if (pack_nr <= 0) return N;
    return (N + pack_nr - 1) / pack_nr * pack_nr;
}

/// Whether the layout holds a K x N weight of wei_dt in blocks of pack_nr
/// columns: bf16, s8, s4, f32 or f16, K >= 1, N from 1 to kMaxNativeN and
/// pack_nr == kNativeLayoutPackNr.  A weight of N not a multiple of pack_nr
/// is held in native_padded_n(N, pack_nr) columns, zero from N on.  The
/// layout rule (decide_native_layout) admits no other weight; the functions
/// of the layout, the weight view and the looper assume it.
inline bool native_layout_fits(data_type_t wei_dt, int K, int N, int pack_nr) {
    return native_format_of(wei_dt) != nullptr && K >= 1
            && pack_nr == kNativeLayoutPackNr && N >= 1 && N <= kMaxNativeN;
}

/// Bytes of a K x N weight in the layout (see native_weight_view_t), its
/// padded columns included, rounded up to 64, for a weight
/// native_layout_fits takes.
size_t native_packed_bytes(data_type_t wei_dt, int K, int N, int pack_nr);

/// Writes weight -- [K, N] row-major ldb apart, or [N, K] when transB --
/// into dst (native_packed_bytes) in the layout, splitting the blocks over up
/// to num_threads threads (one inside a parallel region), each block as its
/// format's description gives it (native_block_desc_t): the words by the
/// writer of its encode, then its block-tail sides, the column sums of an
/// s8 weight among them.  Odd K pads a pair, K % 4 != 0 a quad,
/// K % 8 != 0 an s4 octet, with zeros (f32 and f16 weights have no padding);
/// s8 column sums cover the real K.  An s4 weight holds two's-complement
/// nibbles at its linear element index (n * ldb + k with transB, else
/// k * ldb + n, ldb in elements), the even index in the low nibble of its
/// byte.  The pack columns from N to native_padded_n(N, pack_nr) are zero,
/// s8 column sums included, and no byte of the weight past its N columns is
/// read.  For a weight native_layout_fits takes, on a CPU with AVX-512 F, BW
/// and VL (native_base_isa); failure for a null weight or dst, or an ldb
/// below the row length.  The layout depends on the weight alone: the
/// gated tiles of the native BRGEMM pair the halves of a gated call
/// (native_weight_view_t).
status_t native_pack_weight(data_type_t wei_dt, const void *weight, int K,
        int N, int ldb, int pack_nr, bool transB, void *dst, int num_threads);

/// The call's tables of the block-tail sides of a weight that the pack
/// writes (native_write_tail_side), by native_side_kind_t; nullptr for a
/// kind its blocks do not hold at their tail.  The pack computes column
/// sums itself.
struct native_pack_sides_t {
    const void *src[std::size(kNativeSideKindNames)] = {};
};

/// native_pack_weight with the tables of the weight's block-tail sides;
/// failure also when its format's blocks hold a side at their tail, other
/// than column sums, that sides does not give.
status_t native_pack_weight(data_type_t wei_dt, const void *weight, int K,
        int N, int ldb, int pack_nr, bool transB,
        const native_pack_sides_t &sides, void *dst, int num_threads);

/// Number of independently writable parts of native_pack_weight. 0 when the
/// request cannot be represented. Parts cover every output byte exactly once.
int native_pack_part_count(
        data_type_t wei_dt, int K, int N, int pack_nr, bool transB);

/// Writes one part in [0, native_pack_part_count). The caller may run distinct
/// parts concurrently; weight, sides and dst must outlive all of them.
status_t native_pack_weight_part(data_type_t wei_dt, const void *weight, int K,
        int N, int ldb, int pack_nr, bool transB,
        const native_pack_sides_t &sides, void *dst, int part);

inline status_t native_pack_weight_part(data_type_t wei_dt, const void *weight,
        int K, int N, int ldb, int pack_nr, bool transB, void *dst, int part) {
    return native_pack_weight_part(wei_dt, weight, K, N, ldb, pack_nr, transB,
            native_pack_sides_t {}, dst, part);
}

/// The tiles native_pack_weight splits a bf16, f32 or f16 weight stored
/// [K, N] into, for n_blocks whole blocks over k_groups K groups (K pairs for
/// bf16, K rows for f32 and f16): 0 when their count passes the int range
/// the threads' loop counts in, and such a weight packs block by block.
int native_pack_tiles(int n_blocks, int k_groups);

/// Inverse of native_pack_weight for bf16, f16, f32, s8 and s4 (also the
/// storage alias used by u4): writes every real weight element back to weight
/// (same arguments as the pack).  K/N padding, S8 column sums and the padding
/// of a padded ldb are not written.  S4 destination padding shares bytes with
/// real nibbles and keeps its original nibble values.
void native_unpack_weight(data_type_t wei_dt, const void *packed, int K, int N,
        int ldb, int pack_nr, bool transB, void *weight, int num_threads);

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_COMMON_NATIVE_PACK_HPP
