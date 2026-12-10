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

#ifndef MATMUL_NATIVE_COMMON_NATIVE_BLOCK_HPP
#define MATMUL_NATIVE_COMMON_NATIVE_BLOCK_HPP

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>

#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

// The blocks of a format's layout described as a whole: the K groups of
// words that native_geometry_t gives, and the side tables of the weight,
// those a block holds after its words and those the call gives.  A blocked
// format of its own is a row of kNativeFormatBlocks with the geometry, the
// encode (native_encode.hpp) and the decode of its row in kNativeFormats:
// the pack writes its blocks from them (the words by the writer of its
// encode, a block-tail side by the side writer, native_write_tail_side),
// and the bytes of a block, which size the pack, the weight cache and the
// weight view, are the description's (native_block_col_bytes).  The INT8
// tiles read the weight scales the call gives (native_place_t::caller);
// tiles taking them from a block-tail side come with the first format that
// holds them there.

/// What a side table of a weight holds.
enum class native_side_kind_t : uint8_t { col_sums, scales, zero_points };
inline constexpr const char *kNativeSideKindNames[]
        = {"col_sums", "scales", "zero_points"};

/// How a side table orders its entries: by_group, [G][cols]; by_group_quad,
/// groups of 4 per column, [G / 4][cols][4].
enum class native_side_order_t : uint8_t { by_group, by_group_quad };
inline constexpr const char *kNativeSideOrderNames[]
        = {"by_group", "by_group_quad"};

/// A side table of a format's weight: what it holds; the type of an entry
/// (none: an int32, or a scale of a type the call gives); where it lies;
/// its order; and the K values one entry covers, 0 for all of K or for the
/// groups the call gives.
struct native_side_t {
    native_side_kind_t kind;
    native_scale_t dt;
    native_place_t at;
    native_side_order_t order;
    int group_k;
};

inline constexpr int kNativeMaxSides = 2;

/// The blocks of format id: cols columns, each block its K groups of words,
/// then its block_tail sides in order.  Indexed by native_format_t next to
/// kNativeFormats, so that the format table keeps its layout and the reads
/// of it every call makes keep their code.
struct native_block_desc_t {
    native_format_t id;
    int cols;
    int side_count;
    native_side_t sides[kNativeMaxSides];

    /// The side of kind k; nullptr for a weight without one.
    constexpr const native_side_t *side(native_side_kind_t k) const {
        for (int i = 0; i < side_count; ++i)
            if (sides[i].kind == k) return &sides[i];
        return nullptr;
    }
};

/// The column sums of an s8 block, one int32 per column over the real K.
inline constexpr native_side_t kNativeColSumsAtTail
        = {native_side_kind_t::col_sums, native_scale_t::none,
                native_place_t::block_tail, native_side_order_t::by_group, 0};
/// The weight scales the call gives, {G, N}, read in place.
inline constexpr native_side_t kNativeCallerScales
        = {native_side_kind_t::scales, native_scale_t::none,
                native_place_t::caller, native_side_order_t::by_group, 0};

/// Indexed by native_format_t.
inline constexpr native_block_desc_t kNativeFormatBlocks[] = {
        {native_format_t::bf16, kNativeLayoutPackNr, 0, {}},
        {native_format_t::s8, kNativeLayoutPackNr, 2,
                {kNativeColSumsAtTail, kNativeCallerScales}},
        {native_format_t::s4, kNativeLayoutPackNr, 1, {kNativeCallerScales}},
        {native_format_t::f32, kNativeLayoutPackNr, 0, {}},
        {native_format_t::f16, kNativeLayoutPackNr, 0, {}},
};

constexpr const native_block_desc_t &native_block(native_format_t id) {
    return kNativeFormatBlocks[static_cast<int>(id)];
}

/// The block descriptions agree with the format table: an entry per
/// format at its index, of the layout's columns, at most one side of each
/// kind; column sums exactly where the geometry has them, int32s at the
/// block tail; weight scales exactly for a quantized format, where its
/// contract reads them; no weight zero points, which every quantized format
/// refuses.
constexpr bool native_blocks_agree() {
    if (std::size(kNativeFormatBlocks) != std::size(kNativeFormats))
        return false;
    for (size_t i = 0; i < std::size(kNativeFormatBlocks); ++i) {
        const native_block_desc_t &b = kNativeFormatBlocks[i];
        const native_format_desc_t &f = kNativeFormats[i];
        if (b.id != f.id || b.cols != kNativeLayoutPackNr || b.side_count < 0
                || b.side_count > kNativeMaxSides)
            return false;
        for (int s = 0; s < b.side_count; ++s)
            for (int t = 0; t < s; ++t)
                if (b.sides[s].kind == b.sides[t].kind) return false;
        const native_side_t *sums = b.side(native_side_kind_t::col_sums);
        const native_side_t *scales = b.side(native_side_kind_t::scales);
        if ((sums != nullptr) != f.geometry.col_sums
                || (sums != nullptr
                        && (sums->at != native_place_t::block_tail
                                || sums->dt != native_scale_t::none
                                || sums->group_k != 0))
                || (scales != nullptr) != f.quantized()
                || (scales != nullptr && scales->at != f.contract.scale_at)
                || b.side(native_side_kind_t::zero_points) != nullptr)
            return false;
    }
    return std::size(kNativeSideKindNames) == 3
            && std::size(kNativeSideOrderNames) == 2;
}
static_assert(native_blocks_agree(),
        "the block descriptions disagree with the format table");

/// K groups of a weight of geometry g in the layout.  No intermediate
/// overflows, at any K.
constexpr int native_k_groups(const native_geometry_t &g, int K) {
    return K / g.k_per_word + (K % g.k_per_word != 0);
}

/// Bytes of one entry of side s per column.
constexpr size_t native_side_entry_bytes(const native_side_t &s) {
    return s.dt == native_scale_t::none ? sizeof(int32_t)
                                        : native_scale_bytes(s.dt);
}

/// The groups of side s over K: one per group_k K values, one in all for
/// group_k 0.
constexpr size_t native_side_groups(const native_side_t &s, int K) {
    return s.group_k > 0
            ? static_cast<size_t>(K / s.group_k + (K % s.group_k != 0))
            : 1;
}

/// The entries of side s per column over K: its groups, for by_group_quad
/// rounded up to whole quads (the entries past the groups hold zero).
constexpr size_t native_side_entries(const native_side_t &s, int K) {
    const size_t groups = native_side_groups(s, K);
    return s.order == native_side_order_t::by_group_quad ? (groups + 3) / 4 * 4
                                                         : groups;
}

/// Bytes of side s of a block of cols columns over K, at the block tail.
inline size_t native_side_bytes(const native_side_t &s, int K, int cols) {
    return native_side_entries(s, K) * native_side_entry_bytes(s)
            * static_cast<size_t>(cols);
}

/// Bytes of the K groups of words of a block of format b over K.
inline size_t native_block_words_bytes(
        const native_block_desc_t &b, const native_geometry_t &g, int K) {
    return static_cast<size_t>(native_k_groups(g, K)) * g.word_bytes
            * static_cast<size_t>(b.cols);
}

/// What native_block_side_offset gives for a side the block does not hold at
/// its tail.
inline constexpr size_t kNativeNoTailSide = ~size_t {0};

/// Bytes from the start of a block of format b over K to its side of kind
/// k at its tail: its K groups of words, then the tail sides before it;
/// kNativeNoTailSide when the block holds no side of kind k at its tail.
inline size_t native_block_side_offset(const native_block_desc_t &b,
        const native_geometry_t &g, native_side_kind_t k, int K) {
    size_t at = native_block_words_bytes(b, g, K);
    for (int i = 0; i < b.side_count; ++i) {
        const native_side_t &s = b.sides[i];
        if (s.at != native_place_t::block_tail) continue;
        if (s.kind == k) return at;
        at += native_side_bytes(s, K, b.cols);
    }
    return kNativeNoTailSide;
}

/// Bytes of the block-tail sides of one column of a block of format b over
/// K; with Others only those of other kinds than column sums.
template <bool Others = false>
constexpr size_t native_block_tail_col_bytes(
        const native_block_desc_t &b, int K) {
    size_t bytes = 0;
    for (int i = 0; i < b.side_count; ++i)
        if (b.sides[i].at == native_place_t::block_tail
                && (!Others || b.sides[i].kind != native_side_kind_t::col_sums))
            bytes += native_side_entries(b.sides[i], K)
                    * native_side_entry_bytes(b.sides[i]);
    return bytes;
}

/// Bytes of one column of a block of format b over K: its K groups of
/// words, then its block-tail sides.
constexpr size_t native_block_col_bytes(
        const native_block_desc_t &b, const native_geometry_t &g, int K) {
    return static_cast<size_t>(native_k_groups(g, K)) * g.word_bytes
            + native_block_tail_col_bytes(b, K);
}

/// Bytes of one block of format b over K, its tail sides included.
constexpr size_t native_block_desc_bytes(
        const native_block_desc_t &b, const native_geometry_t &g, int K) {
    return native_block_col_bytes(b, g, K) * static_cast<size_t>(b.cols);
}

/// Whether a format's blocks hold a block-tail side of another kind than
/// column sums.
constexpr bool native_blocks_have_other_tail_sides() {
    for (const native_block_desc_t &b : kNativeFormatBlocks)
        for (int i = 0; i < b.side_count; ++i)
            if (b.sides[i].at == native_place_t::block_tail
                    && b.sides[i].kind != native_side_kind_t::col_sums)
                return true;
    return false;
}

/// native_block_tail_col_bytes<true> of the format of wei_dt, a weight the
/// layout holds: one compare per format, as native_geometry, so that each
/// format's description folds.
template <size_t I = 0>
inline size_t native_block_other_tail_col_bytes(data_type_t wei_dt, int K) {
    constexpr data_type_t dt = kNativeFormats[I].wei_dt;
    if constexpr (I + 1 == std::size(kNativeFormats)) {
        assert(wei_dt == dt);
        return native_block_tail_col_bytes<true>(kNativeFormatBlocks[I], K);
    } else {
        return wei_dt == dt
                ? native_block_tail_col_bytes<true>(kNativeFormatBlocks[I], K)
                : native_block_other_tail_col_bytes<I + 1>(wei_dt, K);
    }
}

/// Bytes of one block of pack_nr columns of a weight of wei_dt and its
/// geometry g over K from its format's description, computed as the
/// geometry gives the words and the column sums (one int32 per column at the
/// block tail, which native_blocks_agree ties to the description), plus the
/// other block-tail sides of the description once a format holds one.
inline size_t native_block_bytes(
        const native_geometry_t &g, data_type_t wei_dt, int K, int pack_nr) {
    const size_t groups = static_cast<size_t>(native_k_groups(g, K));
    size_t others = 0;
    if constexpr (native_blocks_have_other_tail_sides())
        others = native_block_other_tail_col_bytes(wei_dt, K);
    return (groups * g.word_bytes + (g.col_sums ? sizeof(int32_t) : 0) + others)
            * pack_nr;
}

/// The bytes native_block_bytes(g, wei_dt, K, pack_nr) computes are the
/// description's, for every format, at K of every remainder of a K group.
constexpr bool native_block_bytes_agree() {
    for (size_t i = 0; i < std::size(kNativeFormatBlocks); ++i) {
        const native_block_desc_t &b = kNativeFormatBlocks[i];
        const native_geometry_t &g = kNativeFormats[i].geometry;
        for (const int K : {1, 2, 3, 4, 5, 7, 8, 9, 31, 32, 33, 4095, 4097}) {
            const size_t groups = static_cast<size_t>(native_k_groups(g, K));
            if (groups * g.word_bytes + (g.col_sums ? sizeof(int32_t) : 0)
                            + native_block_tail_col_bytes<true>(b, K)
                    != native_block_col_bytes(b, g, K))
                return false;
        }
    }
    return true;
}
static_assert(native_block_bytes_agree(),
        "the block bytes disagree with the block descriptions");

/// Writes side s of the block of columns nb * cols .. nb * cols + cols - 1
/// at out, its place at the tail of the block (native_block_side_offset),
/// from src, the call's table of the side, {G, N} entries of
/// native_side_entry_bytes(s) bytes, entry (g, n) at g * N + n, G the side's
/// groups over K: in its order, the entries past the groups and the columns
/// from N on zero.
inline void native_write_tail_side(const native_side_t &s, int K, int N,
        int cols, int nb, const void *src, uint8_t *out) {
    const size_t bytes = native_side_entry_bytes(s);
    const size_t groups = native_side_groups(s, K);
    const size_t entries = native_side_entries(s, K);
    const bool quads = s.order == native_side_order_t::by_group_quad;
    const uint8_t *in = static_cast<const uint8_t *>(src);
    for (size_t e = 0; e < entries; ++e) {
        for (int c = 0; c < cols; ++c) {
            const int64_t n = static_cast<int64_t>(nb) * cols + c;
            const size_t at = quads
                    ? (e / 4 * static_cast<size_t>(cols) + c) * 4 + e % 4
                    : e * static_cast<size_t>(cols) + c;
            uint8_t *d = out + at * bytes;
            if (e < groups && n < N)
                std::memcpy(d, in + (e * static_cast<size_t>(N) + n) * bytes,
                        bytes);
            else
                std::memset(d, 0, bytes);
        }
    }
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_COMMON_NATIVE_BLOCK_HPP
