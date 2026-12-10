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

#ifndef LOWOHA_CONV_NATIVE_FORMAT_HPP
#define LOWOHA_CONV_NATIVE_FORMAT_HPP

#include <cstddef>
#include <cstdint>
#include <iterator>

#include "common/data_types.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_types.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

using zendnnl::common::data_type_t;

/// The families of the native convolution, by input and filter type: an
/// index of kConvFamilies (conv_native_families.hpp), which holds their
/// facts.
enum class conv_family_t : uint8_t {
    bf16, ///< bf16 input and filter, f32 accumulation
    int8, ///< u8 or s8 input over an s8 filter, int32 accumulation
};

/// Output channels per block of a packed filter: one kernel tile's columns.
inline constexpr int64_t kConvBlockN = 32;
/// Bytes of one K group of a block: 32 columns of v elements.
inline constexpr int64_t kConvGroupBytes = 128;
/// Bytes before the first block of a packed filter (conv_pack_header_t).
inline constexpr int64_t kConvPackHeaderBytes = 64;
inline constexpr uint32_t kConvPackMagic = 0x564e435a; // "ZCNV"
inline constexpr uint32_t kConvPackVersion = 1;
/// The header's origin of an image written in place (conv_pack_header_t).
inline constexpr uint32_t kConvPackInPlace = 1;

// The formats of a packed filter, described as the native BRGEMM describes
// its weights' (matmul_native/common/native_block.hpp): how a block's words
// hold the filter's elements, and the side tables a block holds after them.
// A format of its own is a row of kConvFormats and of kConvFormatBlocks,
// and a writer of the packer (conv_native_pack.cpp); the bytes of a segment
// and of a block are the description's (conv_pack_geom).

/// How a packed filter stores the filter's elements: an index of
/// kConvFormats.
enum class conv_format_t : uint8_t { bf16, s8 };

/// A format: the filter type it stores, the bytes of an element and the K
/// values of a 4-byte word.  Its words are those of the native BRGEMM's
/// format words, whose geometry (the encode among it) the packer follows
/// and checks: a 1x1 filter's block is that format's block of its 32
/// columns, side tables included.
struct conv_format_desc_t {
    conv_format_t id;
    const char *name;
    data_type_t wei_dt;
    int elem_bytes;
    int k_per_word;
    matmul::native::native_format_t words;
};

inline constexpr conv_format_desc_t kConvFormats[] = {
        {conv_format_t::bf16, "bf16", data_type_t::bf16, 2, 2,
                matmul::native::native_format_t::bf16},
        {conv_format_t::s8, "s8", data_type_t::s8, 1, 4,
                matmul::native::native_format_t::s8},
};

constexpr const conv_format_desc_t &conv_format(conv_format_t f) {
    return kConvFormats[static_cast<size_t>(f)];
}

/// What a side table of a block holds: col_sums, the int32 sums of each
/// column over a segment's K; col_totals, those over every segment.
enum class conv_side_kind_t : uint8_t { col_sums, col_totals };
inline constexpr const char *kConvSideKindNames[] = {"col_sums", "col_totals"};

/// Where a side table lies: seg_tail, after each segment's K groups;
/// block_tail, after the block's segments, in a block of more than one (a
/// block of one segment holds its segment's only).
enum class conv_side_place_t : uint8_t { seg_tail, block_tail };
inline constexpr const char *kConvSidePlaceNames[] = {"seg_tail", "block_tail"};

/// A side table of a block: what it holds, where, and the bytes of one
/// column's entry.
struct conv_side_t {
    conv_side_kind_t kind;
    conv_side_place_t at;
    int entry_bytes;
};

inline constexpr int kConvMaxSides = 2;

/// The blocks of format id: cols columns, each segment its K groups of
/// words, then the sides at its tail; the sides at the block's tail after
/// the segments.  Indexed by conv_format_t next to kConvFormats.
struct conv_block_desc_t {
    conv_format_t id;
    int cols;
    int side_count;
    conv_side_t sides[kConvMaxSides];

    /// The side of kind k; nullptr for a block without one.
    constexpr const conv_side_t *side(conv_side_kind_t k) const {
        for (int i = 0; i < side_count; ++i)
            if (sides[i].kind == k) return &sides[i];
        return nullptr;
    }
    /// Bytes per column of the sides at place at.
    constexpr int64_t side_bytes(conv_side_place_t at) const {
        int64_t bytes = 0;
        for (int i = 0; i < side_count; ++i)
            if (sides[i].at == at) bytes += sides[i].entry_bytes;
        return bytes;
    }
};

inline constexpr conv_block_desc_t kConvFormatBlocks[] = {
        {conv_format_t::bf16, static_cast<int>(kConvBlockN), 0, {}},
        {conv_format_t::s8, static_cast<int>(kConvBlockN), 2,
                {{conv_side_kind_t::col_sums, conv_side_place_t::seg_tail,
                         sizeof(int32_t)},
                        {conv_side_kind_t::col_totals,
                                conv_side_place_t::block_tail,
                                sizeof(int32_t)}}},
};

constexpr const conv_block_desc_t &conv_block(conv_format_t f) {
    return kConvFormatBlocks[static_cast<size_t>(f)];
}

/// The block descriptions agree with the formats: an entry per format at
/// its index, of 32 columns, at most one side of each kind; K groups of a
/// column's 4-byte word; column totals exactly where column sums, which lie
/// at the segments' tails and the totals at the block's.
constexpr bool conv_blocks_agree() {
    if (std::size(kConvFormatBlocks) != std::size(kConvFormats)
            || std::size(kConvSideKindNames) != 2
            || std::size(kConvSidePlaceNames) != 2)
        return false;
    for (size_t i = 0; i < std::size(kConvFormats); ++i) {
        const conv_format_desc_t &f = kConvFormats[i];
        const conv_block_desc_t &b = kConvFormatBlocks[i];
        if (static_cast<size_t>(f.id) != i || b.id != f.id
                || b.cols != kConvBlockN || b.side_count < 0
                || b.side_count > kConvMaxSides
                || kConvBlockN * f.elem_bytes * f.k_per_word != kConvGroupBytes)
            return false;
        for (int s = 0; s < b.side_count; ++s)
            for (int t = 0; t < s; ++t)
                if (b.sides[s].kind == b.sides[t].kind) return false;
        const conv_side_t *sums = b.side(conv_side_kind_t::col_sums);
        const conv_side_t *totals = b.side(conv_side_kind_t::col_totals);
        if ((sums != nullptr) != (totals != nullptr)
                || (sums != nullptr
                        && (sums->at != conv_side_place_t::seg_tail
                                || totals->at != conv_side_place_t::block_tail
                                || sums->entry_bytes != sizeof(int32_t)
                                || totals->entry_bytes != sizeof(int32_t))))
            return false;
    }
    return true;
}
static_assert(conv_blocks_agree(),
        "the block descriptions disagree with the formats");

/// The geometry of a natively packed filter.
///
/// Block b holds output channels 32b .. 32b + 31, zero past OC, as `taps`
/// segments: one per filter position (kh, kw) in row-major order, or with
/// fold_kw one per filter row kh. Segment t is [k_groups][32][v] of the
/// filter at its position, K index k = ic (with fold_kw, kw * ic_pad + ic),
/// zero past IC; v is the format's K values of a word (2 for bf16, 4 for
/// s8). A segment ends in its format's seg_tail sides, the s8 format's 32
/// int32 column sums, and a block of more than one segment in its
/// block_tail sides, the s8 format's 32 sums over all of them. A 1x1
/// filter's block is thus the native matmul block of its [IC x 32] columns,
/// sums included.
struct conv_pack_geom_t {
    conv_family_t family = conv_family_t::bf16;
    conv_format_t format = conv_format_t::bf16; ///< the family's format
    int64_t ic = 0;
    int64_t oc = 0;
    int64_t kh = 0;
    int64_t kw = 0;
    int vnni = 2; ///< v
    int64_t ic_pad = 0; ///< IC rounded up to v
    bool fold_kw = false;
    int64_t taps = 0; ///< kh * kw, or kh with fold_kw
    int64_t k_tap = 0; ///< K of one segment: ic_pad, or kw * ic_pad
    int64_t k_groups = 0; ///< k_tap / v
    int64_t tap_bytes = 0;
    int64_t block_bytes = 0;
    int64_t blocks = 0; ///< ceil(OC / 32)

    /// Bytes from a segment to its column sums (the s8 format).
    int64_t sums_offset() const { return k_groups * kConvGroupBytes; }
    /// Bytes of the packed filter, header included.
    int64_t total_bytes() const {
        return kConvPackHeaderBytes + blocks * block_bytes;
    }
};

/// The geometry of family's packed filter of these dims; false when there is
/// none (a dim below 1 or past int32, or bytes past int64).
bool conv_pack_geom(conv_family_t family, int64_t ic, int64_t oc, int64_t kh,
        int64_t kw, conv_pack_geom_t &g);

/// The first 64 bytes of a packed filter.
struct conv_pack_header_t {
    uint32_t magic;
    uint32_t version;
    uint32_t family;
    uint32_t fold_kw;
    int64_t ic;
    int64_t oc;
    int64_t kh;
    int64_t kw;
    /// The blocks' format plus 1 (conv_format_t); 0 in a filter packed by
    /// a build before the field, whose blocks are of the format its family
    /// had then (conv_packed_before_the_field_as).
    uint32_t format;
    /// kConvPackInPlace, with the raw layout it was packed from, in an image
    /// a call wrote over the raw filter in the filter's own buffer
    /// (conv_inplace_origin in conv_native_inplace.hpp); 0 in a filter that
    /// conv_native_prepack packed, or a build before the field.
    uint32_t origin;
    /// An image's digest of its header's other fields, and of its first and
    /// last lines after the header
    /// (image_digest in conv_native_inplace.cpp), which every call that
    /// reads it checks; 0 in the others.
    uint64_t digest;
};
static_assert(sizeof(conv_pack_header_t) == kConvPackHeaderBytes,
        "the header fills the bytes before the first block");

/// The formats of the families' blocks in a filter packed before the header
/// named its format, indexed by conv_family_t: the families' formats then,
/// fixed whatever a family's format becomes.  A later family had none.
inline constexpr conv_format_t kConvFormatsBeforeTheField[]
        = {conv_format_t::bf16, conv_format_t::s8};

/// Whether a filter of family packed before the field holds blocks of
/// format, so that its header (format 0) reads as them.
constexpr bool conv_packed_before_the_field_as(
        conv_family_t family, conv_format_t format) {
    const size_t i = static_cast<size_t>(family);
    return i < std::size(kConvFormatsBeforeTheField)
            && kConvFormatsBeforeTheField[i] == format;
}

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_FORMAT_HPP
