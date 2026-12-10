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

#ifndef MATMUL_NATIVE_COMMON_NATIVE_FORMAT_DESC_HPP
#define MATMUL_NATIVE_COMMON_NATIVE_FORMAT_DESC_HPP

#include <cstdint>
#include <limits>

#include "common/data_types.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_types.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

// The description of a weight format (native_format_desc_t), which the
// module of each format (formats/<fmt>/) gives as a constant and the
// registry (formats/native_formats.hpp) gathers in kNativeFormats.

/// The instruction set a format's or a family's kernels need besides
/// native_base_isa.
enum class native_isa_t : uint8_t {
    base,
    avx512_bf16,
    avx512_vnni,
    avx512_fp16
};

/// The granularities of weight scales; a set of them is a mask of
/// native_grain_bit.
enum class native_grain_t : uint8_t { tensor, channel, group };

constexpr uint8_t native_grain_bit(native_grain_t g) {
    return static_cast<uint8_t>(1u << static_cast<unsigned>(g));
}

/// A set of data types is a mask of these bits.
constexpr uint32_t native_type_bit(data_type_t dt) {
    return 1u << static_cast<unsigned>(dt);
}
static_assert(static_cast<unsigned>(data_type_t::f8_e8m0) < 32,
        "every data type has a bit of a native_type_bit mask");

/// The foreign prepack a weight may come in, which the weight cache
/// unreorders: the aocl_dlp_blocked one of a bf16 weight, or of an s8 weight
/// for a u8 source.
enum class native_prepack_t : uint8_t { none, bf16, u8s8 };

/// How the pack writes a weight's elements into the layout's words.
enum class native_encode_t : uint8_t {
    copy, ///< as the weight stores them
    nibble_offset, ///< two's-complement nibbles plus 8
};

/// How the kernels read the layout's words: none, as stored; byte_offset,
/// each byte as the unsigned operand of the u8 x s8 dot product, the weight
/// plus 128 (over an s8 source); nibble_offset, the two nibble planes of each
/// byte, the weights plus 8 as the pack stored them.
enum class native_decode_t : uint8_t { none, byte_offset, nibble_offset };

/// The kernels' reading of the layout's words of a format of decode D
/// (native_format_desc_t::decode): the decode of 64 loaded bytes with a
/// constant the kernel broadcasts once and holds in a register over its K
/// loop.  Each decode is specialized in the module of its format
/// (formats/<fmt>/<fmt>_decode.hpp, gathered by formats/native_decodes.hpp);
/// the kernels take it as native_decode_of<F>
/// (brgemm/kernel/native_decode.hpp).
template <native_decode_t D>
struct native_decode;

/// Where a side table of a weight lies (native_block.hpp): caller, a buffer
/// of the call, which the tiles read in place (weight scales: {G, N},
/// element (g, n) at g * N + n); block_tail, in the layout, after the K
/// groups of each block.
enum class native_place_t : uint8_t { caller, block_tail };

/// The layout's blocks of kNativeLayoutPackNr columns: K groups of one word
/// per column, zero past K, then with col_sums one int32 per column, the
/// sum of its weights.  A word of 2 planes holds its first k_per_word / 2
/// K values in the low nibbles of its bytes and the others in the high
/// nibbles, byte q K values q and k_per_word / 2 + q.
struct native_geometry_t {
    int elem_bits;
    int word_bytes;
    int k_per_word;
    int planes;
    native_encode_t encode;
    bool col_sums;
};

/// Sources the layout rule refuses, and why.
struct native_refusal_t {
    uint32_t types; ///< a native_type_bit mask
    const char *why;
};

/// The largest K or weight scale group taken, and why a larger one is
/// refused.
struct native_limit_t {
    int max;
    const char *why;
};

inline constexpr native_limit_t kNativeNoLimit {
        std::numeric_limits<int32_t>::max(), nullptr};

/// The calls over a format's layout that the layout rule takes, checked in
/// this order: the source (each refusal in turn), the instruction set, K
/// against k, the weight scale groups, then K against the largest whose
/// whole K groups an int holds (native_max_layout_k).
struct native_contract_t {
    native_refusal_t src_refusals[2];
    native_isa_t isa;
    /// A bf16 or f32 source the call quantizes to u8 or s8 multiplies as
    /// the quantized source.
    bool dynamic_quant;
    /// Bits of a source element the kernels read (of the quantized source
    /// when the call quantizes it).
    int src_bits;
    /// The granularities of its weight scales, 0 for a weight without
    /// scales.  With group, a weight in groups along K takes groups of whole
    /// K quads, within group; with channel too, one group over K is a scale
    /// per column, which takes any K.
    uint8_t scale_grains;
    native_limit_t k;
    const char *group_refusal;
    native_limit_t group;
    /// Why a K past native_max_layout_k is refused; nullptr where k already
    /// keeps K below it.
    const char *layout_k_refusal;
    /// Where its weight scales lie.
    native_place_t scale_at;
    /// The INT8 call checks, after the layout rule: why weight zero points
    /// are refused (a quantized format), why a source zero point is refused
    /// (nullptr: the call's quantization decides), and why weight scales
    /// without groups are refused (a format of group scales only).
    const char *wei_zp_refusal;
    const char *src_zp_refusal;
    const char *ungrouped_refusal;
    /// The types its weight scales take, a native_scale_bit mask; 0 for a
    /// weight without scales.
    uint8_t scale_types;
    /// A transposed source the call quantizes is quantized as given, its
    /// quantized rows still transposed, as matmul's other route of the
    /// format quantizes it; otherwise only one quantized to s8 with scales
    /// per row or per group narrower than f32 is (quantize_source).
    bool transposed_as_given;
};

/// The scale types of the weight scales of today's quantized formats.
inline constexpr uint8_t kNativeFloatScales
        = native_scale_bit(native_scale_t::f32)
        | native_scale_bit(native_scale_t::f16)
        | native_scale_bit(native_scale_t::bf16);

/// What the weight cache does with a format's weights.
struct native_cache_rules_t {
    /// Rewritten in place at weight cache mode 2 when the layout fits the
    /// buffer.
    bool in_place;
    /// An image written in place unpacks to the raw weight.
    bool unpack;
    native_prepack_t foreign_prepack;
};

struct native_format_desc_t {
    native_format_t id;
    /// The weight type's name in the planner's lines.
    const char *name;
    data_type_t wei_dt;
    native_geometry_t geometry;
    native_decode_t decode;
    /// The offset decode adds to each weight is 1 << offset_bits, which the
    /// group shifts cancel; 0 with none.
    int offset_bits;
    native_contract_t contract;
    native_cache_rules_t cache;

    constexpr bool quantized() const { return contract.scale_grains != 0; }
};

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_COMMON_NATIVE_FORMAT_DESC_HPP
