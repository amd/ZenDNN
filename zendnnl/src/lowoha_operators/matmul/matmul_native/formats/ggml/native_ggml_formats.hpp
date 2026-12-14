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

#ifndef MATMUL_NATIVE_FORMATS_GGML_NATIVE_GGML_FORMATS_HPP
#define MATMUL_NATIVE_FORMATS_GGML_NATIVE_GGML_FORMATS_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string_view>

#include "lowoha_operators/matmul/lowoha_common.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format_desc.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/ggml/q4_0/q4_0_format.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/ggml/q4_k/q4_k_format.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/ggml/q8_0/q8_0_format.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/native_formats.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The GGML formats, the descriptors of their modules (formats/<ggml>/), each
/// over the storage format of its weights.  Row i is native_ggml_t(i + 1).
inline constexpr native_ggml_desc_t kNativeGgmlFormats[]
        = {kNativeQ4_0Format, kNativeQ8_0Format, kNativeQ4_KFormat};

/// Whether row i of kNativeGgmlFormats is the descriptor of
/// native_ggml_t(i + 1), for every row.
constexpr bool native_ggml_formats_in_order() {
    for (size_t i = 0; i < std::size(kNativeGgmlFormats); ++i)
        if (kNativeGgmlFormats[i].id != static_cast<native_ggml_t>(i + 1))
            return false;
    return true;
}
static_assert(native_ggml_formats_in_order(),
        "a row per GGML format module, in native_ggml_t order from its first "
        "format");

/// A row per GGML format: a new enumerator, which comes before count, fails to
/// compile on every compiler until its module's row is in kNativeGgmlFormats.
static_assert(std::size(kNativeGgmlFormats) + 1
                == static_cast<size_t>(native_ggml_t::count),
        "a row of kNativeGgmlFormats per GGML format of native_ggml_t");

/// The descriptor of GGML format id, which is not none.
constexpr const native_ggml_desc_t &native_ggml(native_ggml_t id) {
    return kNativeGgmlFormats[static_cast<size_t>(id) - 1];
}

/// Each format of rows marks its weights with a mark of its own, other than
/// 0; its storage is a quantized format of group scales whose scale types
/// hold the contract's and whose kernels apply its affine term; its blocks
/// are whole groups of whole K quads, each of more bytes than its values take
/// at the storage format's bits.
template <size_t N>
constexpr bool native_ggml_formats_agree(const native_ggml_desc_t (&rows)[N]) {
    for (size_t i = 0; i < N; ++i) {
        const native_ggml_desc_t &g = rows[i];
        if (static_cast<size_t>(g.storage) >= std::size(kNativeFormats))
            return false;
        const native_format_desc_t &s
                = kNativeFormats[static_cast<size_t>(g.storage)];
        const native_ggml_contract_t &c = g.contract;
        if (g.mark == 0 || !s.quantized()
                || (s.contract.scale_grains
                           & native_grain_bit(native_grain_t::group))
                        == 0
                || (s.contract.scale_types & native_scale_bit(c.scale)) == 0
                || !native_applies_offset(s.contract, c.offset)
                || c.scale == native_scale_t::none || c.group_k <= 0
                || c.group_k % 4 != 0 || c.block_k % c.group_k != 0
                || static_cast<int64_t>(c.block_bytes) * 8
                        <= static_cast<int64_t>(c.block_k)
                                * s.geometry.elem_bits)
            return false;
        for (size_t j = 0; j < i; ++j)
            if (rows[j].mark == g.mark) return false;
    }
    return true;
}
static_assert(native_ggml_formats_agree(kNativeGgmlFormats),
        "the GGML formats disagree with their storage formats or their marks");

/// Each format of rows has a name, none the name of a format or of another
/// GGML format: the tuning file's dtype key finds a weight type by its name.
template <size_t N>
constexpr bool native_ggml_names_distinct(const native_ggml_desc_t (&rows)[N]) {
    for (size_t i = 0; i < N; ++i) {
        if (rows[i].name == nullptr) return false;
        const std::string_view name = rows[i].name;
        if (name.empty()) return false;
        for (const native_format_desc_t &f : kNativeFormats)
            if (name == f.name) return false;
        for (size_t j = 0; j < i; ++j)
            if (name == rows[j].name) return false;
    }
    return true;
}
static_assert(native_ggml_names_distinct(kNativeGgmlFormats),
        "each GGML format has a name of its own, none a format's");

/// A mark of pack_format::ggml_type: the GGML format whose weights it marks
/// and their data type, those of the storage format; none of each for a
/// value no format marks.
struct native_ggml_mark_t {
    native_ggml_t id = native_ggml_t::none;
    data_type_t wei_dt = data_type_t::none;
};

constexpr std::array<native_ggml_mark_t, 256> native_ggml_marks() {
    std::array<native_ggml_mark_t, 256> marks {};
    for (const native_ggml_desc_t &g : kNativeGgmlFormats)
        marks[g.mark]
                = {g.id, kNativeFormats[static_cast<size_t>(g.storage)].wei_dt};
    return marks;
}

/// Indexed by the mark.
inline constexpr std::array<native_ggml_mark_t, 256> kNativeGgmlMarks
        = native_ggml_marks();

/// The GGML format of a weight of type wei_dt marked mark: the format of the
/// mark where its storage holds weights of type wei_dt, none otherwise.
constexpr native_ggml_t native_ggml_of(uint8_t mark, data_type_t wei_dt) {
    const native_ggml_mark_t &m = kNativeGgmlMarks[mark];
    return m.wei_dt == wei_dt ? m.id : native_ggml_t::none;
}

/// The GGML format of a call's weight of type wei_dt as the unpack normalized
/// it (pack_format::ggml_type); the native BRGEMM refuses a weight that is
/// still packed before it asks.
inline native_ggml_t native_ggml_of(
        const matmul_params &params, data_type_t wei_dt) {
    return native_ggml_of(params.packing.ggml_type, wei_dt);
}

/// The GGML format of a call's weight that a GGML pack still holds
/// (pack_format_b 1): that of the mark the unpack will give it
/// (ggml_packed_mark); none for another call or a weight type the unpack
/// refuses.
inline native_ggml_t native_ggml_packed(const matmul_params &params) {
    if (params.packing.pack_format_b != 1) return native_ggml_t::none;
    const uint8_t mark
            = ggml_packed_mark(params.dtypes.wei, params.packing.ggml_type);
    return kNativeGgmlMarks[mark].id;
}

/// Whether a call's weight is a GGML pack of a format whose single calls the
/// native BRGEMM serves (native_ggml_desc_t::dense_native).
inline bool native_ggml_dense_native(const matmul_params &params) {
    const native_ggml_t id = native_ggml_packed(params);
    return id != native_ggml_t::none && native_ggml(id).dense_native;
}

/// Whether a call's weight is the one the unpack made of a GGML pack (its
/// mark, pack_format_b 0) of a format whose single calls the native BRGEMM
/// serves: the library's buffer, sized for the native image
/// (ggml_unpack_weight_capacity), which weight cache mode 2 rewrites in
/// place whatever its storage format's cache rule.  A call over it that the
/// native BRGEMM hands back reads it while it holds no image; over an image,
/// which no other route reads, the call fails.
inline bool native_ggml_unpacked(const matmul_params &params) {
    if (params.packing.pack_format_b != 0) return false;
    const native_ggml_t id = native_ggml_of(params, params.dtypes.wei);
    return id != native_ggml_t::none && native_ggml(id).dense_native;
}

/// Bytes of a pack of GGML format id, which is not none, of N columns over K
/// (K, N >= 1): ceil(K / block_k) blocks of block_bytes per column.
constexpr size_t native_ggml_pack_bytes(native_ggml_t id, int K, int N) {
    const native_ggml_contract_t &c = native_ggml(id).contract;
    const int blocks = K / c.block_k + (K % c.block_k != 0);
    return static_cast<size_t>(N) * static_cast<size_t>(blocks)
            * static_cast<size_t>(c.block_bytes);
}

/// Whether the contract of GGML format id has an affine term; false for none.
constexpr bool native_ggml_has_offset(native_ggml_t id) {
    return id != native_ggml_t::none
            && native_ggml(id).contract.offset != native_offset_t::none;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_FORMATS_GGML_NATIVE_GGML_FORMATS_HPP
