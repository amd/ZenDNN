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

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

/// The families of the native convolution, by input and filter type.
enum class conv_family_t : uint8_t {
    bf16, ///< bf16 input and filter, f32 accumulation
    int8, ///< u8 or s8 input over an s8 filter, int32 accumulation
};

inline const char *conv_family_name(conv_family_t f) {
    return f == conv_family_t::int8 ? "int8" : "bf16";
}

/// Output channels per block of a packed filter: one kernel tile's columns.
inline constexpr int64_t kConvBlockN = 32;
/// Bytes of one K group of a block: 32 columns of v elements.
inline constexpr int64_t kConvGroupBytes = 128;
/// Bytes before the first block of a packed filter (conv_pack_header_t).
inline constexpr int64_t kConvPackHeaderBytes = 64;
inline constexpr uint32_t kConvPackMagic = 0x564e435a; // "ZCNV"
inline constexpr uint32_t kConvPackVersion = 1;

/// The geometry of a natively packed filter.
///
/// Block b holds output channels 32b .. 32b + 31, zero past OC, as `taps`
/// segments: one per filter position (kh, kw) in row-major order, or with
/// fold_kw one per filter row kh. Segment t is [k_groups][32][v] of the
/// filter at its position, K index k = ic (with fold_kw, kw * ic_pad + ic),
/// zero past IC; v is 2 for bf16 and 4 for int8. An int8 segment ends in its
/// 32 int32 column sums, and an int8 block of more than one segment in the 32
/// sums over all of them. A 1x1 filter's block is thus the native matmul
/// block of its [IC x 32] columns, sums included.
struct conv_pack_geom_t {
    conv_family_t family = conv_family_t::bf16;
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

    /// Bytes from a segment to its column sums (int8).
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
    int64_t reserved[2];
};
static_assert(sizeof(conv_pack_header_t) == kConvPackHeaderBytes,
        "the header fills the bytes before the first block");

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_FORMAT_HPP
