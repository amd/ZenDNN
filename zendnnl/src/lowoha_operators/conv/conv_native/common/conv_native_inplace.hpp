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

#ifndef LOWOHA_CONV_NATIVE_INPLACE_HPP
#define LOWOHA_CONV_NATIVE_INPLACE_HPP

#include <cstddef>
#include <cstdint>
#include "lowoha_operators/conv/conv_native/common/conv_native_pack.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

/// Weight cache mode 2 rewrites a constant filter in its own buffer to its
/// packed layout, when the buffer holds it: an image, the packed filter
/// conv_pack_filter writes, its header's origin naming it written in place
/// from the raw filter's layout (conv_inplace_origin) and its digest that
/// of the header's other fields and of the image's first and last lines.
/// From then on every call that reads the buffer as that filter, in a layout
/// of the same order or as a natively packed one, reads the image, at
/// every mode; the
/// other algorithms read the raw filter rebuilt out of it
/// (conv_unpack_filter). A record of each image's bytes keeps a call from
/// reading raw filter bytes inside an image, and keeps a rewrite from
/// overwriting the raw bytes a call reads. Records never overlap: a call's
/// buffer is its own, so a record over its raw filter whose words the
/// filter does not show (written over) is forgotten, and a rewrite also
/// forgets the records seen only past the raw filter, where it writes.

/// The origin in the header of an image a rewrite wrote in place from a
/// raw filter of layout (hwio, oihw or ohwi): kConvPackInPlace, and 1 plus
/// the layout in the next byte.
inline constexpr uint32_t conv_inplace_origin(conv_weight_layout_t layout) {
    return kConvPackInPlace | (1u + static_cast<uint32_t>(layout)) << 8;
}

/// Whether origin is that of an image a rewrite wrote in place; from, the
/// raw layout it was packed from.
inline bool conv_inplace_origin_of(
        uint32_t origin, conv_weight_layout_t &from) {
    const uint32_t layout = (origin >> 8) - 1;
    if ((origin & 0xffu) != kConvPackInPlace
            || layout > static_cast<uint32_t>(conv_weight_layout_t::ohwi))
        return false;
    from = static_cast<conv_weight_layout_t>(layout);
    return true;
}

/// What a call reading a filter of g at filter finds there.
enum class conv_image_t {
    /// No packed filter of g: the raw filter, or the bytes of another.
    raw,
    /// A packed filter of g: an image whose digest holds, or one that
    /// conv_native_prepack wrote.
    image,
    /// An image a rewrite wrote at the address (its record kept) that is no
    /// packed filter of g now (a header of other dims or types, or a changed
    /// one), or a header of g whose origin and digest are neither a
    /// prepacked filter's nor an image's, or whose lines no longer hold its
    /// digest: another filter's, or overwritten in part, which no call reads.
    /// Also an image packed from a raw layout that orders the filter's
    /// elements otherwise than the call's, which reads its raw bytes as
    /// other weights, and a packed
    /// filter of g where no rewrite wrote one (prepacked, or
    /// an image copied there) in a buffer smaller than it, its header in
    /// the call's raw bytes, which the call cannot read past.
    damaged,
};

/// The packed filter of g at filter, for a call of layout whose buffer there
/// holds bytes bytes, its view set. A buffer that holds g.total_bytes()
/// bytes holds it when its header names g and an image's digest holds over
/// its lines, the image packed from a layout of layout's order (any, for a
/// call of the native layout), read without a lock: a rewrite writes the
/// header's magic last, after the rest of the image. A smaller buffer holds
/// the image an earlier call wrote there, by its record, read past the
/// call's raw bytes only when the record's kept words in them all hold, and
/// then checked as a buffer that holds it is: the record stands for the
/// buffer (an address reused for fewer bytes that copy the image's first
/// ones is undefined). Elsewhere, a header of g in a smaller buffer's raw
/// bytes (64 of them at least) is damaged: a packed filter the call cannot
/// read past them. Bytes that start with the magic without a header of g
/// are damaged only where a rewrite wrote an image; elsewhere they are raw:
/// a raw filter may start with the magic's bytes.
conv_image_t conv_image_at(const void *filter, size_t bytes,
        const conv_pack_geom_t &g, conv_weight_layout_t layout,
        conv_packed_view_t &view);

/// What a rewrite in place did.
enum class conv_rewrite_t {
    /// The buffer holds g's image, view set.
    written,
    /// Another call's rewrite of the filter came first: its image, view set.
    found,
    /// The bytes are not a raw filter's to rewrite (error logged): they lie
    /// in another image, or hold a damaged image of g.
    refused,
    /// Nothing written: the buffer is not 64-byte aligned, the raw filter
    /// is under 64 bytes or starts with the magic's bytes, there is no
    /// memory for the pack, or 16384 images are recorded (logged once).
    /// Pack out of place.
    none,
};

/// Rewrites the raw filter at filter, of layout, in place to g's image, its
/// buffer holding g.total_bytes() writable bytes: packs it into a scratch
/// buffer, writes the image over the raw bytes, its header's magic last, and
/// records it. Waits for a rewrite in progress over the buffer, then records
/// itself, so that the calls that start reading its raw bytes from then on
/// wait for it, and waits for the calls reading them already. Drops the
/// copies the caches keep of the filters whose bytes the image overlaps.
/// The process's first rewrite logs one warning.
conv_rewrite_t conv_rewrite_in_place(void *filter, conv_weight_layout_t layout,
        const conv_pack_geom_t &g, int threads, conv_packed_view_t &view);

/// A call's read of raw filter bytes [filter, filter + bytes), of layout,
/// held from rewrites while it lives once a rewrite in progress over them is
/// done. With g, an image of g at filter (conv_image_at, the call's buffer
/// holding buffer_bytes), which such a rewrite may have left, is found
/// instead, unheld; without g (a call of no packed layout), bytes that start
/// with the magic where a rewrite wrote an image are damaged. Until the
/// process's first rewrite begins, a read takes no lock: it is counted, and
/// a rewrite waits for the reads counted.
class conv_raw_hold_t {
public:
    conv_raw_hold_t(const void *filter, int64_t bytes, size_t buffer_bytes,
            const conv_pack_geom_t *g, conv_weight_layout_t layout);
    ~conv_raw_hold_t();
    conv_raw_hold_t(const conv_raw_hold_t &) = delete;
    conv_raw_hold_t &operator=(const conv_raw_hold_t &) = delete;

    /// raw (the bytes held), image (view()) or damaged.
    conv_image_t state() const { return state_; }
    /// Why the bytes cannot be read as a raw filter (they lie in an image);
    /// nullptr when they can, or with an image or a damaged one.
    const char *refusal() const { return refusal_; }
    const conv_packed_view_t &view() const { return view_; }

private:
    uintptr_t lo_ = 0, hi_ = 0;
    bool held_ = false, counted_ = false;
    conv_image_t state_ = conv_image_t::raw;
    const char *refusal_ = nullptr;
    conv_packed_view_t view_;
};

/// A read of raw bytes [filter, filter + bytes) that no rewrite in place
/// overwrites while it lives, without the hold's search for an image: the
/// out-of-place cache's lookup reads the filter's sampled words under one.
/// Counted, as a hold, until the process's first rewrite begins; from then
/// on held, once a rewrite in progress over the bytes is done.
class conv_raw_read_t {
public:
    conv_raw_read_t(const void *filter, int64_t bytes);
    ~conv_raw_read_t();
    conv_raw_read_t(const conv_raw_read_t &) = delete;
    conv_raw_read_t &operator=(const conv_raw_read_t &) = delete;

private:
    uintptr_t lo_ = 0, hi_ = 0;
    bool held_ = false, counted_ = false;
};

/// The number of images rewrites wrote in this process, which only tests
/// read.
uint64_t conv_inplace_rewrites();

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_INPLACE_HPP
