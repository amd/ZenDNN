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

#ifndef LOWOHA_CONV_NATIVE_PACK_HPP
#define LOWOHA_CONV_NATIVE_PACK_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include "lowoha_operators/conv/conv_native/common/conv_native_format.hpp"
#include "lowoha_operators/conv/lowoha_conv_common.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

/// A packed filter's blocks, by its geometry.
struct conv_packed_view_t {
    conv_pack_geom_t g;
    const uint8_t *base = nullptr; ///< Block 0

    const uint8_t *block(int64_t b) const { return base + b * g.block_bytes; }
    const uint8_t *tap(int64_t b, int64_t t) const {
        return block(b) + t * g.tap_bytes;
    }
    /// The 32 column sums of segment t of block b (int8).
    const int32_t *tap_sums(int64_t b, int64_t t) const {
        return reinterpret_cast<const int32_t *>(tap(b, t) + g.sums_offset());
    }
    /// The 32 column sums over every segment of block b (int8).
    const int32_t *total_sums(int64_t b) const {
        return g.taps == 1 ? tap_sums(b, 0)
                           : reinterpret_cast<const int32_t *>(
                                     block(b) + g.taps * g.tap_bytes);
    }
};

/// Packs filter, in layout (hwio, oihw or ohwi) and of the filter type of
/// g.family (bf16 or s8), into dst's g.total_bytes() bytes: the header, then
/// the blocks, packed by up to threads threads.
void conv_pack_filter(const void *filter, conv_weight_layout_t layout,
        const conv_pack_geom_t &g, void *dst, int threads);

/// The header conv_pack_filter writes for g, its origin and digest 0.
conv_pack_header_t conv_pack_header(const conv_pack_geom_t &g);

/// The bytes of g's raw filter: its elements, of its format's type.
int64_t conv_filter_bytes(const conv_pack_geom_t &g);

/// The raw filter of view, in layout (hwio, oihw or ohwi), into filter's
/// conv_filter_bytes(view.g) bytes: every element conv_pack_filter packed,
/// unpacked by up to threads threads.
void conv_unpack_filter(const conv_packed_view_t &view,
        conv_weight_layout_t layout, void *filter, int threads);

/// The view of packed, a filter conv_pack_filter wrote, when its header
/// matches family and the dims; false otherwise.
bool conv_packed_view(const void *packed, conv_family_t family, int64_t ic,
        int64_t oc, int64_t kh, int64_t kw, conv_packed_view_t &view);

/// A packed filter the cache owns: g.total_bytes() bytes, 64-byte aligned.
struct conv_packed_buffer_t {
    conv_pack_geom_t g;
    uint8_t *data = nullptr;
    conv_packed_buffer_t() = default;
    conv_packed_buffer_t(const conv_packed_buffer_t &) = delete;
    conv_packed_buffer_t &operator=(const conv_packed_buffer_t &) = delete;
    ~conv_packed_buffer_t();
};

/// A buffer of g's packed filter, not yet written; nullptr when its bytes
/// cannot be allocated.
std::shared_ptr<conv_packed_buffer_t> conv_alloc_packed(
        const conv_pack_geom_t &g);

/// The packed filter of a constant filter, from the process cache: keyed by
/// its address, layout and geometry, and found again only while sampled bytes
/// of the filter hash as they did at its pack. A miss packs it and keeps it;
/// the cache starts over when it would pass 1024 filters or 2 GiB. nullptr
/// when the buffer cannot be allocated.
std::shared_ptr<const conv_packed_buffer_t> conv_cached_pack(const void *filter,
        conv_weight_layout_t layout, const conv_pack_geom_t &g, int threads);

/// The cached packed filter conv_cached_pack would find, without packing
/// one: nullptr on a miss.
std::shared_ptr<const conv_packed_buffer_t> conv_cached_find(const void *filter,
        conv_weight_layout_t layout, const conv_pack_geom_t &g);

/// Drops the cached packed filters whose raw bytes overlap [filter, filter +
/// bytes), the buffer a rewrite in place writes (conv_native_inplace.hpp).
void conv_cached_pack_forget(const void *filter, int64_t bytes);

/// The raw filter, in layout, rebuilt out of the image a rewrite in place
/// wrote at image (view its blocks), for the other algorithms' calls on a
/// constant filter: kept, and found again by the image's address, the
/// layout, the dims and the image's digest. nullptr when the buffer cannot
/// be allocated, when 1024 copies or 2 GiB of them are kept (logged once),
/// or when a clear runs, or took the copies, while this one was rebuilt:
/// the call then rebuilds its own. A copy stays at its address until
/// clear_conv_onednn_weight_caches frees it: the oneDNN convolution keeps
/// its reorders of a constant filter by its address.
std::shared_ptr<const void> conv_cached_unpack(const void *image,
        const conv_packed_view_t &view, conv_weight_layout_t layout,
        int threads);

/// Stops finding the raw filters kept for the image at image, which a
/// rewrite is replacing; they stay allocated until
/// clear_conv_onednn_weight_caches.
void conv_cached_unpack_retire(const void *image);

/// Takes every raw filter conv_cached_unpack kept, found or retired: no
/// later call finds them, and the calls reading them hold their own
/// references. clear_conv_onednn_weight_caches frees them once those calls
/// are done and oneDNN's reorders of them are gone. Each take begins a
/// clear, which conv_cached_unpack_end_clear ends: until every clear begun
/// has ended, no rebuilt filter is kept.
std::vector<std::shared_ptr<const void>> conv_cached_unpack_take();

/// Ends one clear that conv_cached_unpack_take began: called once per take,
/// as a clear that never ends keeps the cache from keeping any copy.
void conv_cached_unpack_end_clear();

/// The raw filters conv_cached_unpack finds, which only tests read.
size_t conv_cached_unpacks();

/// Drops every cached packed filter, and has every thread release the
/// buffers it keeps between calls at its next call (conv_native_clear_count).
/// A filter's buffer rewritten in place keeps its image, which serves its
/// calls as before.
void conv_native_cache_clear();

/// The number of conv_native_cache_clear calls so far: a buffer kept by a
/// thread between calls is released when this has changed since its use.
uint64_t conv_native_clear_count();

/// The buffers a thread keeps between calls, as a fresh one costs a page
/// fault per page touched.
enum class conv_kept_t : int {
    staged_input = 0, ///< the looper's staged input
    quantized_input = 1, ///< the native call's u8 copy of an f32 input
    wrapper_quantized_input = 2, ///< conv_direct's, for the other backends
};

/// Past these bytes a kept buffer is freed by the thread's next request
/// within them.
inline constexpr size_t kConvKeptBytes = size_t {256} << 20;

/// The calling thread's kept buffer which, of at least bytes bytes, 64-byte
/// aligned: grown to the request; freed by the thread's first request after
/// a conv_native_cache_clear, by its next request within kConvKeptBytes when
/// it grew past them, and at the thread's exit. nullptr when it cannot be
/// allocated.
void *conv_kept_buffer(conv_kept_t which, size_t bytes);

/// The bytes of the calling thread's kept buffer which; 0 when it has none.
size_t conv_kept_bytes(conv_kept_t which);

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_PACK_HPP
