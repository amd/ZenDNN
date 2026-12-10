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

#include "lowoha_operators/conv/conv_native/common/conv_native_pack.hpp"
#include "lowoha_operators/conv/conv_native/common/conv_native_families.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <omp.h>
#include <tuple>
#include <utility>
#include <vector>
#include "common/logging.hpp"
#include "common/zendnnl_compat.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"
#include <unordered_map>

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

namespace {

namespace mn = matmul::native;

constexpr int64_t kMaxCachedFilters = 1024;
constexpr int64_t kMaxCachedBytes = int64_t {2} << 30;

/// The formats' words are the native BRGEMM's words of the format each
/// names: its type, element bits, K values and bytes of a word in one plane,
/// column sums exactly where the format's blocks hold them, the layout's
/// 32 columns a block; and an encode the packer writes (copy).
constexpr bool formats_follow_their_words() {
    if (kConvBlockN != mn::kNativeLayoutPackNr) return false;
    for (const conv_format_desc_t &f : kConvFormats) {
        const mn::native_format_desc_t &w = mn::native_format(f.words);
        const mn::native_geometry_t &g = w.geometry;
        if (w.wei_dt != f.wei_dt || g.elem_bits != 8 * f.elem_bytes
                || g.k_per_word != f.k_per_word
                || g.word_bytes * kConvBlockN != kConvGroupBytes
                || g.planes != 1 || g.encode != mn::native_encode_t::copy
                || g.col_sums
                        != (conv_block(f.id).side(conv_side_kind_t::col_sums)
                                != nullptr))
            return false;
    }
    return true;
}
static_assert(formats_follow_their_words(),
        "a format's words are not those of the native BRGEMM format it names");

/// The stored element of format F, its filter's, which the copy encode
/// writes as it is (mn::native_encode<copy>).
template <conv_format_t F>
struct format_elem;
template <>
struct format_elem<conv_format_t::bf16> {
    using type = uint16_t;
};
template <>
struct format_elem<conv_format_t::s8> {
    using type = int8_t;
};

bool mul_fits(int64_t a, int64_t b, int64_t &out) {
    if (a < 0 || b < 0) return false;
    if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) return false;
    out = a * b;
    return true;
}

/// The element index of (kh, kw, ic, oc) in a filter of layout.
inline int64_t filter_index(conv_weight_layout_t layout,
        const conv_pack_geom_t &g, int64_t kh, int64_t kw, int64_t ic,
        int64_t oc) {
    switch (layout) {
        case conv_weight_layout_t::oihw:
            return ((oc * g.ic + ic) * g.kh + kh) * g.kw + kw;
        case conv_weight_layout_t::ohwi:
            return ((oc * g.kh + kh) * g.kw + kw) * g.ic + ic;
        default: return ((kh * g.kw + kw) * g.ic + ic) * g.oc + oc;
    }
}

/// Segment t's filter position and input channel of K index k.
inline void tap_position(const conv_pack_geom_t &g, int64_t t, int64_t k,
        int64_t &kh, int64_t &kw, int64_t &ic) {
    if (g.fold_kw) {
        kh = t;
        kw = k / g.ic_pad;
        ic = k % g.ic_pad;
    } else {
        kh = t / g.kw;
        kw = t % g.kw;
        ic = k;
    }
}

/// Writes g's blocks of format F at base from filter, in layout: each
/// segment's K groups of words as the copy encode stores the elements, then
/// the sides of the format's blocks, its columns' sums at a segment's tail
/// and their totals at the block's.
template <conv_format_t F>
void pack_blocks(const void *filter, conv_weight_layout_t layout,
        const conv_pack_geom_t &g, uint8_t *base, int threads) {
    using T = typename format_elem<F>::type;
    static_assert(sizeof(T) == static_cast<size_t>(conv_format(F).elem_bytes),
            "a format's stored element is of its elements' bytes");
    constexpr bool kSums
            = conv_block(F).side(conv_side_kind_t::col_sums) != nullptr;
    const T *w = static_cast<const T *>(filter);
    const int v = g.vnni;
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t b = 0; b < g.blocks; ++b) {
        uint8_t *block = base + b * g.block_bytes;
        int32_t total[kConvBlockN] = {};
        for (int64_t t = 0; t < g.taps; ++t) {
            T *seg = reinterpret_cast<T *>(block + t * g.tap_bytes);
            int32_t sums[kConvBlockN] = {};
            for (int64_t q = 0; q < g.k_groups; ++q) {
                for (int64_t n = 0; n < kConvBlockN; ++n) {
                    const int64_t oc = b * kConvBlockN + n;
                    for (int j = 0; j < v; ++j) {
                        int64_t kh, kw, ic;
                        tap_position(g, t, q * v + j, kh, kw, ic);
                        T val {};
                        if (oc < g.oc && ic < g.ic && kw < g.kw)
                            val = w[filter_index(layout, g, kh, kw, ic, oc)];
                        seg[(q * kConvBlockN + n) * v + j] = val;
                        if constexpr (kSums) sums[n] += val;
                    }
                }
            }
            if constexpr (kSums) {
                std::memcpy(block + t * g.tap_bytes + g.sums_offset(), sums,
                        sizeof(sums));
                for (int64_t n = 0; n < kConvBlockN; ++n)
                    total[n] += sums[n];
            }
        }
        if constexpr (kSums)
            if (g.taps > 1)
                std::memcpy(block + g.taps * g.tap_bytes, total, sizeof(total));
    }
}

using pack_writer_t = void (*)(const void *, conv_weight_layout_t,
        const conv_pack_geom_t &, uint8_t *, int);

template <size_t... I>
constexpr std::array<pack_writer_t, sizeof...(I)> pack_writers(
        std::index_sequence<I...>) {
    return {&pack_blocks<static_cast<conv_format_t>(I)>...};
}

/// The writer of each format, indexed by conv_format_t.
constexpr std::array<pack_writer_t, std::size(kConvFormats)> kPackWriters
        = pack_writers(std::make_index_sequence<std::size(kConvFormats)>());

/// Reads g's blocks of format F at base back into filter, in layout: the
/// elements pack_blocks wrote, each from its place in its segment.
template <conv_format_t F>
void unpack_blocks(const uint8_t *base, conv_weight_layout_t layout,
        const conv_pack_geom_t &g, void *filter, int threads) {
    using T = typename format_elem<F>::type;
    T *w = static_cast<T *>(filter);
    const int v = g.vnni;
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t b = 0; b < g.blocks; ++b) {
        const uint8_t *block = base + b * g.block_bytes;
        for (int64_t t = 0; t < g.taps; ++t) {
            const T *seg = reinterpret_cast<const T *>(block + t * g.tap_bytes);
            for (int64_t q = 0; q < g.k_groups; ++q) {
                for (int64_t n = 0; n < kConvBlockN; ++n) {
                    const int64_t oc = b * kConvBlockN + n;
                    if (oc >= g.oc) break;
                    for (int j = 0; j < v; ++j) {
                        int64_t kh, kw, ic;
                        tap_position(g, t, q * v + j, kh, kw, ic);
                        if (ic < g.ic && kw < g.kw)
                            w[filter_index(layout, g, kh, kw, ic, oc)]
                                    = seg[(q * kConvBlockN + n) * v + j];
                    }
                }
            }
        }
    }
}

using unpack_reader_t = void (*)(const uint8_t *, conv_weight_layout_t,
        const conv_pack_geom_t &, void *, int);

template <size_t... I>
constexpr std::array<unpack_reader_t, sizeof...(I)> unpack_readers(
        std::index_sequence<I...>) {
    return {&unpack_blocks<static_cast<conv_format_t>(I)>...};
}

/// The reader of each format, indexed by conv_format_t.
constexpr std::array<unpack_reader_t, std::size(kConvFormats)> kUnpackReaders
        = unpack_readers(std::make_index_sequence<std::size(kConvFormats)>());

int64_t filter_bytes(const conv_pack_geom_t &g) {
    return g.ic * g.oc * g.kh * g.kw * conv_format(g.format).elem_bytes;
}

/// A hash of sampled 8-byte words of the filter's bytes.
uint64_t fingerprint(const void *filter, int64_t bytes) {
    const uint8_t *p = static_cast<const uint8_t *>(filter);
    uint64_t h = 1469598103934665603ull ^ static_cast<uint64_t>(bytes);
    constexpr int kSamples = 8;
    for (int s = 0; s < kSamples; ++s) {
        const int64_t off = bytes <= 8 ? 0 : (bytes - 8) * s / (kSamples - 1);
        uint64_t word = 0;
        std::memcpy(&word, p + off,
                static_cast<size_t>(std::min<int64_t>(8, bytes)));
        h = (h ^ word) * 1099511628211ull;
        h ^= h >> 29;
    }
    return h;
}

struct cache_key_t {
    const void *filter;
    uint8_t layout;
    uint8_t family;
    int64_t ic, oc, kh, kw;
    bool operator==(const cache_key_t &o) const {
        return filter == o.filter && layout == o.layout && family == o.family
                && ic == o.ic && oc == o.oc && kh == o.kh && kw == o.kw;
    }
};

struct cache_key_hash_t {
    size_t operator()(const cache_key_t &k) const {
        size_t h = std::hash<const void *>()(k.filter);
        for (int64_t v :
                {int64_t(k.layout), int64_t(k.family), k.ic, k.oc, k.kh, k.kw})
            h = h * 1000003u ^ std::hash<int64_t>()(v);
        return h;
    }
};

struct cache_entry_t {
    uint64_t print = 0;
    std::shared_ptr<const conv_packed_buffer_t> packed;
};

struct cache_state_t {
    std::mutex m;
    std::unordered_map<cache_key_t, cache_entry_t, cache_key_hash_t> entries;
    int64_t bytes = 0; ///< the entries' packed bytes
    uint64_t generation = 0; ///< the clears so far
};

// Never destroyed: a convolution run from an exit handler, or by a thread
// still running at exit, finds the cache.
cache_state_t &cache_state() {
    static auto *s = new cache_state_t;
    return *s;
}

std::atomic<uint64_t> &clear_count() {
    static std::atomic<uint64_t> n {0};
    return n;
}

constexpr int kKeptBuffers = 3;

/// The calling thread's kept buffers, and the clear count they were taken
/// at. Trivially destructible: a call from an exit hook may reach it after
/// the thread's other thread-local objects are destroyed.
struct thread_kept_t {
    void *p[kKeptBuffers] = {};
    size_t n[kKeptBuffers] = {};
    uint64_t clears = 0;
};

thread_local thread_kept_t t_kept;

void free_thread_kept() {
    for (int i = 0; i < kKeptBuffers; ++i) {
        zendnnl_aligned_free(t_kept.p[i]);
        t_kept.p[i] = nullptr;
        t_kept.n[i] = 0;
    }
}

/// Frees the thread's kept buffers at its exit.
struct kept_owner_t {
    ~kept_owner_t() { free_thread_kept(); }
};

} // namespace

bool conv_pack_geom(conv_family_t family, int64_t ic, int64_t oc, int64_t kh,
        int64_t kw, conv_pack_geom_t &g) {
    // Dims below 2^31: the product of two, and a dim rounded up to a block,
    // fit int64 before the size checks below.
    constexpr int64_t kMaxDim = std::numeric_limits<int32_t>::max();
    if (ic < 1 || oc < 1 || kh < 1 || kw < 1 || ic > kMaxDim || oc > kMaxDim
            || kh > kMaxDim || kw > kMaxDim)
        return false;
    g = conv_pack_geom_t {};
    g.family = family;
    g.format = conv_family(family).format;
    g.ic = ic;
    g.oc = oc;
    g.kh = kh;
    g.kw = kw;
    g.vnni = conv_format(g.format).k_per_word;
    g.ic_pad = (ic + g.vnni - 1) / g.vnni * g.vnni;
    // A filter of few input channels reads each filter row as one run of
    // kw * ic_pad input values (the stem: 3 channels, 7 wide), K a few groups
    // instead of one group per position.
    g.fold_kw = kw > 1 && g.ic_pad < 16 && g.ic_pad * kw <= 64;
    g.taps = g.fold_kw ? kh : kh * kw;
    g.k_tap = g.fold_kw ? kw * g.ic_pad : g.ic_pad;
    g.k_groups = g.k_tap / g.vnni;
    // A segment: its K groups of words, then its tail's sides; a block: its
    // segments, then, past one segment, its tail's sides.
    const conv_block_desc_t &b = conv_block(g.format);
    const int64_t seg_side = b.side_bytes(conv_side_place_t::seg_tail) * b.cols;
    const int64_t block_side
            = b.side_bytes(conv_side_place_t::block_tail) * b.cols;
    constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
    int64_t seg = 0, block = 0;
    if (!mul_fits(g.k_groups, kConvGroupBytes, seg) || seg > kMax - seg_side)
        return false;
    g.tap_bytes = seg + seg_side;
    if (!mul_fits(g.taps, g.tap_bytes, block) || block > kMax - block_side)
        return false;
    g.block_bytes = block + (g.taps > 1 ? block_side : 0);
    g.blocks = (oc + kConvBlockN - 1) / kConvBlockN;
    int64_t all = 0;
    return mul_fits(g.blocks, g.block_bytes, all)
            && all
            <= std::numeric_limits<int64_t>::max() - kConvPackHeaderBytes;
}

conv_pack_header_t conv_pack_header(const conv_pack_geom_t &g) {
    conv_pack_header_t h {};
    h.magic = kConvPackMagic;
    h.version = kConvPackVersion;
    h.family = static_cast<uint32_t>(g.family);
    h.fold_kw = g.fold_kw ? 1u : 0u;
    h.ic = g.ic;
    h.oc = g.oc;
    h.kh = g.kh;
    h.kw = g.kw;
    h.format = 1 + static_cast<uint32_t>(g.format);
    return h;
}

void conv_pack_filter(const void *filter, conv_weight_layout_t layout,
        const conv_pack_geom_t &g, void *dst, int threads) {
    auto *out = static_cast<uint8_t *>(dst);
    const conv_pack_header_t h = conv_pack_header(g);
    std::memcpy(out, &h, sizeof(h));
    if (threads < 1) threads = 1;
    kPackWriters[static_cast<size_t>(g.format)](
            filter, layout, g, out + kConvPackHeaderBytes, threads);
}

int64_t conv_filter_bytes(const conv_pack_geom_t &g) {
    return filter_bytes(g);
}

void conv_unpack_filter(const conv_packed_view_t &view,
        conv_weight_layout_t layout, void *filter, int threads) {
    if (threads < 1) threads = 1;
    kUnpackReaders[static_cast<size_t>(view.g.format)](
            view.base, layout, view.g, filter, threads);
}

bool conv_packed_view(const void *packed, conv_family_t family, int64_t ic,
        int64_t oc, int64_t kh, int64_t kw, conv_packed_view_t &view) {
    if (packed == nullptr) return false;
    conv_pack_header_t h;
    std::memcpy(&h, packed, sizeof(h));
    if (h.magic != kConvPackMagic || h.version != kConvPackVersion
            || h.family != static_cast<uint32_t>(family) || h.ic != ic
            || h.oc != oc || h.kh != kh || h.kw != kw)
        return false;
    if (!conv_pack_geom(family, ic, oc, kh, kw, view.g)) return false;
    if (view.g.fold_kw != (h.fold_kw != 0)
            || (h.format == 0 ? !conv_packed_before_the_field_as(
                                        family, view.g.format)
                              : h.format
                                    != 1
                                            + static_cast<uint32_t>(
                                                    view.g.format)))
        return false;
    view.base = static_cast<const uint8_t *>(packed) + kConvPackHeaderBytes;
    return true;
}

conv_packed_buffer_t::~conv_packed_buffer_t() {
    zendnnl_aligned_free(data);
}

std::shared_ptr<conv_packed_buffer_t> conv_alloc_packed(
        const conv_pack_geom_t &g) {
    auto buf = std::make_shared<conv_packed_buffer_t>();
    buf->g = g;
    const int64_t bytes = (g.total_bytes() + 63) / 64 * 64;
    buf->data = static_cast<uint8_t *>(
            zendnnl_aligned_alloc(64, static_cast<size_t>(bytes)));
    if (buf->data == nullptr) return nullptr;
    return buf;
}

std::shared_ptr<const conv_packed_buffer_t> conv_cached_pack(const void *filter,
        conv_weight_layout_t layout, const conv_pack_geom_t &g, int threads) {
    const cache_key_t key {filter, static_cast<uint8_t>(layout),
            static_cast<uint8_t>(g.family), g.ic, g.oc, g.kh, g.kw};
    const uint64_t print = fingerprint(filter, filter_bytes(g));
    cache_state_t &s = cache_state();
    uint64_t generation = 0;
    {
        std::lock_guard<std::mutex> lock(s.m);
        auto it = s.entries.find(key);
        if (it != s.entries.end() && it->second.print == print)
            return it->second.packed;
        generation = s.generation;
    }
    std::shared_ptr<conv_packed_buffer_t> buf = conv_alloc_packed(g);
    if (buf == nullptr) return nullptr;
    conv_pack_filter(filter, layout, g, buf->data, threads);
    std::lock_guard<std::mutex> lock(s.m);
    // A clear during the pack may follow a change of the filter: this pack
    // serves its call, but is not kept.
    if (s.generation != generation) return buf;
    auto it = s.entries.find(key);
    if (it != s.entries.end()) {
        s.bytes -= it->second.packed->g.total_bytes();
        s.entries.erase(it);
    }
    if (static_cast<int64_t>(s.entries.size()) >= kMaxCachedFilters
            || s.bytes + g.total_bytes() > kMaxCachedBytes) {
        s.entries.clear();
        s.bytes = 0;
    }
    s.entries.emplace(key, cache_entry_t {print, buf});
    s.bytes += g.total_bytes();
    return buf;
}

std::shared_ptr<const conv_packed_buffer_t> conv_cached_find(const void *filter,
        conv_weight_layout_t layout, const conv_pack_geom_t &g) {
    const cache_key_t key {filter, static_cast<uint8_t>(layout),
            static_cast<uint8_t>(g.family), g.ic, g.oc, g.kh, g.kw};
    cache_state_t &s = cache_state();
    cache_entry_t found;
    {
        std::lock_guard<std::mutex> lock(s.m);
        auto it = s.entries.find(key);
        if (it == s.entries.end()) return nullptr;
        found = it->second;
    }
    // The filter's words are sampled only for a key found, off the lock: a
    // call of these dims read them at the address before (a rewrite over
    // them drops the copy, and the caller's raw read holds one off), where
    // those of a call of other dims may run past the buffer.
    if (found.print != fingerprint(filter, filter_bytes(g))) return nullptr;
    return std::move(found.packed);
}

void conv_cached_pack_forget(const void *filter, int64_t bytes) {
    const auto lo = reinterpret_cast<uintptr_t>(filter);
    const uintptr_t hi
            = lo + static_cast<uintptr_t>(std::max<int64_t>(bytes, 0));
    cache_state_t &s = cache_state();
    std::lock_guard<std::mutex> lock(s.m);
    for (auto it = s.entries.begin(); it != s.entries.end();) {
        const auto at = reinterpret_cast<uintptr_t>(it->first.filter);
        const conv_pack_geom_t &g = it->second.packed->g;
        if (at < hi && lo < at + static_cast<uintptr_t>(filter_bytes(g))) {
            s.bytes -= g.total_bytes();
            it = s.entries.erase(it);
        } else {
            ++it;
        }
    }
}

namespace {

struct unpack_key_t {
    const void *image;
    uint8_t layout, family;
    int64_t ic, oc, kh, kw;
    uint64_t digest;
    bool operator<(const unpack_key_t &o) const {
        return std::tie(image, layout, family, ic, oc, kh, kw, digest)
                < std::tie(o.image, o.layout, o.family, o.ic, o.oc, o.kh, o.kw,
                        o.digest);
    }
};

struct unpack_state_t {
    std::mutex m;
    std::map<unpack_key_t, std::shared_ptr<const void>> entries;
    std::vector<std::shared_ptr<const void>> retired;
    int64_t bytes = 0; ///< the raw bytes of the entries and the retired
    uint64_t generation = 0; ///< the takes so far (the clears')
    int clears = 0; ///< the clears that took the copies and have not ended
};

std::atomic<bool> g_unpacks_full_warned {false};

// Never destroyed, as the packed filters' cache.
unpack_state_t &unpack_state() {
    static auto *s = new unpack_state_t;
    return *s;
}

} // namespace

std::shared_ptr<const void> conv_cached_unpack(const void *image,
        const conv_packed_view_t &view, conv_weight_layout_t layout,
        int threads) {
    conv_pack_header_t h;
    std::memcpy(&h, image, sizeof(h));
    const conv_pack_geom_t &g = view.g;
    const unpack_key_t key {image, static_cast<uint8_t>(layout),
            static_cast<uint8_t>(g.family), g.ic, g.oc, g.kh, g.kw, h.digest};
    unpack_state_t &s = unpack_state();
    const int64_t bytes = filter_bytes(g);
    // Copies stay until the clear, so past these a call rebuilds its own.
    const auto full = [&] {
        if (static_cast<int64_t>(s.entries.size() + s.retired.size())
                        < kMaxCachedFilters
                && s.bytes + bytes <= kMaxCachedBytes)
            return false;
        if (!g_unpacks_full_warned.exchange(true))
            apilog_warning("conv: ", kMaxCachedFilters,
                    " raw filters rebuilt out of filters packed in place (or "
                    "2 GiB) are kept for the other algorithms: the further "
                    "ones are rebuilt per call until "
                    "clear_conv_onednn_weight_caches().");
        return true;
    };
    uint64_t generation = 0;
    {
        std::lock_guard<std::mutex> lock(s.m);
        auto it = s.entries.find(key);
        if (it != s.entries.end()) return it->second;
        // A clear running keeps no copy: the call rebuilds its own, once.
        if (s.clears > 0 || full()) return nullptr;
        generation = s.generation;
    }
    void *p = zendnnl_aligned_alloc(
            64, static_cast<size_t>((bytes + 63) / 64 * 64));
    if (p == nullptr) return nullptr;
    std::shared_ptr<void> raw(p, [](void *q) { zendnnl_aligned_free(q); });
    conv_unpack_filter(view, layout, raw.get(), threads);
    std::lock_guard<std::mutex> lock(s.m);
    // A call that rebuilt the same filter meanwhile kept its copy first.
    auto it = s.entries.find(key);
    if (it != s.entries.end()) return it->second;
    // A clear that took the copies meanwhile, or runs now, is not to leave
    // this one, rebuilt before it returned, kept with oneDNN's reorder of it.
    if (s.generation != generation || s.clears > 0 || full()) return nullptr;
    s.bytes += bytes;
    return s.entries.emplace(key, std::move(raw)).first->second;
}

void conv_cached_unpack_retire(const void *image) {
    unpack_state_t &s = unpack_state();
    std::lock_guard<std::mutex> lock(s.m);
    for (auto it = s.entries.begin(); it != s.entries.end();) {
        if (it->first.image == image) {
            s.retired.push_back(std::move(it->second));
            it = s.entries.erase(it);
        } else {
            ++it;
        }
    }
}

std::vector<std::shared_ptr<const void>> conv_cached_unpack_take() {
    unpack_state_t &s = unpack_state();
    std::lock_guard<std::mutex> lock(s.m);
    // Room for every copy before any moves: one freed here would leave
    // oneDNN's reorder of it at an address the allocator gives again.
    std::vector<std::shared_ptr<const void>> taken;
    taken.reserve(s.retired.size() + s.entries.size());
    for (auto &copy : s.retired)
        taken.push_back(std::move(copy));
    s.retired.clear();
    for (auto &entry : s.entries)
        taken.push_back(std::move(entry.second));
    s.entries.clear();
    s.bytes = 0;
    ++s.generation;
    ++s.clears;
    return taken;
}

void conv_cached_unpack_end_clear() {
    unpack_state_t &s = unpack_state();
    std::lock_guard<std::mutex> lock(s.m);
    --s.clears;
}

size_t conv_cached_unpacks() {
    unpack_state_t &s = unpack_state();
    std::lock_guard<std::mutex> lock(s.m);
    return s.entries.size();
}

void conv_native_cache_clear() {
    {
        cache_state_t &s = cache_state();
        std::lock_guard<std::mutex> lock(s.m);
        s.entries.clear();
        s.bytes = 0;
        ++s.generation;
    }
    clear_count().fetch_add(1, std::memory_order_relaxed);
}

uint64_t conv_native_clear_count() {
    return clear_count().load(std::memory_order_relaxed);
}

void *conv_kept_buffer(conv_kept_t which, size_t bytes) {
    static thread_local kept_owner_t owner;
    (void)owner;
    thread_kept_t &t = t_kept;
    const uint64_t clears = conv_native_clear_count();
    if (t.clears != clears) {
        free_thread_kept();
        t.clears = clears;
    }
    const int i = static_cast<int>(which);
    const bool shrink = t.n[i] > kConvKeptBytes && bytes <= kConvKeptBytes;
    if (bytes > t.n[i] || shrink) {
        zendnnl_aligned_free(t.p[i]);
        const size_t n = (std::max<size_t>(bytes, 1) + 4095) / 4096 * 4096;
        t.p[i] = zendnnl_aligned_alloc(64, n);
        t.n[i] = t.p[i] != nullptr ? n : 0;
    }
    return t.p[i];
}

size_t conv_kept_bytes(conv_kept_t which) {
    return t_kept.n[static_cast<int>(which)];
}

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl
