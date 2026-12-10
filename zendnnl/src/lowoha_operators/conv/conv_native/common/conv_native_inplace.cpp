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

#include "lowoha_operators/conv/conv_native/common/conv_native_inplace.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#include "common/logging.hpp"
#include "common/zendnnl_compat.hpp"
#include <condition_variable>

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

namespace {

/// Records past which a rewrite writes nothing (its filter is packed out of
/// place instead).
constexpr size_t kMaxImages = 16384;
/// The words a record keeps of its image, spread over it from its first to
/// its last.
constexpr int kSamples = 128;
/// The bytes of a line of the digest.
constexpr int64_t kLine = 64;

struct record_t {
    uintptr_t hi = 0; ///< past the image's last byte
    bool ready = false; ///< written, its samples kept
    conv_pack_geom_t g;
    /// (offset in the image, its word), from its first word to its last.
    std::vector<std::pair<int64_t, uint64_t>> samples;
};

struct hold_t {
    uintptr_t lo, hi;
};

struct state_t {
    std::mutex m;
    std::condition_variable cv;
    /// By the image's first byte; no two overlap.
    std::map<uintptr_t, record_t> records;
    std::vector<hold_t> holds; ///< the raw reads in progress
};

// Never destroyed: a call from an exit handler, or a thread still running at
// exit, finds it.
state_t &registry() {
    static auto *s = new state_t;
    return *s;
}

/// The records, read without the lock: a call finds no image it needs one
/// for while there is none.
std::atomic<size_t> g_records {0};
std::atomic<uint64_t> g_rewrites {0};
std::atomic<bool> g_warned {false}, g_full_warned {false};
/// Set by the process's first rewrite before it records itself. Until then
/// a raw read takes no lock and registers no hold: it counts itself in
/// g_counted (both sequentially consistent), whose reads a rewrite waits
/// for before it writes.
std::atomic<bool> g_rewrites_begun {false};
std::atomic<int64_t> g_counted {0};

/// The header's first word, read before the rest (acquire): the magic a
/// rewrite writes last.
uint32_t load_magic(const void *p) {
    if (reinterpret_cast<uintptr_t>(p) % alignof(uint32_t) != 0) {
        uint32_t m;
        std::memcpy(&m, p, sizeof(m));
        return m;
    }
#if defined(_MSC_VER) && !defined(__clang__)
    const uint32_t m = *static_cast<const volatile uint32_t *>(p);
    _ReadWriteBarrier();
    return m;
#else
    return __atomic_load_n(static_cast<const uint32_t *>(p), __ATOMIC_ACQUIRE);
#endif
}

/// The byte at p, read as load_magic reads the magic (acquire): a rewrite
/// may write the magic over it.
uint8_t load_byte(const void *p) {
#if defined(_MSC_VER) && !defined(__clang__)
    const uint8_t b = *static_cast<const volatile uint8_t *>(p);
    _ReadWriteBarrier();
    return b;
#else
    return __atomic_load_n(static_cast<const uint8_t *>(p), __ATOMIC_ACQUIRE);
#endif
}

/// Writes the magic after the image's other bytes (release); p is 64-byte
/// aligned.
void store_magic(void *p, uint32_t magic) {
#if defined(_MSC_VER) && !defined(__clang__)
    _ReadWriteBarrier();
    *static_cast<volatile uint32_t *>(p) = magic;
#else
    __atomic_store_n(static_cast<uint32_t *>(p), magic, __ATOMIC_RELEASE);
#endif
}

/// The digest of an image of bytes bytes at p: its header's fields before
/// the digest (those that name the filter, its format and its origin), its
/// first line after the header and its last line, word by word; never 0.
uint64_t image_digest(const uint8_t *p, int64_t bytes) {
    uint64_t h = 1469598103934665603ull ^ static_cast<uint64_t>(bytes);
    const auto mix = [&h](uint64_t word) {
        h = (h ^ word) * 1099511628211ull;
        h ^= h >> 29;
    };
    // The header's other fields, so that a header changed to other dims of
    // the same packed size, or to another layout's origin, is found.
    for (size_t i = 0; i < offsetof(conv_pack_header_t, digest); i += 8) {
        uint64_t word;
        std::memcpy(&word, p + i, sizeof(word));
        mix(word);
    }
    const int64_t first = kConvPackHeaderBytes;
    const int64_t last = std::max(first, bytes - kLine);
    for (const int64_t at : {first, last}) {
        const int64_t end = std::min(bytes, at + kLine);
        for (int64_t i = at; i + 8 <= end; i += 8) {
            uint64_t word;
            std::memcpy(&word, p + i, sizeof(word));
            mix(word);
        }
    }
    return h | 1u;
}

/// Whether a rewrite wrote an image at filter whose record is kept: under
/// locked, or under the lock it takes.
bool recorded_at(state_t *locked, const void *filter) {
    if (g_records.load(std::memory_order_relaxed) == 0) return false;
    const auto ready = [&](const state_t &s) {
        auto it = s.records.find(reinterpret_cast<uintptr_t>(filter));
        return it != s.records.end() && it->second.ready;
    };
    if (locked != nullptr) return ready(*locked);
    state_t &s = registry();
    std::lock_guard<std::mutex> lock(s.m);
    return ready(s);
}

/// Whether raw layouts a and b put g's elements in the same order: the dims
/// over 1 in the order each runs them (OIHW and OHWI of a 1x1 filter, say).
bool same_order(conv_weight_layout_t a, conv_weight_layout_t b,
        const conv_pack_geom_t &g) {
    const auto dims_over_one = [&g](conv_weight_layout_t l) {
        const char *order = l == conv_weight_layout_t::oihw ? "oihw"
                : l == conv_weight_layout_t::ohwi           ? "ohwi"
                                                            : "hwio";
        std::string out;
        for (const char *d = order; *d != 0; ++d) {
            const int64_t size = *d == 'o' ? g.oc
                    : *d == 'i'            ? g.ic
                    : *d == 'h'            ? g.kh
                                           : g.kw;
            if (size > 1) out += *d;
        }
        return out;
    };
    return a == b || dims_over_one(a) == dims_over_one(b);
}

/// The packed filter of g in a buffer that holds g.total_bytes() bytes at
/// filter, for a call of layout, under locked or without a lock. A header
/// that names g is a packed filter's: one whose origin and digest are
/// neither a prepacked filter's (both 0) nor an image's, or an image packed
/// from a raw layout that orders the filter's elements otherwise than the
/// call's (which reads its raw bytes as other weights; any layout for a call
/// of the native one), is damaged.
/// Bytes that start with the magic but whose header names no packed filter
/// of g are damaged where a rewrite wrote an image (another filter's, or its
/// own header changed); elsewhere they are raw, as a raw filter may start
/// with the magic's bytes.
conv_image_t image_in_buffer(state_t *locked, const void *filter,
        const conv_pack_geom_t &g, conv_weight_layout_t layout,
        conv_packed_view_t &view) {
    if (load_magic(filter) != kConvPackMagic) return conv_image_t::raw;
    if (!conv_packed_view(filter, g.family, g.ic, g.oc, g.kh, g.kw, view))
        return recorded_at(locked, filter) ? conv_image_t::damaged
                                           : conv_image_t::raw;
    conv_pack_header_t h;
    std::memcpy(&h, filter, sizeof(h));
    if (h.origin == 0 && h.digest == 0) return conv_image_t::image;
    conv_weight_layout_t from;
    if (!conv_inplace_origin_of(h.origin, from)
            || (layout != conv_weight_layout_t::native
                    && !same_order(from, layout, g)))
        return conv_image_t::damaged;
    return image_digest(static_cast<const uint8_t *>(filter), g.total_bytes())
                    == h.digest
            ? conv_image_t::image
            : conv_image_t::damaged;
}

/// Whether the bytes bytes at filter start with the magic, or, fewer than
/// its 4, with as many of its bytes, read only within them.
bool magic_in(const void *filter, int64_t bytes) {
    if (bytes >= static_cast<int64_t>(sizeof(uint32_t)))
        return load_magic(filter) == kConvPackMagic;
    const uint32_t magic = kConvPackMagic;
    uint8_t m[sizeof(magic)];
    std::memcpy(m, &magic, sizeof(magic));
    for (int64_t i = 0; i < bytes; ++i)
        if (load_byte(static_cast<const uint8_t *>(filter) + i) != m[i])
            return false;
    return bytes > 0;
}

bool same_geom(const conv_pack_geom_t &a, const conv_pack_geom_t &b) {
    return a.family == b.family && a.format == b.format && a.ic == b.ic
            && a.oc == b.oc && a.kh == b.kh && a.kw == b.kw;
}

/// What the bytes of [lo, hi), in a call's buffer, tell of the image record
/// r starts at at: live when its kept words there all hold, one of them not
/// 0; stale when one does not (the buffer was written over or reused);
/// unknown when none lies there, or only words of 0, which a raw filter's
/// bytes may hold as well. Reads only those bytes.
enum class seen_t { live, stale, unknown };

seen_t seen(uintptr_t at, const record_t &r, uintptr_t lo, uintptr_t hi) {
    if (!r.ready) return seen_t::live;
    bool held = false;
    for (const auto &[off, word] : r.samples) {
        const uintptr_t a = at + static_cast<uintptr_t>(off);
        if (a < lo || a + sizeof(uint64_t) > hi) continue;
        uint64_t w;
        std::memcpy(&w, reinterpret_cast<const void *>(a), sizeof(w));
        if (w != word) return seen_t::stale;
        held = held || w != 0;
    }
    return held ? seen_t::live : seen_t::unknown;
}

void erase(state_t &s, std::map<uintptr_t, record_t>::iterator &it) {
    it = s.records.erase(it);
    g_records.fetch_sub(1, std::memory_order_relaxed);
}

/// Whether a rewrite in progress overlaps [lo, hi). Records never overlap,
/// so of those below lo only the last one can reach it.
bool busy(const state_t &s, uintptr_t lo, uintptr_t hi) {
    auto it = s.records.upper_bound(lo);
    if (it != s.records.begin()) --it;
    for (; it != s.records.end() && it->first < hi; ++it)
        if (it->second.hi > lo && !it->second.ready) return true;
    return false;
}

/// Whether a raw read in progress holds bytes of [lo, hi).
bool held(const state_t &s, uintptr_t lo, uintptr_t hi) {
    for (const hold_t &h : s.holds)
        if (h.lo < hi && lo < h.hi) return true;
    return false;
}

/// Why a call cannot read [lo, raw_hi), the raw filter at the start of its
/// buffer [lo, hi), as one: its bytes lie in another image, which starts
/// before lo or inside the buffer, whose words there still hold. The caller
/// has found no image at lo: no magic, so that a record at lo reads as
/// stale, or no record at lo. Forgets the other records over the buffer,
/// whose bytes are the call's: written over, or not seen in the raw filter.
/// No rewrite over the buffer is in progress.
const char *overlap_refusal(
        state_t &s, uintptr_t lo, uintptr_t raw_hi, uintptr_t hi) {
    auto it = s.records.upper_bound(lo);
    if (it != s.records.begin()) --it;
    while (it != s.records.end() && it->first < hi) {
        const uintptr_t at = it->first;
        if (it->second.hi <= lo) {
            ++it;
            continue;
        }
        if (seen(at, it->second, lo, raw_hi) != seen_t::live) {
            erase(s, it);
            continue;
        }
        return at < lo ? "the filter starts inside a filter packed in place"
                       : "the filter runs into a filter packed in place";
    }
    return nullptr;
}

/// Bytes [filter, filter + raw) of a call's buffer smaller than g's image,
/// which start with the magic where no rewrite wrote an image: a header of
/// g in them (its fields that name g: magic, version, family, kw fold and
/// dims) is a packed filter's (conv_native_prepack's, or an image copied
/// there), which the call cannot read past them (damaged); raw weights are
/// not taken to form one. Other bytes, and a raw filter of under the
/// header's 64 bytes, are a raw filter that starts with the magic's bytes.
/// Reads only those bytes.
conv_image_t unrecorded_image(
        const void *filter, int64_t raw, const conv_pack_geom_t &g) {
    const conv_pack_header_t h = conv_pack_header(g);
    return raw >= kConvPackHeaderBytes
                    && std::memcmp(
                               filter, &h, offsetof(conv_pack_header_t, format))
                            == 0
            ? conv_image_t::damaged
            : conv_image_t::raw;
}

/// The image of g at filter for a call whose buffer is smaller than the
/// image, its raw bytes [filter, filter + raw) starting with the magic: one
/// an earlier call, whose buffer held it, wrote. The call reads past its
/// raw bytes only when the record's kept words in them all hold, the
/// header's first among them (a raw filter written there since, or memory
/// reused, shows others); then as a buffer that holds the image. A record
/// of other dims, or whose words do not hold, makes the bytes damaged; a
/// rewrite in progress leaves them raw, for the call's hold to wait for;
/// without a record they are unrecorded_image's. Under the lock.
conv_image_t recorded_image(state_t &s, const void *filter, int64_t raw,
        const conv_pack_geom_t &g, conv_weight_layout_t layout,
        conv_packed_view_t &view) {
    const uintptr_t lo = reinterpret_cast<uintptr_t>(filter);
    const auto it = s.records.find(lo);
    if (it == s.records.end()) return unrecorded_image(filter, raw, g);
    if (!it->second.ready) return conv_image_t::raw;
    if (!same_geom(it->second.g, g)
            || seen(lo, it->second, lo, lo + static_cast<uintptr_t>(raw))
                    != seen_t::live)
        return conv_image_t::damaged;
    return image_in_buffer(&s, filter, g, layout, view);
}

/// The image of g at filter for a call of layout whose buffer is smaller
/// than the image (image_at). Out of line, off the path of a buffer that
/// holds one.
ZENDNNL_NOINLINE conv_image_t image_in_smaller_buffer(state_t *locked,
        const void *filter, const conv_pack_geom_t &g,
        conv_weight_layout_t layout, conv_packed_view_t &view) {
    const int64_t raw = conv_filter_bytes(g);
    if (!magic_in(filter, raw)) return conv_image_t::raw;
    if (g_records.load(std::memory_order_relaxed) == 0)
        return unrecorded_image(filter, raw, g);
    if (locked != nullptr)
        return recorded_image(*locked, filter, raw, g, layout, view);
    state_t &s = registry();
    std::lock_guard<std::mutex> lock(s.m);
    return recorded_image(s, filter, raw, g, layout, view);
}

/// The image of g at filter for a call of layout whose buffer holds bytes
/// bytes.
conv_image_t image_at(state_t *locked, const void *filter, size_t bytes,
        const conv_pack_geom_t &g, conv_weight_layout_t layout,
        conv_packed_view_t &view) {
    if (filter == nullptr) return conv_image_t::raw;
    if (bytes >= static_cast<size_t>(g.total_bytes()))
        return image_in_buffer(locked, filter, g, layout, view);
    return image_in_smaller_buffer(locked, filter, g, layout, view);
}

/// Ends a raw read counted in g_counted, waking a rewrite that waits for it.
void end_counted_read() {
    if (g_counted.fetch_sub(1) == 1 && g_rewrites_begun.load()) {
        state_t &s = registry();
        std::lock_guard<std::mutex> lock(s.m);
        s.cv.notify_all();
    }
}

/// Counts a raw read when no rewrite has begun in the process: a rewrite
/// that begins meanwhile waits for it. False once one has: the read is
/// held instead.
bool try_count_read() {
    if (g_rewrites_begun.load()) return false;
    g_counted.fetch_add(1);
    if (!g_rewrites_begun.load()) return true;
    end_counted_read();
    return false;
}

/// Ends the hold of the raw bytes [lo, hi), waking the rewrites waiting.
void release_hold(uintptr_t lo, uintptr_t hi) {
    state_t &s = registry();
    std::lock_guard<std::mutex> lock(s.m);
    for (auto it = s.holds.begin(); it != s.holds.end(); ++it) {
        if (it->lo == lo && it->hi == hi) {
            s.holds.erase(it);
            break;
        }
    }
    s.cv.notify_all();
}

/// A rewrite's record from when it is made until it is ready, and its
/// scratch buffer: on any other way out, the record is forgotten (the calls
/// waiting for it go on) and the buffer freed. lock is the rewrite's, on
/// s.m.
struct pending_rewrite_t {
    state_t &s;
    std::unique_lock<std::mutex> &lock;
    uintptr_t lo;
    uint8_t *scratch = nullptr;
    bool ready = false;

    ~pending_rewrite_t() {
        if (scratch != nullptr) zendnnl_aligned_free(scratch);
        if (ready) return;
        if (!lock.owns_lock()) lock.lock();
        auto it = s.records.find(lo);
        if (it != s.records.end()) erase(s, it);
        s.cv.notify_all();
    }
};

} // namespace

conv_image_t conv_image_at(const void *filter, size_t bytes,
        const conv_pack_geom_t &g, conv_weight_layout_t layout,
        conv_packed_view_t &view) {
    return image_at(nullptr, filter, bytes, g, layout, view);
}

conv_rewrite_t conv_rewrite_in_place(void *filter, conv_weight_layout_t layout,
        const conv_pack_geom_t &g, int threads, conv_packed_view_t &view) {
    // A raw filter of under 64 bytes would hold no more than part of its
    // image's header, by which a call that states a smaller buffer knows
    // the image, or a copy of it.
    if (filter == nullptr || reinterpret_cast<uintptr_t>(filter) % 64 != 0
            || conv_filter_bytes(g) < kConvPackHeaderBytes)
        return conv_rewrite_t::none;
    const int64_t bytes = g.total_bytes();
    const uintptr_t lo = reinterpret_cast<uintptr_t>(filter);
    const uintptr_t hi = lo + static_cast<uintptr_t>(bytes);
    const uintptr_t raw_hi = lo + static_cast<uintptr_t>(conv_filter_bytes(g));
    state_t &s = registry();
    std::unique_lock<std::mutex> lock(s.m);
    s.cv.wait(lock, [&] { return !busy(s, lo, hi); });
    // A rewrite that finished while this call waited left the image.
    switch (image_in_buffer(&s, filter, g, layout, view)) {
        case conv_image_t::image: return conv_rewrite_t::found;
        case conv_image_t::damaged:
            log_error(
                    "conv native: the filter's buffer holds a packed filter "
                    "that is not the call's (another filter's, one "
                    "overwritten in part, or one packed from another raw "
                    "layout)");
            return conv_rewrite_t::refused;
        case conv_image_t::raw: break;
    }
    // A raw filter that starts with the magic's bytes stays as it is: a
    // call that read the buffer while its image was written would take
    // them for the published image's.
    if (load_magic(filter) == kConvPackMagic) return conv_rewrite_t::none;
    if (const char *why = overlap_refusal(s, lo, raw_hi, hi)) {
        log_error("conv native: ", why);
        return conv_rewrite_t::refused;
    }
    if (s.records.size() >= kMaxImages) {
        if (!g_full_warned.exchange(true))
            apilog_warning("conv native: ", kMaxImages,
                    " filters packed in place are recorded: the further "
                    "ones are packed out of place. A record goes once a "
                    "call reads over its buffer's bytes after they change.");
        return conv_rewrite_t::none;
    }
    // Raw reads take the lock from the first rewrite that writes on, which
    // waits below for those counted before it.
    g_rewrites_begun.store(true);
    record_t &r = s.records[lo];
    r = record_t {};
    r.hi = hi;
    r.g = g;
    g_records.fetch_add(1, std::memory_order_relaxed);
    pending_rewrite_t pending {s, lock, lo};
    // Recorded, the rewrite holds off the raw reads of its bytes that start
    // from now on, and waits for those that started before.
    s.cv.wait(lock, [&] { return !held(s, lo, hi) && g_counted.load() == 0; });
    lock.unlock();
    // The caches' copies of the buffer's bytes go before the image is
    // visible, those of a filter it overlaps too: a raw filter rebuilt from
    // an image the buffer held before has the same key when the two images'
    // digested lines agree.
    conv_cached_pack_forget(filter, bytes);
    conv_cached_unpack_retire(filter);

    // The image, packed from the raw bytes into a scratch buffer: the pack
    // reads them while the image would overwrite them.
    pending.scratch = static_cast<uint8_t *>(zendnnl_aligned_alloc(
            64, static_cast<size_t>((bytes + 63) / 64 * 64)));
    if (pending.scratch == nullptr) return conv_rewrite_t::none;
    uint8_t *scratch = pending.scratch;
    conv_pack_filter(filter, layout, g, scratch, threads);
    conv_pack_header_t h;
    std::memcpy(&h, scratch, sizeof(h));
    h.origin = conv_inplace_origin(layout);
    std::memcpy(scratch, &h, sizeof(h));
    h.digest = image_digest(scratch, bytes);
    std::memcpy(scratch, &h, sizeof(h));
    std::vector<std::pair<int64_t, uint64_t>> samples;
    samples.reserve(kSamples);
    const int64_t words = bytes / 8;
    for (int i = 0; i < kSamples; ++i) {
        const int64_t off
                = words > 1 ? (words - 1) * i / (kSamples - 1) * 8 : 0;
        if (!samples.empty() && samples.back().first == off) continue;
        uint64_t word;
        std::memcpy(&word, scratch + off, sizeof(word));
        samples.emplace_back(off, word);
    }
    // The blocks, then the header but its magic, then the magic: a call that
    // reads the magic reads a whole image.
    auto *dst = static_cast<uint8_t *>(filter);
    std::memcpy(dst + kConvPackHeaderBytes, scratch + kConvPackHeaderBytes,
            static_cast<size_t>(bytes - kConvPackHeaderBytes));
    std::memcpy(dst + sizeof(uint32_t), scratch + sizeof(uint32_t),
            kConvPackHeaderBytes - sizeof(uint32_t));
    store_magic(dst, h.magic);

    lock.lock();
    auto it = s.records.find(lo);
    if (it != s.records.end()) {
        it->second.samples = std::move(samples);
        it->second.ready = true;
    }
    pending.ready = true;
    s.cv.notify_all();
    lock.unlock();

    g_rewrites.fetch_add(1, std::memory_order_relaxed);
    if (!g_warned.exchange(true))
        apilog_warning(
                "conv native: a constant filter's buffer was rewritten in "
                "place to its packed layout (ZENDNNL_CONV_WEIGHT_CACHE 2, "
                "wei_buffer_capacity_bytes holding the layout). Only the "
                "native convolution reads it from now on (the other "
                "algorithms read a raw copy rebuilt from it); a framework "
                "that reads, saves, updates or shares the buffer passes a "
                "weight_cache_type of 1.");
    view.g = g;
    view.base = dst + kConvPackHeaderBytes;
    return conv_rewrite_t::written;
}

conv_raw_hold_t::conv_raw_hold_t(const void *filter, int64_t bytes,
        size_t buffer_bytes, const conv_pack_geom_t *g,
        conv_weight_layout_t layout) {
    lo_ = reinterpret_cast<uintptr_t>(filter);
    hi_ = lo_ + static_cast<uintptr_t>(std::max<int64_t>(bytes, 0));
    const uintptr_t end = std::max(hi_, lo_ + buffer_bytes);
    // Before any rewrite there is no record, and a rewrite that begins
    // meanwhile waits for this read, counted.
    if (try_count_read()) {
        counted_ = true;
        if (g != nullptr) {
            state_ = image_at(nullptr, filter, buffer_bytes, *g, layout, view_);
            if (state_ != conv_image_t::raw) {
                counted_ = false;
                end_counted_read();
            }
        }
        return;
    }
    state_t &s = registry();
    std::unique_lock<std::mutex> lock(s.m);
    s.cv.wait(lock, [&] { return !busy(s, lo_, end); });
    if (g != nullptr) {
        state_ = image_at(&s, filter, buffer_bytes, *g, layout, view_);
        if (state_ != conv_image_t::raw) return;
    } else if (magic_in(filter, bytes) && recorded_at(&s, filter)) {
        state_ = conv_image_t::damaged;
        return;
    }
    // A read claims only its raw bytes: the records past them are for the
    // rewrite that would write there to check.
    refusal_ = overlap_refusal(s, lo_, hi_, hi_);
    if (refusal_ != nullptr) return;
    s.holds.push_back({lo_, hi_});
    held_ = true;
}

conv_raw_hold_t::~conv_raw_hold_t() {
    if (counted_) end_counted_read();
    if (held_) release_hold(lo_, hi_);
}

conv_raw_read_t::conv_raw_read_t(const void *filter, int64_t bytes) {
    lo_ = reinterpret_cast<uintptr_t>(filter);
    hi_ = lo_ + static_cast<uintptr_t>(std::max<int64_t>(bytes, 0));
    if (try_count_read()) {
        counted_ = true;
        return;
    }
    state_t &s = registry();
    std::unique_lock<std::mutex> lock(s.m);
    s.cv.wait(lock, [&] { return !busy(s, lo_, hi_); });
    s.holds.push_back({lo_, hi_});
    held_ = true;
}

conv_raw_read_t::~conv_raw_read_t() {
    if (counted_) end_counted_read();
    if (held_) release_hold(lo_, hi_);
}

uint64_t conv_inplace_rewrites() {
    return g_rewrites.load(std::memory_order_relaxed);
}

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl
