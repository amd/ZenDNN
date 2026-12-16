/*******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *******************************************************************************/

#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/pack/store.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <utility>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>

#include "lowoha_operators/matmul/ggml_weight_unpack.hpp"
#include "lowoha_operators/matmul/group_matmul/custom_kernel/pack.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/ntile_flat_parallel_config.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/pack/call_sites.hpp"
#include "lowoha_operators/matmul/lowoha_common.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_pack.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_weight_cache.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace ntile_flat_parallel {
namespace detail {

namespace {

// The store's state is never destroyed, so a flush from an exit handler
// finds it whole.
std::shared_mutex &store_mutex() {
    static auto *mutex = new std::shared_mutex;
    return *mutex;
}

std::unordered_map<weight_key, weight_packs_t, weight_key_hash_t> &store() {
    static auto *packs = new std::unordered_map<weight_key, weight_packs_t,
            weight_key_hash_t>;
    return *packs;
}

/// The pools whose prepack extras grouped calls have packed, by
/// `extras_fingerprint`.
std::unordered_set<size_t> &warmed_extras() {
    static auto *warmed = new std::unordered_set<size_t>;
    return *warmed;
}

} // namespace

namespace {

/// A pack counted in `test_api::s_ntile_flat_parallel_live_packs` while
/// alive.
struct counted_pack_t : nr32::packed_expert {
    explicit counted_pack_t(nr32::packed_expert &&pack)
        : nr32::packed_expert(std::move(pack)) {
        test_api::s_ntile_flat_parallel_live_packs.fetch_add(
                1, std::memory_order_relaxed);
    }
    ~counted_pack_t() {
        test_api::s_ntile_flat_parallel_live_packs.fetch_sub(
                1, std::memory_order_relaxed);
    }
    counted_pack_t(const counted_pack_t &) = delete;
    counted_pack_t &operator=(const counted_pack_t &) = delete;
};

/// `pack`, as the store, a call site or a call holds it.
expert_pack hold(nr32::packed_expert &&pack) {
    return std::make_shared<const counted_pack_t>(std::move(pack));
}

} // namespace

namespace {

/// The bytes of a weight of `desc` in the caller's buffer, from its first
/// element to past its last: the last row ends at its last column, not at
/// `ldb`.
size_t weight_bytes(const nr32::weight_desc &desc) {
    return native::native_raw_weight_bytes(
            desc.fmt->wei, desc.K, desc.N, desc.ldb, desc.trans);
}

} // namespace

namespace {

/// The native weight cache's request for `weight`, a raw weight of `desc`,
/// whose layout is the packs'; with `library`, in a buffer of the library's
/// (a GGML pack's unpack).
native::native_raw_weight_t native_request(const nr32::weight_desc &desc,
        const void *weight, const bool library = false) {
    native::native_raw_weight_t w;
    w.wei_dt = desc.fmt->wei;
    w.weight = weight;
    w.K = desc.K;
    w.N = desc.N;
    w.ldb = desc.ldb;
    w.transB = desc.trans;
    w.pack_nr = native::kNativeLayoutPackNr;
    w.library_buffer = library;
    return w;
}

/// Bytes of the caller's buffer at a weight of `desc` of `capacity` bytes
/// (0: the raw weight's).
size_t buffer_bytes(const nr32::weight_desc &desc, const size_t capacity) {
    return std::max(weight_bytes(desc), capacity);
}

/// Whether the native weight cache writes the image of a raw weight of `desc`
/// into its buffer of `capacity` bytes at weight cache mode 2, as its rule
/// takes it (rewrite_if_fits): a format it rewrites in place, or any in a
/// buffer of the library's (`library`), a contiguous weight of whole
/// 32-column blocks, and an image the buffer holds.
bool rewrites_in_place(const nr32::weight_desc &desc, const size_t capacity,
        const bool library) {
    const data_type_t dt = desc.fmt->wei;
    const native::native_format_desc_t *nf = native::native_format_of(dt);
    if (nf == nullptr || !(nf->cache.in_place || library)
            || desc.N % native::kNativeLayoutPackNr != 0
            || desc.ldb != (desc.trans ? desc.K : desc.N)) {
        return false;
    }
    const size_t image = native::native_packed_bytes(
            dt, desc.K, desc.N, native::kNativeLayoutPackNr);
    return wei_inplace_fits(image, image, weight_bytes(desc), capacity);
}

/// What the buffer of a raw weight holds.
enum class buffer_t {
    /// The raw weight.
    raw,
    /// The native image of the weight's layout, written in place at weight
    /// cache mode 2, which its pack reads there.
    image,
    /// Bytes another path rewrote: an AOCL-DLP or oneDNN reorder, a
    /// custom-kernel pack, or a native image of another layout or that a
    /// clear forgot.
    foreign,
};

/// What the buffer of `weight`, a raw weight of `desc`, of `capacity` bytes,
/// holds.
buffer_t buffer_of(const nr32::weight_desc &desc, const void *weight,
        const size_t capacity) {
    if (weights_rewritten_in_place(weight)
            || custom_kernel::weight_packed_in_place(weight)) {
        return buffer_t::foreign;
    }
    native::native_image_check_t found;
    if (!native::native_weight_find_image(
                weight, buffer_bytes(desc, capacity), found)) {
        return buffer_t::raw;
    }
    // A rewrite of the buffer still runs (its record is reserved): the hold
    // waits for it, then the buffer holds its image or its raw weight.
    if (!found.ready && !found.tomb && !found.interior && !found.after
            && found.record == weight) {
        native::native_weight_raw_hold_t wait;
        if (wait.hold(weight, weight_bytes(desc), buffer_bytes(desc, capacity))
                        != native::native_raw_read_t::image
                || !native::native_weight_find_image(
                        weight, buffer_bytes(desc, capacity), found)) {
            return buffer_t::raw;
        }
    }
    const native::native_raw_weight_t want = native_request(desc, weight);
    const native::native_raw_weight_t &got = found.layout;
    const bool same = got.wei_dt == want.wei_dt && got.K == want.K
            && got.N == want.N && got.ldb == want.ldb
            && got.transB == want.transB && got.pack_nr == want.pack_nr
            && !got.aocl_blocked;
    return found.ready && !found.tomb && !found.interior && same
            ? buffer_t::image
            : buffer_t::foreign;
}

/// Writes the native image of `weight`, a raw weight of `desc`, into its
/// buffer of `capacity` bytes (the library's with `library`) through the
/// native weight cache at weight cache mode 2; true when the buffer holds
/// it.  The cache keeps the layout out of place instead in the few cases
/// where a record could not tell the image from the weight.
bool write_image(const nr32::weight_desc &desc, const void *weight,
        const size_t capacity, const bool library, const int num_threads) {
    native::native_layout_t layout;
    if (native::get_native_layout(native_request(desc, weight, library), 2,
                buffer_bytes(desc, capacity), num_threads, layout)
            != status_t::success) {
        return false;
    }
    native::native_free_layout(layout.owned);
    return layout.data == weight;
}

/// A GGML weight as its unpack holds it: the raw weight, its scales and the
/// bytes of the unpack's buffer.
struct unpacked_t {
    const void *weight = nullptr;
    const void *scales = nullptr;
    size_t capacity = 0;
};

/// `ggml`, a GGML weight of `desc`, as its unpack holds it, from the unpack
/// cache, which keeps its buffers until a clear that flushes N-tile flat
/// parallel first; false when the unpack fails.
bool unpack(const nr32::weight_desc &desc, const void *ggml, unpacked_t &out) {
    matmul_params p;
    p.dtypes.wei = desc.fmt->wei;
    p.packing.pack_format_b = 1;
    p.packing.is_superblock = desc.ggml_superblock;
    const void *weight = ggml;
    if (unpack_ggml_weights_and_cache(weight, desc.N, desc.K, desc.ldb, 't', p)
            != status_t::success) {
        return false;
    }
    out.weight = weight;
    out.scales = p.quant_params.wei_scale.buff;
    out.capacity = p.wei_buffer_capacity_bytes;
    return true;
}

/// Packs of `which` of `weights`, weights of `desc`, made on `num_threads`
/// threads into `made`: native images read in place with `desc.prepacked`.
/// Null on success, else why not.
const char *pack_some(const nr32::weight_desc &desc,
        const std::vector<const void *> &weights,
        const std::vector<size_t> &which, const int num_threads,
        std::vector<expert_pack> &made) {
    if (which.empty()) return nullptr;
    std::vector<const void *> pack_weights;
    for (const size_t i : which)
        pack_weights.push_back(weights[i]);
    nr32::packed_weights pw;
    const status_t packed = nr32::prepack(
            desc, pack_weights, {}, data_type_t::none, num_threads, pw);
    if (packed == status_t::memory_bad_size) return kOutOfMemory;
    if (packed != status_t::success) return "unsupported_weight";
    for (size_t j = 0; j < which.size(); ++j)
        made[which[j]] = hold(std::move(pw.experts[j]));
    return nullptr;
}

/// Packs of `which` of `weights`, raw weights of `desc` each in a buffer of
/// `capacity[i]` bytes, made into `made` on up to `num_threads` threads, one
/// weight each, each read under a hold of its own taken just before it is
/// packed and dropped right after: a rewrite in place waits for the reads of
/// the bytes it writes, so a thread that kept one hold while it waited for
/// another could wait on a rewrite that waits on it.  A weight whose buffer
/// holds its layout's image by the time it is held goes to `images` instead.
/// Null on success, else why not.
const char *pack_held(const nr32::weight_desc &desc,
        const std::vector<const void *> &weights,
        const std::vector<size_t> &capacity, const std::vector<size_t> &which,
        const int num_threads, std::vector<expert_pack> &made,
        std::vector<size_t> &images) {
    enum class outcome_t : uint8_t { packed, image, out_of_memory, refused };
    const int count = static_cast<int>(which.size());
    if (count == 0) return nullptr;
    std::vector<outcome_t> outcome(static_cast<size_t>(count));
    // No exception may leave the region: one that would fails the weight.
#pragma omp parallel for schedule(dynamic) \
        num_threads(std::max(std::min(num_threads, count), 1))
    for (int j = 0; j < count; ++j) {
        const size_t i = which[j];
        try {
            native::native_weight_raw_hold_t guard;
            switch (guard.hold(weights[i], weight_bytes(desc),
                    buffer_bytes(desc, capacity[i]))) {
                case native::native_raw_read_t::done: break;
                case native::native_raw_read_t::image:
                    outcome[j] = outcome_t::image;
                    continue;
                default: outcome[j] = outcome_t::out_of_memory; continue;
            }
            nr32::packed_weights pw;
            const status_t packed = nr32::prepack(
                    desc, {weights[i]}, {}, data_type_t::none, 1, pw);
            if (packed != status_t::success) {
                outcome[j] = packed == status_t::memory_bad_size
                        ? outcome_t::out_of_memory
                        : outcome_t::refused;
                continue;
            }
            made[i] = hold(std::move(pw.experts[0]));
            outcome[j] = outcome_t::packed;
        } catch (...) { outcome[j] = outcome_t::out_of_memory; }
    }
    for (int j = 0; j < count; ++j) {
        const size_t i = which[j];
        switch (outcome[j]) {
            case outcome_t::packed: break;
            case outcome_t::image:
                if (buffer_of(desc, weights[i], capacity[i]) != buffer_t::image)
                    return kPackedInPlace;
                images.push_back(i);
                break;
            case outcome_t::out_of_memory: return kOutOfMemory;
            case outcome_t::refused: return "unsupported_weight";
        }
    }
    return nullptr;
}

/// Packs of `weights`, raw weights of `desc` (`desc.ggml` clear), each in a
/// buffer of `capacity[i]` bytes, the library's with `library`, made on
/// `num_threads` threads into `made`: a buffer that holds the native image of
/// its weight's layout, which the native weight cache writes now with
/// `rewrite[i]` for a weight it rewrites in place, gets a pack that reads it
/// there; a raw weight, held against rewrites while it is read, a pack of its
/// own.  Every buffer is classified before any is written, and every weight
/// that stays raw packed, so that once an image is written only running out
/// of memory refuses the call, or another thread rewriting one of the
/// buffers meanwhile as the weight of another layout.  Null on success, else
/// why not.
const char *make_raw_packs(const nr32::weight_desc &desc,
        const std::vector<const void *> &weights,
        const std::vector<size_t> &capacity, const std::vector<bool> &rewrite,
        const bool library, const int num_threads,
        std::vector<expert_pack> &made) {
    std::vector<size_t> raw, rewrites, images;
    for (size_t i = 0; i < weights.size(); ++i) {
        const buffer_t held = desc.prepacked
                ? buffer_t::image
                : buffer_of(desc, weights[i], capacity[i]);
        if (held == buffer_t::foreign) return kPackedInPlace;
        if (held == buffer_t::image) {
            images.push_back(i);
        } else if (rewrite[i]
                && rewrites_in_place(desc, capacity[i], library)) {
            rewrites.push_back(i);
        } else {
            raw.push_back(i);
        }
    }
    if (const char *why = pack_held(
                desc, weights, capacity, raw, num_threads, made, images))
        return why;
    // The images, written holding nothing; a weight the native weight cache
    // keeps out of place instead is packed raw.
    raw.clear();
    for (const size_t i : rewrites) {
        (write_image(desc, weights[i], capacity[i], library, num_threads)
                        ? images
                        : raw)
                .push_back(i);
    }
    if (const char *why = pack_held(
                desc, weights, capacity, raw, num_threads, made, images))
        return why;
    nr32::weight_desc in_place = desc;
    in_place.prepacked = true;
    return pack_some(in_place, weights, images, num_threads, made);
}

/// Packs of `weights`, weights of `desc`, each in a buffer of `capacity[i]`
/// bytes, as `make_raw_packs` makes them; a GGML weight's of the raw weight
/// in its unpack's buffer.  Null on success, else why not.
const char *make_packs(const nr32::weight_desc &desc,
        const std::vector<const void *> &weights,
        const std::vector<size_t> &capacity, const std::vector<bool> &rewrite,
        const int num_threads, std::vector<expert_pack> &made) {
    made.assign(weights.size(), nullptr);
    if (weights.empty()) return nullptr;
    if (!desc.ggml) {
        return make_raw_packs(
                desc, weights, capacity, rewrite, false, num_threads, made);
    }
    std::vector<const void *> raw(weights.size());
    std::vector<size_t> room(weights.size());
    for (size_t i = 0; i < weights.size(); ++i) {
        unpacked_t u;
        if (!unpack(desc, weights[i], u)) return kGgmlUnpackFailed;
        raw[i] = u.weight;
        room[i] = u.capacity;
    }
    nr32::weight_desc plain = desc;
    plain.ggml = false;
    return make_raw_packs(plain, raw, room, rewrite, true, num_threads, made);
}

/// The weight scales a scaled pack of `weight`, a weight of `desc`, reads
/// for the scales `scale` a call gives: those, or a GGML weight's unpack's;
/// null when the unpack fails.
const void *scale_data(
        const nr32::weight_desc &desc, const void *weight, const void *scale) {
    if (!desc.ggml) return scale;
    unpacked_t u;
    return unpack(desc, weight, u) ? u.scales : nullptr;
}

/// `bare`, a pack of a weight of `desc`, with the weight scales `scale` of
/// form `form`, into `out`: per-tensor and f16 scales go to the pack as
/// per-column f32 rows.  Null on success, else why not.
const char *add_scales(const nr32::weight_desc &desc, const scale_form_t &form,
        const nr32::packed_expert &bare, const void *scale, expert_pack &out) {
    const bool widen = form.per_tensor || form.dt == data_type_t::f16;
    std::vector<float> wide;
    if (widen) {
        wide.resize(static_cast<size_t>(form.groups) * desc.N);
        for (size_t c = 0; c < wide.size(); ++c)
            wide[c] = scale_at(scale, form.dt, form.per_tensor ? 0 : c);
        scale = wide.data();
    }
    nr32::packed_expert px;
    if (nr32::with_scales(nr32::layout_of(desc), bare, scale,
                widen ? data_type_t::f32 : form.dt, px)
            != status_t::success) {
        return "unsupported_weight";
    }
    out = hold(std::move(px));
    return nullptr;
}

/// Expert `e`'s buffer bytes in `in_place` (0: its raw weight's).
size_t capacity_of(const in_place_t &in_place, const size_t e) {
    return e < in_place.capacity.size() ? in_place.capacity[e] : 0;
}

/// Whether `in_place` lets a call write expert `e`'s image.
bool rewrites(const in_place_t &in_place, const size_t e) {
    return in_place.allowed
            && (e >= in_place.permitted.size() || in_place.permitted[e]);
}

/// `find_packs` through the store, for a call that began at flush count
/// `since`; `stale`, with nothing published, when a flush ran since.
const char *store_packs(const nr32::weight_desc &desc, const scale_form_t &form,
        const std::vector<const void *> &weights,
        const std::vector<const void *> &scales, const uint64_t since,
        const int num_threads, const in_place_t &in_place,
        std::vector<expert_pack> &out, bool &stale) {
    const size_t count = weights.size();
    const bool scaled = desc.fmt->scaled();
    out.assign(count, nullptr);
    std::vector<weight_key> keys(count);
    const auto scales_of
            = [&](const size_t e) { return scale_id_of(scales[e], form); };
    // The experts whose pack the store lacks or holds with other scales.
    std::vector<size_t> pending;
    {
        std::shared_lock<std::shared_mutex> lock(store_mutex());
        if (!may_publish(since)) {
            stale = true;
            return nullptr;
        }
        const auto &packs = store();
        for (size_t e = 0; e < count; ++e) {
            if (weights[e] == nullptr) continue;
            const weight_key &k = keys[e] = key_of(desc, weights[e]);
            const auto it = packs.find(k);
            if (it != packs.end()) {
                const weight_packs_t &w = it->second;
                if (!scaled) {
                    out[e] = w.bare;
                    continue;
                }
                if (scales[e] == nullptr) continue;
                if (w.scaled != nullptr && w.scales == scales_of(e)) {
                    out[e] = w.scaled;
                    continue;
                }
            }
            pending.push_back(e);
        }
    }
    if (pending.empty()) return nullptr;

    // The first expert of each weight the store lacks.
    std::vector<size_t> missing;
    {
        std::unordered_set<weight_key, weight_key_hash_t> seen;
        std::shared_lock<std::shared_mutex> lock(store_mutex());
        for (const size_t e : pending) {
            if (store().count(keys[e]) == 0 && seen.insert(keys[e]).second)
                missing.push_back(e);
        }
    }
    std::vector<expert_pack> made;
    if (!missing.empty()) {
        std::vector<const void *> pack_weights;
        std::vector<size_t> capacity;
        std::vector<bool> rewrite;
        for (const size_t e : missing) {
            pack_weights.push_back(weights[e]);
            capacity.push_back(capacity_of(in_place, e));
            rewrite.push_back(rewrites(in_place, e));
        }
        if (const char *why = make_packs(
                    desc, pack_weights, capacity, rewrite, num_threads, made)) {
            return why;
        }
    }

    // A GGML weight's scales are its unpack's, found outside the lock.
    std::vector<const void *> data = scales;
    for (size_t i = 0; scaled && desc.ggml && i < pending.size(); ++i) {
        const size_t e = pending[i];
        if (scales[e] == nullptr) continue;
        data[e] = scale_data(desc, weights[e], scales[e]);
        if (data[e] == nullptr) return kGgmlUnpackFailed;
    }

    if (test_api::s_ntile_flat_parallel_flush_before_publish.exchange(
                false, std::memory_order_relaxed)) {
        flush();
    }
    const char *unserved = nullptr;
    bool replaced = false;
    {
        std::unique_lock<std::shared_mutex> lock(store_mutex());
        if (!may_publish(since)) {
            stale = true;
            return nullptr;
        }
        auto &packs = store();
        for (size_t i = 0; i < missing.size(); ++i) {
            weight_packs_t &w = packs[keys[missing[i]]];
            if (w.bare == nullptr) w.bare = std::move(made[i]);
        }
        // Only a flush drops a weight, so each pending one is here.
        for (const size_t e : pending) {
            weight_packs_t &w = packs[keys[e]];
            if (!scaled) {
                out[e] = w.bare;
                continue;
            }
            if (scales[e] == nullptr) continue;
            const scale_id id = scales_of(e);
            if (w.scaled == nullptr || !(w.scales == id)) {
                expert_pack px;
                unserved = add_scales(desc, form, *w.bare, data[e], px);
                if (unserved != nullptr) break;
                replaced = replaced || w.scaled != nullptr;
                w.scaled = std::move(px);
                w.scales = id;
            }
            out[e] = w.scaled;
        }
    }
    // A site must not keep a scaled pack the store has replaced.
    if (replaced) drop_call_sites();
    return unserved;
}

/// `find_packs` for a call a flush overtook, or a transient call: packs made
/// now for the call alone, published nowhere, which write no image (the
/// call checked the buffers of the weights the store lacked before the
/// flush, not those of the others).
const char *own_packs(const nr32::weight_desc &desc, const scale_form_t &form,
        const std::vector<const void *> &weights,
        const std::vector<const void *> &scales, const int num_threads,
        const in_place_t &in_place, std::vector<expert_pack> &out) {
    const bool scaled = desc.fmt->scaled();
    out.assign(weights.size(), nullptr);
    // Each weight is packed once; its experts share the pack, each with its
    // own scales.
    std::vector<const void *> pack_weights;
    std::vector<size_t> capacity;
    std::unordered_map<const void *, size_t> pack_index;
    std::vector<size_t> pack_of(weights.size(), SIZE_MAX);
    for (size_t e = 0; e < weights.size(); ++e) {
        if (weights[e] == nullptr || (scaled && scales[e] == nullptr)) continue;
        const auto it = pack_index.emplace(weights[e], pack_weights.size());
        if (it.second) {
            pack_weights.push_back(weights[e]);
            capacity.push_back(capacity_of(in_place, e));
        }
        pack_of[e] = it.first->second;
    }
    if (pack_weights.empty()) return nullptr;
    std::vector<expert_pack> bare;
    if (const char *why = make_packs(desc, pack_weights, capacity,
                std::vector<bool>(pack_weights.size(), false), num_threads,
                bare)) {
        return why;
    }
    for (size_t e = 0; e < weights.size(); ++e) {
        if (pack_of[e] == SIZE_MAX) continue;
        if (!scaled) {
            out[e] = bare[pack_of[e]];
            continue;
        }
        const void *const data = scale_data(desc, weights[e], scales[e]);
        if (data == nullptr) return kGgmlUnpackFailed;
        const char *unserved
                = add_scales(desc, form, *bare[pack_of[e]], data, out[e]);
        if (unserved != nullptr) return unserved;
    }
    return nullptr;
}

} // namespace

const char *find_packs(const nr32::weight_desc &desc, const scale_form_t &form,
        const std::vector<const void *> &weights,
        const std::vector<const void *> &scales, const uint64_t since,
        const int num_threads, std::vector<expert_pack> &out,
        const bool transient, const in_place_t &in_place) {
    if (transient) {
        return own_packs(
                desc, form, weights, scales, num_threads, in_place, out);
    }
    bool stale = false;
    const char *unserved = store_packs(desc, form, weights, scales, since,
            num_threads, in_place, out, stale);
    if (!stale) return unserved;
    return own_packs(desc, form, weights, scales, num_threads, in_place, out);
}

void add_buffer_spans(const nr32::weight_desc &desc,
        const std::vector<const void *> &weights, const in_place_t &in_place,
        std::vector<buffer_span_t> &spans) {
    if (desc.ggml || desc.prepacked) return;
    const weight_key layout = key_of(desc, nullptr);
    for (size_t e = 0; e < weights.size(); ++e) {
        if (weights[e] == nullptr) continue;
        const auto begin = reinterpret_cast<std::uintptr_t>(weights[e]);
        spans.push_back({begin,
                begin + buffer_bytes(desc, capacity_of(in_place, e)), layout});
    }
}

bool spans_overlap(std::vector<buffer_span_t> spans) {
    std::sort(spans.begin(), spans.end(),
            [](const buffer_span_t &a, const buffer_span_t &b) {
        return a.begin != b.begin ? a.begin < b.begin : a.end < b.end;
    });
    std::uintptr_t end = 0;
    for (size_t i = 0; i < spans.size(); ++i) {
        if (i > 0 && spans[i].begin == spans[i - 1].begin
                && spans[i].end == spans[i - 1].end
                && spans[i].layout == spans[i - 1].layout)
            continue;
        if (i > 0 && spans[i].begin < end) return true;
        end = std::max(end, spans[i].end);
    }
    return false;
}

const char *check_buffers(const nr32::weight_desc &desc,
        const std::vector<const void *> &weights, const in_place_t &in_place) {
    if (!in_place.allowed || desc.prepacked) return nullptr;
    std::vector<size_t> lacking;
    {
        std::shared_lock<std::shared_mutex> lock(store_mutex());
        for (size_t e = 0; e < weights.size(); ++e) {
            if (weights[e] != nullptr
                    && store().count(key_of(desc, weights[e])) == 0)
                lacking.push_back(e);
        }
    }
    nr32::weight_desc plain = desc;
    plain.ggml = false;
    for (const size_t e : lacking) {
        const void *buffer = weights[e];
        size_t capacity = capacity_of(in_place, e);
        if (desc.ggml) {
            unpacked_t u;
            if (!unpack(desc, weights[e], u)) return kGgmlUnpackFailed;
            buffer = u.weight;
            capacity = u.capacity;
        }
        if (buffer_of(plain, buffer, capacity) == buffer_t::foreign)
            return kPackedInPlace;
    }
    return nullptr;
}

std::vector<weight_packs_t> stored_packs(const nr32::weight_desc &desc,
        const std::vector<const void *> &weights) {
    std::vector<weight_packs_t> out(weights.size());
    std::shared_lock<std::shared_mutex> lock(store_mutex());
    for (size_t e = 0; e < weights.size(); ++e) {
        if (weights[e] == nullptr) continue;
        const auto it = store().find(key_of(desc, weights[e]));
        if (it != store().end()) out[e] = it->second;
    }
    return out;
}

bool extras_warmed(const size_t fingerprint, const uint64_t since) {
    std::shared_lock<std::shared_mutex> lock(store_mutex());
    return !may_publish(since) || warmed_extras().count(fingerprint) != 0;
}

void mark_extras_warmed(const size_t fingerprint, const uint64_t since) {
    std::unique_lock<std::shared_mutex> lock(store_mutex());
    if (!may_publish(since)) return;
    if (warmed_extras().size() >= limits().warmed_pools)
        warmed_extras().clear();
    warmed_extras().insert(fingerprint);
}

void clear_store() {
    assert(flushes().load(std::memory_order_relaxed) % 2 == 1);
    std::unique_lock<std::shared_mutex> lock(store_mutex());
    store().clear();
    warmed_extras().clear();
}

size_t pack_count() {
    std::shared_lock<std::shared_mutex> lock(store_mutex());
    return store().size();
}

size_t warmed_pool_count() {
    std::shared_lock<std::shared_mutex> lock(store_mutex());
    return warmed_extras().size();
}

} // namespace detail
} // namespace ntile_flat_parallel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
