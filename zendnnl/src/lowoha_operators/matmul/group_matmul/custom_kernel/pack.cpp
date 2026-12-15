/*******************************************************************************
 * Copyright (c) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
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

// Note: this file holds BOTH the BF16 K-pair VNNI pack (the
// VDPBF16PS-friendly 16-bit pack family) and the DQ-INT8 K-quad
// VNNI pack (the VPDPBUSD-friendly 8-bit pack family).  The two
// share the file because they share the cache template
// `lru_cache_t<Key_matmul, void *>`, the cache-key discriminator
// scheme (`kCustomKernelAlgoMarker | variant_bits`), the alignment
// + apilog gating policy, and the disable-cache / caller-owned
// branch — keeping them side-by-side lets reviewers verify those
// invariants once instead of cross-checking two near-duplicate
// files.  Each pack still owns a SEPARATE singleton + mutex pair
// + cache-key marker bit so an int8 pack and a bf16 pack for the
// same weight pointer cannot collide.  The K-stride (2 vs 4) and
// per-block compensation row differences are isolated to the
// `pack_*_vnni_impl` template and the `bytes_per_oblock`
// expression of each `get_or_pack_weight_*` function.

#include "pack.hpp"
#include "common/zendnnl_compat.hpp"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <vector>

#include "common/zendnnl_global.hpp"
#include "lowoha_operators/matmul/lowoha_matmul_utils.hpp"
#include "lowoha_operators/matmul/lru_cache/lru_cache.hpp"
#include "lowoha_operators/matmul/lru_cache/zendnnl_key.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace custom_kernel {

using zendnnl::error_handling::apilog_verbose;
using zendnnl::error_handling::apilog_verbose_enabled;
using zendnnl::error_handling::log_error;

namespace {

// VNNI pack of caller's BF16 weight → [O/pack_nr, K_pad/2, pack_nr, 2].
// K_pad = K rounded up to even; trailing K-tail (when K is odd) is
// zero-padded so a 4-byte VDPBF16PS load is always safe.
//
// `transB` selects the caller's logical layout:
//   * false → [K, N] row-major, weight[k][col] = weight[k * ldb + col].
//   * true  → [N, K] row-major (PyTorch nn.Linear convention),
//             weight[col][k] = weight[col * ldb + k].
// `ldb` is the caller's actual row stride (typically N for the [K,N]
// layout and K for the [N,K] layout, but passed explicitly so the
// pack supports non-contiguous tensors / slices correctly).
//
// `interleave_split_halves` selects how each pack column maps back
// to a canonical-weight column:
//   * false (default) — pack column `col` reads canonical column
//     `col`.  Verbatim copy + VNNI re-tile; same OUTPUT for any
//     caller layout that already presents the desired N-order
//     (none / swiglu_oai_mul on already-interleaved input).
//   * true (silu_and_mul / gelu_and_mul fused-CK paths) — caller's
//     weight is in split-halves `[gate_cols | up_cols]` order
//     (N = 2I).  Pack output column `2i+0` reads canonical column
//     `i` (gate i); pack output column `2i+1` reads canonical column
//     `I + i` (up i).  The resulting packed bytes are physically
//     identical to what `swiglu_oai_mul`'s caller-side interleaved
//     input would produce, so the in-register pair-store epilogues
//     (`silu_and_mul_store_pair`, `gelu_and_mul_store_pair`) apply
//     unchanged.  silu and gelu share the SAME permutation; the
//     cache-key bit `kInterleaveSplitMarker` is shared between them
//     so a packed arena warmed for silu can be reused for gelu on
//     the same weight pointer.  Requires N to be even.
//
// The OUTPUT (packed[]) is identical to the swiglu_oai_mul layout
// when interleaving is requested, so the microkernel and every
// downstream consumer remain layout-agnostic.
//
// Implementation note: the `Interleave` template parameter on
// `pack_bf16_vnni_impl` lifts the (loop-invariant) split-halves
// branch out of the innermost loop body — both instantiations
// compile to a tight branch-free pack kernel.  The thin
// `pack_bf16_vnni` wrapper below selects the instantiation once
// per call from the runtime flag.
template <bool Interleave>
inline void pack_bf16_vnni_impl(const bfloat16_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, bfloat16_t *packed) {
    const int K_pair = (K + 1) / 2;
    const int n_blocks = N / pack_nr;
    const size_t ldb_z = static_cast<size_t>(ldb);
    // I = N / 2 is the half-width for the interleave path.  Read only
    // when `Interleave` is true; the compiler removes the load in the
    // identity-mapping instantiation.  N evenness is a precondition
    // documented in the header; we don't re-check here to keep the
    // hot loop lean.
    //
    // `if constexpr (!Interleave) (void)I` suppresses `-Wunused-variable`
    // in the `Interleave == false` instantiation (the only branch that
    // references `I` is the `col_canon` ternary's `Interleave?…:col_pack`
    // arm, which the optimiser DCE-removes when the template parameter
    // is false — but the un-optimised, warning-pass-time AST still sees
    // the binding).  `if constexpr` ensures the cast itself is also
    // gone from the `Interleave == true` instantiation, so no code-gen
    // change in either branch.
    const int I = N / 2;
    if constexpr (!Interleave) (void)I;

    for (int o_blk = 0; o_blk < n_blocks; ++o_blk) {
        bfloat16_t *blk_base = packed
                + static_cast<size_t>(o_blk) * K_pair * pack_nr * kVNNIPair;
        const int n_base = o_blk * pack_nr;

        for (int kp = 0; kp < K_pair; ++kp) {
            const int k_lo = kp * 2;
            const int k_hi = k_lo + 1;
            bfloat16_t *kp_base
                    = blk_base + static_cast<size_t>(kp) * pack_nr * kVNNIPair;

            for (int n = 0; n < pack_nr; ++n) {
                // Pack output column = n_base + n.  Canonical column is
                // identity when `Interleave` is false; pair-interleave
                // permutation when true.  Either way the compiler folds the
                // mapping into a constant-control sequence per instantiation.
                const int col_pack = n_base + n;
                const int col_canon = Interleave
                        ? ((col_pack & 1) ? (I + (col_pack >> 1))
                                          : (col_pack >> 1))
                        : col_pack;
                // Row-major addressing in caller's layout.  For transB=false
                // (canonical [K, N]) `k` indexes rows and `col_canon` indexes cols.
                // For transB=true ([N, K] PyTorch layout) `col_canon` indexes rows
                // and `k` indexes cols.  ldb is the caller's row stride in
                // either case, so the same `row * ldb + col` formula works
                // with the row/col labels swapped.
                const size_t lo_off = transB
                        ? static_cast<size_t>(col_canon) * ldb_z + k_lo
                        : static_cast<size_t>(k_lo) * ldb_z + col_canon;
                kp_base[n * kVNNIPair + 0] = weight[lo_off];
                if (k_hi < K) {
                    const size_t hi_off = transB
                            ? static_cast<size_t>(col_canon) * ldb_z + k_hi
                            : static_cast<size_t>(k_hi) * ldb_z + col_canon;
                    kp_base[n * kVNNIPair + 1] = weight[hi_off];
                } else {
                    kp_base[n * kVNNIPair + 1] = bfloat16_t(0.0f);
                }
            }
        }
    }
}

void pack_bf16_vnni(const bfloat16_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, bool interleave_split_halves,
        bfloat16_t *packed) {
    if (interleave_split_halves) {
        pack_bf16_vnni_impl<true>(weight, K, N, ldb, pack_nr, transB, packed);
    } else {
        pack_bf16_vnni_impl<false>(weight, K, N, ldb, pack_nr, transB, packed);
    }
}

// Inverse of `pack_bf16_vnni_impl`: writes every element the pack read back
// to where it read it from.  Exact for an image that covers the whole raw
// weight -- even K and a contiguous `ldb`, which is what the in-place path
// requires -- since every raw element then appears in the image exactly once.
template <bool Interleave>
inline void unpack_bf16_vnni_impl(const bfloat16_t *packed, int K, int N,
        int ldb, int pack_nr, bool transB, bfloat16_t *weight) {
    const int K_pair = (K + 1) / 2;
    const int n_blocks = N / pack_nr;
    const size_t ldb_z = static_cast<size_t>(ldb);
    const int I = N / 2;
    if constexpr (!Interleave) (void)I;

    for (int o_blk = 0; o_blk < n_blocks; ++o_blk) {
        const bfloat16_t *blk_base = packed
                + static_cast<size_t>(o_blk) * K_pair * pack_nr * kVNNIPair;
        const int n_base = o_blk * pack_nr;
        for (int kp = 0; kp < K_pair; ++kp) {
            const int k_lo = kp * 2;
            const int k_hi = k_lo + 1;
            const bfloat16_t *kp_base
                    = blk_base + static_cast<size_t>(kp) * pack_nr * kVNNIPair;
            for (int n = 0; n < pack_nr; ++n) {
                const int col_pack = n_base + n;
                const int col_canon = Interleave
                        ? ((col_pack & 1) ? (I + (col_pack >> 1))
                                          : (col_pack >> 1))
                        : col_pack;
                const size_t lo_off = transB
                        ? static_cast<size_t>(col_canon) * ldb_z + k_lo
                        : static_cast<size_t>(k_lo) * ldb_z + col_canon;
                weight[lo_off] = kp_base[n * kVNNIPair + 0];
                if (k_hi < K) {
                    const size_t hi_off = transB
                            ? static_cast<size_t>(col_canon) * ldb_z + k_hi
                            : static_cast<size_t>(k_hi) * ldb_z + col_canon;
                    weight[hi_off] = kp_base[n * kVNNIPair + 1];
                }
            }
        }
    }
}

void unpack_bf16_vnni(const bfloat16_t *packed, int K, int N, int ldb,
        int pack_nr, bool transB, bool interleave_split_halves,
        bfloat16_t *weight) {
    if (interleave_split_halves) {
        unpack_bf16_vnni_impl<true>(packed, K, N, ldb, pack_nr, transB, weight);
    } else {
        unpack_bf16_vnni_impl<false>(
                packed, K, N, ldb, pack_nr, transB, weight);
    }
}

// FP16 pack of caller's weight → [O/pack_nr, K, pack_nr].  Unlike the
// bf16 K-pair VNNI layout, the native-FP16-FMA microkernel
// (`_mm512_fmadd_ph`) consumes ONE K-element per lane, so each K row
// stores `pack_nr` contiguous FP16 cols with no K-interleave and no
// trailing K-pad.  `transB` and `interleave_split_halves` carry the
// same semantics as the bf16 sibling (`pack_bf16_vnni_impl` doc-block):
//   * transB=false → [K, N] row-major, weight[k][col] = weight[k*ldb+col].
//   * transB=true  → [N, K] row-major (PyTorch), weight[col][k] = weight[col*ldb+k].
//   * Interleave   → with I = N/2, pack col 2i reads canonical gate
//                    col i and pack col 2i+1 reads canonical up col
//                    (I + i), so the silu/gelu fused epilogues see the
//                    swiglu layout.
// The element copy is a verbatim FP16 bit-copy (no conversion), so the
// packed bytes feed `_mm512_loadu_ph` directly.
template <bool Interleave>
inline void pack_f16_simple_impl(const float16_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, float16_t *packed) {
    const int n_blocks = N / pack_nr;
    const size_t ldb_z = static_cast<size_t>(ldb);
    // Precondition when Interleave=true: N must be even — the gate cols
    // occupy [0, N/2) and the up cols [N/2, N), so I = N/2 is the split
    // point the pair-interleave indexing below reads from.  The caller
    // (`get_or_pack_weight_f16`) enforces this before dispatching here.
    const int I = N / 2;
    if constexpr (!Interleave) (void)I;

    for (int o_blk = 0; o_blk < n_blocks; ++o_blk) {
        float16_t *blk_base = packed + static_cast<size_t>(o_blk) * K * pack_nr;
        const int n_base = o_blk * pack_nr;

        for (int k = 0; k < K; ++k) {
            float16_t *k_base = blk_base + static_cast<size_t>(k) * pack_nr;
            for (int n = 0; n < pack_nr; ++n) {
                const int col_pack = n_base + n;
                const int col_canon = Interleave
                        ? ((col_pack & 1) ? (I + (col_pack >> 1))
                                          : (col_pack >> 1))
                        : col_pack;
                const size_t off = transB
                        ? static_cast<size_t>(col_canon) * ldb_z + k
                        : static_cast<size_t>(k) * ldb_z + col_canon;
                k_base[n] = weight[off];
            }
        }
    }
}

void pack_f16_simple(const float16_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, bool interleave_split_halves,
        float16_t *packed) {
    if (interleave_split_halves) {
        pack_f16_simple_impl<true>(weight, K, N, ldb, pack_nr, transB, packed);
    } else {
        pack_f16_simple_impl<false>(weight, K, N, ldb, pack_nr, transB, packed);
    }
}

// Exact inverse of `pack_f16_simple_impl`; used to rebuild raw FP16 weights
// after an in-place pack when another pack layout is requested.
template <bool Interleave>
inline void unpack_f16_simple_impl(const float16_t *packed, int K, int N,
        int ldb, int pack_nr, bool transB, float16_t *weight) {
    const int n_blocks = N / pack_nr;
    const size_t ldb_z = static_cast<size_t>(ldb);
    const int I = N / 2;
    if constexpr (!Interleave) (void)I;

    for (int o_blk = 0; o_blk < n_blocks; ++o_blk) {
        const float16_t *blk_base
                = packed + static_cast<size_t>(o_blk) * K * pack_nr;
        const int n_base = o_blk * pack_nr;
        for (int k = 0; k < K; ++k) {
            const float16_t *k_base
                    = blk_base + static_cast<size_t>(k) * pack_nr;
            for (int n = 0; n < pack_nr; ++n) {
                const int col_pack = n_base + n;
                const int col_canon = Interleave
                        ? ((col_pack & 1) ? (I + (col_pack >> 1))
                                          : (col_pack >> 1))
                        : col_pack;
                const size_t off = transB
                        ? static_cast<size_t>(col_canon) * ldb_z + k
                        : static_cast<size_t>(k) * ldb_z + col_canon;
                weight[off] = k_base[n];
            }
        }
    }
}

void unpack_f16_simple(const float16_t *packed, int K, int N, int ldb,
        int pack_nr, bool transB, bool interleave_split_halves,
        float16_t *weight) {
    if (interleave_split_halves) {
        unpack_f16_simple_impl<true>(
                packed, K, N, ldb, pack_nr, transB, weight);
    } else {
        unpack_f16_simple_impl<false>(
                packed, K, N, ldb, pack_nr, transB, weight);
    }
}

// ── Shared per-process cache state (see doc-block below) ────────────
// Pulled out of `get_or_pack_weight_bf16()` so
// `clear_custom_kernel_pack_cache_bf16()` can reach the same singleton.
// The outer anonymous namespace keeps everything invisible to other
// translation units.
//
// ── Why eviction is DISABLED (UINT32_MAX capacity) ────────────────
// The dispatcher layer (`prepare_for_call`) stores raw packed_ptrs
// in per-call `CallContext` and the OMP region (`dispatch_tile`)
// reads them WITHOUT re-acquiring this mutex.  If eviction were
// allowed to run on a concurrent `add()` call, it would
// `std::free()` a packed buffer that another thread is still
// reading from — a use-after-free in the microkernel.  Giving the
// cache an infinite capacity sidesteps that race without needing
// per-pointer refcounts.  This explicitly overrides any global
// `ZENDNNL_LRU_CACHE_CAPACITY` setting, because the custom kernel
// has no generation-guarded fast-path retry like the outer
// prepack cache (`kernel_cache.hpp`) does.
//
// ── RSS bound in steady state ─────────────────────────────────────
// Live cache footprint is:
//     Σ_unique(weight_ptr, N, K, pack_nr)  K_pad × N × sizeof(BF16)
// where `K_pad = (K + 1) & ~1` (VNNI pair padding).  For typical
// MoE serving with a fixed model:
//     experts × pack_nr_variants × per-expert pack size
// which is the same order of magnitude as the weights already
// resident in RAM.  The cache is model-bounded, not workload-
// bounded, for fixed-weight deployments.
//
// ── Failure mode for weight-rotating workloads ────────────────────
// Frameworks that repeatedly rebuild or reallocate weight tensors
// (e.g. dynamic LoRA hot-swap, retraining loops, compile/decompile
// cycles) will see the cache footprint grow by one entry per
// distinct (weight pointer, N, K, pack_nr) tuple observed. For those
// deployments call
// `clear_custom_kernel_pack_cache_bf16()` during a known quiescent
// window between workload phases (see the safety note in pack.hpp).
struct aligned_pack_deleter {
    void operator()(void *ptr) const noexcept {
        if (ptr != nullptr) zendnnl_aligned_free(ptr);
    }
};

struct Bf16PackCacheEntry {
    std::shared_ptr<void> packed_owner;
    bool in_place = false;
};

struct F16PackCacheEntry {
    std::shared_ptr<void> packed_owner;
    bool in_place = false;
};

lru_cache_t<Key_matmul, Bf16PackCacheEntry> &pack_cache_singleton() {
    static lru_cache_t<Key_matmul, Bf16PackCacheEntry> pack_cache(
            std::numeric_limits<uint32_t>::max());
    return pack_cache;
}
std::mutex &pack_mutex_singleton() {
    static std::mutex pack_mutex;
    return pack_mutex;
}

// ── In-place image registry (BF16 and FP16) ───────────────────────
// An in-place pack rewrites the caller's weight buffer into a family-specific
// image and caches an `in_place` entry under the key it packed with, so a
// later lookup of THAT key is served from the buffer.  A lookup under another
// layout key rebuilds the matching raw dtype before packing out of place.
//
// Recording the layout each buffer was rewritten with lets a miss rebuild the
// raw weight from the image instead of reading the image as raw, and lets the
// group-matmul layer refuse to hand such a buffer to any reader other than
// the custom kernel.  A pointer into the image -- a slice of the rewritten
// weight -- resolves to the image too, so it is refused the same way.
// Cleared with the pack cache, for the same reason the AOCL mutation
// registry is: once the entries are gone a later allocation can reuse an
// address and must not inherit a stale verdict.
enum class InPlaceImageFamily : uint8_t { kBf16, kF16, kS8 };

struct InPlaceImage {
    int K = 0;
    int N = 0;
    int ldb = 0;
    int pack_nr = 0;
    bool transB = false;
    bool interleave = false;
    size_t bytes = 0;
    InPlaceImageFamily family = InPlaceImageFamily::kBf16;
};
std::mutex &in_place_images_mutex() {
    static std::mutex m;
    return m;
}
// Keyed by the buffer's start address, so a lookup finds the image a pointer
// falls inside.
std::map<std::uintptr_t, InPlaceImage> &in_place_images() {
    static std::map<std::uintptr_t, InPlaceImage> images;
    return images;
}
// Lets a query skip the lock in the common case where no buffer was rewritten.
std::atomic<size_t> g_in_place_image_count {0};

void record_in_place_image(const void *weight, const InPlaceImage &img) {
    std::lock_guard<std::mutex> lock(in_place_images_mutex());
    in_place_images()[reinterpret_cast<std::uintptr_t>(weight)] = img;
    g_in_place_image_count.store(
            in_place_images().size(), std::memory_order_release);
}

// The image `weight` points into, under `in_place_images_mutex()`.
// `*interior` tells whether `weight` lies past the image's start.
const InPlaceImage *image_containing_locked(
        const void *weight, bool *interior) {
    const auto p = reinterpret_cast<std::uintptr_t>(weight);
    const auto &images = in_place_images();
    auto it = images.upper_bound(p);
    if (it == images.begin()) { return nullptr; }
    --it;
    if (p - it->first >= it->second.bytes) { return nullptr; }
    if (interior != nullptr) { *interior = p != it->first; }
    return &it->second;
}

bool find_in_place_image(
        const void *weight, InPlaceImage &img, bool *interior = nullptr) {
    if (g_in_place_image_count.load(std::memory_order_acquire) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(in_place_images_mutex());
    const InPlaceImage *found = image_containing_locked(weight, interior);
    if (found == nullptr) { return false; }
    img = *found;
    return true;
}

void clear_in_place_images(InPlaceImageFamily family) {
    std::lock_guard<std::mutex> lock(in_place_images_mutex());
    auto &images = in_place_images();
    for (auto it = images.begin(); it != images.end();) {
        if (it->second.family == family) {
            it = images.erase(it);
        } else {
            ++it;
        }
    }
    g_in_place_image_count.store(images.size(), std::memory_order_release);
}

// Packs `weight` into `packed`.  When an in-place pack rewrote `weight`, the
// raw weight is rebuilt from the image into scratch first, and the request is
// packed from that.  The image says nothing about bytes outside it, so the
// request must read within the rebuilt extent.
status_t pack_bf16_from_source(const bfloat16_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, bool interleave_split_halves,
        bfloat16_t *packed) {
    InPlaceImage img;
    bool interior = false;
    if (!find_in_place_image(weight, img, &interior)) {
        pack_bf16_vnni(weight, K, N, ldb, pack_nr, transB,
                interleave_split_halves, packed);
        return status_t::success;
    }
    if (img.family != InPlaceImageFamily::kBf16) {
        log_error(
                "custom_kernel pack: BF16 request received an FP16 in-place "
                "image for weight=",
                static_cast<const void *>(weight));
        return status_t::failure;
    }
    if (interior) {
        log_error("custom_kernel pack: weight=",
                static_cast<const void *>(weight),
                " points inside an in-place packed image.  The raw weight "
                "cannot be rebuilt from part of an image.");
        return status_t::failure;
    }
    const size_t extent
            = static_cast<size_t>(img.K) * static_cast<size_t>(img.N);
    const size_t rows = static_cast<size_t>(transB ? N : K);
    const size_t cols = static_cast<size_t>(transB ? K : N);
    const size_t footprint = (rows - 1) * static_cast<size_t>(ldb) + cols;
    if (footprint > extent) {
        log_error("custom_kernel pack: weight=",
                static_cast<const void *>(weight),
                " holds an in-place packed image of ", extent,
                " elements, but this request reads ", footprint, " (K=", K,
                " N=", N, " ldb=", ldb,
                ").  The raw weight cannot be rebuilt beyond the image.");
        return status_t::failure;
    }
    const size_t raw_bytes = extent * sizeof(bfloat16_t);
    void *raw = zendnnl_aligned_alloc(64, (raw_bytes + 63) & ~size_t {63});
    if (raw == nullptr) {
        log_error("custom_kernel pack: aligned_alloc failed for ", raw_bytes,
                " bytes while rebuilding an in-place packed weight");
        return status_t::failure;
    }
    unpack_bf16_vnni(weight, img.K, img.N, img.ldb, img.pack_nr, img.transB,
            img.interleave, static_cast<bfloat16_t *>(raw));
    pack_bf16_vnni(static_cast<const bfloat16_t *>(raw), K, N, ldb, pack_nr,
            transB, interleave_split_halves, packed);
    zendnnl_aligned_free(raw);
    static const bool s_log = apilog_verbose_enabled();
    if (s_log) {
        apilog_verbose("[GRP_MATMUL.PACK FROM_IN_PLACE_IMAGE] weight=",
                static_cast<const void *>(weight),
                " image_pack_nr=", img.pack_nr,
                " image_interleave=", (img.interleave ? 1 : 0),
                " pack_nr=", pack_nr,
                " interleave=", (interleave_split_halves ? 1 : 0));
    }
    return status_t::success;
}

status_t pack_f16_from_source(const float16_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, bool interleave_split_halves,
        float16_t *packed) {
    InPlaceImage img;
    bool interior = false;
    if (!find_in_place_image(weight, img, &interior)) {
        pack_f16_simple(weight, K, N, ldb, pack_nr, transB,
                interleave_split_halves, packed);
        return status_t::success;
    }
    if (img.family != InPlaceImageFamily::kF16) {
        log_error(
                "custom_kernel pack f16: FP16 request received a BF16 "
                "in-place image for weight=",
                static_cast<const void *>(weight));
        return status_t::failure;
    }
    if (interior) {
        log_error("custom_kernel pack f16: weight=",
                static_cast<const void *>(weight),
                " points inside an in-place packed image.  The raw weight "
                "cannot be rebuilt from part of an image.");
        return status_t::failure;
    }
    const size_t extent
            = static_cast<size_t>(img.K) * static_cast<size_t>(img.N);
    const size_t rows = static_cast<size_t>(transB ? N : K);
    const size_t cols = static_cast<size_t>(transB ? K : N);
    const size_t footprint = (rows - 1) * static_cast<size_t>(ldb) + cols;
    if (footprint > extent) {
        log_error("custom_kernel pack f16: weight=",
                static_cast<const void *>(weight),
                " holds an in-place packed image of ", extent,
                " elements, but this request reads ", footprint, " (K=", K,
                " N=", N, " ldb=", ldb,
                ").  The raw weight cannot be rebuilt beyond the image.");
        return status_t::failure;
    }
    const size_t raw_bytes = extent * sizeof(float16_t);
    void *raw = zendnnl_aligned_alloc(64, (raw_bytes + 63) & ~size_t {63});
    if (raw == nullptr) {
        log_error("custom_kernel pack f16: aligned_alloc failed for ",
                raw_bytes, " bytes while rebuilding an in-place packed weight");
        return status_t::failure;
    }
    unpack_f16_simple(weight, img.K, img.N, img.ldb, img.pack_nr, img.transB,
            img.interleave, static_cast<float16_t *>(raw));
    pack_f16_simple(static_cast<const float16_t *>(raw), K, N, ldb, pack_nr,
            transB, interleave_split_halves, packed);
    zendnnl_aligned_free(raw);
    static const bool s_log = apilog_verbose_enabled();
    if (s_log) {
        apilog_verbose("[GRP_MATMUL.PACK FROM_IN_PLACE_IMAGE F16] weight=",
                static_cast<const void *>(weight),
                " image_pack_nr=", img.pack_nr,
                " image_interleave=", (img.interleave ? 1 : 0),
                " pack_nr=", pack_nr,
                " interleave=", (interleave_split_halves ? 1 : 0));
    }
    return status_t::success;
}

// ── INT8 K-quad VNNI pack ─────────────────────────────────────────
// Lays out caller's [K, N] (transB=false) or [N, K] (transB=true)
// signed s8 weight as a sequence of `O / pack_nr` o-blocks.  Each
// o-block holds:
//   * `K_quad × pack_nr × 4` bytes of K-quad-interleaved weight,
//     where `K_quad = ceil(K / 4)` and the trailing K-quad is
//     zero-padded so a 4-byte VPDPBUSD broadcast on the source
//     side is always safe.
//   * compensation: one raw full-K column-sum row when `group_size == 0`;
//     otherwise one row immediately after each group's weight quads, storing
//     `-128 * sum_group(weight)` for the symmetric Q8 group kernel. The pad
//     rows contribute zero.
//
// `Interleave` parameter has the same gate / silu / gelu semantic
// as the bf16 sibling: when true, pack output column `2i+0` reads
// canonical column `i` (gate i) and pack output column `2i+1`
// reads canonical column `I + i` (up i) with `I = N / 2`.  The
// compensation row is computed AFTER the permutation, so
// `comp[v_col]` always matches the WEIGHT byte stream at the same
// `v_col` slot.
template <bool Interleave>
inline void pack_int8_vnni_impl(const int8_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, int8_t *packed, int group_size) {
    const int K_quad = (K + kVNNIInt8Quad - 1) / kVNNIInt8Quad;
    const bool per_group = group_size > 0;
    const int G = per_group ? (K / group_size) : 1;
    const int quads_per_group
            = per_group ? (group_size / kVNNIInt8Quad) : K_quad;
    const int n_blocks = N / pack_nr;
    const size_t ldb_z = static_cast<size_t>(ldb);
    const int I = N / 2;
    if constexpr (!Interleave) (void)I;

    // Stride between successive K-quad rows inside one o-block, in
    // bytes.  Mirrors the K-pair stride in the bf16 sibling
    // (`pack_nr * kVNNIPair`) — both express "one B-load worth of
    // packed weight bytes".
    const size_t kq_stride_bytes = static_cast<size_t>(pack_nr) * kVNNIInt8Quad;
    // Per-o-block byte footprint: weight bytes plus G compensation rows.
    const size_t weight_bytes_in_oblock
            = static_cast<size_t>(K_quad) * kq_stride_bytes;
    const size_t comp_bytes_in_oblock = static_cast<size_t>(G)
            * static_cast<size_t>(pack_nr) * sizeof(int32_t);
    const size_t bytes_per_oblock
            = weight_bytes_in_oblock + comp_bytes_in_oblock;

    for (int o_blk = 0; o_blk < n_blocks; ++o_blk) {
        int8_t *blk_base
                = packed + static_cast<size_t>(o_blk) * bytes_per_oblock;
        const int n_base = o_blk * pack_nr;

        // Walk K in quads.  For the final quad when K is not a multiple
        // of 4, only `K_tail = K - (K_quad - 1) * 4` rows carry real
        // weight; the rest are zero-padded.  We materialise the zeros
        // via an explicit branch in the inner loop — the compiler
        // unrolls the kernel and the branch becomes a hoist outside
        // the `n` loop.
        for (int kq = 0; kq < K_quad; ++kq) {
            const int k_base = kq * kVNNIInt8Quad;
            // Per-group packs keep that group's compensation row directly
            // after its weight quads.  The byte total matches the flat
            // layout (all quads, then every compensation row).
            int8_t *kq_base;
            if (per_group) {
                const int g = kq / quads_per_group;
                const int ol = kq - g * quads_per_group;
                const size_t group_bytes
                        = static_cast<size_t>(quads_per_group) * kq_stride_bytes
                        + static_cast<size_t>(pack_nr) * sizeof(int32_t);
                kq_base = blk_base + static_cast<size_t>(g) * group_bytes
                        + static_cast<size_t>(ol) * kq_stride_bytes;
            } else {
                kq_base = blk_base + static_cast<size_t>(kq) * kq_stride_bytes;
            }
            const int k_remain = K - k_base; // ≥1 since kq < K_quad

            for (int n = 0; n < pack_nr; ++n) {
                const int col_pack = n_base + n;
                const int col_canon = Interleave
                        ? ((col_pack & 1) ? (I + (col_pack >> 1))
                                          : (col_pack >> 1))
                        : col_pack;
                int8_t *quad_dst
                        = kq_base + static_cast<size_t>(n) * kVNNIInt8Quad;
                // Four source bytes for this (kq, col_canon) tile.  Branch
                // chosen by `k_remain` — fully unrolled by the compiler
                // since `kVNNIInt8Quad == 4` is a compile-time constant.
                if (k_remain >= kVNNIInt8Quad) {
                    if (transB) {
                        // [N, K] caller layout — four consecutive K-bytes live
                        // contiguously at `weight + col_canon * ldb + k_base`.
                        const size_t off
                                = static_cast<size_t>(col_canon) * ldb_z
                                + k_base;
                        std::memcpy(quad_dst, weight + off, kVNNIInt8Quad);
                    } else {
                        // [K, N] caller layout — four consecutive K-rows are
                        // stride-`ldb` apart, sharing column `col_canon`.
                        for (int q = 0; q < kVNNIInt8Quad; ++q) {
                            const size_t off
                                    = static_cast<size_t>(k_base + q) * ldb_z
                                    + col_canon;
                            quad_dst[q] = weight[off];
                        }
                    }
                } else {
                    // Tail quad: copy `k_remain` (1..3) real rows, zero-pad
                    // the rest.  Same row-order semantic as above.
                    for (int q = 0; q < kVNNIInt8Quad; ++q) {
                        if (q < k_remain) {
                            const size_t off = transB
                                    ? static_cast<size_t>(col_canon) * ldb_z
                                            + (k_base + q)
                                    : static_cast<size_t>(k_base + q) * ldb_z
                                            + col_canon;
                            quad_dst[q] = weight[off];
                        } else {
                            quad_dst[q] = 0;
                        }
                    }
                }
            }
        }

        // Compensation row: one int32 per packed column.  Walk the
        // packed bytes we just wrote (which already encode the
        // Interleave permutation) and sum the s8 values per column.
        // Equivalent to summing the source weight column directly, but
        // avoids re-applying the permutation logic and naturally
        // ignores the zero-padded tail.
        const size_t group_bytes
                = static_cast<size_t>(quads_per_group) * kq_stride_bytes
                + static_cast<size_t>(pack_nr) * sizeof(int32_t);
        int32_t *comp_base = reinterpret_cast<int32_t *>(
                blk_base + weight_bytes_in_oblock);
        for (int g = 0; g < G; ++g) {
            const int kq_begin = g * quads_per_group;
            const int kq_end = per_group ? kq_begin + quads_per_group : K_quad;
            int32_t *comp_row = per_group
                    ? reinterpret_cast<int32_t *>(blk_base
                              + static_cast<size_t>(g) * group_bytes
                              + static_cast<size_t>(quads_per_group)
                                      * kq_stride_bytes)
                    : comp_base + static_cast<size_t>(g) * pack_nr;
            for (int n = 0; n < pack_nr; ++n) {
                int32_t sum = 0;
                for (int kq = kq_begin; kq < kq_end; ++kq) {
                    const int ol = kq - kq_begin;
                    const int8_t *quad = per_group
                            ? blk_base + static_cast<size_t>(g) * group_bytes
                                    + static_cast<size_t>(ol) * kq_stride_bytes
                                    + static_cast<size_t>(n) * kVNNIInt8Quad
                            : blk_base
                                    + static_cast<size_t>(kq) * kq_stride_bytes
                                    + static_cast<size_t>(n) * kVNNIInt8Quad;
                    sum += static_cast<int32_t>(quad[0])
                            + static_cast<int32_t>(quad[1])
                            + static_cast<int32_t>(quad[2])
                            + static_cast<int32_t>(quad[3]);
                }
                // A per-group Q8 kernel always consumes symmetric s8 A.
                // Store the final recenter correction so the hot kernel can
                // seed its accumulator with one load instead of executing
                // vpmulld(-128) plus vpsubd for every group and panel.
                comp_row[n] = per_group ? (-128 * sum) : sum;
            }
        }
    }
}

void pack_int8_vnni(const int8_t *weight, int K, int N, int ldb, int pack_nr,
        bool transB, bool interleave_split_halves, int8_t *packed,
        int group_size = 0) {
    if (interleave_split_halves) {
        pack_int8_vnni_impl<true>(
                weight, K, N, ldb, pack_nr, transB, packed, group_size);
    } else {
        pack_int8_vnni_impl<false>(
                weight, K, N, ldb, pack_nr, transB, packed, group_size);
    }
}

// True in-place transform for the Q8 row-major (transB) layout. Expanding
// each output-column panel shifts every later panel toward higher addresses,
// so packing panels from last to first never destroys an unread earlier
// panel. Only one pack_nr*K thread-local panel is needed; there is no second
// full-weight image. Gated interleave is excluded because a later packed
// panel can contain canonical rows from both halves.
bool pack_int8_vnni_inplace_reverse(int8_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, bool interleave_split_halves, int group_size,
        size_t bytes_per_oblock) {
    if (weight == nullptr || !transB || interleave_split_halves || ldb != K
            || K <= 0 || N <= 0 || pack_nr <= 0 || (N % pack_nr) != 0)
        return false;
    static thread_local std::vector<int8_t> panel;
    panel.resize(static_cast<size_t>(K) * static_cast<size_t>(pack_nr));
    const int n_blocks = N / pack_nr;
    for (int ob = n_blocks - 1; ob >= 0; --ob) {
        for (int n = 0; n < pack_nr; ++n) {
            const int col = ob * pack_nr + n;
            std::memcpy(panel.data() + static_cast<size_t>(n) * K,
                    weight + static_cast<size_t>(col) * K,
                    static_cast<size_t>(K));
        }
        pack_int8_vnni(panel.data(), K, pack_nr, K, pack_nr,
                /*transB=*/true, /*interleave_split_halves=*/false,
                weight + static_cast<size_t>(ob) * bytes_per_oblock,
                group_size);
    }
    return true;
}

// ── W4 nibble pack (s4, MXFP4 and NVFP4) ──────────────────────────
// Writes the layout documented in pack.hpp, reading the caller's
// buffer through the same linear-index convention `cvt_s4_to_s8` uses
// (`transB ? n*ldb + k : k*ldb + n`, even index → low nibble).
//
// This is the only place that understands the caller's nibble order;
// everything downstream sees the canonical (k, k+4)-paired, XOR-8
// biased layout, which is why the microkernel needs no `transB`.

// Raw nibble bits (0..15) of logical element (k, n).
inline uint8_t w4_raw_nibble(
        const int8_t *weight, int k, int n, size_t ldb, bool transB) {
    const size_t nib_idx = transB
            ? static_cast<size_t>(n) * ldb + static_cast<size_t>(k)
            : static_cast<size_t>(k) * ldb + static_cast<size_t>(n);
    const uint8_t byte = static_cast<uint8_t>(weight[nib_idx >> 1]);
    return ((nib_idx & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4) & 0x0Fu);
}

// Sign-recovered value in [-8, 7].  Same result as the AOCL backend's
// `extract_4bit_nibble(.., s4)`, as arithmetic so it folds inline.
inline int32_t s4_true_value(uint8_t raw) {
    return (raw & 0x08u) ? (static_cast<int32_t>(raw) - 16)
                         : static_cast<int32_t>(raw);
}

// An f8_e8m0 scale as the f32 exponent field of half its value -- the scale
// the doubled E2M1 decode needs -- so the kernel rebuilds it as `byte << 23`.
// Halves at or below 2^-127 are subnormal in f32 and flush to zero; they
// move a weight by under 2^-123.  NaN has no f32 exponent to give.
inline bool e8m0_halved_exponent(uint8_t e8m0, uint8_t &out) {
    if (e8m0 == zendnnl::common::kE8M0NaN) return false;
    out = e8m0 > 1 ? static_cast<uint8_t>(e8m0 - 1) : 0;
    return true;
}

// An MXFP4 o-block's scale tail: `[G][pack_nr]` halved exponent bytes in
// pack column order (`canon` maps a pack column to its caller column), then
// the shift that keeps the o-block's largest at `e8m0_in_pack_max_exp(G)`.
// False on a NaN scale.
template <typename Canon>
inline bool pack_e8m0_scale_tail(const uint8_t *e8m0_scale, int scale_ld, int G,
        int pack_nr, int n_base, Canon canon, uint8_t *srow) {
    const size_t rows = static_cast<size_t>(G) * pack_nr;
    uint8_t max_exp = 0;
    for (int g = 0; g < G; ++g) {
        const uint8_t *src = e8m0_scale + static_cast<size_t>(g) * scale_ld;
        for (int n = 0; n < pack_nr; ++n) {
            uint8_t &exp = srow[static_cast<size_t>(g) * pack_nr + n];
            if (!e8m0_halved_exponent(src[canon(n_base + n)], exp))
                return false;
            max_exp = std::max(max_exp, exp);
        }
    }
    const uint8_t cap = e8m0_in_pack_max_exp(G);
    const uint8_t shift
            = max_exp > cap ? static_cast<uint8_t>(max_exp - cap) : 0;
    if (shift != 0) {
        for (size_t i = 0; i < rows; ++i) {
            srow[i] = srow[i] > shift ? static_cast<uint8_t>(srow[i] - shift)
                                      : 0;
        }
    }
    srow[rows] = shift;
    return true;
}

// An NVFP4 o-block's scale tail: the f8_e4m3 bytes verbatim in pack column
// order.  E4M3 tops out at 448, so no o-block is lowered and the shift byte
// stays the zero the tail starts as.  False on a NaN scale.
template <typename Canon>
inline bool pack_e4m3_scale_tail(const uint8_t *e4m3_scale, int scale_ld, int G,
        int pack_nr, int n_base, Canon canon, uint8_t *srow) {
    for (int g = 0; g < G; ++g) {
        const uint8_t *src = e4m3_scale + static_cast<size_t>(g) * scale_ld;
        for (int n = 0; n < pack_nr; ++n) {
            const uint8_t byte = src[canon(n_base + n)];
            if (zendnnl::common::is_e4m3_nan(byte)) return false;
            srow[static_cast<size_t>(g) * pack_nr + n] = byte;
        }
    }
    return true;
}

// `Interleave` is the gate/up split-halves semantic of the bf16 and
// int8 packs: output column `2i+0` reads canonical `i`, `2i+1` reads
// `N/2 + i`.  Compensation and in-pack scales are written AFTER the
// permutation so each `[g][v_col]` entry matches the weight stream.
template <bool Interleave, W4CodeKind Code, W4ScaleStore Scales>
inline bool pack_w4_vnni_impl(const int8_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, int group_size, int8_t *packed,
        const uint8_t *scale_bytes, int scale_ld) {
    constexpr W4Format kFmt {Code, Scales};
    static_assert(kFmt == kW4FormatS4 || kFmt == kW4FormatMxfp4
                    || kFmt == kW4FormatNvfp4,
            "pack_w4_vnni_impl: not a W4 format the kernels implement");
    // s4 is stored biased so the kernel recovers the sign with one
    // subtract; E2M1 is stored verbatim because its kernel maps the raw
    // code through a LUT, which needs no bias to undo.
    constexpr uint8_t kStoreBias = (Code == W4CodeKind::kS4) ? 0x08u : 0x00u;
    constexpr bool kComp = (Code == W4CodeKind::kS4);
    const int K_oct = K / kW4Octet;
    const int G = K / group_size;
    const int n_blocks = N / pack_nr;
    const size_t ldb_z = static_cast<size_t>(ldb);
    const int I = N / 2;
    if constexpr (!Interleave) (void)I;
    const auto canon = [I](int col_pack) {
        return Interleave
                ? ((col_pack & 1) ? (I + (col_pack >> 1)) : (col_pack >> 1))
                : col_pack;
    };

    const size_t oct_stride_bytes
            = static_cast<size_t>(pack_nr) * kW4BytesPerOctetCol;
    const size_t weight_bytes_in_oblock
            = static_cast<size_t>(K_oct) * oct_stride_bytes;
    const size_t tail_bytes_in_oblock
            = w4_tail_bytes_per_oblock(K, pack_nr, group_size, kFmt);
    const size_t bytes_per_oblock
            = weight_bytes_in_oblock + tail_bytes_in_oblock;

    for (int o_blk = 0; o_blk < n_blocks; ++o_blk) {
        int8_t *blk_base
                = packed + static_cast<size_t>(o_blk) * bytes_per_oblock;
        const int n_base = o_blk * pack_nr;
        int8_t *tail = blk_base + weight_bytes_in_oblock;
        int32_t *comp_base = reinterpret_cast<int32_t *>(tail);
        // Compensation accumulates across a group's octets, and the
        // in-pack scale rows end in padding, so either must start zeroed.
        std::memset(tail, 0, tail_bytes_in_oblock);

        if constexpr (Scales == W4ScaleStore::kE8M0InPack) {
            if (!pack_e8m0_scale_tail(scale_bytes, scale_ld, G, pack_nr, n_base,
                        canon, reinterpret_cast<uint8_t *>(tail)))
                return false;
        } else if constexpr (Scales == W4ScaleStore::kE4M3InPack) {
            if (!pack_e4m3_scale_tail(scale_bytes, scale_ld, G, pack_nr, n_base,
                        canon, reinterpret_cast<uint8_t *>(tail)))
                return false;
        }

        for (int ko = 0; ko < K_oct; ++ko) {
            const int k_base = ko * kW4Octet;
            // Exact: an octet never straddles a group boundary.
            const int g = k_base / group_size;
            int8_t *oct_base
                    = blk_base + static_cast<size_t>(ko) * oct_stride_bytes;
            int32_t *comp_row = comp_base + static_cast<size_t>(g) * pack_nr;

            for (int n = 0; n < pack_nr; ++n) {
                const int col_canon = canon(n_base + n);
                int8_t *oct_dst = oct_base
                        + static_cast<size_t>(n) * kW4BytesPerOctetCol;
                int32_t csum = 0;
                for (int q = 0; q < kW4BytesPerOctetCol; ++q) {
                    // The (k, k+4) pairing the kernel's AND /
                    // shift+AND unpack relies on.
                    const uint8_t lo_raw = w4_raw_nibble(
                            weight, k_base + q, col_canon, ldb_z, transB);
                    const uint8_t hi_raw
                            = w4_raw_nibble(weight, k_base + kVNNIInt8Quad + q,
                                    col_canon, ldb_z, transB);
                    oct_dst[q] = static_cast<int8_t>((lo_raw ^ kStoreBias)
                            | static_cast<uint8_t>((hi_raw ^ kStoreBias) << 4));
                    if constexpr (kComp) {
                        csum += s4_true_value(lo_raw) + s4_true_value(hi_raw);
                    }
                }
                // Store the complete source-recentering correction, with
                // its sign, so the microkernel can seed each accumulator
                // directly instead of shifting and subtracting per row.
                if constexpr (kComp) comp_row[n] -= csum * 128;
            }
        }
    }
    return true;
}

template <bool Interleave>
inline bool pack_w4_vnni_fmt(const int8_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, int group_size, int8_t *packed, W4Format fmt,
        const uint8_t *scale_bytes, int scale_ld) {
    if (fmt == kW4FormatMxfp4) {
        return pack_w4_vnni_impl<Interleave, W4CodeKind::kE2M1,
                W4ScaleStore::kE8M0InPack>(weight, K, N, ldb, pack_nr, transB,
                group_size, packed, scale_bytes, scale_ld);
    }
    if (fmt == kW4FormatNvfp4) {
        return pack_w4_vnni_impl<Interleave, W4CodeKind::kE2M1,
                W4ScaleStore::kE4M3InPack>(weight, K, N, ldb, pack_nr, transB,
                group_size, packed, scale_bytes, scale_ld);
    }
    return pack_w4_vnni_impl<Interleave, W4CodeKind::kS4,
            W4ScaleStore::kExternal>(
            weight, K, N, ldb, pack_nr, transB, group_size, packed, nullptr, 0);
}

bool pack_w4_vnni(const int8_t *weight, int K, int N, int ldb, int pack_nr,
        bool transB, bool interleave_split_halves, int group_size,
        int8_t *packed, W4Format fmt, const uint8_t *scale_bytes,
        int scale_ld) {
    return interleave_split_halves
            ? pack_w4_vnni_fmt<true>(weight, K, N, ldb, pack_nr, transB,
                      group_size, packed, fmt, scale_bytes, scale_ld)
            : pack_w4_vnni_fmt<false>(weight, K, N, ldb, pack_nr, transB,
                      group_size, packed, fmt, scale_bytes, scale_ld);
}

// Only the formats the kernels implement, with their scales present exactly
// when the layout stores them.
inline bool w4_format_args_valid(
        W4Format fmt, int N, const uint8_t *scale_bytes, int scale_ld) {
    if (fmt == kW4FormatS4) return true;
    return (fmt == kW4FormatMxfp4 || fmt == kW4FormatNvfp4)
            && scale_bytes != nullptr && scale_ld >= N;
}

// Shape gate shared by every W4 entry point.  The extra requirement
// over the common pack checks is a positive `group_size` that is a
// multiple of the octet and divides K.
inline bool w4_group_valid(int K, int group_size) {
    return group_size > 0 && (group_size % kW4Octet) == 0
            && (K % group_size) == 0;
}

// Separate singleton from the BF16 pack — different LRU instance
// so int8 entries cannot drift into a bf16 lookup and vice-versa
// even if the cache-key marker logic ever regressed.  Type stays
// `void *` so both caches share the same `lru_cache_t` template
// instantiation — the per-pack getter casts on input / output.
lru_cache_t<Key_matmul, void *> &pack_cache_singleton_int8() {
    static lru_cache_t<Key_matmul, void *> pack_cache(
            std::numeric_limits<uint32_t>::max());
    return pack_cache;
}
std::mutex &pack_mutex_singleton_int8() {
    static std::mutex pack_mutex;
    return pack_mutex;
}

// Separate singleton from the BF16 / INT8 packs.  The explicit entry type
// distinguishes an LRU-owned out-of-place buffer from an in-place image in
// caller storage, which the cache must never free.
lru_cache_t<Key_matmul, F16PackCacheEntry> &pack_cache_singleton_f16() {
    static lru_cache_t<Key_matmul, F16PackCacheEntry> pack_cache(
            std::numeric_limits<uint32_t>::max());
    return pack_cache;
}
std::mutex &pack_mutex_singleton_f16() {
    static std::mutex pack_mutex;
    return pack_mutex;
}

// Separate singleton from the other packs: for the same
// (K, N, pack_nr) the W4 slab has a different length, so an aliased
// lookup would hand the kernel a buffer of the wrong size.
lru_cache_t<Key_matmul, void *> &pack_cache_singleton_w4() {
    static lru_cache_t<Key_matmul, void *> pack_cache(
            std::numeric_limits<uint32_t>::max());
    return pack_cache;
}
std::mutex &pack_mutex_singleton_w4() {
    static std::mutex pack_mutex;
    return pack_mutex;
}

} // namespace

status_t get_or_pack_weight_bf16(const bfloat16_t *weight, int K, int N,
        int ldb, int pack_nr, bool transB, bool interleave_split_halves,
        const bfloat16_t **out_packed, bool *was_hit_out, bool disable_cache,
        bool in_place, size_t wei_buffer_capacity_bytes) {

    if (was_hit_out != nullptr) *was_hit_out = false;

    if (weight == nullptr || K <= 0 || N <= 0
            || (pack_nr != kNRMin && pack_nr != kNRMax) || (N % pack_nr) != 0
            || ldb <= 0 || out_packed == nullptr) {
        log_error(
                "custom_kernel pack: invalid arg "
                "(weight, K, N, ldb must be valid; pack_nr in {",
                kNRMin, ",", kNRMax, "}; N %% pack_nr == 0)");
        return status_t::failure;
    }
    // Interleaved-split-halves only valid when N is even (the
    // permutation pairs `(2i, 2i+1)` over `[0, N)`).  Pack_nr is
    // already a power of two divisor of N so this just covers the
    // theoretical case N=2 × odd.
    if (interleave_split_halves && (N & 1)) {
        log_error(
                "custom_kernel pack: interleave_split_halves requires "
                "even N (got N=",
                N, ")");
        return status_t::failure;
    }
    // Caller stride sanity: must accommodate the LOGICAL layout the
    // pack reads with — N for [K,N], K for [N,K].  Catches a stride
    // that's smaller than the inner row, which would make the pack
    // alias adjacent rows silently.
    const int min_ldb = transB ? K : N;
    if (ldb < min_ldb) {
        log_error("custom_kernel pack: ldb=", ldb,
                " smaller than minimum row stride (",
                transB ? "K=" : "N=", min_ldb,
                " for transB=", (transB ? "true" : "false"), ")");
        return status_t::failure;
    }

    // Pack-buffer size + alignment computation — used by both the
    // disable-cache branch immediately below and the cache-miss
    // branch further down.  Hoisted so the two paths produce
    // physically identical allocations (same alignment, same size,
    // same VNNI K-pair padding).  `K_pair = (K + 1) / 2` matches the
    // odd-K pad-by-zero contract documented at file head.
    const int K_pair = (K + 1) / 2;
    const size_t bytes = static_cast<size_t>(N / pack_nr) * K_pair * pack_nr
            * kVNNIPair * sizeof(bfloat16_t);
    const size_t alignment = 64;
    const size_t bytes_aligned = (bytes + alignment - 1) & ~(alignment - 1);

    // Cached once on first entry; zero cost per call when API log level
    // is below verbose.  These HIT / MISS / NOCACHE lines fire per-
    // expert and can also be amplified inside OMP regions, so they are
    // gated on the verbose level (`ZENDNNL_API_LOG_LEVEL=4`) — info
    // level (3) stays clean and shows only the consolidated
    // `[GRP_MATMUL.PREPACK]` line emitted from the prepack module.
    // Hoisted above the disable-cache branch (was previously declared
    // inside the cache-path immediately before `find_key`) so both
    // pack routes share the same log-gate without re-querying
    // `apilog_verbose_enabled()` twice per call.  The
    // `static const bool` pattern still lets the compiler treat the
    // log-message construction as dead code in the disabled case.
    static const bool s_pack_log = apilog_verbose_enabled();

    // ── Disable-cache (caller-owned) branch ──────────────────────────
    // Library-wide `ZENDNNL_MATMUL_WEIGHT_CACHE != 1` mode.  The
    // dispatcher (`custom_kernel/dispatch.cpp::prepare_for_call`)
    // walks the active experts and forwards `disable_cache=true` here
    // when the toggle is off; the prepack-side warmer short-circuits
    // earlier so it never reaches this path.
    //
    // Skip the LRU singleton entirely (no `find_key`, no `add`, no
    // mutex acquisition) and always allocate + pack into a fresh
    // 64-byte-aligned buffer.  Lifetime is CALLER-OWNED: the
    // dispatcher records the raw pointer in
    // `CallContext::owned_packed_ptrs[i]` and its destructor
    // (`release_owned_buffers()`) routes the free through
    // `free_owned_packed_weight()` once `dispatch_tile()` has finished
    // consuming it.  This keeps the CK kernel math available under a
    // weight-pointer-churning framework while paying a per-call pack
    // cost (no inter-call amortisation).  `was_hit_out` is forced
    // false above — the pack always runs in this mode.
    //
    // The mutex is intentionally NOT held here: the LRU is not
    // touched, the user weight buffer is read-only, and the freshly
    // allocated destination is private to this call.  Two threads
    // packing the same (weight_ptr, K, N, ...) tuple concurrently
    // would each get their own caller-owned buffer with identical
    // contents — that's the expected semantic when caching is off.
    if (disable_cache) {
        if (s_pack_log) {
            apilog_verbose("[GRP_MATMUL.PACK NOCACHE] weight=",
                    static_cast<const void *>(weight), " K=", K, " N=", N,
                    " ldb=", ldb, " transB=", (transB ? 1 : 0),
                    " interleave=", (interleave_split_halves ? 1 : 0),
                    " pack_nr=", pack_nr);
        }
        void *raw = zendnnl_aligned_alloc(alignment, bytes_aligned);
        if (raw == nullptr) {
            log_error(
                    "custom_kernel pack (disable_cache): aligned_alloc "
                    "failed for ",
                    bytes_aligned, " bytes");
            return status_t::failure;
        }
        if (pack_bf16_from_source(weight, K, N, ldb, pack_nr, transB,
                    interleave_split_halves, static_cast<bfloat16_t *>(raw))
                != status_t::success) {
            zendnnl_aligned_free(raw);
            return status_t::failure;
        }
        *out_packed = static_cast<const bfloat16_t *>(raw);
        return status_t::success;
    }

    // Canonical Key_matmul / lru_cache_t pair — same pattern AOCL DLP
    // and oneDNN reorder paths use.  `extra_input_hash` carries the
    // pack-width discriminator AND the transB flag so different NR or
    // layout variants of the same weight pointer do not alias.  See
    // the `pack_cache_singleton()` doc-block above for RSS bounds,
    // eviction rationale, and the weight-rotating-workload failure
    // mode.
    //
    // ldb is folded into Key_matmul::ldb (not into extra_input_hash) so
    // the equality operator distinguishes packs built from different
    // strides over the same `(weight_ptr, K, N, transB)` tuple.  The
    // packed VNNI layout is shape-only (same shape for any ldb), but
    // the SOURCE access pattern depends on ldb — packing the same
    // pointer at two different strides produces two physically different
    // packed buffers.  Without ldb in the key, a caller that re-uses the
    // same weight_ptr with a different ldb (e.g., a sliced view, padded-
    // vs-tight stride, or a re-padded reallocation at the same address)
    // would silently get the first-seen pack, producing wrong rows in
    // the GEMM result.  Including ldb is correctness-critical even if it
    // costs an extra cache entry on the rare callers that legitimately
    // pack the same pointer at multiple strides.
    auto &pack_cache = pack_cache_singleton();

    // Mark the cache slot as belonging to the custom BF16 microkernel
    // (so it doesn't collide with any existing cache that uses the
    // same `Key_matmul`); fold pack_nr, transB, and the split-halves
    // interleave flag into the discriminator.
    //
    // Bit layout of `kCustomKernelAlgoMarker = 0xC0DE0000`:
    //
    //   nibble [28..31] = 0xC = 1100  → bits 30, 31 set
    //   nibble [24..27] = 0x0 = 0000  → all CLEAR (variant-bit zone)
    //   nibble [20..23] = 0xD = 1101  → bits 20, 22, 23 set
    //   nibble [16..19] = 0xE = 1110  → bits 17, 18, 19 set
    //   nibble [ 0..15] = 0x0000      → all CLEAR (variant-bit zone)
    //
    // Variant bits MUST be picked from the CLEAR positions, otherwise
    // an `ALGO_MARKER | flag` OR is a no-op and the cache key fails to
    // distinguish flag-on vs flag-off entries — silently aliasing
    // different physical pack layouts onto the same LRU slot.
    //
    //   * Bit 16 (0x00010000)  — transB flag.  Inside the [16..19]
    //                            nibble but bit 16 itself is clear
    //                            (nibble 0xE = 1110 has LSB clear).
    //   * Bit 24 (0x01000000)  — interleave_split_halves flag.  Picked
    //                            from the all-clear nibble [24..27] so
    //                            future variant bits have a contiguous
    //                            home that's structurally safe.
    //                            Distinguishes packs built with the
    //                            silu/gelu interleave permutation from
    //                            ordinary swiglu_oai_mul / none packs
    //                            of the same weight ptr.  Without
    //                            this bit, switching activation kinds
    //                            mid-process on the same weight
    //                            pointer would silently serve the
    //                            wrong layout from cache.
    //
    // Bit 17 was the previous (buggy) choice for the interleave
    // marker — it's SET in `kCustomKernelAlgoMarker`'s 0xE nibble, so
    // `kCustomKernelAlgoMarker | kInterleaveSplitMarker` was a no-op
    // and interleaved packs aliased non-interleaved packs on the same
    // weight pointer (caught in Copilot review, see commit log).
    // The compile-time check below catches any future regression.
    static constexpr uint32_t kCustomKernelAlgoMarker = 0xC0DE0000U;
    static constexpr uint32_t kTransBMarker = 0x00010000U;
    static constexpr uint32_t kInterleaveSplitMarker = 0x01000000U;
    // Compile-time invariant: every variant flag must be in a CLEAR
    // bit of `kCustomKernelAlgoMarker` so the OR actually flips the
    // cache key.  Catches any future flag bit that slips into a set
    // position.
    static_assert((kCustomKernelAlgoMarker & kTransBMarker) == 0u,
            "kTransBMarker collides with kCustomKernelAlgoMarker — pick "
            "a clear bit (positions 0-15, 16, 21, or 24-29).");
    static_assert((kCustomKernelAlgoMarker & kInterleaveSplitMarker) == 0u,
            "kInterleaveSplitMarker collides with kCustomKernelAlgoMarker — "
            "pick a clear bit (positions 0-15, 16, 21, or 24-29).");
    const uint32_t variant_bits = static_cast<uint32_t>(pack_nr)
            | (transB ? kTransBMarker : 0u)
            | (interleave_split_halves ? kInterleaveSplitMarker : 0u);
    const size_t extra_hash
            = static_cast<size_t>(kCustomKernelAlgoMarker | variant_bits);
    Key_matmul key(weight, static_cast<unsigned>(N), static_cast<unsigned>(K),
            extra_hash);
    // Fold the caller's row stride into the key so packs built at
    // different strides for the same (weight_ptr, K, N, transB) do not
    // alias.  See the doc-block above for the silent-corruption
    // rationale.
    key.ldb = static_cast<unsigned>(ldb);

    auto serve_cached = [&](const Bf16PackCacheEntry &cached) {
        // The explicit in-place marker means the pack lives in the caller's
        // `weight` buffer. Otherwise `packed_owner` owns the out-of-place pack.
        *out_packed = cached.in_place
                ? weight
                : static_cast<const bfloat16_t *>(cached.packed_owner.get());
        if (was_hit_out != nullptr) *was_hit_out = true;
    };

    // `s_pack_log` is hoisted above the disable-cache branch — shared
    // by both pack routes (NOCACHE / HIT / MISS) so we never query
    // `apilog_verbose_enabled()` twice per call.
    auto log_hit = [&]() {
        // Include the full cache key on the HIT line so a model-level
        // log shows exactly which (weight_ptr, K, N, ldb, transB,
        // pack_nr) tuple is being served.  Under the assumption "a fixed
        // model reuses weights across calls" the weight_ptr field
        // should stabilise to a small set of values (= num_experts ×
        // num_weights_per_expert).  If an E2E run shows this pointer
        // cycling through new values on every decode step, the
        // framework is reallocating weights → cache churn is root-caused
        // to weight-lifecycle, not to anything the dispatcher can fix.
        if (s_pack_log) {
            apilog_verbose("[GRP_MATMUL.PACK HIT] weight=",
                    static_cast<const void *>(weight), " K=", K, " N=", N,
                    " ldb=", ldb, " transB=", (transB ? 1 : 0),
                    " interleave=", (interleave_split_halves ? 1 : 0),
                    " pack_nr=", pack_nr);
        }
    };

    auto log_miss = [&]() {
        // Same rationale as the HIT path above — the full key (weight_ptr,
        // K, N, ldb, transB, pack_nr) is on the line so the user can see
        // *which* dimension is rotating.  In a stable-weight workload each
        // unique key should appear in a MISS line exactly once; recurring
        // MISSes for the same (K, N, ldb, transB, pack_nr) with only
        // weight_ptr cycling indicate weight-pointer churn.
        if (s_pack_log) {
            apilog_verbose("[GRP_MATMUL.PACK MISS] weight=",
                    static_cast<const void *>(weight), " K=", K, " N=", N,
                    " ldb=", ldb, " transB=", (transB ? 1 : 0),
                    " interleave=", (interleave_split_halves ? 1 : 0),
                    " pack_nr=", pack_nr);
        }
    };

    if (in_place) {
        // In-place mutation rewrites the caller's weight buffer, so both this
        // path and the out-of-place miss below hold the family mutex.
        std::lock_guard<std::mutex> lock(pack_mutex_singleton());

        if (Bf16PackCacheEntry cached; pack_cache.try_get(key, cached)) {
            serve_cached(cached);
            log_hit();
            return status_t::success;
        }

        log_miss();
        // In-place (WEIGHT_CACHE=2): when the packed layout is byte-for-byte
        // the same size as the raw weight (bf16 even-K: `bytes == K*N*2`),
        // write the pack back into the caller's buffer and cache an
        // `in_place` entry.  Saves one packed buffer per weight.  We pack
        // into a transient temp first (the pack permutes the source, so it
        // cannot run safely directly over its own input) then memcpy into
        // `weight`.
        // Falls through to the out-of-place path only on a size mismatch
        // (e.g. odd K, where the VNNI K-pair pad makes the pack larger).
        //
        // Alignment is intentionally NOT a precondition.  The in-place path
        // hands the caller's own `weight` buffer to the kernel as the packed
        // stream, and that buffer is not guaranteed 64-byte aligned — so the
        // bf16 microkernel reads the B-stream with the UNALIGNED
        // `_mm512_loadu_si512` (vmovdqu64).  On AVX-512 CPUs that load is as
        // fast as the aligned form when the address happens to be aligned
        // (out-of-place packs, which still come from zendnnl_aligned_alloc(64));
        // a non-64-aligned in-place base only pays a cache-line split-load
        // cost.  We accept that to capture the memory saving on every
        // bf16/even-K weight regardless of how the framework allocated it.
        const size_t plain_bytes = static_cast<size_t>(K)
                * static_cast<size_t>(N) * sizeof(bfloat16_t);
        // In-place write-back memcpy's K*N CONTIGUOUS elements back into
        // `weight`, which is only correct when the raw weight is contiguous:
        // leading dim == the minor dim (K for transB, else N).  A strided/tiled
        // view (ldb > min) would have its padding / adjacent rows clobbered, so
        // it must stay out-of-place.  Same contiguity rule the AOCL WC=2 path
        // uses.
        const bool inplace_layout_ok = (ldb == (transB ? K : N));
        // Same rule the AOCL reorder uses (`wei_inplace_fits`,
        // lowoha_common.hpp), fed by this backend's own size query: DLP asks
        // `aocl_get_reorder_buf_size_*`, CK asks `packed_weight_size_*`.
        // Keeping ONE predicate means a caller-declared buffer capacity unlocks
        // in-place identically on both paths, and neither has to understand the
        // other's layout -- the write-back copies the packed image verbatim.
        //
        // A buffer already holding an image is never rewritten a second time:
        // the new layout goes out of place, built from the rebuilt raw weight,
        // so the image the existing `in_place` entry serves stays valid.
        InPlaceImage existing;
        const bool can_in_place = !find_in_place_image(weight, existing)
                && inplace_layout_ok
                && wei_inplace_fits(
                        bytes, bytes, plain_bytes, wei_buffer_capacity_bytes);
        if (can_in_place) {
            void *tmp = zendnnl_aligned_alloc(alignment, bytes_aligned);
            if (tmp != nullptr) {
                pack_bf16_vnni(weight, K, N, ldb, pack_nr, transB,
                        interleave_split_halves,
                        static_cast<bfloat16_t *>(tmp));
                // const_cast write-back: `weight` is declared const because
                // the DEFAULT (out-of-place) path only reads it, and the public
                // grouped API hands weights through as `const void *` — so the
                // cast must happen at some boundary; this is it.  It is
                // well-defined here: the in-place path is reached ONLY under
                // WEIGHT_CACHE=2, which is the caller's explicit opt-in that the
                // weight buffer is MUTABLE single-consumer storage (a framework
                // weight tensor on the heap, never a genuinely const-qualified
                // object — writing through a cast to such an object would be
                // UB).  This mirrors the established AOCL in-place reorder path
                // (aocl_kernel.cpp), which const_casts the same caller weight
                // pointer under the identical WC=2 contract.
                weight_rewrite_guard rewrite_guard;
                std::memcpy(const_cast<bfloat16_t *>(weight), tmp, bytes);
                zendnnl_aligned_free(tmp);
                pack_cache.add(key,
                        Bf16PackCacheEntry {/*packed_owner=*/ {},
                                /*in_place=*/true});
                record_in_place_image(weight,
                        InPlaceImage {K, N, ldb, pack_nr, transB,
                                interleave_split_halves, bytes,
                                InPlaceImageFamily::kBf16});
                *out_packed = weight;
                return status_t::success;
            }
            // Interim aligned_alloc failed.  Do NOT fail the whole call: fall
            // through to the out-of-place cache path below (allocate a fresh
            // packed buffer and cache it) so WEIGHT_CACHE=2 is no less robust
            // than WC=1/0.  This mirrors the AOCL in-place reorder fallback
            // (aocl_kernel.cpp).  The caller's `weight` buffer is left
            // UNMUTATED, so no `in_place` entry is cached — the
            // out-of-place buffer becomes the pack.
            log_error(
                    "custom_kernel pack (in-place): interim aligned_alloc "
                    "failed for ",
                    bytes_aligned, " bytes; falling back to out-of-place");
        }

        void *raw = zendnnl_aligned_alloc(alignment, bytes_aligned);
        if (raw == nullptr) {
            log_error("custom_kernel pack: aligned_alloc failed for ",
                    bytes_aligned, " bytes");
            return status_t::failure;
        }
        if (pack_bf16_from_source(weight, K, N, ldb, pack_nr, transB,
                    interleave_split_halves, static_cast<bfloat16_t *>(raw))
                != status_t::success) {
            zendnnl_aligned_free(raw);
            return status_t::failure;
        }
        std::shared_ptr<void> packed_owner(raw, aligned_pack_deleter {});
        pack_cache.add(
                key, Bf16PackCacheEntry {packed_owner, /*in_place=*/false});
        *out_packed = static_cast<const bfloat16_t *>(raw);
        return status_t::success;
    }

    {
        std::lock_guard<std::mutex> lock(pack_mutex_singleton());

        if (Bf16PackCacheEntry cached; pack_cache.try_get(key, cached)) {
            serve_cached(cached);
            log_hit();
            return status_t::success;
        }

        // Miss — out-of-place packing reads the caller's raw weight buffer, so
        // it must synchronize with the in-place path that can rewrite the same
        // buffer under WC=2.
        log_miss();
        // `bytes_aligned` + `alignment` are hoisted above the disable-cache
        // branch so cached and caller-owned packs use identical allocations.
        void *raw = zendnnl_aligned_alloc(alignment, bytes_aligned);
        if (raw == nullptr) {
            log_error("custom_kernel pack: aligned_alloc failed for ",
                    bytes_aligned, " bytes");
            return status_t::failure;
        }

        if (pack_bf16_from_source(weight, K, N, ldb, pack_nr, transB,
                    interleave_split_halves, static_cast<bfloat16_t *>(raw))
                != status_t::success) {
            zendnnl_aligned_free(raw);
            return status_t::failure;
        }
        std::shared_ptr<void> packed_owner(raw, aligned_pack_deleter {});
        pack_cache.add(
                key, Bf16PackCacheEntry {packed_owner, /*in_place=*/false});
        *out_packed = static_cast<const bfloat16_t *>(raw);
        return status_t::success;
    }
}

bool weight_packed_in_place(const void *weight) {
    InPlaceImage unused;
    return weight != nullptr && find_in_place_image(weight, unused);
}

bool any_weight_packed_in_place() {
    return g_in_place_image_count.load(std::memory_order_acquire) != 0;
}

bool any_weight_packed_in_place(
        const std::vector<const void *> &weight, const std::vector<int> &M) {
    if (g_in_place_image_count.load(std::memory_order_acquire) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(in_place_images_mutex());
    for (size_t i = 0; i < weight.size() && i < M.size(); ++i) {
        if (M[i] > 0
                && image_containing_locked(weight[i], nullptr) != nullptr) {
            return true;
        }
    }
    return false;
}

// ── Caller-owned packed-weight release ───────────────────────────
// Companion to `get_or_pack_weight_bf16(..., disable_cache=true)`.
// The disable-cache branch above allocates via `std::aligned_alloc`
// and returns the raw pointer without inserting into the LRU; this
// helper free()s the same buffer.  Safe with `nullptr` so callers
// can iterate `owned_packed_ptrs[kMaxExperts]` unconditionally.
//
// MUST NOT be called on cache-served pointers (`disable_cache=false`
// path) — those are owned by the LRU singleton and freed by
// `clear_custom_kernel_pack_cache_bf16()`.  The CallContext in
// `dispatch.hpp` is the single authority on which array (`packed_ptrs`
// vs `owned_packed_ptrs`) carries cache-served vs caller-owned
// pointers, so application code never has to make this distinction
// itself.
void free_owned_packed_weight(const bfloat16_t *packed) {
    if (packed == nullptr) return;
    zendnnl_aligned_free(const_cast<bfloat16_t *>(packed));
}

// ── FP16 pack get / free / clear (mirror of BF16 trio) ────────────
// Same shape as `get_or_pack_weight_bf16` / `free_owned_packed_weight`
// / `clear_custom_kernel_pack_cache_bf16`.  Differences vs the bf16
// sibling are isolated and tagged below:
//   * Cache singleton + mutex: SEPARATE instances
//     (`pack_cache_singleton_f16` / `pack_mutex_singleton_f16`).
//   * Cache-key marker: `kCustomKernelF16Marker` instead of
//     `kCustomKernelAlgoMarker` so a bf16 / int8 pack and an f16
//     pack for the same `(weight, K, N, ldb, transB, pack_nr)` tuple
//     occupy disjoint LRU entries.
//   * Buffer footprint: `O/pack_nr * K * pack_nr * sizeof(float16_t)`
//     bytes — plain (non-K-interleaved) FP16 slab, no compensation
//     row and no odd-K pad.  See `pack_f16_simple_impl` above for
//     the layout contract.
//
// Eviction, alignment, log gating, and disable-cache behaviour are
// identical to the bf16 sibling; the comments there apply verbatim
// here and are not duplicated.
status_t get_or_pack_weight_f16(const float16_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, bool interleave_split_halves,
        const float16_t **out_packed, bool *was_hit_out, bool disable_cache,
        bool in_place, size_t wei_buffer_capacity_bytes) {

    if (was_hit_out != nullptr) *was_hit_out = false;

    if (weight == nullptr || K <= 0 || N <= 0
            || (pack_nr != kNRMin && pack_nr != kNRMax) || (N % pack_nr) != 0
            || ldb <= 0 || out_packed == nullptr) {
        log_error(
                "custom_kernel pack f16: invalid arg "
                "(weight, K, N, ldb must be valid; pack_nr in {",
                kNRMin, ",", kNRMax, "}; N %% pack_nr == 0)");
        return status_t::failure;
    }
    if (interleave_split_halves && (N & 1)) {
        log_error(
                "custom_kernel pack f16: interleave_split_halves "
                "requires even N (got N=",
                N, ")");
        return status_t::failure;
    }
    const int min_ldb = transB ? K : N;
    if (ldb < min_ldb) {
        log_error("custom_kernel pack f16: ldb=", ldb,
                " smaller than minimum row stride (",
                transB ? "K=" : "N=", min_ldb,
                " for transB=", (transB ? "true" : "false"), ")");
        return status_t::failure;
    }

    // Buffer size: plain FP16 slab, no K-pair pad / compensation row.
    const size_t bytes = static_cast<size_t>(N / pack_nr) * K * pack_nr
            * sizeof(float16_t);
    const size_t alignment = 64;
    const size_t bytes_aligned = (bytes + alignment - 1) & ~(alignment - 1);

    static const bool s_pack_log = apilog_verbose_enabled();

    if (disable_cache) {
        if (s_pack_log) {
            apilog_verbose("[GRP_MATMUL.PACK NOCACHE F16] weight=", weight,
                    " K=", K, " N=", N, " ldb=", ldb,
                    " transB=", (transB ? 1 : 0),
                    " interleave=", (interleave_split_halves ? 1 : 0),
                    " pack_nr=", pack_nr);
        }
        void *raw = zendnnl_aligned_alloc(alignment, bytes_aligned);
        if (raw == nullptr) {
            log_error(
                    "custom_kernel pack f16 (disable_cache): aligned_alloc "
                    "failed for ",
                    bytes_aligned, " bytes");
            return status_t::failure;
        }
        if (pack_f16_from_source(weight, K, N, ldb, pack_nr, transB,
                    interleave_split_halves, static_cast<float16_t *>(raw))
                != status_t::success) {
            zendnnl_aligned_free(raw);
            return status_t::failure;
        }
        *out_packed = static_cast<const float16_t *>(raw);
        return status_t::success;
    }

    auto &pack_cache = pack_cache_singleton_f16();

    // Cache-key marker for the FP16 family.  `0xC0DE4000` is the bf16
    // marker `0xC0DE0000` with bit 14 set; bit 14 is in the low all-
    // clear nibble of the bf16 marker, distinct from the int8 marker
    // (`0xC0DE8000`, bit 15), and clear of every variant bit
    // (pack_nr ≤ 64 → bits 0..6; transB → bit 16; interleave → bit 24),
    // so the three families never alias on the same weight pointer.
    static constexpr uint32_t kCustomKernelF16Marker = 0xC0DE4000U;
    static constexpr uint32_t kTransBMarker = 0x00010000U;
    static constexpr uint32_t kInterleaveSplitMarker = 0x01000000U;
    static_assert((kCustomKernelF16Marker & kTransBMarker) == 0u,
            "kTransBMarker collides with kCustomKernelF16Marker — pick "
            "a clear bit.");
    static_assert((kCustomKernelF16Marker & kInterleaveSplitMarker) == 0u,
            "kInterleaveSplitMarker collides with kCustomKernelF16Marker — "
            "pick a clear bit.");
    static constexpr uint32_t kCustomKernelAlgoMarkerBF16 = 0xC0DE0000U;
    static constexpr uint32_t kCustomKernelInt8MarkerCmp = 0xC0DE8000U;
    static_assert(kCustomKernelF16Marker != kCustomKernelAlgoMarkerBF16
                    && kCustomKernelF16Marker != kCustomKernelInt8MarkerCmp,
            "FP16 cache-key marker must differ from BF16 and INT8 markers "
            "so the three pack families never alias.");
    const uint32_t variant_bits = static_cast<uint32_t>(pack_nr)
            | (transB ? kTransBMarker : 0u)
            | (interleave_split_halves ? kInterleaveSplitMarker : 0u);
    const size_t extra_hash
            = static_cast<size_t>(kCustomKernelF16Marker | variant_bits);
    Key_matmul key(weight, static_cast<unsigned>(N), static_cast<unsigned>(K),
            extra_hash);
    key.ldb = static_cast<unsigned>(ldb);

    auto serve_cached = [&](const F16PackCacheEntry &cached) {
        *out_packed = cached.in_place
                ? weight
                : static_cast<const float16_t *>(cached.packed_owner.get());
        if (was_hit_out != nullptr) *was_hit_out = true;
    };
    auto log_hit = [&]() {
        if (s_pack_log) {
            apilog_verbose("[GRP_MATMUL.PACK HIT F16] weight=", weight,
                    " K=", K, " N=", N, " ldb=", ldb,
                    " transB=", (transB ? 1 : 0),
                    " interleave=", (interleave_split_halves ? 1 : 0),
                    " pack_nr=", pack_nr);
        }
    };
    auto log_miss = [&]() {
        if (s_pack_log) {
            apilog_verbose("[GRP_MATMUL.PACK MISS F16] weight=", weight,
                    " K=", K, " N=", N, " ldb=", ldb,
                    " transB=", (transB ? 1 : 0),
                    " interleave=", (interleave_split_halves ? 1 : 0),
                    " pack_nr=", pack_nr);
        }
    };

    if (in_place) {
        std::lock_guard<std::mutex> lock(pack_mutex_singleton_f16());
        if (F16PackCacheEntry cached; pack_cache.try_get(key, cached)) {
            serve_cached(cached);
            log_hit();
            return status_t::success;
        }

        log_miss();
        const size_t plain_bytes = static_cast<size_t>(K)
                * static_cast<size_t>(N) * sizeof(float16_t);
        const bool inplace_layout_ok = (ldb == (transB ? K : N));
        InPlaceImage existing;
        const bool can_in_place = !find_in_place_image(weight, existing)
                && inplace_layout_ok
                && wei_inplace_fits(
                        bytes, bytes, plain_bytes, wei_buffer_capacity_bytes);
        if (can_in_place) {
            void *tmp = zendnnl_aligned_alloc(alignment, bytes_aligned);
            if (tmp != nullptr) {
                pack_f16_simple(weight, K, N, ldb, pack_nr, transB,
                        interleave_split_halves, static_cast<float16_t *>(tmp));
                weight_rewrite_guard rewrite_guard;
                std::memcpy(const_cast<float16_t *>(weight), tmp, bytes);
                zendnnl_aligned_free(tmp);
                pack_cache.add(key,
                        F16PackCacheEntry {/*packed_owner=*/ {},
                                /*in_place=*/true});
                record_in_place_image(weight,
                        InPlaceImage {K, N, ldb, pack_nr, transB,
                                interleave_split_halves, bytes,
                                InPlaceImageFamily::kF16});
                *out_packed = weight;
                return status_t::success;
            }
            log_error(
                    "custom_kernel pack f16 (in-place): interim "
                    "aligned_alloc failed for ",
                    bytes_aligned, " bytes; falling back to out-of-place");
        }

        void *raw = zendnnl_aligned_alloc(alignment, bytes_aligned);
        if (raw == nullptr) {
            log_error("custom_kernel pack f16: aligned_alloc failed for ",
                    bytes_aligned, " bytes");
            return status_t::failure;
        }
        if (pack_f16_from_source(weight, K, N, ldb, pack_nr, transB,
                    interleave_split_halves, static_cast<float16_t *>(raw))
                != status_t::success) {
            zendnnl_aligned_free(raw);
            return status_t::failure;
        }
        std::shared_ptr<void> packed_owner(raw, aligned_pack_deleter {});
        pack_cache.add(
                key, F16PackCacheEntry {packed_owner, /*in_place=*/false});
        *out_packed = static_cast<const float16_t *>(raw);
        return status_t::success;
    }

    {
        std::lock_guard<std::mutex> lock(pack_mutex_singleton_f16());
        if (F16PackCacheEntry cached; pack_cache.try_get(key, cached)) {
            serve_cached(cached);
            log_hit();
            return status_t::success;
        }

        log_miss();
        void *raw = zendnnl_aligned_alloc(alignment, bytes_aligned);
        if (raw == nullptr) {
            log_error("custom_kernel pack f16: aligned_alloc failed for ",
                    bytes_aligned, " bytes");
            return status_t::failure;
        }
        if (pack_f16_from_source(weight, K, N, ldb, pack_nr, transB,
                    interleave_split_halves, static_cast<float16_t *>(raw))
                != status_t::success) {
            zendnnl_aligned_free(raw);
            return status_t::failure;
        }
        std::shared_ptr<void> packed_owner(raw, aligned_pack_deleter {});
        pack_cache.add(
                key, F16PackCacheEntry {packed_owner, /*in_place=*/false});
        *out_packed = static_cast<const float16_t *>(raw);
        return status_t::success;
    }
}

void free_owned_packed_weight_f16(const float16_t *packed) {
    if (packed == nullptr) return;
    zendnnl_aligned_free(const_cast<float16_t *>(packed));
}

void clear_custom_kernel_pack_cache_f16() {
    std::lock_guard<std::mutex> lock(pack_mutex_singleton_f16());
    auto &pack_cache = pack_cache_singleton_f16();
    pack_cache.clear();
    clear_in_place_images(InPlaceImageFamily::kF16);
    static const bool s_pack_log = apilog_verbose_enabled();
    if (s_pack_log) {
        apilog_verbose("[GRP_MATMUL.PACK cleared F16] Pack cache cleared");
    }
}

// See pack.hpp for the quiescent-window safety contract.  The
// implementation calls `lru_cache_t::clear()` through the LRU's internal
// mutex.  The outer family mutex serializes the clear against every
// insert, but dispatch still reads cached pointers without it, so no
// concurrent custom-kernel user may be holding cached pointers while a
// clear runs.  With that caller guarantee, clear is safe even though the
// cache's eviction-disabled UINT32_MAX capacity is never lowered.
//
// `lru_cache_t::clear()` walks the map and `std::free()`s every
// pointer regardless of the capacity setting — the right primitive
// for this use case.  Previously this function attempted a two-
// step `set_capacity(0)` + `set_capacity(MAX)` toggle, but the
// parametrised `evict(n)` invoked by `set_capacity` has a size_t
// underflow when `capacity_ == 0` (the loop condition
// `size > capacity_ - n` wraps to `size > UINT_MAX - n + 1` and is
// therefore always false), so the old form silently left every
// entry in place.  Using `clear()` directly sidesteps the bug.
void clear_custom_kernel_pack_cache_bf16() {
    std::lock_guard<std::mutex> lock(pack_mutex_singleton());
    auto &pack_cache = pack_cache_singleton();
    pack_cache.clear();
    clear_in_place_images(InPlaceImageFamily::kBf16);
    // Rare event (explicit cache clear); still gated for consistency
    // with HIT/MISS so all pack-related APILOG lines share the same
    // enable criterion (gated on the verbose level).
    static const bool s_pack_log = apilog_verbose_enabled();
    if (s_pack_log) {
        apilog_verbose("[GRP_MATMUL.PACK cleared] Pack cache cleared");
    }
}

// ── INT8 pack get / free / clear (mirror of BF16 trio) ────────────
// Same shape as `get_or_pack_weight_bf16` / `free_owned_packed_weight`
// / `clear_custom_kernel_pack_cache_bf16`.  Differences vs the bf16
// sibling are isolated and tagged below:
//   * Cache singleton + mutex: SEPARATE instances
//     (`pack_cache_singleton_int8` / `pack_mutex_singleton_int8`).
//   * Cache-key marker: `kCustomKernelInt8Marker` instead of
//     `kCustomKernelAlgoMarker` so a bf16 pack and an int8 pack
//     for the same `(weight, K, N, ldb, transB, pack_nr)` tuple
//     occupy disjoint LRU entries — even though the singletons are
//     also disjoint, this gives a second line of defence in case
//     a future refactor unifies the singletons.
//   * Buffer footprint: `O/pack_nr * (K_quad * pack_nr * 4 +
//     pack_nr * sizeof(int32_t))` bytes — VNNI quad weight slab
//     plus per-column compensation row.  See
//     `pack_int8_vnni_impl` above for the layout contract.
//
// Eviction, alignment, log gating, and disable-cache behaviour
// are identical to the bf16 sibling; the comments there apply
// verbatim here and are not duplicated.
status_t get_or_pack_weight_int8(const int8_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, bool interleave_split_halves,
        const int8_t **out_packed, bool *was_hit_out, bool disable_cache,
        bool in_place, size_t wei_buffer_capacity_bytes, int group_size) {

    if (was_hit_out != nullptr) *was_hit_out = false;

    if (weight == nullptr || K <= 0 || N <= 0
            || (pack_nr != kNRMin && pack_nr != kNRMax) || (N % pack_nr) != 0
            || ldb <= 0 || out_packed == nullptr) {
        log_error(
                "custom_kernel pack int8: invalid arg "
                "(weight, K, N, ldb must be valid; pack_nr in {",
                kNRMin, ",", kNRMax, "}; N %% pack_nr == 0)");
        return status_t::failure;
    }
    if (interleave_split_halves && (N & 1)) {
        log_error(
                "custom_kernel pack int8: interleave_split_halves "
                "requires even N (got N=",
                N, ")");
        return status_t::failure;
    }
    const int min_ldb = transB ? K : N;
    if (ldb < min_ldb) {
        log_error("custom_kernel pack int8: ldb=", ldb,
                " smaller than minimum row stride (",
                transB ? "K=" : "N=", min_ldb,
                " for transB=", (transB ? "true" : "false"), ")");
        return status_t::failure;
    }

    // Buffer size: weight slab + compensation row(s) per o-block.
    // group_size 0 keeps one full-K row. Q8_0 (group_size 32) stores one
    // row per K-group so the kernel can scale each group on its own.
    const int K_quad = (K + kVNNIInt8Quad - 1) / kVNNIInt8Quad;
    const int n_blocks = N / pack_nr;
    const int comp_groups
            = (group_size > 0 && (K % group_size) == 0) ? (K / group_size) : 1;
    const size_t weight_bytes_per_oblock
            = static_cast<size_t>(K_quad) * pack_nr * kVNNIInt8Quad;
    const size_t comp_bytes_per_oblock = static_cast<size_t>(comp_groups)
            * static_cast<size_t>(pack_nr) * sizeof(int32_t);
    const size_t bytes_per_oblock
            = weight_bytes_per_oblock + comp_bytes_per_oblock;
    const size_t bytes = static_cast<size_t>(n_blocks) * bytes_per_oblock;
    const size_t alignment = 64;
    const size_t bytes_aligned = (bytes + alignment - 1) & ~(alignment - 1);

    static const bool s_pack_log = apilog_verbose_enabled();

    if (disable_cache) {
        if (s_pack_log) {
            apilog_verbose("[GRP_MATMUL.PACK NOCACHE INT8] weight=",
                    static_cast<const void *>(weight), " K=", K, " N=", N,
                    " ldb=", ldb, " transB=", (transB ? 1 : 0),
                    " interleave=", (interleave_split_halves ? 1 : 0),
                    " pack_nr=", pack_nr);
        }
        void *raw = zendnnl_aligned_alloc(alignment, bytes_aligned);
        if (raw == nullptr) {
            log_error(
                    "custom_kernel pack int8 (disable_cache): "
                    "aligned_alloc failed for ",
                    bytes_aligned, " bytes");
            return status_t::failure;
        }
        pack_int8_vnni(weight, K, N, ldb, pack_nr, transB,
                interleave_split_halves, static_cast<int8_t *>(raw),
                group_size);
        *out_packed = static_cast<const int8_t *>(raw);
        return status_t::success;
    }

    auto &pack_cache = pack_cache_singleton_int8();

    // Cache-key marker for the INT8 family.  Picked from the same
    // "clear-bit" zone of the previous bf16 marker (0xC0DE0000) to
    // make collision review trivial — the only nibble that differs
    // is the variant zone, here repurposed for an INT8 sentinel.
    // `0xC0DE8000` is 0xC0DE0000 with bit 15 set; bit 15 is in the
    // low all-clear nibble of the bf16 marker so the two markers
    // are distinguishable in any single bit-position comparison and
    // neither marker collides with the variant bits
    // (pack_nr ≤ 64 → bits 0..6; transB → bit 16; interleave →
    // bit 24).
    static constexpr uint32_t kCustomKernelInt8Marker = 0xC0DE8000U;
    static constexpr uint32_t kTransBMarker = 0x00010000U;
    static constexpr uint32_t kInterleaveSplitMarker = 0x01000000U;
    static_assert((kCustomKernelInt8Marker & kTransBMarker) == 0u,
            "kTransBMarker collides with kCustomKernelInt8Marker — pick "
            "a clear bit (positions 0-14, 16, 21, or 24-29).");
    static_assert((kCustomKernelInt8Marker & kInterleaveSplitMarker) == 0u,
            "kInterleaveSplitMarker collides with kCustomKernelInt8Marker "
            "— pick a clear bit (positions 0-14, 16, 21, or 24-29).");
    // Compile-time check that the bf16 and int8 markers cannot alias
    // even if a future refactor merges the LRU singletons.  Any non-
    // zero result means the two pack families could collide on the
    // same `(weight_ptr, K, N, ldb, transB, pack_nr)` tuple.
    static constexpr uint32_t kCustomKernelAlgoMarkerBF16 = 0xC0DE0000U;
    static_assert(kCustomKernelInt8Marker != kCustomKernelAlgoMarkerBF16,
            "INT8 cache-key marker must differ from BF16 marker so the "
            "two pack families never alias.");
    // group_size in bits 8..14. pack_nr uses bits 0..6, so ORing the raw
    // value 32 would alias pack_nr 32.
    const uint32_t variant_bits = static_cast<uint32_t>(pack_nr)
            | (transB ? kTransBMarker : 0u)
            | (interleave_split_halves ? kInterleaveSplitMarker : 0u)
            | ((static_cast<uint32_t>(comp_groups == 1 ? 0 : group_size)
                       & 0x7Fu)
                    << 8);
    const size_t extra_hash
            = static_cast<size_t>(kCustomKernelInt8Marker | variant_bits);
    Key_matmul key(weight, static_cast<unsigned>(N), static_cast<unsigned>(K),
            extra_hash);
    key.ldb = static_cast<unsigned>(ldb);

    auto serve_cached = [&](void *cached_pack) {
        // nullptr is the in-place sentinel: the caller's weight buffer itself
        // holds the packed image.
        *out_packed = (cached_pack != nullptr)
                ? static_cast<const int8_t *>(cached_pack)
                : weight;
        if (was_hit_out != nullptr) *was_hit_out = true;
    };

    auto log_hit = [&]() {
        if (s_pack_log) {
            apilog_verbose("[GRP_MATMUL.PACK HIT INT8] weight=",
                    static_cast<const void *>(weight), " K=", K, " N=", N,
                    " ldb=", ldb, " transB=", (transB ? 1 : 0),
                    " interleave=", (interleave_split_halves ? 1 : 0),
                    " pack_nr=", pack_nr);
        }
    };

    auto log_miss = [&]() {
        if (s_pack_log) {
            apilog_verbose("[GRP_MATMUL.PACK MISS INT8] weight=",
                    static_cast<const void *>(weight), " K=", K, " N=", N,
                    " ldb=", ldb, " transB=", (transB ? 1 : 0),
                    " interleave=", (interleave_split_halves ? 1 : 0),
                    " pack_nr=", pack_nr);
        }
    };

    if (in_place) {
        // In-place mutation rewrites the caller's weight buffer, so both this
        // path and the out-of-place miss below hold the family mutex.
        std::lock_guard<std::mutex> lock(pack_mutex_singleton_int8());

        if (void *cached_pack = nullptr; pack_cache.try_get(key, cached_pack)) {
            serve_cached(cached_pack);
            log_hit();
            return status_t::success;
        }

        log_miss();
        // The int8 pack is larger than N*K because each group carries a
        // compensation row. A caller-declared capacity admits the reverse
        // panel transform below; it uses one bounded thread-local panel,
        // never a second full-weight image.
        const size_t plain_bytes = static_cast<size_t>(K)
                * static_cast<size_t>(N) * sizeof(int8_t);
        const bool inplace_layout_ok = (ldb == (transB ? K : N));
        // The Q8 kernel loads this image with aligned 64-byte reads.
        // A short or strided buffer, and an unaligned one, keep the
        // aligned out-of-place pack below. The GGUF unpack buffer is
        // allocated at this alignment, so that path stays in place.
        const bool weight_aligned
                = (reinterpret_cast<uintptr_t>(weight) & 63u) == 0;
        if (weight_aligned && inplace_layout_ok
                && wei_inplace_fits(
                        bytes, bytes, plain_bytes, wei_buffer_capacity_bytes)) {
            auto *mutable_weight = const_cast<int8_t *>(weight);
            if (pack_int8_vnni_inplace_reverse(mutable_weight, K, N, ldb,
                        pack_nr, transB, interleave_split_halves, group_size,
                        bytes_per_oblock)) {
                pack_cache.add(key, nullptr); // pack lives in `weight`
                record_in_place_image(weight,
                        InPlaceImage {K, N, ldb, pack_nr, transB,
                                interleave_split_halves, bytes,
                                InPlaceImageFamily::kS8});
                *out_packed = weight;
                return status_t::success;
            }
        }

        void *raw = zendnnl_aligned_alloc(alignment, bytes_aligned);
        if (raw == nullptr) {
            log_error("custom_kernel pack int8: aligned_alloc failed for ",
                    bytes_aligned, " bytes");
            return status_t::failure;
        }
        pack_int8_vnni(weight, K, N, ldb, pack_nr, transB,
                interleave_split_halves, static_cast<int8_t *>(raw),
                group_size);
        pack_cache.add(key, raw);
        *out_packed = static_cast<const int8_t *>(raw);
        return status_t::success;
    }

    {
        std::lock_guard<std::mutex> lock(pack_mutex_singleton_int8());

        if (void *cached_pack = nullptr; pack_cache.try_get(key, cached_pack)) {
            serve_cached(cached_pack);
            log_hit();
            return status_t::success;
        }

        log_miss();
        void *raw = zendnnl_aligned_alloc(alignment, bytes_aligned);
        if (raw == nullptr) {
            log_error("custom_kernel pack int8: aligned_alloc failed for ",
                    bytes_aligned, " bytes");
            return status_t::failure;
        }

        pack_int8_vnni(weight, K, N, ldb, pack_nr, transB,
                interleave_split_halves, static_cast<int8_t *>(raw),
                group_size);
        pack_cache.add(key, raw);
        *out_packed = static_cast<const int8_t *>(raw);
        return status_t::success;
    }
}

void free_owned_packed_weight_int8(const int8_t *packed) {
    if (packed == nullptr) return;
    zendnnl_aligned_free(const_cast<int8_t *>(packed));
}

void clear_custom_kernel_pack_cache_int8() {
    std::lock_guard<std::mutex> lock(pack_mutex_singleton_int8());
    auto &pack_cache = pack_cache_singleton_int8();
    pack_cache.clear();
    clear_in_place_images(InPlaceImageFamily::kS8);
    static const bool s_pack_log = apilog_verbose_enabled();
    if (s_pack_log) {
        apilog_verbose("[GRP_MATMUL.PACK cleared INT8] Pack cache cleared");
    }
}

status_t get_or_pack_weight_w4(const int8_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, bool interleave_split_halves, int group_size,
        const int8_t **out_packed, bool *was_hit_out, bool disable_cache,
        W4Format fmt, const uint8_t *scale_bytes, int scale_ld) {

    if (was_hit_out != nullptr) *was_hit_out = false;

    if (weight == nullptr || K <= 0 || N <= 0
            || (pack_nr != kNRMin && pack_nr != kNRMax) || (N % pack_nr) != 0
            || ldb <= 0 || out_packed == nullptr) {
        log_error(
                "custom_kernel pack w4: invalid arg "
                "(weight, K, N, ldb must be valid; pack_nr in {",
                kNRMin, ",", kNRMax, "}; N %% pack_nr == 0)");
        return status_t::failure;
    }
    if (!w4_group_valid(K, group_size)) {
        log_error("custom_kernel pack w4: group_size=", group_size,
                " must be positive, a multiple of ", kW4Octet,
                ", and divide K=", K);
        return status_t::failure;
    }
    if (interleave_split_halves && (N & 1)) {
        log_error(
                "custom_kernel pack w4: interleave_split_halves "
                "requires even N (got N=",
                N, ")");
        return status_t::failure;
    }
    const int min_ldb = transB ? K : N;
    if (ldb < min_ldb) {
        log_error("custom_kernel pack w4: ldb=", ldb,
                " smaller than minimum row stride (",
                transB ? "K=" : "N=", min_ldb,
                " for transB=", (transB ? "true" : "false"), ")");
        return status_t::failure;
    }
    if (!w4_format_args_valid(fmt, N, scale_bytes, scale_ld)) {
        log_error(
                "custom_kernel pack w4: MXFP4 and NVFP4 need their "
                "one-byte {G, N} scales with ld >= N=",
                N);
        return status_t::failure;
    }

    const size_t bytes = static_cast<size_t>(N / pack_nr)
            * w4_oblock_bytes(K, pack_nr, group_size, fmt);
    const size_t alignment = 64;
    const size_t bytes_aligned = (bytes + alignment - 1) & ~(alignment - 1);

    static const bool s_pack_log = apilog_verbose_enabled();

    if (disable_cache) {
        if (s_pack_log) {
            apilog_verbose("[GRP_MATMUL.PACK NOCACHE S4] weight=",
                    static_cast<const void *>(weight), " K=", K, " N=", N,
                    " ldb=", ldb, " transB=", (transB ? 1 : 0),
                    " interleave=", (interleave_split_halves ? 1 : 0),
                    " pack_nr=", pack_nr, " group_size=", group_size);
        }
        void *raw = zendnnl_aligned_alloc(alignment, bytes_aligned);
        if (raw == nullptr) {
            log_error(
                    "custom_kernel pack w4 (disable_cache): "
                    "aligned_alloc failed for ",
                    bytes_aligned, " bytes");
            return status_t::failure;
        }
        if (!pack_w4_vnni(weight, K, N, ldb, pack_nr, transB,
                    interleave_split_halves, group_size,
                    static_cast<int8_t *>(raw), fmt, scale_bytes, scale_ld)) {
            zendnnl_aligned_free(raw);
            log_error("custom_kernel pack w4: a block scale is NaN");
            return status_t::failure;
        }
        *out_packed = static_cast<const int8_t *>(raw);
        return status_t::success;
    }

    auto &pack_cache = pack_cache_singleton_w4();

    // bf16 marker with bits 14 and 15 both set, so it is distinct from
    // bf16 (0xC0DE0000), f16 (bit 14) and int8 (bit 15) while leaving
    // the variant bits (pack_nr, transB 16, interleave 24) clear.
    static constexpr uint32_t kCustomKernelW4Marker = 0xC0DEC000U;
    static constexpr uint32_t kTransBMarker = 0x00010000U;
    static constexpr uint32_t kInterleaveSplitMarker = 0x01000000U;
    static_assert((kCustomKernelW4Marker & kTransBMarker) == 0u,
            "kTransBMarker collides with kCustomKernelW4Marker — pick "
            "a clear bit (positions 0-13, 16, 21, or 24-29).");
    static_assert((kCustomKernelW4Marker & kInterleaveSplitMarker) == 0u,
            "kInterleaveSplitMarker collides with kCustomKernelW4Marker "
            "— pick a clear bit (positions 0-13, 16, 21, or 24-29).");
    static_assert(kCustomKernelW4Marker != 0xC0DE0000U
                    && kCustomKernelW4Marker != 0xC0DE4000U
                    && kCustomKernelW4Marker != 0xC0DE8000U,
            "S4 cache-key marker must differ from the BF16 / F16 / INT8 "
            "markers so the pack families never alias.");
    // `group_size` must be in the key: one weight pointer at the same
    // (K, N, ldb, pack_nr) packs to a different slab LENGTH per group
    // size, so serving the wrong one would read past the buffer.  Upper
    // half, clear of the marker / variant zone.
    static_assert(sizeof(size_t) >= 8,
            "W4 pack cache key packs group_size into the upper 32 bits "
            "of extra_hash and needs a 64-bit size_t.");
    // The formats pack the SAME pointer to different bytes, so without
    // these bits an s4 entry could be served to an MXFP4 or NVFP4 lookup
    // and produce silent-wrong output.
    static constexpr uint32_t kMxfp4FormatMarker = 0x00200000U;
    static constexpr uint32_t kNvfp4FormatMarker = 0x02000000U;
    static_assert((kCustomKernelW4Marker & kMxfp4FormatMarker) == 0u,
            "kMxfp4FormatMarker collides with kCustomKernelW4Marker — pick "
            "a clear bit (positions 0-13, 16, 21, or 24-29).");
    static_assert((kCustomKernelW4Marker & kNvfp4FormatMarker) == 0u
                    && (kNvfp4FormatMarker
                               & (kTransBMarker | kInterleaveSplitMarker
                                       | kMxfp4FormatMarker))
                            == 0u,
            "kNvfp4FormatMarker collides with another key bit — pick a "
            "clear bit (positions 7-13 or 26-29).");
    const uint32_t variant_bits = static_cast<uint32_t>(pack_nr)
            | (transB ? kTransBMarker : 0u)
            | (interleave_split_halves ? kInterleaveSplitMarker : 0u)
            | (fmt == kW4FormatMxfp4 ? kMxfp4FormatMarker : 0u)
            | (fmt == kW4FormatNvfp4 ? kNvfp4FormatMarker : 0u);
    const size_t extra_hash
            = static_cast<size_t>(kCustomKernelW4Marker | variant_bits)
            | (static_cast<size_t>(static_cast<uint32_t>(group_size)) << 32);
    Key_matmul key(weight, static_cast<unsigned>(N), static_cast<unsigned>(K),
            extra_hash);
    key.ldb = static_cast<unsigned>(ldb);
    // A pack that embeds its scales (MXFP4's, NVFP4's) has the scale buffer and its
    // row stride in its identity; the s4 key leaves `m`, `lda` and `algo`
    // unused, which carry them here.
    if (w4_scales_in_pack(fmt)) {
        const auto sp = reinterpret_cast<uintptr_t>(scale_bytes);
        key.m = static_cast<unsigned>(sp & 0xFFFFFFFFu);
        key.lda = static_cast<unsigned>(static_cast<uint64_t>(sp) >> 32);
        key.algo = static_cast<uint32_t>(scale_ld);
    }

    void *cached = nullptr;
    if (pack_cache.try_get(key, cached)) {
        *out_packed = static_cast<const int8_t *>(cached);
        if (was_hit_out != nullptr) *was_hit_out = true;
        if (s_pack_log) {
            apilog_verbose("[GRP_MATMUL.PACK HIT S4] weight=",
                    static_cast<const void *>(weight), " K=", K, " N=", N,
                    " ldb=", ldb, " transB=", (transB ? 1 : 0),
                    " interleave=", (interleave_split_halves ? 1 : 0),
                    " pack_nr=", pack_nr, " group_size=", group_size);
        }
        return status_t::success;
    }

    if (s_pack_log) {
        apilog_verbose("[GRP_MATMUL.PACK MISS S4] weight=",
                static_cast<const void *>(weight), " K=", K, " N=", N,
                " ldb=", ldb, " transB=", (transB ? 1 : 0),
                " interleave=", (interleave_split_halves ? 1 : 0),
                " pack_nr=", pack_nr, " group_size=", group_size);
    }
    void *raw = zendnnl_aligned_alloc(alignment, bytes_aligned);
    if (raw == nullptr) {
        log_error("custom_kernel pack w4: aligned_alloc failed for ",
                bytes_aligned, " bytes");
        return status_t::failure;
    }

    if (!pack_w4_vnni(weight, K, N, ldb, pack_nr, transB,
                interleave_split_halves, group_size, static_cast<int8_t *>(raw),
                fmt, scale_bytes, scale_ld)) {
        zendnnl_aligned_free(raw);
        log_error("custom_kernel pack w4: a block scale is NaN");
        return status_t::failure;
    }
    // Pack outside the cache lock. The loser of a duplicate-miss race
    // frees its buffer; get_or_add keeps the first insert.
    void *winner = pack_cache.get_or_add(key, raw);
    if (winner != raw) { zendnnl_aligned_free(raw); }

    *out_packed = static_cast<const int8_t *>(winner);
    return status_t::success;
}

void free_owned_packed_weight_w4(const int8_t *packed) {
    if (packed == nullptr) return;
    zendnnl_aligned_free(const_cast<int8_t *>(packed));
}

void clear_custom_kernel_pack_cache_w4() {
    std::lock_guard<std::mutex> lock(pack_mutex_singleton_w4());
    auto &pack_cache = pack_cache_singleton_w4();
    pack_cache.clear();
    static const bool s_pack_log = apilog_verbose_enabled();
    if (s_pack_log) {
        apilog_verbose("[GRP_MATMUL.PACK cleared S4] Pack cache cleared");
    }
}

// ── Caller-owned prepack (memory-format change, no caching) ──────
// Reuse the SAME size formulas and `pack_*_vnni` writers as the cache
// path, but write into the caller's `dst` and never touch the LRU.
namespace {
constexpr size_t kPrepackDstAlign = 64;
inline size_t align_up_dst(size_t bytes) {
    return (bytes + kPrepackDstAlign - 1) & ~(kPrepackDstAlign - 1);
}
inline bool prepack_shape_valid(int K, int N, int pack_nr) {
    return K > 0 && N > 0 && (pack_nr == kNRMin || pack_nr == kNRMax)
            && (N % pack_nr) == 0;
}
} // namespace

size_t packed_weight_size_bf16(int K, int N, int pack_nr) {
    if (!prepack_shape_valid(K, N, pack_nr)) return 0;
    const int K_pair = (K + 1) / 2;
    const size_t bytes = static_cast<size_t>(N / pack_nr) * K_pair * pack_nr
            * kVNNIPair * sizeof(bfloat16_t);
    return align_up_dst(bytes);
}

size_t packed_weight_size_int8(int K, int N, int pack_nr) {
    if (!prepack_shape_valid(K, N, pack_nr)) return 0;
    const int K_quad = (K + kVNNIInt8Quad - 1) / kVNNIInt8Quad;
    const int n_blocks = N / pack_nr;
    const size_t weight_bytes_per_oblock
            = static_cast<size_t>(K_quad) * pack_nr * kVNNIInt8Quad;
    const size_t comp_bytes_per_oblock
            = static_cast<size_t>(pack_nr) * sizeof(int32_t);
    const size_t bytes = static_cast<size_t>(n_blocks)
            * (weight_bytes_per_oblock + comp_bytes_per_oblock);
    return align_up_dst(bytes);
}

status_t prepack_weight_into_bf16(const bfloat16_t *weight, int K, int N,
        int ldb, int pack_nr, bool transB, bool interleave_split_halves,
        void *dst) {
    if (weight == nullptr || dst == nullptr
            || !prepack_shape_valid(K, N, pack_nr) || ldb <= 0) {
        log_error(
                "prepack_weight_into_bf16: invalid arg "
                "(weight/dst non-null; pack_nr in {",
                kNRMin, ",", kNRMax, "}; N %% pack_nr == 0; ldb > 0)");
        return status_t::failure;
    }
    if (interleave_split_halves && (N & 1)) {
        log_error(
                "prepack_weight_into_bf16: interleave_split_halves "
                "requires even N (got N=",
                N, ")");
        return status_t::failure;
    }
    const int min_ldb = transB ? K : N;
    if (ldb < min_ldb) {
        log_error("prepack_weight_into_bf16: ldb=", ldb,
                " smaller than minimum row stride (", min_ldb, ")");
        return status_t::failure;
    }
    return pack_bf16_from_source(weight, K, N, ldb, pack_nr, transB,
            interleave_split_halves, static_cast<bfloat16_t *>(dst));
}

status_t prepack_weight_into_int8(const int8_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, bool interleave_split_halves, void *dst) {
    if (weight == nullptr || dst == nullptr
            || !prepack_shape_valid(K, N, pack_nr) || ldb <= 0) {
        log_error(
                "prepack_weight_into_int8: invalid arg "
                "(weight/dst non-null; pack_nr in {",
                kNRMin, ",", kNRMax, "}; N %% pack_nr == 0; ldb > 0)");
        return status_t::failure;
    }
    if (interleave_split_halves && (N & 1)) {
        log_error(
                "prepack_weight_into_int8: interleave_split_halves "
                "requires even N (got N=",
                N, ")");
        return status_t::failure;
    }
    const int min_ldb = transB ? K : N;
    if (ldb < min_ldb) {
        log_error("prepack_weight_into_int8: ldb=", ldb,
                " smaller than minimum row stride (", min_ldb, ")");
        return status_t::failure;
    }
    pack_int8_vnni(weight, K, N, ldb, pack_nr, transB, interleave_split_halves,
            static_cast<int8_t *>(dst));
    return status_t::success;
}

size_t packed_weight_size_f16(int K, int N, int pack_nr) {
    if (!prepack_shape_valid(K, N, pack_nr)) return 0;
    // Plain FP16 slab: no K-pair pad, no compensation row.  Mirror of the
    // internal `get_or_pack_weight_f16` buffer-size formula.
    const size_t bytes = static_cast<size_t>(N / pack_nr) * K * pack_nr
            * sizeof(float16_t);
    return align_up_dst(bytes);
}

status_t prepack_weight_into_f16(const float16_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, bool interleave_split_halves, void *dst) {
    if (weight == nullptr || dst == nullptr
            || !prepack_shape_valid(K, N, pack_nr) || ldb <= 0) {
        log_error(
                "prepack_weight_into_f16: invalid arg "
                "(weight/dst non-null; pack_nr in {",
                kNRMin, ",", kNRMax, "}; N %% pack_nr == 0; ldb > 0)");
        return status_t::failure;
    }
    if (interleave_split_halves && (N & 1)) {
        log_error(
                "prepack_weight_into_f16: interleave_split_halves "
                "requires even N (got N=",
                N, ")");
        return status_t::failure;
    }
    const int min_ldb = transB ? K : N;
    if (ldb < min_ldb) {
        log_error("prepack_weight_into_f16: ldb=", ldb,
                " smaller than minimum row stride (", min_ldb, ")");
        return status_t::failure;
    }
    return pack_f16_from_source(weight, K, N, ldb, pack_nr, transB,
            interleave_split_halves, static_cast<float16_t *>(dst));
}

size_t packed_weight_size_w4(
        int K, int N, int pack_nr, int group_size, W4Format fmt) {
    if (!prepack_shape_valid(K, N, pack_nr)) return 0;
    if (!w4_group_valid(K, group_size)) return 0;
    return align_up_dst(static_cast<size_t>(N / pack_nr)
            * w4_oblock_bytes(K, pack_nr, group_size, fmt));
}

status_t prepack_weight_into_w4(const int8_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, bool interleave_split_halves, int group_size,
        void *dst, W4Format fmt, const uint8_t *scale_bytes, int scale_ld) {
    if (weight == nullptr || dst == nullptr
            || !prepack_shape_valid(K, N, pack_nr) || ldb <= 0) {
        log_error(
                "prepack_weight_into_w4: invalid arg "
                "(weight/dst non-null; pack_nr in {",
                kNRMin, ",", kNRMax, "}; N %% pack_nr == 0; ldb > 0)");
        return status_t::failure;
    }
    if (!w4_group_valid(K, group_size)) {
        log_error("prepack_weight_into_w4: group_size=", group_size,
                " must be positive, a multiple of ", kW4Octet,
                ", and divide K=", K);
        return status_t::failure;
    }
    if (interleave_split_halves && (N & 1)) {
        log_error(
                "prepack_weight_into_w4: interleave_split_halves "
                "requires even N (got N=",
                N, ")");
        return status_t::failure;
    }
    const int min_ldb = transB ? K : N;
    if (ldb < min_ldb) {
        log_error("prepack_weight_into_w4: ldb=", ldb,
                " smaller than minimum row stride (", min_ldb, ")");
        return status_t::failure;
    }
    if (!w4_format_args_valid(fmt, N, scale_bytes, scale_ld)) {
        log_error(
                "prepack_weight_into_w4: MXFP4 and NVFP4 need their "
                "one-byte {G, N} scales with ld >= N=",
                N);
        return status_t::failure;
    }
    if (!pack_w4_vnni(weight, K, N, ldb, pack_nr, transB,
                interleave_split_halves, group_size, static_cast<int8_t *>(dst),
                fmt, scale_bytes, scale_ld)) {
        log_error("prepack_weight_into_w4: a block scale is NaN");
        return status_t::failure;
    }
    return status_t::success;
}

} // namespace custom_kernel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
