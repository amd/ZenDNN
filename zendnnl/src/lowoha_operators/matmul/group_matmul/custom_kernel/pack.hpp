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

/// BF16 custom kernel — adaptive weight pack and per-process pack cache.
/// Shared by both non-fused n_tile_execute (ALGO 3) and the fused-MoE
/// tight-arena path.
///
/// PACK LAYOUT (BF16, VDPBF16PS-friendly, "VNNI" style — same as
/// `bf16_brgemm_ukernel.cpp`'s NR-templated layout):
///
///     packed[O / pack_nr][K / 2][pack_nr][2]
///
///   * `pack_nr` is a runtime parameter — supported values 32 and 64.
///     Larger NR = fewer microkernel calls per N-tile, smaller NR =
///     more N-divisibility flexibility and tighter register budget.
///   * The trailing dim 2 packs two consecutive K rows, byte-laid as
///       byte[0..1] = row k        (BF16, lo)
///       byte[2..3] = row k+1      (BF16, hi)
///     so each `vmovdqu` of 64 bytes loads 16 N-cols of one K-pair
///     as 16 contiguous (k_lo, k_hi) FP32-lane-formatted pairs.
///   * For odd K the implementation pads the trailing K-pair with a
///     zero second element (no contribution to the dot product).
///
/// CACHE: shared `lru_cache_t` keyed by `Key_matmul`; each value owns the
/// derived packed buffer.
/// Keyed on (weight_ptr, K, N, pack_nr, ldb, transB) — different
/// NR / layout / stride variants of the same weight occupy distinct
/// cache entries.
///
/// Eviction policy: the per-process custom-kernel pack cache uses a
/// hard-capped capacity of `UINT32_MAX` entries (effectively
/// unbounded for any realistic workload) and DOES NOT EVICT during
/// regular operation — `ZENDNNL_LRU_CACHE_CAPACITY` does NOT govern
/// this cache.  The reason: raw packed-weight pointers are captured
/// into `CallContext.packed_ptrs[]` and read by OMP workers outside
/// the cache mutex, so any eviction during in-flight dispatch would
/// be a use-after-free.  The cache is reset only by an explicit
/// call to `clear_custom_kernel_pack_cache_bf16()` in a quiescent window
/// (see safety contract on that function).

#ifndef ZENDNNL_GROUP_MATMUL_CUSTOM_KERNEL_PACK_HPP
#define ZENDNNL_GROUP_MATMUL_CUSTOM_KERNEL_PACK_HPP

#include <vector>

#include "common/bfloat16.hpp"
#include "common/data_types.hpp"
#include "common/error_status.hpp"
#include "common/float16.hpp"
#include "w4_format.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace custom_kernel {

using zendnnl::common::bfloat16_t;
using zendnnl::common::float16_t;
using zendnnl::error_handling::status_t;

/// VNNI K-pair multiplicity (= 2: two consecutive K-rows per VDPBF16PS lane).
inline constexpr int kVNNIPair = 2;

/// VNNI K-quad multiplicity (= 4: four consecutive K-rows per
/// VPDPBUSD lane).  Mirror constant for the int8 pack family; the
/// int8 microkernel header re-uses this name and the two declarations
/// MUST stay in sync (compile-time consistency enforced indirectly
/// by the pack ↔ microkernel layout contract, see
/// `int8_microkernel.{hpp,cpp}`).
inline constexpr int kVNNIInt8Quad = 4;

/// W4 unit of K: eight consecutive K-rows share one 4-byte packed
/// column group, two K-elements per byte.  One 64-byte load of that
/// group yields TWO VNNI quads via AND / shift+AND.
inline constexpr int kW4Octet = 8;

/// Packed bytes per column per K-octet.  Same byte shape as an INT8
/// K-quad, so both packs share their o-block stride arithmetic.
inline constexpr int kW4BytesPerOctetCol = 4;

/// E2M1 enters VPDPBUSD as the UNSIGNED operand, `value + 12`, against the
/// signed source, so its correction depends only on the source and the pack
/// needs no compensation rows: the kernel seeds each group with -12 * sum(src).
inline constexpr int kE2M1UnsignedBias = 12;
alignas(16) inline constexpr uint8_t kE2M1ToBiasedU8[16]
        = {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};

namespace detail {
constexpr bool e2m1_biased_lut_matches() {
    for (int i = 0; i < 16; ++i) {
        if (kE2M1ToBiasedU8[i]
                != zendnnl::common::kE2M1ToInt8x2[i] + kE2M1UnsignedBias)
            return false;
    }
    return true;
}
} // namespace detail
static_assert(detail::e2m1_biased_lut_matches(),
        "kE2M1ToBiasedU8 must be kE2M1ToInt8x2 + kE2M1UnsignedBias");

/// The largest exponent byte an MXFP4 o-block keeps for K up to 2^16:
/// 2^100 once halved, so with |Σ| < 2^16 per 32-element group the kernel's
/// f32 sums stay below 2^127.  The pack lowers a larger o-block's bytes by
/// the excess, flushing those it would take below one to zero, and stores
/// the shift after the scale rows; the kernel restores it with the source
/// scale.  An o-block with every scale at most 2^100 packs unchanged.
inline constexpr uint8_t kE8M0InPackMaxExp = 127 + 100;

/// `kE8M0InPackMaxExp` for an o-block of `G` groups: one lower for each
/// doubling of G past 2^11, so the bound holds for any K.
inline uint8_t e8m0_in_pack_max_exp(int G) {
    int extra = 0;
    while ((int64_t {2048} << extra) < G)
        ++extra;
    return static_cast<uint8_t>(kE8M0InPackMaxExp - extra);
}

/// Bytes after each o-block's nibble slab: `[G][pack_nr]` entries of
/// `w4_tail_bytes_per_group_col` (s4's int32 compensation, MXFP4's or
/// NVFP4's scale byte).  In-pack scales end in the o-block's shift byte, padded to 64 so
/// the next slab stays aligned.
inline size_t w4_tail_bytes_per_oblock(
        int K, int pack_nr, int group_size, W4Format fmt) {
    const size_t bytes = static_cast<size_t>(K / group_size) * pack_nr
            * w4_tail_bytes_per_group_col(fmt);
    if (w4_scales_in_pack(fmt)) return (bytes + 1 + 63) & ~size_t(63);
    return bytes;
}

inline size_t w4_oblock_bytes(
        int K, int pack_nr, int group_size, W4Format fmt) {
    return static_cast<size_t>(K / kW4Octet) * pack_nr * kW4BytesPerOctetCol
            + w4_tail_bytes_per_oblock(K, pack_nr, group_size, fmt);
}

/// Supported pack widths.  Match the `bf16_brgemm_ukernel.cpp` set
/// minus NR=16 (gated activation needs at least 32 cols for one
/// (gate, up) pair to fit in a single (acc_lo, acc_hi) zmm pair).
///
/// NR=48 (NV=3) is deliberately absent, and not merely untuned.  The
/// gated epilogue consumes accumulators in (lo, hi) pairs — `n_pairs =
/// NV / 2`, indexing `acc[m][2*p]` and `acc[m][2*p+1]` — so an odd NV
/// would silently drop its last accumulator, i.e. output columns 32-47
/// of every o-block, on the fused MoE path.  The tight-arena stride
/// (`pack_nr / 2`) assumes the same pairing.  Divisibility argues the
/// same way: of the five int8 MoE decode gate_up widths (2048, 2816,
/// 2880, 4096, 2048) only gpt_oss's 2880 is a multiple of 48, while
/// all five are multiples of both 32 and 64.  So NR=48 would need an
/// odd-NV epilogue for one model's benefit.
inline constexpr int kNRMin = 32;
inline constexpr int kNRMax = 64;

/// Look up the pre-packed BF16 weight for one
/// (weight, K, N, pack_nr, transB) tuple, packing on the first miss
/// and caching for subsequent calls.
///
/// Contract:
///   * `weight`  — caller-owned BF16 buffer.  Logical layout depends
///                 on `transB`:
///                   * `transB == false` → row-major [K, N] with row
///                     stride `ldb` (typically `ldb == N`).
///                   * `transB == true`  → row-major [N, K] with row
///                     stride `ldb` (typically `ldb == K`).  This
///                     matches the standard `nn.Linear` weight
///                     convention used by major LLM serving stacks
///                     (`y = x @ w^T`, weight stored as
///                     `[out_features, in_features]`).
///                 Pointer identity is part of the cache key (callers
///                 must keep it alive while the entry is cached).
///   * `K`, `N`  — logical dimensions; `N` MUST be a multiple of
///                 `pack_nr` regardless of `transB`.
///   * `ldb`     — caller's row stride.  Pack reads the weight as
///                 `weight[row * ldb + col]` (row-major) — passing the
///                 actual stride (rather than assuming N or K) lets
///                 the pack handle non-contiguous slices correctly.
///   * `pack_nr` — pack width, MUST be one of {kNRMin, kNRMax}.
///   * `transB`  — false: standard [K, N] caller layout.
///                 true:  PyTorch [N, K] caller layout.  The pack
///                 produces an identical VNNI output for both
///                 layouts; only the input access pattern differs.
///
/// On success `*out_packed` points into cache-owned storage that is
/// retained for the lifetime of the process (or until
/// `clear_custom_kernel_pack_cache_bf16()` is called during a quiescent
/// window).  The cache never evicts during regular operation so raw
/// pointers held in `CallContext.packed_ptrs[]` across an OMP region
/// cannot be freed underneath the microkernel.  Returns failure on
/// bad arguments or out-of-memory while packing.
///
/// `transB` is folded into the cache key so transB=true and
/// transB=false on the same weight pointer occupy distinct entries
/// (would otherwise alias and produce silent-wrong output).
///
/// `interleave_split_halves` (default false) — when true, the pack
/// reads source columns in interleaved order so the resulting packed
/// arena physically matches the `swiglu_oai_mul` layout.  Used for
/// the `silu_and_mul` and `gelu_and_mul` fused-CK paths: in both
/// cases the caller's W13 weight is in canonical split-halves
/// `[gate_cols | up_cols]` layout, but the CK kernel's in-register
/// pair-store epilogues (`silu_and_mul_store_pair`,
/// `gelu_and_mul_store_pair`) require the interleaved
/// `[g0, u0, g1, u1, ...]` order.  silu and gelu share the SAME
/// permutation — only the kernel-side activation math differs — so
/// the cache-key bit is shared between them and a packed arena
/// warmed for silu can be reused for gelu on the same weight pointer.
/// When the flag is set, pack output column `2i+0` reads canonical
/// column `i` (gate i) and pack output column `2i+1` reads canonical
/// column `I + i` (up i), where `I = N / 2`.  Requires N to be even.
/// Folded into the cache key so the same weight pointer packed with
/// and without interleaving occupies distinct entries.
///
/// `was_hit_out` (optional) — when non-null, set to `true` if this
/// call served from the cache (no pack work) or `false` if it had
/// to allocate + pack on a miss.  Used by the prepack-all probe
/// helper (see `warm_pack_all_custom_kernel_experts`) to report
/// per-call HIT/MISS counts at apilog level.  Default `nullptr`
/// preserves the pre-existing call sites unchanged.
///
/// `disable_cache` (default false) — library-wide weight-cache
/// toggle.  When `false`, the function behaves as documented above:
/// served from the per-process LRU on a hit, allocated + packed +
/// inserted on a miss, retained for the process lifetime.  When
/// `true`, the LRU is BYPASSED entirely: the function always
/// allocates a fresh aligned buffer, packs into it, and returns
/// the raw pointer to the caller WITHOUT inserting into the LRU
/// (so no future call observes this buffer through the cache key).
/// In disable-cache mode `*out_packed` is therefore CALLER-OWNED
/// storage: the caller MUST free it via
/// `free_owned_packed_weight()` once `dispatch_tile()` has finished
/// consuming it (typical lifetime: from end of `prepare_for_call()`
/// to right after the OMP parallel region exits).  Disable-cache
/// mode is the runtime counterpart of the prepack-side
/// `ZENDNNL_MATMUL_WEIGHT_CACHE != 1` gate (see
/// `prepack/prepack_custom_kernel.cpp::warm_pack_all_custom_kernel_experts`)
/// — together they let frameworks with churning weight addresses
/// keep the CK kernel math while paying a per-call pack cost
/// (no inter-call amortisation, no stale pointer hits).
/// `was_hit_out` is forced to `false` in disable-cache mode (the
/// pack always runs).
/// `in_place` (WEIGHT_CACHE=2): when set AND the packed layout is
/// byte-for-byte the same size as the raw weight (bf16 even-K, where
/// `packed_bytes == K*N*sizeof(bf16)`), the pack is written back into
/// the caller's `weight` buffer itself and the cache stores an `in_place`
/// entry with no owner (so `*out_packed == weight` and the LRU never frees
/// the caller's buffer).  This saves one packed buffer per weight.
/// Alignment is NOT required: the bf16 microkernel reads the packed
/// B-stream with the unaligned `_mm512_loadu_si512`, so handing it the
/// caller's (possibly unaligned) weight buffer is correct — an
/// unaligned base only costs cache-line split loads on the weight
/// stream, free when the buffer happens to be aligned.  CALLER CONTRACT
/// (mirrors the AOCL in-place path): the weight buffer is mutated to the
/// packed layout, so the caller must NOT read it raw afterwards, and
/// must NOT clear the pack cache while still reusing the buffer (a
/// post-clear miss would re-pack the already-packed bytes).  Falls back
/// to the out-of-place cache on a size mismatch (e.g. odd K), so it is
/// always safe to request.  Ignored unless the cache is active
/// (`!disable_cache`).
///
/// A rewritten buffer is recorded (`weight_packed_in_place`).  It is never
/// rewritten again: a later request for another layout of it -- the other
/// interleave order, another `pack_nr` -- is packed out of place from the raw
/// weight rebuilt out of the image, on every path including
/// `disable_cache`.  A request that reads past the image, or that starts
/// inside it (a slice of the rewritten weight), fails.
status_t get_or_pack_weight_bf16(const bfloat16_t *weight, int K, int N,
        int ldb, int pack_nr, bool transB, bool interleave_split_halves,
        const bfloat16_t **out_packed, bool *was_hit_out = nullptr,
        bool disable_cache = false, bool in_place = false,
        size_t wei_buffer_capacity_bytes = 0);

/// True when `weight` points into a buffer an in-place BF16 or FP16 pack
/// rewrote into a custom-kernel image, at its start or inside it.  The buffer
/// then no longer holds the raw weight, so the custom kernel is its only
/// valid reader.  Recorded on the rewrite and forgotten by the matching
/// family cache clear.  A single atomic load while no buffer has been
/// rewritten.  Callers check it before they run, so a call that reads a
/// weight off the custom kernel while another call packs it in place is not
/// caught.
bool weight_packed_in_place(const void *weight);

/// Whether any custom-kernel in-place image exists. One atomic load.
bool any_weight_packed_in_place();

/// `weight_packed_in_place` over the experts with `M[i] > 0`, under one lock.
bool any_weight_packed_in_place(
        const std::vector<const void *> &weight, const std::vector<int> &M);

/// Free a packed-weight buffer returned by
/// `get_or_pack_weight_bf16(..., disable_cache=true)`.  Safe with
/// `nullptr`.  Use ONLY for caller-owned buffers obtained from
/// disable-cache mode — cached pointers are owned by the LRU and
/// MUST NOT be passed here (would double-free on
/// `clear_custom_kernel_pack_cache_bf16()`).  The CallContext
/// destructor in `dispatch.hpp` routes every entry it owns
/// through this helper, so application code typically never
/// calls it directly.
void free_owned_packed_weight(const bfloat16_t *packed);

// ── FP16 pack ───────────────────────────────────────────────────
// Adaptive FP16 weight pack consumed by the FP16 microkernel
// (custom_kernel/ukernel/f16_microkernel.{hpp,cpp}) for the
// f16 × f16 → {f16, f32} native AVX-512-FP16 fast path.
//
// PACK LAYOUT (FP16, native `_mm512_fmadd_ph`-friendly):
//
//     packed[O / pack_nr][K][pack_nr]
//
//   * `pack_nr` is a runtime parameter — supported values 32 and 64
//     (shared with the bf16 / int8 packs).
//   * Unlike the bf16 K-pair (`VDPBF16PS`) and int8 K-quad
//     (`VPDPBUSD`) layouts, the FP16 path uses a NATIVE FMA
//     (`_mm512_fmadd_ph`) that consumes ONE K-element per lane, so
//     there is no K-interleave and no trailing K-pad: each K row
//     stores `pack_nr` contiguous FP16 cols, and one `_mm512_loadu_ph`
//     of 32 FP16 lanes feeds the FMA directly (`pack_nr / 32` loads
//     cover the o-block's columns).
//   * No odd-K padding is needed — the K loop is a plain stride-1
//     walk over `[0, K)`.
//
// `interleave_split_halves` carries the same gate / silu / gelu
// semantic as the bf16 / int8 siblings: when true, pack output
// column `2i+0` reads canonical column `i` (gate i) and `2i+1`
// reads canonical column `I + i` (up i) with `I = N / 2`, so the
// in-register pair-store epilogues see the interleaved layout
// regardless of the caller's split-halves W13.  Requires even N.
//
// CACHE: SEPARATE singleton from the BF16 and INT8 packs — different
// value type (`float16_t *`) and a distinct cache-key marker bit
// (`kCustomKernelF16Marker`) so an f16 pack and a bf16 / int8 pack
// for the same weight pointer occupy disjoint LRU entries.  Same
// eviction-disabled (UINT32_MAX capacity) policy and quiescent-window
// clear contract as the bf16 sibling.

/// Look up the pre-packed FP16 weight for one
/// (weight, K, N, pack_nr, transB) tuple, packing on the first miss
/// and caching for subsequent calls.  Contract is identical to
/// `get_or_pack_weight_bf16` (see above) with the element type
/// changed to `float16_t` and the plain (non-K-interleaved) layout
/// documented in the section comment above.  `disable_cache=true`
/// behaves identically to the bf16 sibling: allocate a fresh aligned
/// buffer per call, skip the LRU singleton, and let the caller free
/// via `free_owned_packed_weight_f16()`.
///
/// Precondition when `interleave_split_halves == true`: N must be even
/// — the packer reads gate col `i` from `[0, N/2)` and up col `I + i`
/// from `[N/2, N)` with `I = N/2`, so an odd N has no valid split.
/// The function refuses (returns failure) on odd N in that mode.
///
/// `in_place` follows the BF16 contract above.  FP16 has no K padding, so a
/// contiguous weight has `packed_bytes == K*N*sizeof(float16_t)` for every K
/// and can use the caller's buffer under WEIGHT_CACHE=2.  Another layout is
/// packed out of place from raw bytes rebuilt from the recorded FP16 image.
status_t get_or_pack_weight_f16(const float16_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, bool interleave_split_halves,
        const float16_t **out_packed, bool *was_hit_out = nullptr,
        bool disable_cache = false, bool in_place = false,
        size_t wei_buffer_capacity_bytes = 0);

/// Free a packed-weight buffer returned by
/// `get_or_pack_weight_f16(..., disable_cache=true)`.  Safe with
/// `nullptr`.  Same lifetime contract as `free_owned_packed_weight`
/// (the bf16 sibling).
void free_owned_packed_weight_f16(const float16_t *packed);

// ── DQ-INT8 pack ────────────────────────────────────────────────
// Adaptive INT8 weight pack with a per-column compensation row.
// Used by the INT8 microkernel (custom_kernel/ukernel/
// int8_microkernel.{hpp,cpp}) for the s8 × {s8, u8} → bf16
// fast path on bf16 src reorder-quantised down to s8 / u8.
//
// PACK LAYOUT (per o-block of `pack_nr` cols):
//
//     [O/pack_nr][
//        [K_pad/4][pack_nr][4]    ← VNNI-quad packed weight bytes
//        [pack_nr] int32_t         ← per-column compensation row
//                                    (sum_k wei_s8[k, col])
//     ]
//
// `pack_nr` is a runtime parameter, supported values 32 and 64
// (shared with the bf16 pack).  `K_pad = ceil(K / 4) * 4`.  The
// trailing K-quad is zero-padded so a 4-byte VPDPBUSD broadcast
// is always safe.  Compensation is computed at pack time from
// the FULL K column (no zero-pad contribution since wei_s8[K_pad-1
// down to K] is zero) and stored as one int32 per column —
// `comp[v_col] = sum_{k=0}^{K-1} wei_s8[k, v_col]`.
//
// With `group_size > 0`, each group's weight quads are immediately followed
// by its compensation row. For symmetric Q8 that row stores the final
// correction `-128 * sum_group(weight)`, so the group microkernel seeds its
// VPDPBUSD accumulator directly.
//
// Cache: SEPARATE singleton from the BF16 pack — different value
// type (`int8_t *`) and different cache-key marker bit prevent
// collision.  The cache-key `extra_hash` ORs `kCustomKernelInt8Marker`
// (a distinct constant from `kCustomKernelAlgoMarker`) so a bf16
// pack and an int8 pack for the same weight pointer occupy
// disjoint LRU entries.

/// Look up the pre-packed INT8 weight for one
/// (weight, K, N, pack_nr, transB) tuple, packing on the first
/// miss and caching for subsequent calls.
///
/// Contract is the same as `get_or_pack_weight_bf16` (see above)
/// with three differences:
///   * `weight` is `int8_t *` (signed); the pack writes raw s8
///     bytes into the VNNI-quad slab plus an `int32_t` compensation
///     row at the tail of each o-block.
///   * `interleave_split_halves` carries the same semantic as in
///     the bf16 path — `silu_and_mul` / `gelu_and_mul` callers
///     present canonical split-halves `[gate_cols | up_cols]`
///     weight and the pack re-orders source columns into the
///     interleaved `[g0, u0, g1, u1, ...]` layout the in-register
///     pair-pack epilogues expect.  Compensation is computed
///     AFTER re-ordering so the per-column sums match the
///     re-permuted output column index.
///   * Output is `int8_t *` — the caller / dispatcher will read it
///     as the VNNI-quad slab and then the int32 compensation row
///     using byte arithmetic; see int8_microkernel.cpp for the
///     consumer side.
///
/// `disable_cache` (default false) behaves identically to the
/// bf16 sibling: when true, allocate a fresh aligned buffer per
/// call, skip the LRU singleton, and let the caller free via
/// `free_owned_packed_weight_int8()`.
status_t get_or_pack_weight_int8(const int8_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, bool interleave_split_halves,
        const int8_t **out_packed, bool *was_hit_out = nullptr,
        bool disable_cache = false, bool in_place = false,
        size_t wei_buffer_capacity_bytes = 0, int group_size = 0);

/// Free a packed-weight buffer returned by
/// `get_or_pack_weight_int8(..., disable_cache=true)`.  Safe with
/// `nullptr`.  Same lifetime contract as
/// `free_owned_packed_weight` (the bf16 sibling).
void free_owned_packed_weight_int8(const int8_t *packed);

// ── W4 pack (s4 and MXFP4) ─────────────────────────────────────
// Keeps the weight at FOUR bits end to end: the kernel expands
// nibbles in registers, so no s8 copy is ever materialised.
//
// Layout, per o-block of `pack_nr` cols:
//
//     [O/pack_nr][
//        [K/8][pack_nr][4]     ← biased-nibble bytes (2 K per byte)
//        [G][pack_nr] int32_t  ← per-group per-column compensation
//     ]
//
// Byte `(ko, n, q)` holds two K-elements of column `n`:
//
//     low  nibble  ←  W[k = ko*8 + q    ][n]
//     high nibble  ←  W[k = ko*8 + 4 + q][n]
//
// That (k, k+4) pairing makes the low plane VNNI quad `2*ko` and the
// high plane quad `2*ko + 1`, so one 64-byte load unpacks with AND
// and shift+AND alone.  A (k, k+1) pairing would need a byte shuffle
// per load; the pack absorbs the reordering once instead.
//
// Nibbles are stored BIASED by XOR 8, so the true value is `u' - 8`
// and the kernel recovers the sign with one `_mm512_sub_epi8`.
// Consequence: a stored nibble of 8, not 0, encodes zero.
//
// `comp[g][v_col] = -128 * sum_{k in group g} w_true[k, v_col]` is the
// complete correction for the kernel's XOR-0x80 source recentering.
// Storing it pre-scaled and signed lets the kernel seed its s32
// accumulators directly.  Requires `group_size % 8 == 0` and
// `K % group_size == 0`.
//
// MXFP4 (`kW4FormatMxfp4`) stores raw E2M1 codes and no compensation (see
// `kE2M1UnsignedBias`); its tail is `[G][pack_nr]` scale bytes instead.
//
// The cache is a separate LRU singleton with its own key marker;
// `group_size` is part of the key, so two group sizes over the same
// weight pointer cannot alias.

/// Look up the pre-packed W4 weight, packing on the first miss.
/// Mirrors `get_or_pack_weight_int8` except:
///   * `weight` is the caller's NIBBLE-PACKED s4 or f4_e2m1 buffer,
///     indexed by the LINEAR logical index (`n*ldb + k` when `transB`,
///     else `k*ldb + n`) with the even index in the low nibble — the
///     same convention `cvt_s4_to_s8` uses, so the AOCL and CK paths
///     consume byte-identical caller buffers.
///   * `group_size` is required: > 0, multiple of 8, and divides K.
///   * `fmt` is part of the cache key, so the same pointer can hold s4,
///     MXFP4 or NVFP4 without aliasing.
///   * `scale_bytes` / `scale_ld` are the caller's one-byte `{G, N}` scales
///     (f8_e8m0 for MXFP4, f8_e4m3 for NVFP4), required exactly when the
///     format keeps its scales in the pack; the scale buffer is then part of
///     the key too.  A NaN scale fails the pack.
status_t get_or_pack_weight_w4(const int8_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, bool interleave_split_halves, int group_size,
        const int8_t **out_packed, bool *was_hit_out = nullptr,
        bool disable_cache = false, W4Format fmt = kW4FormatS4,
        const uint8_t *scale_bytes = nullptr, int scale_ld = 0);

/// Free a buffer from `get_or_pack_weight_w4(..., disable_cache=true)`.
/// Safe with `nullptr`.
void free_owned_packed_weight_w4(const int8_t *packed);

/// 64-byte-aligned byte size of the W4 pack: `N/pack_nr` o-blocks of
/// `w4_oblock_bytes`.  Returns 0 for invalid args.
size_t packed_weight_size_w4(
        int K, int N, int pack_nr, int group_size, W4Format fmt = kW4FormatS4);

/// Pack into caller-provided `dst` (>= `packed_weight_size_w4`, ideally
/// 64-byte aligned).  No allocation, no caching.
status_t prepack_weight_into_w4(const int8_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, bool interleave_split_halves, int group_size,
        void *dst, W4Format fmt = kW4FormatS4,
        const uint8_t *scale_bytes = nullptr, int scale_ld = 0);

/// W4 counterpart of `clear_custom_kernel_pack_cache_bf16()`, with the same
/// quiescence contract: no in-flight W4A8 CK dispatch on any thread.
void clear_custom_kernel_pack_cache_w4();

// ── Caller-owned prepack (memory-format change, no caching) ──────
// Used by the reorder weight-prepack pipeline
// (`reorder/prepack/lowoha_prepack.cpp`, algo = moe_custom_kernel) to
// change a weight's memory format into the VNNI layout the custom
// kernel consumes — WITHOUT touching the per-process LRU pack cache.
// The produced bytes are identical to what `get_or_pack_weight_*`
// would have cached, but they are written into the CALLER's `dst`
// buffer and the caller owns the lifetime. The matmul side later
// consumes the buffer directly (see the dispatch consumption path).

/// Byte size (64-byte aligned) of the BF16 VNNI packed weight for one
/// `(K, N, pack_nr)` shape.  Identical to the allocation
/// `get_or_pack_weight_bf16` makes internally.  Returns 0 for invalid
/// args (`K,N <= 0`, `pack_nr ∉ {kNRMin, kNRMax}`, or `N % pack_nr`).
size_t packed_weight_size_bf16(int K, int N, int pack_nr);

/// DQ-INT8 sibling of `packed_weight_size_bf16` — includes the
/// per-o-block int32 compensation row appended after each weight
/// slab.  Returns 0 for invalid args.
size_t packed_weight_size_int8(int K, int N, int pack_nr);

/// Pack `weight` into the caller-provided `dst` (>= the matching
/// `packed_weight_size_*` bytes; 64-byte alignment recommended).
/// Same `(weight, K, N, ldb, pack_nr, transB, interleave_split_halves)`
/// contract as `get_or_pack_weight_bf16`, but no allocation and no
/// caching — `dst` is caller-owned.  Returns failure on bad args.
status_t prepack_weight_into_bf16(const bfloat16_t *weight, int K, int N,
        int ldb, int pack_nr, bool transB, bool interleave_split_halves,
        void *dst);

/// DQ-INT8 sibling of `prepack_weight_into_bf16`.  Writes the
/// VNNI-quad weight slab + per-column int32 compensation row into
/// `dst`.  Returns failure on bad args.
status_t prepack_weight_into_int8(const int8_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, bool interleave_split_halves, void *dst);

/// FP16 sibling of `packed_weight_size_bf16`.  The FP16 pack is the
/// plain `[O/pack_nr][K][pack_nr]` slab (native AVX-512-FP16 FMA
/// consumes one K-lane per step, so there is NO K-pair VNNI doubling,
/// no odd-K pad, and no compensation row).  Identical to the
/// allocation `get_or_pack_weight_f16` makes internally.  Returns 0
/// for invalid args.
size_t packed_weight_size_f16(int K, int N, int pack_nr);

/// FP16 sibling of `prepack_weight_into_bf16`.  Writes the plain
/// `[O/pack_nr][K][pack_nr]` FP16 slab into `dst` (no VNNI doubling /
/// compensation row).  Returns failure on bad args.
status_t prepack_weight_into_f16(const float16_t *weight, int K, int N, int ldb,
        int pack_nr, bool transB, bool interleave_split_halves, void *dst);

/// Release every cached packed BF16 weight and reset the cache to
/// empty.  Intended for weight-rotating deployments (dynamic
/// LoRA hot-swap, retraining loops, recompile / redeploy cycles)
/// that would otherwise accumulate entries across workload phases
/// and eventually exhaust RSS.
///
/// ⚠ SAFETY: the pack cache has no eviction during regular
/// operation because raw packed pointers are captured into
/// `CallContext.packed_ptrs[]` and read by OMP workers outside the
/// cache mutex (see the detailed comment in `pack.cpp`).  Calling
/// this function while ANY other thread is in an active custom-
/// kernel dispatch would use-after-free whatever entry the
/// dispatcher is currently reading.  Callers MUST ensure a
/// quiescent window — no in-flight calls to
/// `group_matmul_direct(...)` or its fused-MoE variants with
/// `ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL=1` on ANY thread — before
/// invoking.  Typical integration points are:
///   * Between inference batches in a serving framework that joins
///     its worker threads at a batch boundary.
///   * After model unload / before reload in a LoRA hot-swap
///     sequence that serialises model-lifecycle events through a
///     single control thread.
///   * During graceful shutdown.
///
/// After return the cache is empty and future calls to
/// `get_or_pack_weight_bf16()` pay the repack cost on first miss.  The
/// record of in-place rewritten buffers is dropped too, so a buffer still
/// holding an in-place image must not be passed again after a clear.
void clear_custom_kernel_pack_cache_bf16();

/// Release every cached packed INT8 weight and reset the cache to
/// empty.  Mirror of `clear_custom_kernel_pack_cache_bf16()` for the
/// disjoint INT8 LRU singleton.  See the warning above — same
/// quiescence contract applies (no in-flight INT8 CK dispatch on
/// any thread).
void clear_custom_kernel_pack_cache_int8();

/// Release every cached packed FP16 weight and reset the cache to
/// empty.  Mirror of `clear_custom_kernel_pack_cache_bf16()` for the
/// disjoint FP16 LRU singleton.  See the warning on the bf16
/// sibling — the same quiescence contract applies (no in-flight
/// FP16 CK dispatch on any thread), and an in-place FP16 image must
/// not be reused after this drops its registry record.
void clear_custom_kernel_pack_cache_f16();

} // namespace custom_kernel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // ZENDNNL_GROUP_MATMUL_CUSTOM_KERNEL_PACK_HPP
