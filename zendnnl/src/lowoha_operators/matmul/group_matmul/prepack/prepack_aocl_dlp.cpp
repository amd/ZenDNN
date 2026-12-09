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

#include "prepack_aocl_dlp.hpp"

#include <algorithm>
#include <functional>

#include "common/hash_utils.hpp"
#include "common/zendnnl_global.hpp"
#include "lowoha_operators/matmul/backends/aocl/aocl_kernel.hpp"
#include "lowoha_operators/matmul/group_matmul/common/group_matmul_parallel_common.hpp"
#include "lowoha_operators/matmul/lowoha_matmul.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace group_matmul_prepack {
namespace aocl_dlp {

using zendnnl::common::matmul_algo_t;
using zendnnl::common::matmul_config_t;
using zendnnl::error_handling::status_t;

// ─────────────────────────────────────────────────────────────────────
// AOCL DLP warm-pack — populate the per-dtype LRU reorder cache for
// every expert in `[0, total_count)`.  See prepack_aocl_dlp.hpp for
// the contract.
//
// Implementation strategy:
//   * Build a `Key_matmul` matching exactly what the production
//     `run_dlp(...)` uses (transB, K, N, ldb, weight ptr, algo
//     marker = `aocl_dlp_blocked`, extra_input_hash = 0).
//   * Call `reorderAndCacheWeights<...>(...)` with the BF16/F16 reorder
//     primitives — the same call the fused-MoE Op1 / Op2 dispatch path makes
//     when `dtypes.wei == bf16/f16`.
//   * `weight_cache_type = 1` selects out-of-place reorder + LRU
//     cache (the production setting); the function fast-paths on a
//     cache hit so re-warming a previously seen expert is free.
//
// We don't track HIT vs MISS separately on the AOCL side because
// the LRU cache is private to `aocl_kernel.cpp` (anonymous-
// namespace `get_aocl_weight_cache<T>()`) and the user's review
// constraint forbids modifying that file.  Per-pack hit / miss
// detail is still surfaced through `reorderAndCacheWeights`'s own
// apilog lines (`AOCL reorder weights WEIGHT_CACHE_OUT_OF_PLACE` on
// miss, `Read AOCL cached weights WEIGHT_CACHE_OUT_OF_PLACE` on
// hit), which are already gated on apilog level info.
//
// `PackStats` counter semantics:
//   * `total_attempted` — items entering the warm loop (per expert
//     for the full-weight warmer, per (expert × participating tile)
//     for the per-tile warmer).
//   * `skipped_invalid` — items the warmer chose not to pack.  The
//     pre-pack reasons today are:
//        1) wei_dtype not in {bf16,f16}
//        2) weight ptr null / K|N|ldb non-positive
//        3) ldb below minimum row stride (transB ? K : N) — mirrors
//           the runtime dispatch + CK warm-pack rule; prevents the
//           AOCL reorder from aliasing adjacent rows on an
//           undersized tail-slot stride
//        4) is_weights_const flag says "variable weight"
//        5) per-tile aligned_n_split returns n_tile <= 0
//     `reorderAndCacheWeights<BF16/F16 storage type>` returns `true` for the
//     out-of-place path this warmer takes (see aocl_kernel.cpp
//     `reorderAndCacheWeights`), so a
//     post-pack "return false" branch is unreachable — we used to
//     have a dead `else ++stats.skipped_invalid;` after the call,
//     dropped to keep the wiring honest.
//   * `packed_ok` — items where `reorderAndCacheWeights<int16_t>` (BF16) or
//     `reorderAndCacheWeights<uint16_t>` (F16) was actually invoked
//     (cache miss → reorder + insert, or cache hit → no-op return).
//
// Skipped entries are ignored — a transient validity-check failure
// on a non-fired slot must not break the inference call.  The
// active-set dispatcher independently re-validates anything it
// processes.
// ─────────────────────────────────────────────────────────────────────
status_t warm_aocl_weight_cache(const std::vector<const void *> &weight,
        const std::vector<int> &K, const std::vector<int> &N,
        const std::vector<int> &ldb, const std::vector<bool> &transB,
        const std::vector<bool> &is_weights_const, int total_count,
        data_type_t src_dtype, data_type_t wei_dtype, PackStats &stats,
        int32_t num_threads, bool allow_inplace, int32_t weight_cache_type) {

    if (total_count <= 0) { return status_t::success; }

    // ── Production-cache gate ────────────────────────────────────────
    // `run_dlp(...)` reads `matmul_config_t::instance().get_weight_cache()`
    // (driven by `ZENDNNL_MATMUL_WEIGHT_CACHE`) and routes through the
    // no-cache branch (`weight_cache_type=0`) when it returns 0.
    // Warming the LRU here would put entries in a cache that the
    // dispatcher will not consult — wasted CPU + memory.
    // Short-circuit at entry; `stats` stays zeroed so the PREPACK
    // log line surfaces "no work attempted" rather than "all skipped".
    if (weight_cache_type < 0) {
        weight_cache_type = matmul_config_t::instance().get_weight_cache();
    } else {
        weight_cache_type = effective_weight_cache_type(weight_cache_type);
    }
    // Warm the full-weight AOCL DLP cache when the runtime consults it:
    // WC==1 (out-of-place), OR WC==2 under a grouped AUTO in-place mode.  The
    // custom-kernel mode caps every grouped AOCL reorder to out-of-place, so
    // this warm is out-of-place too.  In mixed mode this full-weight
    // (prompt) reorder is THE single
    // in-place mutator of the weight buffer — it runs LAST in the prepack
    // sequence (after the out-of-place CK / per-tile decode warms), so by
    // the time it mutates W every other layout has already been packed from
    // the raw weights.  `warm_wct` selects in-place (2) vs out-of-place (1)
    // for `reorderAndCacheWeights` accordingly.
    if (!should_warm_weight_cache(weight_cache_type)) {
        return status_t::success;
    }

    // Reachable-entry bound: `[0, bound)` is the largest range every
    // metadata vector covers.  Compute it once up front so the
    // dtype-skip path and the normal path agree on what `total_attempted`
    // and `skipped_invalid` should sum to.  Bounding by only
    // `weight.size()` (or only `total_count`) in the dtype-skip path
    // would overcount skips when one of K / N / ldb / transB happens
    // to be shorter than weight.
    const size_t bound = std::min<size_t>({static_cast<size_t>(total_count),
            weight.size(), K.size(), N.size(), ldb.size(), transB.size()});

#if ZENDNNL_DEPENDS_AOCLDLP
    const int32_t warm_wct
            = allow_inplace ? warm_wct_for_full_weight(weight_cache_type) : 1;

    // BF16 and F16 are exact-size full-weight AOCL layouts, so both can take
    // the same in-place warm contract.  Other dtypes return success with every
    // reachable entry counted as `skipped_invalid` so the caller's PROBE line
    // still surfaces accurate counts.  Mirrors the normal path's
    // `total_attempted` accounting so the two regimes are comparable.
    if (wei_dtype != data_type_t::bf16 && wei_dtype != data_type_t::f16) {
        stats.total_attempted += static_cast<int>(bound);
        stats.skipped_invalid += static_cast<int>(bound);
        return status_t::success;
    }

    // Mirror `run_dlp(...)`'s DLP gemm-hint wiring through the predicate they
    // share, so both resolve the hint decision identically.  For a family that
    // carries unified metadata the dispatcher folds `m_hint`/`nt_hint` into
    // the cache key AND performs the reorder under those hints whenever
    // `ZENDNNL_DLP_M_HINT` is enabled (> 0).  A warm that skipped
    // either addresses a slot the dispatcher never queries: under WC=1 that
    // costs an unread cache entry, and under WC=2 the mutation lands in one
    // slot while the lookup misses in another and reorders the already-blocked
    // bytes.  Hinting where the dispatcher does NOT has the same effect, so
    // the decision keys on the src dtype as well as the wei dtype.
    //
    // `nt_hint` has to be resolved from the same `num_threads` the dispatcher
    // will use, and cannot simply be left out of the key: AOCL treats it as
    // part of the reordered layout's identity — the reorder "packed the panel
    // to a width derived from" the thread count, and a GEMM over that buffer
    // on a differently sized pool is refused with `DLP_CLSC_HINT_MISMATCH`.
    // `m_hint` is deliberately not compared against the call's m, so one
    // reorder serves every batch size.
    //
    // bf16/f16 weights never carry sym-quant scales, hence the literal `false`.
    dlp_gemm_hints_t dlp_hints {};
    dlp_metadata_t dlp_fallback_md {};
    dlp_metadata_t *reorder_md = nullptr;
    size_t cache_extra_hash = 0;
    if (aocl_uses_unified_dlp_metadata(
                src_dtype, wei_dtype, /*is_s8_sym_quant_scales=*/false)) {
        reorder_md = aocl_dlp_hints_metadata(
                /*postop_md=*/nullptr, dlp_hints, dlp_fallback_md, num_threads);
    }
    if (reorder_md != nullptr) {
        cache_extra_hash = zendnnl::common::hash_combine(
                cache_extra_hash, dlp_hints.m_hint);
        cache_extra_hash = zendnnl::common::hash_combine(
                cache_extra_hash, dlp_hints.nt_hint);
    }

    for (size_t i = 0; i < bound; ++i) {
        ++stats.total_attempted;

        if (weight[i] == nullptr || K[i] <= 0 || N[i] <= 0 || ldb[i] <= 0) {
            ++stats.skipped_invalid;
            continue;
        }

        // Minimum-row-stride gate: mirrors the same check the dispatch
        // path applies in `group_matmul_direct.cpp` /
        // `group_matmul_fused_moe.cpp`, the CK dispatcher
        // (`custom_kernel/dispatch.cpp`) and the CK warm-pack
        // (`prepack_custom_kernel.cpp`).  Without this guard, an
        // undersized `ldb[i]` (e.g. a caller setting `ldb` below
        // `transB ? K : N` for a non-firing prepack-extras slot) would
        // make `aocl_reorder_bf16bf16f32of32` read past the row stride
        // and silently alias adjacent rows.  The warm-pack must apply
        // the same minimum-ldb rule the runtime applies, so a tail-slot
        // that the dispatcher would refuse cannot be silently warmed
        // with a corrupted reorder.
        const int min_ldb = transB[i] ? K[i] : N[i];
        if (ldb[i] < min_ldb) {
            ++stats.skipped_invalid;
            continue;
        }

        // Mirror `run_dlp(...)`'s `is_weights_const` gate
        // (aocl_kernel.cpp:1700-1702): when the caller flags an expert
        // as variable-weight, the dispatcher takes the no-cache path
        // for that expert, so warming would be wasted.  An empty
        // `is_weights_const` vector means "treat every entry as const"
        // (legacy behaviour for callers that don't pass the field).
        if (!is_weights_const.empty() && i < is_weights_const.size()
                && !is_weights_const[i]) {
            ++stats.skipped_invalid;
            continue;
        }

        // A buffer an in-place custom-kernel pack rewrote holds the CK image,
        // and the dispatcher fails any AOCL call on it, so there is nothing
        // to warm -- and under mixed mode this warm would rewrite it again.
        if (::zendnnl::lowoha::matmul::custom_kernel::weight_packed_in_place(
                    weight[i])) {
            ++stats.skipped_invalid;
            continue;
        }

        // Cache key matches the one `run_dlp(...)` builds for this weight,
        // hints included, so the warmer's MISS populates the same slot a
        // subsequent dispatcher will look up.
        Key_matmul key(transB[i], K[i], N[i], ldb[i], weight[i],
                static_cast<uint32_t>(matmul_algo_t::aocl_dlp_blocked),
                cache_extra_hash);

        void *reordered_unused = nullptr;
        // Honour the return.  The out-of-place (weight_cache_type=1) path
        // returns true, but the mixed-mode in-place path (warm_wct=2) can
        // return false (e.g. interim + fallback aligned_alloc both OOM).  Count
        // a failed reorder as skipped_invalid — matching the sym-quant warmers
        // and the prepack counter contract — instead of silently as packed_ok.
        const bool warmed = (wei_dtype == data_type_t::f16)
                ? reorderAndCacheWeights<uint16_t>(key, weight[i],
                          reordered_unused, K[i], N[i], ldb[i],
                          /*order=*/'r',
                          /*trans=*/(transB[i] ? 't' : 'n'),
                          /*mem_format_b=*/'n',
                          aocl_get_reorder_buf_size_f16f16f16of16,
                          aocl_reorder_f16f16f16of16,
                          /*weight_cache_type=*/warm_wct,
                          /*wei_buffer_capacity_bytes=*/0, reorder_md)
                : reorderAndCacheWeights<int16_t>(key, weight[i],
                          reordered_unused, K[i], N[i], ldb[i],
                          /*order=*/'r',
                          /*trans=*/(transB[i] ? 't' : 'n'),
                          /*mem_format_b=*/'n',
                          aocl_get_reorder_buf_size_bf16bf16f32of32,
                          aocl_reorder_bf16bf16f32of32,
                          /*weight_cache_type=*/warm_wct,
                          /*wei_buffer_capacity_bytes=*/0, reorder_md);
        if (warmed) {
            ++stats.packed_ok;
        } else {
            ++stats.skipped_invalid;
        }
    }
#else
    // AOCL DLP not compiled in — count every reachable entry as skipped.
    (void)wei_dtype;
    stats.total_attempted += static_cast<int>(bound);
    stats.skipped_invalid += static_cast<int>(bound);
#endif

    return status_t::success;
}

// ─────────────────────────────────────────────────────────────────────
// DQ-INT8 symmetric-quant full-weight warm-pack (Gap B).
//
// Mirrors `warm_aocl_weight_cache` but targets the sym-quant
// LRU (`get_aocl_symquant_weight_cache` in aocl_kernel.cpp) used by
// the per-token symmetric DQ-INT8 fallback
// (`aocl_gemm_s8s8s32obf16_sym_quant`).  Key + reorder primitives
// mirror the runtime `run_dlp(...)` sym-quant branch
// (aocl_kernel.cpp:621-674):
//   * `is_s8_sym_quant_scales` per-token shape => `src_grp == K`,
//     so `extra_input_hash = std::hash<int64_t>(K[i])` and
//     `b_quant_op->group_size = K[i]`.
//   * reorder via `aocl_reorder_s8s8s32os32_sym_quant`.
//
// The packed s8 sym-quant layout does not depend on compute_dtype
// (sym vs asym share it), so this single warmer covers both.
// ─────────────────────────────────────────────────────────────────────
status_t warm_aocl_weight_cache_sym_quant(
        const std::vector<const void *> &weight, const std::vector<int> &K,
        const std::vector<int> &N, const std::vector<int> &ldb,
        const std::vector<bool> &transB,
        const std::vector<bool> &is_weights_const, int total_count,
        data_type_t wei_dtype, PackStats &stats, int group_size,
        size_t wei_buffer_capacity_bytes, bool allow_inplace,
        int32_t weight_cache_type) {

    if (total_count <= 0) { return status_t::success; }

    // Production-cache gate — the SAME predicate as the bf16 full-weight
    // warmer, which is the point: the runtime consults the LRU for WC==1, and
    // for WC==2 only under an AUTO in-place mode: mixed mode (where this
    // layout is pre-warmed from the RAW weights before the full-weight
    // in-place mutation), or the custom-kernel mode, which caps the grouped
    // AOCL reorders to out-of-place.
    //
    // A PINNED ALGO leaves WC at 2 with the mixed flag clear, and warming
    // there is worse than useless: cross-warm has already returned early, so
    // there is exactly one layout, and a warm entry would be an OUT-OF-PLACE
    // copy that the runtime then HITS -- costing a full extra copy of every
    // expert and denying the lazy first-call in-place reorder that a pinned
    // ALGO is otherwise entitled to.  Skipping is what `should_warm_weight_
    // cache` already documents for this case, and what bf16 has always done;
    // this warmer was testing `== 0` instead and so kept running.
    if (weight_cache_type < 0) {
        weight_cache_type = matmul_config_t::instance().get_weight_cache();
    } else {
        weight_cache_type = effective_weight_cache_type(weight_cache_type);
    }
    if (!should_warm_weight_cache(weight_cache_type)) {
        return status_t::success;
    }

    const size_t bound = std::min<size_t>({static_cast<size_t>(total_count),
            weight.size(), K.size(), N.size(), ldb.size(), transB.size()});

#if ZENDNNL_DEPENDS_AOCLDLP
    // s8 and packed s4 (GGML Q4_0) share this LRU.  Any other dtype counts
    // every reachable entry as skipped so the PROBE line stays accurate.
    if (wei_dtype != data_type_t::s8 && wei_dtype != data_type_t::s4) {
        stats.total_attempted += static_cast<int>(bound);
        stats.skipped_invalid += static_cast<int>(bound);
        return status_t::success;
    }

    for (size_t i = 0; i < bound; ++i) {
        ++stats.total_attempted;

        if (weight[i] == nullptr || K[i] <= 0 || N[i] <= 0 || ldb[i] <= 0) {
            ++stats.skipped_invalid;
            continue;
        }

        // Minimum-row-stride gate — same rationale as the bf16 warmer.
        const int min_ldb = transB[i] ? K[i] : N[i];
        if (ldb[i] < min_ldb) {
            ++stats.skipped_invalid;
            continue;
        }

        // is_weights_const gate — sym-quant caching only engages for const
        // weights (aocl_kernel.cpp:631-632).
        if (!is_weights_const.empty() && i < is_weights_const.size()
                && !is_weights_const[i]) {
            ++stats.skipped_invalid;
            continue;
        }

        // Cache key matches `run_dlp(...)` (aocl_kernel.cpp:869-877, 913-923).
        // The sym-quant reorder keys on the SOURCE quant-group span `src_grp`:
        //   * per-token  (group_size == 0): src_grp = K[i];
        //   * per-group  (group_size  > 0): src_grp = group_size (= K/G).
        // `extra_input_hash = hash(src_grp)` and `b_quant_op->group_size
        // = src_grp` — byte-identical to the runtime key, so the warmed slot is
        // the one the runtime per-group / per-token call reads.
        const int64_t src_grp = (group_size > 0)
                ? static_cast<int64_t>(group_size)
                : static_cast<int64_t>(K[i]);
        const size_t cache_extra_hash = std::hash<int64_t> {}(src_grp);
        Key_matmul key(transB[i], K[i], N[i], ldb[i], weight[i],
                static_cast<uint32_t>(matmul_algo_t::aocl_dlp_blocked),
                cache_extra_hash);

        // B-side group size now travels inside dlp_metadata_t->b_quant_op
        // (new AOCL DLP reorder API); DLP_SYMM_STAT_QUANT was removed.
        dlp_metadata_t symq_meta = {};
        dlp_quant_op_t symq_b_quant_op = {};
        symq_b_quant_op.quant_op_kind = DLP_QUANT_OP_QUANTIZE;
        symq_b_quant_op.group_size = static_cast<int>(src_grp);
        symq_meta.b_quant_op = &symq_b_quant_op;

        void *reordered_unused = nullptr;
        // `reorderAndCacheWeightsSymQuant` returns `true` when the entry was
        // warmed (cache miss → reorder+insert; or a cache hit, which under
        // `weight_cache_type=1` also falls through to `return true`).  It
        // only returns `false` on an `aligned_alloc` failure in the
        // weight_cache_type 0/2 branches.  Honour the return so a transient
        // reorder failure is reported as `skipped_invalid` instead of being
        // silently counted as a successful pack.
        //
        // Without an in-place warm the prepack materialises a second full
        // copy that the runtime then HITS, so the in-place path is never
        // reached and a declared capacity buys nothing.  But the in-place
        // variant REWRITES the caller's weights, so it is only correct once
        // every other layout has been packed from the raw bytes: exactly the
        // contract `allow_inplace` carries, identical to the bf16 sibling.
        // `warm_wct_for_full_weight` then honours an explicit WC=1, and
        // `wei_inplace_fits` inside the reorder decides whether the declared
        // capacity actually covers the blocked image.
        const int32_t warm_wct = allow_inplace
                ? warm_wct_for_full_weight(weight_cache_type)
                : 1;
        const bool packed_s4 = wei_dtype == data_type_t::s4;
        const bool warmed = packed_s4
                ? reorderAndCacheWeightsSymQuant<int8_t>(key, weight[i],
                          reordered_unused, K[i], N[i], ldb[i],
                          /*order=*/'r',
                          /*trans=*/(transB[i] ? 't' : 'n'),
                          /*mem_format_b=*/'n',
                          aocl_get_reorder_buf_size_s8s4s32os32,
                          aocl_reorder_s8s4s32os32, &symq_meta,
                          /*weight_cache_type=*/warm_wct,
                          wei_buffer_capacity_bytes)
                : reorderAndCacheWeightsSymQuant<int8_t>(key, weight[i],
                          reordered_unused, K[i], N[i], ldb[i],
                          /*order=*/'r',
                          /*trans=*/(transB[i] ? 't' : 'n'),
                          /*mem_format_b=*/'n',
                          aocl_get_reorder_buf_size_s8s8s32os32_sym_quant,
                          aocl_reorder_s8s8s32os32_sym_quant, &symq_meta,
                          /*weight_cache_type=*/warm_wct,
                          wei_buffer_capacity_bytes);
        if (warmed) {
            ++stats.packed_ok;
        } else {
            ++stats.skipped_invalid;
        }
    }
#else
    // AOCL DLP not compiled in — count every reachable entry as skipped.
    (void)wei_dtype;
    stats.total_attempted += static_cast<int>(bound);
    stats.skipped_invalid += static_cast<int>(bound);
#endif

    return status_t::success;
}

// ─────────────────────────────────────────────────────────────────────
// Per-tile AOCL DLP warm-pack for ALGO 3 strict-stable plan.
//
// Mirrors the runtime decomposition in
// group_matmul_n_tile.cpp::execute_tile():
//
//     n_thr_e = tile_thread_count(plan, e, team_size, min_n_tile)
//             = std::max(1, std::min({stable, N[e]/nr_align, team_size}))
//             = std::max(1, std::min(stable, N[e]/nr_align))   [team_size==stable]
//     for tid in [0, n_thr_e):
//         (col_start, col_end) = aligned_n_split(N[e], n_thr_e, tid, nr_align)
//         n_tile = col_end - col_start
//         w_tile = weight[e] + (transB ? col_start*ldb*elem : col_start*elem)
//         key    = (transB, K[e], n_tile, ldb[e], w_tile, aocl_dlp_blocked, 0)
//         reorder + cache
//
// Critically:
//   * `team_size == stable` under the strict-stable plan
//     (group_matmul_n_tile.cpp:1277-1281), so the tile_thread_count
//     `team_size` clamp is a no-op here.
//   * `N[e]/nr_align` clamp protects very narrow experts inside a
//     batch where most experts have larger N — the global narrow-N
//     escape only fires when `stable > max_N/nr_align`, so we still
//     reach this function for a batch with mixed wide/narrow experts
//     and need the per-expert clamp to mirror the runtime.
//
// Per-call invariants (caller responsibility):
//   * `num_threads > 0`, `stable > 0`, `nr_align > 0`.
//   * Caller already verified `stable <= max_N / nr_align`
//     (otherwise the runtime falls back to Sequential and the
//     full-weight warmer above is the right tool).
//
// ─────────────────────────────────────────────────────────────────────
status_t warm_aocl_weight_cache_n_tile(const std::vector<const void *> &weight,
        const std::vector<int> &K, const std::vector<int> &N,
        const std::vector<int> &ldb, const std::vector<bool> &transB,
        const std::vector<bool> &is_weights_const, int total_count,
        data_type_t wei_dtype, int num_threads, int stable, int nr_align,
        PackStats &stats, int32_t weight_cache_type, bool single_tile_inplace) {

    if (total_count <= 0 || num_threads <= 0 || stable <= 0 || nr_align <= 0) {
        return status_t::success;
    }

    // Production-cache gate — same as the full-weight warmer above.
    // If `ZENDNNL_MATMUL_WEIGHT_CACHE != 1`, `run_dlp(...)` won't
    // consult the LRU cache, so warming would be wasted CPU + memory.
    if (weight_cache_type < 0) {
        weight_cache_type = matmul_config_t::instance().get_weight_cache();
    } else {
        weight_cache_type = effective_weight_cache_type(weight_cache_type);
    }
    // Also run under WC==2 in the grouped AUTO mixed-in-place mode so this
    // layout is pre-warmed from the RAW weights before the bf16/f16
    // full-weight AOCL in-place mutation.  Tiles are packed OUT-OF-PLACE
    // (weight_cache_type=1) with one exception: a single full-N BF16 tile is
    // packed in place when the caller passes `single_tile_inplace` (see
    // `tile_cache_type` below).  Apart from that tile, only the full-weight
    // warmer mutates W.
    if (!should_warm_weight_cache(weight_cache_type)) {
        return status_t::success;
    }

    // Reachable-entry bound: `[0, bound)` is the largest range every
    // metadata vector covers.  Compute it once up front so the
    // dtype-skip path and the normal path agree on what `total_attempted`
    // and `skipped_invalid` should sum to.  Bounding by only
    // `weight.size()` (or only `total_count`) in the dtype-skip path
    // would overcount skips when K / N / ldb / transB happen to be
    // shorter than weight.  Mirrors the full-weight warmer above.
    const size_t bound = std::min<size_t>({static_cast<size_t>(total_count),
            weight.size(), K.size(), N.size(), ldb.size(), transB.size()});

#if ZENDNNL_DEPENDS_AOCLDLP
    // BF16/F16 full-precision families share the same sliced-key contract.
    // Other dtypes count every reachable entry as `skipped_invalid` so the
    // PROBE line still surfaces accurate counts.  Note this counts at the
    // EXPERT level (not per tile) since we never enter the per-thread loop on
    // the skip path — `total_attempted` matches the same per-expert
    // granularity to keep the dtype-skip branch comparable to a hypothetical
    // extended path.  Same rationale as the full-weight warmer.
    if (wei_dtype != data_type_t::bf16 && wei_dtype != data_type_t::f16) {
        stats.total_attempted += static_cast<int>(bound);
        stats.skipped_invalid += static_cast<int>(bound);
        return status_t::success;
    }

    // Element size for slice pointer arithmetic.  BF16 and F16 are both
    // 2-byte storage types regardless of transB.
    const size_t wei_elem = sizeof(uint16_t);

    for (size_t i = 0; i < bound; ++i) {
        if (weight[i] == nullptr || K[i] <= 0 || N[i] <= 0 || ldb[i] <= 0) {
            ++stats.total_attempted;
            ++stats.skipped_invalid;
            continue;
        }

        // Minimum-row-stride gate — same rationale as the full-weight
        // warmer above.  The per-tile path slices the weight pointer by
        // `col_start * ldb * elem` (transB) or `col_start * elem`
        // (non-transposed) and then calls the dtype's AOCL reorder with the
        // original `ldb`; an undersized `ldb[i]` would make the reorder read
        // past the row stride and alias neighbouring rows.
        // Counted as `skipped_invalid` at the expert level (no per-tile
        // total_attempted increments here), matching how the basic
        // validity skip above accounts for the same class of failure.
        const int min_ldb = transB[i] ? K[i] : N[i];
        if (ldb[i] < min_ldb) {
            ++stats.total_attempted;
            ++stats.skipped_invalid;
            continue;
        }

        // `is_weights_const` gate: same as full-weight warmer.
        if (!is_weights_const.empty() && i < is_weights_const.size()
                && !is_weights_const[i]) {
            ++stats.total_attempted;
            ++stats.skipped_invalid;
            continue;
        }

        // In-place custom-kernel image: same as full-weight warmer.
        if (::zendnnl::lowoha::matmul::custom_kernel::weight_packed_in_place(
                    weight[i])) {
            ++stats.total_attempted;
            ++stats.skipped_invalid;
            continue;
        }

        // Per-expert participating-thread count, mirroring
        // `execute_tile`'s `tile_thread_count` for the strict-stable plan
        // (the planner forces team_size == stable, so the team_size
        // clamp is implicit).  See the function-header comment for the
        // formula.
        const int align_cap = std::max(1, N[i] / std::max(1, nr_align));
        const int n_thr_e = std::max(1, std::min(stable, align_cap));

        for (int tid = 0; tid < n_thr_e; ++tid) {
            const auto split = aligned_n_split(N[i], n_thr_e, tid, nr_align);
            const int col_start = split.first;
            const int col_end = split.second;
            const int n_tile = col_end - col_start;

            ++stats.total_attempted;

            if (n_tile <= 0) {
                ++stats.skipped_invalid;
                continue;
            }

            // Weight pointer offset matches `execute_tile()`
            // (group_matmul_n_tile.cpp:444-447):
            //   transB == 't': transposed weight has shape [N, K] in
            //                  row-major, ldb=K → col_start advances
            //                  `col_start * ldb` rows of K elements each.
            //   transB == 'n': weight has shape [K, N], ldb=N → col_start
            //                  advances `col_start` columns within a row.
            const size_t wei_off = transB[i]
                    ? static_cast<size_t>(col_start) * ldb[i] * wei_elem
                    : static_cast<size_t>(col_start) * wei_elem;
            const void *w_tile = static_cast<const char *>(weight[i]) + wei_off;

            // Cache key matches what `run_dlp(...)` builds at runtime
            // (aocl_kernel.cpp:1696) when called from `execute_tile()` with
            // sliced (M, n_tile, K, w_tile, ldb).  Symmetric-quant
            // `extra_input_hash` is 0 because the strict-stable plan is
            // BF16/F16 full-precision (no symmetric-quant code path engaged).
            Key_matmul key(transB[i], K[i], n_tile, ldb[i], w_tile,
                    static_cast<uint32_t>(matmul_algo_t::aocl_dlp_blocked),
                    /*extra_input_hash=*/0);

            void *reordered_unused = nullptr;
            // Per-tile packs stay out of place: their keys are slices, and
            // the full-weight prompt reorder is the one in-place mutation.
            // The exception is a single tile that covers all of N.  Its key
            // is the full-weight key, so an out-of-place insert here makes
            // the later in-place warm a cache hit and the caller buffer
            // stays raw.  The caller passes `single_tile_inplace` only when
            // it may mutate the weights (`mixed_inplace_for_wei`), so this
            // BF16 single tile is written in place only in that mode.
            // F16 stays out of place: a CK-refused f16 weight must not be
            // rewritten while a later supported call can still read it raw.
            // The mixed-mode licence is process-wide; a call capped below 2
            // (e.g. an explicit non-native BF16 raw reader holding
            // weight_raw_read_guard) must keep its weights raw.
            const int tile_cache_type
                    = (n_thr_e == 1 && wei_dtype == data_type_t::bf16
                              && single_tile_inplace && weight_cache_type == 2)
                    ? 2
                    : 1;
            // Honour the return, as the three sibling warmers do. It is
            // false on an allocation failure, and `skipped_invalid == 0` is
            // what the mixed-in-place path tests before it decides the
            // cross-warm was complete enough to mutate the caller's weights.
            const bool warmed = (wei_dtype == data_type_t::f16)
                    ? reorderAndCacheWeights<uint16_t>(key, w_tile,
                              reordered_unused, K[i], n_tile, ldb[i],
                              /*order=*/'r',
                              /*trans=*/(transB[i] ? 't' : 'n'),
                              /*mem_format_b=*/'n',
                              aocl_get_reorder_buf_size_f16f16f16of16,
                              aocl_reorder_f16f16f16of16, tile_cache_type)
                    : reorderAndCacheWeights<int16_t>(key, w_tile,
                              reordered_unused, K[i], n_tile, ldb[i],
                              /*order=*/'r',
                              /*trans=*/(transB[i] ? 't' : 'n'),
                              /*mem_format_b=*/'n',
                              aocl_get_reorder_buf_size_bf16bf16f32of32,
                              aocl_reorder_bf16bf16f32of32, tile_cache_type);
            if (!warmed) {
                ++stats.skipped_invalid;
                continue;
            }
            ++stats.packed_ok;
        }
    }
#else
    // AOCL DLP not compiled in — count every reachable entry as skipped.
    (void)wei_dtype;
    (void)num_threads;
    (void)stable;
    (void)nr_align;
    stats.total_attempted += static_cast<int>(bound);
    stats.skipped_invalid += static_cast<int>(bound);
#endif

    return status_t::success;
}

// ─────────────────────────────────────────────────────────────────────
// DQ-INT8 per-tile AOCL DLP warm-pack — sym-quant sibling of
// `warm_aocl_weight_cache_n_tile`.
//
// Used by ALGO 3 (n_tile_execute) when the int8 custom kernel is OFF /
// CK-ineligible and the decode path falls back to the AOCL DLP
// `s8s8s32os32_sym_quant` reorder per N-tile.  It is the per-tile
// analogue of `warm_aocl_weight_cache_sym_quant` (full-weight)
// and shares the EXACT per-tile N-decomposition of the bf16
// `..._n_tile` warmer above (the N-slicing is dtype-agnostic — it is
// the planner's strict-stable tile split), differing only in:
//   * dtype gate: `wei_dtype == s8` (vs bf16);
//   * element size: s8 weight is 1 byte/elem (vs 2 for bf16) — used
//     for the per-tile pointer slice arithmetic;
//   * reorder: `reorderAndCacheWeightsSymQuant<int8_t>` with the
//     `s8s8s32os32_sym_quant` buf-size / reorder fns + a
//     `dlp_metadata_t{b_quant_op->group_size=K[i]}`;
//   * cache key: `extra_input_hash = hash(K[i])` (matching the runtime
//     per-token symmetric shape `src_grp == K`), vs 0 for bf16.
// The (K, n_tile, ldb, w_tile, transB) portion of the key is identical
// to the bf16 per-tile key, so it lines up with what `execute_tile()` /
// `run_dlp()` build at run time for the sliced sym-quant reorder.
status_t warm_aocl_weight_cache_n_tile_sym_quant(
        const std::vector<const void *> &weight, const std::vector<int> &K,
        const std::vector<int> &N, const std::vector<int> &ldb,
        const std::vector<bool> &transB,
        const std::vector<bool> &is_weights_const, int total_count,
        data_type_t wei_dtype, int num_threads, int stable, int nr_align,
        PackStats &stats, int group_size, int32_t weight_cache_type) {

    if (total_count <= 0 || num_threads <= 0 || stable <= 0 || nr_align <= 0) {
        return status_t::success;
    }

    if (weight_cache_type < 0) {
        weight_cache_type = matmul_config_t::instance().get_weight_cache();
    } else {
        weight_cache_type = effective_weight_cache_type(weight_cache_type);
    }
    // Out-of-place warmer: also run under WC==2 in the grouped AUTO
    // mixed-in-place mode so this layout is pre-warmed from the RAW weights
    // before the bf16 full-weight AOCL in-place mutation.  Stays
    // OUT-OF-PLACE (the reorderAndCacheWeights call below keeps
    // weight_cache_type=1); only the bf16 full-weight warmer mutates W.
    if (!should_warm_weight_cache(weight_cache_type)) {
        return status_t::success;
    }

    const size_t bound = std::min<size_t>({static_cast<size_t>(total_count),
            weight.size(), K.size(), N.size(), ldb.size(), transB.size()});

#if ZENDNNL_DEPENDS_AOCLDLP
    // s8 and packed s4 share this per-tile LRU.  Any other dtype counts
    // every reachable entry as skipped so the PROBE line stays accurate
    // (per-expert granularity, matching the bf16 `..._n_tile` skip path).
    if (wei_dtype != data_type_t::s8 && wei_dtype != data_type_t::s4) {
        stats.total_attempted += static_cast<int>(bound);
        stats.skipped_invalid += static_cast<int>(bound);
        return status_t::success;
    }

    // s8 weight is 1 byte/elem (vs 2 for the bf16 per-tile warmer).
    const size_t wei_elem = sizeof(int8_t);

    for (size_t i = 0; i < bound; ++i) {
        if (weight[i] == nullptr || K[i] <= 0 || N[i] <= 0 || ldb[i] <= 0) {
            ++stats.total_attempted;
            ++stats.skipped_invalid;
            continue;
        }
        const int min_ldb = transB[i] ? K[i] : N[i];
        if (ldb[i] < min_ldb) {
            ++stats.total_attempted;
            ++stats.skipped_invalid;
            continue;
        }
        if (!is_weights_const.empty() && i < is_weights_const.size()
                && !is_weights_const[i]) {
            ++stats.total_attempted;
            ++stats.skipped_invalid;
            continue;
        }

        // Per-expert participating-thread count — identical decomposition
        // to the bf16 `..._n_tile` warmer (planner strict-stable split).
        const int align_cap = std::max(1, N[i] / std::max(1, nr_align));
        const int n_thr_e = std::max(1, std::min(stable, align_cap));

        for (int tid = 0; tid < n_thr_e; ++tid) {
            // Packed s4 snaps column bounds to even nibbles, matching
            // execute_tile's n_split_for_tile(..., even_boundaries=true).
            const bool packed_s4 = wei_dtype == data_type_t::s4;
            const auto split = packed_s4
                    ? n_split_for_tile(N[i], n_thr_e, tid, nr_align,
                              /*even_boundaries=*/true)
                    : aligned_n_split(N[i], n_thr_e, tid, nr_align);
            const int col_start = split.first;
            const int col_end = split.second;
            const int n_tile = col_end - col_start;

            ++stats.total_attempted;

            if (n_tile <= 0) {
                ++stats.skipped_invalid;
                continue;
            }

            const size_t wei_off = packed_s4
                    ? packed_s4_col_byte_off(col_start, ldb[i], transB[i])
                    : (transB[i] ? static_cast<size_t>(col_start) * ldb[i]
                                              * wei_elem
                                 : static_cast<size_t>(col_start) * wei_elem);
            const void *w_tile = static_cast<const char *>(weight[i]) + wei_off;

            // Sym-quant per-tile key: same (transB, K, n_tile, ldb, w_tile)
            // as the bf16 per-tile key, plus `extra_input_hash = hash(src_grp)`
            // matching the runtime `run_dlp(...)` sym-quant key.  `src_grp` is
            // the SOURCE quant-group span, which is N-independent, so it is the
            // same per-token (K[i]) / per-group (group_size = K/G) value the
            // full-weight sym-quant warmer uses — the N-tile slicing only
            // changes n_tile / w_tile, never src_grp.
            const int64_t src_grp = (group_size > 0)
                    ? static_cast<int64_t>(group_size)
                    : static_cast<int64_t>(K[i]);
            const size_t cache_extra_hash = std::hash<int64_t> {}(src_grp);
            Key_matmul key(transB[i], K[i], n_tile, ldb[i], w_tile,
                    static_cast<uint32_t>(matmul_algo_t::aocl_dlp_blocked),
                    cache_extra_hash);

            // B-side group size now travels inside dlp_metadata_t->b_quant_op
            // (new AOCL DLP reorder API); DLP_SYMM_STAT_QUANT was removed.
            dlp_metadata_t symq_meta = {};
            dlp_quant_op_t symq_b_quant_op = {};
            symq_b_quant_op.quant_op_kind = DLP_QUANT_OP_QUANTIZE;
            symq_b_quant_op.group_size = static_cast<int>(src_grp);
            symq_meta.b_quant_op = &symq_b_quant_op;

            void *reordered_unused = nullptr;
            // See the full-weight sym-quant warmer above: `false` is only
            // reachable on the alloc-failure paths of weight_cache_type 0/2
            // (unused here), so this is always `true` today.  Honour it so a
            // future failure is counted as `skipped_invalid`, not packed_ok.
            const bool warmed = packed_s4
                    ? reorderAndCacheWeightsSymQuant<int8_t>(key, w_tile,
                              reordered_unused, K[i], n_tile, ldb[i],
                              /*order=*/'r',
                              /*trans=*/(transB[i] ? 't' : 'n'),
                              /*mem_format_b=*/'n',
                              aocl_get_reorder_buf_size_s8s4s32os32,
                              aocl_reorder_s8s4s32os32, &symq_meta,
                              /*weight_cache_type=*/1)
                    : reorderAndCacheWeightsSymQuant<int8_t>(key, w_tile,
                              reordered_unused, K[i], n_tile, ldb[i],
                              /*order=*/'r',
                              /*trans=*/(transB[i] ? 't' : 'n'),
                              /*mem_format_b=*/'n',
                              aocl_get_reorder_buf_size_s8s8s32os32_sym_quant,
                              aocl_reorder_s8s8s32os32_sym_quant, &symq_meta,
                              /*weight_cache_type=*/1);
            if (warmed) {
                ++stats.packed_ok;
            } else {
                ++stats.skipped_invalid;
            }
        }
    }
#else
    (void)wei_dtype;
    (void)num_threads;
    (void)stable;
    (void)nr_align;
    stats.total_attempted += static_cast<int>(bound);
    stats.skipped_invalid += static_cast<int>(bound);
#endif

    return status_t::success;
}

// ─────────────────────────────────────────────────────────────────────
// W4A8 full-weight AOCL DLP warm-pack.
//
// Used by full-N ALGOs 1/2/5/6. `algo` must match the runtime
// `resolve_w4a8_backend` decision: blocked DLP warms the native-s4 cache, while
// plain DLP first expands s4→s8 and warms the simulated path's caches.
// ALGO 3 uses the separate per-N-tile warmer below for either mode.
status_t warm_aocl_weight_cache_w4a8(const std::vector<const void *> &weight,
        const std::vector<int> &K, const std::vector<int> &N,
        const std::vector<int> &ldb, const std::vector<bool> &transB,
        const std::vector<bool> &is_weights_const, int total_count,
        data_type_t wei_dtype, int group_size, PackStats &stats,
        matmul_algo_t algo, int32_t weight_cache_type) {
    if (total_count <= 0) { return status_t::success; }

    // W4A8 uses out-of-place cache only (s4->s8 cannot mutate in place).
    if (weight_cache_type < 0) {
        weight_cache_type = matmul_config_t::instance().get_weight_cache();
    } else {
        weight_cache_type = effective_weight_cache_type(weight_cache_type);
    }
    if (weight_cache_type == 0) { return status_t::success; }

    const size_t bound = std::min<size_t>({static_cast<size_t>(total_count),
            weight.size(), K.size(), N.size(), ldb.size(), transB.size()});

#if ZENDNNL_DEPENDS_AOCLDLP
    if (wei_dtype != data_type_t::s4) {
        stats.total_attempted += static_cast<int>(bound);
        stats.skipped_invalid += static_cast<int>(bound);
        return status_t::success;
    }

    for (size_t i = 0; i < bound; ++i) {
        ++stats.total_attempted;
        if (weight[i] == nullptr || K[i] <= 0 || N[i] <= 0 || ldb[i] <= 0) {
            ++stats.skipped_invalid;
            continue;
        }
        if (!is_weights_const.empty() && i < is_weights_const.size()
                && !is_weights_const[i]) {
            ++stats.skipped_invalid;
            continue;
        }

        const int k = K[i], n = N[i];
        const int sym_group_size = (group_size > 0) ? group_size : k;

        // Build the same cache key the runtime uses in run_dlp's W4A8 path.
        const int64_t src_grp = static_cast<int64_t>(sym_group_size);
        Key_matmul key(transB[i], k, n, ldb[i], weight[i],
                static_cast<uint32_t>(matmul_algo_t::aocl_dlp_blocked),
                std::hash<int64_t> {}(src_grp));

        // Plain-s8 LRU first on the aocl_dlp simulated path only.
        if (algo == matmul_algo_t::aocl_dlp) {
            void *s8_unused = nullptr;
            w4a8_cvt_and_cache_plain_s8(key,
                    static_cast<const int8_t *>(weight[i]), s8_unused, k, n,
                    ldb[i], transB[i] == true);
        }

        // Blocked reorder; algo must match runtime w4a8_algo_for verdict.
        void *reordered = nullptr;
        w4a8ReorderAndCacheWeightsAocl(key,
                static_cast<const int8_t *>(weight[i]), reordered, k, n, ldb[i],
                /*is_weights_const=*/true, /*order=*/'r', transB[i] ? 't' : 'n',
                wei_dtype, data_type_t::s8,
                /*weight_cache_type=*/1, sym_group_size, algo);

        if (reordered != nullptr) {
            ++stats.packed_ok;
        } else {
            ++stats.skipped_invalid;
        }
    }
#else
    (void)wei_dtype;
    (void)group_size;
    (void)algo;
    stats.total_attempted += static_cast<int>(bound);
    stats.skipped_invalid += static_cast<int>(bound);
#endif
    return status_t::success;
}

// W4A8 per-N-tile warm-pack for ALGO 3. Native mode slices packed S4
// directly; simulated mode populates the plain-S8 LRU first. Both modes then
// warm the matching per-tile blocked cache.
status_t warm_aocl_weight_cache_n_tile_w4a8(
        const std::vector<const void *> &weight, const std::vector<int> &K,
        const std::vector<int> &N, const std::vector<int> &ldb,
        const std::vector<bool> &transB,
        const std::vector<bool> &is_weights_const, int total_count,
        data_type_t wei_dtype, int num_threads, int stable, int nr_align,
        int group_size, PackStats &stats, matmul_algo_t algo,
        int32_t weight_cache_type) {
    if (total_count <= 0 || num_threads <= 0 || stable <= 0 || nr_align <= 0
            || group_size <= 0) {
        return status_t::success;
    }

    if (weight_cache_type < 0) {
        weight_cache_type = matmul_config_t::instance().get_weight_cache();
    } else {
        weight_cache_type = effective_weight_cache_type(weight_cache_type);
    }
    if (weight_cache_type == 0) { return status_t::success; }

    const size_t bound = std::min<size_t>({static_cast<size_t>(total_count),
            weight.size(), K.size(), N.size(), ldb.size(), transB.size()});

#if ZENDNNL_DEPENDS_AOCLDLP
    if (wei_dtype != data_type_t::s4) {
        stats.total_attempted += static_cast<int>(bound);
        stats.skipped_invalid += static_cast<int>(bound);
        return status_t::success;
    }

    for (size_t i = 0; i < bound; ++i) {
        if (weight[i] == nullptr || K[i] <= 0 || N[i] <= 0 || ldb[i] <= 0) {
            ++stats.total_attempted;
            ++stats.skipped_invalid;
            continue;
        }
        if (!is_weights_const.empty() && i < is_weights_const.size()
                && !is_weights_const[i]) {
            ++stats.total_attempted;
            ++stats.skipped_invalid;
            continue;
        }

        const int k = K[i], n = N[i];

        // Same full-K fallback the full-weight warmer applies: `group_size`
        // is 0 for a per-channel scale, but the runtime keys on
        // `sym_quant_group_size`, which returns K in that case. Without this
        // the warm wrote hash(0) and every runtime lookup missed on hash(K),
        // leaving a full extra weight copy resident and never read.
        // `group_size > 0` is guaranteed by the early return at the top of
        // this function, so no full-K fallback is needed here.
        const int64_t src_grp = static_cast<int64_t>(group_size);
        const bool native = w4a8_uses_native_s4(algo);
        void *s8_buf = nullptr;
        if (!native) {
            // ── Plain cache: s4→s8 plain expansion into dedicated plain-s8 LRU ─
            Key_matmul w4a8_key(transB[i], k, n, ldb[i], weight[i],
                    static_cast<uint32_t>(matmul_algo_t::aocl_dlp_blocked),
                    std::hash<int64_t> {}(src_grp));
            w4a8_cvt_and_cache_plain_s8(w4a8_key,
                    static_cast<const int8_t *>(weight[i]), s8_buf, k, n,
                    ldb[i], transB[i] == true);

            if (s8_buf == nullptr) {
                ++stats.total_attempted;
                ++stats.skipped_invalid;
                continue;
            }
        }

        // Per-tile blocked reorder (matches runtime run_dlp).
        const int tile_ldb = native ? ldb[i] : n;
        const bool tile_transB = native ? (transB[i] == true) : false;
        const int align_cap = std::max(1, n / std::max(1, nr_align));
        const int n_thr_e = std::max(1, std::min(stable, align_cap));

        for (int tid = 0; tid < n_thr_e; ++tid) {
            const auto split = n_split_for_tile(n, n_thr_e, tid, nr_align,
                    /*even_boundaries=*/native);
            const int col_start = split.first;
            const int col_end = split.second;
            const int n_tile = col_end - col_start;

            ++stats.total_attempted;

            if (n_tile <= 0) {
                ++stats.skipped_invalid;
                continue;
            }

            const void *w_tile = native
                    ? static_cast<const void *>(
                              static_cast<const char *>(weight[i])
                              + packed_s4_col_byte_off(
                                      col_start, ldb[i], tile_transB))
                    : static_cast<const void *>(
                              static_cast<const char *>(s8_buf)
                              + static_cast<size_t>(col_start)
                                      * sizeof(int8_t));

            Key_matmul tile_key(tile_transB, k, n_tile, tile_ldb, w_tile,
                    static_cast<uint32_t>(matmul_algo_t::aocl_dlp_blocked),
                    std::hash<int64_t> {}(src_grp));

            apilog_verbose("[W4A8.prepack.ntile] expert=", i, " tid=", tid,
                    " native=", native ? 1 : 0, " col_start=", col_start,
                    " n_tile=", n_tile, " K=", k, " tile_ldb=", tile_ldb,
                    " group_size=", group_size,
                    " w_tile_ptr=", static_cast<const void *>(w_tile));

            dlp_metadata_t symq_meta = {};
            dlp_quant_op_t symq_b_quant_op = {};
            symq_b_quant_op.quant_op_kind = DLP_QUANT_OP_QUANTIZE;
            symq_b_quant_op.group_size = static_cast<int>(src_grp);
            symq_meta.b_quant_op = &symq_b_quant_op;

            void *reordered = nullptr;
            if (native) {
                w4a8ReorderAndCacheWeightsAocl(tile_key,
                        static_cast<const int8_t *>(w_tile), reordered, k,
                        n_tile, tile_ldb, /*is_weights_const=*/true,
                        /*order=*/'r', /*trans=*/tile_transB ? 't' : 'n',
                        data_type_t::s4, data_type_t::s8,
                        /*weight_cache_type=*/1, static_cast<int>(src_grp),
                        algo);
            } else {
                reorderAndCacheWeightsSymQuant<int8_t>(tile_key, w_tile,
                        reordered, k, n_tile, tile_ldb, /*order=*/'r',
                        /*trans=*/'n', /*mem_format_b=*/'n',
                        aocl_get_reorder_buf_size_s8s8s32os32_sym_quant,
                        aocl_reorder_s8s8s32os32_sym_quant, &symq_meta,
                        /*weight_cache_type=*/1);
            }

            if (reordered != nullptr) {
                ++stats.packed_ok;
            } else {
                ++stats.skipped_invalid;
            }
        }
    }
#else
    (void)wei_dtype;
    (void)num_threads;
    (void)stable;
    (void)nr_align;
    (void)group_size;
    (void)algo;
    stats.total_attempted += static_cast<int>(bound);
    stats.skipped_invalid += static_cast<int>(bound);
#endif
    return status_t::success;
}

} // namespace aocl_dlp
} // namespace group_matmul_prepack
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
