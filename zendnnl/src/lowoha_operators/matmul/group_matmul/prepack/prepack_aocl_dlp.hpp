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

/// AOCL DLP weight pack warm-up — `group_matmul/prepack/` backend
/// helper that preloads the per-process AOCL DLP reorder cache for
/// every expert in `[0, total_count)` ahead of inference, so
/// subsequent group_matmul / fused-MoE dispatches never pay a reorder
/// cost regardless of which expert gets routed.  Symmetric with the
/// custom-kernel `warm_pack_all_custom_kernel_experts` in
/// `prepack/prepack_custom_kernel.hpp`.
///
/// Implementation note: the helper lives in `group_matmul/prepack/`
/// (not `backends/aocl/`) so the shared AOCL kernel files stay
/// untouched.  It uses only the public API surface of
/// `aocl_kernel.hpp` (specifically `reorderAndCacheWeights<T>`) plus
/// the AOCL DLP libdlp reorder primitives.  Per-call HIT/MISS counts
/// are NOT tracked on the AOCL side because the per-dtype LRU cache
/// is private to `aocl_kernel.cpp`; we only report total
/// pack-attempts and skip-invalid counts at the apilog probe line.
///
/// Called by the per-ALGO functions in `prepack/prepack.cpp` (which
/// own the env-knob / fingerprint / inner-kernel detection); this
/// header is the backend-specific surface, agnostic to scheduling
/// ALGO and to whether the upstream caller is fused-MoE or plain
/// group_matmul.

#ifndef ZENDNNL_GROUP_MATMUL_PREPACK_AOCL_DLP_HPP
#define ZENDNNL_GROUP_MATMUL_PREPACK_AOCL_DLP_HPP

#include <vector>

#include "common/data_types.hpp"
#include "common/error_status.hpp"
#include "lowoha_operators/matmul/backends/aocl/aocl_kernel.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace group_matmul_prepack {
namespace aocl_dlp {

using zendnnl::common::data_type_t;
using zendnnl::error_handling::status_t;

/// PROBE counters for the AOCL DLP warm-pack.  Reported in the
/// fused-MoE entry's `[GRP_MATMUL.PREPACK]` line so a model-level run
/// can see at a glance how many entries the helper actually touched
/// and how many were rejected.  HIT/MISS is intentionally not tracked
/// here — that would require modifying `aocl_kernel.cpp` to expose
/// the private LRU cache, and the user wants
/// `backends/aocl/aocl_kernel.{hpp,cpp}` left strictly alone.
struct PackStats {
    int total_attempted = 0;
    int packed_ok = 0;
    int skipped_invalid = 0;
};

/// Pre-populate the AOCL DLP weight reorder cache for every expert
/// in `[0, total_count)`.  Same purpose as the custom-kernel
/// `warm_pack_all_custom_kernel_experts(...)` — eliminate the
/// per-decode-step pack-cost spike when an expert is routed for the
/// first time mid-inference.  Idempotent; cached entries fast-path
/// inside `reorderAndCacheWeights<int16_t>(...)`.
///
/// Currently supports `wei_dtype in {data_type_t::bf16, data_type_t::f16}`;
/// any other dtype causes the helper to count every entry as `skipped_invalid`
/// and return success without touching the cache.  Adding f32/int8 is a
/// one-branch extension when a workload demands it.
///
/// Defensive `min()` against every metadata-vector size so a
/// framework that passes `weight[]` at total_matmul but
/// `K[]`/`N[]`/`ldb[]` at active_matmul still works — the helper
/// only packs experts where every metadata vector reaches that
/// index.  Per-entry pack failures (null weight, OOM during
/// reorder, dtype mismatch) are counted in
/// `stats.skipped_invalid` and ignored, so a transient error on a
/// non-fired slot can't break the inference call.
///
/// Production-parity gates:
///
///   * `is_weights_const[i]` — `run_dlp(...)` only enters the AOCL
///     reorder cache when this is `true` for the expert (see
///     aocl_kernel.cpp:1700-1702).  The warmer mirrors that gate so
///     experts the dispatcher will not cache also won't be packed
///     here — counted as `skipped_invalid` to keep telemetry
///     consistent.  Pass an empty vector to disable the check (every
///     entry treated as const, the legacy behaviour).
///
///   * `matmul_config_t::instance().get_weight_cache()` — when the
///     environment variable `ZENDNNL_MATMUL_WEIGHT_CACHE=0` (or the
///     config is otherwise overridden) `reorderAndCacheWeights<T>`
///     takes the in-place / no-cache branch (`weight_cache_type=0`)
///     so persistent caching is off across the entire process.  The
///     warmer detects this once at entry and short-circuits with
///     `total_attempted = 0` so no work is wasted.
///
/// Thread-safety: same as the underlying
/// `reorderAndCacheWeights<T>` — runs single-threaded on the
/// caller's thread, takes the AOCL pack mutex per entry.  Safe to
/// call before an OMP parallel region; callers must NOT invoke
/// this concurrently with any in-flight `run_dlp(...)` or
/// `clear_aocl_matmul_weight_caches()` on other threads.
/// `src_dtype` participates because the gemm-hint decision is made on the
/// (src, wei) pair via `aocl_uses_unified_dlp_metadata` — the same predicate
/// `run_dlp(...)` uses.  Hinting where the dispatcher does not, or the
/// reverse, populates a key it never queries.
///
/// `num_threads` must be the value the dispatcher will run this weight under:
/// with `ZENDNNL_DLP_M_HINT` enabled (> 0) the runtime keys on `m_hint`
/// and `nt_hint` and reorders under them, and AOCL treats `nt_hint` as part of
/// the reordered layout's identity.  Warming under a different count populates
/// a key the dispatcher never queries.  `0` resolves it the same way
/// `run_dlp(...)` does for a caller that passed no thread count.
///
/// `allow_inplace = false` forces the out-of-place reorder even under WC=2
/// mixed mode.  The in-place variant REWRITES the caller's weight buffer, so
/// a caller that cannot prove every other layout has already been packed from
/// the raw weights must opt out.
status_t warm_aocl_weight_cache(const std::vector<const void *> &weight,
        const std::vector<int> &K, const std::vector<int> &N,
        const std::vector<int> &ldb, const std::vector<bool> &transB,
        const std::vector<bool> &is_weights_const, int total_count,
        data_type_t src_dtype, data_type_t wei_dtype, PackStats &stats,
        int32_t num_threads = 0, bool allow_inplace = true,
        int32_t weight_cache_type = -1);

/// Per-tile variant of `warm_aocl_weight_cache`, sized for
/// ALGO 3 n_tile_execute's strict-stable plan
/// (`ZENDNNL_GRP_MATMUL_AOCL_STABLE_NTILE=1`, default).
///
/// The strict-stable plan (group_matmul_n_tile.cpp `plan_group_n_tile`,
/// strict-stable branch) forces every expert team to exactly
/// `stable = aocl_stable_n_thr(num_threads)` participating threads,
/// then `execute_tile()` partitions each expert's `[0, N[e])` columns via
/// `aligned_n_split(N[e], stable_e, tid, nr_align)` where
/// `stable_e = min(stable, N[e]/nr_align, num_threads)` accounts for
/// the per-expert `tile_thread_count` clamps.  Each tile builds an
/// AOCL DLP cache key from the SLICED weight pointer, sliced N
/// (= `n_tile`), and unchanged K/ldb/transB — so the legacy
/// full-weight `warm_aocl_weight_cache` populates a key the
/// runtime never queries (silent miss / wasted reorders).
///
/// This warmer mirrors the runtime decomposition so every BF16/F16 key the
/// runtime builds at ALGO 3 dispatch time has a populated entry in the AOCL
/// LRU after warm-up.
///
/// Callers (today: `prepack_n_tile` only) should fall back to
/// the full-weight `warm_aocl_weight_cache` when:
///   * `ZENDNNL_GRP_MATMUL_AOCL_STABLE_NTILE=0` (legacy dynamic plan
///     — per-call n_thr varies, no single per-tile key set matches
///     all calls; legacy full-weight warm preserves the old
///     partial-coverage behaviour).
///   * Narrow-N escape: `stable * nr_align > max_N` — planner
///     routes to Sequential which uses the full-weight key; per-tile
///     warm would populate keys the runtime never queries.
///   * `num_threads <= 0` (no thread context passed).
///
/// Per-tile total memory ≈ full-weight total memory (one large
/// reorder buffer per expert split into `stable` smaller buffers).
/// Per-tile reorder count = `total_count * effective_stable` vs
/// full-weight `total_count`; the AOCL reorder primitives fast-path
/// on duplicate keys so re-warming an already-cached tile is free.
///
/// `single_tile_inplace` (default false): when true, a BF16 expert whose
/// plan is ONE full-N tile is packed in place, provided the call's
/// effective `weight_cache_type` is also 2.  The caller sets the flag only
/// when the weights may be mutated (`mixed_inplace_for_wei`), which reads
/// the process-wide mode alone; the effective-mode check keeps a call
/// capped below 2 raw.  All other tiles stay out of place.
status_t warm_aocl_weight_cache_n_tile(const std::vector<const void *> &weight,
        const std::vector<int> &K, const std::vector<int> &N,
        const std::vector<int> &ldb, const std::vector<bool> &transB,
        const std::vector<bool> &is_weights_const, int total_count,
        data_type_t wei_dtype, int num_threads, int stable, int nr_align,
        PackStats &stats, int32_t weight_cache_type = -1,
        bool single_tile_inplace = false);

/// DQ-INT8 symmetric-quant full-weight warmer (Gap B — int8/bf16
/// cross-warm parity).  Sibling of `warm_aocl_weight_cache`
/// for the `wei_dtype == s8` per-token symmetric dynamic-quant path
/// (`aocl_gemm_s8s8s32obf16_sym_quant`).  Used by ALGO 3's
/// decode -> prompt cross-warm so the first post-CK ALGO 1 prompt call
/// no longer pays the lazy sym-quant reorder on a cache miss.
///
/// Populates the dedicated sym-quant LRU (`get_aocl_symquant_weight_cache`
/// inside `aocl_kernel.cpp`) with a key byte-identical to what the
/// runtime `run_dlp(...)` builds for the per-token symmetric shape:
///   * `extra_input_hash = std::hash<int64_t>(src_grp)` with
///     `src_grp == K[i]` for per-token scales (`run_src_scale_nelems
///     == M`), the only DQ-INT8 shape the N-tile path accepts.
///   * the reorder runs through `aocl_reorder_s8s8s32os32_sym_quant`
///     with `b_quant_op->group_size = K[i]`.
///
/// `compute_dtype` (s8 / u8) is NOT a key input on the AOCL sym-quant
/// reorder — the packed s8 layout is identical for sym and asym — so
/// this warmer covers both compute families.  Same production-parity
/// gates as the bf16 full-weight warmer (weight-cache type,
/// min-ldb, is_weights_const).  No-op (counts skips) when
/// `wei_dtype != s8` or AOCL DLP is not compiled in.
///
/// `group_size` selects the sym-quant quant-group granularity, matching
/// the runtime `run_dlp(...)` key derivation
/// (`src_grp = K / (src_scale_nelems / M)`):
///   * `0` (default) — PER-TOKEN: `src_grp = K[i]`, so
///     `extra_input_hash = hash(K[i])` and `b_quant_op->group_size
///     = K[i]`.  Byte-identical to the original per-token warmer; every
///     existing caller keeps the default.
///   * `> 0`         — PER-GROUP: `src_grp = group_size` (= K/G), so
///     `extra_input_hash = hash(group_size)` and `group_size` drives the
///     reorder — the exact key a per-group `{M,G}` src / `{G,N}` wei
///     call builds at runtime.  Warms the AOCL fallback a per-group layer
///     routed to ALGO 1/2/5/6 (or an ALGO-3 CK-refused expert) will read.
///
/// `wei_buffer_capacity_bytes` is what the caller GUARANTEES is writable at
/// each expert's weight pointer; `allow_inplace = false` refuses the in-place
/// reorder regardless, on the same contract as the bf16 sibling above — it
/// rewrites the caller's weight buffer, so only a caller that can prove every
/// other layout has already been packed from the raw weights may permit it.
status_t warm_aocl_weight_cache_sym_quant(
        const std::vector<const void *> &weight, const std::vector<int> &K,
        const std::vector<int> &N, const std::vector<int> &ldb,
        const std::vector<bool> &transB,
        const std::vector<bool> &is_weights_const, int total_count,
        data_type_t wei_dtype, PackStats &stats, int group_size = 0,
        size_t wei_buffer_capacity_bytes = 0, bool allow_inplace = true,
        int32_t weight_cache_type = -1);

/// DQ-INT8 symmetric-quant PER-TILE warmer — per-tile sibling of
/// `warm_aocl_weight_cache_sym_quant`, and the sym-quant
/// analogue of `warm_aocl_weight_cache_n_tile`.  Used by ALGO 3
/// (n_tile_execute) when the int8 custom kernel is OFF / CK-ineligible and
/// the decode path falls back to the AOCL DLP `s8s8s32os32_sym_quant`
/// reorder per N-tile.  Shares the EXACT strict-stable per-tile
/// N-decomposition of the bf16 `..._n_tile` warmer (`stable` /
/// `nr_align` / `aligned_n_split` / per-expert `N[i]/nr_align` clamp);
/// differs only in the s8 dtype gate, 1-byte element size for the
/// per-tile pointer slice, the `s8s8s32os32_sym_quant` reorder, and the
/// `extra_input_hash = hash(K[i])` per-token key.  No-op (counts skips)
/// when `wei_dtype != s8` or AOCL DLP is not compiled in.
/// `group_size` selects the sym-quant quant-group granularity exactly as
/// the full-weight `warm_aocl_weight_cache_sym_quant` sibling
/// (0 = per-token `src_grp = K[i]`; > 0 = per-group `src_grp = group_size`
/// = K/G).  Used for the ALGO-3 CK-off per-group decode fallback (each
/// N-tile reorders its sliced weight through the per-group sym-quant key).
status_t warm_aocl_weight_cache_n_tile_sym_quant(
        const std::vector<const void *> &weight, const std::vector<int> &K,
        const std::vector<int> &N, const std::vector<int> &ldb,
        const std::vector<bool> &transB,
        const std::vector<bool> &is_weights_const, int total_count,
        data_type_t wei_dtype, int num_threads, int stable, int nr_align,
        PackStats &stats, int group_size = 0, int32_t weight_cache_type = -1);

/// W4A8 full-weight warm for ALGOs 1/2/5/6. @param algo must match runtime.
status_t warm_aocl_weight_cache_w4a8(const std::vector<const void *> &weight,
        const std::vector<int> &K, const std::vector<int> &N,
        const std::vector<int> &ldb, const std::vector<bool> &transB,
        const std::vector<bool> &is_weights_const, int total_count,
        data_type_t wei_dtype, int group_size, PackStats &stats,
        zendnnl::common::matmul_algo_t algo, int32_t weight_cache_type = -1);

/// W4A8 per-N-tile warm for ALGO 3.
/// aocl_dlp_blocked warms native packed-s4 tiles; aocl_dlp keeps the existing
/// plain-s8 + blocked per-tile caches.
status_t warm_aocl_weight_cache_n_tile_w4a8(
        const std::vector<const void *> &weight, const std::vector<int> &K,
        const std::vector<int> &N, const std::vector<int> &ldb,
        const std::vector<bool> &transB,
        const std::vector<bool> &is_weights_const, int total_count,
        data_type_t wei_dtype, int num_threads, int stable, int nr_align,
        int group_size, PackStats &stats, zendnnl::common::matmul_algo_t algo,
        int32_t weight_cache_type = -1);

} // namespace aocl_dlp
} // namespace group_matmul_prepack
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // ZENDNNL_GROUP_MATMUL_PREPACK_AOCL_DLP_HPP
