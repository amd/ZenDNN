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

/// ALGO 3 — N-tile parallel GEMM for grouped expert matmul, with
/// optional fused swiglu_oai epilogue (see
/// group_matmul_parallel_common.hpp).
///
/// Self-contained translation unit.  Exposes `n_tile_execute` to the
/// dispatcher via the common header.  All other helpers are private.
///
/// File layout
/// ───────────
///   Section A  `GroupNTileContext` and its two per-thread tile
///              primitives (`execute_tile`, `apply_swiglu_oai`).  The
///              planner-shaped POD types (Strategy enum, Topology,
///              Plan, RoundCandidates, RoundPick, AlignedTileScratch)
///              live in the companion header `group_matmul_n_tile.hpp`
///              so planner-only gtests can include them without
///              dragging in this TU's OMP executors.
///
///   Section B  Planner — pure decision layer.  Inspects the inputs
///              (M/N/K, num_ops, num_threads, dtype, fused-act) and
///              picks one of the strategies plus its block / tile /
///              thread parameters.  No side effects, no OMP.
///
///   Section C  Strategy executors — one function per parallel pattern
///              that consumes a `GroupNTilePlan` produced by Section B
///              and a `GroupNTileContext` and runs the actual matmul
///              calls.
///
///   Section D  Public entry point `n_tile_execute()` — thin orchestrator
///              that builds context, calls the planner, then dispatches
///              to the matching strategy executor.  `execution_path_label`
///              (anonymous-namespace helper just above) renders the
///              static label string emitted via `execution_path_out`.
///
/// Adding new tuning (e.g. INT8, larger MoE shapes, new dtype):
///   * pick new tile sizes / thread budgets only in Section B;
///   * if a new parallel pattern is needed, add a strategy + its
///     executor in Section C and route to it from the planner;
///   * Section A primitives (execute_tile / apply_swiglu_oai) stay reusable.

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>
#include <unordered_map>

#include <omp.h>

#include "../../common/group_matmul_parallel_common.hpp"
#include "../../custom_kernel/ck_enable.hpp"
#include "../../custom_kernel/dispatch.hpp"
#include "../../custom_kernel/qwen_gemma_llama/bf16_decode_policy.hpp"
#include "../../prepack/prepack.hpp"
#include "../../single_expert/single_expert_executor.hpp"
#include "../../single_expert/single_expert_hooks.hpp"
#include "group_matmul_n_tile.hpp" // (re-includes planner header)
#include "lowoha_operators/matmul/backends/aocl/aocl_kernel.hpp"
#include "lowoha_operators/matmul/backends/aocl/aocl_postop.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/multi_expert_policy.hpp"
#include "lowoha_operators/matmul/group_matmul/selection/mxfp4_route.hpp"
#include "lowoha_operators/matmul/quantization/reorder_quantization.hpp"
#include "n_tile_admission.hpp"
#include "prompt_tile/prompt_tile_executor.hpp"
#include "src_group_sums.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {

using zendnnl::common::bfloat16_t;

namespace {

// =====================================================================
// Column-slice helper for per-channel weight quantization metadata
// =====================================================================
//
// N-tile slices columns of B (and dst), so per-channel weight scales
// / zero-points need to be re-anchored to each thread's column range
// `[col_start, col_start + n_tile)` before the kernel call.
//
// Layouts handled here:
//
//   * Per-tensor (`dims = {}`, `{1}`, or any shape whose product is
//     1) — single value applies to all columns; no-op.
//
//   * Per-channel (`dims = {N}` or `{1, N}`) — one value per output
//     column, laid out contiguously.  The slice is a contiguous
//     `n_tile`-long sub-array, so advance `buff` by
//     `col_start * size_of(dt)` and rewrite the trailing dim to
//     `n_tile`.  The backend (e.g. `cvt_4bit_to_bf16` in
//     `aocl_kernel.cpp`) detects per-channel via `qsize == N`, so
//     once we present `dims_back == n_tile` and the sliced buffer
//     the kernel's `compute_quant_offset` returns `col`
//     (`∈ [0, n_tile)`) and indexes the sliced buffer correctly.
//
// Per-group on K (`{G, N}` with `G > 1`) is NOT handled here —
// `n_tile_supported` rejects it from the per-token-dynamic scope
// the gate currently allows.  Supporting per-group would require a
// per-thread `G × n_tile` repack scratch (because the column slice
// is `G` non-contiguous strips in the original buffer); the
// machinery is intentionally absent from this helper until a
// deployment needs it.
//
// Other shapes silently no-op (defensive — upstream gate already
// filters them out).
//
// The helper takes a non-const reference because the call site
// operates on a `thread_local` copy of `params[e]`, never the
// caller's shared `params[]` vector — so the in-place mutation is
// safe.
inline void offset_quant_by_col(matmul_quantization_params_t::matmul_quant_t &q,
        int col_start, int n_tile) {
    if (q.buff == nullptr || q.dims.empty()) return;
    const int64_t nelems = checked_quant_param_num_elements(q.dims);
    if (nelems < 0) return;
    if (nelems <= 1) return; // Per-tensor — no slicing.

    // Per-channel detection: rank-1 `{N}` or rank-2 `{1, N}`.  The
    // back-dim carries the column count in both cases.  Any other
    // shape is left untouched — `n_tile_supported` is the
    // authoritative gate for what reaches this helper.
    const auto &dims = q.dims;
    const bool per_channel_1d = (dims.size() == 1);
    const bool per_channel_2d = (dims.size() == 2 && dims[0] == 1);
    if (!(per_channel_1d || per_channel_2d)) return;

    const size_t elem = size_of(q.dt);
    if (elem == 0) return;

    q.buff = static_cast<const uint8_t *>(q.buff)
            + static_cast<size_t>(col_start) * elem;
    q.dims.back() = static_cast<int64_t>(n_tile);
}

// =====================================================================
// Section A — Data structures
// =====================================================================
//
// The planner-shaped types (`AlignedTileScratch`, `grow_scratch`,
// `GroupNTileStrategy`, `GroupNTileTopology`, `GroupNTilePlan`) live
// in `group_matmul_n_tile.hpp` so future planner-only gtests can
// include them without dragging in this TU's executors.  Only
// `GroupNTileContext` stays here because it captures the caller's
// `std::vector<…> &` inputs by reference (impl-only, owned by one
// `n_tile_execute()` invocation).

// Reasons an N-tile worker can decide, from inside the OMP region, that
// the call cannot produce a defined destination.  Raised through
// `GroupNTileContext::signal_abort` and turned into a `execution_path`
// sentinel after the region closes, which `group_matmul_direct` and the
// fused-MoE dispatcher convert to `status_t::failure`.
//
// All of these were `assert`s.  The shipped build defines `NDEBUG`, so
// each one compiled to nothing and the condition it guarded produced
// silently-wrong output instead of an error.  They are cheap scalar
// tests on paths that then run a GEMM, so checking them unconditionally
// is not measurable.
enum NTileAbort : int {
    kNTileAbortNone = 0,
    // Per-thread scratch grow failed; this thread's dst column range was
    // never written.
    kNTileAbortScratchAlloc = 1,
    // execute_tile's tight branch ran with a split-halves gated act.  Its
    // per-thread scratch spans one contiguous logical column range, which
    // for split-halves lies wholly in the gate half or wholly in the up
    // half, so the pair-pack helper would pair gate-with-gate.
    kNTileAbortTightNotSwiglu = 2,
    // Tight branch needs an even n_tile: it packs (gate, up) pairs, and an
    // odd tile would split a pair across two threads.
    kNTileAbortTightOddNTile = 3,
    // The activation row-split used more threads than the team, so some
    // columns of dst would keep their un-activated GEMM output.
    kNTileAbortActThreadOverflow = 4,
    // swiglu_oai needs an even N (gate+up); an odd N leaves the trailing
    // column un-compacted.
    kNTileAbortActOddN = 5,
    // The Rounds executor needed more rounds than its plan can hold, so
    // it ran nothing at all.
    kNTileAbortRoundOverflow = 6,
    // OpenMP handed the executor a smaller team than the plan sized its
    // expert->thread mapping for, so some experts had no thread and their
    // dst was never written.
    kNTileAbortShortTeam = 7,
    // The deferred activation pass refused the call (unsupported dtype,
    // odd N, or a tight dst), so no expert was activated and dst still
    // holds raw (gate, up) GEMM output.
    kNTileAbortActRefused = 8,
    // Q4_K's offset is applied only by the s4 custom kernel.  Falling
    // through to AOCL would drop that term.
    kNTileAbortQ4KNoCk = 9,
};

/// Human-readable reason for `apilog_error`, indexed by `NTileAbort`.
inline const char *ntile_abort_reason(int code) {
    switch (code) {
        case kNTileAbortScratchAlloc:
            return "per-thread scratch allocation failed in the "
                   "tight-fused-epilogue path; some dst column ranges are "
                   "undefined.  Consider disabling internal-alloc tight mode "
                   "(ZENDNNL_GRP_MATMUL_FUSED_MOE_TIGHT=0) if this recurs";
        case kNTileAbortTightNotSwiglu:
            return "the tight fused epilogue ran with a split-halves gated "
                   "activation (silu_and_mul / gelu_and_mul), which it cannot "
                   "pair correctly; such calls must route to the Sequential "
                   "fallback";
        case kNTileAbortTightOddNTile:
            return "the tight fused epilogue requires an even n_tile "
                   "(pair-aligned gate/up columns)";
        case kNTileAbortActThreadOverflow:
            return "the fused-activation row split asked for more threads than "
                   "the team, which would leave dst rows un-activated";
        case kNTileAbortActOddN:
            return "swiglu_oai requires an even N (gate+up pair)";
        case kNTileAbortRoundOverflow:
            return "the Rounds executor needed more rounds than its plan can "
                   "hold and ran no work at all";
        case kNTileAbortShortTeam:
            return "OpenMP returned a smaller team than the plan mapped "
                   "experts onto, so some experts had no thread and their "
                   "destination was never written.  A requested thread count "
                   "is not a guarantee: check OMP_THREAD_LIMIT, OMP_DYNAMIC, "
                   "and whether the caller dispatched from inside its own "
                   "parallel region";
        case kNTileAbortActRefused:
            return "the deferred gated-activation pass refused the call, so "
                   "no expert was activated and the destination still holds "
                   "raw (gate, up) GEMM output; check N parity, the dst "
                   "dtype, and that ldc >= N on every active expert";
        case kNTileAbortQ4KNoCk:
            return "Q4_K requires the s4 custom kernel so the per-group "
                   "offset is applied; the call was not run on that kernel";
        default: return "unspecified N-tile abort";
    }
}

// Hoisted source-side dynamic-quant state per expert.  Populated by
// `n_tile_execute`'s pre-OMP hoist loop for every expert that has
// `params[e].dynamic_quant == true`: a single-shot
// `reorder_quantization_wrapper` runs ahead of the parallel region
// (with the full thread team driving the internal reorder kernel)
// and the resulting S8 source + per-token / per-group scale buffer
// are then SHARED — read-only — by every per-tile thread inside the
// OMP region.  Without hoisting, each N-tile thread would
// independently allocate its own M × K S8 scratch and either race
// on the caller's scale buffer (when caller pre-allocated it) or
// duplicate the (M, K) reorder `num_threads` times per call.
//
// Lifetime: the backing `reorder_quant_buffers_t` RAII vector lives
// on `n_tile_execute`'s stack and outlives the OMP region; the OMP
// region only reads from those buffers.  All `execute_tile()` does is
// pull the substitute `src_ptr` / `lda` / dtype / scale-and-zp out
// of the slot and overwrite its thread-local `tile_params` so the
// wrapper inside `execute_expert_slice` sees `dtypes.src == s8` and
// `dynamic_quant == false` and short-circuits (no second reorder).
struct HoistedSrcQuant {
    const void *src_ptr = nullptr;
    int lda = 0;
    data_type_t src_dtype = data_type_t::none;
    matmul_quantization_params_t::matmul_quant_t src_scale;
    matmul_quantization_params_t::matmul_quant_t src_zp;
    bool valid = false;

    // Scale views handed to the DQ-INT8 microkernel.  The kernel reads
    // src/wei scales as bf16 OR f32, converting bf16→f32 on load in the
    // epilogue (cheap, off the hot K-loop — `kctx.scale_kind` tells it
    // which).  So the COMMON path (swiglu_oai_mul / none, interleave=
    // false) passes the caller's RAW scale buffers straight through with
    // NO pre-conversion.  Only silu/gelu (interleave=true) needs a
    // pre-pass: the pack permutes weight columns to packed order and the
    // caller's canonical wei_scale must be permuted to match — and the
    // kernel's contiguous load can't gather — so for that path (and any
    // src/wei scale-dtype mismatch) we convert+permute BOTH scales to f32
    // here and set `kctx.scale_kind = kF32`.  `*_view` points at either
    // the raw caller buffer (no copy) or the owned f32 copy; a null view
    // means "cannot serve" and `execute_tile` falls back to AOCL.
    std::vector<float> src_scale_f32_owned;
    std::vector<float> wei_scale_f32_owned;
    std::vector<float> wei_zp_f32_owned;
    float src_scale_f32_scalar = 0.0f;
    float wei_scale_f32_scalar = 0.0f;
    const void *src_scale_view = nullptr;
    const void *wei_scale_view = nullptr;
    // Q4_K offset view.  Same dtype and column layout as wei_scale_view.
    // Null unless packing.ggml_type == 1.
    const void *wei_zp_view = nullptr;
    bool q4k_offset = false;
    custom_kernel::Int8EpilogueConfig epilogue;

    // `s8_group_sums` of every row of `src_ptr`, for a format whose kernel
    // seeds its groups from them, when the call hoists them
    // (`kSrcGroupSumsHoistMinBytes`).  Null otherwise; `dispatch_tile_w4`
    // then computes them per tile.
    std::vector<int32_t> src_group_sums_owned;
    const int32_t *src_group_sums = nullptr;
};

// apply_w4a8_substitution is a member of GroupNTileContext (see below).

// Single source of truth for "will execute_tile() dispatch this expert's
// tile through the DQ-INT8 custom kernel?"  Returns false when the
// hoisted src / scale views are not CK-servable, in which case execute_tile
// routes the expert to the AOCL fallback path instead.  n_tile_execute's
// pre-OMP fused-call safety check calls the SAME predicate so the
// per-call "would any int8 tile fall back?" decision cannot drift from
// the per-tile decision inside execute_tile.  Caller guarantees the slot
// index is valid (the `hoisted_src_quant != nullptr && e < size` guard
// stays at each call site).
inline bool ck_int8_tile_dispatches(
        const HoistedSrcQuant &h, custom_kernel::IntCompute compute_int) {
    // Asym (u8) hands the kernel a per-token src_zp it reads as int32, so
    // only an s32 zp (with a real buffer) is safe to pass verbatim; sym
    // leaves src_zp null and skips the check.
    const bool asym_zp_ok = compute_int != custom_kernel::IntCompute::kU8_Asym
            || (h.src_zp.buff != nullptr && h.src_zp.dt == data_type_t::s32);
    return h.valid && h.src_scale_view != nullptr && h.wei_scale_view != nullptr
            && (!h.q4k_offset || h.wei_zp_view != nullptr) && asym_zp_ok;
}

// Return an f32 view of a quant-scale buffer of `count` elements.
//   * f32 source  → alias the source buffer directly (no copy).
//   * bf16 source → convert into `owned` and return its `.data()`.
//   * anything else (incl. null buff / non-positive count) → nullptr,
//     which the CK int8 path treats as "unsupported on the f32-only
//     kernel" and routes back to the AOCL fallback.
static const float *materialise_f32_scale(const void *buff, data_type_t dt,
        int count, std::vector<float> &owned) {
    if (buff == nullptr || count <= 0) return nullptr;
    if (dt == data_type_t::f32) { return static_cast<const float *>(buff); }
    if (dt == data_type_t::bf16) {
        owned.resize(static_cast<size_t>(count));
        const auto *src = static_cast<const bfloat16_t *>(buff);
        for (int i = 0; i < count; ++i) {
            owned[static_cast<size_t>(i)] = static_cast<float>(src[i]);
        }
        return owned.data();
    }
    return nullptr;
}

static bool configure_static_int8_postops(const matmul_params &params, int M,
        int N, custom_kernel::Int8EpilogueConfig &epilogue) {
    if (!int8_ck_postops_supported(params, M, N)) return false;
    if (params.postop_.empty()) return true;
    if (params.postop_.size() == 1) {
        const auto &po = params.postop_[0];
        if (po.po_type == post_op_type_t::relu) {
            epilogue.unary_postop = custom_kernel::Int8UnaryPostOp::kRelu;
            return true;
        }
        if (po.po_type == post_op_type_t::sigmoid) {
            epilogue.unary_postop = custom_kernel::Int8UnaryPostOp::kSigmoid;
            return true;
        }
        return false;
    }
    const auto &mul = params.postop_[0];
    const auto &add = params.postop_[1];
    epilogue.binary_mul = static_cast<const float *>(mul.buff);
    epilogue.binary_add = static_cast<const float *>(add.buff);
    epilogue.binary_mul_ld = effective_postop_leading_dim(mul, N);
    epilogue.binary_add_ld = effective_postop_leading_dim(add, N);
    return true;
}

// f32 view of the per-channel wei_scale.  Like `materialise_f32_scale`
// but additionally applies the silu/gelu split-halves interleave
// permutation when `interleave` is set.  Rationale: for silu_and_mul /
// gelu_and_mul the pack permutes the weight columns into the
// `[g0, u0, g1, u1, ...]` interleaved arena and computes the
// compensation row in that PACKED order, but the caller supplies
// wei_scale in CANONICAL `[gate | up]` order.  The microkernel loads
// wei_scale contiguously in PACKED column order, so without a matching
// permutation each packed column would be dequantised with the wrong
// channel's scale.  Place the canonical channel's scale at its packed
// position using the EXACT map `pack_int8_vnni` uses:
//   col_canon(c) = (c & 1) ? (N/2 + c/2) : (c/2)
// `swiglu_oai_mul` / `none` keep `interleave == false` (caller-side
// interleaved or non-gated), where this reduces to a plain f32 view.
//
// `n_groups` is 1 for a per-channel `{N}` scale and G for a W4A8
// per-group `{G, N}` one, whose permutation applies independently to
// each row because the pack permutes columns identically at every
// K-group.  Shape and stride are preserved; only column order changes.
static const float *materialise_f32_wei_scale(const void *buff, data_type_t dt,
        int N, bool interleave, std::vector<float> &owned, int n_groups = 1) {
    if (n_groups <= 0) return nullptr;
    if (!interleave) {
        return materialise_f32_scale(buff, dt, N * n_groups, owned);
    }
    if (buff == nullptr || N <= 0) return nullptr;
    if (dt != data_type_t::f32 && dt != data_type_t::bf16) return nullptr;
    const int half = N / 2;
    owned.resize(static_cast<size_t>(N) * static_cast<size_t>(n_groups));
    for (int g = 0; g < n_groups; ++g) {
        const size_t row = static_cast<size_t>(g) * static_cast<size_t>(N);
        for (int c = 0; c < N; ++c) {
            const int canon = (c & 1) ? (half + (c >> 1)) : (c >> 1);
            owned[row + static_cast<size_t>(c)] = (dt == data_type_t::f32)
                    ? static_cast<const float *>(buff)[row + canon]
                    : static_cast<float>(static_cast<const bfloat16_t *>(
                              buff)[row + canon]);
        }
    }
    return owned.data();
}

// Cache key for the f32 weight-scale view: the WEIGHT the scales belong
// to, the caller's scale buffer, plus everything else that can change
// the output bytes.
//
// `wei` is load-bearing, not redundant with `buff`.  The scale buffer is
// caller-managed, so one workspace address can serve several distinct
// constant weights in turn: the caller refills it with the next weight's
// scales and calls again.  The INT8 pack cache keys on the weight, so it
// correctly hands the kernel the SECOND weight's packed columns, and a
// scale key of `buff` alone would pair them with the FIRST weight's
// converted/permuted scales.  Keying on the weight too keeps the two
// caches in agreement on which weight is being served.
// `n_groups` is in the key for the same reason `N` is: `{G, N}` and
// `{N}` views of one scale buffer have different LENGTHS.
struct WeightScaleCacheKey {
    const void *wei;
    const void *buff;
    int N;
    int n_groups;
    bool interleave;
    data_type_t dt;

    bool operator==(const WeightScaleCacheKey &o) const {
        return wei == o.wei && buff == o.buff && N == o.N
                && n_groups == o.n_groups && interleave == o.interleave
                && dt == o.dt;
    }
};

struct wei_scale_key_hash_t {
    size_t operator()(const WeightScaleCacheKey &k) const {
        size_t h = reinterpret_cast<uintptr_t>(k.wei);
        h = h * 1000003u
                + static_cast<size_t>(reinterpret_cast<uintptr_t>(k.buff));
        h = h * 1000003u + static_cast<size_t>(k.N);
        h = h * 1000003u + static_cast<size_t>(k.n_groups);
        h = h * 1000003u + static_cast<size_t>(k.interleave);
        h = h * 1000003u + static_cast<size_t>(k.dt);
        return h;
    }
};

// A memoized converted scale view plus source bytes for the legacy
// per-channel (G=1) mutation check.
struct WeightScaleCacheEntry {
    std::vector<float> converted;
    std::vector<unsigned char> src_bytes;
};

// Memoized `materialise_f32_wei_scale`.
//
// Uncached, that conversion runs on EVERY call, in the serial pre-OMP
// hoist, once per active expert: a scalar gather over N plus a
// `resize()` that mallocs and zero-fills N floats the loop then
// overwrites.  `hoisted` is rebuilt per call, so the vector is always
// empty and the allocation always happens.  For a decode MoE layer
// that is ~40 experts x N elements of identical repeat work, because
// the per-channel weight scale is a property of the weights and cannot
// change between calls while `is_weights_const` holds.
//
// Keyed on (weight, scale buffer, shape, interleave, dtype).  The weight
// pointer is load-bearing: callers may refill one scale workspace for a
// different weight, and those entries must stay distinct.
//
// Per-channel INT8 (n_groups=1) keeps the historical exact byte check.
// W4A8's per-group `{G,N}` metadata (G>1) is much larger and is part of a
// constant quantized weight: with `weights_const=true`, mutating those scales
// in place is a contract violation, so a key hit can reuse the converted view
// without serially rescanning G*N elements on every decode.  A model that
// frees/recycles storage must use the quiescent cache-clear API first, which
// is already required by the packed weight cache keyed on the same pointer.
//
// Entries are never evicted or mutated, matching the INT8 pack cache's
// effectively-unbounded capacity; the live set is bounded by
// (experts x layers).  `std::unordered_map` is node-based, so a
// `data()` pointer handed to the OMP region below stays valid across
// later inserts.  The build runs under the lock, which is uncontended
// in the single-threaded hoist and only ever serializes concurrent
// inference streams on a first touch.
//
// Deliberately NOT vectorized: memoization drops this from once per
// call to once per expert, so the scalar fill is now off the hot path
// and reusing `materialise_f32_wei_scale` verbatim keeps the cached
// bytes bit-identical to the uncached path.
std::unordered_map<WeightScaleCacheKey, WeightScaleCacheEntry,
        wei_scale_key_hash_t>
        g_wei_scale_f32_cache;
std::mutex g_wei_scale_f32_cache_mutex;

static const float *materialise_f32_wei_scale_cached(const void *wei,
        const void *buff, data_type_t dt, int N, bool interleave,
        bool weights_const, int32_t weight_cache_mode,
        std::vector<float> &owned, int n_groups = 1) {
    // Weight-cache mode 0 (`ZENDNNL_MATMUL_WEIGHT_CACHE=0` process-wide, or
    // the expert's own `matmul_params::weight_cache_type=0`) is the contract
    // for "do NOT cache weight-derived buffers keyed on a raw pointer", which
    // exists because frameworks like the PyTorch CPU allocator recycle
    // weight addresses between calls.  This scale view is weight-derived
    // and pointer-keyed, so it must honour the mode exactly as the CK pack
    // arena does (custom_kernel/dispatch.cpp).  `weights_const` covers the
    // bytes behind a LIVE weight and its metadata; it does not promise that
    // their addresses will never be recycled after the model is released.
    const bool cache_off = (weight_cache_mode == 0);
    if (cache_off || !weights_const || buff == nullptr || N <= 0
            || n_groups <= 0) {
        return materialise_f32_wei_scale(
                buff, dt, N, interleave, owned, n_groups);
    }

    auto &cache = g_wei_scale_f32_cache;
    auto &cache_mutex = g_wei_scale_f32_cache_mutex;

    // Only the dtypes `materialise_f32_wei_scale` actually reads are
    // fingerprintable; anything else returns nullptr below anyway.
    if (dt != data_type_t::f32 && dt != data_type_t::bf16) {
        return materialise_f32_wei_scale(
                buff, dt, N, interleave, owned, n_groups);
    }
    const size_t bytes = static_cast<size_t>(N) * static_cast<size_t>(n_groups)
            * size_of(dt);
    const WeightScaleCacheKey key {wei, buff, N, n_groups, interleave, dt};
    std::lock_guard<std::mutex> guard(cache_mutex);

    const auto it = cache.find(key);
    if (it != cache.end()) {
        const WeightScaleCacheEntry &entry = it->second;
        if (n_groups > 1
                || (entry.src_bytes.size() == bytes
                        && std::memcmp(entry.src_bytes.data(), buff, bytes)
                                == 0)) {
            return entry.converted.data();
        }
        return materialise_f32_wei_scale(
                buff, dt, N, interleave, owned, n_groups);
    }

    WeightScaleCacheEntry entry;
    const float *view = materialise_f32_wei_scale(
            buff, dt, N, interleave, entry.converted, n_groups);
    // Either an unsupported dtype (nullptr, caller routes back to AOCL) or
    // a zero-copy view of the caller's own f32 buffer (`view` aliases
    // `buff`, not `entry.converted`).  Neither is ours to own, and caching
    // the latter would hand out a pointer whose lifetime we do not control.
    if (view == nullptr || view != entry.converted.data()) { return view; }
    entry.src_bytes.resize(bytes);
    std::memcpy(entry.src_bytes.data(), buff, bytes);
    return cache.emplace(key, std::move(entry)).first->second.converted.data();
}

inline bool s4_bf16_scale_f32_enabled() noexcept {
    const char *e = std::getenv("ZENDNNL_GRP_MATMUL_S4_BF16_SCALE_F32");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
}

// Bundle every reference / dtype-size the executors and per-thread
// tile primitives need.  Cuts the per-call argument list down to
// `(plan, ctx, e, local_tid, team_size, min_n_tile)`.  The two
// methods below are the unified per-thread primitives:
//
//   execute_tile()           — one expert × one N-slice matmul.
//   apply_swiglu_oai()  — per-thread fused swiglu_oai epilogue
//                         (rows split, not columns; see method
//                         body for the correctness argument).
struct GroupNTileContext {
    const std::vector<char> &layout;
    const std::vector<bool> &transA;
    const std::vector<bool> &transB;
    const std::vector<int> &M;
    const std::vector<int> &N;
    const std::vector<int> &K;
    const std::vector<float> &alpha;
    const std::vector<const void *> &src;
    const std::vector<int> &lda;
    const std::vector<const void *> &weight;
    const std::vector<int> &ldb;
    const std::vector<const void *> &bias;
    const std::vector<float> &beta;
    const std::vector<void *> &dst;
    const std::vector<int> &ldc;
    const std::vector<bool> &is_weights_const;
    std::vector<matmul_params> &params;

    grp_matmul_gated_act_t fused_act;
    data_type_t act_dtype;

    size_t wei_elem;
    size_t dst_elem;
    size_t bias_elem;

    // The balanced aligned split added for dense QKV is intentionally scoped
    // to a true one-op call. Multi-expert groups retain the legacy splitter.
    bool single_expert = false;

    // Custom BF16 microkernel hook.  `use_custom` is the sticky decision
    // taken at `n_tile_execute` entry (single-threaded) — non-null + enabled
    // means every `execute_tile()` dispatches through
    // `custom_kernel::dispatch_tile()` instead of `execute_expert_slice()`.
    // The custom path writes to the same destination at the same ldc
    // contract (wide OR tight — the microkernel honors the caller's
    // ldc), so the surrounding planner / swiglu epilogue / post-op
    // machinery is unchanged.
    //
    // Scope in non-fused n_tile_execute: act=none only.  When the fused
    // swiglu epilogue is also active (Op1 of fused MoE with custom
    // kernel) the microkernel fuses the activation in-register and
    // writes I cols directly at the caller's ldc — the per-thread
    // scratch + OOP path below is skipped.
    //
    // Caveat: only `execute_tile()`-based executors (StaticExpertTeams, ProportionalRounds,
    // FixedTeamRounds) route through the custom kernel.  The Sequential
    // executor (picked when N is too small to usefully split across
    // threads) calls `execute_expert_slice` directly and ignores this
    // hook.  In practice that's a non-issue because the shapes routing
    // to Sequential also tend to fail the custom kernel's
    // `N % pack_nr == 0` contract, so `use_custom` is already false
    // there.  Left as-is to keep Sequential a pure BLAS delegation.
    bool use_custom = false;
    const custom_kernel::CallContext *kctx = nullptr;
    custom_kernel::Bf16DecodeRoute qwen_bf16_route
            = custom_kernel::Bf16DecodeRoute::none;

    // Abort reason raised from inside the OMP region (see `NTileAbort`).
    // Read once after the region exits so the failure propagates to the
    // caller as an error instead of silently producing wrong output.
    // Pointer (not owned) so the ctx struct itself stays
    // copyable-by-reference across the parallel region.
    //
    // Every condition signalled here is one the caller cannot detect on
    // its own: the dst it is handed looks like a result but part of it
    // was never computed, or was computed with the wrong pairing.  These
    // were `assert`s, which the shipped `-DNDEBUG` build strips, so the
    // invariant they guarded held only in debug.
    std::atomic<int> *abort_code = nullptr;

    // Raise `code` unless an earlier one is already pending.  Relaxed is
    // sufficient: the value is consumed after the region's closing
    // barrier, which supplies the ordering, and any single reason is
    // enough to fail the call.
    void signal_abort(int code) const {
        if (abort_code == nullptr) { return; }
        int expected = 0;
        abort_code->compare_exchange_strong(
                expected, code, std::memory_order_relaxed);
    }

    // Per-expert hoisted source dynamic-quant state.  Non-null when
    // `n_tile_execute` ran the pre-OMP hoist loop (i.e. at least one
    // active expert has `params[e].dynamic_quant == true`); each
    // active expert's slot is populated with `valid = true` if the
    // wrapper successfully replaced its bf16/f32 src with an S8 buffer
    // and computed/captured the corresponding scale (and zp) buffer.
    // `execute_tile()` and `execute_sequential()` check the per-expert
    // `valid` flag and, when set, substitute the hoisted state into
    // their `tile_params` / src pointer / lda before calling
    // `execute_expert_slice` — see the struct's doc-block above for
    // the full lifetime + correctness argument.  Pointer (not owned)
    // because the backing vector lives on `n_tile_execute`'s stack; the
    // OMP region only reads it.
    const std::vector<HoistedSrcQuant> *hoisted_src_quant = nullptr;

    // Plain-s8 W4A8 weights from dispatch (LRU-owned; not owned here).
    const std::vector<void *> *w4a8_s8_weights = nullptr;

    // True when ALGO 3 W4A8 follows the aocl_dlp_blocked native s4 path.
    bool w4a8_native = false;

    // A custom-kernel ALGO-3 MoE call (`grp_matmul_auto_algo3_call`):
    // CcdExpertWaves splits the whole team over fewer active experts than
    // L3 domains.
    bool split_team_over_experts = false;

    // Q4_K wide swiglu: the s4 kernel writes the full matmul, and the
    // existing activation pass folds it.  The in-register epilogue would
    // leave the caller's upper half untouched, and refusing the kernel
    // drops the weight offset.
    bool defer_fused_act = false;

    // Substitute the column-sliced plain-s8 buffer.  Caller then sets
    // wei=s8 and runs aocl_dlp_blocked so run_dlp hits the per-tile
    // sym-quant LRU that ALGO 3 W4A8 prepack warms.
    inline bool apply_w4a8_substitution(int e, const void *&w_out, int &ldb_out,
            int N_e, int col_offset = 0) const {
        if (w4a8_s8_weights == nullptr
                || static_cast<size_t>(e) >= w4a8_s8_weights->size()
                || (*w4a8_s8_weights)[e] == nullptr) {
            return false;
        }
        const void *s8_base = (*w4a8_s8_weights)[e];
        w_out = static_cast<const char *>(s8_base)
                + static_cast<size_t>(col_offset) * sizeof(int8_t);
        ldb_out = N_e;
        return true;
    }

    // Returns the number of threads that share the work for expert `e`
    // in a team of `team_size`.  Used by `execute_tile()` (column split for
    // matmul) and `apply_swiglu_oai()` (row split for the in-place
    // swiglu epilogue).
    //
    // INVARIANT: execute_tile() and apply_swiglu_oai() MUST agree on the
    // returned value so every column written has a row-reader and
    // vice versa.  Centralising it here makes that automatic.
    //
    // Two branches, picked by the planner-set state below:
    //
    //   AOCL strict-stable branch
    //     Gate:    `!use_custom && stable[e] > 0`.
    //     Returns: `stable[e]` clamped to
    //              `[1, min(team_size, N[e] / nr_align)]`.
    //     Why:     `stable[e]` comes from `aocl_stable_n_thr(num_threads)`,
    //              which is num_threads-only and shape-independent —
    //              the planner also forces `team_size == stable[e]` for
    //              every expert, so the AOCL reorder cache key
    //              `(col_start, n_tile)` is byte-identical across
    //              calls.  Under the strict-stable plan all three
    //              `min({...})` operands equal `stable[e]` and the
    //              clamp is a no-op; it is left in as defence-in-depth
    //              so a future planner regression degrades gracefully
    //              to dynamic-tile behaviour (some cache thrash, no
    //              corruption) rather than reopening a silent-
    //              miscompute window.
    //
    //   Dynamic-tile branch (default)
    //     Gate:    anything not matching above — `use_custom` (any
    //              CK plan, including Phase B's remainder-distribute
    //              where the executor passes `n_thr_e` as team_size),
    //              OR `!use_custom` with `stable[e] == 0` (legacy
    //              non-strict AOCL, env opt-out).
    //     Returns: `max(1, min(team_size, N[e] / min_n_tile))`.
    //     Why:     CK's pack cache is shape-keyed (full-N pack per
    //              expert), and legacy non-strict AOCL accepts cache
    //              thrash by design — neither needs `(col_start,
    //              n_tile)` to stay byte-identical across calls.
    //
    // See the doc-block in group_matmul_parallel_common.hpp for the
    // cache-stability contract that motivates the strict-stable branch.
    inline int tile_thread_count(const GroupNTilePlan &plan, int e,
            int team_size, int min_n_tile) const {
        // Defence-in-depth bounds check: `expert_thread_counts` is a
        // stack-resident `std::array<int16_t, kMaxExperts=256>`.  The
        // strict-stable planner only populates indices in
        // `[0, min(num_ops, kMaxExperts))`, and `plan_group_n_tile`
        // additionally routes any caller with `num_ops > kMaxExperts` to
        // Sequential — so this branch should never see `e >= kMaxExperts`
        // in production.  We still guard the read here so a future
        // regression in the upstream gate cannot reopen an OOB-read
        // window: experts past `kMaxExperts` silently fall through to the
        // dynamic-tile branch instead of touching invalid memory.
        if (!use_custom && e >= 0 && e < GroupNTilePlan::kMaxExperts
                && plan.expert_thread_counts[e] > 0) {
            const int nr_align_safe = std::max(1, plan.nr_align);
            const int align_cap = std::max(1, N[e] / nr_align_safe);
            // `warmed` is the split the prepack warmer packed for: it applies
            // this same `stable`/`align_cap` pair but has no live team to
            // observe, so `team_size` is the one operand it cannot mirror
            // (see warm_aocl_weight_cache_n_tile in
            // prepack/prepack_aocl_dlp.cpp).
            const int warmed = std::min(
                    static_cast<int>(plan.expert_thread_counts[e]), align_cap);
            const int clamped = std::min(warmed, team_size);
            // A short team re-cuts the columns, so every AOCL reorder key
            // this expert builds differs from the warmed one.  The result
            // stays correct (each key re-derives from the raw weights) but
            // the whole warmed set goes unread while a second set is packed
            // on the fly, and at the default unlimited LRU capacity neither
            // is ever evicted.  That reads as a memory regression with no
            // error, so say it once.  Other causes of the same symptom that
            // are not detectable from here: `nr_align` or `num_threads`
            // differing between the prepack call and this one, both of
            // which move the split without moving `team_size`.
            if (clamped < warmed) {
                static const bool s_log_split = apilog_warning_enabled();
                static std::atomic<bool> s_split_warned {false};
                bool expected = false;
                if (s_log_split
                        && s_split_warned.compare_exchange_strong(
                                expected, true, std::memory_order_relaxed)) {
                    apilog_warning("[GRP_MATMUL.N_TILE] OpenMP gave a team of ",
                            team_size,
                            " where the strict-stable plan asked "
                            "for ",
                            warmed,
                            "; the AOCL per-tile reorder cache was warmed for "
                            "the latter, so every tile key misses and is "
                            "re-packed on the fly.  Expect higher resident "
                            "weight-cache memory and a first-call latency "
                            "spike.  Check OMP_DYNAMIC / nested parallelism, "
                            "and that the prepack call saw the same "
                            "num_threads as this one.");
                }
            }
            return std::max(1, clamped);
        }
        return std::max(1, std::min(team_size, N[e] / min_n_tile));
    }

    // Per-thread N-slice of expert e's matmul.  The column split is
    // NR-aligned (see aligned_n_split() in the common header).
    // Body lives out-of-line just below the struct.
    inline void execute_tile(const GroupNTilePlan &plan, int e, int local_tid,
            int team_size, int min_n_tile) const;

    // Per-thread fused swiglu_oai epilogue.  Splits by rows so reads /
    // writes stay on a thread's own row slice and never alias another
    // thread's write — see the body for the full correctness argument.
    // Body lives out-of-line just below the struct.
    inline void apply_swiglu_oai(const GroupNTilePlan &plan, int e,
            int local_tid, int team_size, int min_n_tile) const;
};

// ---------------------------------------------------------------------
// GroupNTileContext::execute_tile
// ---------------------------------------------------------------------
//
// Per-thread N-slice of expert e's matmul.  The column split is
// NR-aligned (see aligned_n_split() in the common header).
//
// Note for the fused swiglu_oai path: the matmul split is NOT
// forced onto even / pair boundaries.  Pair alignment used to be a
// correctness constraint when the epilogue was column-parallel
// (both halves of each (g, u) pair had to be produced by the same
// thread).  The current epilogue (`apply_swiglu_oai`, also out-of-line
// below) splits by rows instead, so a thread reads pair
// (col 2k, col 2k+1) from any thread's matmul writes within its own
// row range — both reads are guaranteed visible by the OMP barrier
// between matmul and activation in the executors, regardless of which
// thread wrote each column.  Every dst cell is still produced by
// exactly one thread, so per-cell numerics are unchanged.
inline void GroupNTileContext::execute_tile(const GroupNTilePlan &plan, int e,
        int local_tid, int team_size, int min_n_tile) const {
    if (M[e] <= 0) return;
    const int n_thr = tile_thread_count(plan, e, team_size, min_n_tile);
    // n_thr > team_size would mean aligned_n_split produced more slots
    // than the executor has threads, leaving the surplus slots' dst
    // columns uncomputed.  Runtime check rather than an assert for the
    // same reason as its sibling in `apply_swiglu_oai`: the shipped build
    // defines NDEBUG, and uncomputed columns are silent.  This is the
    // copy that runs on EVERY call, including a non-fused decode that
    // never reaches the activation pass.
    if (n_thr > team_size) {
        signal_abort(kNTileAbortActThreadOverflow);
        return;
    }
    if (local_tid >= n_thr) return;

    // Every S4 operation admitted here follows the normalized W4A8 contract.
    // That includes GGML Q4_0 after its pre-route unpack. Native W4A8 keeps
    // packed nibbles; the simulated backend substitutes a plain S8 weight.
    const bool native_s4_wei = w4a8_native && is_w4a8_config(params[e]);
    const auto split = n_split_for_tile(N[e], n_thr, local_tid, plan.nr_align,
            /*even_boundaries=*/native_s4_wei,
            /*balance_remainder=*/plan.se_balanced
                    || se_balance_remainder(
                            single_expert, use_custom, native_s4_wei));
    const int col_start = split.first;
    const int col_end = split.second;
    const int n_tile = col_end - col_start;
    if (n_tile <= 0) return;

    // ── Custom BF16 microkernel fast path ─────────────────────────────
    // When enabled at n_tile_execute entry the kernel replaces the
    // standard execute_expert_slice for this tile.  Writes to the
    // caller's [M, N] destination at the caller's ldc (wide or tight —
    // the microkernel honors any ldc); when fused_epilogue=swiglu the
    // activation is fused in-register and the kernel writes I cols at
    // the tight ldc.  Either way, no per-thread scratch is needed.
    if (use_custom && kctx != nullptr) {
        // bias[e] is passed as `const void *` — the dispatcher resolves
        // the dtype via `kctx->bias_kind` (bf16, fp32, or f16) and branches
        // the load path inside the ukernel.
        //
        // ── DQ-INT8 quant args ──────────────────────────────────────────
        // When the CK was prepared for the DQ-INT8 family, the dispatcher
        // needs the per-row src scale (+ optional per-row src_zp) and the
        // per-channel wei_scale.  The N-tile pre-OMP hoist loop owns those
        // buffers in `(*hoisted_src_quant)[e]`; per-channel wei_scale
        // comes straight from the caller's params and is sliced by the
        // dispatcher off `col_start`.
        //
        // BF16 family stays nullptr and the dispatcher asserts so in
        // debug builds (release silently ignores them).  Use the runtime
        // variant on `kctx` rather than the `dynamic_quant` flag at
        // `n_tile_execute` entry so a refusal inside `prepare_for_call`
        // (e.g. shape doesn't fit pack_nr) which leaves `kctx.enabled =
        // false` cannot end up here.
        const void *src_scale_ptr = nullptr;
        const int32_t *src_zp_ptr = nullptr;
        const void *wei_scale_ptr = nullptr;
        const int32_t *src_group_sums_ptr = nullptr;
        const void *wei_zp_ptr = nullptr;
        const custom_kernel::Int8EpilogueConfig default_int8_epilogue {};
        custom_kernel::Int8EpilogueConfig tile_epi = default_int8_epilogue;
        const custom_kernel::Int8EpilogueConfig *int8_epilogue = &tile_epi;
        // For the DQ-INT8 family the CK ukernel consumes an s8/u8 byte
        // stream — the bf16 caller src must be substituted with the
        // hoisted s8 reorder result that `n_tile_execute`'s pre-OMP loop
        // produced in `(*hoisted_src_quant)[e]`.  Without this swap the
        // microkernel would read bf16 bytes as if they were s8, which
        // silently corrupts every accumulator without any contract
        // refusal upstream (the dispatcher has no way to inspect the
        // raw pointer's dtype).  BF16 family keeps the caller src
        // unchanged.
        const void *ck_src_ptr = src[e];
        int ck_src_lda = lda[e];
        // B.1 hardening — int8 CK requires a successful hoist of the
        // caller's bf16 src to s8/u8.  If the hoist did not produce a
        // valid buffer for this expert (rare but observable on shape
        // edge cases where reorder_quantization_wrapper short-circuits)
        // the int8 microkernel would otherwise consume the caller's
        // bf16 byte stream as if it were s8 — silently corrupting every
        // accumulator with no upstream refusal.  Fall back to the AOCL
        // path below by toggling `int8_hoist_ok = false` and skipping
        // dispatch_tile.  The standard path's hoisted-src substitution
        // block (`src_for_tile = h.src_ptr` further down) handles the
        // re-quant via execute_expert_slice's wrapper invocation, so
        // correctness is preserved even when the pre-OMP hoist failed.
        bool int8_hoist_ok = true;
        if (custom_kernel::needs_quantized_src_setup(kctx->variant)) {
            // The hoist sets the src/wei scale VIEWS — either the caller's raw
            // bf16/f32 buffers (kernel converts on load) or owned f32 copies
            // (silu/gelu interleave / dtype-mismatch path).  A null view
            // (scale dtype the kernel can't serve) falls the expert back to
            // AOCL rather than feeding a mistyped buffer.  `kctx->scale_kind`
            // (set above) tells the kernel how to read them.
            //
            // Asym (u8) additionally feeds the kernel a per-token src_zp it
            // reads as int32 (`_mm512_set1_epi32(src_zp[m])`).  The reorder
            // emits zp in the caller's declared dtype, so only an s32 zp is
            // safe to hand through verbatim; any other dtype (or a missing
            // buffer) routes the expert to AOCL rather than mis-reading the
            // zp bytes.  Sym leaves src_zp null and skips this check.
            // Single shared predicate (see ck_int8_tile_dispatches) — keeps
            // this per-tile decision in lockstep with n_tile_execute's pre-OMP
            // fused-call fallback check.
            const bool have_hoist_slot = hoisted_src_quant != nullptr
                    && static_cast<size_t>(e) < hoisted_src_quant->size();
            if (have_hoist_slot
                    && ck_int8_tile_dispatches(
                            (*hoisted_src_quant)[e], kctx->compute_int)) {
                const auto &h = (*hoisted_src_quant)[e];
                src_scale_ptr = h.src_scale_view;
                src_zp_ptr = static_cast<const int32_t *>(h.src_zp.buff);
                ck_src_ptr = h.src_ptr;
                ck_src_lda = h.lda;
                wei_scale_ptr = h.wei_scale_view;
                wei_zp_ptr = h.wei_zp_view;
                tile_epi = h.epilogue;
                if (kctx->group_size == 32) {
                    tile_epi.group_k = 32;
                    tile_epi.src_row_groups = K[e] / 32;
                    tile_epi.wei_group_stride = N[e];
                }
                int8_epilogue = &tile_epi;
                src_group_sums_ptr = h.src_group_sums;
            } else {
                int8_hoist_ok = false;
                // A fused call must never reach the AOCL fall-through: it
                // emits raw (gate, up) columns that no executor activates.
                // n_tile_execute's pre-OMP guard makes this unreachable by
                // flipping the call to non-custom first.  The assert
                // catches a broken guard in debug builds, the one-shot log
                // in release (-DNDEBUG).
                assert(!plan.fused_epilogue
                        && "fused int8 tile fell back to AOCL; pre-OMP guard "
                           "should have flipped this call to non-custom");
                static const bool s_tripwire_log = apilog_error_enabled();
                static std::atomic<bool> s_tripwire_armed {true};
                if (plan.fused_epilogue && s_tripwire_log
                        && s_tripwire_armed.exchange(
                                false, std::memory_order_relaxed)) {
                    // This tile's output is already wrong, and the knob
                    // below cannot rescue the current process either:
                    // `get_grp_decdyn_ck_int8_fused()` caches it in a
                    // function-local `static const` that the planner has
                    // necessarily already read, so setting it now changes
                    // nothing for later calls.  It only helps on the NEXT
                    // run, hence "re-run with", not "set".
                    apilog_error("[execute_tile] fused int8 tile e=", e,
                            " took the AOCL fallback; its (gate, up) columns"
                            " will NOT be activated.  This output is invalid."
                            "  The route knob is read once per process, so"
                            " re-run with"
                            " ZENDNNL_GRP_MATMUL_DECDYN_CK_INT8_FUSED=0 set"
                            " before start to keep off this route; changing"
                            " it in-process has no effect.");
                }
            }
        }
        if (int8_hoist_ok) {
            if (qwen_bf16_route != custom_kernel::Bf16DecodeRoute::none
                    && custom_kernel::dispatch_bf16_decode_specialization(
                            qwen_bf16_route, *kctx, e, M[e], K[e], n_tile,
                            col_start, ck_src_ptr, ck_src_lda, dst[e],
                            ldc[e])) {
                return;
            }
            custom_kernel::dispatch_tile(*kctx, e, M[e], K[e], n_tile,
                    col_start, ck_src_ptr, ck_src_lda, bias[e], dst[e], ldc[e],
                    src_scale_ptr, src_zp_ptr, wei_scale_ptr, *int8_epilogue,
                    src_group_sums_ptr, wei_zp_ptr);
            return;
        }
        if (params[e].packing.ggml_type == 1) {
            signal_abort(kNTileAbortQ4KNoCk);
            return;
        }
        // Fall through to AOCL path — supported only for a NON-fused call.
        // The n_tile_execute pre-OMP hoist loop emits a single
        // `[CK INT8 BAD HOIST]` apilog warn for observability, so per-tile
        // logging here is unnecessary (and far too noisy inside the OMP
        // region).
    }

    if (params[e].packing.ggml_type == 1) {
        signal_abort(kNTileAbortQ4KNoCk);
        return;
    }

    // Weight: slice columns of op(B).  Shared by both the wide path
    // below and the tight-scratch path further down.
    const size_t wei_off = native_s4_wei
            ? packed_s4_col_byte_off(col_start, ldb[e], transB[e])
            : (transB[e] ? static_cast<size_t>(col_start) * ldb[e] * wei_elem
                         : static_cast<size_t>(col_start) * wei_elem);
    const auto *w = static_cast<const char *>(weight[e]) + wei_off;

    // bias: offset by col_start if present.  Same slicing rules for
    // the wide and tight paths (bias is a [N]-wide row).
    const void *b = nullptr;
    if (bias[e] != nullptr)
        b = static_cast<const char *>(bias[e])
                + static_cast<size_t>(col_start) * bias_elem;

    static thread_local matmul_params tile_params;
    tile_params = params[e];

    // The declared capacity describes the WHOLE expert weight, and `w` above
    // is a column slice of it — so, like every other field re-anchored to the
    // slice below, it does not survive the slicing.  Carried over it would let
    // the backend's in-place reorder write this tile's blocked image, which is
    // `n_tile` int32 compensation entries LONGER than the tile's own columns,
    // over the start of the next tile: those bytes are either raw weights a
    // sibling thread has still to read or a blocked image it has already
    // written.  The size gate cannot catch it — a tile's image fits the
    // parent's capacity with room to spare — so the capacity has to stop here.
    tile_params.wei_buffer_capacity_bytes = 0;
    // And for the same reason a tile must not mutate the parent AT ALL.  The
    // contiguity guard passes for a TRANSPOSED weight -- a column tile of an
    // [N, K] weight is a contiguous ROW range, so `ldb == k` holds -- and for
    // bf16 the blocked size equals the logical extent, so the size gate passes
    // too, with no capacity declared.  Nothing then stops a per-tile reorder
    // rewriting its rows of the caller's buffer and caching the nullptr
    // sentinel against them.
    //
    // It would not overrun: the image is exactly the tile's own rows.  It
    // would be a SECOND mutator, which is what mixed mode forbids -- the
    // full-weight prompt reorder writes a different blocked layout over the
    // same bytes, and whichever lands second leaves the other's cache entry
    // describing a layout that is no longer there.  Whether a tile can reach
    // this depends on `mixed_eligible`, which requires the custom-kernel pack,
    // and on the `mixed_inplace_ck_refused` routing in `n_tile_execute`, which
    // sends a per-call CK refusal to Sequential rather than tiling it.  The
    // guard does not depend on either.  It only lowers the caller's cap: a
    // call that disabled caching (0) must not get a cached tile.
    tile_params.weight_cache_type
            = std::min<int32_t>(tile_params.weight_cache_type, 1);

    // This slice is reordered and multiplied by this thread alone, so the
    // call's `num_threads` does not describe the team its blocked image will
    // be consumed by.  Tell the backend to leave the DLP gemm hints off: with
    // them on, the reorder records the whole team in `nt_hint` and AOCL then
    // refuses the single-threaded tile GEMM, and the hinted key would also
    // differ from the one the per-tile warm-pack populated.
    tile_params.wei_is_column_tile = true;

    // ── Hoisted dynamic-quant source substitution ──────────────────────
    // When `n_tile_execute` ran the pre-OMP hoist loop for this expert,
    // swap the bf16/f32 caller src for the shared S8 reorder result
    // and rewrite this thread's `tile_params` so the wrapper inside
    // `execute_expert_slice` short-circuits (`dtypes.src == s8`,
    // `dynamic_quant == false`).
    // `src_for_tile` / `lda_for_tile` default to the caller's vectors
    // when no hoist happened (legacy bf16 / static-quant / WOQ paths).
    const void *src_for_tile = src[e];
    int lda_for_tile = lda[e];
    if (hoisted_src_quant != nullptr
            && static_cast<size_t>(e) < hoisted_src_quant->size()
            && (*hoisted_src_quant)[e].valid) {
        const auto &h = (*hoisted_src_quant)[e];
        src_for_tile = h.src_ptr;
        lda_for_tile = h.lda;
        tile_params.dtypes.src = h.src_dtype;
        tile_params.quant_params.src_scale = h.src_scale;
        tile_params.quant_params.src_zp = h.src_zp;
        tile_params.dynamic_quant = false;
    }

    // ── W4A8 weight substitution ──────────────────────────────────────
    const void *w_for_tile = w;
    int ldb_for_tile = ldb[e];
    bool transB_for_tile = transB[e];
    const bool w4a8_plain_s8 = native_s4_wei
            ? false
            : apply_w4a8_substitution(
                      e, w_for_tile, ldb_for_tile, N[e], col_start);
    if (w4a8_plain_s8) {
        // Plain s8 cache is always [K, N] row-major (non-transposed).
        transB_for_tile = false;
        tile_params.dtypes.wei = data_type_t::s8;
    }
    // Both W4A8 forms use the blocked tile backend: native keeps s4 and
    // selects s8xs4, while simulated substitutes s8 and hits the prepacked
    // sym-quant cache. Non-W4A8 tiles keep the planner's backend.
    const bool is_w4a8_tile = native_s4_wei || w4a8_plain_s8;
    const matmul_algo_t tile_algo
            = is_w4a8_tile ? matmul_algo_t::aocl_dlp_blocked : plan.algo;

    // ── Column-slice the weight quantization metadata ──────────────────
    // N-tile slices columns of B, so the weight scale must be re-anchored
    // to this thread's column range `[col_start, col_start + n_tile)`:
    //
    //   * Per-channel `{N}` / `{1, N}`: the slice is a contiguous
    //     `n_tile`-long sub-array — advance the pointer by
    //     `col_start × elem` and rewrite the trailing dim (offset_quant_
    //     by_col).  Per-tensor scales are a no-op.
    //
    //   * Per-group `{G, N}` (G K-groups × N channels, row-major): the
    //     column slice is G NON-contiguous strips of length n_tile at
    //     stride N.  The AOCL sym-quant kernel indexes the weight scale as
    //     `group × n + col` with `n` = the GEMM's N (= n_tile here), so it
    //     requires a CONTIGUOUS `{G, n_tile}` buffer.  Repack the G strips
    //     into a per-thread scratch and point the tile's wei_scale at it.
    //     (`n_tile_supported` only admits per-group wei when the weight
    //     is plain row-major `'n'`, i.e. column-sliceable; a pre-reordered
    //     `'r'` GGML weight never reaches here.)
    //
    // Source-side scales (`{M, 1}` per-token or `{M, G}` per-group, from
    // the caller or the hoisted dynamic-quant result above) are
    // N-independent and stay whole — untouched by this column slicer.
    {
        auto &wsc = tile_params.quant_params.wei_scale;
        const bool wei_per_group = wsc.buff != nullptr && wsc.dims.size() == 2
                && wsc.dims[0] > 1;
        if (wei_per_group) {
            const int64_t Gw = wsc.dims[0];
            const int64_t N_full = wsc.dims[1];
            const size_t selem = size_of(wsc.dt);
            static thread_local std::vector<uint8_t> wei_scale_tile;
            wei_scale_tile.resize(static_cast<size_t>(Gw)
                    * static_cast<size_t>(n_tile) * selem);
            const uint8_t *sbase = static_cast<const uint8_t *>(wsc.buff);
            for (int64_t g = 0; g < Gw; ++g) {
                std::memcpy(wei_scale_tile.data()
                                + static_cast<size_t>(g)
                                        * static_cast<size_t>(n_tile) * selem,
                        sbase
                                + (static_cast<size_t>(g)
                                                  * static_cast<size_t>(N_full)
                                          + static_cast<size_t>(col_start))
                                        * selem,
                        static_cast<size_t>(n_tile) * selem);
            }
            wsc.buff = wei_scale_tile.data();
            wsc.dims = {Gw, static_cast<int64_t>(n_tile)};
        } else {
            offset_quant_by_col(wsc, col_start, n_tile);
        }
    }
    offset_quant_by_col(tile_params.quant_params.wei_zp, col_start, n_tile);

    // ── Tight-fused-epilogue path (non-custom + swiglu + tight dst) ────
    // Caller's dst is a tight [M, I]-layout buffer (ldc < N).  The
    // classic matmul-then-in-place-compact pattern can't run here (no
    // room for 2I cols in dst).  Switch to per-thread-scratch + OOP
    // activation:
    //
    //   1. matmul the thread's N-tile slice into a thread-local
    //      scratch buffer (stride = n_tile, holds wide 2I cols for
    //      this column range only),
    //   2. read pairs from scratch and write `n_tile/2` activated
    //      cols into caller's tight dst at col offset `col_start/2`.
    //
    // Barrier-free: each thread's scratch is private, and its writes
    // to caller's dst land on disjoint column ranges across threads
    // (scratch cols [col_start, col_end) → dst cols
    // [col_start/2, col_end/2)).  `execute_rounds` / `execute_decode_d`
    // skip the post-matmul barrier + `apply_swiglu_oai()` pass when
    // `plan.tight_fused_epilogue` is true.
    if (plan.tight_fused_epilogue) {
        // STRUCTURAL CONSTRAINT — execute_tile's per-thread tight branch is
        // swiglu-only.  The split-halves gated acts (silu_and_mul,
        // gelu_and_mul) cannot use this code path: per-thread scratch
        // covers `[col_start, col_start + n_tile)` of the LOGICAL output,
        // and for split-halves that range is EITHER in the gate half
        // [0, I) OR in the up half [I, N) — never both — so the OOP
        // pair-pack helper would pair gate-with-gate (wrong) or
        // up-with-up (wrong).  n_tile_execute's entry routes silu/gelu +
        // tight + CK-refused to the Sequential strategy (which has a
        // per-expert wide scratch + `apply_gated_act_inplace` + memcpy
        // fallback path) before this code is reached.  The check catches
        // any future code change that bypasses that routing.  It is a
        // runtime check, not an assert: the shipped build strips asserts,
        // and pairing gate-with-gate produces plausible-looking numbers
        // rather than a crash, so a debug-only guard would never fire
        // where it matters.
        if (fused_act != grp_matmul_gated_act_t::swiglu_oai_mul) {
            signal_abort(kNTileAbortTightNotSwiglu);
            return;
        }
        if ((n_tile % 2) != 0) {
            signal_abort(kNTileAbortTightOddNTile);
            return;
        }

        static thread_local AlignedTileScratch scratch;
        const size_t need_bytes = static_cast<size_t>(M[e]) * n_tile * dst_elem;
        if (!grow_scratch(scratch, need_bytes)) {
            signal_abort(kNTileAbortScratchAlloc);
            return;
        }

        // Matmul into scratch at stride n_tile.  `beta` is passed as-is
        // so the caller's beta contract (overwrite / accumulate) still
        // holds at the scratch granularity — but note that "accumulate"
        // semantics onto the tight dst are undefined in tight mode
        // because scratch starts empty each call; the internal-alloc
        // arena always passes beta=0 here.
        execute_expert_slice(layout[e], transA[e], transB_for_tile, M[e],
                n_tile, K[e], alpha[e], src_for_tile, lda_for_tile, w_for_tile,
                ldb_for_tile, b, beta[e], scratch.buf, n_tile,
                is_weights_const[e], 1, tile_params, tile_algo);

        // OOP activation: compact 2I → I into caller's tight dst at the
        // matching column range.
        const int pairs = n_tile / 2;
        apply_swiglu_oai_tile_rows_out_of_place(scratch.buf, /*src_ldc=*/n_tile,
                /*src_col_start=*/0, dst[e], /*dst_ldc=*/ldc[e],
                /*dst_col_start=*/col_start / 2, M[e], pairs, act_dtype);
        return;
    }

    // ── Wide path (caller's ldc ≥ N) ───────────────────────────────────
    // Classic matmul-into-caller's-dst; fused epilogue (if any) runs
    // later via `apply_swiglu_oai()` after an OMP barrier.

    // dst: column offset within each row (ldc unchanged).
    auto *d = static_cast<char *>(dst[e])
            + static_cast<size_t>(col_start) * dst_elem;

    // Per-channel weight quant (`{N}` / `{1, N}`) has already been
    // column-sliced into `tile_params` above; per-tensor wei quant and
    // M-indexed (`{M, *}`) src quant pass through unchanged because
    // they have no N-axis dependency.  Dynamic source quant has
    // already been hoisted into `src_for_tile` / `lda_for_tile` /
    // `tile_params` above — its wrapper short-circuits inside
    // `execute_expert_slice` (`dtypes.src` is now s8).  Per-group
    // weight quant (`{G, N}`) and post-ops with buffers
    // (binary_add/mul) remain blocked by `n_tile_supported` — they
    // would each require additional per-thread repack machinery not
    // present here.
    execute_expert_slice(layout[e], transA[e], transB_for_tile, M[e], n_tile,
            K[e], alpha[e], src_for_tile, lda_for_tile, w_for_tile,
            ldb_for_tile, b, beta[e], d, ldc[e], is_weights_const[e], 1,
            tile_params, tile_algo);
}

// ---------------------------------------------------------------------
// GroupNTileContext::apply_swiglu_oai
// ---------------------------------------------------------------------
//
// Swiglu_oai per-thread fused epilogue.  The caller MUST place an
// OMP barrier between the matmul (`execute_tile`) and this call so every
// thread's matmul writes are globally visible before any thread
// starts reading for activation.
//
// Correctness note — why we split M, not N:
//
//   The matmul split was column-wise (thread t owns cols
//   [2·p_start_t, 2·p_end_t)).  Splitting the epilogue the same way
//   would create a cross-thread write-after-read race on the
//   in-place compaction: thread t writes compact output cols
//   [p_start_t, p_end_t) while thread t' < t still needs to read
//   its own pair cols [2·p_start_{t'}, 2·p_start_t) — and the
//   t-write range starts at p_start_t < 2·p_start_t, so the two
//   ranges overlap.
//
//   Splitting by M instead makes every thread own a disjoint row
//   slice of the (M × N) output.  Reads and writes stay on that
//   thread's own rows, so no cross-thread aliasing is possible on
//   any column.  The in-place compaction within one row is still
//   safe because writing col n happens after reads at cols 2n, 2n+1
//   (both ≥ n) — see the in-place safety note in swiglu_oai_tile_*.
//
//   Cache-locality note: threads no longer re-use the exact column
//   range their matmul populated.  The activation is light element-
//   wise arithmetic, so any remaining hit goes through L3.
//
//   When M[e] < n_thr some threads get m_slice == 0 and no-op — the
//   outer omp parallel region barrier still lets them exit cleanly.
inline void GroupNTileContext::apply_swiglu_oai(const GroupNTilePlan &plan,
        int e, int local_tid, int team_size, int min_n_tile) const {
    if (M[e] <= 0) return;
    // Same `n_thr` as execute_tile() — they MUST agree (see comment on
    // tile_thread_count()) so every matmul column has a row-reader.
    const int n_thr = tile_thread_count(plan, e, team_size, min_n_tile);
    if (n_thr > team_size) {
        signal_abort(kNTileAbortActThreadOverflow);
        return;
    }
    if (local_tid >= n_thr) return;

    // This pass is swiglu-only: it pairs adjacent columns 2n / 2n+1.  The
    // split-halves families pair n with n + I instead, so running them
    // through here produces plausible-looking numbers from the wrong
    // operands.  Nothing in this function reads `fused_act`, and all three
    // barrier-taking executors call it purely on layout flags, so the only
    // thing keeping it correct is that the dispatcher translates wide
    // split-halves to `none` upstream.  Check it here too -- the tight
    // sibling in `execute_tile` already does (`kNTileAbortTightNotSwiglu`), and
    // this is the copy with no guard at all.
    if (fused_act != grp_matmul_gated_act_t::swiglu_oai_mul) {
        signal_abort(kNTileAbortTightNotSwiglu);
        return;
    }

    // swiglu_oai requires even N (gate+up = 2 * intermediate_dim).
    // The dispatcher in group_matmul_dispatch.cpp enforces this for
    // the fused path; re-check here to catch any future caller that
    // bypasses the dispatcher, since the alternative is silently
    // leaving the odd trailing column un-compacted in the output.
    if ((N[e] % 2) != 0) {
        signal_abort(kNTileAbortActOddN);
        return;
    }

    // Row split: this thread owns rows [m_start, m_end) of expert e's
    // (M × N) output and applies the full-width compaction in place.
    const int m_start
            = static_cast<int>(static_cast<int64_t>(M[e]) * local_tid / n_thr);
    const int m_end = static_cast<int>(
            static_cast<int64_t>(M[e]) * (local_tid + 1) / n_thr);
    const int m_slice = m_end - m_start;
    if (m_slice <= 0) return;

    char *row_base = static_cast<char *>(dst[e])
            + static_cast<size_t>(m_start) * ldc[e] * dst_elem;
    const int pairs = N[e] / 2;
    apply_swiglu_oai_tile_rows(
            row_base, m_slice, /*col_start=*/0, pairs, ldc[e], act_dtype);
}

// =====================================================================
// Section B — Planner
// =====================================================================
//
// Pure decision layer for ALGO 3.  All tile / thread / batch choices
// for the supported dtype + shape regimes live here, so future dtype
// tuning (e.g. INT8) is a one-place change.

// Build the topology summary once at the top of n_tile_execute.  Single
// cache-friendly pass over M / N / K populates `max_M`, `max_N`,
// `max_K`, and `min_M_active`; `wei_per_expert = max_N * max_K * elem`
// is also precomputed so downstream helpers don't each re-derive it.
inline GroupNTileTopology summarise_topology(const std::vector<int> &M,
        const std::vector<int> &N, const std::vector<int> &K, int num_threads,
        size_t wei_elem, bool is_int8 = false) {
    GroupNTileTopology t {};
    t.num_ops = static_cast<int>(M.size());
    t.is_int8 = is_int8;
    t.num_threads = num_threads;
    t.ccd_size = std::min(8, num_threads);
    // Ceiling so a partial last CCD (e.g., 126 threads → 16 CCDs, last
    // = 6 cores) still counts — keeps num_ccds consistent with
    // m_tile_execute's planner.
    t.num_ccds = std::max(1, (num_threads + t.ccd_size - 1) / t.ccd_size);

    // Seed running maxima with element 0; sentinel-based init for
    // `min_M_active` so an all-empty input falls through to the
    // `min_M_active = max_M` fallback after the loop.
    t.max_M = M[0];
    t.max_N = N[0];
    t.max_K = K[0];
    t.min_M_active = std::numeric_limits<int>::max();
    for (int i = 0; i < t.num_ops; ++i) {
        if (M[i] > t.max_M) t.max_M = M[i];
        if (N[i] > t.max_N) t.max_N = N[i];
        if (K[i] > t.max_K) t.max_K = K[i];
        if (M[i] > 0 && M[i] < t.min_M_active) t.min_M_active = M[i];
    }
    if (t.min_M_active == std::numeric_limits<int>::max())
        t.min_M_active = t.max_M;

    t.wei_elem = wei_elem;
    t.wei_per_expert = static_cast<size_t>(t.max_N)
            * static_cast<size_t>(t.max_K) * wei_elem;
    return t;
}

// L3-aware batch budget: how many experts' weights (max_N × max_K)
// fit into the aggregate L3 of the running thread team.  Returns
// `topo.num_ops` when the weights themselves are zero-size (defensive
// fallback for degenerate inputs).
inline int compute_l3_batch(const GroupNTileTopology &topo) {
    if (topo.wei_per_expert == 0) return topo.num_ops;
    const size_t kL3Total = get_grp_l3_total_bytes(topo.num_ccds);
    return std::max(1, static_cast<int>(kL3Total / topo.wei_per_expert));
}

// Target batch_size for ProportionalRounds / FixedTeamRounds.  Defaults to the
// L3-aware `min(num_ops, l3_batch)`, but BUMPS up to the team-
// saturating value `num_threads / ccd_size` when:
//
//   1. L3 was binding `target` strictly below the team-saturating
//      value (`l3_batch < num_threads/ccd_size`), AND
//   2. We have at least that many experts (`num_threads/ccd_size <=
//      num_ops`), AND
//   3. The bumped working set is within a small overshoot of
//      aggregate L3 capacity (see `kL3OvershootDen` below).
//
// Check (3) is the safety net: shapes whose per-round working set
// would massively overflow L3 (very large weights) keep the strict
// L3-aware target and avoid victim-cache thrashing, while shapes
// whose per-round working set sits at or just over L3 take the bump
// because the small overshoot is cheaper than leaving threads idle.
inline int compute_target_batch(const GroupNTileTopology &topo, int l3_batch) {
    // Allow a small overshoot above L3 before refusing the bump;
    // tuned to absorb sub-tile alignment slack without inviting
    // victim-cache thrashing on large-weight regimes.
    constexpr size_t kL3OvershootDen = 10;
    const int batch_team_saturating = topo.num_threads / topo.ccd_size;
    int target = std::min(topo.num_ops, std::max(1, l3_batch));
    if (l3_batch < batch_team_saturating
            && batch_team_saturating <= topo.num_ops) {
        const size_t bumped_weight = static_cast<size_t>(batch_team_saturating)
                * topo.wei_per_expert;
        const size_t kL3 = get_grp_l3_total_bytes(topo.num_ccds);
        if (bumped_weight <= kL3 + kL3 / kL3OvershootDen) {
            target = batch_team_saturating;
        }
    }
    return target;
}

// (`sort_indices_by_m` is defined in group_matmul_parallel_common.hpp
//  and is also used by the fused-MoE Op1 executor.)

// Thin wrapper around the generic `fill_ntile_expert_order()` helper
// (defined in group_matmul_parallel_common.hpp, shared with the
// fused-MoE Op1 executor).  Plumbs the result into the stack-
// resident fields on `GroupNTilePlan`: `expert_order[]`,
// `expert_order_size`, and `auto_resolved_order` (the concrete sub-
// mode the auto-picker resolved when env = 0, for APILOG
// transparency).
//
// See the common helper for the full N_ORDER semantics, mode table,
// and auto-picker rationale.
inline void fill_sorted_expert_order(
        GroupNTilePlan &plan, const std::vector<int> &M, int num_ops) {
    fill_ntile_expert_order(plan.expert_order.data(), plan.expert_order_size,
            GroupNTilePlan::kMaxExperts, M, num_ops, &plan.auto_resolved_order);
}

// Effective per-thread decode N-tile size.  Honors the optional
// `ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL_N_TILE` env override (common.hpp,
// cached) when non-zero; otherwise falls back to the compile-time
// `kDecodeNTile = 256` default.  Deployment tuning knob — smaller
// values (e.g. 128) increase subtile-pass count per thread for small
// num_ops / large thread pools; larger values (e.g. 512) reduce
// kernel invocation overhead on wider per-thread N-slices.
inline int effective_decode_n_tile_for_variant(bool is_int8);

[[maybe_unused]] inline int effective_decode_n_tile() {
    // bf16 default; delegates to the variant-aware helper so the env
    // override + constant selection live in exactly one place.
    return effective_decode_n_tile_for_variant(/*is_int8=*/false);
}

// Variant-aware sibling.  When the runtime knows the int8 family is
// engaged on this call (`n_tile_execute` after `prepare_n_tile_custom_kernel`
// resolved an int8 variant), use this overload so the planner's
// per-thread N floor reflects the int8 byte model rather than the
// bf16 byte model — see B.3 in
// `analysis_scratch/int8_ntile_audit.md` for the rationale and
// `kDecodeNTileInt8` in the planner header for the constant.
//
// Today `kDecodeNTileInt8 == kDecodeNTile` so the two overloads
// return identical values; the int8 value can be changed later
// without touching the bf16 callers.  The env override
// (`ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL_N_TILE`) is shared between
// families: when set, both overloads honour it, which matches the
// existing single-knob deployment story.
inline int effective_decode_n_tile_for_variant(bool is_int8) {
    const int ov = get_grp_matmul_custom_kernel_n_tile();
    if (ov > 0) return ov;
    return is_int8 ? kDecodeNTileInt8 : kDecodeNTile;
}

// Variant-aware prompt-class min-tile.  Same one-source-of-truth
// pattern as `effective_decode_n_tile_for_variant`.  The env
// override knob does not currently apply to the prompt-class
// floor (`kMinNTile` is hard-coded today); when D.1 surfaces a
// distinct optimum, plumb a new env knob here.
inline int min_n_tile_for_variant(bool is_int8) {
    return is_int8 ? kMinNTileInt8 : kMinNTile;
}

// NOTE: `n_tile_from_target_count` moved to
// `group_matmul_n_tile_planner.hpp` and the single-expert adaptive sizer
// to `single_expert/single_expert_hooks.hpp` (`se_adaptive_min_n_tile`).

// ── CCD-fill N-tile (multi-expert decode_dynamic only) ───────────────
// SCOPE: the CcdExpertWaves executor, which hands each active expert to a
// single CCD whose `ccd_size` lanes cooperatively N-split it using
// `min_n_tile`.  A wide fixed tile on a NARROW-N expert yields fewer tiles
// than lanes, so the surplus lanes idle for the whole expert (N=1536 with a
// 256 tile = 6 tiles < 8 lanes).  Only in that under-filled case shrink the
// tile so the count lands on exactly `ccd_size`; an expert already yielding
// >= ccd_size tiles keeps `phase_cap`, making this a no-op there.
// `ZENDNNL_GRP_MATMUL_N_TILE_CCD_FILL=0` restores the legacy fixed tile.
inline int ccd_fill_min_n_tile(const GroupNTileTopology &topo, int phase_cap) {
    if (!get_grp_n_tile_ccd_fill()) return phase_cap;
    // Defense in depth: the planner gate already keeps `num_ops == 1` out of
    // CcdExpertWaves, and a lone expert's tile is owned by
    // `se_adaptive_min_n_tile`, so refuse here rather than resize it.
    if (is_single_dense_expert(topo.num_ops)) return phase_cap;
    const int ccd_size = std::max(1, topo.ccd_size); // = min(8, num_threads)
    // Round UP: a ragged final slice still occupies a lane, so `floor` would
    // understate the count (N=2000 with a 256 tile is 8 tiles, not 7) and
    // resize an expert that already fills every lane.
    const int cap = std::max(1, phase_cap);
    const int cur_tiles = std::max(1, (topo.max_N + cap - 1) / cap);
    if (cur_tiles >= ccd_size) return phase_cap; // already fills the CCD
    return n_tile_from_target_count(
            topo, phase_cap, ccd_size, get_grp_n_tile_floor());
}

// ── NR-alignment floor for the adaptive sizers ───────────────────────
// MANDATORY post-pass on anything the two sizers above return, before it
// becomes `plan.min_n_tile`.  `tile_thread_count` caps an expert's team at
// `N[e] / min_n_tile` while `aligned_n_split` can only cut `N[e] / nr_align`
// aligned slices, so a `min_n_tile` BELOW `nr_align` lets `n_thr` exceed the
// alignable slice count and `aligned_n_split` drops to its UNALIGNED even
// split.  On a custom-kernel plan that breaks `dispatch_tile`'s
// `col_start % pack_nr == 0` / `n_tile % pack_nr == 0` contract: a
// mis-aligned `col_start` indexes the wrong o-block and a mis-aligned
// `n_tile` drops tail columns.  Both are asserted, but we ship `-DNDEBUG`,
// so a release build gets silent numerics rather than a trap.  The legacy
// fixed tile cleared this implicitly (`phase_cap` >= 256); the adaptive
// sizers quantise to 32, so the floor is re-imposed here — unconditionally,
// since an aligned split is what the AOCL path wants too.
inline int nr_aligned_min_n_tile(int min_n_tile, int nr_align) {
    return std::max(min_n_tile, std::max(1, nr_align));
}

// ── Auto-select mirror ───────────────────────────────────────────────
// Returns true when ALGO 0's auto-selector (`auto_select_algo` in
// `group_matmul_dispatch.cpp`) would have picked ALGO 1
// (sequential_execute) for this shape rather than ALGO 3.  The
// planner uses this to route to `execute_sequential` so that calls
// pinned with `ZENDNNL_GRP_MATMUL_ALGO=3` behave identically to
// auto-pick (env=0) on shapes where ALGO 1 is the better choice —
// only the execution_path label distinguishes the two paths
// (`flat_n_tile_sequential` vs `sequential_execute`) for telemetry.
//
// Mirror of `auto_select_algo`'s decision tree, simplified to the
// portions reachable here (we know we're already in n_tile_execute, so
// `n_tile_safe` is implicitly true and Rule 0 is handled by the
// R3 capacity gate that runs alongside this check):
//
//   Rule 1  num_ops ≥ num_threads        → ALGO 3 (many experts)
//   Rule 2  num_ops ≤ kFewExpertsAlgo1   → ALGO 1 (few experts)
//   Rule 3  9 ≤ num_ops < num_threads,
//           prompt-class (max_M > kDecodeMaxM)  → ALGO 1
//           decode-class (max_M ≤ kDecodeMaxM)  → ALGO 3
//
// Critically: Rule 1 takes precedence over Rule 3's M-driven check,
// so a many-expert prompt call (num_ops ≥ num_threads, large max_M)
// stays on ALGO 3 — the prompt → ALGO 1 routing only fires when
// num_ops < num_threads.  This is the same priority order
// `auto_select_algo` applies; mirroring it keeps the forced env=3
// strategy choice identical to auto (env=0) without per-shape
// carve-outs here.
inline bool auto_select_would_pick_algo1(const GroupNTileTopology &topo) {
    // Rule 1: num_ops ≥ num_threads → ALGO 3 (many experts).
    if (topo.num_ops >= topo.num_threads) return false;
    // Rule 2: few experts → ALGO 1.
    if (topo.num_ops <= kFewExpertsAlgo1) return true;
    // Rule 3 (M-driven): prompt → ALGO 1, decode → ALGO 3.
    return (topo.max_M > kDecodeMaxM);
}

// ── Viability check (PERF heuristic, not structural) ─────────────────
// N-tiling only helps when N is large enough to create useful tiles
// AND the rounds path actually needs to split N across threads.  Two
// regimes:
//
//   * Per-expert team (`team_size_est = num_threads / num_ops ≥ 2`):
//     each expert gets a team of `team_size_est` threads that must
//     split N.  The per-thread tile must be ≥ kMinNTile (prompt) or
//     kDecodeNTile (decode) to keep the microkernel efficient.
//     Below that, AOCL DLP packing the full row once and saturating
//     the team (Sequential) wins.
//
//   * One-thread-per-expert (`team_size_est ≤ 1`): `num_ops ≥
//     num_threads/2` so the rounds executor assigns ≤ 1 thread per
//     expert and the per-thread tile equals the full expert width N.
//     There is NO N-split, hence NO per-thread tile-min to satisfy —
//     N-tile viability is trivially TRUE.  Without this carve-out a
//     many-expert prompt call (e.g. num_ops near num_threads, narrow
//     max_N, large max_M) would fail the prompt min-tile gate
//     (max_N/kMinNTile < ccd_size/2) and demote to Sequential, even
//     though the rounds executor would run one thread per expert with
//     the full-width tile.
//
// Used by `plan_group_n_tile` ONLY when `n_tile_strategy == 0` (auto
// mode) — under explicit `n_tile_strategy = {1, 2}` the user has
// opted into N-tile and viability is a soft hint, not a gate (see
// the precedence diagram in `plan_group_n_tile`).
inline bool ntile_viable(const GroupNTileTopology &topo) {
    const int team_size_est = topo.num_threads / std::max(1, topo.num_ops);
    // One-thread-per-expert carve-out: no per-expert team split → no
    // tile-min requirement.  `max_N > 0` is a defence-in-depth structural
    // check (zero-N callers are rejected upstream by the dispatcher).
    if (team_size_est <= 1) return topo.max_N > 0;
    const int viability_min_tile = (topo.max_M <= kDecodeMaxM)
            ? effective_decode_n_tile_for_variant(topo.is_int8)
            : min_n_tile_for_variant(topo.is_int8);
    const int tiles_available = topo.max_N / viability_min_tile;
    const int min_useful = (topo.num_ops > topo.num_ccds)
            ? std::max(1, topo.ccd_size / 2)
            : std::max(1, team_size_est / 2);
    return tiles_available >= min_useful;
}

// ── (D) Decode parallel ──────────────────────────────────────────────
// Equal CCD-sized team per expert, all concurrent, no barriers.
// Eligible only on decode-class shapes with enough experts, fitting
// in CCDs, and balanced M distribution (skew_ratio ≤ 4).  High M-
// skew would leave large-M experts' surplus threads idle (capped by
// their N-tile count) while small-M experts bottleneck.
//
// Returns true when the plan is finalised as StaticExpertTeams; false when the
// caller should fall through to the rounds-based strategies.
inline bool try_decode_d_plan(
        const GroupNTileTopology &topo, GroupNTilePlan &plan) {
    if (topo.max_M > kDecodeMaxM) return false;
    const int decode_n_tile = effective_decode_n_tile_for_variant(topo.is_int8);
    const int team_size_est = topo.num_threads / std::max(1, topo.num_ops);
    const int skew_ratio = (topo.min_M_active > 0)
            ? (topo.max_M / topo.min_M_active)
            : topo.max_M;
    const bool eligible = topo.num_ops >= 6 && topo.num_ops <= topo.num_ccds
            && topo.min_M_active >= 3 && skew_ratio <= 4
            && topo.max_N / decode_n_tile <= team_size_est;
    if (!eligible) return false;

    // Equal thread allocation per expert, capped at the available
    // N-tile count — M-proportional allocation would just leave
    // large-M experts idle while small-M becomes the bottleneck.
    const int max_tiles = topo.max_N / decode_n_tile;
    const int thr_per_expert
            = std::max(1, std::min(topo.num_threads / topo.num_ops, max_tiles));
    plan.strategy = GroupNTileStrategy::StaticExpertTeams;
    plan.min_n_tile = decode_n_tile;
    plan.decode_thr_per_expert = thr_per_expert;
    plan.decode_total_threads = topo.num_ops * thr_per_expert;
    return true;
}

// Force-StaticExpertTeams path — used when the user pins
// `ZENDNNL_GRP_MATMUL_N_TILE_STRATEGY=1` and explicitly asks the
// planner to bypass the perf-eligibility heuristics
// (`try_decode_d_plan`'s `max_M ≤ 32`, `num_ops ∈ [6, num_ccds]`,
// `min_M_active ≥ 3`, `skew_ratio ≤ 4`, `max_N / decode_n_tile ≤
// team_size_est`).  Lets the caller run StaticExpertTeams on shapes the
// auto-heuristic would normally route to Rounds or to ALGO 1
// (e.g. a prompt-class call with `num_ops > num_ccds`, where the
// eligibility's `num_ops ≤ num_ccds` gate refuses).
//
// One structural floor remains: `num_threads >= num_ops`.  StaticExpertTeams's
// executor needs `num_ops × thr_per_expert` threads and maps
// `tid / thr_per_expert → expert`.  If the team is smaller than
// `num_ops` we'd over-subscribe the OMP team and the integer-division
// mapping would collide on the wrap, so return false here and let the
// caller fall through to Rounds.
//
// `thr_per_expert` for the force path is `max(1, num_threads/num_ops)`
// — the eligibility-path's additional `max_tiles` cap is dropped so
// per-thread N slices can go below `decode_n_tile` (the user is
// asking us to ignore that perf threshold).
inline bool force_decode_d_plan(
        const GroupNTileTopology &topo, GroupNTilePlan &plan) {
    if (topo.num_threads < topo.num_ops) return false;
    const int decode_n_tile = effective_decode_n_tile_for_variant(topo.is_int8);
    const int thr_per_expert
            = std::max(1, topo.num_threads / std::max(1, topo.num_ops));
    plan.strategy = GroupNTileStrategy::StaticExpertTeams;
    plan.min_n_tile = decode_n_tile;
    plan.decode_thr_per_expert = thr_per_expert;
    plan.decode_total_threads = topo.num_ops * thr_per_expert;
    return true;
}

// ── (E) Decode dynamic (CCD-cohesive) plan ───────────────────────────
// Eligibility/parameterisation for the CCD-cohesive CcdExpertWaves
// executor, for the decode-class regime StaticExpertTeams does not serve:
// small max_M with `num_ops > num_ccds` (the executor maps whole
// experts onto CCDs and processes them in per-CCD waves, so it also
// runs correctly when `num_ops > num_threads`).
//
// CcdExpertWaves is reached under BOTH the force knob
// (`ZENDNNL_GRP_MATMUL_N_TILE_STRATEGY=3`, the default) AND the auto path
// (strategy 0): the same gate in `plan_group_n_tile`
// (`decode_class && decdyn_pick && dyn_single_pool_safe`) drives the
// engage-vs-fall-through decision for both, and `force_decode_dynamic_plan`
// below commits the plan.  A non-engaging shape simply falls through to the
// AOCL strict-stable / Rounds branches.  Note `decdyn_pick` is MULTI-expert
// only: mapping whole experts onto CCDs is meaningless for `num_ops == 1`,
// which would land on a single CCD and idle the rest of the team, so the
// single dense expert stays on the Rounds path and its adaptive N-tile sizer.

// Force path for `ZENDNNL_GRP_MATMUL_N_TILE_STRATEGY=3`: commit to the
// CcdExpertWaves executor once the gate in `plan_group_n_tile` selects
// it.  Unlike `force_decode_d_plan` there is no `num_threads >= num_ops`
// floor — the executor maps experts onto CCDs (not thread id onto
// expert), so it is correct for any thread count.  The only structural
// floor is that a tile exists (`max_N > 0`).
inline bool force_decode_dynamic_plan(
        const GroupNTileTopology &topo, GroupNTilePlan &plan) {
    if (topo.max_N <= 0) return false;
    plan.strategy = GroupNTileStrategy::CcdExpertWaves;
    // Its tile is sized per CCD below, not by the balanced decode split.
    plan.se_balanced = false;
    // Size the decode tile so a NARROW-N expert fills every lane of the CCD
    // it is assigned to instead of leaving the surplus idle; a wide-N expert
    // that already fills its CCD keeps the legacy fixed tile untouched.
    // `plan.nr_align` is assigned at the top of `plan_group_n_tile`, well
    // before this commit point, so the alignment floor is available here.
    plan.min_n_tile = nr_aligned_min_n_tile(
            ccd_fill_min_n_tile(
                    topo, effective_decode_n_tile_for_variant(topo.is_int8)),
            plan.nr_align);
    return true;
}

// ── (A) ProportionalRounds plan — L3-aware adaptive batching ─────────────────
// Instead of running all experts concurrently with few threads each
// (L3-thrashing for large weights), process in batches sized to
// maximise threads per expert AND keep concurrent weights in L3.
// `compute_target_batch` bumps the batch up toward num_threads/ccd_size
// when the bumped working set still fits L3, so every round saturates
// the thread team.
inline void build_few_experts_plan(
        const GroupNTileTopology &topo, int ab_min_tile, GroupNTilePlan &plan) {
    const int l3_batch = compute_l3_batch(topo);
    const int batch_size = compute_target_batch(topo, l3_batch);
    const int max_n_thr = std::max(1, topo.max_N / ab_min_tile);

    plan.strategy = GroupNTileStrategy::ProportionalRounds;
    plan.min_n_tile = ab_min_tile;
    plan.batch_size = batch_size;
    plan.max_n_thr = max_n_thr; // n_thr_fixed = 0 → per-round
}

// ── (B) FixedTeamRounds round-scheduler candidates ───────────────────────
// Three competing shapes differ only in how per-round thread count
// and round size are resolved:
//   S_A  Single-round: one round of num_ops experts, n_thr per expert
//        capped at ccd_size and the N-tile count.  Eligible only when
//        num_threads ≥ num_ops (every expert gets ≥1 thread).
//   S_B  Multi-round (legacy): fixed n_thr = ccd_size, batch = capped
//        L3-aware target.  walk_wall = n_rounds / n_thr.
//   S_C  Balanced-rounds: same n_rounds as multi but spreads experts
//        evenly across rounds (round sizes differ by ≤ 1) and scales
//        n_thr proportionally (capped by max_tiles).  Saturates the
//        tail.
//
// The picker consumes a plain `RoundCandidates` (declared in
// group_matmul_n_tile.hpp) so `plan_group_n_tile` stays a thin
// orchestrator and the candidate-building logic is isolated.
inline RoundCandidates build_round_candidates(
        const GroupNTileTopology &topo, int ab_min_tile) {

    RoundCandidates c {};
    c.max_tiles = std::max(1, topo.max_N / ab_min_tile);
    const int l3_batch = compute_l3_batch(topo);
    const int target_batch = compute_target_batch(topo, l3_batch);
    c.capped_batch = std::max(1, std::min(target_batch, topo.num_threads));

    // S_A single-round.
    c.n_thr_single = std::max(1,
            std::min({topo.ccd_size, c.max_tiles,
                    topo.num_threads / std::max(1, topo.num_ops)}));
    c.single_eligible = (topo.num_threads >= topo.num_ops);
    c.wall_single = c.single_eligible
            ? 1.0 / static_cast<double>(c.n_thr_single)
            : std::numeric_limits<double>::infinity();

    // S_B multi-round.
    c.n_thr_multi = std::max(1,
            std::min({topo.ccd_size, c.max_tiles,
                    topo.num_threads / c.capped_batch}));
    c.batch_multi = std::max(
            1, std::min(c.capped_batch, topo.num_threads / c.n_thr_multi));
    c.n_rounds_multi = (topo.num_ops + c.batch_multi - 1) / c.batch_multi;
    c.wall_multi = static_cast<double>(c.n_rounds_multi)
            / static_cast<double>(c.n_thr_multi);

    // S_C balanced-rounds.
    const int n_rounds_bal = c.n_rounds_multi;
    c.balanced_batch
            = std::max(1, (topo.num_ops + n_rounds_bal - 1) / n_rounds_bal);
    c.wall_balanced = 0.0;
    int processed = 0;
    for (int r = 0; r < n_rounds_bal; ++r) {
        const int rs = std::min(c.balanced_batch, topo.num_ops - processed);
        if (rs <= 0) break;
        const int thr
                = std::max(1, std::min(topo.num_threads / rs, c.max_tiles));
        c.wall_balanced += 1.0 / static_cast<double>(thr);
        processed += rs;
    }
    return c;
}

// Pick S_A / S_B / S_C either via forced env (ZENDNNL_GRP_MATMUL_N_ROUNDS)
// or by AUTO cost model:
//   AUTO: lowest wall among the eligible set.
//     * num_threads ≤ 64 → {single, multi, balanced}
//     * num_threads > 64 → {single, multi}  (balanced excluded because
//                         thr_per_expert > ccd_size spans CCDs and
//                         misses the DLP kernel's blocking factor).
//   Ties resolve to multi (keeps thr = ccd_size, the DLP sweet spot).
//   Forced single falls back to the same {multi, balanced} cost-model
//   comparison when single is infeasible (num_threads < num_ops).
//
// SCOPE: this cost model is consulted only on the legacy / custom-
// kernel path of `plan_group_n_tile`.  The default non-custom AOCL
// path takes the strict-stable shortcut (n_thr_fixed = stable,
// batch_size = num_threads/stable) and does NOT call this function.
// Empirical observations below apply specifically to the custom
// BF16 microkernel running with shape-keyed pack cache.
// (`RoundPick` enum lives in group_matmul_n_tile.hpp.)
inline RoundPick pick_round_strategy(
        const GroupNTileTopology &topo, const RoundCandidates &c) {
    // Above 64 threads a Balanced round's `thr_per_expert` can exceed
    // `ccd_size`, spanning CCDs and missing the DLP kernel's blocking
    // factor.  Hoisted so the forced-Single fallback shares the rule.
    const bool consider_balanced = (topo.num_threads <= 64);

    const int rounds_mode = get_grp_n_rounds_mode();
    if (rounds_mode == 1) {
        if (c.single_eligible) return RoundPick::SingleRound;
        // Force-Single is infeasible (num_threads < num_ops): defer to the
        // cost-model tail below rather than hardcoding Balanced, which
        // splits rounds by EXPERT and so runs only ceil(num_ops/2) threads
        // just above num_threads, while Multi keeps round 0 full.
        //
        // One-shot warning that single-round did not take effect.  Note
        // N_ROUNDS defaults to 1, so this arm is the DEFAULT on this path,
        // not an opt-in override — the warning can fire for a caller that
        // never set the knob.  Atomic CAS, not a plain `static bool`, since
        // concurrent planner invocations would race.
        static const bool s_log_fallback = apilog_warning_enabled();
        static std::atomic<bool> s_warned {false};
        bool expected = false;
        if (s_log_fallback
                && s_warned.compare_exchange_strong(
                        expected, true, std::memory_order_relaxed)) {
            apilog_warning(
                    "[GRP_MATMUL.PLAN WARN] N_ROUNDS=1 (the default)"
                    " single-round infeasible (num_threads=",
                    topo.num_threads, " < num_ops=", topo.num_ops,
                    "); falling back to the cost model's Multi/Balanced"
                    " choice instead.  This warning fires once per"
                    " process; subsequent calls follow the same"
                    " documented fallback silently.");
        }
        if (consider_balanced && c.wall_balanced < c.wall_multi) {
            return RoundPick::BalancedRounds;
        }
        return RoundPick::MultiRound;
    }
    if (rounds_mode == 2) return RoundPick::MultiRound;
    if (rounds_mode == 3) return RoundPick::BalancedRounds;

    // ── L3-spill penalty on Single (auto cost model) ─────────────────
    // The plain `wall_single = 1 / n_thr_single` metric assumes the
    // per-expert weight footprint is L3-resident, which is true only
    // when the entire concurrent set of `num_ops` experts fits in
    // aggregate L3.  In Single mode every expert dispatches at the same
    // time (no rounds), so the live-set is `num_ops × wei_per_expert`
    // — for fused-MoE decode with several active experts and weights
    // in the multi-tens-of-MB range, this typically exceeds aggregate
    // L3 and every call streams weights from DRAM.  Multi and Balanced amortise the
    // spill across rounds whose individual working sets are sized by
    // `compute_l3_batch` to fit, so their `wall_*` already reflect the
    // L3-resident regime.
    //
    // Penalise `wall_single` by the spill ratio so the picker treats a
    // 2× DRAM-bound Single as twice as costly as a perfectly-fitting
    // Single.  The factor is conservative (linear in spill) — actual
    // DRAM bandwidth is shared across CCDs and contention isn't strictly
    // linear, but the linear approximation is sufficient to flip the
    // pick toward Balanced/Multi in the regime where Single's wall_*
    // is unrealistic.
    double wall_single_adj = c.wall_single;
    if (c.single_eligible && topo.wei_per_expert > 0) {
        const size_t single_concurrent
                = static_cast<size_t>(topo.num_ops) * topo.wei_per_expert;
        const size_t l3_total = get_grp_l3_total_bytes(topo.num_ccds);
        if (single_concurrent > l3_total) {
            const double spill = static_cast<double>(single_concurrent)
                    / static_cast<double>(std::max<size_t>(l3_total, 1));
            wall_single_adj = c.wall_single * spill;
        }
    }

    // ── Thin-single-round correction ─────────────────────────────────
    // Even with L3 fitting, Single's wall = 1/thr undercounts when
    // `thr_per_expert < ccd_size` because the DLP kernel's NR-blocking
    // is tuned for ccd_size-wide teams and partial-tile misalignment
    // plus cross-CCD coordination add fixed-cost overhead the model
    // doesn't capture.  Effect is most visible at the cliff `n_thr_single
    // ∈ [ccd_size*3/4, ccd_size)` for many-experts MoE decode: the model
    // picks Single while Multi/Balanced is the better choice in practice;
    // at or near ccd_size the model is correct and Single is selected.
    // Trigger condition: thin Single + few rounds (Multi/Balanced fits
    // in a 1-2 round tail).  Above 2 rounds the cost model's tail
    // approximation is sound and we trust the wall_* values.
    //
    // Tie-breaker: at ≤64t Balanced is in the eligible set and is
    // typically equal-or-better than Multi (more thr/expert per round
    // when team_size > ccd_size on a single-CCD-shape).  At >64t
    // Balanced is excluded (cross-CCD coord overhead dominates), so
    // the correction lands on Multi as the original logic.
    if (c.single_eligible) {
        const int thr_single
                = std::max(1, topo.num_threads / std::max(1, topo.num_ops));
        const int ccd_floor = std::max(1, (topo.ccd_size * 3) / 4);
        const bool single_thin = (thr_single < ccd_floor);
        if (single_thin && c.n_rounds_multi > 0 && c.n_rounds_multi <= 2) {
            if (consider_balanced && c.wall_balanced <= c.wall_multi) {
                return RoundPick::BalancedRounds;
            }
            return RoundPick::MultiRound;
        }
    }

    if (c.single_eligible && wall_single_adj < c.wall_multi
            && (!consider_balanced || wall_single_adj <= c.wall_balanced)) {
        return RoundPick::SingleRound;
    }
    if (consider_balanced && c.wall_balanced < c.wall_multi) {
        return RoundPick::BalancedRounds;
    }
    return RoundPick::MultiRound;
}

// ── AUTO adaptive multi-tier thread allocator ──────────────────────────
// Engaged by `ZENDNNL_GRP_MATMUL_N_TILE_HEAVY_THRESHOLD=0`.
//
// Builds an asymmetric, M-skew-aware per-expert thread plan inside the
// existing ALGO 3 FixedTeamRounds Single-round shape.  The output is
// written to `plan.expert_thread_counts[]` (consumed by the CK
// executor's prefix-sum scan), exactly like the legacy single-threshold
// path — only the way the array is populated differs.
//
// Three-tier policy with budget-aware compression:
//   * `T_high = max(M_p95, M_max * 0.40)`  → up to 8 threads / expert
//   * `T_mid  = max(M_p75, M_max * 0.20)`  → up to 4 threads / expert
//   * `T_low  = max(M_p50, M_max * 0.10)`  → up to 2 threads / expert
//   * everyone else                        → 1 thread / expert
//
// Eligibility gates (return `false` → fall back to Phase B silently):
//   1. `num_active < kMinExpertsForTier` — too few experts to gain.
//   2. `num_active >= num_threads` — no extras-budget at all.
//   3. `M_max / max(1, M_mean_active) < kMinSkew` — distribution is
//      flat; tiering would add overhead without converting threads
//      into wall-time savings.
//   4. `per_expert_cap_hybrid < 2` — every tier would clip to 1 thread.
//
// Budget math (each call):
//   preferred_extras = n_high * 7 + n_mid * 3 + n_low * 1
//   available_extras = num_threads - num_active_experts
//   if preferred ≤ available: assign full target; water-fill leftover
//                             into high tier by M-weight.
//   else:                     scale = available / preferred; round
//                             extras down, then M-weighted rounding
//                             water-fill consumes the remainder.
//
// Per-expert cap (always enforced AFTER tier allocation):
//   cap[e] = min(ccd_size, max_tiles, N[e] / ab_min_tile)
//
// Returns true iff the path applied (plan was populated and
// `variable_expert_teams` set).  Caller is expected to short-circuit
// the Phase B fallback in that case.
inline bool apply_adaptive_tiers(const GroupNTileTopology &topo,
        const RoundCandidates &c, int ab_min_tile, GroupNTilePlan &plan,
        const std::vector<int> &M, const std::vector<int> &N) {
    // Eligibility threshold constants.  Intentionally conservative so the
    // path stays a no-op on workloads that don't match the M-skew
    // bottleneck pattern (e.g. decode shapes with small M_max).
    constexpr int kMinExpertsForTier = 8;
    constexpr double kMinSkew = 2.5; // M_max / M_mean threshold

    // Decode safety guard — defence-in-depth.  The caller in
    // `apply_round_pick` already gates the AUTO entry on
    // `max_M > kDecodeMaxM`, but mirror the same check here so any
    // future direct caller (test harness, alternative dispatcher) cannot
    // engage AUTO on a decode-class shape and re-introduce the decode
    // regression that motivated the gate.  See the comment block in
    // `apply_round_pick` for the rationale.
    if (topo.max_M <= kDecodeMaxM) return false;

    const int nops = topo.num_ops;
    if (nops < kMinExpertsForTier) return false;

    const int per_expert_cap_hybrid = std::min(topo.ccd_size, c.max_tiles);
    if (per_expert_cap_hybrid < 2) return false;

    // Build (M, e, cap) entries; count active experts and compute
    // M_max / M_total in a single pass.
    struct HE {
        int M;
        int e;
        int cap;
    };
    HE pairs[GroupNTilePlan::kMaxExperts];
    int n_active = 0;
    int m_max = 0;
    int64_t m_sum = 0;
    for (int e = 0; e < nops; ++e) {
        const int m = (e < static_cast<int>(M.size()) && M[e] > 0) ? M[e] : 0;
        const int my_N = (e < static_cast<int>(N.size())) ? N[e] : 0;
        const int my_cap = std::min(
                per_expert_cap_hybrid, my_N / std::max(1, ab_min_tile));
        pairs[e].M = m;
        pairs[e].e = e;
        pairs[e].cap = std::max(1, my_cap);
        if (m > 0) {
            ++n_active;
            m_sum += m;
            if (m > m_max) m_max = m;
        }
    }
    if (n_active < kMinExpertsForTier) return false;
    // Insufficient budget: every active expert already wants 1 thread.
    // Without extras to redistribute the tier path can't help.
    const int extras_budget = topo.num_threads - n_active;
    if (extras_budget <= 0) return false;
    const double m_mean
            = static_cast<double>(m_sum) / static_cast<double>(n_active);
    if (m_mean <= 0.0 || static_cast<double>(m_max) / m_mean < kMinSkew)
        return false;

    // Sort by M descending (heavy-first); inactive (M=0) trails.
    std::sort(pairs, pairs + nops, [](const HE &a, const HE &b) {
        if (a.M != b.M) return a.M > b.M;
        return a.e < b.e;
    });

    // Compute percentile breakpoints over the ACTIVE experts (the first
    // `n_active` entries of the sorted array, M-descending).  P95 is
    // the M at index `floor(n_active * 0.05)`, etc.
    auto pct_idx = [&](double pct) -> int {
        int idx = static_cast<int>(std::floor(n_active * (1.0 - pct)));
        if (idx < 0) idx = 0;
        if (idx >= n_active) idx = n_active - 1;
        return idx;
    };
    const int M_p95 = pairs[pct_idx(0.95)].M;
    const int M_p75 = pairs[pct_idx(0.75)].M;
    const int M_p50 = pairs[pct_idx(0.50)].M;

    // Tier thresholds — max(percentile, M_max * fraction).  The
    // fraction guard prevents pathological cases (e.g. all-mediums-no-
    // heavies) from sliding the tier boundaries to zero.
    const int T_high = std::max(M_p95, static_cast<int>(m_max * 0.40));
    const int T_mid = std::max(M_p75, static_cast<int>(m_max * 0.20));
    const int T_low = std::max(M_p50, static_cast<int>(m_max * 0.10));

    // Per-tier target threads (capped per-expert downstream).
    constexpr int kTgtHigh = 8;
    constexpr int kTgtMid = 4;
    constexpr int kTgtLow = 2;

    // Classify each active expert; count tier sizes.  We keep tier
    // boundaries strict (≥), so the classification is monotone in M
    // (high → mid → low → baseline) along the M-descending sort.
    int tier[GroupNTilePlan::kMaxExperts] = {0}; // 3=high, 2=mid, 1=low, 0=base
    int n_high = 0, n_mid = 0, n_low = 0;
    for (int i = 0; i < n_active; ++i) {
        const int m = pairs[i].M;
        int t = 0;
        if (m >= T_high) {
            t = 3;
            ++n_high;
        } else if (m >= T_mid) {
            t = 2;
            ++n_mid;
        } else if (m >= T_low) {
            t = 1;
            ++n_low;
        }
        tier[i] = t;
    }
    // If the high tier is empty AND mid tier is empty, the workload
    // doesn't satisfy the M-skew premise of the optimisation despite
    // passing the broad skew gate above.  Fall back to Phase B.
    if (n_high == 0 && n_mid == 0) return false;

    // Compute preferred extras (above the implicit 1-thread baseline).
    const int preferred_extras = n_high * (kTgtHigh - 1) + n_mid * (kTgtMid - 1)
            + n_low * (kTgtLow - 1);
    if (preferred_extras <= 0) return false;

    // Per-tier ROUNDED extras after budget compression.  Use double
    // arithmetic for the scaling and a single rounding pass.
    double scale = 1.0;
    if (preferred_extras > extras_budget) {
        scale = static_cast<double>(extras_budget)
                / static_cast<double>(preferred_extras);
    }
    const int ext_high = static_cast<int>(std::floor((kTgtHigh - 1) * scale));
    const int ext_mid = static_cast<int>(std::floor((kTgtMid - 1) * scale));
    const int ext_low = static_cast<int>(std::floor((kTgtLow - 1) * scale));

    // Initial allocation: 1 baseline + tier extras (clipped by cap).
    int alloc[GroupNTilePlan::kMaxExperts] = {0};
    int used_extras = 0;
    for (int i = 0; i < n_active; ++i) {
        int t = tier[i];
        int e = (t == 3)   ? (1 + ext_high)
                : (t == 2) ? (1 + ext_mid)
                : (t == 1) ? (1 + ext_low)
                           : 1;
        if (e > pairs[i].cap) e = pairs[i].cap;
        alloc[i] = e;
        used_extras += (e - 1);
    }

    // Water-fill the rounding leftover (extras_budget - used_extras),
    // M-weighted, longest-job-first.  Reuses the same lhs * best_rhs
    // cross-multiply pattern as the legacy single-threshold path.
    int remaining = extras_budget - used_extras;
    while (remaining > 0) {
        int best_i = -1;
        int64_t best_lhs = -1;
        int64_t best_rhs = 1;
        for (int i = 0; i < n_active; ++i) {
            if (alloc[i] >= pairs[i].cap) continue;
            const int64_t lhs = static_cast<int64_t>(pairs[i].M);
            const int64_t rhs = static_cast<int64_t>(alloc[i] + 1);
            if (best_i < 0 || lhs * best_rhs > best_lhs * rhs) {
                best_i = i;
                best_lhs = lhs;
                best_rhs = rhs;
            }
        }
        if (best_i < 0) break; // every active expert at its cap
        alloc[best_i] += 1;
        remaining -= 1;
    }

    // Commit to `expert_thread_counts[]`.  Inactive experts (M==0)
    // keep their default-zero slot — the prefix-sum scan skips them.
    for (int i = 0; i < n_active; ++i) {
        plan.expert_thread_counts[pairs[i].e] = static_cast<int16_t>(alloc[i]);
    }
    // Inactive entries (sorted last) — zero out defensively to avoid
    // stale values from a prior populate path that ran on the same
    // plan object before the dispatcher decided to retry.
    for (int i = n_active; i < nops; ++i) {
        plan.expert_thread_counts[pairs[i].e] = 0;
    }
    plan.variable_expert_teams = true;
    plan.n_thr_fixed = 0; // executor uses per-expert scan only

    static const bool s_log = apilog_info_enabled();
    if (s_log) {
        apilog_info(
                "[GRP_MATMUL.PLAN.AUTO_TIER] adaptive_tiers applied"
                " n_active=",
                n_active, " n_high=", n_high, " n_mid=", n_mid,
                " n_low=", n_low, " M_max=", m_max, " T_high=", T_high,
                " T_mid=", T_mid, " T_low=", T_low,
                " preferred_extras=", preferred_extras,
                " available_extras=", extras_budget, " scale=", scale,
                " heaviest_alloc=", alloc[0], " num_threads=", topo.num_threads,
                " per_expert_cap=", per_expert_cap_hybrid);
    }
    return true;
}

inline bool active_experts_have_uniform_nk(const std::vector<int> &M,
        const std::vector<int> &N, const std::vector<int> &K) {
    int ref_N = 0;
    int ref_K = 0;
    bool seen_active = false;
    const int nops = static_cast<int>(M.size());
    for (int e = 0; e < nops; ++e) {
        if (M[e] <= 0) { continue; }
        const int n = (e < static_cast<int>(N.size())) ? N[e] : 0;
        const int k = (e < static_cast<int>(K.size())) ? K[e] : 0;
        if (!seen_active) {
            ref_N = n;
            ref_K = k;
            seen_active = true;
            continue;
        }
        if (n != ref_N || k != ref_K) { return false; }
    }
    return true;
}

inline void apply_round_pick(const GroupNTileTopology &topo,
        const RoundCandidates &c, RoundPick pick, int ab_min_tile,
        GroupNTilePlan &plan, const std::vector<int> &M,
        const std::vector<int> &N, const std::vector<int> &K, bool use_custom) {
    plan.strategy = GroupNTileStrategy::FixedTeamRounds;
    plan.min_n_tile = ab_min_tile;
    switch (pick) {
        case RoundPick::SingleRound: {
            plan.batch_size = topo.num_ops;
            plan.n_thr_fixed = c.n_thr_single;

            // ── Three-mode HYBRID dispatch (env-gated) ─────────────────────
            // `ZENDNNL_GRP_MATMUL_N_TILE_HEAVY_THRESHOLD` selects between:
            //
            //   -1  DISABLED — skip the entire HYBRID block; fall through to
            //                  Phase B base+1.  Default; matches the legacy
            //                  behaviour when the env was unset.
            //    0  AUTO     — engage `apply_adaptive_tiers()` (planner-
            //                  driven 3-tier policy that auto-scales tier
            //                  thresholds to M_max and budget-compresses
            //                  per num_threads).  Falls back to Phase B on
            //                  eligibility failure.
            //   >0  MANUAL   — legacy single-threshold water-fill (heavy iff
            //                  `M[e] > threshold`).  Unchanged code path
            //                  below.
            //
            // All three modes share the same executor consumer
            // (`expert_thread_counts[]` + `variable_expert_teams = true`);
            // only the way the array is populated differs.  Same CK-only
            // gate (`use_custom`) and per-expert-cap precheck as Phase B.
            //
            // PHASE GATE (decode safety) — HYBRID is engaged ONLY on prompt-
            // class shapes (`max_M > kDecodeMaxM`).  Decode-class calls
            // (`max_M <= kDecodeMaxM`) bypass both AUTO and MANUAL and fall
            // through to Phase B's base+1 remainder distribution, regardless
            // of the env value.  Rationale:
            //   * Decode (small per-expert M) gains nothing from giving heavy
            //     experts 4-8 threads — the extra threads add OMP / N-slice
            //     overhead without compute headroom to fill.
            //   * Unified E2E processes set a single env for the whole run;
            //     this gate lets `HYBRID=0` ship for prompt without
            //     touching the decode plan.
            // Phase B (base+1 remainder distribution further down) is NOT
            // the HYBRID feature — it's the planner's general thread-
            // saturation step and stays enabled for decode unconditionally.
            const int hybrid_mode = get_grp_matmul_n_tile_heavy_threshold();
            const int per_expert_cap_hybrid
                    = std::min(topo.ccd_size, c.max_tiles);
            const bool is_prompt_class = (topo.max_M > kDecodeMaxM);
            bool hybrid_applied = false;

            // AUTO path — planner-driven adaptive tiers.  Prompt-only.
            if (use_custom && hybrid_mode == 0 && is_prompt_class
                    && per_expert_cap_hybrid >= 2) {
                hybrid_applied = apply_adaptive_tiers(
                        topo, c, ab_min_tile, plan, M, N);
            }

            // MANUAL path — legacy single-threshold water-fill.  Prompt-only.
            // `heavy_threshold` is local-scoped so the existing body below
            // references it unchanged.
            const int heavy_threshold = hybrid_mode;
            if (!hybrid_applied && use_custom && heavy_threshold > 0
                    && is_prompt_class && per_expert_cap_hybrid >= 2) {
                struct HE {
                    int M;
                    int e;
                    int cap;
                    bool heavy;
                };
                HE pairs[GroupNTilePlan::kMaxExperts];
                const int nops = topo.num_ops;
                int n_heavy = 0;
                int n_light_active = 0;
                for (int e = 0; e < nops; ++e) {
                    const int m = (e < static_cast<int>(M.size()) && M[e] > 0)
                            ? M[e]
                            : 0;
                    const int my_N
                            = (e < static_cast<int>(N.size())) ? N[e] : 0;
                    const int my_cap = std::min(per_expert_cap_hybrid,
                            my_N / std::max(1, ab_min_tile));
                    pairs[e].M = m;
                    pairs[e].e = e;
                    pairs[e].cap = std::max(1, my_cap);
                    pairs[e].heavy = (m > heavy_threshold);
                    if (m > 0) {
                        if (pairs[e].heavy)
                            ++n_heavy;
                        else
                            ++n_light_active;
                    }
                }
                // Need both heavy AND light to extract value from the split
                // (all-heavy / all-light reduces to symmetric Phase B).  Also
                // need ≥ 2 threads/heavy on average to beat the existing top-N
                // base+1 promotion — falls through otherwise.
                const int heavy_budget
                        = std::max(0, topo.num_threads - n_light_active);
                if (n_heavy > 0 && n_light_active > 0
                        && heavy_budget >= 2 * n_heavy) {
                    // Sort heavy-first (by M descending); light experts trail in
                    // M-desc order.  Inactive experts (M == 0) sort last.
                    std::sort(
                            pairs, pairs + nops, [](const HE &a, const HE &b) {
                        if (a.heavy != b.heavy) return a.heavy;
                        if (a.M != b.M) return a.M > b.M;
                        return a.e < b.e;
                    });
                    // Initial allocation: every heavy gets 1 thread; light/
                    // inactive get nothing yet (set below).
                    int alloc[GroupNTilePlan::kMaxExperts] = {0};
                    for (int i = 0; i < n_heavy; ++i)
                        alloc[i] = 1;
                    int remaining = heavy_budget - n_heavy;
                    // Water-fill: at each step, give the next thread to the
                    // heavy expert whose `M / (alloc + 1)` ratio is largest
                    // among those not yet capped.  Equivalent to a greedy
                    // longest-job-first scheduler over the marginal thread.
                    while (remaining > 0) {
                        int best_i = -1;
                        // Use 64-bit comparison to avoid overflow on M ~ 4096 ×
                        // capped allocations.
                        int64_t best_lhs = -1;
                        int64_t best_rhs = 1;
                        for (int i = 0; i < n_heavy; ++i) {
                            if (alloc[i] >= pairs[i].cap) continue;
                            const int64_t lhs
                                    = static_cast<int64_t>(pairs[i].M);
                            const int64_t rhs
                                    = static_cast<int64_t>(alloc[i] + 1);
                            // Compare lhs/rhs vs best_lhs/best_rhs without
                            // dividing (cross-multiply, branch-friendly).
                            if (best_i < 0 || lhs * best_rhs > best_lhs * rhs) {
                                best_i = i;
                                best_lhs = lhs;
                                best_rhs = rhs;
                            }
                        }
                        if (best_i < 0) break; // every heavy at its cap
                        alloc[best_i] += 1;
                        remaining -= 1;
                    }
                    // Populate `expert_thread_counts[]`.  Heavy slots from
                    // the water-fill, light slots get exactly 1 thread, inactive
                    // slots stay at zero (the prefix-sum scan skips them).
                    for (int i = 0; i < n_heavy; ++i) {
                        plan.expert_thread_counts[pairs[i].e]
                                = static_cast<int16_t>(alloc[i]);
                    }
                    for (int i = n_heavy; i < nops; ++i) {
                        const int slot = (pairs[i].M > 0) ? 1 : 0;
                        plan.expert_thread_counts[pairs[i].e]
                                = static_cast<int16_t>(slot);
                    }
                    plan.variable_expert_teams = true;
                    plan.n_thr_fixed = 0; // tell executor to use per-expert
                            // scan exclusively
                    hybrid_applied = true;
                    static const bool s_log = apilog_info_enabled();
                    if (s_log) {
                        apilog_info(
                                "[GRP_MATMUL.PLAN.HINT] hybrid_m_split enabled "
                                "n_heavy=",
                                n_heavy, " n_light_active=", n_light_active,
                                " heavy_threshold=", heavy_threshold,
                                " heavy_budget=", heavy_budget,
                                " per_expert_cap=", per_expert_cap_hybrid,
                                " heaviest_M=", pairs[0].M,
                                " heaviest_alloc=", alloc[0],
                                " num_threads=", topo.num_threads);
                    }
                }
            }
            if (hybrid_applied) break; // skip Phase B remainder fallback

            // ── Phase B (T4-simple): remainder-distribute heaviest-first ──
            // With `n_thr_single = min(ccd_size, max_tiles,
            // num_threads/num_ops)`, an integer-division remainder leaves
            // `num_threads - n_thr_single * num_ops` threads IDLE under the
            // executor's uniform-tpe mapping (`tid / thr_per_expert`).
            //
            // Concrete examples (CK path, ZENDNNL_GRP_MATMUL_N_ROUNDS=1):
            //   64t / num_ops=18 → base=3, 18 × 3 = 54 used, 10 IDLE.
            //   64t / num_ops=14 → base=4, 14 × 4 = 56 used,  8 IDLE.
            //   64t / num_ops=32 → base=2, 32 × 2 = 64 used,  0 IDLE.
            //   128t/ num_ops=18 → base=7, 18 × 7 = 126 used, 2 IDLE.
            //
            // At medium num_ops this leaves a fraction of the thread budget
            // idle.  Distribute the surplus to the M-heaviest experts (where
            // extra threads convert into finer N-tile splits) so all threads
            // contribute productive work.  When `remainder
            // == 0` or `base + 1` would breach the per-expert cap, skip the
            // distribution and fall through to the uniform `n_thr_fixed`
            // path (zero behaviour change at 128t / num_ops=32 and similar
            // perfect-division shapes).
            //
            // Gated to the CK path only (`use_custom == true`).  Two
            // separate cases would otherwise reach this code with
            // `use_custom == false`:
            //   1. Strict-stable AOCL plan — never reaches `apply_round_pick`
            //      because `plan_group_n_tile` returns early after its own
            //      uniform population.  Not a concern here.
            //   2. Legacy non-strict AOCL (`AOCL_STABLE_NTILE=0` opt-out) —
            //      DOES reach `apply_round_pick`.  Populating
            //      `expert_thread_counts[]` there would make
            //      `tile_thread_count` take its strict-stable branch with
            //      NON-uniform per-expert values, repurposing what was
            //      meant as a CK-only optimisation as a fake strict-stable
            //      plan.  The legacy AOCL caller opted out of cache
            //      stability; reintroducing a per-expert override there is
            //      outside the documented contract.  Gate prevents the leak.
            //
            // Safe for CK only — the CK pack cache is shape-keyed
            // (full-N pack per expert), so per-expert n_thr variation does
            // not break cache stability.  At runtime the executor detects
            // the populated array via `plan.variable_expert_teams` (set
            // below) and switches from `tid / tpe` mapping to a per-round
            // prefix-sum lookup.
            //
            // Per-expert eligibility filter.  `(base + 1) <= per_expert_cap`
            // checks against the GLOBAL `max_tiles = max_N / ab_min_tile`.
            // For uniform-N MoE workloads (typical) every expert has
            // `N[e] = max_N` and is therefore eligible.  For non-uniform-N
            // callers, an expert with `N[e] / ab_min_tile < base + 1`
            // cannot absorb the extra thread — `tile_thread_count`'s
            // dynamic-tile clamp `min(team_size, N[e] / min_n_tile)` would
            // cap it back down to its tile capacity and `execute_tile`'s
            // `local_tid >= n_thr` early-return would idle the surplus
            // thread anyway.  Filtering ineligible experts out of the
            // base+1 recipient set keeps the documented "distribute
            // surplus to experts that can productively use them" semantics
            // and avoids re-introducing the very thread-idleness Phase B
            // exists to eliminate.
            // ── Decode: static M-proportional thread allocation ──────────
            // On a skewed-M decode batch the uniform per-expert team
            // (`base = n_thr_single`) makes the heaviest expert's N-split
            // threads do ~M_heavy/M_light more work than the light experts'
            // threads, which then idle at the round barrier (see
            // `execute_rounds`).  Allocate threads to each ACTIVE expert in
            // proportion to its M (N is uniform per op in MoE, so
            // M-proportional == work-proportional), clamped to
            // [1, N[e]/ab_min_tile] (its N-tile capacity), summing to
            // <= num_threads.  The executor's `variable_expert_teams`
            // prefix-sum path consumes the non-uniform vector directly (no
            // executor change), and `tile_thread_count`'s CK clamp
            // `min(team_size, N[e]/min_n_tile)` equals the per-expert value
            // (`plan.min_n_tile == ab_min_tile` here), so no thread is
            // clamped away.  Allocation is a pure function of
            // (M, N, num_threads) -> deterministic / cache-key stable.
            // Decode-only (`max_M <= kDecodeMaxM`); the non-decode CK Single
            // case keeps the `+1` remainder distribution below.  By default,
            // engage only for uniform active N/K groups where M is a reliable
            // work estimate.  The env knob can still force ON/OFF.
            bool proportional_applied = false;
            const int proportional_mode
                    = get_grp_matmul_decode_proportional_mode();
            const bool proportional_allowed = proportional_mode > 0
                    || (proportional_mode == 0
                            && active_experts_have_uniform_nk(M, N, K));
            if (use_custom && topo.max_M <= kDecodeMaxM
                    && proportional_allowed) {
                const int nops = topo.num_ops;
                const int nthreads = topo.num_threads;
                long long sum_M = 0;
                int n_active = 0;
                for (int e = 0; e < nops; ++e) {
                    const int me = (e < static_cast<int>(M.size()) && M[e] > 0)
                            ? M[e]
                            : 0;
                    if (me > 0) {
                        sum_M += me;
                        ++n_active;
                    }
                }
                // Need >= 1 thread per active expert (else an expert maps to no
                // tid and its output is skipped) and real work to balance.
                if (n_active > 0 && n_active <= nthreads && sum_M > 0) {
                    int thr[GroupNTilePlan::kMaxExperts];
                    int cap[GroupNTilePlan::kMaxExperts];
                    double want[GroupNTilePlan::kMaxExperts];
                    for (int e = 0; e < nops; ++e) {
                        const int me
                                = (e < static_cast<int>(M.size()) && M[e] > 0)
                                ? M[e]
                                : 0;
                        if (me <= 0) {
                            thr[e] = 0;
                            cap[e] = 0;
                            want[e] = 0.0;
                            continue;
                        }
                        const int my_N
                                = (e < static_cast<int>(N.size())) ? N[e] : 0;
                        cap[e] = std::max(1, my_N / std::max(1, ab_min_tile));
                        want[e] = static_cast<double>(nthreads)
                                * static_cast<double>(me)
                                / static_cast<double>(sum_M);
                        thr[e] = 1; // floor: every active expert runs
                    }
                    // Largest-remainder fill: each remaining thread goes to the
                    // active, not-yet-capped expert furthest below its
                    // proportional target `want[e]`.  Strict `>` keeps the lowest
                    // expert index on ties, so the result is deterministic.
                    int used = n_active;
                    while (used < nthreads) {
                        int best = -1;
                        double best_def = 0.0;
                        for (int e = 0; e < nops; ++e) {
                            if (thr[e] <= 0 || thr[e] >= cap[e]) continue;
                            const double def
                                    = want[e] - static_cast<double>(thr[e]);
                            if (best < 0 || def > best_def) {
                                best = e;
                                best_def = def;
                            }
                        }
                        if (best < 0)
                            break; // every active expert at its N-tile cap
                        ++thr[best];
                        ++used;
                    }
                    for (int e = 0; e < nops; ++e) {
                        plan.expert_thread_counts[e]
                                = static_cast<int16_t>(thr[e]);
                    }
                    plan.variable_expert_teams = true;
                    proportional_applied = true;
                }
            }

            const int base = c.n_thr_single;
            const int total_used = base * topo.num_ops;
            const int remainder = topo.num_threads - total_used;
            const int per_expert_cap = std::min(topo.ccd_size, c.max_tiles);
            if (!proportional_applied && use_custom && remainder > 0
                    && remainder < topo.num_ops
                    && (base + 1) <= per_expert_cap) {
                struct ME {
                    int M;
                    int e;
                    bool eligible;
                };
                ME pairs[GroupNTilePlan::kMaxExperts];
                const int nops = topo.num_ops;
                const int n_for_extra = base + 1;
                for (int e = 0; e < nops; ++e) {
                    pairs[e].M = (e < static_cast<int>(M.size()) && M[e] > 0)
                            ? M[e]
                            : 0;
                    pairs[e].e = e;
                    const int my_N
                            = (e < static_cast<int>(N.size())) ? N[e] : 0;
                    const int my_cap = my_N / std::max(1, ab_min_tile);
                    pairs[e].eligible = (my_cap >= n_for_extra);
                }
                // Sort eligible-first, then by M descending within each
                // group.  Break ties on the original expert index so the
                // ordering stays deterministic without depending on
                // `std::stable_sort` (which can heap-allocate for buffered
                // merge — kept off the hot per-call planner path; the rest
                // of the N-tile sort utilities in
                // `group_matmul_parallel_common.hpp::sort_indices_by_m` are
                // similarly heap-free `std::sort`).  After the sort, slots
                // [0, eligible_count) are the M-heaviest eligible experts;
                // slots [eligible_count, nops) are the ineligible ones,
                // M-descending among themselves.
                std::sort(pairs, pairs + nops, [](const ME &a, const ME &b) {
                    if (a.eligible != b.eligible) return a.eligible;
                    if (a.M != b.M) return a.M > b.M;
                    return a.e < b.e;
                });
                int eligible_count = 0;
                for (int i = 0; i < nops; ++i) {
                    if (!pairs[i].eligible) break;
                    ++eligible_count;
                }
                if (eligible_count > 0) {
                    // Cap base+1 recipients at min(remainder, eligible_count).
                    // If fewer than `remainder` experts are eligible, the extra
                    // remainder threads idle — same outcome as pre-Phase-B but
                    // never worse than the baseline.
                    const int extras = std::min(remainder, eligible_count);
                    for (int i = 0; i < nops; ++i) {
                        const int e = pairs[i].e;
                        const int n = (i < extras) ? (base + 1) : base;
                        plan.expert_thread_counts[e] = static_cast<int16_t>(n);
                    }
                    plan.variable_expert_teams = true;
                }
                // else: no eligible recipients — leave the array zero and
                // `variable_expert_teams` false so the executor takes the
                // uniform O(1) `tid / tpe` mapping with `n_thr_fixed = base`
                // for every expert (identical to pre-Phase-B behaviour).
            }
            break;
        }
        case RoundPick::MultiRound:
            plan.batch_size = c.batch_multi;
            plan.n_thr_fixed = c.n_thr_multi;
            break;
        case RoundPick::BalancedRounds:
            plan.batch_size = c.balanced_batch;
            plan.n_thr_fixed = 0; // proportional in execute_rounds
            plan.max_n_thr = c.max_tiles; // cap by N-tile count
            break;
    }
}

// Strategy decision + parameter computation for ALGO 3.
//
// Two-path planner — pick the path up front based on whether the
// custom BF16 microkernel will run:
//
//   ┌────────────────────────────────────────────────────────────┐
//   │ AOCL DLP / oneDNN_blocked / native_brgemm   (!use_custom)  │
//   ├────────────────────────────────────────────────────────────┤
//   │ STRICT-STABLE plan.  Tile partition is fixed by             │
//   │ `num_threads` alone; every expert team has exactly         │
//   │ `stable = num_threads / kAoclTargetConcurrentSlots`        │
//   │ threads.  Cache key (col_start, n_tile) is invariant       │
//   │ across calls → AOCL reorder cache reaches a steady hit-    │
//   │ rate post-warmup.  Cost model (Single/Multi/Balanced) NOT  │
//   │ consulted on this path.                                    │
//   ├────────────────────────────────────────────────────────────┤
//   │ Custom BF16 microkernel                  (use_custom=true) │
//   ├────────────────────────────────────────────────────────────┤
//   │ DYNAMIC plan via cost model (try_decode_d / ProportionalRounds /   │
//   │ FixedTeamRounds with Single/Multi/Balanced picks).             │
//   │ Pack cache is shape-keyed (full-N pack per expert), so     │
//   │ tile-level cache stability is not required.                │
//   └────────────────────────────────────────────────────────────┘
//
// Both paths share the up-front fail-fast checks (viability, R3
// capacity, optional auto-select mirror) and the narrow-N escape:
// in either path, shapes that cannot run an N-tile plan OR that
// auto-select would have routed to ALGO 1 (when the user hasn't
// explicitly forced ntile via the strategy knob) fall through to
// Sequential.
//
// Sequential is reached for three reasons:
//
//   1. STRUCTURAL — `!ntile_viable` (N too small to split usefully)
//      OR R3 (num_ops exceeds the plan's fixed-size per-expert
//      arrays).  Memory safety / kernel correctness; non-negotiable
//      regardless of the strategy knob.
//
//   2. AUTO-MIRROR — `auto_select_algo` (the env=0 selector in
//      `group_matmul_dispatch.cpp`) would have picked ALGO 1 for
//      this shape rather than ALGO 3.  We mirror that decision so
//      forced `ZENDNNL_GRP_MATMUL_ALGO=3` runs the same strategy
//      auto-pick would have.  ONLY consulted under
//      `ZENDNNL_GRP_MATMUL_N_TILE_STRATEGY=0 (auto)`; values 1 and 2
//      are explicit user intent to run ntile and skip this gate
//      (useful for benchmarking ntile vs ALGO 1 on shapes auto-
//      select would otherwise route away).  Replaces the legacy R1
//      (`num_ops ≤ 3`) and R2 (large-weight) ad-hoc perf gates with
//      a faithful replay of auto-select's three-rule tree (Rules 1,
//      2, 3 — see `auto_select_would_pick_algo1` for the mirror).
//
//   3. F3 NARROW-N ESCAPE — only on the AOCL strict-stable path,
//      when `stable > max_N / nr_align` would force aligned_n_split
//      to fall back to its unaligned even-split, breaking the
//      kernel's nr-alignment contract.
//
// A call that must stay on the custom kernel
// (`ck_required_at_plan_time`: an ALGO-3 MoE call, or weights only the
// kernel can read) skips the viability and auto-mirror gates, since
// Sequential runs every expert on AOCL from the caller's weight buffer.
//
// Helper map (in execution order):
//   0. n_tile_strategy read            — `ZENDNNL_GRP_MATMUL_N_TILE_STRATEGY`
//                                        snapshot.  Drives the
//                                        auto-mirror gate (skipped
//                                        under values 1/2), the
//                                        force-StaticExpertTeams attempt
//                                        (value 1 only), and the
//                                        StaticExpertTeams heuristic attempt
//                                        on the CK path (value 0
//                                        only).
//   1. ntile_viable                    — Sequential if false (1).
//   2. R3 capacity guard               — Sequential if true (1).
//   3. auto_select_would_pick_algo1    — Sequential if true AND
//                                        n_tile_strategy == 0 (2).
//                                        Skipped under values 1/2:
//                                        explicit user intent runs
//                                        ntile even on few-expert /
//                                        prompt-class shapes.
//   4. force_decode_d_plan             — value 1 ONLY.  Attempted
//                                        BEFORE the AOCL strict-
//                                        stable branch and the CK
//                                        cost-model branch so the
//                                        force semantics actually
//                                        win on both `use_custom`
//                                        and `!use_custom` paths.
//                                        Falls through to the
//                                        regular planner only when
//                                        structurally infeasible
//                                        (`num_threads < num_ops`).
//   5. strict-stable AOCL plan         — non-custom path; has its own
//                                        F3 narrow-N escape (3).
//   6. try_decode_d_plan               — value 0 ONLY (heuristic).
//                                        Custom path, decode-class.
//                                        Skipped under values 1/2
//                                        (1 already tried force
//                                        above; 2 skips StaticExpertTeams
//                                        outright).
//   7. build_few_experts_plan          — custom path, (A) num_ops ≤ num_ccds.
//   8. build_round_candidates
//      + pick_round_strategy
//      + apply_round_pick              — custom path, (B) many-experts.
inline GroupNTilePlan plan_group_n_tile(const GroupNTileTopology &topo,
        matmul_algo_t algo, int nr_align, bool fused_epilogue,
        bool use_custom_at_plan_time, bool ck_int8_at_plan_time,
        bool ck_required_at_plan_time, const std::vector<int> &M,
        const std::vector<int> &N, const std::vector<int> &K) {

    GroupNTilePlan plan {};
    plan.algo = algo;
    plan.num_threads = topo.num_threads;
    plan.nr_align = nr_align;
    plan.fused_epilogue = fused_epilogue;

    // `kDecodeTileAbOn` is the production constant in
    // `group_matmul_parallel_common.hpp` — folded at compile time so the
    // decode-class min-tile bump (kDecodeNTile vs kMinNTile, below) has
    // zero runtime cost.
    constexpr bool decode_tile_ab_on = kDecodeTileAbOn;

    // Sequential fallback gates.  Precedence (tightest first):
    //
    //   * R3 — STRUCTURAL.  Capacity guard: GroupNTilePlan carries
    //     fixed-size stack arrays sized to `kMaxExperts =
    //     kNTilePlanMaxExperts = 256` (currently `expert_order` and
    //     `expert_thread_counts`).  When `num_ops > kMaxExperts`
    //     the strict-stable populator would only write the first 256
    //     entries, leaving executors that index `[0, num_ops)`
    //     reading either zeros (silently disabling the stable path
    //     for late experts) or — if the read site forgets to bounds-
    //     check — accessing memory past the array.  Both are fragile,
    //     so route the call to Sequential.  Sequential walks experts
    //     via `for (e=0; e<num_ops; ++e)` with no fixed-size lookup
    //     arrays, so it is safe at any num_ops.
    //     FIRES REGARDLESS OF `n_tile_strategy`.  `n_tile_execute` hands a
    //     call that must stay on the custom kernel to the planner in
    //     slices of at most `kMaxExperts` experts, so R3 serves every
    //     other call past the capacity.
    //
    //   * AUTO-MIRROR — PERF (auto mode only).  The auto-selector
    //     (`auto_select_algo` in `group_matmul_dispatch.cpp`) would
    //     have picked ALGO 1 for this shape if env were 0.  We mirror
    //     that decision so forced `ZENDNNL_GRP_MATMUL_ALGO=3` runs
    //     the same strategy auto-pick would have, with the execution_path
    //     label (`flat_n_tile_sequential` vs `sequential_execute`)
    //     distinguishing the two paths for telemetry.  Replaces the
    //     legacy R1 (`num_ops ≤ 3`) and R2 (large-weight regime)
    //     ad-hoc gates.  See `auto_select_would_pick_algo1` above for
    //     the three-rule mirror.
    //     FIRES ONLY WHEN `n_tile_strategy == 0` (auto).  Under
    //     explicit env=1/2 the user has opted out of the auto perf
    //     preference and we run N-tile.
    //
    //   * VIABILITY — PERF (auto mode only).  `ntile_viable` says the
    //     shape is too thin for an efficient per-thread N-split (see
    //     the heuristic doc-block on `ntile_viable` above).  Same
    //     auto-only gating as auto-mirror: under explicit env=1/2
    //     the user accepts whatever cost a thin N gives them — we run
    //     N-tile.  Historically this gate ALSO fired under force_ntile
    //     and could demote a many-expert prompt call (num_ops near
    //     num_threads, narrow N, large max_M) onto Sequential against
    //     the documented env contract.  Now gated behind `!force_ntile`
    //     and a PLAN.HINT line announces when the env overrode the
    //     viability hint.
    //
    // Other STRUCTURAL gates that may demote to Sequential further
    // down this function (independent of the early-return below):
    //
    //   * F3 narrow-N escape — kernel correctness (`aligned_n_split`
    //     alignment contract).  Only reachable on the strict-stable
    //     AOCL path (`!use_custom_at_plan_time && stable env=1`); not
    //     bypassable by `n_tile_strategy`.
    //
    //   * tight_split_halves CK refusal — memory safety (silu/gelu +
    //     tight caller without an OOP swiglu helper).  Handled
    //     post-plan in `n_tile_execute`; not bypassable.
    const int n_tile_strategy = get_grp_n_tile_strategy();
    const bool force_ntile = (n_tile_strategy != 0);

    const bool viable = ntile_viable(topo);
    const bool r3 = (topo.num_ops > GroupNTilePlan::kMaxExperts);
    // Auto-mirror and viability are PERF heuristics, gated behind
    // `!force_ntile`.  Values 1 and 2 are explicit user intent to run
    // N-tile and we honour that — Sequential under force_ntile is
    // reserved for genuinely structural reasons (R3, F3 narrow-N,
    // tight split-halves CK refusal).  A call that must stay on the
    // custom kernel skips both.
    const bool auto_mirror = !force_ntile && !ck_required_at_plan_time
            && auto_select_would_pick_algo1(topo);
    const bool unviable_in_auto
            = !force_ntile && !viable && !ck_required_at_plan_time;
    if (r3 || auto_mirror || unviable_in_auto) {
        plan.strategy = GroupNTileStrategy::Sequential;
        static const bool s_fb_log = apilog_info_enabled();
        if (s_fb_log) {
            const char *reason = r3 ? "R3_num_ops_exceeds_plan_capacity"
                    : auto_mirror
                    ? "auto_mirror_picks_algo1"
                    : "ntile_unviable(N_too_small_for_team_split)";
            // Sub-reason for auto_mirror: which rule of the auto-selector
            // fired.  Helps readers tell the few-experts path (Rule 2) from
            // the prompt-class path (Rule 3) at a glance in the L3 log.
            const char *auto_sub = auto_mirror
                    ? (topo.num_ops <= kFewExpertsAlgo1 ? "rule2_few_experts"
                                                        : "rule3_prompt_M")
                    : "";
            apilog_info(
                    "[GRP_MATMUL.PLAN.FALLBACK] strategy=Sequential "
                    "reason=",
                    reason, (auto_mirror ? " auto_sub=" : ""),
                    (auto_mirror ? auto_sub : ""), " num_ops=", topo.num_ops,
                    " plan_capacity=", GroupNTilePlan::kMaxExperts,
                    " max_M=", topo.max_M, " max_N=", topo.max_N,
                    " max_K=", topo.max_K,
                    " wei_per_expert_MB=", (topo.wei_per_expert >> 20),
                    " num_threads=", topo.num_threads,
                    " num_ccds=", topo.num_ccds,
                    " n_tile_strategy=", n_tile_strategy);
        }
        return plan;
    }

    // Env-honoured-over-heuristic announcement.  Fires when the user
    // explicitly set `ZENDNNL_GRP_MATMUL_N_TILE_STRATEGY={1,2}` and the
    // viability heuristic would otherwise have demoted to Sequential.
    // Surfaces "the env contract was honoured" in the L3 trail so
    // production operators can confirm in one grep that the strategy
    // env is in effect on the shape they're tuning.
    if (force_ntile && !viable) {
        static const bool s_hint_log = apilog_info_enabled();
        if (s_hint_log) {
            apilog_info(
                    "[GRP_MATMUL.PLAN.HINT] "
                    "n_tile_strategy=",
                    n_tile_strategy,
                    " honoured over ntile_viable=false (env wins over "
                    "perf heuristic).  num_ops=",
                    topo.num_ops, " max_M=", topo.max_M, " max_N=", topo.max_N,
                    " max_K=", topo.max_K, " num_threads=", topo.num_threads);
        }
    }

    // For paths (A), (B), and the strict-stable AOCL path: when max_M is
    // small (decode-class shape), use the smaller decode-n-tile as
    // min-tile so max_n_thr is high enough to saturate all threads.
    // See `kDecodeTileAbOn` in group_matmul_parallel_common.hpp for the
    // rationale.  `effective_decode_n_tile()` honors the optional
    // `ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL_N_TILE` override.
    //
    // Hoisted to a local so the value (and its underlying cached env
    // probe) is computed once for this `plan_group_n_tile` call and
    // reused at all downstream sites (currently `ab_min_tile` plus the
    // force-decode_d HINT log).  Cheap — `effective_decode_n_tile()`
    // already short-circuits on a cached snapshot — but the local
    // makes the "single read per plan" intent explicit.
    const int decode_n_tile_snapshot
            = effective_decode_n_tile_for_variant(topo.is_int8);
    // `phase_cap` is the legacy fixed tile (decode vs prompt).  The
    // adaptive sizer treats it as an UPPER bound and shrinks it when the
    // per-expert thread team needs more tiles than `max_N / phase_cap`
    // provides (see `se_adaptive_min_n_tile`).  With OVERSUB=0 the adaptive
    // path is a no-op and `ab_min_tile == phase_cap` (legacy behaviour).
    const int phase_cap = (topo.max_M <= kDecodeMaxM && decode_tile_ab_on)
            ? decode_n_tile_snapshot
            : min_n_tile_for_variant(topo.is_int8);
    // `nr_aligned_min_n_tile` keeps the adaptive tile at or above the
    // column alignment `aligned_n_split` will cut on — see its doc-block
    // for why a narrower tile would breach the CK pack contract.
    // A balanced single-expert decode cuts N in whole pack blocks over every
    // thread; an exact-divisor tile would idle threads that do not divide N.
    // Taken only when it gives the busiest thread fewer blocks: at equal
    // blocks the legacy tile wakes fewer threads (a small N at T = 15).
    // Each thread keeps at least `..._N_TILE_FLOOR` columns, in whole blocks.
    const int legacy_min_tile = nr_aligned_min_n_tile(
            se_adaptive_min_n_tile(topo, phase_cap), nr_align);
    int balanced_min_tile = nr_align;
    if (topo.se_balanced_decode && use_custom_at_plan_time && nr_align > 0
            && topo.max_N > 0 && topo.max_N % nr_align == 0) {
        const int nblk = topo.max_N / nr_align;
        // In 64 bits: the floor knob takes any positive multiple of 32.  A
        // floor past N keeps one thread, which never beats the legacy tile.
        const int floor_blk = static_cast<int>(std::clamp<int64_t>(
                (static_cast<int64_t>(get_grp_n_tile_floor()) + nr_align - 1)
                        / nr_align,
                1, nblk));
        const int legacy_thr = std::clamp(
                topo.max_N / std::max(legacy_min_tile, 1), 1, topo.num_threads);
        const int legacy_busiest = (nblk + legacy_thr - 1) / legacy_thr;
        const int bal_thr = std::clamp(nblk / floor_blk, 1, topo.num_threads);
        plan.se_balanced = (nblk + bal_thr - 1) / bal_thr < legacy_busiest;
        balanced_min_tile = floor_blk * nr_align;
    }
    const int ab_min_tile
            = plan.se_balanced ? balanced_min_tile : legacy_min_tile;

    // ── Force-StaticExpertTeams path (knob value 1) ──────────────────────────────
    // When the user explicitly forces StaticExpertTeams, attempt it BEFORE any
    // other strategy could run — including the AOCL strict-stable plan
    // below, which would otherwise pick FixedTeamRounds on the non-custom
    // path and silently override the user's request.  The user
    // accepted the consequence of cache-key thrash by setting env=1
    // on a non-CK workload.  Structural floor: `num_threads >= num_ops`;
    // if false we fall through to the regular planner branches below
    // (closest-equivalent Rounds strategy).
    if (n_tile_strategy == 1) {
        if (force_decode_d_plan(topo, plan)) {
            static const bool s_log_force = apilog_info_enabled();
            if (s_log_force) {
                apilog_info(
                        "[GRP_MATMUL.PLAN.HINT] "
                        "n_tile_strategy=decode_d FORCED — bypassed perf-"
                        "eligibility heuristic and AOCL strict-stable.  "
                        "num_ops=",
                        topo.num_ops, " num_threads=", topo.num_threads,
                        " thr_per_expert=", plan.decode_thr_per_expert,
                        " max_M=", topo.max_M, " max_N=", topo.max_N,
                        " decode_n_tile=", decode_n_tile_snapshot);
            }
            return plan;
        }
        // Structural infeasibility: num_threads < num_ops.  Fall through
        // to the regular planner branches below (AOCL strict-stable
        // FixedTeamRounds when !use_custom, or the CK cost-model path).
        static const bool s_log_fb = apilog_info_enabled();
        if (s_log_fb) {
            apilog_info(
                    "[GRP_MATMUL.PLAN.HINT] "
                    "n_tile_strategy=decode_d requested but num_threads < "
                    "num_ops "
                    "(structurally infeasible — StaticExpertTeams would "
                    "over-subscribe "
                    "the "
                    "OMP team).  Falling through to Rounds.  "
                    "num_ops=",
                    topo.num_ops, " num_threads=", topo.num_threads);
        }
    }

    // ── CcdExpertWaves path (knob value 3 = forced, value 0 = AUTO) ─────
    // The CCD-cohesive CcdExpertWaves executor for the decode-class regime
    // StaticExpertTeams does not serve (num_ops > num_ccds).  Placed here — before
    // the AOCL strict-stable / cost-model branches — so it intercepts
    // regardless of `use_custom`, mirroring the force-StaticExpertTeams block above.
    // `force_decode_dynamic_plan` has no num_threads floor (the executor
    // maps experts onto CCDs, not thread id onto expert), so the only
    // structural fall-through is the degenerate `max_N <= 0` case.
    //
    // AUTO adoption: the same gate (`decode_class && decdyn_pick &&
    // dyn_single_pool_safe`, where `decdyn_pick` is MULTI-expert only) also
    // fires under n_tile_strategy==0, so AUTO routes decode-class
    // many-active-expert shapes to CcdExpertWaves automatically.  Few-expert
    // decode never clears the gate and keeps its existing AUTO path;
    // n_tile_strategy==2 (explicit Rounds) and ==1 (forced StaticExpertTeams, handled
    // above) intentionally skip this block.
    if (n_tile_strategy == 3 || n_tile_strategy == 0) {
        // Single-pool safety gate.  A use_custom DQ-INT8 FUSED call used to
        // be excluded here in case its tile took the AOCL per-tile fallback,
        // which emits raw (gate, up) columns the !use_custom-gated post-pass
        // would not fix up.  n_tile_execute's pre-OMP guard makes that
        // unreachable — it evaluates the same predicate off the same frozen
        // inputs and flips the whole call to non-custom first, so this flag
        // is only true for a call the guard cleared (`execute_tile` asserts it).
        // The knob restores the old exclusion.
        //
        // BEHAVIOUR CHANGE for existing callers: because the knob defaults
        // to 1, a use_custom DQ-INT8 fused call that previously could only
        // reach Rounds is now eligible for CcdExpertWaves.  It is eligibility
        // only — the call must still clear `decode_class` (max_M <=
        // kDecodeMaxM) and the per-op EPC / weight-vs-L3 route test below,
        // so the set that actually moves is decode-regime fused INT8 with
        // enough active experts per CCD.  Set the knob to 0 to pin such a
        // call back on Rounds.  The two routes are required to agree
        // bit-for-bit; `DecodeDynamicVsRoundsRouteParity` in
        // `test_fused_moe.cpp` forces each strategy over one config and
        // compares, so a divergence shows up as a test failure rather than
        // as a silent numerical change for whoever owned the old route.
        const bool dyn_single_pool_safe = !ck_int8_at_plan_time
                || !plan.fused_epilogue || get_grp_decdyn_ck_int8_fused();

        // CcdExpertWaves is a DECODE-class executor (its CCD-cohesive, whole-
        // expert-per-CCD mapping is tuned for the small-max_M regime).  A
        // prompt-class shape (large max_M) that happens to satisfy the
        // EPC / weight thresholds must stay on the Rounds planner, so gate
        // on max_M up front.  (The AUTO reroute in `auto_select_algo` is
        // already decode-only; this also covers a pinned `ALGO=3` prompt.)
        const bool decode_class = topo.max_M <= kDecodeMaxM;

        // Per-op route selection (see get_grp_decdyn_* in
        // group_matmul_n_tile.hpp for the structural rationale).  Driven
        // only by the active expert count, the machine CCD count, and this
        // op's per-expert weight vs a CCD's L3 — no expert-count band, no
        // layer identity.  CcdExpertWaves engages when EITHER holds:
        //   (1) enough experts per CCD: active_ops >= EPC_MULT*num_ccds, so
        //       the cohesive whole-expert-per-CCD assignment divides evenly
        //       enough to stay balanced.
        //   (2) per-expert weight >> CCD L3: wei_per_expert >= WEI_L3_MULT*
        //       kL3PerCcdBytes, where Rounds' L3-batching would serialise.
        // Otherwise fall through to Rounds.
        const int epc_mult = get_grp_decdyn_epc_mult();
        const int wei_l3_mult = get_grp_decdyn_wei_l3_mult();
        // Count of experts that actually fire this call.  `topo.num_ops` is
        // `M.size()` (the full pool incl. M==0 placeholders), but
        // `execute_decode_dynamic` only schedules the M[e]>0 experts onto
        // CCDs — so the per-CCD balance gate must reason about the ACTIVE
        // count, not the padded total, or it would over-engage CcdExpertWaves
        // on a call with many inactive experts.
        const int active_ops = static_cast<int>(
                std::count_if(M.begin(), M.end(), [](int m) { return m > 0; }));
        // Overflow-safe gate arithmetic: the env knobs (epc_mult,
        // wei_l3_mult) accept any value the parser allows, so the threshold
        // products could wrap a 32-bit int / size_t for pathological inputs.
        //   * enough_experts: widen to int64_t (epc_mult * num_ccds, both
        //     ≤ INT_MAX, fits in int64 with no overflow).
        //   * huge_weight: compare via division instead of multiplication —
        //     for positive integers `W >= m*C  <=>  W / C >= m`, and
        //     division cannot overflow (C = kL3PerCcdBytes is a nonzero
        //     constant).
        const bool enough_experts = static_cast<int64_t>(active_ops)
                >= static_cast<int64_t>(epc_mult) * topo.num_ccds;
        const bool huge_weight = wei_l3_mult > 0
                && (topo.wei_per_expert / kL3PerCcdBytes)
                        >= static_cast<size_t>(wei_l3_mult);
        const bool multi_expert
                = grp_matmul_decode_dynamic_multi_expert(active_ops);
        const bool decdyn_pick
                = multi_expert && (enough_experts || huge_weight);

        if (dyn_single_pool_safe && decode_class && decdyn_pick
                && force_decode_dynamic_plan(topo, plan)) {
            static const bool s_log_force_dyn = apilog_info_enabled();
            if (s_log_force_dyn) {
                apilog_info(
                        "[GRP_MATMUL.PLAN.HINT] "
                        "n_tile_strategy=decode_dynamic ",
                        (n_tile_strategy == 3 ? "FORCED" : "AUTO"),
                        " — CCD-cohesive single-pool N-tile (barrier-free "
                        "except the "
                        "non-custom wide-fused activation pass).  reason=",
                        (enough_experts ? "enough_experts_per_ccd"
                                        : "weight_gg_l3"),
                        " num_ops=", topo.num_ops, " active_ops=", active_ops,
                        " num_ccds=", topo.num_ccds, " epc_x10=",
                        (active_ops * 10 / std::max(1, topo.num_ccds)),
                        " wei_per_expert_mb=", (topo.wei_per_expert >> 20),
                        " l3_per_ccd_mb=", (kL3PerCcdBytes >> 20),
                        " max_M=", topo.max_M, " max_N=", topo.max_N,
                        " use_custom=", use_custom_at_plan_time,
                        " fused=", plan.fused_epilogue);
            }
            return plan;
        }
        // Fall through to the default planner (Rounds / AOCL strict-stable /
        // AUTO branches below).  Only log the non-engagement when the user
        // EXPLICITLY selected the strategy (they asked for CcdExpertWaves and
        // want to know why it didn't fire).  When 3 is merely the inherited
        // default — as it is now — a non-engaging shape is the normal common
        // case (every single-expert / few-expert / prompt shape), so staying
        // silent here avoids per-call log spam.
        static const bool s_log_dyn_fb = apilog_info_enabled();
        if (s_log_dyn_fb && n_tile_strategy == 3
                && grp_n_tile_strategy_is_set()) {
            const char *reason = !dyn_single_pool_safe
                    ? "int8_ck_fused(DECDYN_CK_INT8_FUSED=0)"
                    : !decode_class ? "prompt_class(max_M>decode)"
                    : !multi_expert
                    ? "single_dense_expert(owns_adaptive_n_tile_path)"
                    : "below_epc_and_weight_thresholds";
            apilog_info(
                    "[GRP_MATMUL.PLAN.HINT] "
                    "n_tile_strategy=decode_dynamic NOT engaged — reason=",
                    reason, " num_ops=", topo.num_ops,
                    " active_ops=", active_ops, " num_ccds=", topo.num_ccds,
                    " epc_x10=", (active_ops * 10 / std::max(1, topo.num_ccds)),
                    " epc_mult=", epc_mult,
                    " wei_per_expert_mb=", (topo.wei_per_expert >> 20),
                    " wei_l3_mult=", wei_l3_mult, " max_N=", topo.max_N);
        }
    }

    // ── AOCL strict-stable plan (path 1 of 2; see header above) ────────
    // Forces `team_size == stable` for every expert in every round,
    // making the AOCL reorder cache key invariant across calls.
    //
    // Narrow-N escape: when `stable > max_N / nr_align` we cannot have
    // `stable` aligned partitions of N (aligned_n_split would fall
    // back to its unaligned even-split, breaking the kernel's
    // nr-alignment contract).  Route to Sequential instead.
    //
    // StaticExpertTeams is skipped on this path: its `thr_per_expert =
    // num_threads / num_ops` is num_ops-dependent, which would
    // re-introduce shape sensitivity into the cache key.  The
    // single-round FixedTeamRounds shape (when num_ops ≤ batch_max) gives
    // the same parallelism plus a single end-of-region barrier.
    if (!use_custom_at_plan_time && get_grp_matmul_aocl_stable_ntile()) {
        const int stable = aocl_stable_n_thr(topo.num_threads, topo.max_N);
        const int max_align_slots
                = std::max(1, topo.max_N / std::max(1, nr_align));
        if (stable > max_align_slots) {
            // Narrow-N escape: route to Sequential.
            plan.strategy = GroupNTileStrategy::Sequential;
            static const bool s_log_narrow = apilog_info_enabled();
            if (s_log_narrow) {
                apilog_info(
                        "[GRP_MATMUL.PLAN.FALLBACK] strategy=Sequential "
                        "reason=F3_narrow_N_escape "
                        "stable=",
                        stable, " max_align_slots=", max_align_slots,
                        " nr_align=", nr_align, " max_N=", topo.max_N,
                        " num_threads=", topo.num_threads);
            }
            return plan;
        }

        const int batch_max = std::max(1, topo.num_threads / stable);
        plan.strategy = GroupNTileStrategy::FixedTeamRounds;
        plan.min_n_tile = ab_min_tile;
        plan.batch_size = std::min(topo.num_ops, batch_max);
        plan.n_thr_fixed = stable;
        plan.max_n_thr = stable; // metadata for APILOG; executor consults
                // n_thr_fixed when > 0

        // Self-gating on ZENDNNL_GRP_MATMUL_N_ORDER (mode 0 = off, no-op).
        fill_sorted_expert_order(plan, M, topo.num_ops);

        // Populate expert_thread_counts so tile_thread_count's
        // safety clamps (defence-in-depth — see comment above the
        // function in this file) return `stable` directly.  Under the
        // strict-stable plan these clamps are no-ops because the planner
        // guarantees team_size == stable; if a future regression breaks
        // that, the clamps degrade gracefully to dynamic-tile behaviour.
        for (int e = 0; e < topo.num_ops && e < GroupNTilePlan::kMaxExperts;
                ++e) {
            if (M[e] > 0) {
                plan.expert_thread_counts[e] = static_cast<int16_t>(stable);
            }
        }
        return plan;
    }

    // ── Custom-kernel path (path 2 of 2): cost-model strategy ──────────
    // Reached when `use_custom_at_plan_time` (the BF16 microkernel
    // engaged at n_tile_execute entry) OR when the AOCL stable env knob
    // is OFF (legacy mode).  Pack cache is shape-keyed, so the cost
    // model is free to optimise wall time without cache-key
    // constraints.

    // Heuristic StaticExpertTeams attempt (knob value 0).  Bypassed under values
    // 1 (force-StaticExpertTeams already attempted upfront above) and 2 (skip
    // StaticExpertTeams entirely — go straight to Rounds).
    if (n_tile_strategy == 0) {
        if (try_decode_d_plan(topo, plan)) return plan;
    }

    if (topo.num_ops <= topo.num_ccds) {
        // (A) Few experts: L3-aware adaptive batching, proportional
        // thr_per_expert per round (via n_thr_fixed = 0 in the executor).
        build_few_experts_plan(topo, ab_min_tile, plan);
    } else {
        // (B) Many experts: barrier-synchronised rounds.  Build the three
        // candidate shapes, pick by cost model (or force via env), and
        // commit the chosen candidate's parameters to the plan.
        const RoundCandidates c = build_round_candidates(topo, ab_min_tile);
        const RoundPick pick = pick_round_strategy(topo, c);
        apply_round_pick(topo, c, pick, ab_min_tile, plan, M, N, K,
                use_custom_at_plan_time);
    }

    // Self-gating on ZENDNNL_GRP_MATMUL_N_ORDER (mode 0 = off, no-op).
    fill_sorted_expert_order(plan, M, topo.num_ops);

    // `expert_thread_counts` population on this branch is conditional:
    //   * Custom-kernel + Single round with `num_threads % num_ops != 0`
    //     and `base + 1 <= min(ccd_size, max_tiles)`: `apply_round_pick`
    //     populates it with a remainder-distribution (M-heaviest
    //     experts get `base + 1` threads, the rest get `base`) so the
    //     executor saturates the full thread team instead of leaving
    //     `num_threads % num_ops` slots idle.  Phase B / T4-simple from
    //     the 64-core optimisation work.  tile_thread_count's
    //     `!use_custom` gate prevents the per-expert array from being
    //     read on the CK path — instead the executor's prefix-sum
    //     lookup feeds the per-expert team_size into tile_thread_count
    //     directly, and the dynamic-tile clamp inside that function
    //     returns the same value.
    //   * Custom-kernel + non-Single (Multi / Balanced / ProportionalRounds /
    //     StaticExpertTeams): no population — uniform `n_thr_fixed` is already
    //     correct for those patterns.
    //   * Legacy non-strict AOCL (env=0): no population — caller opted
    //     out of cache stability.
    // The strict-stable AOCL branch (above) populates the field
    // unconditionally with uniform `stable` (the only configuration
    // that requires byte-identical cache keys across calls).

    return plan;
}

// =====================================================================
// Section C — Strategy executors
// =====================================================================
//
// Each executor consumes the planner's `GroupNTilePlan` and a
// `GroupNTileContext` and runs the actual GEMM calls.  All OMP and
// barriers live here.

// With fewer rows than threads and less than this many bytes of tight-dst
// rows, waking the team costs more than the copy, so it runs serialized.
// A tuning cutoff, not a correctness bound.
constexpr size_t kTightCopySerialBytes = 64u * 1024u;

// (F) Sequential — N too small for tiling.  Runs one expert at a time
// with the full thread team per kernel.  Two flows:
//
//   (1) Wide caller (ldc[e] >= N[e]) OR no fused activation: matmul
//       directly into caller's dst; if `plan.fused_epilogue`, run an
//       in-place activation pass on the wide buffer afterward.
//
//   (2) Tight caller + fused swiglu (ldc[e] < N[e] AND fused_epilogue):
//       caller's dst is `[M, I]` (e.g. fused-MoE internal-alloc tight
//       arena).  The matmul produces `2I` cols (gate+up) which can't
//       fit in caller's tight dst — AOCL would refuse with
//       `ldc < N`.  Allocate a thread-local wide scratch of size
//       `M[e] * N[e] * dst_elem`, matmul into scratch at stride
//       `N[e]`, then OOP swiglu compacts to caller's tight dst at
//       its halved stride.  Same shape as the execute_tile() tight branch
//       but executed serially per expert (no col split).
//
// The tight branch is rare in practice — it only fires when a tight-
// arena fused-MoE call has shapes that fail n_tile_execute's viability
// check (small N, large weight + few experts, num_ops <= 3).
inline void execute_sequential(
        const GroupNTilePlan &plan, GroupNTileContext &ctx) {
    const int num_ops = static_cast<int>(ctx.M.size());
    // Row counts for the experts whose activation is deferred to the single
    // flattened pass after the loop; zero for every expert that handled its
    // own (the tight-caller sub-cases) so the prefix sum skips them.
    // Thread-local so the steady state reuses the allocation.
    static thread_local std::vector<int> deferred_act_M;
    deferred_act_M.assign(static_cast<size_t>(num_ops), 0);
    for (int e = 0; e < num_ops; ++e) {
        if (ctx.M[e] <= 0) continue;
        static thread_local matmul_params local_params;
        local_params = ctx.params[e];

        // Tight-caller fallback path for Sequential: any gated activation
        // with `ldc < N` requires a wide [M, N] scratch (the matmul writes
        // 2I cols per row, but the caller's dst stride is only I).
        //
        // Three execution sub-cases:
        //   * swiglu_oai_mul — the OOP tile-row helper exists and folds
        //     `(scratch[M, 2I] -> dst[M, I])` in one pass per row.
        //     Used preferentially for swiglu since it's the path the
        //     standard backend has been using since the fused-MoE wrapper
        //     was introduced.
        //   * silu_and_mul / gelu_and_mul — no OOP tile-row helper today,
        //     so we apply the activation in-place on the wide scratch
        //     (writes activated cols [0, I) of scratch in-place via
        //     `apply_gated_act_inplace`) and then memcpy I cols per row
        //     into the tight dst.  Same memory-traffic profile as a
        //     hypothetical OOP helper would have (read 2I, write I), one
        //     extra in-flight loop trip per row for the memcpy.
        //
        // Without this branch, the Sequential strategy's wide-path matmul
        // would execute with ldc < N, overrunning rows of the caller's
        // tight dst — a silent corruption of the activation output when
        // the planner happens to pick Sequential on a tight-caller frame
        // (typically very small M / num_ops <= 3 shapes).
        // Hoisted dynamic-quant source substitution.  Sequential runs
        // one expert at a time with the full thread team, so the
        // wrapper inside `execute_expert_slice` would NOT race if we
        // skipped this — but we honour the hoisted state when present
        // so the planner-level decision ("dynamic-quant src has been
        // hoisted for the entire n_tile_execute call") stays uniform across
        // all strategies and the redundant per-expert wrapper call is
        // saved.  Identical substitution semantics to `execute_tile()`.
        const void *src_for_call = ctx.src[e];
        int lda_for_call = ctx.lda[e];
        if (ctx.hoisted_src_quant != nullptr
                && static_cast<size_t>(e) < ctx.hoisted_src_quant->size()
                && (*ctx.hoisted_src_quant)[e].valid) {
            const auto &h = (*ctx.hoisted_src_quant)[e];
            src_for_call = h.src_ptr;
            lda_for_call = h.lda;
            local_params.dtypes.src = h.src_dtype;
            local_params.quant_params.src_scale = h.src_scale;
            local_params.quant_params.src_zp = h.src_zp;
            local_params.dynamic_quant = false;
        }

        // W4A8 weight substitution (Sequential path).
        const void *wei_for_call = ctx.weight[e];
        int ldb_for_call = ctx.ldb[e];
        bool transB_for_call = ctx.transB[e];
        const bool native_s4_wei
                = ctx.w4a8_native && is_w4a8_config(local_params);
        const bool w4a8_plain_s8 = native_s4_wei
                ? false
                : ctx.apply_w4a8_substitution(
                          e, wei_for_call, ldb_for_call, ctx.N[e], 0);
        if (w4a8_plain_s8) {
            // Plain s8 cache is always [K, N] row-major (non-transposed).
            transB_for_call = false;
            local_params.dtypes.wei = data_type_t::s8;
        }
        // Same backend rule as execute_tile, applied to the full-N Sequential
        // fallback inside ALGO 3.
        const bool is_w4a8_call = native_s4_wei || w4a8_plain_s8;
        const matmul_algo_t exec_algo
                = is_w4a8_call ? matmul_algo_t::aocl_dlp_blocked : plan.algo;

        const bool tight_caller = plan.fused_epilogue && ctx.ldc[e] < ctx.N[e];
        if (tight_caller) {
            if ((ctx.N[e] % 2) != 0) {
                ctx.signal_abort(kNTileAbortActOddN);
                return;
            }
            static thread_local AlignedTileScratch scratch;
            const size_t need_bytes
                    = static_cast<size_t>(ctx.M[e]) * ctx.N[e] * ctx.dst_elem;
            if (!grow_scratch(scratch, need_bytes)) {
                ctx.signal_abort(kNTileAbortScratchAlloc);
                return;
            }
            execute_expert_slice(ctx.layout[e], ctx.transA[e], transB_for_call,
                    ctx.M[e], ctx.N[e], ctx.K[e], ctx.alpha[e], src_for_call,
                    lda_for_call, wei_for_call, ldb_for_call, ctx.bias[e],
                    ctx.beta[e], scratch.buf, ctx.N[e], ctx.is_weights_const[e],
                    plan.num_threads, local_params, exec_algo);
            if (ctx.fused_act == grp_matmul_gated_act_t::swiglu_oai_mul) {
                const int pairs = ctx.N[e] / 2;
                apply_swiglu_oai_tile_rows_out_of_place(scratch.buf,
                        /*src_ldc=*/ctx.N[e], /*src_col_start=*/0, ctx.dst[e],
                        /*dst_ldc=*/ctx.ldc[e], /*dst_col_start=*/0, ctx.M[e],
                        pairs, ctx.act_dtype);
            } else {
                // silu_and_mul / gelu_and_mul: apply activation in-place on
                // the wide scratch (writes activated cols [0, N/2) per row,
                // leaves cols [N/2, N) as garbage by the public-API contract),
                // then memcpy the activated I cols into the tight dst.
                // `execute_sequential` runs in a serial context (the caller
                // holds `scoped_active_levels(1)` and no region is open), so
                // hand these the whole team -- the GEMM just above already
                // used `plan.num_threads`.  Omitting it left the activation
                // and the copy on one core while the rest of the team idled,
                // which inflates the measured cost of every demotion to this
                // strategy.  ALGO 1's equivalent call site passes its team for
                // the same reason; ALGO 2/5/6's do not, correctly, because
                // theirs are already inside a parallel region.
                apply_gated_act_inplace(ctx.fused_act, scratch.buf,
                        /*row_start=*/0, ctx.M[e], ctx.N[e], /*ldc=*/ctx.N[e],
                        ctx.act_dtype, plan.num_threads);
                const int I = ctx.N[e] / 2;
                const size_t row_bytes = static_cast<size_t>(I) * ctx.dst_elem;
                const size_t scratch_stride
                        = static_cast<size_t>(ctx.N[e]) * ctx.dst_elem;
                const size_t dst_stride
                        = static_cast<size_t>(ctx.ldc[e]) * ctx.dst_elem;
                // Read the scratch pointer HERE, not inside the region.
                // `scratch` is `static thread_local`, so naming it from a
                // worker thread resolves to that worker's own (empty)
                // instance rather than the one this GEMM just filled.
                const char *const src_rows
                        = static_cast<const char *>(scratch.buf);
                char *const dst_rows = static_cast<char *>(ctx.dst[e]);
                // The GEMM's full team or a serialized copy, never a team in
                // between: any other size makes the runtime rebuild the pool
                // here and again at the next GEMM region.
                const int copy_thr = ctx.M[e] > 1
                                && (ctx.M[e] >= plan.num_threads
                                        || static_cast<size_t>(ctx.M[e])
                                                        * row_bytes
                                                >= kTightCopySerialBytes)
                        ? std::max(1, plan.num_threads)
                        : 1;
#pragma omp parallel for if (copy_thr > 1) num_threads(copy_thr) \
        schedule(static)
                for (int m = 0; m < ctx.M[e]; ++m) {
                    std::memcpy(dst_rows + m * dst_stride,
                            src_rows + m * scratch_stride, row_bytes);
                }
            }
            continue;
        }

        // Wide path (default).
        execute_expert_slice(ctx.layout[e], ctx.transA[e], transB_for_call,
                ctx.M[e], ctx.N[e], ctx.K[e], ctx.alpha[e], src_for_call,
                lda_for_call, wei_for_call, ldb_for_call, ctx.bias[e],
                ctx.beta[e], ctx.dst[e], ctx.ldc[e], ctx.is_weights_const[e],
                plan.num_threads, local_params, exec_algo);
        if (plan.fused_epilogue) {
            // Deferred to one flattened pass below rather than applied here:
            // `apply_gated_act_inplace` with no thread count runs SERIAL, so
            // activating inside this loop costs one single-threaded pass over
            // M[e] x N[e] per expert, ~46 of them per layer at decode.
            deferred_act_M[e] = ctx.M[e];
        }
    }

    // One region over the row space flattened across every wide-path expert,
    // instead of a serial pass each. Tight-path experts kept their in-loop
    // activation (their scratch is dead by the time the loop moves on) and
    // are excluded by a zero row count, which the wrapper's prefix sum skips.
    if (plan.fused_epilogue) {
        bool any = false;
        for (size_t i = 0; i < deferred_act_M.size() && !any; ++i) {
            any = deferred_act_M[i] > 0;
        }
        if (any) {
            grp_matmul_gated_act_params act_params {};
            act_params.act = ctx.fused_act;
            if (group_matmul_moe_act_execute(&act_params, ctx.dst,
                        deferred_act_M, ctx.N, ctx.ldc, ctx.act_dtype,
                        plan.num_threads)
                    != status_t::success) {
                // The wrapper validates every slot before activating any
                // expert, so a refusal leaves the WHOLE call holding raw
                // (gate, up) GEMM output.  Returning success on that is the
                // fail-open this executor's abort channel exists to close.
                ctx.signal_abort(kNTileAbortActRefused);
            }
        }
    }
}

// (D) StaticExpertTeams — small-M, balanced, ≤ num_ccds experts.
//
// Equal CCD-sized team per expert; one flat OMP region.  The planner
// sizes `decode_total_threads = num_ops × decode_thr_per_expert`, which
// can fall short of the caller's team when `thr_per_expert` is capped by
// the N-tile count.  The region still opens the full team, so the runtime
// does not rebuild the pool here and again at the next region; threads
// past `decode_total_threads` own no expert and only meet the barrier.
// Fused activation runs after a single barrier so all matmul writes are
// visible before any thread reads them back.
inline void execute_decode_d(
        const GroupNTilePlan &plan, GroupNTileContext &ctx) {
    const int thr_per_expert = plan.decode_thr_per_expert;
    const int total_threads = plan.decode_total_threads;
    const int team_threads = std::max(total_threads, plan.num_threads);
    // Respect ZENDNNL_GRP_MATMUL_N_ORDER even on StaticExpertTeams: ordering is
    // perf-neutral here (StaticExpertTeams has no rounds, all experts are
    // processed concurrently), but keeping the indirection consistent
    // with execute_rounds means N_ORDER is applied uniformly across the
    // round-based ALGO 3 strategies (Rounds + StaticExpertTeams).  Walk-input
    // remains the default for num_ops in the auto-mode walk-input band
    // (see auto_pick_n_order).  NOTE: the CCD-cohesive CcdExpertWaves
    // executor is the one exception — it derives its own M-descending,
    // round-robin-onto-CCDs ordering and intentionally does NOT consult
    // `plan.expert_order` / N_ORDER (its cohesion contract owns the
    // mapping).
    const bool sort_on = (plan.expert_order_size > 0);

#pragma omp parallel num_threads(team_threads)
    {
        // A requested team size is a request, not a guarantee -- OMP_DYNAMIC,
        // OMP_THREAD_LIMIT, or an already-active outer level can all trim it.
        // This mapping assigns expert `tid / thr_per_expert`, so a short team
        // simply never reaches the high experts and leaves their dst holding
        // whatever it held before, with the call still reporting success.
        // CcdExpertWaves re-derives its topology from the real team for this
        // reason; this executor's mapping cannot, so fail closed instead.
        if (omp_get_num_threads() < total_threads) {
            ctx.signal_abort(kNTileAbortShortTeam);
        } else {
            const int tid = omp_get_thread_num();
            const bool owns_tile = tid < total_threads;
            const int local_expert = tid / thr_per_expert;
            const int local_tid = tid % thr_per_expert;
            const int e = !owns_tile ? -1
                    : sort_on        ? plan.expert_order[local_expert]
                                     : local_expert;

            if (owns_tile) {
                ctx.execute_tile(
                        plan, e, local_tid, thr_per_expert, plan.min_n_tile);
            }

            // Fused activation: barrier so every thread's matmul write is
            // globally visible before any thread reads it back for its
            // swiglu_oai epilogue.  Non-fused mode has no barrier here
            // (matches legacy behaviour exactly).
            //
            // Skipped in two cases (activation is already fused into execute_tile
            // above — see its body):
            //   * `ctx.use_custom` — the custom BF16 microkernel applies
            //     swiglu in registers and writes activated I cols directly.
            //   * `plan.tight_fused_epilogue` — the non-custom tight-dst
            //     branch runs matmul → scratch → OOP swiglu → tight dst,
            //     all per-thread with disjoint dst column ranges.
            // A second activation pass would reinterpret already-activated
            // bytes as raw (gate, up) pairs and corrupt the result.  Skipping
            // the barrier is safe here: neither skipped path has cross-thread
            // writes to the caller's dst, and the implicit end-of-parallel-
            // region barrier synchronises everything before return.
            // Every thread evaluated the same team-wide condition above, so
            // the whole team is inside this branch and the barrier below
            // cannot deadlock against a thread that took the abort arm.
            if (plan.fused_epilogue && (!ctx.use_custom || ctx.defer_fused_act)
                    && !plan.tight_fused_epilogue) {
#pragma omp barrier
                if (owns_tile) {
                    ctx.apply_swiglu_oai(plan, e, local_tid, thr_per_expert,
                            plan.min_n_tile);
                }
            }
        }
    }
}

// (E) CcdExpertWaves — barrier-free, CCD-cohesive (expert × N-tile) executor.
//
// Generalises StaticExpertTeams past its `num_ops ≤ num_ccds` + skew gates to the
// decode-class regime `num_ops > num_ccds` (small max_M).  Also valid
// when `num_ops > num_threads` — experts run in per-CCD waves.
//
// Work mapping is CCD-COHESIVE: every active expert is owned by exactly
// one CCD (M-descending sort, then round-robin assignment of sorted
// position `p → CCD p % num_ccds`; the descending order spreads the heavy
// experts across CCDs — not a true LPT/least-loaded-bin greedy, just a
// sort + round-robin), and the `ccd_size` lanes of that CCD cooperatively
// N-split
// the expert via `execute_tile(e, lane, my_ccd_size, min_n_tile)`.  Confining
// an expert to one CCD keeps its whole weight resident in that CCD's L3
// rather than scattering tiles of one expert across CCDs.  A custom-kernel
// ALGO-3 MoE call with fewer active experts than L3 domains is the exception:
// each expert takes a group of domains instead (see the body).  Column
// arithmetic is the SAME `aligned_n_split` the rounds / StaticExpertTeams
// executors use, so per-tile numerics are identical; only the
// expert→thread mapping changes.
//
// Activation.  Full parity with StaticExpertTeams / Rounds:
//   * CK custom path (bf16 or int8) — execute_tile fuses the activation in
//     register and writes activated cols directly; no barrier.  (A
//     fused DQ-INT8 call can never reach here with a per-tile AOCL
//     fallback: n_tile_execute's pre-OMP guard flips such a call to
//     non-custom before planning, and `execute_tile` asserts it.  This is
//     what makes ZENDNNL_GRP_MATMUL_DECDYN_CK_INT8_FUSED safe ON.)
//   * non-custom TIGHT fused      — execute_tile's per-thread scratch + OOP
//                                    swiglu activates in place; no barrier.
//   * non-custom WIDE fused       — execute_tile is matmul-only, so a SINGLE
//                                    team-wide barrier + apply_swiglu_oai
//                                    post-pass runs below (identical to
//                                    StaticExpertTeams's per-expert post-pass).
//   * non-fused                   — execute_tile is matmul-only; the
//                                    dispatcher runs any separate
//                                    activation pass after return.
// Only the WIDE non-custom fused case takes a barrier; the hot decode
// paths (CK in-register, tight, non-fused) skip it entirely via the
// uniform `needs_activation_pass` branch, so they pay nothing.
inline void execute_decode_dynamic(
        const GroupNTilePlan &plan, GroupNTileContext &ctx) {
    const int num_ops = static_cast<int>(ctx.M.size());
    const int min_n_tile = plan.min_n_tile;
    const int num_threads = plan.num_threads;

    // Wide non-custom fused is the ONLY case needing a matmul→activation
    // barrier: execute_tile writes raw (gate, up) pairs and the swiglu
    // compaction must read them back only after every lane's matmul is
    // globally visible.  CK (in-register) and tight (scratch+OOP) calls
    // already activate inside execute_tile, and non-fused has no activation, so
    // all three leave this false and the hot decode path stays barrier-
    // free.  The flag is uniform across the team (same plan/ctx for all
    // threads), so every thread takes the same branch and reaches the
    // barrier together — no divergence/deadlock.  Mirrors the exact
    // condition StaticExpertTeams / Rounds use for their post-pass.
    const bool needs_activation_pass = plan.fused_epilogue
            && (!ctx.use_custom || ctx.defer_fused_act)
            && !plan.tight_fused_epilogue;

    // Active experts, M-descending.  Heaviest-first + round-robin onto
    // CCDs (below) is an LPT-style greedy that keeps each CCD's total M
    // balanced, so no single CCD becomes the long pole on a skewed call.
    std::vector<int> active;
    active.reserve(num_ops);
    for (int e = 0; e < num_ops; ++e) {
        if (ctx.M[e] > 0) active.push_back(e);
    }
    if (active.empty()) return; // all experts inactive — nothing to do
    std::sort(active.begin(), active.end(),
            [&](int a, int b) { return ctx.M[a] > ctx.M[b]; });
    const int num_active = static_cast<int>(active.size());

#pragma omp parallel num_threads(num_threads)
    {
        // Topology comes from the team OpenMP actually gave us, not the team
        // the plan asked for.  A request is not a guarantee (OMP_THREAD_LIMIT,
        // an already-active outer level, or a runtime that trims the team),
        // and expert positions are owned modulo the CCD count: sizing that
        // count from the request would leave the positions belonging to CCDs
        // that never materialised unwritten, returning whatever the
        // destination held.  Every thread reads the same team size, so the
        // derived topology is uniform across the region.
        const int team = std::max(1, omp_get_num_threads());
        const int ccd_size = std::min(8, team);
        const int num_ccds = std::max(1, (team + ccd_size - 1) / ccd_size);
        const int tid = omp_get_thread_num();
        const int my_ccd = tid / ccd_size;
        const int lane = tid % ccd_size;
        // Last CCD may be partial (team not a multiple of ccd_size); pass the
        // ACTUAL lane count as team_size so aligned_n_split covers every
        // column (lanes 0..my_ccd_size-1 all present in this CCD).
        const int my_ccd_size = std::min(ccd_size, team - my_ccd * ccd_size);
        // `my_ccd = tid / ccd_size` with `tid < team` and
        // `num_ccds = ceil(team / ccd_size)`, so `my_ccd` is always
        // in `[0, num_ccds)` — every thread owns a valid CCD, no guard
        // needed.  This CCD owns sorted positions {my_ccd, my_ccd+num_ccds,
        // ...}; its lanes cooperatively N-split each owned expert in turn.
        int first = my_ccd, step = num_ccds, my_lane = lane;
        int my_team = my_ccd_size;
        // With fewer active experts than L3 domains, one domain per expert
        // leaves the rest of the team idle on a weight too large for one L3
        // (the trigger for so few experts).  The custom kernel's pack is
        // full-N, so on an ALGO-3 MoE call its split widens: the team splits
        // evenly over the active experts, each taking a contiguous run of
        // lanes that split its N together.  An AOCL tile of such a call (an
        // expert the kernel refused) takes the same split; its per-tile
        // reorder keys follow that team size.
        if (ctx.split_team_over_experts && num_active < num_ccds) {
            first = tid * num_active / team;
            step = num_active;
            const int tid0 = (first * team + num_active - 1) / num_active;
            const int tid1 = ((first + 1) * team + num_active - 1) / num_active;
            my_lane = tid - tid0;
            my_team = tid1 - tid0;
        }
        for (int p = first; p < num_active; p += step) {
            ctx.execute_tile(plan, active[p], my_lane, my_team, min_n_tile);
        }

        // Wide non-custom fused activation post-pass.  One team-wide barrier
        // makes every lane's matmul write visible, then each CCD's lanes
        // re-walk their OWNED experts and compact swiglu over the same
        // column slice they computed — apply_swiglu_oai row-splits expert e
        // across the same `my_ccd_size` lanes execute_tile column-split it, so
        // every matmul column has a row-reader and coverage matches.
        if (needs_activation_pass) {
#pragma omp barrier
            for (int p = first; p < num_active; p += step) {
                ctx.apply_swiglu_oai(
                        plan, active[p], my_lane, my_team, min_n_tile);
            }
        }
    }
}

// (A) ProportionalRounds / (B) FixedTeamRounds — round-based tile execution.
// The two strategies share this executor and differ only in how
// `thr_per_expert` is sized per round:
//   ProportionalRounds (n_thr_fixed == 0): proportional to
//     `num_threads / round_size`, capped by `max_n_thr` so threads
//     never exceed the N-tile count.
//   FixedTeamRounds (n_thr_fixed > 0): fixed value across all rounds.
//
// Round synchronisation: each round body ends with an unconditional
// `#pragma omp barrier`.  Two reasons:
//
//   1. L3-resident batching contract.  `compute_target_batch()` sizes
//      `batch_size` so that `batch_size × weight_per_expert` fits in
//      the team's aggregate L3 (with a small overshoot cap controlled
//      by `kL3OvershootDen`).  Without a barrier between rounds,
//      threads on small-M experts of round
//      k race ahead into round k+1 while threads on large-M experts
//      are still finishing round k.  At that point up to
//      `2 × batch_size` experts' weights are concurrently live —
//      double the L3 footprint the planner sized for.  The barrier
//      keeps round-k and round-k+1 working sets disjoint in time.
//
//   2. Fused-mode matmul → activation ordering.  The activation
//      reads back per-expert matmul writes, so all round-k execute_tile
//      writes must be globally visible before any thread starts
//      reading.  This is enforced by an inner barrier between
//      execute_tile and apply_swiglu_oai.  The end-of-round barrier
//      additionally prevents fast threads from starting round k+1's
//      matmul while slow threads are still in round k's activation.
//
// Cost: one full-team sync per round.  Trades a few sync points for
// the L3-thrash protection described above.
inline void execute_rounds(const GroupNTilePlan &plan, GroupNTileContext &ctx) {
    const int num_ops = static_cast<int>(ctx.M.size());
    const int batch_size = plan.batch_size;
    const int min_n_tile = plan.min_n_tile;
    const int n_thr_fixed = plan.n_thr_fixed;
    const int max_n_thr = plan.max_n_thr;
    const bool sort_on = (plan.expert_order_size > 0);

    // Pre-compute the round structure ONCE per call (same values
    // would otherwise be recomputed by every thread on every iteration
    // inside the OMP region: 128 threads × N rounds = N × 128 redundant
    // mod/div/min ops per call).  Stack-allocated array — 4 × int per
    // round × kMaxRounds = 1 KB max, no allocator traffic.
    //
    // For the ProportionalRounds path (`n_thr_fixed == 0`), `thr_per_expert`
    // varies per round (depends on `round_size`); for FixedTeamRounds
    // (`n_thr_fixed > 0`) it's the same on every round but we treat
    // both uniformly via the precomputed array.
    struct RoundInfo {
        int round_start;
        int round_size;
        int thr_per_expert;
        int round_threads;
    };
    static constexpr int kMaxRounds
            = kNTilePlanMaxExperts; // same upper bound as expert order + planner
    RoundInfo rounds[kMaxRounds];
    const int n_rounds = (num_ops + batch_size - 1) / batch_size;
    // Defensive runtime check: a debug-only `assert` is not enough
    // here — `RoundInfo rounds[kMaxRounds]` is stack-allocated, and
    // `n_rounds > kMaxRounds` would write past the end (UB → memory
    // corruption) in release builds.  Trips for pathological inputs
    // (e.g., 8 threads × num_ops > 256, with N_ROUNDS=2 forcing
    // batch_multi=1) that were previously silently undefined.
    if (n_rounds > kMaxRounds) {
        // Gate the variadic argument formatting on the (cached) err-sink
        // enable.  `apilog_error_enabled()` is defined via
        // `LOGGER_ENABLED_MACRO(api, error)` in
        // `zendnnl/src/common/zendnnl_global.hpp` (lines 210-213) and
        // tracks the err level itself — gating on
        // `apilog_warning_enabled()` would suppress ERROR logs when the
        // user runs at `ZENDNNL_API_LOG_LEVEL=error` (warnings off).
        // Avoids the per-arg expression evaluation when nothing is
        // listening — a few cycles per refused dispatch in release
        // builds, but free and consistent with the other error-path
        // call sites we gate this commit.
        apilog_error("[execute_rounds] n_rounds=", n_rounds,
                " exceeds kMaxRounds=", kMaxRounds, " (num_ops=", num_ops,
                " batch_size=", batch_size,
                ")"
                " — refusing to run n_tile_execute rounds path; caller's dst"
                " is left untouched.  Increase kNTilePlanMaxExperts or "
                "route"
                " through a different ALGO 3 strategy.");
        ctx.signal_abort(kNTileAbortRoundOverflow);
        return;
    }
    assert(n_rounds <= kMaxRounds);

    // Per-expert n_thr detection (Phase B / T4-simple).  When the
    // CK Single round populates `expert_thread_counts[]` with a
    // NON-uniform remainder-distribution (M-heaviest experts get
    // `base+1`, the rest get `base`), `plan.variable_expert_teams` is
    // set true by `apply_round_pick`.  In that case we build each
    // round's `round_threads` from a sum over the per-expert array and
    // the OMP body resolves `tid → (expert, local_tid)` via a per-
    // round prefix-sum scan.
    //
    // Otherwise we fall back to the uniform `tpe` mapping with
    // `tid / tpe` arithmetic — preserving the original fast path
    // bit-for-bit.  This explicitly covers:
    //   * The strict-stable AOCL plan, which DOES populate
    //     `expert_thread_counts[]` (uniformly with `stable`, so
    //     `tile_thread_count`'s safety re-clamp returns `stable`
    //     directly), but with `variable_expert_teams == false` here so
    //     the executor takes the O(1) uniform path — no need to scan a
    //     uniform array O(round_size) times per round per thread.
    //   * Multi / Balanced / ProportionalRounds / StaticExpertTeams on the CK path —
    //     no per-expert population happens for those.
    //   * Legacy non-strict AOCL (`AOCL_STABLE_NTILE=0`) — Phase B's
    //     CK-only gate (see `apply_round_pick`) leaves the array zero.
    const bool per_expert_thr = plan.variable_expert_teams;

    for (int r = 0; r < n_rounds; ++r) {
        const int rs = r * batch_size;
        const int re = std::min(num_ops, rs + batch_size);
        const int rsz = re - rs;
        if (per_expert_thr) {
            // Sum per-expert n_thr to get the round's active thread count.
            // `thr_per_expert = 0` is the sentinel that tells the OMP body
            // to use prefix-sum mapping instead of `tid / tpe`.
            int sum_thr = 0;
            for (int local_e = 0; local_e < rsz; ++local_e) {
                const int e = sort_on ? plan.expert_order[rs + local_e]
                                      : (rs + local_e);
                sum_thr += static_cast<int>(plan.expert_thread_counts[e]);
            }
            rounds[r] = {rs, rsz, /*thr_per_expert=*/0, sum_thr};
        } else {
            const int tpe = (n_thr_fixed > 0)
                    ? n_thr_fixed
                    : std::min(plan.num_threads / rsz, max_n_thr);
            rounds[r] = {rs, rsz, tpe, rsz * tpe};
        }
    }

#pragma omp parallel num_threads(plan.num_threads)
    {
        // Same contract as StaticExpertTeams: the round layout assigns experts by
        // `tid < ri.round_threads`, so a team smaller than the plan asked for
        // silently drops the experts owned by the missing tids.  Checked once
        // per region; the condition is team-wide so the whole team agrees and
        // the per-round barriers below stay balanced.
        const bool short_team = omp_get_num_threads() < plan.num_threads;
        if (short_team) { ctx.signal_abort(kNTileAbortShortTeam); }

        const int tid = omp_get_thread_num();

        for (int r = 0; r < n_rounds && !short_team; ++r) {
            const RoundInfo &ri = rounds[r];

            int e = -1;
            int local_tid = -1;
            int n_thr_e = 0;
            if (tid < ri.round_threads) {
                if (ri.thr_per_expert > 0) {
                    // Uniform fast path (no per-expert distribution): O(1)
                    // mapping by div/mod, identical to the pre-Phase-B
                    // behaviour.
                    const int local_expert = tid / ri.thr_per_expert;
                    local_tid = tid % ri.thr_per_expert;
                    e = sort_on
                            ? plan.expert_order[ri.round_start + local_expert]
                            : (ri.round_start + local_expert);
                    n_thr_e = ri.thr_per_expert;
                } else {
                    // Per-expert path: linear prefix-sum scan over the round's
                    // experts.  Cost is `O(round_size)` per thread — for the
                    // typical MoE decode envelope (`round_size ≤ 32`) that's
                    // ~32 int-compares per thread per round, dwarfed by the
                    // kernel work that follows.  Cache: `expert_thread_counts`
                    // is stack-resident inside the plan, hot in every thread's
                    // L1 after the first scan.
                    int cumulative = 0;
                    for (int local_e = 0; local_e < ri.round_size; ++local_e) {
                        const int e_cand = sort_on
                                ? plan.expert_order[ri.round_start + local_e]
                                : (ri.round_start + local_e);
                        const int n = static_cast<int>(
                                plan.expert_thread_counts[e_cand]);
                        if (tid < cumulative + n) {
                            e = e_cand;
                            local_tid = tid - cumulative;
                            n_thr_e = n;
                            break;
                        }
                        cumulative += n;
                    }
                }
                ctx.execute_tile(plan, e, local_tid, n_thr_e, min_n_tile);
            }
            // Fused-mode matmul → activation ordering: every thread's
            // matmul writes must be globally visible before any thread
            // reads them for swiglu_oai.
            //
            // Skipped in two cases (activation is fused into execute_tile; see
            // execute_decode_d for the detailed reasoning):
            //   * `ctx.use_custom` — in-register fused.
            //   * `plan.tight_fused_epilogue` — per-thread scratch + OOP.
            if (plan.fused_epilogue && (!ctx.use_custom || ctx.defer_fused_act)
                    && !plan.tight_fused_epilogue) {
#pragma omp barrier
                if (e >= 0) {
                    ctx.apply_swiglu_oai(
                            plan, e, local_tid, n_thr_e, min_n_tile);
                }
            }
// End-of-round barrier (see function-level comment): preserves
// the planner's L3 batching contract by preventing fast threads
// (small-M experts) from starting round k+1 while slow threads
// are still in round k.  Unconditional in both fused and non-
// fused modes — activation work is also M-proportional, so the
// same imbalance applies.
#pragma omp barrier
        }
    }
}

// ── Single-expert executor seam ──────────────────────────────────────
// A lone expert's custom-kernel decode runs `single_expert_executor` when
// `make_single_expert_plan` gives it a plan; otherwise (the default) the rounds
// executor's N-only split.  Returns false to leave the call to the rounds
// executor.
inline bool try_single_expert_plan(
        const GroupNTilePlan &plan, GroupNTileContext &ctx, bool apilog) {
    if (!ctx.single_expert || !ctx.use_custom || ctx.kctx == nullptr
            || plan.fused_epilogue || ctx.M.size() != 1)
        return false;
    if (!single_expert_plan_enabled()) return false;
    const custom_kernel::CallContext &kc = *ctx.kctx;
    SingleExpertCallView call;
    call.kctx = &kc;
    call.M = ctx.M[0];
    call.N = ctx.N[0];
    call.K = ctx.K[0];
    call.bias = ctx.bias[0];
    call.dst = ctx.dst[0];
    call.ldc = ctx.ldc[0];
    call.num_threads = plan.num_threads;
    if (custom_kernel::is_int8_variant(kc.variant)) {
        if (ctx.hoisted_src_quant == nullptr || ctx.hoisted_src_quant->empty())
            return false;
        const HoistedSrcQuant &h = (*ctx.hoisted_src_quant)[0];
        if (!ck_int8_tile_dispatches(h, kc.compute_int)) return false;
        call.src = h.src_ptr;
        call.lda = h.lda;
        call.src_scale = h.src_scale_view;
        call.src_zp = static_cast<const int32_t *>(h.src_zp.buff);
        call.wei_scale = h.wei_scale_view;
        call.int8_epilogue = &h.epilogue;
    } else {
        if (ctx.qwen_bf16_route != custom_kernel::Bf16DecodeRoute::none)
            return false;
        call.src = ctx.src[0];
        call.lda = ctx.lda[0];
    }
    if (!single_expert_call_supported(call)) return false;
    const SingleExpertBlockPlan bp = make_single_expert_plan(/*num_ops=*/1,
            call.M, call.N, call.K, kc.pack_nr, custom_kernel::block_k_step(kc),
            plan.num_threads);
    if (!bp.active()) return false;
    if (apilog) {
        apilog_info("[GRP_MATMUL.SE_PLAN] M=", call.M, " N=", call.N,
                " K=", call.K, " threads=", plan.num_threads, " ",
                se_block_plan_label(bp));
    }
    if (!single_expert_plan_execute(call, bp)) {
        ctx.signal_abort(kNTileAbortShortTeam);
    }
    return true;
}

// =====================================================================
// execution_path_label — string label exposed via `execution_path_out`
// =====================================================================
//
// Returns the static literal that benchdnn / profilers print in the
// "kernel/gemm mode" column for this n_tile_execute call.  Twenty-three
// values across the (strategy × fused × tight × custom × act-kind)
// cube:
//
//   strategy == Sequential                          → flat_n_tile_sequential
//   strategy == CcdExpertWaves, non-fused            → flat_n_tile_decdyn[_custom]
//   strategy == CcdExpertWaves, fused swiglu         → flat_n_tile_decdyn_fused_swiglu_oai[_custom]
//   strategy == CcdExpertWaves, fused silu_and_mul   → flat_n_tile_decdyn_fused_silu_and_mul[_custom]
//   strategy == CcdExpertWaves, fused gelu_and_mul   → flat_n_tile_decdyn_fused_gelu_and_mul[_custom]
//   non-fused, standard backend                     → n_tile_execute
//   non-fused, custom kernel                        → flat_n_tile_custom
//   fused swiglu, wide,  standard backend           → flat_n_tile_fused_swiglu_oai
//   fused swiglu, wide,  custom kernel              → flat_n_tile_fused_swiglu_oai_custom
//   fused swiglu, tight, standard backend           → flat_n_tile_fused_swiglu_oai_tight
//   fused swiglu, tight, custom kernel              → flat_n_tile_fused_swiglu_oai_tight_custom
//   fused silu_and_mul, wide,  standard backend     → flat_n_tile_fused_silu_and_mul
//   fused silu_and_mul, wide,  custom kernel        → flat_n_tile_fused_silu_and_mul_custom
//   fused silu_and_mul, tight, standard backend     → flat_n_tile_fused_silu_and_mul_tight
//   fused silu_and_mul, tight, custom kernel        → flat_n_tile_fused_silu_and_mul_tight_custom
//   fused gelu_and_mul, wide,  standard backend     → flat_n_tile_fused_gelu_and_mul
//   fused gelu_and_mul, wide,  custom kernel        → flat_n_tile_fused_gelu_and_mul_custom
//   fused gelu_and_mul, tight, standard backend     → flat_n_tile_fused_gelu_and_mul_tight
//   fused gelu_and_mul, tight, custom kernel        → flat_n_tile_fused_gelu_and_mul_tight_custom
//
// Sequential bypasses the custom kernel and the fused-epilogue / tight
// machinery, so it gets a distinct label regardless of the upstream
// flags — keeps profiler / benchdnn output honest about what actually
// ran.
//
// The "wide / tight standard backend" silu_and_mul and gelu_and_mul
// labels are included for completeness but are unreachable in
// production today: when `fused_act ∈ {silu_and_mul, gelu_and_mul}`
// and the custom kernel is OFF, the parallel dispatcher already
// translates silu/gelu → none upstream (see the CK gate inside
// `n_tile_can_fuse_activation`).  The labeler defends itself with the
// `use_custom == false` branch so a future standard-backend
// silu/gelu OOP writer or an unusual code path still gets a sane
// label.
//
// `plan_tight_fused_epilogue` is the plan's per-call switch (the
// non-custom scratch+OOP writer).  `entry_tight_fused_epilogue` is the
// `ldc[0] < N[0]` detection at n_tile_execute entry.  We label as
// "tight" when EITHER of these is true while fused_epilogue holds:
// the non-custom branch sets `plan.tight_fused_epilogue`, the custom
// branch leaves it false but the kernel always writes compacted I
// cols when activation is gated, so `(entry_tight && use_custom)`
// is the equivalent signal there.
inline const char *execution_path_label(GroupNTileStrategy strategy,
        grp_matmul_gated_act_t fused_act, bool fused_epilogue,
        bool plan_tight_fused_epilogue, bool entry_tight_fused_epilogue,
        bool use_custom) {
    if (strategy == GroupNTileStrategy::Sequential) {
        return "flat_n_tile_sequential";
    }
    if (strategy == GroupNTileStrategy::CcdExpertWaves) {
        // Dedicated marker so the post-exec [GRP_MATMUL.CALL] line shows the
        // CcdExpertWaves executor ran (vs Rounds / StaticExpertTeams).  Keeps the
        // `n_tile_execute` prefix so `executed_algo_from_execution_path` still maps it
        // to exec_algo=3, and carries the same act fragment as the Rounds
        // labels — that fragment is the only signal in benchdnn / production
        // logs distinguishing a fused silu from gelu or swiglu.  No "tight"
        // variant: this executor has no tight/wide epilogue split.
        if (fused_epilogue) {
            if (fused_act == grp_matmul_gated_act_t::silu_and_mul) {
                return use_custom
                        ? "flat_n_tile_decdyn_fused_silu_and_mul_custom"
                        : "flat_n_tile_decdyn_fused_silu_and_mul";
            }
            if (fused_act == grp_matmul_gated_act_t::gelu_and_mul) {
                return use_custom
                        ? "flat_n_tile_decdyn_fused_gelu_and_mul_custom"
                        : "flat_n_tile_decdyn_fused_gelu_and_mul";
            }
            return use_custom ? "flat_n_tile_decdyn_fused_swiglu_oai_custom"
                              : "flat_n_tile_decdyn_fused_swiglu_oai";
        }
        return use_custom ? "flat_n_tile_decdyn_custom" : "flat_n_tile_decdyn";
    }
    if (fused_epilogue) {
        const bool tight = plan_tight_fused_epilogue
                || (entry_tight_fused_epilogue && use_custom);
        if (fused_act == grp_matmul_gated_act_t::silu_and_mul) {
            if (tight) {
                return use_custom
                        ? "flat_n_tile_fused_silu_and_mul_tight_custom"
                        : "flat_n_tile_fused_silu_and_mul_tight";
            }
            return use_custom ? "flat_n_tile_fused_silu_and_mul_custom"
                              : "flat_n_tile_fused_silu_and_mul";
        }
        if (fused_act == grp_matmul_gated_act_t::gelu_and_mul) {
            if (tight) {
                return use_custom
                        ? "flat_n_tile_fused_gelu_and_mul_tight_custom"
                        : "flat_n_tile_fused_gelu_and_mul_tight";
            }
            return use_custom ? "flat_n_tile_fused_gelu_and_mul_custom"
                              : "flat_n_tile_fused_gelu_and_mul";
        }
        // Default fused-epilogue label set is swiglu_oai_mul.
        if (tight) {
            return use_custom ? "flat_n_tile_fused_swiglu_oai_tight_custom"
                              : "flat_n_tile_fused_swiglu_oai_tight";
        }
        return use_custom ? "flat_n_tile_fused_swiglu_oai_custom"
                          : "flat_n_tile_fused_swiglu_oai";
    }
    return use_custom ? "flat_n_tile_custom" : "n_tile_execute";
}

// Expert slice `[b, e)` of a per-expert vector followed by the entries
// `extra`.  Without `extra` the slice is clipped to `v.size()`, as the
// call left it; with `extra` every position up to `e` is kept, filled
// with `fill` where `v` ends, so the appended entries stay aligned
// across the vectors that carry them.
template <typename T>
std::vector<T> slice_experts(const std::vector<T> &v, int b, int e,
        const std::vector<int> &extra, const T &fill) {
    std::vector<T> out;
    out.reserve(static_cast<size_t>(e - b) + extra.size());
    for (int i = b; i < e; ++i) {
        if (static_cast<size_t>(i) < v.size()) {
            out.push_back(v[i]);
        } else if (!extra.empty()) {
            out.push_back(fill);
        } else {
            break;
        }
    }
    for (const int i : extra) {
        out.push_back(static_cast<size_t>(i) < v.size() ? v[i] : fill);
    }
    return out;
}

static_assert(custom_kernel::CallContext::kMaxExperts >= kNTilePlanMaxExperts,
        "an expert slice must fit the custom kernel's per-expert arrays");

// Is an active weight readable only by the custom kernel: packed for it by
// the caller (`moe_custom_kernel`), of a format no other backend reads, or
// rewritten by an in-place pack?
static bool has_ck_only_weight(const std::vector<const void *> &weight,
        const std::vector<int> &M, const std::vector<matmul_params> &params) {
    for (size_t i = 0; i < M.size() && i < params.size(); ++i) {
        if (M[i] <= 0) continue;
        if (is_custom_kernel_prepacked_weight(params[i])
                || is_native_prepacked_weight(params[i])) {
            return true;
        }
        if (custom_kernel::w4_weight_is_ck_only(params[i].dtypes.wei)) {
            return true;
        }
    }
    return custom_kernel::any_weight_packed_in_place(weight, M);
}

// An ALGO-3 MoE call, or one whose weights only the custom kernel can read,
// with more experts than the planner holds runs as consecutive slices of
// at most `kNTilePlanMaxExperts` experts.  Past that bound the custom
// kernel declines a call and the planner's R3 guard runs every expert on
// AOCL, one at a time.  Each slice is a complete `n_tile_execute`
// call over its own experts and their own dst, so running the slices back
// to back writes what one call would.
//
// A slice with no active expert is skipped.  Its share of the prepack
// range, and any prepack-extras tail past `M.size()`, rides along as
// warm-only entries of the first slice that runs, so the call still
// prepacks every expert it advertises.
void n_tile_slices_execute(const std::vector<char> &layout,
        const std::vector<bool> &transA, const std::vector<bool> &transB,
        const std::vector<int> &M, const std::vector<int> &N,
        const std::vector<int> &K, const std::vector<float> &alpha,
        const std::vector<const void *> &src, const std::vector<int> &lda,
        const std::vector<const void *> &weight, const std::vector<int> &ldb,
        const std::vector<const void *> &bias, const std::vector<float> &beta,
        const std::vector<void *> &dst, const std::vector<int> &ldc,
        const std::vector<bool> &is_weights_const,
        std::vector<matmul_params> &params, int num_threads,
        grp_matmul_gated_act_t fused_act, data_type_t act_dtype,
        const char **execution_path_out,
        const std::vector<void *> *w4a8_s8_weights_in,
        const grp_matmul_call_route *route) {
    const int num_ops = static_cast<int>(M.size());
    const int n_slices
            = (num_ops + kNTilePlanMaxExperts - 1) / kNTilePlanMaxExperts;
    const auto slice_begin = [&](int s) {
        return static_cast<int>(static_cast<int64_t>(num_ops) * s / n_slices);
    };

    // Active and prepack extents of the whole call, read from params[0]
    // the way `build_prepack_params` reads them.
    const bool opt_in = !params.empty() && params[0].active_matmul > 0;
    const int active
            = opt_in ? static_cast<int>(params[0].active_matmul) : num_ops;
    const int warm_end = (opt_in && params[0].total_matmul > 0)
            ? static_cast<int>(params[0].total_matmul)
            : active;

    std::vector<char> runs(static_cast<size_t>(n_slices), 0);
    int anchor = -1;
    for (int s = 0; s < n_slices; ++s) {
        const int e = slice_begin(s + 1);
        for (int i = slice_begin(s); i < e && !runs[s]; ++i) {
            runs[s] = M[i] > 0;
        }
        if (runs[s] && anchor < 0) anchor = s;
    }
    // With no active expert at all, slice 0 still runs so the call warms.
    if (anchor < 0) anchor = 0;
    runs[anchor] = 1;

    const size_t wei_bound = std::min(
            {weight.size(), K.size(), N.size(), ldb.size(), transB.size()});
    std::vector<int> warm_only;
    for (int s = 0; s < n_slices; ++s) {
        if (runs[s]) continue;
        const int e = std::min(slice_begin(s + 1), warm_end);
        for (int i = slice_begin(s); i < e; ++i) {
            warm_only.push_back(i);
        }
    }
    for (int i = num_ops; i < warm_end; ++i) {
        warm_only.push_back(i);
    }
    warm_only.erase(
            std::remove_if(warm_only.begin(), warm_only.end(),
                    [&](int i) { return static_cast<size_t>(i) >= wei_bound; }),
            warm_only.end());
    std::vector<int> warm_only_params;
    for (const int i : warm_only) {
        if (static_cast<size_t>(i) < params.size()) {
            warm_only_params.push_back(i);
        }
    }

    static const bool s_log = apilog_info_enabled();
    if (s_log) {
        int n_run = 0;
        for (const char r : runs) {
            n_run += r ? 1 : 0;
        }
        apilog_info("[GRP_MATMUL.PLAN.SLICES] num_ops=", num_ops,
                " plan_capacity=", kNTilePlanMaxExperts, " slices=", n_slices,
                " run=", n_run, " warm_only=", warm_only.size());
    }

    const std::vector<int> none;
    const char *last_mode = nullptr;
    for (int s = 0; s < n_slices; ++s) {
        if (!runs[s]) continue;
        const int b = slice_begin(s);
        const int e = slice_begin(s + 1);
        const bool is_anchor = (s == anchor);
        const std::vector<int> &w_extra = is_anchor ? warm_only : none;
        const std::vector<int> &p_extra = is_anchor ? warm_only_params : none;

        std::vector<int> M_c(M.begin() + b, M.begin() + e);
        std::vector<char> layout_c = slice_experts(layout, b, e, none, 'r');
        std::vector<bool> transA_c = slice_experts(transA, b, e, none, false);
        std::vector<float> alpha_c = slice_experts(alpha, b, e, none, 1.0f);
        std::vector<const void *> src_c
                = slice_experts<const void *>(src, b, e, none, nullptr);
        std::vector<int> lda_c = slice_experts(lda, b, e, none, 0);
        std::vector<const void *> bias_c
                = slice_experts<const void *>(bias, b, e, none, nullptr);
        std::vector<float> beta_c = slice_experts(beta, b, e, none, 0.0f);
        std::vector<void *> dst_c
                = slice_experts<void *>(dst, b, e, none, nullptr);
        std::vector<int> ldc_c = slice_experts(ldc, b, e, none, 0);

        std::vector<const void *> weight_c
                = slice_experts<const void *>(weight, b, e, w_extra, nullptr);
        std::vector<int> K_c = slice_experts(K, b, e, w_extra, 0);
        std::vector<int> N_c = slice_experts(N, b, e, w_extra, 0);
        std::vector<int> ldb_c = slice_experts(ldb, b, e, w_extra, 0);
        std::vector<bool> transB_c
                = slice_experts(transB, b, e, w_extra, false);
        // Empty means "every weight is constant"; keep it that way.
        std::vector<bool> is_weights_const_c = is_weights_const.empty()
                ? std::vector<bool>()
                : slice_experts(is_weights_const, b, e, w_extra, true);
        std::vector<matmul_params> params_c
                = slice_experts(params, b, e, p_extra, matmul_params());

        // Re-express the active/total contract for the slice so its
        // prepack walks exactly its share of the call's range.
        const int span = e - b;
        const int own_active = opt_in ? std::clamp(active - b, 0, span) : span;
        const int own_warm = std::clamp(warm_end - b, 0, span);
        const int active_c = own_active > 0 ? own_active : span;
        const int total_c = std::max(active_c,
                w_extra.empty() ? own_warm
                                : span + static_cast<int>(w_extra.size()));
        if (!params_c.empty()) {
            params_c[0].active_matmul = static_cast<uint32_t>(active_c);
            params_c[0].total_matmul = static_cast<uint32_t>(total_c);
        }

        std::vector<void *> w4a8_c;
        if (w4a8_s8_weights_in != nullptr) {
            w4a8_c = slice_experts<void *>(
                    *w4a8_s8_weights_in, b, e, none, nullptr);
        }

        const char *mode = nullptr;
        n_tile_execute(layout_c, transA_c, transB_c, M_c, N_c, K_c, alpha_c,
                src_c, lda_c, weight_c, ldb_c, bias_c, beta_c, dst_c, ldc_c,
                is_weights_const_c, params_c, num_threads, fused_act, act_dtype,
                &mode, w4a8_s8_weights_in != nullptr ? &w4a8_c : nullptr,
                route);
        if (execution_path_is_error(mode)) {
            if (execution_path_out != nullptr) *execution_path_out = mode;
            return;
        }
        if (mode != nullptr) last_mode = mode;
    }
    if (execution_path_out != nullptr && last_mode != nullptr) {
        *execution_path_out = last_mode;
    }
}

} // namespace

// Drop every memoized f32 weight-scale view.  Mirrors the CK pack caches'
// `clear_*` hooks: this cache is pointer-keyed and process-wide, so heap
// address reuse across tests (or a weight rotation in a long-running
// server) would otherwise return a scale array built from a freed buffer.
// Call only in a quiescent window — a concurrent `n_tile_execute` may hold a
// `data()` pointer into an entry this erases.
void clear_weight_scale_f32_cache() {
    std::lock_guard<std::mutex> guard(g_wei_scale_f32_cache_mutex);
    g_wei_scale_f32_cache.clear();
}

// =====================================================================
// Section D — Public entry
// =====================================================================
//
// n_tile_execute is the single entry point exposed to the dispatcher.
// It only wires the inputs into a `GroupNTileContext`, asks the
// planner for a strategy + parameters, and dispatches to the matching
// executor.  All workload-specific knobs are concentrated in the
// planner (Section B); per-strategy execution lives in Section C.
//
// Adding a new dtype tuning (e.g. INT8): adjust the planner's tile
// constants / thread budgets / strategy thresholds — Sections C and D
// stay unchanged.
//
// fused_act:
//   none           → legacy N-tile only; the caller runs any gated
//                    activation as a separate pass afterward.
//   swiglu_oai_mul → N-tile + per-thread interleaved-pair epilogue.
//   (other values are treated as none; see n_tile_can_fuse_activation.)
// act_dtype:
//   Element type of the output buffer when fusing; unused when
//   fused_act == none.
void n_tile_execute(const std::vector<char> &layout,
        const std::vector<bool> &transA, const std::vector<bool> &transB,
        const std::vector<int> &M, const std::vector<int> &N,
        const std::vector<int> &K, const std::vector<float> &alpha,
        const std::vector<const void *> &src, const std::vector<int> &lda,
        const std::vector<const void *> &weight, const std::vector<int> &ldb,
        const std::vector<const void *> &bias, const std::vector<float> &beta,
        const std::vector<void *> &dst, const std::vector<int> &ldc,
        const std::vector<bool> &is_weights_const,
        std::vector<matmul_params> &params, int num_threads,
        grp_matmul_gated_act_t fused_act, data_type_t act_dtype,
        const char **execution_path_out,
        const std::vector<void *> *w4a8_s8_weights_in,
        const grp_matmul_call_route *route_in) {

    const int num_ops = static_cast<int>(M.size());
    if (num_ops == 0 || num_threads <= 0) return;
    // The dispatcher's verdicts for the layer; slices keep the parent's.
    grp_matmul_call_route route_own;
    if (route_in == nullptr) {
        route_own.moe_family = grp_matmul_auto_algo3_family(M, N, K, params);
    }
    const grp_matmul_call_route &route
            = route_in != nullptr ? *route_in : route_own;
    const grp_matmul_algo3_family moe_family = route.moe_family;
    const bool ck_inplace_licence = route.ck_inplace_licence;
    int32_t ck_weight_cache_mode = route.ck_weight_cache_mode;
    // Slices keep an ALGO-3 MoE call on the custom kernel past the planner's
    // capacity, and weights only the kernel can read; any other call takes
    // the planner's capacity guard.
    const bool auto_algo3_moe = moe_family != grp_matmul_algo3_family::none;
    if (num_ops > kNTilePlanMaxExperts
            && (auto_algo3_moe || has_ck_only_weight(weight, M, params))) {
        n_tile_slices_execute(layout, transA, transB, M, N, K, alpha, src, lda,
                weight, ldb, bias, beta, dst, ldc, is_weights_const, params,
                num_threads, fused_act, act_dtype, execution_path_out,
                w4a8_s8_weights_in, &route);
        return;
    }

    // Engage the per-thread fused epilogue only for activations whose
    // interleaved layout puts complete (g, u) pairs on every thread's
    // tile.  Today:
    //   * `swiglu_oai_mul` — caller-side interleaved input.
    //   * `silu_and_mul`   — split-halves input; prepack permutes
    //     source columns so the CK pack arena physically matches the
    //     swiglu_oai_mul layout, and the in-register epilogue applies
    //     via `silu_and_mul_store_pair`.
    //   * `gelu_and_mul`   — same prepack-permuted layout as silu;
    //     the in-register epilogue applies via
    //     `gelu_and_mul_store_pair` (gelu_tanh polynomial form,
    //     within BF16 tolerance of the reference's gelu_erf).
    // Everything else falls through the legacy path (separate post-pass
    // activation over the wide [M, N] arena).
    const bool fused_epilogue
            = (fused_act == grp_matmul_gated_act_t::swiglu_oai_mul)
            || (fused_act == grp_matmul_gated_act_t::silu_and_mul)
            || (fused_act == grp_matmul_gated_act_t::gelu_and_mul);

    // First ACTIVE expert.  Both the caller-layout inference below and the
    // element widths that drive every pointer offset in `execute_tile` must read
    // from an expert that actually runs: an inactive slot is a padding
    // placeholder whose stride is arbitrary and whose dtypes were never
    // filled in (`size_of(none)` is 0).
    size_t rep = 0;
    for (size_t i = 0; i < params.size(); ++i) {
        if (i < M.size() && M[i] > 0) {
            rep = i;
            break;
        }
    }

    // Tight-dst detection for the fused-epilogue path.  Caller's dst is
    // a tight [M, I]-layout buffer when ldc < N (the activation halves
    // N, so I = N/2).  Inferred from the first ACTIVE expert, not slot 0:
    // inactive slots are padding placeholders whose stride is arbitrary,
    // and the caller-boundary uniformity check deliberately ignores them,
    // so a placeholder could classify a uniformly wide active set as tight
    // or the reverse.  `rep` is the same representative the element widths
    // use.  The symmetric uniform-layout guard below re-verifies that every
    // other ACTIVE expert agrees with this inference.
    const bool tight_fused_epilogue = fused_epilogue && rep < ldc.size()
            && rep < N.size() && ldc[rep] < N[rep];
    // Always-on SYMMETRIC uniform-layout guard (defense-in-depth).
    //
    // The caller boundary (`validate_group_matmul_direct_inputs`)
    // rejects mixed tight/wide callers, but `n_tile_execute` can also be
    // reached from the fused-MoE executor and future internal paths,
    // so re-verify here.  Two failure modes must be caught:
    //
    //   1. tight_fused_epilogue == true (inferred from ldc[0] < N[0])
    //      AND some later active expert has ldc[e] >= N[e]:
    //      the executors' tight path writes N/2 cols at each expert's
    //      stride; that wide expert's second half is left untouched
    //      — silent wrong result downstream.
    //
    //   2. tight_fused_epilogue == false (inferred wide from ldc[0]
    //      >= N[0]) AND some later active expert has ldc[e] < N[e]:
    //      the wide path writes N cols at each expert's stride; that
    //      tight expert has rows of physical length ldc[e] < N, so
    //      writing N cols overruns the next row — OOB / memory
    //      corruption.
    //
    // Check both directions: every active expert's local tight/wide
    // classification must match the global one inferred from ldc[0].
    // Refusal is the only memory-safe release-mode reaction; we log
    // loudly via apilog_error so the (should-never-happen-in-practice)
    // reach gets a filable signal rather than an unexplained crash /
    // corruption downstream.  The gate is `fused_epilogue` (not the
    // narrower `tight_fused_epilogue`) so the wide-inferred case in
    // failure mode (2) is also caught.
    //
    // These logs are unconditional.  They used to be gated on a cached
    // `apilog_error_enabled()` probe to skip the variadic formatting, but
    // an abort-class event that leaves the caller's dst untouched must
    // not be silent at the default log level — the saved formatting is a
    // few cycles on a path that then refuses to run at all.
    if (fused_epilogue) {
        for (int e = 0; e < num_ops; ++e) {
            if (M[e] <= 0) continue;
            const bool e_is_tight = (ldc[e] < N[e]);
            if (e_is_tight != tight_fused_epilogue) {
                apilog_error(
                        "[n_tile_execute] mixed tight/wide ldc across experts "
                        "at e=",
                        e, " (ldc[e]=", ldc[e], ", N[e]=", N[e],
                        ", local=", (e_is_tight ? "tight" : "wide"),
                        ")"
                        "; layout inferred ",
                        (tight_fused_epilogue ? "tight" : "wide"),
                        " from ldc[0]=", ldc[0], " vs N[0]=", N[0],
                        ".  Refusing to run — the caller-boundary "
                        "validator "
                        "should have rejected this combination upstream.  "
                        "The "
                        "caller's dst buffer(s) are unmodified by this "
                        "call.");
                if (execution_path_out != nullptr) {
                    *execution_path_out = kGrpNTileErrUndefinedDst;
                }
                return;
            }
            // Tight-path divisibility precondition: the executors store
            // exactly N/2 activated cols per row, so N must be even and
            // ldc must equal N/2 (any larger stride would leave gaps; any
            // smaller would overrun).  Skipped on the wide path where ldc
            // simply needs to be >= N (validator-checked upstream).
            if (e_is_tight && (ldc[e] != N[e] / 2 || (N[e] % 2) != 0)) {
                apilog_error("[n_tile_execute] tight expert e=", e,
                        " violates the "
                        "tight-arena stride contract: ldc[e]=",
                        ldc[e], " must equal N[e]/2=", (N[e] / 2),
                        " and N[e]=", N[e], " must be even.  Refusing to run.");
                if (execution_path_out != nullptr) {
                    *execution_path_out = kGrpNTileErrUndefinedDst;
                }
                return;
            }
        }
    }

    const matmul_algo_t algo = resolve_matmul_backend();
    // The backends group matmul runs take any column split.
    int nr_align = 1;

    const size_t wei_elem = size_of(params[rep].dtypes.wei);
    const size_t dst_elem = size_of(params[rep].dtypes.dst);
    // `bias_elem` is used by execute_tile() to offset a non-null bias pointer
    // by col_start.  When the caller didn't declare a bias dtype
    // (`dtypes.bias == none`) the bias pointer is also null on every
    // expert, so `bias_elem` is never actually dereferenced — the
    // `sizeof(float)` fallback is just a safe non-zero placeholder that
    // keeps the arithmetic well-defined and doesn't produce a divide-
    // by-zero / shift-by-zero anywhere downstream.  A real bias dtype
    // overrides this with the correct element width.
    const size_t bias_elem = (params[rep].dtypes.bias != data_type_t::none)
            ? size_of(params[rep].dtypes.bias)
            : sizeof(float);

    // ── Custom microkernel opt-in (ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL, master
    //    knob, default ON; per-family sub-knobs _INT8 / _F16 cascade under it) ──
    //    Serves the BF16, DQ-INT8, and native FP16 microkernel families
    //    (resolve_variant picks the family from the dtype tuple).
    // Engage for both the non-fused path (act=none — plain matmul tile)
    // AND for the inline gated-act fused epilogue (act ∈
    // {swiglu_oai_mul, silu_and_mul, gelu_and_mul}).
    //
    // All three gated acts write the activated `[M, :I]` output at
    // stride `ldc = 2I` from a half-width pair-pack store helper.
    // swiglu_oai_mul uses the caller-supplied interleaved W13 directly;
    // silu_and_mul and gelu_and_mul re-interleave canonical split-
    // halves W13 at prepack time so the CK arena physically matches
    // the swiglu layout (silu and gelu share the same prepack
    // permutation; only the kernel-side activation math differs).
    //
    // What we pass to `prepare_for_call`:
    //   * act=none      when `fused_epilogue=false` (plain GEMM tile).
    //   * act=fused_act when `fused_epilogue=true`  (one of the three
    //                   gated kinds the CK dispatcher accepts;
    //                   refusal is logged by `prepare_for_call` and
    //                   the call falls back to standard backend).
    // `prepare_n_tile_custom_kernel` (group_matmul_parallel_common.hpp)
    // does the env check, dispatcher hand-off, and contract gating in
    // one helper shared with the fused-MoE Op1 executor.  When it
    // returns with `kctx.enabled = false` (env off, or dispatcher
    // refused — alpha != 1, beta != 0, non-bf16 dst, transA, +bias on
    // silu/gelu, etc.) we stay on the standard execute_expert_slice
    // path, with the tight split-halves fallback above forcing
    // Sequential routing for silu/gelu so the activation is applied
    // correctly.
    bool q4k_call = false;
    for (int i = 0; i < num_ops && i < static_cast<int>(params.size()); ++i) {
        if (M[i] > 0 && params[i].packing.ggml_type == 1) { q4k_call = true; }
    }
    // Wide swiglu keeps the s4 GEMM (the offset has nowhere else to go)
    // and applies the activation afterwards, instead of the in-register
    // epilogue that only fills the first half of a wide destination.
    const bool q4k_wide_swiglu = q4k_call && fused_epilogue
            && !tight_fused_epilogue
            && fused_act == grp_matmul_gated_act_t::swiglu_oai_mul;
    const grp_matmul_gated_act_t custom_act
            = (fused_epilogue && !q4k_wide_swiglu)
            ? fused_act
            : grp_matmul_gated_act_t::none;
    // DQ-INT8 discriminators derived from the call's params:
    //
    //   * `ck_dynamic_quant`     — taken from `params[0].dynamic_quant`.
    //                              MoE calls are homogeneous (every
    //                              firing expert shares the same quant
    //                              config), so `params[0]` is
    //                              representative.  The per-expert quant
    //                              SHAPE (per-token src, per-channel wei)
    //                              is independently validated for each
    //                              quant-bearing expert by
    //                              `n_tile_supported` before we reach
    //                              here; there is no separate
    //                              flag-uniformity gate — the dispatcher
    //                              relies on the orchestrator building
    //                              uniform calls.
    //   * `ck_compute_dtype`     — taken DIRECTLY from
    //                              `params[0].dtypes.compute` (`s8` for
    //                              symmetric, `u8` for asymmetric).  This
    //                              MUST be the same field the runtime
    //                              hoist (`reorder_quantization_wrapper`)
    //                              keys its `needs_zp = (compute == u8)`
    //                              decision off — otherwise the variant
    //                              the SYM/ASYM microkernel is selected
    //                              for can disagree with the byte stream
    //                              the hoist actually produces.
    //
    //                              Previously this derived the flavour
    //                              from `src_zp.buff != nullptr`, which is
    //                              WRONG for dynamic quant: `src_zp` is an
    //                              OUTPUT the hoist allocates, so a
    //                              dynamic-asymmetric caller (compute=u8)
    //                              leaves `src_zp.buff == nullptr` at this
    //                              point and the resolver mis-selected the
    //                              SYM kernel.  The SYM kernel then ran its
    //                              hard-coded `XOR 0x80` + `128×sum_wei`
    //                              recentering on u8 asymmetric bytes while
    //                              ignoring `src_zp` — producing systematic
    //                              garbage for every asym DQ-INT8 call.
    //                              The gtest helper hardcodes
    //                              `dtypes.compute = s8`, so the symmetric
    //                              path stayed consistent and the bug was
    //                              invisible to the suite.
    // Representative expert for the call-level quant-mode classification.
    // MoE calls are homogeneous across FIRING experts, but the grouped /
    // per-expert fallback DQ-INT8 pre-pass rewrites ONLY active experts to
    // `src=s8` + cleared `dynamic_quant` + per-token `src_scale`; an
    // INACTIVE expert (M==0) keeps its pre-quant bf16/f32 dtype and null
    // src_scale.  Reading `params[0]` blindly would therefore misclassify
    // the whole call to the wrong dtype / quant mode whenever expert 0
    // routed no tokens (common in MoE decode).  Classify from the FIRST
    // ACTIVE expert instead; fall back to 0 when every expert is inactive
    // (no compute, so the classification is irrelevant).  `rep` is shared
    // with the wei/dst/bias element widths above, so the dtype classification
    // and the pointer arithmetic always describe the same expert.
    bool ck_dynamic_quant = false;
    data_type_t ck_compute_dtype = data_type_t::none;
    if (!params.empty() && params[rep].dynamic_quant) {
        ck_dynamic_quant = true;
        ck_compute_dtype = params[rep].dtypes.compute;
    } else if (!params.empty()
            && (params[rep].dtypes.src == data_type_t::s8
                    || params[rep].dtypes.src == data_type_t::u8)
            && params[rep].quant_params.src_scale.buff != nullptr) {
        // Grouped pre-quant (ZENDNNL_ENABLE_GROUP_DQ): the group_dynamic_quant
        // pre-pass already quantized the src to s8 and CLEARED dynamic_quant,
        // but left a per-token src_scale.  This is still a DQ-INT8 call — keep
        // `ck_dynamic_quant=false` (no runtime hoist needed; src is already
        // s8) but propagate the compute dtype so `resolve_variant` selects the
        // sym/asym CK int8 variant instead of falling back to AOCL.
        ck_compute_dtype = (params[rep].dtypes.src == data_type_t::u8)
                ? data_type_t::u8
                : params[rep].dtypes.compute;
    }
    // Per-expert packed-format flags. `mem_format_b == 'r'` marks a
    // pre-reordered weight and reorder_format identifies AOCL-DLP, native
    // BRGEMM, or the custom-kernel VNNI layout. Only the custom-kernel case may
    // be aliased directly; native/AOCL inputs need a validated conversion.
    // It is CK-ONLY: any standard/AOCL fallback would read the packed bytes as
    // raw and silently corrupt results, so the no-CK guard below refuses it.
    // AOCL-blocked provenance is separate: prepare_for_call unreorders it only
    // after CK validation, while standard fallback keeps this original pointer.
    std::vector<bool> weights_prepacked(static_cast<size_t>(num_ops), false);
    std::vector<bool> weights_aocl_prepacked(
            static_cast<size_t>(num_ops), false);
    std::vector<bool> weights_native_prepacked(
            static_cast<size_t>(num_ops), false);
    std::vector<bool> weights_aocl_sym_prepacked(
            static_cast<size_t>(num_ops), false);
    bool any_ck_prepacked_b = false;
    bool any_aocl_prepacked_b = false;
    bool any_native_prepacked_b = false;
    bool any_q4k = false;
    bool any_unsupported_prepacked_b = false;
    int caller_prepacked_pack_nr = 0;
    for (int i = 0; i < num_ops; ++i) {
        if (M[i] <= 0 || static_cast<size_t>(i) >= params.size()
                || params[i].mem_format_b != 'r') {
            continue;
        }
        if (is_custom_kernel_prepacked_weight(params[i])) {
            const bool split_halves_tag
                    = is_split_halves_custom_kernel_prepacked_weight(params[i]);
            const bool split_halves_execution
                    = custom_act == grp_matmul_gated_act_t::silu_and_mul
                    || custom_act == grp_matmul_gated_act_t::gelu_and_mul;
            if (split_halves_tag != split_halves_execution) {
                any_unsupported_prepacked_b = true;
                continue;
            }
            const int tag_nr = custom_kernel::plan_pack_nr(K[i], N[i]);
            if (caller_prepacked_pack_nr != 0
                    && caller_prepacked_pack_nr != tag_nr) {
                any_unsupported_prepacked_b = true;
                continue;
            }
            caller_prepacked_pack_nr = tag_nr;
            weights_prepacked[i] = true;
            any_ck_prepacked_b = true;
        } else if (is_aocl_prepacked_weight(params[i])) {
            // Do not unreorder here. The CK dispatcher performs it only after
            // every CK contract check succeeds; standard fallbacks continue
            // to consume this original blocked pointer. Scalar prepack
            // currently marks AOCL layout through mem_format_b='r' alone;
            // explicit moe_custom_kernel provenance was handled above.
            weights_aocl_prepacked[i] = true;
            const auto &p = params[static_cast<size_t>(i)];
            const size_t src_scale_count
                    = get_num_elements(p.quant_params.src_scale.dims);
            const auto &src_scale_dims = p.quant_params.src_scale.dims;
            const bool pending_dynamic_sym_scale = p.dynamic_quant
                    && p.dtypes.compute == data_type_t::s8
                    && p.quant_params.src_scale.buff == nullptr && M[i] == 1
                    && src_scale_dims.size() == 2 && src_scale_dims[0] == M[i]
                    && src_scale_dims[1] == 1
                    && (has_per_group_wei_scale(p.quant_params, N[i])
                            || has_per_channel_wei_scale(p.quant_params, N[i]));
            weights_aocl_sym_prepacked[i] = p.dtypes.wei == data_type_t::s8
                    && p.dtypes.compute == data_type_t::s8
                    && p.quant_params.src_zp.buff == nullptr
                    && (src_scale_selects_sym_quant(
                                p.quant_params, src_scale_count, M[i], N[i])
                            || pending_dynamic_sym_scale);
            any_aocl_prepacked_b = true;
        } else if (is_native_prepacked_weight(params[i])) {
            weights_native_prepacked[i] = true;
            any_native_prepacked_b = true;
        } else {
            any_unsupported_prepacked_b = true;
        }
    }

    // CK four-bit and Q8 execution use one group mode for the call. AOCL
    // symmetric inverses also need a group, but that describes the input image
    // rather than the CK execution layout and therefore travels separately.
    int ck_group_size = 0;
    int ck_w4_wei_scale_grp_stride = 0;
    int ck_w4_src_scale_groups = 1;
    bool ck_w4_scale_group_mismatch = false;
    int aocl_unreorder_group_size = 0;
    // One group mode is shared by the call. Use the Q8 pack only when
    // every active expert is that shape; a mixed call keeps the
    // per-group exclusion below and stays on AOCL.
    bool q8_uniform = false;
    if (q8_per_group_ck_expert(params[rep], K[rep], N[rep])) {
        q8_uniform = true;
        for (int i = 0; i < num_ops; ++i) {
            if (static_cast<size_t>(i) == rep || M[i] <= 0) continue;
            if (static_cast<size_t>(i) >= params.size()
                    || !q8_per_group_ck_expert(
                            params[static_cast<size_t>(i)], K[i], N[i])) {
                q8_uniform = false;
                break;
            }
        }
    }
    if (q8_uniform) ck_group_size = 32;

    bool ck_quant_metadata_uniform = true;
    if (custom_kernel::is_w4_weight(params[rep].dtypes.wei)) {
        const auto &ws = params[rep].quant_params.wei_scale;
        int64_t weight_groups = 0;
        int observed_src_groups = 0;
        if (ws.dims.size() == 2 && ws.dims[0] > 0 && K[rep] > 0) {
            weight_groups = ws.dims[0];
            if (K[rep] % weight_groups == 0) {
                ck_group_size = static_cast<int>(K[rep] / weight_groups);
            }
            ck_w4_wei_scale_grp_stride = static_cast<int>(ws.dims[1]);
        }
        // TODO: Carry a per-expert weight-scale group stride in CallContext.
        // Until then every active expert must share the representative
        // expert's effective K/G group size and N stride; otherwise the kernel
        // walks a different number or width of `{G, N}` scale rows.  A format
        // whose pack holds the scales (MXFP4) is exempt from the stride: the
        // pack copies each expert's at that expert's own stride.
        const auto *w4
                = custom_kernel::w4_format_entry(params[rep].dtypes.wei, ws.dt);
        const bool scales_in_pack
                = w4 != nullptr && custom_kernel::w4_scales_in_pack(w4->fmt);
        for (int i = 0; i < num_ops; ++i) {
            if (M[i] <= 0) continue;
            const auto &ss = params[i].quant_params.src_scale;
            const auto &ews = params[i].quant_params.wei_scale;
            if (ss.dims.size() != 2 || ss.dims[0] != M[i] || ss.dims[1] <= 0
                    || ews.dims.size() != 2 || ews.dims[0] <= 0
                    || (!scales_in_pack
                            && ews.dims[1] != ck_w4_wei_scale_grp_stride)
                    || K[i] <= 0 || (K[i] % ews.dims[0]) != 0
                    || (K[i] / ews.dims[0]) != ck_group_size) {
                ck_w4_scale_group_mismatch = true;
                break;
            }
            const int src_groups = static_cast<int>(ss.dims[1]);
            if (observed_src_groups == 0) {
                observed_src_groups = src_groups;
            } else if (observed_src_groups != src_groups) {
                ck_w4_scale_group_mismatch = true;
                break;
            }
            if (src_groups > 1 && src_groups != ews.dims[0]) {
                ck_w4_scale_group_mismatch = true;
                break;
            }
        }
        if (!ck_w4_scale_group_mismatch && observed_src_groups > 0)
            ck_w4_src_scale_groups = observed_src_groups;
    }
    // An MXFP4 or NVFP4 pack stores the scales, so it reads the caller's raw
    // one-byte buffers, and NVFP4 also takes each expert's global; both stay
    // empty for every other call, which `prepare_for_call` then ignores.
    std::vector<const void *> ck_pack_scales;
    std::vector<int> ck_pack_scale_ld;
    grp_matmul_ck_pack_scales(params, rep, K, N, static_cast<size_t>(num_ops),
            ck_pack_scales, ck_pack_scale_ld);
    std::vector<float> ck_wei_globals;
    grp_matmul_ck_wei_globals(
            params, M, rep, static_cast<size_t>(num_ops), ck_wei_globals);

    bool have_aocl_sym_metadata = false;
    for (int i = 0; i < num_ops; ++i) {
        if (M[i] <= 0 || !weights_aocl_sym_prepacked[i]) continue;
        const int64_t group_size = sym_quant_group_size(
                params[static_cast<size_t>(i)].quant_params, M[i], N[i], K[i]);
        if (group_size <= 0
                || group_size > static_cast<int64_t>(
                           std::numeric_limits<int>::max())) {
            ck_quant_metadata_uniform = false;
            break;
        }
        if (!have_aocl_sym_metadata) {
            aocl_unreorder_group_size = static_cast<int>(group_size);
            have_aocl_sym_metadata = true;
        } else if (aocl_unreorder_group_size != group_size) {
            ck_quant_metadata_uniform = false;
            break;
        }
    }

    custom_kernel::CallContext kctx;
    if (ck_weight_cache_mode < 0) {
        ck_weight_cache_mode = matmul_config_t::instance().get_weight_cache();
        for (int i = 0; i < num_ops; ++i) {
            if (M[i] <= 0 || static_cast<size_t>(i) >= params.size()) continue;
            ck_weight_cache_mode = std::min(
                    ck_weight_cache_mode, params[i].weight_cache_type);
        }
    }
    // All four dtypes come from `rep`, the first ACTIVE expert.  Mixing
    // `params[rep]` for src with `params[0]` for wei/dst/bias let a padded
    // call (`M[0] == 0`, placeholder dtypes in slot 0) hand the resolver a
    // tuple that describes no real expert: CK then declines while the tile
    // executor has already committed to the active expert's metadata, so the
    // call drops to the AOCL fallback for no reason.  Slot 0 is only a valid
    // source when it happens to be active, which is exactly what `rep`
    // already encodes.
    // A wide fused epilogue never runs the kernel (see `use_custom` below),
    // so its packs must leave the raw weight in place for the fallback.
    // Under AUTO mixed in-place mode the AOCL prompt reorder is the one
    // layout that may rewrite a weight, so the pack stays out-of-place
    // unless the dispatcher licensed this call (`ck_inplace_licence`), whose
    // weights no AOCL reorder rewrites.
    std::vector<size_t> ck_wei_caps(static_cast<size_t>(num_ops), 0);
    for (int i = 0; i < num_ops && static_cast<size_t>(i) < params.size();
            ++i) {
        ck_wei_caps[static_cast<size_t>(i)]
                = params[static_cast<size_t>(i)].wei_buffer_capacity_bytes;
    }
    const bool q8_ck_inplace = q8_uniform && ck_quant_metadata_uniform;
    // A {G, N} s8 weight that is not group-32 is an AOCL shape. Preparing
    // it here can write a full-K pack into the caller's buffer before the
    // per-group guard below drops the call off the custom kernel.
    // Uniform Q8 never enters this scan.
    bool grouped_s8_not_q8 = false;
    if (!q8_uniform) {
        for (int i = 0; i < num_ops; ++i) {
            if (M[i] <= 0 || static_cast<size_t>(i) >= params.size()) continue;
            const auto &p = params[static_cast<size_t>(i)];
            const auto &ws = p.quant_params.wei_scale;
            if (p.dtypes.wei != data_type_t::s8 || ws.dims.size() != 2
                    || ws.dims[0] <= 1)
                continue;
            if (!q8_per_group_ck_expert(p, K[i], N[i])) {
                grouped_s8_not_q8 = true;
                break;
            }
        }
    }
    if (!ck_w4_scale_group_mismatch && !grouped_s8_not_q8
            && ck_quant_metadata_uniform
            && group_matmul_custom_kernel_candidate(params, M, N, custom_act)) {
        // An AOCL inverse can still decline after an earlier raw expert was
        // prepared. Keep every raw weight out-of-place in mixed AOCL calls so
        // the full-N fallback always sees its original bytes.
        prepare_n_tile_custom_kernel(custom_act,
                /*src_dtype=*/params[rep].dtypes.src,
                /*wei_dtype=*/params[rep].dtypes.wei,
                /*dst_dtype=*/params[rep].dtypes.dst, act_dtype,
                /*bias_dtype=*/params[rep].dtypes.bias, transA, transB, M, N, K,
                ldb, alpha, beta, weight, is_weights_const, kctx,
                ck_dynamic_quant, ck_compute_dtype, weights_prepacked,
                ck_group_size, ck_w4_wei_scale_grp_stride,
                weights_aocl_prepacked, num_threads, ck_weight_cache_mode,
                /*allow_in_place=*/(!fused_epilogue || tight_fused_epilogue)
                        && !any_aocl_prepacked_b && !any_native_prepacked_b
                        && (q8_ck_inplace || ck_inplace_licence
                                || !is_grp_auto_mixed_inplace_active()),
                ck_wei_caps, ck_w4_src_scale_groups, weights_aocl_sym_prepacked,
                aocl_unreorder_group_size, ck_pack_scales, ck_pack_scale_ld,
                weights_native_prepacked, caller_prepacked_pack_nr,
                params[rep].quant_params.wei_scale.dt, ck_wei_globals);
    }
    custom_kernel::Bf16DecodeRoute qwen_bf16_route
            = custom_kernel::Bf16DecodeRoute::none;
    if (kctx.enabled && M.size() == 1
            && (K[0] == 2048 || K[0] == 4096 || K[0] == 12288)) {
        qwen_bf16_route = custom_kernel::apply_bf16_decode_policy(
                kctx, custom_act, M, N, K);
    }
    // A buffer an in-place pack (WEIGHT_CACHE=2) rewrote is CK-only in the
    // same way, though still marked 'n'.  `prepare_for_call` serves it
    // through the pack cache, which knows its layout, so it is not aliased.
    // Read after the engage: a refused `prepare_for_call` may already have
    // rewritten some of this call's experts.
    const bool any_in_place_b
            = custom_kernel::any_weight_packed_in_place(weight, M);

    // ── DQ-INT8 scale-path decision (uniform across experts) ──────────
    // The microkernel reads src/wei scales as bf16 or f32 (converting on
    // load).  Decide ONCE how the hoist feeds them:
    //   * RAW passthrough (no pre-conversion) when interleave is off AND
    //     src/wei share a supported scale dtype (bf16 or f32).  This is
    //     the common non-interleaved path (swiglu_oai_mul / none) — the
    //     kernel converts bf16→f32 on load.  `scale_kind` = that dtype.
    //   * CONVERT+permute to f32 otherwise — silu/gelu interleave (the
    //     pack permutes weight columns; wei_scale must match and the
    //     kernel can't gather) OR a src/wei scale-dtype mismatch the
    //     single `scale_kind` can't express.  `scale_kind` = kF32.
    bool ck_scales_raw = false; // pass caller buffers straight through
    bool ck_scales_interleave = false; // silu/gelu split-halves permute
    // W4A8 shares the DQ-INT8 `scale_kind` contract; only the cost
    // differs, since its `{G, N}` scale permutes G rows, not one.
    const bool ck_int8_variant = custom_kernel::is_int8_variant(kctx.variant);
    const bool ck_w4_scale_variant
            = custom_kernel::is_w4a8_variant(kctx.variant);
    // MXFP4 keeps its weight scales in the pack (already permuted for
    // split-halves acts), so only the source scale reaches the kernel; its
    // weight-scale view is the caller's untouched f8_e8m0 buffer, unread.
    const bool ck_wei_scale_in_pack = ck_w4_scale_variant
            && custom_kernel::w4_scales_in_pack(
                    custom_kernel::w4_format_for_variant(kctx.variant));
    if (ck_int8_variant || ck_w4_scale_variant) {
        ck_scales_interleave
                = (kctx.act_kind == custom_kernel::ActivationKind::silu_and_mul)
                || (kctx.act_kind
                        == custom_kernel::ActivationKind::gelu_and_mul);
        const data_type_t sdt = params[rep].quant_params.src_scale.dt;
        const data_type_t wdt = params[rep].quant_params.wei_scale.dt;
        bool uniform_raw_scale_dt = quant_scale_dtype_supported(sdt)
                && (ck_wei_scale_in_pack || sdt == wdt);
        for (int e = 0; e < num_ops && uniform_raw_scale_dt; ++e) {
            if (M[e] <= 0) continue;
            const data_type_t expert_sdt = params[e].quant_params.src_scale.dt;
            const data_type_t expert_wdt = params[e].quant_params.wei_scale.dt;
            uniform_raw_scale_dt = quant_scale_dtype_supported(expert_sdt)
                    && (ck_wei_scale_in_pack || expert_sdt == expert_wdt)
                    && expert_sdt == sdt;
            // The s4 kernel reads wei_scale and the Q4_K offset with one
            // scale kind.  A raw view is safe only when the offset table
            // has that same dtype; otherwise both are widened to f32.
            if (uniform_raw_scale_dt && params[e].packing.ggml_type == 1
                    && params[e].quant_params.wei_zp.buff != nullptr
                    && params[e].quant_params.wei_zp.dt != sdt) {
                uniform_raw_scale_dt = false;
            }
        }
        // DA8W8 weights are constant and their per-channel scale is weight-tied.
        // When a framework stores that scale as BF16, convert/cache it once as
        // FP32 instead of making every INT8 CK tile widen the same BF16 scale
        // lanes in the epilogue.  `materialise_f32_wei_scale_cached` below owns
        // the cache; source scales are per-call/per-row and are materialised
        // into the hoist slot's small owned vector when this forces kF32.
        // The cache only holds const weights, so a non-const active expert
        // would pay the conversion on every call; keep raw BF16 then.  The
        // same holds when this call's cache mode is 0.
        bool active_weights_const = true;
        for (int e = 0; e < num_ops && active_weights_const; ++e) {
            if (M[e] > 0 && static_cast<size_t>(e) < is_weights_const.size()
                    && !is_weights_const[e])
                active_weights_const = false;
        }
        // A Q8_0 group scale is consumed once per 32 K values. Widening the
        // constant BF16 {G,N} table to F32 doubles its decode bandwidth and
        // cache/TLB footprint; let the ukernel widen the loaded 16-lane panel
        // instead. Per-channel DA8W8 keeps the cached F32 view because that
        // scale is reused across the whole K reduction.
        const bool force_bf16_wei_scale_f32 = ck_int8_variant
                && kctx.group_size != 32 && wdt == data_type_t::bf16
                && active_weights_const && ck_weight_cache_mode != 0;
        // W4A8 dense shapes benefit from widening the constant {G,N} BF16
        // weight scale once instead of widening the same lanes inside every
        // S4 microkernel call.  Set ZENDNNL_GRP_MATMUL_S4_BF16_SCALE_F32=0
        // to opt out for debugging.
        const bool force_s4_bf16_wei_scale_f32 = ck_w4_scale_variant
                && wdt == data_type_t::bf16 && active_weights_const
                && s4_bf16_scale_f32_enabled() && ck_weight_cache_mode != 0;
        const bool force_scale_f32
                = force_bf16_wei_scale_f32 || force_s4_bf16_wei_scale_f32;
        ck_scales_raw = !force_scale_f32
                && (!ck_scales_interleave || ck_wei_scale_in_pack)
                && uniform_raw_scale_dt;
        kctx.scale_kind = (ck_scales_raw && sdt == data_type_t::bf16)
                ? custom_kernel::ScaleKind::kBf16
                : custom_kernel::ScaleKind::kF32;
    }

    // Custom-kernel engagement guard for the wide swiglu path.
    //
    // Correctness: the custom swiglu ukernel writes only the COMPACTED
    // half-width activated result (cols [0, I) with stride ldc).  In
    // tight fused-epilogue mode (ldc == I) that matches the caller's
    // buffer exactly — every allocated column is filled.  In wide mode
    // (ldc == 2I, the caller owns a full [M, 2I] matmul buffer), the
    // second half of each row [I, 2I) is NEVER written by the custom
    // kernel, so it retains whatever bytes the caller's buffer held
    // before the call (zeros if memset, or stale data otherwise).
    //
    // That is a problem when a downstream stage reduces or otherwise
    // consumes cols [I, 2I): e.g. a caller chaining
    // `group_matmul_direct(gated_act=swiglu) + weighted_reduce` with
    // `moe_D = N[0] = 2I` would sum the untouched second half into its
    // weighted-reduce result, producing garbage.  The non-custom wide
    // path has subtly different but equally wrong semantics (it leaves
    // raw matmul FP32→BF16 bytes in the second half), so either way
    // that caller combination is not well-defined — but we choose NOT
    // to introduce the custom kernel into that code path so it keeps
    // using the existing (deterministic, if semantically wrong)
    // behavior.  Callers that need swiglu + postop correctness should
    // either (a) use fused_moe mode (postop D = N_down, second half
    // never read), or (b) use tight layout (no second half to worry
    // about).
    //
    // Tight layout is detected at the n_tile_execute entry point via
    // `tight_fused_epilogue = fused_epilogue && ldc[0] < N[0]`.
    // Per-group INT8 stays on AOCL, except uniform Q8_0. The four-bit
    // formats accept matching `{M,G}` source scales; a group-count mismatch
    // already skipped prepare above.
    const bool ck_w4_variant = custom_kernel::is_w4a8_variant(kctx.variant);
    bool ck_per_group = false;
    for (size_t i = 0; i < params.size() && !ck_per_group; ++i) {
        // `i >= M.size()` is a prepack-extras tail slot that never fires; the
        // old form fell through for those, so one tail entry carrying a
        // `{G, N}` scale disqualified the custom kernel for the whole call.
        if (i >= M.size() || M[i] <= 0) continue;
        if (q8_uniform || ck_w4_variant) continue;
        const auto &scale = params[i].quant_params.wei_scale;
        const bool per_group = scale.dims.size() == 2 && scale.dims[0] > 1;
        if (per_group) {
            ck_per_group = true;
            break;
        }
    }
    // Not const: a fused DQ-INT8 call may drop the whole call off the
    // custom kernel below if any active expert's int8 src hoist is not
    // CK-servable (see the fused-fallback guard before the OMP region).
    bool use_custom = kctx.enabled
            && (!fused_epilogue || tight_fused_epilogue || q4k_wide_swiglu)
            && !ck_per_group;

    // Log the two distinct "kctx.enabled but use_custom=false" paths so
    // the operator shows the downgrade root cause.  A silent kernel=
    // standard line would leave debuggers guessing whether the env is
    // off, the dispatcher refused, or the wide-swiglu guard fired.
    if ((kctx.enabled
                || (ck_w4_scale_group_mismatch
                        && get_grp_matmul_custom_kernel()))
            && !use_custom) {
        static const bool s_skip_log = apilog_info_enabled();
        if (s_skip_log) {
            apilog_info("[GRP_MATMUL.PLAN.SKIP_CUSTOM] reason=",
                    (ck_w4_scale_group_mismatch ? "w4_scale_layout_mismatch"
                                    : ck_per_group
                                    ? "per_group_quant_excluded"
                                    : "wide_swiglu_correctness_guard"),
                    ck_w4_scale_group_mismatch
                            ? " (four-bit source `{M,G}` and weight `{G,N}` "
                              "group counts must match, and INT4 experts "
                              "must currently share N)."
                            : ck_per_group
                            ? " (custom kernel consumes one source scale "
                              "per row, not one per K-group; CK is "
                              "disqualified for this call)."
                            : " (fused_epilogue=1 tight=0: custom writes "
                              "compacted [M,I] into caller's [M,2I] buffer,"
                              " leaving cols [I,2I) uninitialised; "
                              "downstream weighted_reduce on full 2I would "
                              "reduce"
                              " garbage).",
                    " FALLBACK to kernel=standard wide matmul + "
                    "separate activation pass.");
        }
    }

    // A reordered buffer explicitly owned by another backend is neither raw,
    // AOCL-blocked, nor CK-VNNI. No N-tile executor can interpret it safely.
    if (any_unsupported_prepacked_b) {
        apilog_error(
                "n_tile_execute: mem_format_b='r' carries unsupported explicit "
                "backend provenance; refusing to reinterpret packed bytes");
        if (execution_path_out != nullptr) {
            *execution_path_out = kGrpMatmulErrPrepackedNoCk;
        }
        return;
    }

    // ── CK-only-or-fail guard for caller CK-prepacked weights ─────────
    // A weight explicitly tagged `moe_custom_kernel` is already in CK VNNI
    // layout and is consumable ONLY by the custom kernel. AOCL-blocked weights
    // do not enter this guard: AOCL remains their safe fallback. If any active
    // expert is CK-prepacked but the custom kernel did NOT engage (CK env
    // off, unsupported shape/host, or the wide-swiglu guard above), the
    // standard executors below would read the packed bytes as a raw
    // weight and silently corrupt results.  Abort instead: skip compute
    // and signal failure to `group_matmul_direct` via the execution_path
    // sentinel (it returns status_t::failure on this value).
    //
    // A buffer an earlier in-place pack rewrote fails the same way, under
    // its own sentinel.  This happens when a later call on the same weights
    // is refused by the kernel (alpha, transA, bias dtype, non-const weight)
    // or does not run it (wide fused epilogue).
    //
    // Checked again after the DQ-INT8 fused fallback below, which can still
    // clear `use_custom`.
    const auto ck_only_weights_without_ck = [&]() {
        if (use_custom
                || (!any_ck_prepacked_b && !any_native_prepacked_b
                        && !any_in_place_b)) {
            return false;
        }
        if (any_ck_prepacked_b || any_native_prepacked_b) {
            apilog_error("n_tile_execute: mem_format_b='r' (",
                    any_native_prepacked_b ? "native BRGEMM" : "CK VNNI",
                    " weight) "
                    "but the custom kernel did not engage (kctx.enabled=",
                    kctx.enabled,
                    "); a prepacked weight has no safe non-CK "
                    "consumer. Failing the call. Enable the custom kernel "
                    "(ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL=1, ALGO 3, supported "
                    "shape) or pass the raw weight with mem_format_b='n'.");
        } else {
            apilog_error(
                    "n_tile_execute: an active expert's weight was packed in "
                    "place by an earlier custom-kernel call "
                    "(ZENDNNL_MATMUL_WEIGHT_CACHE=2), but the custom kernel "
                    "does not run for this call (kctx.enabled=",
                    kctx.enabled,
                    ").  The buffer no longer holds the raw weight.  Failing "
                    "the call.  Use ZENDNNL_MATMUL_WEIGHT_CACHE=1 for weights "
                    "that also feed calls the custom kernel cannot serve.");
        }
        if (execution_path_out != nullptr) {
            *execution_path_out = (any_ck_prepacked_b || any_native_prepacked_b)
                    ? kGrpMatmulErrPrepackedNoCk
                    : kGrpMatmulErrPackedInPlaceNoCk;
        }
        return true;
    };
    if (ck_only_weights_without_ck()) { return; }

    // AOCL-blocked bytes have a safe grouped fallback only when AOCL-DLP is
    // compiled in. Without AOCL, the generic fallback would hand blocked bytes
    // to the reference kernel as if they were raw and silently miscompute.
#if !ZENDNNL_DEPENDS_AOCLDLP
    if (any_aocl_prepacked_b && !use_custom) {
        apilog_error(
                "n_tile_execute: AOCL-blocked input cannot fall back because "
                "ZenDNNL was built without AOCL-DLP; refusing to reinterpret "
                "packed bytes");
        if (execution_path_out != nullptr) {
            *execution_path_out = kGrpMatmulErrPrepackedNoCk;
        }
        return;
    }
#endif
    // With AOCL-DLP available, execute every expert at full N through
    // Sequential, which hands the untouched blocked pointer to full-weight
    // AOCL. Never let a sliced N-tile executor reinterpret it as raw.
    bool force_aocl_prepacked_fallback = any_aocl_prepacked_b && !use_custom;
    if (force_aocl_prepacked_fallback) {
        apilog_info(
                "n_tile_execute: AOCL-blocked input reached ALGO 3 but CK "
                "preparation declined; routing to full-weight grouped AOCL "
                "fallback");
    }

    // Widen the per-thread N-slice floor to the custom kernel's pack_nr
    // when engaged (no-op otherwise).  Two `pair_aligned` regimes:
    //   * Wide fused epilogue (ldc ≥ N, non-custom): activation runs as
    //     a separate row-split pass AFTER the matmul OMP barrier, so
    //     per-thread column boundaries can be odd without corrupting
    //     swiglu pairs (activation reads whole rows).
    //   * Tight fused epilogue (ldc < N, non-custom): activation is
    //     fused into `execute_tile()` as per-thread scratch + OOP swiglu;
    //     the OOP writer packs at `col_start / 2`, so `col_start` MUST
    //     be even (pair-aligned) across all threads' splits.
    // When the custom kernel is engaged, `kctx.pack_nr` (32 or 64) is
    // already even, so pair-alignment is implicit regardless of layout.
    const bool tight_pair_align = tight_fused_epilogue && !use_custom;
    nr_align = n_tile_nr_align(nr_align, kctx,
            /*pair_aligned=*/tight_pair_align, /*ck_will_run=*/use_custom);

    // Generic ahead-of-time weight pre-pack for ALGO 3.  Warms both
    // the AOCL DLP reorder cache and (when BF16 + custom-kernel env
    // on) the BF16 custom-kernel pack cache, since n_tile_execute picks
    // between the two per call.  Idempotent across calls.  Under the
    // uniform-eager semantic, PREPACK=ON (the default) warms the
    // firing experts even when the framework hasn't opted into the
    // `total > active` contract — legacy callers see a one-time
    // first-iter serial reorder cost in exchange for warm caches on
    // every subsequent call.  Set `ZENDNNL_GRP_MATMUL_PREPACK=0` to
    // restore the strict pre-PR / lazy-only behaviour.
    //
    // Placed after `nr_align` is finalised (post `kctx` engagement) so
    // the AOCL DLP per-tile warmer can mirror `execute_tile()`'s
    // `aligned_n_split(N[e], stable, tid, nr_align)` exactly — the
    // per-tile cache key includes `n_tile` (= sliced N), which depends
    // on `nr_align`, so an early call (pre-kctx) would warm a key set
    // the runtime never queries when the dispatcher widens nr_align to
    // the custom kernel's pack_nr or the tight-pair-align floor.
    // Skip the ahead-of-time warm when any expert, idle ones included, is
    // already backend-packed (`mem_format_b='r'`).  CK-VNNI is consumed
    // directly and AOCL-blocked by the AOCL fallback or the validated CK
    // preparation, so a warm would build a cache entry from packed bytes or,
    // packing in place, rewrite them.
    if (std::none_of(params.begin(), params.end(),
                [](const matmul_params &p) { return p.mem_format_b == 'r'; })) {
        auto pp = group_matmul_prepack::build_prepack_params(weight, K, N, ldb,
                transB, is_weights_const, params, M,
                /*custom_kernel_env=*/use_custom,
                /*num_threads=*/num_threads,
                /*nr_align=*/nr_align, fused_act, act_dtype,
                /*transA=*/&transA, /*alpha=*/&alpha, /*beta=*/&beta,
                /*dynamic_quant=*/ck_dynamic_quant,
                /*compute_dtype=*/ck_compute_dtype);
        pp.ck_in_place = use_custom && kctx.pack_in_place;
        pp.route = &route;
        group_matmul_prepack::prepack_n_tile(pp);
    }

    // APILOG moved below after the plan is built so the log line can
    // surface both the env-selected and the auto-resolved N_ORDER
    // sub-mode (when env=0/auto) in one place.
    //
    // `execution_path_out` is also written after the plan is built (below)
    // so it reflects the strategy the planner actually picked.  The
    // Sequential strategy (picked when N is too small for a useful tile
    // split) calls execute_expert_slice directly and BYPASSES the custom
    // kernel entirely — so reporting `*_custom` in that case would
    // mislead profilers / benchdnn into thinking the microkernel ran
    // when it did not.  The post-plan labelling downgrades to
    // `flat_n_tile_sequential` in that case regardless of use_custom.

    scoped_active_levels guard(1);

    // Abort reason raised from inside the OMP region — a scratch alloc
    // failure, or one of the layout invariants that used to be an
    // assert and so was absent from the shipped build.  Read once after
    // the region exits so the caller gets a clear error instead of
    // silently-wrong output.  Zero-initialised; allocated here (and
    // passed into ctx by pointer) so the atomic lives at a stable
    // address across the parallel region.
    std::atomic<int> abort_code {kNTileAbortNone};

    // ── Hoisted dynamic-quant source reorder (per-expert, pre-OMP) ─────
    // For every active expert with `params[e].dynamic_quant == true`,
    // run `reorder_quantization_wrapper` here — ONCE, single-threaded
    // over experts but with the full thread team driving the internal
    // reorder kernel — and stash the resulting (S8 src, src_scale,
    // src_zp) tuple in `hoisted[e]`.  The per-tile OMP threads inside
    // `execute_tile()` then read from those shared buffers (read-only
    // across the team), avoiding both the caller-shared-buffer race
    // and the `num_threads × O(M × K)` duplicated reorder work that
    // would otherwise happen if each thread ran the wrapper inside
    // `execute_expert_slice`.
    //
    // `hoist_buffers` owns the malloc'd S8 / scale / zp buffers via
    // RAII; both vectors live on this function's stack for the entire
    // duration of the OMP region below, so the shared reads remain
    // valid.  When a slot stays `.valid = false` (no dynamic_quant on
    // that expert, or the wrapper short-circuited because the dtype
    // combo wasn't eligible), `execute_tile` and `execute_sequential` fall
    // back to the caller's original `src[e]` / `lda[e]`.
    //
    // Reached only when `n_tile_supported` accepted `dynamic_quant`,
    // which is paired with `m_tile_supported`'s row-local granularity
    // gate (`src_scale.dims[0] == M[i]`).  After both gates the only
    // surviving src granularity is per-token `{M[i], 1}` (including
    // the `M[i] == 1` decode case where dims are `{1, 1}` and the
    // hoist runs a single-row reorder).  Per-tensor on M > 1 inputs,
    // per-column, per-channel-on-src, and per-group `{M[i], G}` on K
    // (which `m_tile_supported` would accept but `n_tile_supported`
    // rejects) all route to ALGO 1 instead.
    // Rows in the weight-scale view: G for W4A8, 1 elsewhere.  Read
    // per-expert, since an inactive expert may carry no scale at all.
    const auto ck_src_scale_count = [&](int e) -> int {
        if (kctx.group_size == 32
                && custom_kernel::is_int8_variant(kctx.variant)) {
            return M[e] * (K[e] / 32);
        }
        if (custom_kernel::is_w4a8_variant(kctx.variant))
            return M[e] * std::max(kctx.src_scale_groups, 1);
        return M[e];
    };
    const auto ck_wei_scale_groups = [&](int e) -> int {
        if (kctx.group_size == 32
                && custom_kernel::is_int8_variant(kctx.variant)) {
            return K[e] / 32;
        }
        if (!custom_kernel::is_w4a8_variant(kctx.variant)) return 1;
        const auto &ws = params[e].quant_params.wei_scale;
        if (ws.dims.size() != 2 || ws.dims[0] <= 1) return 1;
        return static_cast<int>(ws.dims[0]);
    };

    std::vector<reorder_quant_buffers_t> hoist_buffers(num_ops);
    std::vector<HoistedSrcQuant> hoisted(num_ops);
    // Weight-scale view on the convert path: f32, permuted when the pack
    // permutes columns -- except a format whose pack holds its scales.
    const auto ck_converted_wei_scale_view = [&](int e) -> const void * {
        if (ck_wei_scale_in_pack) return params[e].quant_params.wei_scale.buff;
        return materialise_f32_wei_scale_cached(weight[e],
                params[e].quant_params.wei_scale.buff,
                params[e].quant_params.wei_scale.dt, N[e], ck_scales_interleave,
                is_weights_const[e],
                effective_weight_cache_type(params[e].weight_cache_type),
                hoisted[e].wei_scale_f32_owned, ck_wei_scale_groups(e));
    };
    bool any_hoist = false;
    for (int e = 0; e < num_ops; ++e) {
        if (M[e] <= 0) continue;

        // Grouped pre-quant fast path: the group_dynamic_quant pre-pass
        // already converted this expert's src to s8 (per-token src_scale,
        // dynamic_quant cleared).  No per-expert hoist is needed — point
        // `hoisted[e]` at the caller's s8 src + scale so `execute_tile`'s int8
        // path consumes it exactly like the runtime-hoisted case, and
        // materialise the CK scale views.  Gated on the int8 CK variant
        // having resolved (set below from the same s8-src + compute dtype).
        if (!params[e].dynamic_quant
                && (params[e].dtypes.src == data_type_t::s8
                        || params[e].dtypes.src == data_type_t::u8)
                && params[e].quant_params.src_scale.buff != nullptr
                && custom_kernel::needs_quantized_src_setup(kctx.variant)) {
            hoisted[e].valid = true;
            hoisted[e].src_ptr = src[e]; // already s8
            hoisted[e].lda = lda[e];
            hoisted[e].src_dtype = params[e].dtypes.src;
            hoisted[e].src_scale = params[e].quant_params.src_scale;
            hoisted[e].src_zp = params[e].quant_params.src_zp;
            const bool static_u8s8 = is_static_u8s8_quant_config(params[e]);
            const auto &wei_scale = params[e].quant_params.wei_scale;
            const bool wei_scale_per_tensor
                    = static_u8s8 && quant_param_is_per_tensor(wei_scale);
            hoisted[e].epilogue.src_quant_per_tensor = static_u8s8;
            hoisted[e].epilogue.wei_scale_per_tensor = wei_scale_per_tensor;
            if (static_u8s8) {
                hoisted[e].valid = static_u8s8_quant_supported(params[e], N[e])
                        && configure_static_int8_postops(
                                params[e], M[e], N[e], hoisted[e].epilogue);
            }
            if (static_u8s8 && params[e].dtypes.dst == data_type_t::u8) {
                hoisted[e].valid = hoisted[e].valid
                        && read_positive_per_tensor_scale(
                                params[e].quant_params.dst_scale,
                                hoisted[e].epilogue.dst_scale)
                        && read_u8_per_tensor_zero_point(
                                params[e].quant_params.dst_zp,
                                hoisted[e].epilogue.dst_zp);
            }
            any_hoist = true;
            if (ck_scales_raw) {
                hoisted[e].src_scale_view = hoisted[e].src_scale.buff;
                hoisted[e].wei_scale_view
                        = params[e].quant_params.wei_scale.buff;
            } else {
                if (hoisted[e].epilogue.src_quant_per_tensor) {
                    hoisted[e].valid = hoisted[e].valid
                            && read_positive_per_tensor_scale(
                                    hoisted[e].src_scale,
                                    hoisted[e].src_scale_f32_scalar);
                    hoisted[e].src_scale_view
                            = &hoisted[e].src_scale_f32_scalar;
                } else {
                    hoisted[e].src_scale_view = materialise_f32_scale(
                            hoisted[e].src_scale.buff, hoisted[e].src_scale.dt,
                            ck_src_scale_count(e),
                            hoisted[e].src_scale_f32_owned);
                }
                if (hoisted[e].epilogue.wei_scale_per_tensor) {
                    hoisted[e].valid = hoisted[e].valid
                            && read_positive_per_tensor_scale(
                                    params[e].quant_params.wei_scale,
                                    hoisted[e].wei_scale_f32_scalar);
                    hoisted[e].wei_scale_view
                            = &hoisted[e].wei_scale_f32_scalar;
                } else {
                    hoisted[e].wei_scale_view = ck_converted_wei_scale_view(e);
                }
            }
            hoisted[e].q4k_offset = params[e].packing.ggml_type == 1;
            if (hoisted[e].q4k_offset) {
                const auto &zp = params[e].quant_params.wei_zp;
                hoisted[e].wei_zp_view = ck_scales_raw
                        ? zp.buff
                        : materialise_f32_wei_scale_cached(weight[e], zp.buff,
                                  zp.dt, N[e], ck_scales_interleave,
                                  is_weights_const[e],
                                  effective_weight_cache_type(
                                          params[e].weight_cache_type),
                                  hoisted[e].wei_zp_f32_owned,
                                  ck_wei_scale_groups(e));
            }
            continue;
        }

        if (!params[e].dynamic_quant) continue;

        // Single-shot reorder: build a local `shadow` of `params[e]`
        // because the wrapper mutates its `matmul_params &` argument
        // (`dtypes.src`, `quant_params.src_scale.buff`, etc.).  We do
        // NOT want to touch the caller's shared `params[e]` — the per-
        // tile threads will copy from it independently and then layer
        // the hoisted state on top via `tile_params = params[e]`
        // followed by the `(*hoisted_src_quant)[e]` overrides.
        matmul_params shadow = params[e];
        const void *src_e = src[e];
        int reordered_lda = lda[e];
        size_t src_type_size = size_of(shadow.dtypes.src);
        matmul_batch_params_t bp;
        bp.Batch_A = 1;
        bp.Batch_B = 1;

        const status_t s = reorder_quantization_wrapper(src_e, lda[e],
                reordered_lda, src_type_size, shadow, bp, transA[e], M[e], K[e],
                num_threads, hoist_buffers[e]);

        if (s != status_t::success) {
            // Validation failure (bad dims, missing required buf for an
            // asymmetric u8 quant, etc.).  Without a usable hoisted src
            // we cannot proceed — the per-thread wrapper inside
            // `execute_expert_slice` would either fail the same way or
            // race on caller buffers.  Surface the error and abort the
            // call; the caller's dst is left untouched (no OMP work has
            // started yet).
            apilog_error(
                    "[n_tile_execute] hoisted dynamic-quant source reorder "
                    "failed "
                    "for expert ",
                    e,
                    " — aborting call; caller's dst is "
                    "untouched.  See preceding `reorder_quantization_wrapper` "
                    "error for the granularity / dtype mismatch.");
            if (execution_path_out != nullptr) {
                *execution_path_out = kGrpNTileErrUndefinedDst;
            }
            return;
        }

        // `reorder_quantization_wrapper` returns success without doing
        // anything when the dtype combo isn't eligible (e.g. caller set
        // `dynamic_quant=true` but `dtypes.wei != s8`).  Detect the
        // no-op case via the unchanged src dtype and leave the slot
        // invalid; `execute_tile` will fall through to the caller's bf16/f32
        // src and the per-thread wrapper will short-circuit identically.
        if (shadow.dtypes.src != params[e].dtypes.src) {
            hoisted[e].valid = true;
            hoisted[e].src_ptr = src_e;
            hoisted[e].lda = reordered_lda;
            hoisted[e].src_dtype = shadow.dtypes.src;
            hoisted[e].src_scale = shadow.quant_params.src_scale;
            hoisted[e].src_zp = shadow.quant_params.src_zp;
            any_hoist = true;

            // DQ-INT8 scale views (decision computed once above).  RAW path:
            // hand the kernel the caller's scale buffers unchanged (it
            // converts bf16→f32 on load) — zero pre-conversion, the common
            // non-interleaved case.  CONVERT path: materialise f32 (and apply the
            // silu/gelu interleave permutation to wei_scale) since the kernel
            // can't gather the permuted columns / express a mixed dtype.  A
            // null view routes the expert back to AOCL in `execute_tile`.
            if (custom_kernel::needs_quantized_src_setup(kctx.variant)) {
                if (ck_scales_raw) {
                    hoisted[e].src_scale_view = hoisted[e].src_scale.buff;
                    hoisted[e].wei_scale_view
                            = params[e].quant_params.wei_scale.buff;
                } else {
                    hoisted[e].src_scale_view = materialise_f32_scale(
                            hoisted[e].src_scale.buff, hoisted[e].src_scale.dt,
                            ck_src_scale_count(e),
                            hoisted[e].src_scale_f32_owned);
                    hoisted[e].wei_scale_view = ck_converted_wei_scale_view(e);
                }
            }
            hoisted[e].q4k_offset = params[e].packing.ggml_type == 1;
            if (hoisted[e].q4k_offset) {
                const auto &zp = params[e].quant_params.wei_zp;
                hoisted[e].wei_zp_view = ck_scales_raw
                        ? zp.buff
                        : materialise_f32_wei_scale_cached(weight[e], zp.buff,
                                  zp.dt, N[e], ck_scales_interleave,
                                  is_weights_const[e],
                                  effective_weight_cache_type(
                                          params[e].weight_cache_type),
                                  hoisted[e].wei_zp_f32_owned,
                                  ck_wei_scale_groups(e));
            }
        }
    }

    // A format whose kernel seeds each group from its rows' source sums gets
    // them here, once, for a large call (`src_group_sums.hpp`).
    if (use_custom && custom_kernel::is_w4a8_variant(kctx.variant)
            && custom_kernel::w4_needs_src_group_sums(
                    custom_kernel::w4_format_for_variant(kctx.variant))
            && kctx.group_size > 0) {
        std::vector<SrcGroupSumsJob> jobs;
        std::vector<int> job_expert;
        for (int e = 0; e < num_ops; ++e) {
            HoistedSrcQuant &h = hoisted[e];
            if (M[e] <= 0 || !h.valid || h.src_ptr == nullptr) continue;
            jobs.push_back({static_cast<const uint8_t *>(h.src_ptr), h.lda,
                    M[e], K[e], &h.src_group_sums_owned});
            job_expert.push_back(e);
        }
        if (hoist_src_group_sums(jobs, kctx.group_size, num_threads)) {
            for (const int e : job_expert)
                hoisted[e].src_group_sums
                        = hoisted[e].src_group_sums_owned.data();
        }
    }

    // B.1 hardening — when the int8 CK is engaged but the hoist did
    // not produce a valid s8/u8 buffer for an active expert (rare,
    // e.g. caller passed `dynamic_quant=true` with `dtypes.wei != s8`
    // so the wrapper short-circuited as a no-op), `execute_tile` will
    // fall the per-tile dispatch back to the AOCL path.  Surface a
    // single per-call apilog warn so the operator can see why the
    // CK did not run on these experts; the OMP region itself stays
    // log-silent in the hot path.
    if (use_custom && custom_kernel::needs_quantized_src_setup(kctx.variant)) {
        static const bool s_int8_bad_hoist_warn = apilog_info_enabled();
        if (s_int8_bad_hoist_warn) {
            int n_bad_hoist = 0;
            for (int e = 0; e < num_ops; ++e) {
                if (M[e] <= 0) continue;
                // Both routes into `hoisted[e]` are in scope: the runtime
                // dynamic-quant reorder, and the pre-quantized s8 source
                // that only points `hoisted[e]` at the caller's buffers.
                // Filtering on dynamic_quant alone would make a failed
                // pre-quant hoist silent.
                const bool expected_hoist = params[e].dynamic_quant
                        || ((params[e].dtypes.src == data_type_t::s8
                                    || params[e].dtypes.src == data_type_t::u8)
                                && params[e].quant_params.src_scale.buff
                                        != nullptr);
                if (!expected_hoist) continue;
                if (!hoisted[e].valid) ++n_bad_hoist;
            }
            if (n_bad_hoist > 0) {
                apilog_info("[GRP_MATMUL.CK INT8 BAD HOIST] n_tile_execute: ",
                        n_bad_hoist, "/", num_ops,
                        " active expert(s) failed int8 src hoist; "
                        "those experts fall back to AOCL DLP sym_quant for "
                        "this call.  CK kept engaged for the remaining "
                        "experts. "
                        "Common causes: caller set dynamic_quant=true but "
                        "dtypes.wei != s8; or a pre-quantized s8 src whose "
                        "int8 CK variant did not resolve.");
            }
        }
    }

    // ── Fused DQ-INT8 hoist-failure safety: drop the whole call off CK ──
    // execute_tile() routes a DQ-INT8 tile to the AOCL fallback whenever its
    // hoisted src / scale views are not CK-servable (same predicate:
    // ck_int8_tile_dispatches).  On a FUSED call a `use_custom` route is
    // always the TIGHT case (use_custom = enabled && (!fused || tight)),
    // and that AOCL fallback tile is plain matmul: it produces raw
    // (gate, up) columns with NO activation AND writes N cols into a dst
    // sized for N/2 — corruption, since no CK executor applies the
    // activation for a use_custom call (the barrier-free pools run no
    // post-pass; the barrier-capable ones gate apply_swiglu_oai on
    // !use_custom).  There is no safe per-expert recovery inside a
    // use_custom call, so if ANY active expert would fall back, drop the
    // WHOLE call to the non-custom path: with use_custom=false the
    // planner sets `plan.tight_fused_epilogue` true so execute_tile's
    // per-thread scratch + OOP swiglu activates every expert consistently
    // (and a wide fused call would already be non-custom here).  Rare
    // (hoist edge cases); correctness over the CK fast path on this call.
    // Non-fused int8 is intentionally untouched — its AOCL fallback is
    // correct matmul-only output with nothing to activate.
    //
    // ORDERING INVARIANT — do not move this guard below the planner call.
    // `ZENDNNL_GRP_MATMUL_DECDYN_CK_INT8_FUSED` (default 1) lets a fused
    // CK-INT8 call onto the CcdExpertWaves executor, which runs no
    // activation post-pass.  That is only safe because this guard has
    // already proven, over EVERY active expert and with the SAME
    // predicate CcdExpertWaves's `execute_tile` will use, that no tile can take
    // the AOCL fallback — so the un-activated raw (gate, up) tile the
    // executor could not fix up is unreachable by the time
    // `plan_group_n_tile` reads `ck_int8_at_plan_time` below.  The
    // predicate depends only on `hoisted[]` and `kctx.compute_int`, both
    // final at this point and read-only afterwards.  Reordering this
    // below the planner, or narrowing it to a subset of experts, silently
    // removes CcdExpertWaves's correctness precondition.
    bool any_int8_tile_falls_back = false;
    if (use_custom && custom_kernel::needs_quantized_src_setup(kctx.variant)) {
        for (int e = 0; e < num_ops; ++e) {
            if (M[e] <= 0) continue;
            if (!ck_int8_tile_dispatches(hoisted[e], kctx.compute_int)) {
                any_int8_tile_falls_back = true;
                break;
            }
        }
        if (any_int8_tile_falls_back && fused_epilogue) {
            static const bool s_fused_fb_warn = apilog_warning_enabled();
            if (s_fused_fb_warn) {
                apilog_warning(
                        "[GRP_MATMUL.CK INT8 FUSED FALLBACK] n_tile_execute: a "
                        "DQ-INT8 "
                        "fused-activation call has at least one active expert "
                        "whose "
                        "src hoist is not CK-servable; disabling the custom "
                        "kernel "
                        "for the WHOLE call and running the non-custom path so "
                        "the "
                        "activation is applied consistently (avoids "
                        "un-activated / "
                        "overrun output).  Common cause: dynamic_quant=true "
                        "with a "
                        "scale dtype the CK cannot serve.");
            }
            use_custom = false;
        }
    }
    if (ck_only_weights_without_ck()) { return; }

    // Caller CK-VNNI and native-BRGEMM bytes have no direct AOCL
    // interpretation. Hoist validation is deliberately later than initial CK
    // preparation, so re-check after it: otherwise one bad INT8 expert can
    // send a tile to AOCL with the original packed pointer and silently treat
    // it as raw/blocked weights.
    if (any_int8_tile_falls_back
            && (any_ck_prepacked_b || any_native_prepacked_b)) {
        apilog_error(
                "n_tile_execute: INT8 source setup declined after accepting a "
                "CK/native-prepacked weight; no raw/AOCL fallback exists");
        if (execution_path_out != nullptr) {
            *execution_path_out = kGrpMatmulErrPrepackedNoCk;
        }
        return;
    }
    // AOCL-blocked provenance does have a safe fallback, but only at full N.
    // A late per-tile INT8 fallback must therefore force the Sequential AOCL
    // plan rather than slicing the blocked pointer as if it were raw.
    if (any_int8_tile_falls_back && any_aocl_prepacked_b) {
        use_custom = false;
        force_aocl_prepacked_fallback = true;
    }
    for (int e = 0; e < num_ops; ++e) {
        if (M[e] > 0 && params[e].packing.ggml_type == 1) {
            any_q4k = true;
            break;
        }
    }
    if (any_q4k && !use_custom) {
        apilog_error(
                "n_tile_execute: Q4_K requires the s4 custom kernel; "
                "refusing the AOCL path because it drops the offset");
        if (execution_path_out != nullptr) {
            *execution_path_out = kGrpNTileErrUndefinedDst;
        }
        return;
    }

    const bool w4a8_native_layout
            = resolve_w4a8_backend(/*group_schedule=*/3, algo)
            == matmul_algo_t::aocl_dlp_blocked;

    // MXFP4's only backend is the custom kernel (`mxfp4_route.hpp`): run
    // every tile on it or fail the call.  No other tile path reads f4_e2m1.
    const bool mxfp4_ck_only
            = grp_matmul_is_mxfp4(M, params, static_cast<size_t>(num_ops));
    if (mxfp4_ck_only && (!use_custom || any_int8_tile_falls_back)) {
        apilog_error("n_tile_execute: ",
                grp_matmul_e2m1_label(M, params, static_cast<size_t>(num_ops)),
                " runs only on the custom kernel, which did not serve ",
                use_custom ? "every expert" : "this call",
                " (kctx.enabled=", kctx.enabled,
                "; see the preceding [GRP_MATMUL.CK REFUSED] line).  Failing "
                "the call.");
        if (execution_path_out != nullptr) {
            *execution_path_out = kGrpMatmulErrMxfp4NoCk;
        }
        return;
    }

    GroupNTileContext ctx {layout, transA, transB, M, N, K, alpha, src, lda,
            weight, ldb, bias, beta, dst, ldc, is_weights_const, params,
            fused_act, act_dtype, wei_elem, dst_elem, bias_elem,
            is_single_dense_expert(num_ops), use_custom,
            use_custom ? &kctx : nullptr, qwen_bf16_route, &abort_code,
            any_hoist ? &hoisted : nullptr, w4a8_s8_weights_in,
            w4a8_native_layout};
    ctx.defer_fused_act = q4k_wide_swiglu && use_custom;
    ctx.split_team_over_experts = use_custom && auto_algo3_moe;

    // `is_int8` drives the planner's int8-variant per-thread N floor
    // (`kDecodeNTileInt8` / `kMinNTileInt8` via the `*_for_variant`
    // helpers).  Key it off the RESOLVED CK variant — not merely
    // `ck_dynamic_quant` — so a DQ-INT8 call that the CK refused
    // (`kctx.enabled == false`, e.g. K %% 4 != 0, unsupported act, …)
    // and runs on the AOCL DLP path uses the bf16/AOCL tile model
    // rather than the int8 one.  Behaviour-neutral today (the int8
    // constants equal their bf16 siblings) but keeps the planner's
    // dtype-aware tuning surface correct once they diverge.
    const bool is_int8_call
            = use_custom && custom_kernel::is_int8_variant(kctx.variant);
    GroupNTileTopology topo = summarise_topology(M, N, K, num_threads, wei_elem,
            /*is_int8=*/is_int8_call);
    topo.se_balanced_decode = se_balanced_decode(topo.num_ops, topo.max_M,
            use_custom, kctx.variant,
            !params.empty() && is_static_u8s8_quant_config(params[0]));
    // Pass `use_custom` so the planner can short-circuit to the
    // strict-stable plan for the non-custom path.
    // The custom path keeps the legacy cost-model picks because its
    // pack cache is shape-keyed, not tile-keyed.
    // A call that must stay on the custom kernel skips the planner's AUTO
    // demotions: an ALGO-3 MoE call, or weights only the kernel can read.
    const bool ck_required = use_custom
            && (auto_algo3_moe || any_ck_prepacked_b || any_native_prepacked_b
                    || any_in_place_b || any_q4k || mxfp4_ck_only);
    GroupNTilePlan plan = plan_group_n_tile(topo, algo, nr_align,
            fused_epilogue, use_custom, /*ck_int8_at_plan_time=*/is_int8_call,
            ck_required, M, N, K);
    if (force_aocl_prepacked_fallback) {
        plan.strategy = GroupNTileStrategy::Sequential;
        plan.algo = matmul_algo_t::aocl_dlp_blocked;
    }
    // The tight-dst switch is orthogonal to the planner's strategy /
    // threading decisions: it only toggles how each thread writes its
    // final swiglu output (scratch + OOP vs in-place).  Set after the
    // plan is built so the planner's shape-driven choices are unaffected.
    // Sequential handles tight callers via its own scratch+OOP path
    // (see execute_sequential()) so this flag is set whenever the
    // caller is tight and the custom kernel isn't engaged.  The flag is
    // consumed by StaticExpertTeams / ProportionalRounds / FixedTeamRounds to route execute_tile
    // through the per-thread scratch + OOP swiglu code; Sequential
    // detects the same `ldc[e] < N[e]` condition locally and doesn't
    // depend on this flag.
    plan.tight_fused_epilogue = tight_fused_epilogue && !use_custom;

    // ── Tight split-halves fallback (silu_and_mul / gelu_and_mul) ────
    // Correctness gate for the CK-refusal path on split-halves gated
    // activations with a tight caller (`ldc < N`).
    //
    // ── Why the per-thread execute_tile path is unsafe here ──────────────
    // execute_tile's tight branch was originally swiglu-only.  Its per-
    // thread scratch holds `[M, n_tile]` covering columns
    // `[col_start, col_start + n_tile)` of the LOGICAL output.  For
    // `swiglu_oai_mul` (interleaved layout) those cols always come in
    // adjacent (gate, up) pairs within the slice, so the OOP pair-pack
    // helper can deinterleave and fold gate*up locally.
    //
    // For `silu_and_mul` / `gelu_and_mul` the W13 layout is canonical
    // split-halves `[gate_cols=0..I) | up_cols=[I..N)]`.  Each thread's
    // `n_tile` slice lands EITHER entirely in the gate half OR
    // entirely in the up half — never both — so the per-thread scratch
    // does not have the pair of values the activation needs.  Applying
    // any in-place gated-act helper on `scratch[M, n_tile]` would
    // either pair gate-with-gate (wrong) or up-with-up (wrong).  The
    // CK in-register fused epilogue sidesteps this by having the
    // prepack pre-interleave the weight columns — so the kernel sees
    // the swiglu_oai_mul layout regardless of caller-side convention.
    // When CK refuses (bias on silu/gelu, transA, alpha ≠ 1, etc.) the
    // prepack-interleaved arena is absent and the per-thread tight
    // branch has no correct path forward.
    //
    // ── The fix ─────────────────────────────────────────────────────
    // Force the Sequential strategy for this specific combination.
    // `execute_sequential` allocates a per-expert wide
    // `[M, N]` scratch, runs the matmul wide (so both gate and up
    // halves are present on the same buffer), applies the activation
    // in-place via `apply_gated_act_inplace` (which dispatches to the
    // AVX-512 silu / gelu row helpers), then memcpys the activated
    // half into the caller's tight `[M, I]` dst.  See the matching
    // branch in `execute_sequential` for the row-by-row copy.
    //
    // ── When this fires ─────────────────────────────────────────────
    // The realistic trigger for this fallback is `silu_and_mul /
    // gelu_and_mul + bias` (the CK fused epilogue refuses biased calls;
    // bias-into-init under the prepack-permuted layout is a planned
    // follow-up).  Callers that are bias-free on W13 never hit it.
    // Other refusal triggers (transA = true, alpha != 1, non-const
    // weight) are covered by the same Sequential routing.
    //
    // ── Cost ────────────────────────────────────────────────────────
    // Sequential is single-expert-at-a-time but each expert can still
    // use the full thread pool internally (via `execute_expert_slice`).
    // The cross-expert parallelism is lost but the activation is
    // applied correctly — correctness over speed for a refusal path.
    if (plan.tight_fused_epilogue
            && (fused_act == grp_matmul_gated_act_t::silu_and_mul
                    || fused_act == grp_matmul_gated_act_t::gelu_and_mul)) {
        plan.strategy = GroupNTileStrategy::Sequential;
        // Clear the tight-fused flag so a future execute_tile invocation
        // (e.g. via a downstream caller that misroutes back here) can't
        // accidentally re-enter the unsafe swiglu-only OOP path.
        plan.tight_fused_epilogue = false;
        static const bool s_fallback_log = apilog_info_enabled();
        if (s_fallback_log) {
            apilog_info(
                    "[GRP_MATMUL.PLAN.FALLBACK] tight_split_halves "
                    "act=",
                    act_name(fused_act),
                    " reason=CK refused on tight split-halves caller "
                    "(likely silu/gelu + bias, or per-call gate mismatch); "
                    "routing to Sequential strategy with wide scratch + "
                    "apply_gated_act_inplace + tight memcpy.");
        }
    }

    // Dense binary post-op buffers are full [M,N] matrices. The custom INT8
    // dispatcher offsets them by each N tile, but the standard AOCL tile path
    // does not. If CK was refused after ALGO 3 selection, use the full-N
    // Sequential executor rather than applying columns [0,n_tile) repeatedly.
    if (!use_custom) {
        bool has_dense_binary_postops = false;
        for (int e = 0; e < num_ops && !has_dense_binary_postops; ++e) {
            if (M[e] <= 0) continue;
            const bool static_u8s8 = is_static_u8s8_quant_config(params[e]);
            has_dense_binary_postops = static_u8s8
                    && int8_ck_binary_postops_supported(params[e], M[e], N[e]);
        }
        if (has_dense_binary_postops
                && plan.strategy != GroupNTileStrategy::Sequential) {
            plan.strategy = GroupNTileStrategy::Sequential;
            plan.tight_fused_epilogue = false;
            static const bool s_binary_fallback_log = apilog_info_enabled();
            if (s_binary_fallback_log) {
                apilog_info(
                        "[GRP_MATMUL.PLAN.FALLBACK] strategy=Sequential "
                        "reason=dense_binary_postops_require_full_N_when_CK_"
                        "refused");
            }
        }
    }

    // ── Mixed-in-place: a CK refusal must not land on per-tile keys ──
    //
    // Under AUTO mixed in-place the prompt's full-weight reorder has already
    // REWRITTEN the caller's weight buffer, and cross-warm packed the decode
    // layout from the raw bytes before that happened.  WHICH layout it packed
    // was decided by the same `custom_kernel_en` the dispatcher used to
    // license the mutation, so under mixed mode the warmed decode layout is
    // the CK pack.
    //
    // `use_custom` is re-derived PER CALL and is strictly narrower than that
    // process-wide verdict: `ck_per_group`, the wide-swiglu guard and the
    // fused DQ-INT8 hoist fallback can each clear it AFTER the mutation.  A
    // non-custom plan then builds AOCL per-tile keys from the sliced weight
    // pointer — keys nothing warmed — so the lookup misses and `run_dlp`
    // reorders the already-blocked bytes.
    //
    // Sequential is the one non-custom strategy that keys on the WHOLE
    // weight, which is exactly the entry the in-place mutation left behind
    // (stored as `nullptr`, i.e. "the reordered bytes live in the caller's
    // buffer"), so its lookup HITS and consumes the mutation instead of
    // re-deriving from it.  It is already the sanctioned destination for a
    // tight fused CK refusal — see the split-halves block above — so this
    // reuses an established routing rather than inventing one, including its
    // wide-scratch handling of a tight caller.
    //
    // If the buffer has NOT been mutated the whole-weight lookup misses and
    // reorders from raw weights, which costs one reorder.
    //
    // Sequential gives up cross-expert parallelism for this call.
    //
    // An active mixed-in-place mode means the prompt ALGO 1 reorder already
    // rewrote the caller's weight buffer.  Two warms are possible:
    //   * custom kernel effective — the decode layout is the full-N CK pack.
    //     A later CK refusal must use Sequential's whole-weight key, which
    //     is the in-place image.
    //   * custom kernel not effective — cross-warm packed strict-stable
    //     per-tile keys.  CcdExpertWaves and forced StaticExpertTeams split on a CCD
    //     lane count instead, so those plans are retargeted onto
    //     `aocl_stable_n_thr` and the prompt still does not allocate a
    //     second weight buffer.  A call holding the custom-kernel licence
    //     keeps its AOCL DLP layouts out-of-place, so it keeps its plan.
    if (!use_custom && !ck_inplace_licence && is_grp_auto_mixed_inplace_active()
            && plan.strategy != GroupNTileStrategy::Sequential) {
        int max_n = 0;
        for (int n : N)
            max_n = std::max(max_n, n);
        const int stable = aocl_stable_n_thr(num_threads, max_n);
        const int nr_align_safe = std::max(1, plan.nr_align);
        const int max_align_slots = std::max(1, max_n / nr_align_safe);
        const bool stable_tiles = get_grp_matmul_aocl_stable_ntile()
                && stable > 0 && max_n > 0 && stable <= max_align_slots;
        const bool ck_warm
                = group_matmul_custom_kernel_candidate(params, M, N, fused_act);
        if (!ck_warm && stable_tiles) {
            if (plan.strategy != GroupNTileStrategy::FixedTeamRounds
                    || plan.n_thr_fixed != stable) {
                plan.strategy = GroupNTileStrategy::FixedTeamRounds;
                plan.n_thr_fixed = stable;
                plan.max_n_thr = stable;
                const int batch_max = std::max(1, num_threads / stable);
                plan.batch_size = std::min(num_ops, batch_max);
                for (int e = 0; e < num_ops && e < GroupNTilePlan::kMaxExperts;
                        ++e) {
                    plan.expert_thread_counts[e] = (M[e] > 0)
                            ? static_cast<int16_t>(stable)
                            : static_cast<int16_t>(0);
                }
            }
        } else {
            plan.strategy = GroupNTileStrategy::Sequential;
            // Sequential re-detects a tight caller from `ldc[e] < N[e]` and
            // owns its own wide-scratch path, so the per-thread flag must
            // not survive.
            plan.tight_fused_epilogue = false;
            static const bool s_mixed_seq_log = apilog_warning_enabled();
            if (s_mixed_seq_log) {
                apilog_warning(
                        "[GRP_MATMUL.PLAN.FALLBACK] strategy=Sequential "
                        "reason=mixed_inplace_ck_refused: AUTO mixed in-place "
                        "has mutated the weight buffer and the warmed decode "
                        "layout is the CK pack, but the custom kernel was "
                        "refused for this call.  AOCL per-tile keys were "
                        "never warmed and would re-reorder the mutated bytes "
                        "as raw, so this call is routed to the whole-weight "
                        "key instead.");
            }
        }
    }

    // ── Prompt tile executor (CK, prompt phase) ──────────────────────
    // Takes over the calls the planner sent to the round executor; the
    // decode strategies, Sequential and every non-custom path keep their
    // executors.  See `prompt_tile/prompt_tile_executor.hpp`.
    const bool rounds_strategy
            = plan.strategy == GroupNTileStrategy::ProportionalRounds
            || plan.strategy == GroupNTileStrategy::FixedTeamRounds;
    const bool prompt_phase
            = classify_grp_matmul_phase(M, static_cast<size_t>(num_ops))
            != grp_matmul_phase::decode;
    // Only a prompt the round executor would run can take the tile.
    const bool single_expert_prompt = se_prompt_tile_call(num_ops, params, K, N,
            num_threads, rounds_strategy && prompt_phase);
    bool run_prompt_tile
            = prompt_tile::should_execute_prompt_tile(kctx, use_custom,
                    rounds_strategy, prompt_phase, M, N, single_expert_prompt);
    for (int e = 0; e < num_ops && run_prompt_tile; ++e) {
        // The prompt-tile dispatcher does not carry the Q4_K offset.
        if (M[e] > 0 && params[e].packing.ggml_type == 1) {
            run_prompt_tile = false;
        }
    }
    // INT8 and W4A8 tiles read the hoisted A and its CK scale views; an
    // expert that `execute_tile` would send to AOCL, or a static U8xS8 one (its
    // per-tensor epilogue is not tiled), keeps the call on rounds.
    const prompt_tile::QuantizedInputView *pt_quant = nullptr;
    if (run_prompt_tile
            && custom_kernel::needs_quantized_src_setup(kctx.variant)) {
        static thread_local std::vector<prompt_tile::QuantizedInputView> rows;
        rows.assign(num_ops, prompt_tile::QuantizedInputView {});
        for (int e = 0; e < num_ops && run_prompt_tile; ++e) {
            if (M[e] <= 0) continue;
            const HoistedSrcQuant &h = hoisted[e];
            run_prompt_tile = ck_int8_tile_dispatches(h, kctx.compute_int)
                    && !h.epilogue.src_quant_per_tensor;
            rows[e] = {h.src_ptr, h.lda, h.src_scale_view,
                    static_cast<const int32_t *>(h.src_zp.buff),
                    h.wei_scale_view, h.src_group_sums};
        }
        pt_quant = rows.data();
    }
    if (!run_prompt_tile) se_leave_prompt_tile(kctx);

    // ── Test-only snapshot of the finalised plan ─────────────────────
    // White-box hook for `gtests/group_matmul/test_algos.cpp` to
    // assert on Phase B's heaviest-first / eligibility-filter output
    // (per-expert thread counts and `variable_expert_teams` flag) —
    // the end-to-end correctness comparison cannot observe these
    // because the per-expert thread distribution does not change the
    // final GEMM values.  See the `test_api::` block in
    // `group_matmul_n_tile.hpp` for the snapshot struct definition.
    //
    // CONCURRENCY MODEL — EXPLICITLY SINGLE-THREAD-ONLY.
    //   The capture flag (`s_capture_phase_b`) is atomic so that the
    //   production read path can do a cheap relaxed load without
    //   tearing.  The snapshot payload itself (`s_last_phase_b_snapshot`)
    //   is a plain non-atomic global, written field-by-field below.
    //   A concurrent reader that polls `snap.valid` from another
    //   thread while n_tile_execute writes the payload would observe a
    //   data race even with the `valid`-published-last ordering: the
    //   payload writes lack release semantics and the reader's
    //   `valid` load lacks acquire semantics.  Use exclusively from
    //   single-threaded gtests (`PhaseBCaptureGuard` armed on the
    //   test thread, snapshot read after the dispatcher returns).
    //   Promoting to cross-thread use would require an acquire-load
    //   on the reader side plus release-store on the publish side,
    //   or wrapping the snapshot in `std::atomic` / a mutex.
    //
    // Production hot-path cost — kept negligible by the two-step probe:
    //   In production `s_capture_phase_b == false`, so the outer
    //   relaxed load returns a value cached in each core's L1 in the
    //   Shared coherence state — no cache-line invalidation, no
    //   contention even with many concurrent dispatchers.  Only when
    //   a test arms capture does the inner `exchange(false, acq_rel)`
    //   fire, which performs the one-shot disarm.  The atomic RMW
    //   therefore costs O(1) per capture cycle (test-only) instead of
    //   O(1) per group_matmul call (production).
    if (test_api::s_capture_phase_b.load(std::memory_order_relaxed)
            && test_api::s_capture_phase_b.exchange(
                    false, std::memory_order_acq_rel)) {
        auto &snap = test_api::s_last_phase_b_snapshot;
        // Publish payload before flipping `valid`.  Single-thread-only
        // (see CONCURRENCY MODEL above) so this is invariant-style
        // discipline rather than a cross-thread memory-ordering
        // guarantee — but the discipline makes the future cross-thread
        // refactor easier (only the load/store ordering needs to change,
        // not the field-write sequence).
        snap.variable_expert_teams = plan.variable_expert_teams;
        snap.strategy = plan.strategy;
        snap.batch_size = plan.batch_size;
        snap.n_thr_fixed = plan.n_thr_fixed;
        snap.num_ops_active = num_ops;
        snap.expert_thread_counts = plan.expert_thread_counts;
        snap.min_n_tile = plan.min_n_tile;
        snap.se_balanced = plan.se_balanced;
        snap.valid = true; // published last (single-thread invariant)
    }

    // Surface the concrete path to the caller via `execution_path_out`.
    // Static literals only — see `execution_path_label` above for the
    // full set of possible values and the labelling rationale.
    if (execution_path_out != nullptr) {
        *execution_path_out = run_prompt_tile
                ? prompt_tile::execution_path_label(fused_epilogue, fused_act)
                : execution_path_label(plan.strategy, fused_act, fused_epilogue,
                          plan.tight_fused_epilogue, tight_fused_epilogue,
                          use_custom);
    }

    // ── APILOG: one line per n_tile_execute call ──────────────────────────
    // Shows the act kind, whether the custom kernel engaged, the pack
    // parameters, AND the N_ORDER sub-mode actually used — either the
    // env-selected value or, when env=0 (auto), the sub-mode the
    // auto-picker resolved from shape.  apilog_info_enabled() is
    // cached; the check is free when the log level is below info.
    // Variadic `apilog_info` composes via the library's stringstream
    // logger; no C-style formatted output.
    static const bool s_apilog = apilog_info_enabled();
    if (s_apilog) {
        // Hoist the three env-cache getters that the variadic apilog
        // line below references — `apilog_info(...)` evaluates each
        // argument expression once at the call site, but parking them
        // in named locals up front makes the call's read-set explicit
        // (each underlying getter still costs a single relaxed atomic
        // load now that they all cache + override, so the savings are
        // microscopic — clarity is the deliverable).  Same hoist
        // pattern we applied to `decode_n_tile_snapshot` in the planner.
        const int env_order = get_grp_matmul_n_order();
        const bool is_auto_resolved
                = (env_order == 0 && plan.auto_resolved_order >= 0);
        const grp_matmul_phase phase_log
                = classify_grp_matmul_phase(M, static_cast<size_t>(num_ops));
        const bool is_decode_log = phase_log == grp_matmul_phase::decode;
        const char *strategy_name
                = (plan.strategy == GroupNTileStrategy::Sequential)
                ? "Sequential"
                : (plan.strategy == GroupNTileStrategy::StaticExpertTeams)
                ? "StaticExpertTeams"
                : (plan.strategy == GroupNTileStrategy::CcdExpertWaves)
                ? "CcdExpertWaves"
                : (plan.strategy == GroupNTileStrategy::ProportionalRounds)
                ? "ProportionalRounds"
                : (plan.strategy == GroupNTileStrategy::FixedTeamRounds)
                ? "FixedTeamRounds"
                : "unknown";
        // `path` distinguishes the AOCL strict-stable plan from the
        // custom-kernel cost-model plan — see the path-overview header
        // above `plan_group_n_tile`.  Sequential is reachable from
        // either path's fail-fast / narrow-N escape so it labels itself.
        const bool aocl_strict
                = !use_custom && plan.expert_thread_counts[0] > 0;
        const char *path_name
                = (plan.strategy == GroupNTileStrategy::Sequential)
                ? "sequential_fallback"
                : (use_custom                   ? "custom_dynamic"
                                  : aocl_strict ? "aocl_strict_stable"
                                                : "aocl_legacy_costmodel");
        // Log ONLY the tunables that govern the path actually taken — the
        // CK and AOCL knob sets are mutually exclusive at runtime, so
        // printing the inactive set is pure debug noise.  CK path: pack /
        // subtile + the active thread-balancer (decode_proportional on
        // decode, n_tile_heavy_thr on prompt).  AOCL path: the DLP slot /
        // BLIS-Nc knobs.
        std::string tunables;
        if (use_custom) {
            tunables = " pack_nr=" + std::to_string(kctx.pack_nr)
                    + " subtile_cols=" + std::to_string(kctx.subtile_cols);
            if (is_decode_log) {
                const int prop_mode = get_grp_matmul_decode_proportional_mode();
                const char *prop_label = prop_mode < 0 ? "off"
                        : prop_mode > 0                ? "force"
                        : active_experts_have_uniform_nk(M, N, K)
                        ? "auto-uniform"
                        : "auto-declined-nonuniform";
                tunables += std::string(" decode_proportional=") + prop_label;
            } else {
                tunables += " n_tile_heavy_thr="
                        + std::to_string(
                                get_grp_matmul_n_tile_heavy_threshold());
            }
            if (run_prompt_tile) tunables += " executor=prompt_tile";
        } else {
            tunables = " aocl_target_slots="
                    + std::to_string(get_grp_matmul_aocl_target_slots())
                    + " aocl_blis_nc="
                    + std::to_string(get_grp_matmul_aocl_blis_nc());
        }
        apilog_info("[GRP_MATMUL.PLAN] n_tile_execute strategy=", strategy_name,
                " path=", path_name,
                " kernel=", (use_custom ? "custom" : "standard"),
                " phase=", grp_matmul_phase_name(phase_log),
                " act=", act_name(fused_act),
                " fused_epilogue=", (fused_epilogue ? "yes" : "no"),
                " tight=", (plan.tight_fused_epilogue ? "yes" : "no"),
                " batch_size=", plan.batch_size,
                " thr_per_expert=", plan.decode_thr_per_expert,
                " n_thr_fixed=", plan.n_thr_fixed,
                " max_n_thr=", plan.max_n_thr, " expert_thread_counts[0]=",
                static_cast<int>(plan.expert_thread_counts[0]),
                " variable_expert_teams=",
                (plan.variable_expert_teams ? "yes" : "no"),
                " min_n_tile=", plan.min_n_tile, " num_ops=", num_ops,
                " num_threads=", num_threads, " n_order_env=", env_order,
                " n_order_used=",
                is_auto_resolved ? plan.auto_resolved_order : env_order,
                is_auto_resolved ? " (auto)" : "", tunables);
    }

    switch (plan.strategy) {
        case GroupNTileStrategy::Sequential:
            // B.4 hardening — Sequential strategy bypasses the custom
            // kernel entirely (see `execute_tile` ctx note above and the
            // strategy comment block at the top of this file).  When
            // `use_custom` was set (CK was engaged at n_tile_execute entry
            // and `prepare_for_call` accepted) but the planner picked
            // Sequential (typically: N too small to usefully split, or
            // narrow-N escape after R3 capacity guard), the call still
            // produces correct output via AOCL DLP, but the operator may
            // expect the CK to have run.  Surface a single per-call
            // info-level apilog line so the demotion is observable;
            // `execution_path_out` already labels this as
            // `flat_n_tile_sequential`.  Planned follow-up: wire CK
            // through Sequential so the demotion can become a fast path
            // instead of a fallback.  The planner keeps a call whose
            // weights only the custom kernel can read off Sequential;
            // should that ever change, the call fails rather than read
            // them raw.
            if (use_custom) {
                static const bool s_seq_demote = apilog_info_enabled();
                if (s_seq_demote) {
                    apilog_info(
                            "[GRP_MATMUL.PLAN SEQUENTIAL DEMOTES CK] "
                            "use_custom=true "
                            "but plan.strategy=Sequential; this call "
                            "dispatches via "
                            "execute_expert_slice (AOCL DLP), bypassing the "
                            "custom "
                            "kernel.  Common cause: N too small for tile "
                            "split. "
                            "Sequential CK wiring is a planned follow-up.");
                }
                if (any_q4k || any_ck_prepacked_b || any_native_prepacked_b
                        || any_in_place_b || mxfp4_ck_only) {
                    apilog_error(any_q4k
                                    ? "n_tile_execute: Sequential drops the "
                                      "Q4_K offset; failing the call"
                                    : "n_tile_execute: the plan routes a call "
                                      "whose "
                                      "weights only the custom kernel can read "
                                      "to the "
                                      "Sequential strategy, which reads them "
                                      "raw.  "
                                      "Failing the call.");
                    if (execution_path_out != nullptr) {
                        *execution_path_out = any_q4k ? kGrpNTileErrUndefinedDst
                                : any_ck_prepacked_b || any_native_prepacked_b
                                ? kGrpMatmulErrPrepackedNoCk
                                : any_in_place_b
                                ? kGrpMatmulErrPackedInPlaceNoCk
                                : kGrpMatmulErrMxfp4NoCk;
                    }
                    return;
                }
            }
            execute_sequential(plan, ctx);
            break;
        case GroupNTileStrategy::StaticExpertTeams:
            execute_decode_d(plan, ctx);
            break;
        case GroupNTileStrategy::CcdExpertWaves:
            execute_decode_dynamic(plan, ctx);
            break;
        case GroupNTileStrategy::ProportionalRounds:
        case GroupNTileStrategy::FixedTeamRounds:
            if (run_prompt_tile) {
                prompt_tile::prompt_tile_execute(kctx,
                        prompt_tile::CallView {
                                M, N, K, src, lda, bias, dst, ldc, pt_quant},
                        num_threads, s_apilog);
            } else if (!try_single_expert_plan(plan, ctx, s_apilog)) {
                execute_rounds(plan, ctx);
            }
            break;
    }

    // Post-exec abort check.  A worker that raised one of these left part
    // of dst never written, or written with the wrong gate/up pairing,
    // while its peers wrote theirs correctly — so the caller would
    // consume a buffer that is partly garbage with no way to tell.
    //
    // Fail the call closed via the `error_` execution_path sentinel, the same
    // channel `error_prepacked_no_ck` uses: `group_matmul_direct` and the
    // fused-MoE dispatcher translate it into `status_t::failure`, which
    // keeps this executor void and the surrounding API noexcept.  The log
    // is unconditional — a suppressible sink must not be the only trace
    // of a wrong-output event.
    const int abort_reason = abort_code.load(std::memory_order_relaxed);
    if (abort_reason != kNTileAbortNone) {
        apilog_error("[n_tile_execute] ", ntile_abort_reason(abort_reason),
                ".  Failing the call.");
        if (execution_path_out != nullptr) {
            *execution_path_out = kGrpNTileErrUndefinedDst;
        }
    }
}

} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
