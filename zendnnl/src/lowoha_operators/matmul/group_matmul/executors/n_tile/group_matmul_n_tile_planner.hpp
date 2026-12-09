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

/// ALGO 3 — N-tile planner.
///
/// =====================================================================
/// PURPOSE
/// =====================================================================
///
/// This header is the **single home for N-tile planning data types**
/// — strategy enum, topology summary, the full per-call `GroupNTilePlan`,
/// the multi-round cost-model candidate struct, and the round-pick
/// enum.  It is the symmetric counterpart of
/// `../m_tile/group_matmul_m_tile_planner.hpp`.
///
/// "Planning" for ALGO 3 = picking, per-call, **which execution
/// strategy** runs (Sequential / StaticExpertTeams / ProportionalRounds / FixedTeamRounds),
/// **how many threads per expert** in each round, **the round batch
/// size**, **the expert-ordering permutation**, and a small bag of
/// strategy-specific knobs (tight-fused-epilogue switch, AOCL strict-
/// stable per-expert overrides, Phase B remainder-distribute flags).
/// The output type `GroupNTilePlan` is the planner-to-executor
/// contract — executors in `group_matmul_n_tile.cpp` consume the
/// plan struct without ever re-deriving heuristic state.
///
/// **All future N-tile planner optimizations land in this file**:
///
///   * New fields on `GroupNTilePlan` (e.g. NUMA-aware scheduling,
///     per-round dynamic-tile reshuffles, alternative remainder
///     distributions).
///   * New strategy variants (extend `GroupNTileStrategy` and the
///     round-pick contract).
///   * New cost-model parameters on `RoundCandidates` (the picker in
///     `n_tile.cpp::pick_round_strategy` will follow).
///   * New test-only diagnostic snapshots beyond `PhaseBSnapshot`
///     (use the same one-shot capture pattern).
///
/// The runtime side — the executors `n_tile_execute`,
/// `execute_sequential` / `execute_decode_d` / `execute_rounds` and
/// the lower-level `GroupNTileContext::execute_tile` — consumes the plan
/// fields directly.  When a new planner output is added here, only
/// the consumers in `group_matmul_n_tile.cpp` need to learn about it
/// — no caller-side change to `n_tile_execute`'s public signature.
///
/// =====================================================================
/// FILE LAYOUT
/// =====================================================================
///
///   Section P.1  Strategy enum (`GroupNTileStrategy`).  One value per
///                top-level executor branch the planner can select.
///
///   Section P.2  Topology summary (`GroupNTileTopology`).  Pre-digested
///                inputs (shape stats + cluster topology) consumed by
///                the planner's branch heuristics.
///
///   Section P.3  Per-call plan (`GroupNTilePlan`).  The full planner
///                output: strategy + algo + threading parameters +
///                expert-order permutation + per-expert thread-count
///                array + miscellaneous strategy-specific flags.
///                This is the only struct the executors read.
///
///   Section P.4  Round-scheduler types (`RoundCandidates`, `RoundPick`).
///                Used by `pick_round_strategy()` and `apply_round_pick()`
///                in `group_matmul_n_tile.cpp` to pick between Single /
///                Multi / Balanced round shapes for the FixedTeamRounds
///                executor.
///
///   Section P.5  Test-only Phase-B snapshot (`test_api::PhaseBSnapshot`
///                + `s_capture_phase_b` / `s_last_phase_b_snapshot`).
///                One-shot capture of the planner's per-expert thread
///                assignment for direct end-to-end verification by
///                `test_algos.cpp`.
///
/// =====================================================================
/// DEPENDENCY DIRECTION
/// =====================================================================
///
///   * This header pulls only `<array>`, `<atomic>`, `<cstdint>`,
///     `<vector>` and `../group_matmul_parallel_common.hpp` (for
///     `kNTilePlanMaxExperts` and `matmul_algo_t` via the inline
///     `using namespace zendnnl::common;` in the common header).
///   * `group_matmul_n_tile.hpp` re-includes this header so any
///     translation unit that includes the public N-tile interface
///     transitively gets the planner output types.
///   * `group_matmul_n_tile.cpp` includes this header directly
///     (alongside `group_matmul_n_tile.hpp`) and the planner
///     function `plan_group_n_tile` (currently in the .cpp's
///     anonymous namespace) is the canonical producer of
///     `GroupNTilePlan`.  Future work can incrementally migrate
///     the planner function itself and its helpers (`summarise_topology`,
///     `build_round_candidates`, `pick_round_strategy`,
///     `apply_round_pick`, `apply_adaptive_tiers`, etc.) into this
///     header as inline functions — the data-type contracts they
///     produce are already here.
///   * gtests can include this header alone to assert on planner
///     output structures (currently via `PhaseBSnapshot`).

#ifndef ZENDNNL_GROUP_MATMUL_N_TILE_PLANNER_HPP
#define ZENDNNL_GROUP_MATMUL_N_TILE_PLANNER_HPP

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

#include "../../common/group_matmul_parallel_common.hpp"
#include "common/zendnnl_api.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {

// Bring `matmul_algo_t` into scope so the `algo` field on
// `GroupNTilePlan` (Section P.3) reads as `matmul_algo_t` — matches
// the unqualified usage in the rest of the group_matmul code (the
// using-decl is also brought in from `group_matmul_parallel_common.hpp`
// via its inline `using namespace zendnnl::common;`).
using zendnnl::common::matmul_algo_t;

// =====================================================================
// Section P.0 — N-tile shared constants
// =====================================================================
//
// Constants specific to the ALGO 3 (N-tile) planner / executor.
// Previously lived in `group_matmul_parallel_common.hpp`; moved here
// (PR follow-up) so every N-tile-specific knob sits next to the
// N-tile code it parameterises.  These MUST live in the planner
// header — not in `group_matmul_n_tile.hpp` — because
// `GroupNTilePlan` (Section P.3 below) sizes stack arrays from
// `kNTilePlanMaxExperts` at struct-definition time, and the planner
// header is the EARLIEST file in the include DAG.
//
// Consumers (`group_matmul_n_tile.hpp` and everyone who re-includes
// it: executor, dispatcher, gtests, fused-MoE) see these symbols
// transparently because `group_matmul_n_tile.hpp` includes this
// header on line ~120 of its include block.

/// Default minimum per-thread N width for the decode-phase N-tile
/// path (max_M ≤ kDecodeMaxM=32).  Used:
///   * by `effective_decode_n_tile()` as the default outer N-tile when
///     `ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL_N_TILE` is unset / invalid,
///   * by the auto-selector's decode-class N-tile sizing,
///   * by the custom-kernel dispatch as the gate for engaging the
///     fused tile path (see `custom_kernel/dispatch.cpp`).
/// 256 matches the AVX-512 BF16 inner GEMM kernel's preferred N width.
inline constexpr int kDecodeNTile = 256;

/// DQ-INT8 sibling of `kDecodeNTile`.  Today set equal to the bf16
/// constant so the dtype-aware split is a structural no-op.  Kept as a
/// separate constant near `kDecodeNTile` so the int8 width can be
/// changed independently of the bf16 callers.
inline constexpr int kDecodeNTileInt8 = 256;

/// Maximum number of experts the ALGO 3 (N-tile) planner can
/// represent.  Mirrored on `GroupNTilePlan::kMaxExperts` so the
/// planner's stack-allocated fixed-size arrays (`expert_order`,
/// `expert_thread_counts`) stay heap-free on the hot path.  Also
/// used to size the heap-free temporaries in the expert-ordering
/// helpers (`fill_ntile_expert_order`) and the round-info stack
/// array in `execute_rounds` (group_matmul_n_tile.cpp).
///
/// `n_tile_execute` runs an ALGO-3 MoE call, or one whose weights only the
/// custom kernel can read, with more experts as consecutive slices of at
/// most this many, so neither the planner nor the custom kernel (whose
/// `CallContext::kMaxExperts` must be at least this) sees a larger count
/// from it.  The planner's R3 guard sends any other larger call to
/// Sequential, and AUTO's rule 0 sends such a call to ALGO 1 above it.
inline constexpr int kNTilePlanMaxExperts = 256;

// =====================================================================
// Section P.1 — Strategy enum
// =====================================================================
//
// Execution patterns the planner can pick.  Only StaticExpertTeams, ProportionalRounds,
// and FixedTeamRounds run the actual N-tile per-tile dispatch (and route
// through the BF16 custom kernel when its gate accepts the call) —
// those are the strategies callers running ALGO 3 are typically here
// for.  Sequential is the fallback for shapes where the N-tile path
// is either inapplicable (structural) or not the right choice (perf):
//   * `!ntile_viable`  — N too narrow to split usefully.
//   * R3 capacity      — num_ops > kNTilePlanMaxExperts; safety guard
//                        on the fixed-size per-expert arrays.
//   * F3 alignment     — AOCL strict-stable narrow-N escape.
//   * AUTO-MIRROR      — `auto_select_algo` (env=0) would have picked
//                        ALGO 1 for this shape.  Forced env=3 mirrors
//                        that decision so the strategy choice matches
//                        what auto-pick does, with the execution_path
//                        label distinguishing the path for telemetry
//                        (`flat_n_tile_sequential` vs
//                        `sequential_execute`).  Skipped under
//                        `ZENDNNL_GRP_MATMUL_N_TILE_STRATEGY=1` or
//                        `=2`; `=2` is the production default, so
//                        the auto-mirror gate is normally inactive
//                        and ALGO 3 runs the Rounds path on every
//                        shape that survives the structural gates.
//                        A call that must stay on the custom kernel
//                        (an ALGO-3 MoE call, or weights only the kernel
//                        can read) skips it, as it skips
//                        `!ntile_viable`.
//
// The auto-mirror replays auto-select's three-rule tree faithfully,
// so Rule 1 (`num_ops ≥ num_threads → ALGO 3`) keeps many-expert
// prompt calls on the actual ntile path even though
// `max_M > kDecodeMaxM` would otherwise mark them as prompt.
//
// `ZENDNNL_GRP_MATMUL_N_TILE_STRATEGY` (auto / decode / rounds) drives
// three things:
//   (1) whether the auto-mirror gate fires (only under value 0);
//   (2) whether StaticExpertTeams's perf-eligibility heuristic is consulted
//       (only under value 0) or bypassed in favour of a structural-
//       floor-only force path (under value 1);
//   (3) whether StaticExpertTeams is attempted at all (under values 0 and 1)
//       or skipped entirely (under value 2 → straight to Rounds).
// Structural gates (`!ntile_viable`, R3, F3) always fire regardless
// of the knob.  See `get_grp_n_tile_strategy()` in
// `group_matmul_n_tile.hpp` for the full env-knob contract.
enum class GroupNTileStrategy {
    // (F)  Sequential fallback.  Runs experts serially with the full
    //      thread team per kernel via `execute_expert_slice` — the
    //      same mechanics ALGO 1 uses — plus a tight-arena fused-
    //      swiglu OOP branch for fused-MoE callers with `ldc < N`.
    //      Bypasses the per-tile dispatch and the BF16 custom kernel
    //      entirely.  Reached when the N-tile path is inapplicable
    //      (`!ntile_viable`, R3 capacity, F3 alignment) or when the
    //      auto-selector would have picked ALGO 1 (AUTO-MIRROR) — see
    //      the enum's doc-block above for the four reasons.
    Sequential,

    // (D)  Decode parallel — small max_M, balanced M, num_ops ≤ num_ccds.
    //      One flat OMP region with `num_ops × thr_per_expert` threads;
    //      each expert gets an equal CCD-sized team and all experts
    //      run concurrently with no internal barriers.  Skipped when
    //      the env knob is set to "rounds".
    StaticExpertTeams,

    // (E)  Decode dynamic (CCD-cohesive) — small max_M, num_ops > num_ccds
    //      (also valid when num_ops > num_threads: experts run in per-CCD
    //      waves).  Generalises StaticExpertTeams past the `num_ops ≤ num_ccds`
    //      + skew gates.  Each active expert is owned by exactly one CCD
    //      (M-descending sort, then round-robin onto CCDs), and that CCD's
    //      lanes cooperatively N-split it, so an expert's weight stays
    //      resident in one CCD's L3 and there are no round barriers.
    //      Routes through `execute_decode_dynamic`.  Engaged for the CK
    //      custom-kernel path (swiglu fused in-register, no matmul→
    //      activation barrier) and standard-backend fused / non-fused
    //      calls; a non-custom wide-fused call runs one team-wide barrier
    //      + apply_swiglu_oai post-pass inside the executor.  A
    //      use_custom DQ-INT8 fused call is also served by default; set
    //      ZENDNNL_GRP_MATMUL_DECDYN_CK_INT8_FUSED=0 to fall it back to
    //      Rounds.
    CcdExpertWaves,

    // (A)  Few experts (num_ops ≤ num_ccds, non-decode):
    //      L3-aware batches, proportional thr_per_expert per round.
    //      Routes through `execute_rounds`.
    ProportionalRounds,

    // (B)  Many experts (num_ops > num_ccds):
    //      L3-aware barrier-synchronized rounds, fixed n_thr/expert.
    //      Routes through `execute_rounds`.
    FixedTeamRounds,
};

// =====================================================================
// Section P.2 — Topology summary
// =====================================================================
//
// Inputs / topology summary used by the planner — only what's needed
// to decide; no expert vectors are inspected at strategy level.
struct GroupNTileTopology {
    int num_ops;
    int num_threads;
    int ccd_size; // = min(8, num_threads)
    int num_ccds; // ceil(num_threads / ccd_size)
    int max_M;
    int max_N;
    int max_K;
    int min_M_active; // smallest positive M, or max_M if all empty
    size_t wei_elem; // weight bytes per element
    size_t wei_per_expert; // = max_N * max_K * wei_elem, precomputed once
            // so compute_l3_batch / compute_target_batch
            // (round batch sizing under the L3 budget)
            // don't each re-derive it from the three
            // inputs.
    bool is_int8; // true when the call resolved a DQ-INT8 CK
            // variant (dynamic_quant + wei=s8).  Drives
            // the planner's variant-aware per-thread N
            // floor selection (kDecodeNTileInt8 /
            // kMinNTileInt8 via *_for_variant helpers).
            // bf16 / static / WOQ paths leave it false.
    bool se_balanced_decode = false; // single-expert CK decode splits N in
            // whole pack blocks over every thread
            // (`se_balanced_decode`).
};

// =====================================================================
// Section P.3 — Per-call plan
// =====================================================================
//
// Knobs the strategy executors consume.  Most fields are filled only
// for the strategy they belong to; the rest stay zero / default.
struct GroupNTilePlan {
    // Always-valid fields
    GroupNTileStrategy strategy = GroupNTileStrategy::Sequential;
    matmul_algo_t algo = matmul_algo_t::aocl_dlp_blocked;
    int num_threads = 1;
    int nr_align = 1;
    bool fused_epilogue = false;

    // Per-thread N-slice floor (== `min_n_tile` argument of
    // ctx.execute_tile).  Set for StaticExpertTeams / ProportionalRounds / FixedTeamRounds.
    int min_n_tile = 1;

    // `topo.se_balanced_decode`: `min_n_tile` is the N-tile floor in whole
    // pack blocks and the N split spreads whole blocks evenly
    // (`aligned_n_split` balance mode).
    bool se_balanced = false;

    // (D) StaticExpertTeams parameters
    int decode_thr_per_expert = 0;
    int decode_total_threads = 0;

    // (A) ProportionalRounds / (B) FixedTeamRounds shared "rounds" parameters.
    // Threads per expert in a round is `n_thr_fixed` if non-zero
    // (FixedTeamRounds), else min(num_threads / round_size, max_n_thr)
    // (ProportionalRounds — proportional to round_size, capped by N-tile count).
    int batch_size = 0;
    int n_thr_fixed = 0;
    int max_n_thr = 0;

    // Optional permutation of expert indices used by ProportionalRounds /
    // FixedTeamRounds when assigning experts to rounds.  When
    // `expert_order_size == 0` callers use input order; when > 0 the
    // first `expert_order_size` slots of `expert_order` hold the
    // sorted permutation.  Populated by `fill_sorted_expert_order()`
    // when the planner enables M-descending sort: round time is
    // dominated by max(M) within the round, so sorting puts the
    // heaviest experts in the first round (where they would dominate
    // anyway) and pushes the lightest into the last round, minimising
    // sum_round(max_M).
    //
    // Stack-allocated to keep the hot path heap-free.  `kMaxExperts`
    // sets the upper bound on the in-place expert sort; workloads with
    // more experts skip the sort (perf optimisation, not a correctness
    // requirement) and fall through to input-order assignment.
    //
    // The alias is the planner-facing name of `kNTilePlanMaxExperts`.
    static constexpr int kMaxExperts = kNTilePlanMaxExperts;
    std::array<int, kMaxExperts> expert_order {};
    int expert_order_size = 0;

    // ── Per-expert thread count override (dual-use) ────────────────────
    // The array is populated by ONE of two disjoint producers, and
    // consumed by `execute_rounds` (via `variable_expert_teams` below)
    // and `tile_thread_count` (via the strict-stable safety branch).
    //
    // Producer 1 — AOCL strict-stable plan (`!use_custom &&
    //              get_grp_matmul_aocl_stable_ntile()`)
    //   `plan_group_n_tile` writes
    //     expert_thread_counts[e] = aocl_stable_n_thr(num_threads)
    //   for every active expert.  Implementation in
    //   `group_matmul_parallel_common.hpp::aocl_stable_n_thr` ignores
    //   its `N` parameter and returns a value derived solely from
    //   `num_threads` and `target_slots` — num_ops-, shape-, and
    //   phase-INDEPENDENT.  For a fixed model + OMP team size, the
    //   chosen value is invariant across calls regardless of per-call
    //   gating, strategy, batch size, or phase (prompt vs decode) —
    //   exactly what the AOCL reorder cache key (col_start, n_tile)
    //   needs to stay byte-identical across calls.  All entries are
    //   uniform (== stable); `variable_expert_teams` is left FALSE so
    //   `execute_rounds` takes its O(1) `tid / tpe` mapping.
    //
    // Producer 2 — CK Single-round remainder-distribute (Phase B /
    //              T4-simple), populated only when
    //              `use_custom == true` (gate enforced by
    //              `apply_round_pick`).
    //   `apply_round_pick` writes NON-uniform per-expert values:
    //   among experts whose per-expert N capacity can absorb one more
    //   thread (`N[e] / ab_min_tile >= base + 1`, i.e. the per-expert
    //   eligibility filter), the M-heaviest get `base + 1`; the
    //   remaining experts (eligible-but-not-heaviest, plus all
    //   ineligible experts) stay at `base`.  This lets
    //   `execute_rounds`' prefix-sum mapping saturate the full thread
    //   team instead of leaving `num_threads % num_ops` slots idle on
    //   uniform-N workloads, while preventing the surplus from landing
    //   on threads that cannot use it on non-uniform-N workloads.
    //   `variable_expert_teams` is set TRUE so the executor switches
    //   to the per-round prefix-sum thread→expert mapping.  Safe for
    //   CK because the pack cache is shape-keyed (full-N pack per
    //   expert), so per-expert thread variation does not destabilise
    //   the cache key.
    //
    // Consumer A — `execute_rounds`
    //   Reads `plan.variable_expert_teams` (not the array directly) to
    //   decide between uniform O(1) mapping and per-round prefix-sum
    //   scan.  Producer-2's flag triggers the scan; Producer-1 leaves
    //   the flag false and keeps the uniform fast path.
    //
    // Consumer B — `tile_thread_count`
    //   On the non-custom path (`!use_custom`), the safety-clamp
    //   branch fires when `expert_thread_counts[e] > 0` and returns
    //   `min({expert_thread_counts[e], N[e]/nr_align, team_size})`.
    //
    //   Producer 1 uses `plan.nr_align` (backend-determined and
    //   phase-independent) rather than `min_n_tile` (planner-derived
    //   from `max_M`, phase-dependent) for the inner clamp.  That
    //   keeps the AOCL reorder cache inputs free of phase-specific
    //   planner state.  The planner's narrow-N escape uses
    //   `topo.max_N` (not per-expert N), so for non-uniform-N callers
    //   a small-N expert may still hit `N[e] / nr_align < stable` and
    //   get clamped down — the cache key for THAT expert effectively
    //   becomes `(col_start, n_tile)` at the clamped tile count.  For
    //   uniform-N MoE workloads (the typical case) the clamp is a
    //   no-op and the cache key is byte-identical across calls; for
    //   non-uniform-N callers the byte-identical invariant holds only
    //   for the experts at full `stable` capacity.
    //
    //   On the custom path (`use_custom`), this branch is unreachable
    //   regardless of the array state — Producer 2's values flow into
    //   `tile_thread_count` via the dynamic-tile branch with
    //   `team_size = expert_thread_counts[e]` set by
    //   `execute_rounds`' prefix-sum scan.
    //
    // Sentinel: an all-zero array means "no producer ran" — both
    // consumers take their respective default fast paths.
    std::array<int16_t, kMaxExperts> expert_thread_counts {};

    // When the env `ZENDNNL_GRP_MATMUL_N_ORDER` is 0 (auto), the picker
    // resolves a concrete sub-mode and stashes it here for APILOG
    // transparency.  Left at -1 when the env was explicitly set
    // (no auto-resolution performed).
    int auto_resolved_order = -1;

    // Tight-dst fused-epilogue switch.  Set to true at `n_tile_execute`
    // entry when `fused_epilogue=swiglu` AND the caller's dst is a
    // tight [M, I]-layout buffer (ldc[0] < N[0]).  Triggers the
    // per-thread-scratch + out-of-place swiglu flow inside `execute_tile`;
    // when false, the classic matmul-then-in-place-compact wide flow
    // runs.
    //
    // Contract when true: all experts have `ldc[e] == N[e] / 2`
    // (the fused-MoE caller allocates a uniform-stride arena).
    // `execute_*` skip the barrier + `apply_swiglu_oai()` pass because
    // the activation is already fused into `execute_tile`.
    bool tight_fused_epilogue = false;

    // True iff the Phase B / T4-simple remainder-distribute populated
    // `expert_thread_counts[]` with NON-uniform per-expert values on
    // the CK Single-round path (the M-heaviest *eligible* experts —
    // those whose per-expert `N / ab_min_tile >= base + 1` — get
    // `base + 1`, the rest get `base`).
    //
    // Source of truth for `execute_rounds`'s thread→expert mapping
    // decision: `execute_rounds` checks THIS flag (and only this
    // flag) to switch between the per-round prefix-sum scan
    // (`variable_expert_teams == true`) and the O(1)
    // `tid / thr_per_expert` div/mod (`variable_expert_teams == false`).
    // An earlier sentinel approach inferred "non-uniform allocation"
    // from `expert_thread_counts[0] > 0`, which is incorrect because
    // the strict-stable AOCL plan also populates that array (uniformly,
    // with `stable`).  Do NOT add new code that infers the mode from
    // the array contents — extend the explicit flag instead.
    //
    // Why not infer from the array: the strict-stable AOCL plan also
    // populates `expert_thread_counts[]` (uniformly, with `stable`)
    // so `tile_thread_count` can take its safety-clamp branch.  The
    // executor must NOT take the prefix-sum scan on that uniform plan
    // — it would walk `O(round_size)` per thread per round instead of
    // the O(1) div/mod path, all while every per-expert value equals
    // `n_thr_fixed`.  This flag distinguishes the two cases by intent
    // rather than by value inspection.
    //
    // Set true only by `apply_round_pick` when ALL of:
    //   * pick == Single
    //   * use_custom (CK path) — uniform safety re-clamps require this
    //   * remainder > 0 && remainder < num_ops
    //   * (base + 1) <= min(ccd_size, max_tiles)        — outer cap
    //   * eligible_count > 0 after the per-expert
    //     N-capacity filter (`N[e] / ab_min_tile >= base + 1`) — at
    //     least one expert must be able to absorb the extra thread.
    //     If every M-heaviest candidate fails the filter the planner
    //     falls back to the uniform-`base` allocation; the flag stays
    //     false and the executor takes the O(1) `tid / thr_per_expert`
    //     mapping (bit-for-bit identical to pre-Phase-B behaviour).
    bool variable_expert_teams = false;
};

// =====================================================================
// Section P.4 — Round-scheduler cost-model types
// =====================================================================
//
// Cost-model candidate parameters for the (B) FixedTeamRounds round
// scheduler.  Three competing shapes — Single / Multi / Balanced —
// share derivations (max_tiles, capped_batch) and each carry their
// own n_thr / batch / round count + an estimated wall time the
// picker compares.  Filled by `build_round_candidates()` and
// consumed by `pick_round_strategy()` + `apply_round_pick()`.
struct RoundCandidates {
    // Shared derivations
    int max_tiles = 0;
    int capped_batch = 0;

    // Per-candidate parameters
    int n_thr_single = 0;
    bool single_eligible = false;
    double wall_single = 0.0;

    int n_thr_multi = 0;
    int batch_multi = 0;
    int n_rounds_multi = 0;
    double wall_multi = 0.0;

    int balanced_batch = 0;
    double wall_balanced = 0.0;
};

// Round-scheduler choice picked from `RoundCandidates` by either the
// auto cost model or the `ZENDNNL_GRP_MATMUL_N_ROUNDS` env knob.
enum class RoundPick { SingleRound, MultiRound, BalancedRounds };

// =====================================================================
// Section P.5 — Test-only snapshot of the planner's Phase B output
// =====================================================================
//
// Locks down the heaviest-first / eligibility-filter behaviour of
// `apply_round_pick`'s Phase B body: the end-to-end correctness test
// in `test_algos.cpp` cannot directly observe per-expert thread
// assignments, so the snapshot below captures the relevant subset of
// the plan on the next `n_tile_execute()` call when capture is armed.
//
// Tests arm capture by storing `true` to `s_capture_phase_b`, then
// invoke `group_matmul_direct` with shapes that route to ALGO 3.
// `n_tile_execute` checks the flag right after the planner returns and,
// if armed, atomically swaps it back to false (one-shot capture) and
// copies the relevant plan fields into `s_last_phase_b_snapshot`.
//
// Single-process scope; safe for single-threaded gtests.  The flag is
// written once (test) and consumed once (library) per logical capture
// cycle, so a relaxed atomic exchange suffices.
namespace test_api {

struct PhaseBSnapshot {
    bool valid = false;
    bool variable_expert_teams = false;
    GroupNTileStrategy strategy = GroupNTileStrategy::Sequential;
    int batch_size = 0;
    int n_thr_fixed = 0;
    // Per-expert thread counts at indices [0, num_ops_active);
    // remaining slots stay zero.
    int num_ops_active = 0;
    std::array<int16_t, GroupNTilePlan::kMaxExperts> expert_thread_counts {};
    int min_n_tile = 0;
    bool se_balanced = false;
};

ZENDNNL_INLINE_DATA std::atomic<bool> s_capture_phase_b ZENDNNL_INLINE_INIT(
        {false});
ZENDNNL_INLINE_DATA PhaseBSnapshot s_last_phase_b_snapshot;

} // namespace test_api

// ── Target tile COUNT → pack-aligned tile WIDTH ──────────────────────
// Shared sizing tail for `se_adaptive_min_n_tile` and `ccd_fill_min_n_tile`,
// which differ only in how `target_tiles` is derived.  Two regimes,
// selected by the K:N aspect ratio:
//
//   K >= N (reduction-bound): smallest pack-aligned tile with
//         ceil(N/tile) <= target_tiles — maximum parallelism for the deep-K
//         reduction, and a ragged tail is cheap next to the K work.
//   K <  N (bandwidth-bound): largest EXACT pack-aligned divisor of N
//         yielding <= target_tiles slices — an even column split, so no
//         ragged tile becomes the critical path.
//
// Rounding UP to a `pack_nr` multiple in both regimes is what satisfies the
// CK `N % pack_nr == 0` contract.
inline int n_tile_from_target_count(const GroupNTileTopology &topo,
        int phase_cap, int target_tiles, int floor) {
    constexpr int kNTileAlign = 32; // pack_nr for the bf16/int8 CK path
    if (target_tiles < 1) target_tiles = 1;

    if (topo.max_K >= topo.max_N) {
        int tile = (topo.max_N + target_tiles - 1) / target_tiles; // ceil
        tile = ((tile + kNTileAlign - 1) / kNTileAlign)
                * kNTileAlign; // round UP
        if (tile < floor) tile = floor;
        if (tile > phase_cap) tile = phase_cap;
        return tile;
    }

    // Output-dominant: larger `t` = more tiles = more parallelism, so scan
    // from the target down and take the first exact, in-range, pack-aligned
    // divisor.
    for (int t = target_tiles; t >= 1; --t) {
        if (topo.max_N % t != 0) continue;
        const int cand = topo.max_N / t;
        if (cand % kNTileAlign == 0 && cand >= floor && cand <= phase_cap) {
            return cand;
        }
    }
    // No exact pack-aligned divisor in [floor, phase_cap] (e.g. N=37888 =
    // 2^10*37).  Returning `phase_cap` would spill past one thread-wave —
    // N=37888/512 = 74 tiles on 64 threads makes 10 cores run a second tile
    // and doubles the critical path — so size for ONE wave instead.  This is
    // the single branch that may exceed `phase_cap`, deliberately: a
    // bandwidth-bound kernel only gains with width, and the ragged final
    // slice is SMALLER than the rest, so it never becomes the critical path.
    int tile = (topo.max_N + target_tiles - 1) / target_tiles; // ceil
    tile = ((tile + kNTileAlign - 1) / kNTileAlign) * kNTileAlign; // round UP
    if (tile < floor) tile = floor;
    return tile;
}

} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // ZENDNNL_GROUP_MATMUL_N_TILE_PLANNER_HPP
