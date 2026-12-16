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

/// Group MatMul direct — public entry point and input validation.
///
/// Implementation details:
///   - selection/group_matmul_dispatch.cpp — parallel expert dispatch (OMP).
///   - epilogue/group_matmul_moe_postop.cpp — optional MoE weighted-reduce post-op.

#include <algorithm>
#include <cstring>
#include <memory>
#include <sstream>
#include <vector>

#include "../lowoha_matmul_utils.hpp"
#include "common/detect_internal_alloc.hpp"
#include "common/group_matmul_parallel_common.hpp"
#include "custom_kernel/pack.hpp"
#include "group_matmul_direct.hpp"
#include "lowoha_operators/common/omp_thread_control.hpp"
#include "lowoha_operators/common/operator_instrumentation.hpp"
#include "lowoha_operators/matmul/auto_tuner/auto_tuner.hpp"
#include "lowoha_operators/matmul/ggml_weight_unpack.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_pack.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_weight_cache.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/native_weight_routes.hpp"
#include "lowoha_operators/matmul/quantization/reorder_quantization.hpp"
#include "lowoha_operators/matmul/unreorder_cache.hpp"
#include "multi_expert/ntile_flat_parallel/ntile_flat_parallel.hpp"
#include "selection/algo_select.hpp"
#include "selection/mxfp4_route.hpp"
#include "single_expert/single_expert_route.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {

using namespace zendnnl::ops;
using zendnnl::common::op_instrumentation;
using zendnnl::common::size_of;

namespace {

// ───────────────────────────────────────────────────────────────────────
// File-local helpers for the size + prepack-extras predicates shared
// between the diagnostic validator and the always-on inline guard.
//
// `size_check_ctx::fail(s)`:
//   Returns true iff the vector size `s` violates the per-call sizing
//   contract.  In legacy mode (no framework opt-in via
//   `params[0].active_matmul > 0`) it returns `s != num_ops` —
//   strict equality, preserves the original reject-oversized-vectors
//   behaviour bit-for-bit.  In opt-in mode it returns `s < num_ops`,
//   accepting the prepack-extras tail (s ≥ num_ops).
//
//   Lifted from two open-coded copies of `size_bad` /
//   `inline_size_bad` lambdas in `validate_group_matmul_direct_inputs`
//   (Phase A diagnostic) and `group_matmul_direct(...)` (always-on
//   inline guard).  Behaviour is identical; this struct just gives
//   one source of truth.
struct size_check_ctx {
    size_t num_ops;
    bool relaxed;
    constexpr bool fail(size_t s) const noexcept {
        return relaxed ? (s < num_ops) : (s != num_ops);
    }
};

// `prepack_extras_metadata_undersized(...)`:
//   Returns true iff at least one weight-side metadata vector is
//   shorter than `total_matmul` (only checked when the framework
//   opted in via `total_matmul > active_matmul`).  The prepack
//   module iterates `[0, total_matmul)` over six vectors (weight,
//   K, N, ldb, transB, is_weights_const) and silently truncates the
//   warm to `min(total_matmul, vec.size())` if any is shorter.
//
//   `out_first_failure` (nullable) is populated with `{name, got,
//   need}` for the first vector that failed so the diagnostic site
//   can `log_error` with a precise message.  Pass nullptr from the
//   inline always-on path; both paths return the same boolean.
struct undersized_info {
    const char *name;
    size_t got;
    size_t need;
};

inline bool prepack_extras_metadata_undersized(
        const std::vector<const void *> &weight, const std::vector<int> &K,
        const std::vector<int> &N, const std::vector<int> &ldb,
        const std::vector<bool> &transB,
        const std::vector<bool> &is_weights_const, size_t total_matmul,
        undersized_info *out_first_failure /* nullable */) {
    auto under = [&](const char *name, size_t got) -> bool {
        if (got < total_matmul) {
            if (out_first_failure != nullptr) {
                *out_first_failure = {name, got, total_matmul};
            }
            return true;
        }
        return false;
    };
    if (under("weight", weight.size())) { return true; }
    if (under("K", K.size())) { return true; }
    if (under("N", N.size())) { return true; }
    if (under("ldb", ldb.size())) { return true; }
    if (under("transB", transB.size())) { return true; }
    if (under("is_weights_const", is_weights_const.size())) { return true; }
    return false;
}

// ───────────────────────────────────────────────────────────────────────
// Diagnostic-mode unified input validation for group_matmul_direct.
//
// Two-tier validation contract:
//
//   (i)  This function — `validate_group_matmul_direct_inputs` —
//        owns the FULL Phase A-G input contract with rich
//        `log_error` diagnostics.  Wrapped in
//        `op_instrumentation::validate(...)`, whose gate defaults
//        to ENABLED; the body therefore runs on first call unless
//        `ZENDNNL_DIAGNOSTICS_ENABLE=0` was captured at process
//        start.  Production deployments that disable diagnostics
//        explicitly skip the entire body.
//
//   (ii) The dispatch body (`group_matmul_direct(...)` below) carries
//        an always-on inline guard that runs the SUBSET of Phase A
//        rules required for production memory-safety even when
//        diagnostics are off: empty-vector reject, parallel-only-
//        feature reject, per-vector size consistency, prepack-extras
//        weight-side metadata length, and gated-act `ldc` uniformity.
//        It returns `status_t::failure` without log_error so the
//        production CPU cost stays at ~20 O(1) checks per call.  The
//        full per-element / fused-MoE / moe-postop contracts (Phases
//        B-G) live ONLY here, behind the diagnostics gate.
//
//        See `group_matmul_direct(...)` lines around "Always-on
//        safety guards" for the inline subset.
//
// Phases (each short-circuits on failure so the diagnostic message
// is closest to the failing rule):
//
//   A  Input shapes & mode-feature compatibility
//        empty / size mismatch / src.size() ∈ {1, num_ops} /
//        weighted_reduce ⋅ gated_act ⋅ fused_moe → parallel-mode-only
//
//   B  Sequential mode (src.size() == 1)
//        per-element non-null + positive dims, uniform M, K[i]==N[i-1]
//
//   C  Parallel mode (src.size() == num_ops)
//        per-element dim sanity (M ≥ 0, N/K > 0); active-expert
//        non-null pointers (skip null-check on M[i]==0 inactive slots
//        — fused MoE workloads legitimately pass nullptr there)
//
//   D  Gated activation (parallel mode only)
//        f32/bf16/f16 dst, uniform dst dtype, even N
//
//   E  Row-major layout when fusing (parallel mode only)
//        layout[i] ∈ {'r','R'} when gated_act or fused_moe is active
//
//   F  Fused MoE (parallel mode only)
//        per-expert vector sizes; active-expert non-null pointers;
//        N_down/ldb_down/ldc_down range; bias_dt_down vs bias_down;
//        uniform N_down when also paired with weighted_reduce
//
//   G  MoE post-op
//        uniform N (or N_down if fused) and uniform dst dtype across
//        experts; validate_group_matmul_moe_postop with the correct D
// ───────────────────────────────────────────────────────────────────────
status_t validate_group_matmul_direct_inputs(const std::vector<char> &layout,
        const std::vector<bool> &transA, const std::vector<bool> &transB,
        const std::vector<int> &M, const std::vector<int> &N,
        const std::vector<int> &K, const std::vector<float> &alpha,
        const std::vector<const void *> &src, const std::vector<int> &lda,
        const std::vector<const void *> &weight, const std::vector<int> &ldb,
        const std::vector<const void *> &bias, const std::vector<float> &beta,
        const std::vector<void *> &dst, const std::vector<int> &ldc,
        const std::vector<bool> &is_weights_const,
        const std::vector<matmul_params> &params,
        const group_matmul_moe_postop_params *weighted_reduce,
        const grp_matmul_gated_act_params *gated_act,
        const grp_matmul_fused_moe_params *fused_moe) {

    // ── Phase A ─ input shapes & mode-feature compatibility ────────────
    if (M.empty() || params.empty() || src.empty()) {
        log_error("group_matmul_direct: required input vector is empty");
        return status_t::failure;
    }

    // Active-set count.  When the framework signals via
    // `params[0].active_matmul` we honour that as the matmul-processing
    // count (the K fired experts are stored contiguously at the start
    // of every per-expert vector).  Legacy callers that don't fill the
    // field see `active_matmul == 0` and fall back to the original
    // convention of deriving from `M.size()`, so behaviour is
    // bit-identical for any caller that hasn't opted in.  See
    // `matmul_params` in `lowoha_common.hpp` for the field semantics.
    //
    // Contract checks for opt-in callers (active_matmul > 0):
    //   - `active_matmul <= M.size()` — the firing experts must fit
    //     inside the supplied input-side metadata.  Two sizing
    //     patterns are both legitimate:
    //         M.size() == active_matmul                  (compact;
    //                                                     benchdnn,
    //                                                     compact-form
    //                                                     frameworks),
    //         M.size() == total_matmul with M[active..total)=0 placeholders
    //                                                    (padded; gtests).
    //     Reject `active_matmul > M.size()` to avoid silently dropping
    //     work — that direction is unambiguously a caller bug.
    //   - `total_matmul == 0 || total_matmul >= active_matmul` —
    //     specifying fewer total experts than firing experts is
    //     logically impossible.  Reject early so the size validator
    //     and prepack module aren't asked to reconcile a contract
    //     they cannot satisfy.
    const bool framework_opt_in
            = (!params.empty() && params[0].active_matmul > 0);
    if (framework_opt_in) {
        const uint32_t am = params[0].active_matmul;
        const uint32_t tm = params[0].total_matmul;
        if (am > M.size()) {
            log_error("group_matmul_direct: params[0].active_matmul=", am,
                    " exceeds M.size()=", M.size(),
                    " (firing experts must have input-side metadata)");
            return status_t::failure;
        }
        if (tm > 0 && tm < am) {
            log_error("group_matmul_direct: params[0].total_matmul=", tm,
                    " must be >= active_matmul=", am,
                    " (total experts cannot be less than firing experts)");
            return status_t::failure;
        }
    }
    const size_t num_ops = framework_opt_in
            ? static_cast<size_t>(params[0].active_matmul)
            : M.size();

    // A lone expert (a single op supplied with one shared src) is a genuine
    // single matmul, NOT a sequential chain — a chain needs >= 2 ops, each
    // feeding the next.  `group_matmul_direct` routes such a call through the
    // PARALLEL grouped dispatch (see `single_expert_parallel` there), so it
    // is validated under the parallel-mode rules (Phases C-G) below rather
    // than the sequential rules (Phase B).  This is what lets a lone expert
    // legally carry the fused_moe / gated_act "matmul + activation + matmul"
    // pipeline: with one op the plain-GEMM semantics of the two modes are
    // identical, and only the parallel path implements Op2 / activation.
    const bool single_expert_parallel = (src.size() == 1 && num_ops == 1);

    // Fused-MoE internal-alloc detection — INDEPENDENT per side.
    //
    // Op1 (dst[])         and Op2 (fused_moe->dst_down[]) are detected
    // SEPARATELY so all four caller patterns work:
    //
    //   dst[]     | dst_down[] | Op1 destination     | Op2 destination
    //   ───────── | ────────── | ─────────────────── | ───────────────────
    //   no        | no         | library Op1 arena   | in-place src reuse
    //   no        | yes        | library Op1 arena   | caller's dst_down
    //   yes       | no         | caller's dst        | in-place src reuse
    //   yes       | yes        | caller's dst        | caller's dst_down
    //
    // Each side rejects the mixed-null state (some entries null,
    // others non-null) — that's an unambiguous contract break we
    // cannot disambiguate.  The active-range sweep skips a prepack-
    // extras tail of trailing nullptr placeholders that is otherwise
    // legitimate; the caller-side detection in
    // `group_matmul_fused_moe_execute` runs the same predicate via
    // the shared `detect_internal_alloc` helper.
    using zendnnl::lowoha::matmul::group_matmul_internal::detect_internal_alloc;
    using zendnnl::lowoha::matmul::group_matmul_internal::internal_alloc_mode;
    auto run_detect = [&](const std::vector<void *> &v, const char *name,
                              bool *out_internal) -> status_t {
        const status_t st = detect_internal_alloc(v, num_ops,
                /*fused_moe_present=*/(fused_moe != nullptr),
                internal_alloc_mode::active_range, out_internal);
        if (st != status_t::success) {
            log_error("group_matmul_direct: fused_moe ", name,
                    " has a mixed "
                    "null/non-null state — every active entry must be "
                    "either nullptr (library-managed) or non-null "
                    "(caller-allocated).  Mixing the two would silently "
                    "route some experts to library-managed and others "
                    "to caller-allocated, ignoring the non-null entries.");
        }
        return st;
    };
    bool fused_op1_internal = false;
    bool fused_op2_internal = false;
    if (run_detect(dst, "dst", &fused_op1_internal) != status_t::success) {
        return status_t::failure;
    }
    if (fused_moe != nullptr) {
        if (run_detect(fused_moe->dst_down, "dst_down", &fused_op2_internal)
                != status_t::success) {
            return status_t::failure;
        }
    }

    // Vector sizes — strict equality for legacy callers (preserves the
    // original behaviour exactly, including rejection of accidentally
    // oversized vectors), relaxed to "≥ num_ops" only when the framework
    // opted in via `params[0].active_matmul > 0`.  In the relaxed mode
    // the framework can pass weight-side metadata at total_matmul (full
    // expert table for prepack) while input-side vectors stay at
    // active_matmul (or vice-versa); the dispatch still iterates
    // `[0, num_ops)` only.
    const size_check_ctx size_ctx {/*num_ops=*/num_ops,
            /*relaxed=*/(!params.empty() && params[0].active_matmul > 0)};
    auto size_bad = [&](size_t s) { return size_ctx.fail(s); };
    if (size_bad(N.size()) || size_bad(K.size()) || size_bad(weight.size())
            || size_bad(lda.size()) || size_bad(ldb.size())
            || size_bad(layout.size()) || size_bad(transA.size())
            || size_bad(transB.size()) || size_bad(alpha.size())
            || size_bad(beta.size()) || size_bad(bias.size())
            || size_bad(is_weights_const.size()) || size_bad(params.size())
            || (!fused_op1_internal
                    && (size_bad(dst.size()) || size_bad(ldc.size())))) {
        log_error(
                "group_matmul_direct: vector size mismatch, num_ops=", num_ops);
        return status_t::failure;
    }

    // Prepack-extras contract (mirrors the always-on inline guard in
    // `group_matmul_direct(...)`): when the framework opts in with
    // `total_matmul > active_matmul` the prepack module iterates
    // `[0, total_matmul)` over the weight-side metadata vectors.  If
    // any of these is shorter than `total_matmul`, the warmer's
    // `bound = std::min({total_count, weight.size(), K.size(), N.size(),
    // ldb.size(), transB.size()})` silently truncates the warm — un-
    // warmed experts then trigger a runtime reorder spike when they
    // first become active, defeating eager prepack.  Reject up front
    // with a precise diagnostic so framework integrators can tell at a
    // glance which vector was undersized.  Diagnostic-only path
    // (gated by ZENDNNL_DIAGNOSTICS_ENABLE, default ON; bypassed only
    // when explicitly set to "0"); the always-on inline guard returns
    // the same failure without the log_error when diagnostics are
    // disabled.
    if (size_ctx.relaxed && params[0].total_matmul > params[0].active_matmul) {
        undersized_info first_failure {};
        if (prepack_extras_metadata_undersized(weight, K, N, ldb, transB,
                    is_weights_const,
                    /*total_matmul=*/params[0].total_matmul, &first_failure)) {
            log_error("group_matmul_direct: ", first_failure.name,
                    ".size()=", first_failure.got,
                    " < total_matmul=", first_failure.need,
                    " — prepack-extras contract requires every weight-side "
                    "metadata vector (weight, K, N, ldb, transB, "
                    "is_weights_const) to be sized to at least total_matmul "
                    "so the prepack module can warm every advertised "
                    "expert without silent truncation");
            return status_t::failure;
        }
    }

    // Internal-alloc tightening: dst / ldc / ldc_down must be EITHER
    // empty (library owns the buffer) OR sized to at least num_ops
    // (caller passes all-null placeholders, possibly with prepack-
    // extras tail).  Op1 side gates on `fused_op1_internal`; Op2's
    // ldc_down on `fused_op2_internal`.  Reject in-between sizes that
    // suggest a malformed caller intent.
    if (fused_op1_internal) {
        if (!dst.empty() && size_bad(dst.size())) {
            log_error(
                    "group_matmul_direct: fused_moe Op1 internal-alloc "
                    "requires "
                    "dst to be empty or sized to num_ops; got dst.size()=",
                    dst.size(), ", num_ops=", num_ops);
            return status_t::failure;
        }
        if (!ldc.empty() && size_bad(ldc.size())) {
            log_error(
                    "group_matmul_direct: fused_moe Op1 internal-alloc "
                    "requires "
                    "ldc to be empty or sized to num_ops; got ldc.size()=",
                    ldc.size(), ", num_ops=", num_ops);
            return status_t::failure;
        }
    }
    if (fused_op2_internal) {
        if (!fused_moe->ldc_down.empty()
                && size_bad(fused_moe->ldc_down.size())) {
            log_error(
                    "group_matmul_direct: fused_moe internal-alloc requires "
                    "ldc_down to be empty or sized to num_ops; got "
                    "ldc_down.size()=",
                    fused_moe->ldc_down.size(), ", num_ops=", num_ops);
            return status_t::failure;
        }
    }
    if (src.size() != 1 && size_bad(src.size())) {
        log_error("group_matmul_direct: src.size() must be 1 or num_ops");
        return status_t::failure;
    }
    // weighted_reduce / gated_act / fused_moe are parallel-only for a REAL
    // sequential chain (src.size() == 1 with >= 2 ops).  A lone expert
    // (single_expert_parallel) is dispatched through the parallel path, so
    // it may carry all three.
    if (weighted_reduce != nullptr && src.size() == 1
            && !single_expert_parallel) {
        log_error(
                "group_matmul_direct: moe_postop (weighted reduce) is only "
                "supported in parallel mode");
        return status_t::failure;
    }
    if (gated_act != nullptr && gated_act->act != grp_matmul_gated_act_t::none
            && src.size() == 1 && !single_expert_parallel) {
        log_error(
                "group_matmul_direct: gated_act is only supported in parallel "
                "mode");
        return status_t::failure;
    }
    if (fused_moe != nullptr && src.size() == 1 && !single_expert_parallel) {
        log_error(
                "group_matmul_direct: fused_moe is only supported in parallel "
                "mode");
        return status_t::failure;
    }
    if (fused_moe != nullptr && fused_moe->down_weight.empty()) {
        log_error(
                "group_matmul_direct: fused_moe is non-null but down_weight is "
                "empty; pass nullptr to disable");
        return status_t::failure;
    }

    // MXFP4: every active expert must meet the single-matmul contract.  A
    // call that mixes weight types, or a sequential chain, is refused by
    // `grp_matmul_mxfp4_admit`, which runs with diagnostics off too.
    if (grp_matmul_is_mxfp4(M, params, num_ops)) {
        for (size_t i = 0; i < num_ops; ++i) {
            if (M[i] <= 0 || params[i].dtypes.wei != data_type_t::f4_e2m1)
                continue;
            if (validate_mxfp4_inputs(params[i], M[i], N[i], K[i],
                        /*Batch_A=*/1, /*Batch_B=*/1, is_weights_const[i])
                    != status_t::success) {
                log_error("group_matmul_direct: MXFP4 operation ", i,
                        " does not meet the MXFP4 contract");
                return status_t::failure;
            }
        }
    }

    // ── Phase B ─ sequential mode per-element rules ────────────────────
    // A lone expert (single_expert_parallel) is NOT a chain — fall through
    // to the parallel per-element rules (Phase C+) so it validates the same
    // way it dispatches.
    if (src.size() == 1 && !single_expert_parallel) {
        if (src[0] == nullptr) {
            log_error("group_matmul sequential: null src pointer");
            return status_t::failure;
        }
        for (size_t i = 0; i < num_ops; ++i) {
            if (weight[i] == nullptr || dst[i] == nullptr) {
                log_error("group_matmul sequential: null pointer at operation ",
                        i);
                return status_t::failure;
            }
            if (M[i] <= 0 || N[i] <= 0 || K[i] <= 0) {
                log_error(
                        "group_matmul sequential: invalid dimensions at "
                        "operation ",
                        i, ": M=", M[i], ", N=", N[i], ", K=", K[i]);
                return status_t::failure;
            }
        }
        for (size_t i = 1; i < num_ops; ++i) {
            if (M[i] != M[0]) {
                log_error(
                        "group_matmul sequential: M must be constant across "
                        "layers, "
                        "M[0]=",
                        M[0], ", M[", i, "]=", M[i]);
                return status_t::failure;
            }
            if (K[i] != N[i - 1]) {
                log_error(
                        "group_matmul sequential: dimension mismatch at layer ",
                        i, ": K[", i, "]=", K[i], " != N[", i - 1,
                        "]=", N[i - 1]);
                return status_t::failure;
            }
        }
        // Sequential path has no fused-MoE / gated-act / weighted_reduce variants
        // (Phase A already rejected those combos), so we are done.
        return status_t::success;
    }

    // ── Phase C ─ parallel mode per-element rules ──────────────────────
    // Inactive experts (M[i] == 0) are valid in MoE workloads — dispatch
    // short-circuits empty rows, so null pointers are harmless there.
    // dst[] is enforced non-null only in legacy mode; in fused-MoE
    // internal-alloc mode the library owns Op1 dst.
    for (size_t i = 0; i < num_ops; ++i) {
        if (M[i] < 0 || N[i] <= 0 || K[i] <= 0) {
            log_error("group_matmul parallel: invalid dimensions at operation ",
                    i, ": M=", M[i], ", N=", N[i], ", K=", K[i]);
            return status_t::failure;
        }
        if (M[i] > 0) {
            if (src[i] == nullptr || weight[i] == nullptr) {
                log_error(
                        "group_matmul parallel: null src/weight at active "
                        "operation ",
                        i);
                return status_t::failure;
            }
            if (!fused_op1_internal && dst[i] == nullptr) {
                log_error(
                        "group_matmul parallel: null dst at active operation ",
                        i);
                return status_t::failure;
            }
            // Per-group symmetric weight scale (`{G, N}` with G > 1) is
            // served by the AOCL sym-quant reorder, which requires K to
            // split evenly into G groups AND the resulting group size to
            // be a multiple of 4.  W4A8 has always checked this
            // (`validate_w4a8_inputs`); plain s8 `{G, N}` reached the same
            // reorder unchecked, so an exotic G produced a truncated or
            // misaligned group size and wrong numbers rather than a
            // refusal.  The constraint is the reorder's, not the weight
            // element type's, so validate both here.
            const auto &ws = params[i].quant_params.wei_scale;
            // Per-group along K is `{G, N}`: leading extent > 1 AND trailing
            // extent equal to the output width.  Matching `dims[1]` against
            // N is what separates it from a per-output-channel scale written
            // as a column vector (`{N, 1}`), which several frameworks emit
            // and which the full-N ALGOs serve correctly -- the AOCL post-op
            // classifies scales by element count, so `{N, 1}` is per-channel.
            // Testing `dims[1] > 1` instead would ALSO drop a genuine
            // `{G, 1}` scale on an N == 1 output and let a bad K/G reach the
            // sym-quant reorder unchecked.
            const bool per_group_wei = ws.buff != nullptr && ws.dims.size() == 2
                    && ws.dims[0] > 1
                    && ws.dims[1] == static_cast<int64_t>(N[i]);
            // Per-output-channel `{1, N}` reaches the SAME sym-quant reorder,
            // at a single group spanning all of K (`sym_quant_group_size`
            // returns `K / dims[0]`).  It is admitted by
            // `src_scale_is_collapsed_per_token` once the src scale collapses
            // to one element, which is every M == 1 decode expert, so the
            // reorder's multiple-of-4 group size has to be checked for this
            // shape too.  Keying the guard on `dims[0] > 1` alone left a
            // `K % 4 != 0` per-channel call reaching the reorder unchecked and
            // miscomputing instead of being refused.
            const bool per_channel_wei = ws.buff != nullptr
                    && ws.dims.size() == 2 && ws.dims[0] == 1
                    && ws.dims[1] == static_cast<int64_t>(N[i]);
            // A `{G, W}` whose width is neither N nor 1 is malformed: ALGO 3's
            // per-tile repack trusts `dims[1]` as the row pitch when gathering
            // a column slice, so a high-column tile would read past the end of
            // the scale buffer.  `W == 1` is excluded because that is the
            // per-channel column vector, not a broken per-group descriptor.
            if (ws.buff != nullptr && ws.dims.size() == 2 && ws.dims[0] > 1
                    && ws.dims[1] != static_cast<int64_t>(N[i])
                    && ws.dims[1] != 1) {
                log_error(
                        "group_matmul parallel: per-group weight scale at "
                        "operation ",
                        i, " has width ", ws.dims[1], " but N=", N[i],
                        "; a {G, N} scale must span the full output width");
                return status_t::failure;
            }
            // Scope: the multiple-of-4 group size is the AOCL sym-quant
            // REORDER's constraint, so it applies to s8 weights (and to W4A8,
            // which `validate_w4a8_inputs` already checks).  Plain s4/u4 WOQ
            // dequantises through `cvt_4bit_to_bf16` and reorders as bf16,
            // which imposes no alignment -- gating on the scale shape alone
            // refused valid WOQ calls at group sizes 1 and 2.
            const bool sym_quant_reorder_path
                    = params[i].dtypes.wei == data_type_t::s8;
            if ((per_group_wei || per_channel_wei) && sym_quant_reorder_path
                    && !quant_groups_are_whole_quads(K[i], ws.dims[0])) {
                log_error(
                        "group_matmul parallel: per-group symmetric quant at "
                        "operation ",
                        i,
                        " requires K divisible by G and K/G a multiple of "
                        "4 (K=",
                        K[i], ", G=", ws.dims[0], ")");
                return status_t::failure;
            }
            // `beta != 0` asks the GEMM to accumulate onto the destination.
            // On the paths that matmul into a per-thread scratch first -- the
            // ALGO 3 tight fused epilogue and Sequential's tight caller -- the
            // accumulation lands on `grow_scratch` memory, which is malloc'd
            // and never zeroed and is reused across tiles, experts and calls.
            // The result is `beta * <previous tile's bytes> + A·B`: NaNs or
            // plausible-looking garbage, varying run to run.
            //
            // The same applies to a library-owned Op1 arena in wide mode,
            // where accumulating onto a buffer the caller never wrote is not
            // a meaningful request in the first place.
            //
            // The code documents "accumulate semantics onto the tight dst are
            // undefined" but nothing enforced it, and the custom kernel's own
            // `beta != 0` refusal only pushes such a call onto exactly the
            // non-custom tight branch that reads the uninitialised bytes.
            if (beta[i] != 0.0f && (fused_op1_internal || ldc[i] < N[i])) {
                log_error("group_matmul parallel: beta=", beta[i],
                        " at operation ", i,
                        " is not supported on this destination.  Accumulation "
                        "requires a caller-owned destination the library has "
                        "not staged through scratch; a tight dst (ldc<N) and "
                        "the internally allocated fused-MoE arena both "
                        "accumulate onto uninitialised memory.  Pass beta=0.");
                return status_t::failure;
            }
        }
    }

    const bool run_gated_act = (gated_act != nullptr
            && gated_act->act != grp_matmul_gated_act_t::none);

    // ── Phase D ─ gated activation rules ───────────────────────────────
    if (run_gated_act) {
        const data_type_t act_dtype = params[0].dtypes.dst;
        if (act_dtype != data_type_t::f32 && act_dtype != data_type_t::bf16
                && act_dtype != data_type_t::f16) {
            log_error(
                    "group_matmul_direct: gated_act requires f32, bf16, or f16 "
                    "dst");
            return status_t::failure;
        }
        for (size_t i = 1; i < num_ops; ++i) {
            if (params[i].dtypes.dst != act_dtype) {
                log_error(
                        "group_matmul_direct: gated_act requires uniform dst "
                        "dtype");
                return status_t::failure;
            }
        }
        for (size_t i = 0; i < num_ops; ++i) {
            if (N[i] % 2 != 0) {
                log_error("group_matmul_direct: gated_act requires even N, N[",
                        i, "]=", N[i]);
                return status_t::failure;
            }
        }
    }

    // ── Phase E ─ row-major required when fusing ───────────────────────
    if (run_gated_act || fused_moe != nullptr) {
        for (size_t i = 0; i < num_ops; ++i) {
            if (layout[i] != 'r' && layout[i] != 'R') {
                log_error(
                        "group_matmul_direct: gated_act/fused_moe requires "
                        "row-major layout, layout[",
                        i, "]='", layout[i], "'");
                return status_t::failure;
            }
        }
    }

    // ── Phase F ─ fused MoE deep checks ────────────────────────────────
    if (fused_moe != nullptr) {
        // Mode (2) (internal-alloc) was detected up front by Phase A.  In
        // that mode dst_down / ldc_down are unused so their size and per-
        // element checks are skipped; instead we add a per-expert
        // lda[i] >= N_down[i] check (Op2 reuses src as its output).
        //
        // Mixed-state detection (defence-in-depth): Phase A's
        // `detect_internal` lambda already swept the active range for
        // each side and rejected mixed null/non-null.  This block re-
        // confirms the per-side invariant under DIAGNOSTICS, iterating
        // the active range only so a prepack-extras tail of trailing
        // nullptrs doesn't false-flag the active subset.
        if (fused_op1_internal) {
            const size_t dst_sweep = std::min<size_t>(num_ops, dst.size());
            for (size_t i = 0; i < dst_sweep; ++i) {
                if (dst[i] != nullptr) {
                    log_error(
                            "group_matmul_direct: fused_moe Op1 internal-alloc "
                            "requires every active dst[i] to be nullptr; "
                            "dst[",
                            i, "] is non-null.");
                    return status_t::failure;
                }
            }
        }
        if (fused_op2_internal) {
            const size_t dd_sweep
                    = std::min<size_t>(num_ops, fused_moe->dst_down.size());
            for (size_t i = 0; i < dd_sweep; ++i) {
                if (fused_moe->dst_down[i] != nullptr) {
                    log_error(
                            "group_matmul_direct: fused_moe Op2 internal-alloc "
                            "requires every active dst_down[i] to be nullptr; "
                            "dst_down[",
                            i, "] is non-null.");
                    return status_t::failure;
                }
            }
        }

        // fused_moe per-expert vectors — required regardless of which
        // side is internal-alloc (the dispatcher always needs the
        // down-side weight metadata).  Output-side vectors gated per
        // side: dst_down/ldc_down need only reach num_ops when Op2 is
        // caller-allocated.
        if (size_bad(fused_moe->down_weight.size())
                || size_bad(fused_moe->N_down.size())
                || size_bad(fused_moe->ldb_down.size())
                || size_bad(fused_moe->bias_down.size())
                || (!fused_op2_internal
                        && (size_bad(fused_moe->dst_down.size())
                                || size_bad(fused_moe->ldc_down.size())))) {
            log_error("group_matmul_direct: fused_moe vector size mismatch");
            return status_t::failure;
        }
        for (size_t i = 0; i < num_ops; ++i) {
            if (N[i] % 2 != 0) {
                log_error("group_matmul_direct: fused_moe requires even N, N[",
                        i, "]=", N[i]);
                return status_t::failure;
            }
            if (M[i] > 0) {
                if (fused_moe->down_weight[i] == nullptr) {
                    log_error("group_matmul_direct: fused_moe down_weight[", i,
                            "] is null at active expert");
                    return status_t::failure;
                }
                if (!fused_op2_internal && fused_moe->dst_down[i] == nullptr) {
                    log_error("group_matmul_direct: fused_moe dst_down[", i,
                            "] is null at active expert");
                    return status_t::failure;
                }
            }
            if (fused_moe->N_down[i] <= 0) {
                log_error("group_matmul_direct: fused_moe N_down[", i,
                        "]=", fused_moe->N_down[i], " must be positive");
                return status_t::failure;
            }
            // `op2_k_for_act` returns N for `act == none` (full passthrough)
            // and N/2 for any gated act (gate+up collapse).  Using the helper
            // keeps the validator in sync with `group_matmul_fused_moe.cpp`'s
            // execute path; the previous unconditional `N[i] / 2` here under-
            // restricted `ldb_down` for `act == none` callers (validator
            // accepted ldb_down = N/2 but the execute path needs ldb_down = N).
            const grp_matmul_gated_act_t act_for_op2 = run_gated_act
                    ? gated_act->act
                    : grp_matmul_gated_act_t::none;
            const int K_down_i = op2_k_for_act(N[i], act_for_op2);
            const int min_ldb = transB[i] ? K_down_i : fused_moe->N_down[i];
            if (fused_moe->ldb_down[i] < min_ldb) {
                log_error("group_matmul_direct: fused_moe ldb_down[", i,
                        "]=", fused_moe->ldb_down[i], " < required=", min_ldb);
                return status_t::failure;
            }
            // Op2 output stride invariant — gated on which side owns the
            // Op2 destination:
            //   * caller-allocated (op2_internal == false) — ldc_down[i]
            //     must accommodate the N_down write per row.
            //   * library-managed (op2_internal == true) — Op2 writes
            //     BACK into src[i] with stride lda[i], so lda[i] must
            //     accommodate N_down[i] instead.  Typical MoE has
            //     hidden_dim = K_input = N_down so this is naturally
            //     satisfied; we still check.
            if (!fused_op2_internal) {
                if (fused_moe->ldc_down[i] < fused_moe->N_down[i]) {
                    log_error("group_matmul_direct: fused_moe ldc_down[", i,
                            "]=", fused_moe->ldc_down[i],
                            " < N_down=", fused_moe->N_down[i]);
                    return status_t::failure;
                }
            } else {
                if (M[i] > 0 && lda[i] < fused_moe->N_down[i]) {
                    log_error(
                            "group_matmul_direct: fused_moe Op2 internal-alloc "
                            "requires lda[",
                            i, "]=", lda[i], " >= N_down[", i,
                            "]=", fused_moe->N_down[i],
                            " (Op2 reuses src as output)");
                    return status_t::failure;
                }
                // Op2 writes dst-typed elements into the caller's src[i] at
                // the same integer lda[i].  A narrower src element both
                // overruns the allocation and, since src[] holds per-expert
                // bases into one grouped buffer, runs into the next expert's
                // SOURCE rows.  A wider one is spacing-safe but leaves a
                // mixed src/dst fused-MoE config the dispatch does not
                // compute, so the predicate is dtype equality.  Mirrors gate
                // (G3) in group_matmul_fused_moe.cpp, which guards callers
                // that reach the executor without passing through here.
                if (M[i] > 0 && params[i].dtypes.src != params[i].dtypes.dst) {
                    log_error(
                            "group_matmul_direct: fused_moe internal-alloc "
                            "requires dtypes.src == dtypes.dst "
                            "when Op2 reuses src as output; params[",
                            i, "].dtypes.src=",
                            static_cast<int>(params[i].dtypes.src), " (",
                            size_of(params[i].dtypes.src), "B), params[", i,
                            "].dtypes.dst=",
                            static_cast<int>(params[i].dtypes.dst), " (",
                            size_of(params[i].dtypes.dst),
                            "B).  Pass an explicit fused_moe->dst_down[] "
                            "(caller-allocated Op2 dst) instead.");
                    return status_t::failure;
                }
            }
            if (fused_moe->bias_down[i] != nullptr
                    && fused_moe->bias_dt_down == data_type_t::none) {
                log_error("group_matmul_direct: fused_moe bias_down[", i,
                        "] is non-null but bias_dt_down is none");
                return status_t::failure;
            }
        }
        if (weighted_reduce != nullptr) {
            for (size_t i = 1; i < num_ops; ++i) {
                if (fused_moe->N_down[i] != fused_moe->N_down[0]) {
                    log_error(
                            "group_matmul_direct: fused_moe + moe_postop "
                            "(weighted reduce) requires "
                            "uniform N_down, N_down[0]=",
                            fused_moe->N_down[0], " N_down[", i,
                            "]=", fused_moe->N_down[i]);
                    return status_t::failure;
                }
            }
        }
    }

    // ── Phase G ─ MoE post-op rules ────────────────────────────────────
    if (weighted_reduce != nullptr) {
        for (size_t i = 1; i < num_ops; ++i) {
            if (N[i] != N[0]) {
                log_error(
                        "group_matmul_direct: moe_postop (weighted reduce) "
                        "requires "
                        "identical N "
                        "across experts");
                return status_t::failure;
            }
            if (params[i].dtypes.dst != params[0].dtypes.dst) {
                log_error(
                        "group_matmul_direct: moe_postop (weighted reduce) "
                        "requires "
                        "identical "
                        "dst "
                        "dtype across experts");
                return status_t::failure;
            }
        }
    }
    // Validate weighted_reduce with the correct D: N_down[0] when fused,
    // otherwise Op1's OUTPUT width -- which a gated activation halves.
    //
    // `dst[:, 0:N/2] = act(gate) * up` is the documented contract, and the
    // upper half is explicitly garbage afterwards.  Using N[0] here made the
    // weighted reduce sum N/2 activated columns followed by N/2 garbage ones,
    // and it rejected the caller who sized `ldc_output = N/2` correctly (the
    // post-op validator requires `ldc_output >= D`), pushing them to widen to
    // N and get a contaminated result that looked plausible.
    // `op2_k_for_act` is the same helper the fused path already uses to size
    // Op2's K, so the two agree by construction.
    const int moe_D = (fused_moe != nullptr && !fused_moe->N_down.empty())
            ? fused_moe->N_down[0]
            : op2_k_for_act(N[0],
                      (gated_act != nullptr) ? gated_act->act
                                             : grp_matmul_gated_act_t::none);
    if (validate_group_matmul_moe_postop(
                weighted_reduce, moe_D, params[0].dtypes.dst)
            != status_t::success) {
        return status_t::failure;
    }

    return status_t::success;
}

// The operation has a post-op the AOCL-DLP chain does not take
// (aocl_dlp_maps_post_op) and runs on AOCL-DLP: the group kernels pass every
// algorithm but oneDNN there (the reference among them), and the auto tuner
// unless oneDNN is its only candidate.
bool grp_operation_skips_post_op(const matmul_params &params) {
    bool unmapped = false;
    for (const auto &po : params.postop_)
        unmapped |= !aocl_dlp_maps_post_op(po.po_type);
    if (!unmapped) { return false; }
    // Grouped native prepacks never execute on oneDNN. They either derive CK
    // or are converted to AOCL, so an operation AOCL cannot map must be
    // rejected before either conversion instead of being admitted by the
    // process's nominal oneDNN selection.
    if (is_native_prepacked_weight(params)) return true;
    const auto on_onednn = [](matmul_algo_t a) {
        return ZENDNNL_DEPENDS_ONEDNN
                && (a == matmul_algo_t::onednn
                        || a == matmul_algo_t::onednn_blocked);
    };
    matmul_algo_t algo = grp_matmul_lowoha_algo(params);
    if (algo == matmul_algo_t::none) { algo = resolve_matmul_backend(); }
    if (algo != matmul_algo_t::auto_tuner) { return !on_onednn(algo); }
    const std::vector<matmul_algo_t> &candidates = get_algo_candidates();
    return !std::all_of(candidates.begin(), candidates.end(), on_onednn);
}

// ───────────────────────────────────────────────────────────────────────
// L1 APILOG helpers
//
// One log line per group_matmul_direct() call summarising every input
// the dispatch saw (shape + dtype + leading dims + per-expert
// uniformity flags) plus the dispatch decision (`mode`).  The line
// runs after the inner executor returns, so a model-level read top-to-
// bottom shows:
//   [L2 dispatch]  → [L3 executor]  → [L4 kernel]  → [L1]
// for every call.
//
// First-expert-only dumps (lda[0], ldb[0], …, wconst[0]) keep the line
// bounded for MoE workloads with many experts; when a value varies
// across experts we append a trailing "(*)" so readers see mixed state
// at a glance.  M is printed in full because it is the primary shape
// variance axis.
// ───────────────────────────────────────────────────────────────────────

template <typename T>
inline const char *uniformity_marker(const std::vector<T> &v) {
    for (size_t i = 1; i < v.size(); ++i)
        if (v[i] != v[0]) { return "(*)"; }
    return "";
}

/// The bytes an operation of `layout` reads from its raw weight: a
/// column-major weight spans as the row-major one of the other transB.
inline size_t raw_weight_bytes(const char layout, const matmul_params &p,
        const int K, const int N, const int ldb, const bool transB) {
    const bool row_trans = transB != (layout != 'r' && layout != 'R');
    return native::native_raw_weight_bytes(p.dtypes.wei, K, N, ldb, row_trans);
}

/// group_matmul_direct; with `from_matmul`, the one-operation group
/// matmul_direct forwards here, a dense matmul that keeps the grouped
/// dispatch below whatever N-tile flat parallel's request.
status_t run_group_matmul_direct(const std::vector<char> &layout,
        const std::vector<bool> &transA, const std::vector<bool> &transB,
        const std::vector<int> &M, const std::vector<int> &N,
        const std::vector<int> &K, const std::vector<float> &alpha,
        const std::vector<const void *> &src, const std::vector<int> &lda,
        const std::vector<const void *> &weight, const std::vector<int> &ldb,
        const std::vector<const void *> &bias, const std::vector<float> &beta,
        const std::vector<void *> &dst, const std::vector<int> &ldc,
        const std::vector<bool> &is_weights_const,
        const std::vector<matmul_params> &params,
        const group_matmul_moe_postop_params *weighted_reduce,
        const grp_matmul_gated_act_params *gated_act,
        const grp_matmul_fused_moe_params *fused_moe, const bool from_matmul) {
    // First: N-tile flat parallel publishes no pack for a call that a flush
    // overlaps from here on.
    const uint64_t ntile_flat_parallel_since
            = ntile_flat_parallel::flush_count();
    auto &flush_after_entry = zendnnl::lowoha::matmul::test_api::
            s_ntile_flat_parallel_flush_after_entry;
    if (flush_after_entry.load(std::memory_order_relaxed)
            && flush_after_entry.exchange(false, std::memory_order_relaxed)) {
        ntile_flat_parallel::flush();
    }

    // ── Always-on safety guards (O(1), production-live) ───────────────
    // The dispatch below indexes every input vector up to num_ops, so
    // an OOB on any of them in production (DIAGNOSTICS off) would be
    // undefined behaviour.  This guard runs the Phase-A subset of the
    // diagnostic validator (`validate_group_matmul_direct_inputs`)
    // unconditionally so production builds stay memory-safe even with
    // diagnostics off.  Five check classes below; each returns
    // `status_t::failure` without log_error so the production CPU
    // cost stays at ~20 O(1) checks per call (well below 1 µs,
    // negligible vs the GEMM):
    //
    //   (1) primary-vector emptiness — params[0] is dereferenced
    //       unconditionally for thread / dtype resolution.
    //   (2) parallel-mode-only feature rejection — weighted_reduce /
    //       gated_act / fused_moe are only supported when src.size()
    //       == num_ops (one src per expert).  Allowing any of them
    //       through in sequential mode (src.size() == 1) and then
    //       failing late is unsafe: e.g., fused_moe with empty dst[]
    //       would mark Op1 as library-managed, bypass the dst sizing
    //       check, then segfault in the sequential dispatch's dst[i]
    //       writes.  Reject up front before the per-side
    //       internal-alloc detection runs.
    //   (3) per-vector size consistency — every required vector must
    //       be sized to num_ops (with the dst / ldc exception for
    //       fused-MoE Op1-internal-alloc, and the dst_down / ldc_down
    //       exception for Op2-internal-alloc, where the caller
    //       legitimately leaves them empty and the library owns the
    //       respective destination).
    //   (4) prepack-extras weight-side metadata length — when the
    //       framework opts in via `total_matmul > active_matmul`, the
    //       six weight-side vectors (weight, K, N, ldb, transB,
    //       is_weights_const) must be sized to at least total_matmul
    //       so the prepack module's `min({...})` clamp cannot silently
    //       truncate the warm.
    //   (5) gated-act `ldc` uniformity — ALGO 3 n_tile_execute auto-
    //       engages from `ldc[0] < N[0]` and applies the tight/wide
    //       decision uniformly across experts; mixed states would
    //       OOB-write or leak undefined output.
    //
    // Phase B-G (per-element null / dimension / fused-MoE /
    // moe-postop) plus the rich `log_error` messages remain behind
    // the `ZENDNNL_DIAGNOSTICS_ENABLE` gate (default ON; disabled
    // only when explicitly set to `0`) and live in
    // `validate_group_matmul_direct_inputs()`.
    if (M.empty() || params.empty() || src.empty()) {
        return status_t::failure;
    }

    // Packed-format resolution reads the process MatMul policy. Force the
    // global configuration to consume ZENDNNL_MATMUL_ALGO before resolving an
    // `any` tag; otherwise a cold first grouped call can observe the
    // zero-initialized policy and disagree with weight_prepack_size().
    (void)zendnnl::common::zendnnl_platform_info();

    // ── Active-set count + single-expert routing predicate ───────────
    // `num_ops` (matmul-processing count; every dispatcher below iterates
    // `[0, num_ops)`) honours the framework's `params[0].active_matmul`
    // hint when set, else falls back to `M.size()` (legacy callers).
    // Computed here, once, so the always-on feature guards AND the dispatch
    // routing below share ONE `single_expert_parallel` verdict (no
    // duplicated formula, no stale copy).
    //
    // `single_expert_parallel`: a lone expert (one shared src, one op) is
    // NOT a sequential chain, so it is dispatched through the PARALLEL path
    // and MAY carry the fused_moe / gated_act "matmul + activation +
    // matmul" pipeline.  A real multi-op chain (`src.size() == 1,
    // num_ops > 1`) keeps this false, stays sequential, and has those
    // parallel-only features rejected.
    const size_t num_ops_input = M.size();
    if (params[0].active_matmul > 0
            && static_cast<size_t>(params[0].active_matmul) > num_ops_input) {
        log_error("group_matmul_direct: params[0].active_matmul=",
                params[0].active_matmul, " exceeds M.size()=", num_ops_input);
        return status_t::failure;
    }
    const size_t num_ops = (params[0].active_matmul > 0)
            ? static_cast<size_t>(params[0].active_matmul)
            : num_ops_input;
    const bool single_expert_parallel = (src.size() == 1 && num_ops == 1);

    // ── F16 ISA gate + reference-accum-type setup ────────────────────
    // The single-op path runs `kernel_select` per call, which both
    // ISA-gates F16 and publishes the AOCL-DLP F16 accumulator type to
    // the singleton config; the parallel group-matmul dispatch below
    // bypasses `kernel_select` entirely and goes straight to per-expert
    // execution, so without the same setup here:
    //
    //   1) F16 inputs would silently slip through to a kernel that
    //      touches F16 storage and produces undefined results on hosts
    //      without AVX-512-FP16.
    //   2) Tests (and any user) validating the F16 group-matmul output
    //      against the per-op reference would see systematic drift: the
    //      F16 AOCL kernels here accumulate in native F16, but the
    //      reference kernel reads `accum_type` from the singleton and
    //      defaults to F32 accumulation, yielding a different rounding
    //      profile.
    //
    // Run this scan once over `params[0..num_ops_input)` — every expert
    // shares the same F16 / non-F16 classification in practice (uniform
    // dtype per group is the documented contract for the F16 path), so
    // checking the first expert suffices for the ISA gate, and the
    // accum_type knob is a per-process singleton anyway. Iterate to be
    // safe against mixed-dtype callers and reject early on any F16
    // operand when the ISA is missing.
    const size_t f16_scan_n = std::min<size_t>(M.size(), params.size());

    // Per-expert predicates lifted out of the scan loop so the contract
    // ("any F16 operand?" + "AOCL-DLP F16 kernel?") reads as named
    // properties.  AOCL-DLP F16 GEMM accumulates in native F16; the
    // group qualifies for ref-accum=F16 publication only when *every*
    // F16-bearing expert routes through aocl_dlp / aocl_dlp_blocked.
    // Anything else (mixed algos, non-AOCL F16 kernels) falls back to
    // the F32 accum default so a stray non-AOCL expert can't poison the
    // reference comparison for the whole group.
    // `is_f16_op` gates the AVX-512-FP16 ISA check, so it must reflect
    // only the operands whose math actually needs that ISA: the GEMM
    // compute inputs/outputs (src / wei / dst).  Bias is intentionally
    // excluded — an f16 bias is widened to f32 in-kernel via VCVTPH2PS
    // (available with AVX-512F, NOT the AVX-512-FP16 ISA), so a bf16-compute
    // call carrying an f16 bias runs correctly on a non-FP16 host.  Including
    // bias here would falsely refuse that call with isa_unsupported.
    auto is_f16_op = [](const matmul_params &p) -> bool {
        return p.dtypes.src == data_type_t::f16
                || p.dtypes.wei == data_type_t::f16
                || p.dtypes.dst == data_type_t::f16;
    };
    auto is_aocl_dlp = [](const matmul_params &p) -> bool {
        return p.lowoha_algo == matmul_algo_t::aocl_dlp
                || p.lowoha_algo == matmul_algo_t::aocl_dlp_blocked;
    };

    bool any_f16_operand = false;
    // `true` is the AND identity; only consumed below when
    // `any_f16_operand` is also true, so the seed is never observed
    // for non-F16 groups.
    bool group_is_aocl_f16 = true;
    for (size_t i = 0; i < f16_scan_n; ++i) {
        const auto &p = params[i];
        if (!is_f16_op(p)) { continue; }
        any_f16_operand = true;
        group_is_aocl_f16 = group_is_aocl_f16 && is_aocl_dlp(p);
    }
    if (any_f16_operand
            && !zendnnl::common::zendnnl_platform_info()
                        .get_avx512_f16_status()) {
        apilog_warning(
                "group_matmul_direct: F16 data type is not supported on "
                "this platform (requires AVX-512-FP16).");
        return status_t::isa_unsupported;
    }
    if (any_f16_operand) {
        // Match the single-op behaviour: AOCL-DLP F16 → ref accum=F16,
        // everything else (incl. non-F16 paths) → F32. Restore F32
        // afterwards to avoid leaking F16 accum into a subsequent
        // non-F16 caller that reads the singleton.
        zendnnl::common::matmul_config_t::instance().set_accum_type(
                group_is_aocl_f16 ? data_type_t::f16 : data_type_t::f32);
    }

    // (2) Parallel-only features must not appear in sequential mode.
    // The same rejection lives in validate_group_matmul_direct_inputs
    // Phase A with richer log_error messages; promoting to always-on
    // closes a production-time crash window when diagnostics are off.
    // Emit the contract name in the error so rollout debugging from a
    // production log (no DIAGNOSTICS) still pinpoints which gate the
    // caller violated without needing to enable diagnostics and
    // reproduce.
    // Parallel-only features (weighted_reduce / gated_act / fused_moe) are
    // rejected ONLY for a REAL multi-op sequential chain
    // (src.size() == 1 && !single_expert_parallel, i.e. num_ops > 1): that
    // path has no Op2 / activation / weighted-reduce stage and would crash.
    // A lone expert (single_expert_parallel) and multi-expert parallel calls
    // both route to the parallel dispatch, which supports all three, so they
    // pass through here.
    if (src.size() == 1 && !single_expert_parallel) {
        if (weighted_reduce != nullptr) {
            log_error(
                    "group_matmul_direct: moe_postop (weighted reduce) is only "
                    "supported in parallel mode; got a multi-op sequential "
                    "chain "
                    "(src.size() == 1, num_ops > 1).  Either enable parallel "
                    "mode by supplying a per-expert src[] vector, or drop the "
                    "moe_postop argument.");
            return status_t::failure;
        }
        if (gated_act != nullptr
                && gated_act->act != grp_matmul_gated_act_t::none) {
            log_error(
                    "group_matmul_direct: gated_act is only supported in "
                    "parallel mode; got a multi-op sequential chain "
                    "(src.size() == 1, num_ops > 1).  Either enable parallel "
                    "mode or set gated_act->act = none.");
            return status_t::failure;
        }
        if (fused_moe != nullptr) {
            log_error(
                    "group_matmul_direct: fused_moe is only supported in "
                    "parallel mode; got a multi-op sequential chain "
                    "(src.size() == 1, num_ops > 1).  Pass fused_moe = nullptr "
                    "for sequential chains, or switch to parallel mode for MoE "
                    "workloads.");
            return status_t::failure;
        }
    }

    {
        // Active-set count for the inline strict guard.  Mirrors the
        // diagnostic validator's logic so production and DIAGNOSTICS
        // builds agree on what "size mismatch" means.  Legacy callers
        // that don't set `active_matmul` see `no == M.size()` and the
        // checks below use strict equality (preserves the original
        // reject-oversized-vectors behaviour bit-for-bit).  Only when
        // the framework opts in via `active_matmul > 0` do we relax to
        // `≥ no`, accepting the prepack-extras tail.
        const bool inline_relaxed
                = (!params.empty() && params[0].active_matmul > 0);
        const size_t no = inline_relaxed
                ? std::min<size_t>(params[0].active_matmul, M.size())
                : M.size();
        const size_check_ctx inline_ctx {/*num_ops=*/no,
                /*relaxed=*/inline_relaxed};
        auto inline_size_bad = [&](size_t s) { return inline_ctx.fail(s); };
        // Per-side internal-alloc detection — independent for Op1
        // (dst[]) and Op2 (fused_moe->dst_down[]).  O(1) inference from
        // [0] is sufficient for the inline guard; the diagnostic
        // validator already runs the active-range mixed-state sweep
        // via the same `detect_internal_alloc` helper in sweep mode.
        // Only valid in parallel mode (the sequential rejection above
        // already returned for src.size()==1 with fused_moe set, so we
        // never compute these in the unsafe case).
        using group_matmul_internal::detect_internal_alloc;
        using group_matmul_internal::internal_alloc_mode;
        bool inline_op1_internal = false;
        bool inline_op2_internal = false;
        detect_internal_alloc(dst, /*num_ops=*/no,
                /*fused_moe_present=*/(fused_moe != nullptr),
                internal_alloc_mode::first_slot, &inline_op1_internal);
        if (fused_moe != nullptr) {
            detect_internal_alloc(fused_moe->dst_down, /*num_ops=*/no,
                    /*fused_moe_present=*/true, internal_alloc_mode::first_slot,
                    &inline_op2_internal);
        }
        // else: inline_op2_internal stays false (no fused-MoE, no Op2).
        if (inline_size_bad(N.size()) || inline_size_bad(K.size())
                || inline_size_bad(weight.size()) || inline_size_bad(lda.size())
                || inline_size_bad(ldb.size()) || inline_size_bad(layout.size())
                || inline_size_bad(transA.size())
                || inline_size_bad(transB.size())
                || inline_size_bad(alpha.size()) || inline_size_bad(beta.size())
                || inline_size_bad(bias.size())
                || inline_size_bad(is_weights_const.size())
                || inline_size_bad(params.size())) {
            return status_t::failure;
        }
        // dst/ldc only required (sized to >= num_ops) when Op1 is
        // caller-allocated; same for dst_down/ldc_down vs Op2.
        if (!inline_op1_internal
                && (inline_size_bad(dst.size())
                        || inline_size_bad(ldc.size()))) {
            return status_t::failure;
        }
        if (fused_moe != nullptr && !inline_op2_internal
                && (inline_size_bad(fused_moe->dst_down.size())
                        || inline_size_bad(fused_moe->ldc_down.size()))) {
            return status_t::failure;
        }
        if (src.size() != 1 && inline_size_bad(src.size())) {
            return status_t::failure;
        }
        int caller_ck_pack_nr = 0;
        for (size_t e = 0; e < no; ++e) {
            if (M[e] <= 0 || params[e].mem_format_b != 'r') continue;
            if (!params[e].reorder_format.valid()) {
                log_error("group_matmul_direct: operation ", e,
                        " does not have a valid packed-weight format tag");
                return status_t::failure;
            }
            if (params[e].packing.pack_format_b != 0) {
                log_error("group_matmul_direct: operation ", e,
                        " cannot combine mem_format_b='r' with a GGML "
                        "pack_format_b descriptor");
                return status_t::failure;
            }
            if (!prepacked_format_algo_compatible(params[e])) {
                log_error("group_matmul_direct: operation ", e,
                        " packed format ",
                        packed_format_name(prepacked_weight_format(params[e])),
                        " does not match explicit matmul_algo=",
                        static_cast<int32_t>(params[e].lowoha_algo));
                return status_t::failure;
            }
            const packed_format format = prepacked_weight_format(params[e]);
            if (format == packed_format::native_brgemm) {
                const data_type_t storage_dt
                        = native::native_storage_weight_dtype(
                                params[e].dtypes.wei);
                if (!native::native_layout_fits(storage_dt, K[e], N[e],
                            native::kNativeLayoutPackNr)) {
                    log_error("group_matmul_direct: operation ", e,
                            " has native provenance for an unrepresentable "
                            "weight");
                    return status_t::failure;
                }
            }
            if (is_moe_custom_kernel_format(format)) {
                const int tag_nr = custom_kernel::plan_pack_nr(K[e], N[e]);
                if ((tag_nr != custom_kernel::kNRMin
                            && tag_nr != custom_kernel::kNRMax)
                        || N[e] % tag_nr != 0
                        || (caller_ck_pack_nr != 0
                                && tag_nr != caller_ck_pack_nr)) {
                    log_error("group_matmul_direct: operation ", e,
                            " custom-kernel format has an incompatible or "
                            "non-uniform planned pack width");
                    return status_t::failure;
                }
                caller_ck_pack_nr = tag_nr;
            }
            if (params[e].wei_buffer_capacity_bytes != 0) {
                const size_t required = prepacked_weight_required_bytes(
                        params[e], K[e], N[e], ldb[e], transB[e]);
                if (required == 0
                        || params[e].wei_buffer_capacity_bytes < required) {
                    log_error("group_matmul_direct: operation ", e,
                            " has a packed-weight buffer smaller "
                            "than its layout");
                    return status_t::failure;
                }
            }
            // A fused call's down weights have this layout too.
            if (format == packed_format::native_brgemm
                    && fused_moe != nullptr) {
                const int K_down = op2_k_for_act(N[e],
                        gated_act != nullptr ? gated_act->act
                                             : grp_matmul_gated_act_t::none);
                const bool described = e < fused_moe->N_down.size()
                        && e < fused_moe->ldb_down.size();
                const size_t required = described
                        ? prepacked_weight_required_bytes(params[e], K_down,
                                  fused_moe->N_down[e], fused_moe->ldb_down[e],
                                  transB[e])
                        : 0;
                if (required == 0
                        || (fused_moe->down_wei_buffer_capacity_bytes != 0
                                && fused_moe->down_wei_buffer_capacity_bytes
                                        < required)) {
                    log_error("group_matmul_direct: operation ", e,
                            " has native down weights of an unrepresentable "
                            "layout or a buffer smaller than it");
                    return status_t::failure;
                }
            }
        }
        // An operation on AOCL-DLP takes only post-ops its chain applies
        // (aocl_dlp_maps_post_op).
        for (size_t e = 0; e < no; ++e) {
            if (has_sum_post_op(params[e])) {
                log_error("group_matmul_direct: operation ", e,
                        " has a sum post-op, which no group kernel applies");
                return status_t::unimplemented;
            }
            if (ZENDNNL_DEPENDS_AOCLDLP
                    && grp_operation_skips_post_op(params[e])) {
                log_error("group_matmul_direct: operation ", e,
                        " runs on AOCL-DLP, whose chain does not apply elu, "
                        "square, abs, sqrt, exp, log, hardswish, hardsigmoid, "
                        "binary_sub, binary_div, softmax or pooling");
                return status_t::unimplemented;
            }
        }

        // Prepack-extras contract: when the framework opts in with
        // `total_matmul > active_matmul`, the prepack module (see
        // `group_matmul/prepack/prepack_aocl_dlp.cpp::warm_pack_all_aocl_
        // dlp_experts`) iterates `[0, total_matmul)` over the weight-side
        // metadata vectors.  If any of these vectors is shorter than
        // `total_matmul`, the warmer's `bound = std::min({total_count,
        // weight.size(), K.size(), N.size(), ldb.size(), transB.size()})`
        // SILENTLY truncates the warm to the shorter length — the un-
        // warmed experts then trigger a runtime reorder spike when they
        // first become active, defeating the purpose of eager prepack.
        // Reject up front so callers learn at integration time rather
        // than discovering the latency surprise in production.
        //
        // Only the SIX warm-pack-iterated vectors are checked here:
        // weight, K, N, ldb, transB, is_weights_const.  Input-side
        // vectors (M, src, lda) and per-expert metadata (alpha, beta,
        // bias, layout, transA, params) stay at active_matmul (compact)
        // or total_matmul (padded) — both are legitimate per the
        // dispatcher contract.  `lda` is also not consumed by the
        // warmers (only `ldb` is), so we don't require it at total.
        if (inline_relaxed
                && params[0].total_matmul > params[0].active_matmul) {
            // Always-on path passes nullptr for `out_first_failure` — no
            // log_error in production builds.  The diagnostic validator
            // populates and logs the precise undersized-vector name.
            if (prepack_extras_metadata_undersized(weight, K, N, ldb, transB,
                        is_weights_const,
                        /*total_matmul=*/params[0].total_matmul,
                        /*out_first_failure=*/nullptr)) {
                return status_t::failure;
            }
        }

        // (4) Cross-expert caller-layout uniformity for the gated-activation
        // path (ALGO 3 n_tile_execute auto-engage).  The planner infers the
        // tight vs wide swiglu writer from `ldc[0] < N[0]` and applies
        // that decision to EVERY expert — the tight branch writes
        // compacted [M, :I] output at each expert's stride `ldc[e]`.
        // A mixed state (expert 0 tight, expert i wide, or vice versa)
        // would either leave the wide expert's second half undefined
        // (garbage / stale bytes → silent wrong result downstream) or
        // OOB-write into the tight expert's undersized buffer (hard
        // memory-safety bug).  Catch up front so the guard is
        // independent of which algo env the user picks.  Only relevant
        // in parallel gated_act mode; fused_moe has its own uniform
        // Op1-arena layout; sequential mode doesn't use ALGO 3.
        // Op1-internal-alloc callers also bypass this (dst/ldc empty);
        // the gate `fused_moe == nullptr` already excludes any
        // fused-MoE caller (which is the only path that can be
        // op1_internal anyway), so the redundant op1 check is kept
        // explicit here only for symmetry with the rest of the file.
        if (!inline_op1_internal && src.size() != 1 && fused_moe == nullptr
                && gated_act != nullptr
                && gated_act->act != grp_matmul_gated_act_t::none) {
            bool seen_tight = false, seen_wide = false;
            // Iterate the active range only; non-fired tail slots (when
            // present) carry placeholder dimensions that wouldn't reflect
            // the caller's ldc-vs-N invariant.
            for (size_t e = 0; e < no; ++e) {
                if (M[e] <= 0) { continue; }
                if (ldc[e] < N[e]) {
                    seen_tight = true;
                } else {
                    seen_wide = true;
                }
                if (seen_tight && seen_wide) { return status_t::failure; }
            }
        }
    }

    // Diagnostic-only full input validation.  Runs by default (the
    // gate is ON when ZENDNNL_DIAGNOSTICS_ENABLE is unset or set to
    // anything other than "0"); collapses to a single predicted-
    // taken branch when explicitly disabled via
    // ZENDNNL_DIAGNOSTICS_ENABLE=0.  See the doc-block above
    // validate_group_matmul_direct_inputs() for the seven phases.
    // Must run BEFORE creating exec_params: diagnostics report the
    // caller-supplied configuration, not the library's internal state.
    status_t val = op_instrumentation::validate([&]() {
        return validate_group_matmul_direct_inputs(layout, transA, transB, M, N,
                K, alpha, src, lda, weight, ldb, bias, beta, dst, ldc,
                is_weights_const, params, weighted_reduce, gated_act,
                fused_moe);
    });
    if (val != status_t::success) { return val; }

    // MXFP4 runs only on the custom kernel (`mxfp4_route.hpp`): refuse here,
    // with the reason, a call it cannot serve, and an MX type in any other
    // role.  Outside the diagnostic gate, so ZENDNNL_DIAGNOSTICS_ENABLE=0
    // opens no path to another backend.
    bool mxfp4 = false;
    const status_t mx_roles
            = grp_matmul_scan_mx_types(M, params, num_ops, mxfp4);
    if (mx_roles != status_t::success) { return mx_roles; }
    if (mxfp4) {
        const status_t admit = grp_matmul_mxfp4_admit(layout, transA, M, N, K,
                alpha, beta, is_weights_const, params, num_ops,
                (gated_act != nullptr) ? gated_act->act
                                       : grp_matmul_gated_act_t::none,
                /*sequential_chain=*/src.size() == 1
                        && !single_expert_parallel);
        if (admit != status_t::success) { return admit; }
        if (fused_moe == nullptr && gated_act != nullptr) {
            const status_t store = grp_matmul_mxfp4_admit_tight_gated_store(
                    M, N, ldc, params, num_ops, gated_act->act);
            if (store != status_t::success) { return store; }
        }
    }

    // Start common instrumentation before dispatch so every successful
    // execution reaches the same profiler, summary log, and
    // test-observability epilogue.
    profiler_t profiler;
    bool is_profile = is_profile_enabled();
    if (is_profile) { profiler.tbp_start(); }

    const char *execution_path = nullptr;

    const int32_t omp_mt = thread_guard::max_threads();
    const int32_t num_threads
            = resolve_num_threads(params[0].num_threads, omp_mt);
    thread_guard tg(num_threads, omp_mt);

    static const bool s_l1_log = apilog_info_enabled();
    auto finish_success = [&]() -> status_t {
        if (is_profile) { profiler.tbp_stop(); }

        if (s_l1_log || is_profile) {
            std::ostringstream ss;
            ss << "[GRP_MATMUL.CALL] num_ops=" << num_ops << " mode="
               << (execution_path != nullptr ? execution_path : "null")
               << " exec_algo="
               << executed_algo_from_execution_path(execution_path)
               << " threads=" << num_threads
               << " dtype=" << dtype_info(params[0].dtypes.src) << ">"
               << dtype_info(params[0].dtypes.wei) << ">"
               << dtype_info(params[0].dtypes.dst) << " layout=" << layout[0]
               << uniformity_marker(layout)
               << " transA=" << (transA[0] ? 'T' : 'N')
               << uniformity_marker(transA)
               << " transB=" << (transB[0] ? 'T' : 'N')
               << uniformity_marker(transB) << " alpha[0]=" << alpha[0]
               << uniformity_marker(alpha) << " beta[0]=" << beta[0]
               << uniformity_marker(beta)
               << " wconst[0]=" << (is_weights_const[0] ? 1 : 0)
               << uniformity_marker(is_weights_const) << " lda[0]=" << lda[0]
               << " ldb[0]=" << ldb[0]
               << " ldc[0]=" << (ldc.empty() ? -1 : ldc[0]) << " N[0]=" << N[0]
               << " K[0]=" << K[0] << " M=[";

            int64_t m_sum = 0;
            for (size_t i = 0; i < num_ops; ++i) {
                if (i > 0) { ss << ','; }
                ss << M[i];
                m_sum += M[i];
            }
            ss << "](sum=" << m_sum << ")";

            const bool has_act = (gated_act != nullptr
                    && gated_act->act != grp_matmul_gated_act_t::none);
            const bool has_fused = (fused_moe != nullptr);
            const bool has_moe = (weighted_reduce != nullptr);
            ss << " fused=[";
            bool need_comma = false;
            if (has_act) {
                ss << "act=" << act_name(gated_act->act);
                need_comma = true;
            }
            if (has_fused) {
                if (need_comma) { ss << ','; }
                ss << "down_proj=N_down[0]=" << fused_moe->N_down[0];
                need_comma = true;
            }
            if (has_moe) {
                if (need_comma) { ss << ','; }
                ss << "moe_postop(tokens=" << weighted_reduce->num_tokens
                   << ",topk=" << weighted_reduce->topk << ')';
                need_comma = true;
            }
            if (!need_comma) { ss << "none"; }
            ss << ']';
            ss << " sequential_chain="
               << ((src.size() == 1 && !single_expert_parallel) ? 1 : 0);

            if (s_l1_log) { apilog_info(ss.str()); }
            if (is_profile) {
                profilelog_verbose(ss.str(),
                        " time=", profiler.tbp_elapsedtime(),
                        profiler.get_res_str());
            }
        }

        if (zendnnl::lowoha::matmul::test_api::s_capture_execution_path.load(
                    std::memory_order_relaxed)) {
            zendnnl::lowoha::matmul::test_api::
                    s_last_group_matmul_direct_execution_path.store(
                            execution_path, std::memory_order_relaxed);
        }
        return status_t::success;
    };

    // N-tile flat parallel runs the grouped calls of the phases it is
    // requested for, of one operation or more, or fails them; a sequential
    // chain's operations, and the call matmul_direct forwards, are dense
    // matmuls, which keep their dispatch.  It reads the caller's `params` as
    // they are, before the per-call copies below.
    const auto ntile_flat_parallel_requested = [](const grp_matmul_phase p) {
        return resolve_grp_matmul_ntile_flat_parallel_request(p)
                != grp_matmul_ntile_flat_parallel_request_source::none;
    };
    const bool run_gated_act = (gated_act != nullptr
            && gated_act->act != grp_matmul_gated_act_t::none);
    // N-tile flat parallel reads native BRGEMM prepacks in place and refuses
    // other libraries' packs: a requested call runs on it or fails.
    if (!from_matmul && (src.size() != 1 || single_expert_parallel)
            && ntile_flat_parallel_requested(
                    classify_grp_matmul_phase(M, num_ops))) {
        const status_t st = ntile_flat_parallel::execute_grouped(num_ops,
                layout, transA, transB, M, N, K, alpha, src, lda, weight, ldb,
                bias, beta, dst, ldc, is_weights_const, params,
                run_gated_act ? gated_act->act : grp_matmul_gated_act_t::none,
                fused_moe, weighted_reduce, num_threads,
                ntile_flat_parallel_since);
        if (st != status_t::success) { return st; }
        execution_path = "ntile_flat_parallel";
        return finish_success();
    }
    // The call matmul_direct forwards runs here whatever N-tile flat parallel
    // owns, and reads a raw weight as it is: not a buffer that holds a native
    // image.
    if (from_matmul && M[0] > 0 && native::native_any_weight_packed_in_place()
            && params[0].packing.pack_format_b == 0
            && params[0].mem_format_b == 'n') {
        const size_t raw_bytes = raw_weight_bytes(
                layout[0], params[0], K[0], N[0], ldb[0], transB[0]);
        if (native::native_weight_packed_in_place(weight[0],
                    std::max(raw_bytes, params[0].wei_buffer_capacity_bytes),
                    raw_bytes)) {
            log_error(
                    "group_matmul_direct: the call cannot read its raw "
                    "weight: the native weight cache rewrote its buffer in "
                    "place");
            return status_t::failure;
        }
    }
    if (from_matmul) {
        if (void (*hook)() = test_api::s_from_matmul_run_hook.load(
                    std::memory_order_relaxed))
            hook();
    }

    // ── Active-set + prepack accounting ───────────────────────────────
    // `num_ops` (matmul-processing count; every dispatcher iterates
    // `[0, num_ops)`) and `single_expert_parallel` are computed once near
    // the top of this function so the always-on guards and the dispatch
    // routing share one verdict — see their definition there.
    //
    // `num_ops_total` (the prepack iteration count) is NOT materialised
    // here: each scheduling ALGO body reads `params[0].total_matmul` when
    // building its `PrepackRequest` (falling back to `M.size()` for legacy
    // callers under the uniform-eager `ZENDNNL_GRP_MATMUL_PREPACK=1`
    // default; set the env to `0` to restore the strict lazy-only path).

    std::vector<matmul_params> exec_params(params.begin(),
            params.begin()
                    + static_cast<std::vector<matmul_params>::difference_type>(
                            num_ops));
    // An MXFP4 pack embeds its scales, so the prepack warm can pack an idle
    // expert only from its prepack-extras tail entry; keep that tail here.
    if (mxfp4 && params.size() > num_ops) {
        exec_params.insert(exec_params.end(),
                params.begin()
                        + static_cast<
                                std::vector<matmul_params>::difference_type>(
                                num_ops),
                params.end());
    }
    // Normalize post-op defaults on the per-call copies. Group matmul
    // dispatches through matmul_execute() without entering matmul_direct().
    for (size_t e = 0; e < num_ops; ++e) {
        auto &matmul_param = exec_params[e];
        for (auto &po : matmul_param.postop_) {
            po.apply_alpha_default();
            if (zendnnl::common::is_binary_post_op(po.po_type)
                    && po.leading_dim == -1) {
                po.leading_dim = N[e];
            }
        }
    }

    // Single-expert parallel routing (see `single_expert_parallel` defined
    // near the top of this function).  `src.size() == 1` normally selects
    // the sequential chain dispatch, but a genuinely single-expert call
    // (`num_ops == 1`) has no expert-to-expert chaining, so it routes to
    // the parallel grouped dispatch — where it benefits from ALGO selection
    // / prepack / custom-kernel routing AND can carry the fused_moe /
    // gated_act "matmul + activation + matmul" pipeline (implemented ONLY on
    // the parallel path).  A real sequential CHAIN (`src.size() == 1` with
    // `num_ops > 1`) stays sequential; fused_moe / gated_act on such a chain
    // were already rejected by the guards above.
    if (src.size() == 1 && !single_expert_parallel) {
        // ── Sequential chain dispatch ─────────────────────────────────────
        for (size_t i = 0; i < num_ops; ++i) {
            if (M[i] > 0 && is_custom_kernel_prepacked_weight(exec_params[i])) {
                log_error(
                        "group_matmul_direct: CK packed weights require the "
                        "parallel ALGO-3 custom-kernel route; a sequential "
                        "dependency chain cannot consume them");
                return status_t::failure;
            }
        }
        // Every op runs on AOCL, so a weight the custom kernel packed in
        // place fails the chain.
        if (custom_kernel::any_weight_packed_in_place(weight, M)) {
            log_error(
                    "group_matmul_direct: a sequential chain cannot read a "
                    "weight the custom kernel packed in place");
            return status_t::failure;
        }
        for (size_t i = 0; i < num_ops; ++i) {
            if (i < exec_params.size() && M[i] > 0
                    && exec_params[i].packing.ggml_type == 1) {
                log_error(
                        "group_matmul_direct: Q4_K is not supported on a "
                        "multi-op sequential chain; the chain does not apply "
                        "the weight offset");
                return status_t::failure;
            }
        }
        // Nor can it read a raw weight whose buffer holds a native image (N-tile
        // flat parallel and the matmul API write them at weight cache mode 2).
        const bool native_images = native::native_any_weight_packed_in_place();
        for (size_t i = 0; native_images && i < num_ops; ++i) {
            if (M[i] <= 0 || is_native_prepacked_weight(exec_params[i]))
                continue;
            const size_t raw_bytes = raw_weight_bytes(
                    layout[i], exec_params[i], K[i], N[i], ldb[i], transB[i]);
            if (native::native_weight_packed_in_place(weight[i],
                        std::max(raw_bytes,
                                exec_params[i].wei_buffer_capacity_bytes),
                        raw_bytes)) {
                log_error(
                        "group_matmul_direct: a sequential chain cannot "
                        "read op ",
                        i,
                        "'s raw weight: the native weight cache rewrote its "
                        "buffer in place");
                return status_t::failure;
            }
        }
        std::vector<const void *> chain_weight = weight;
        std::vector<std::shared_ptr<void>> native_aocl_leases(num_ops);
        for (size_t i = 0; i < num_ops; ++i) {
            if (M[i] <= 0 || !is_native_prepacked_weight(exec_params[i]))
                continue;
            bool cache_hit = false;
            const status_t st = get_or_cache_native_aocl_weight(weight[i], K[i],
                    N[i], ldb[i], transB[i], num_threads, exec_params[i],
                    is_weights_const[i], native_aocl_leases[i], &cache_hit,
                    /*allow_group_fallback=*/true, M[i]);
            if (st != status_t::success || !native_aocl_leases[i]) {
                log_error(
                        "group_matmul_direct: native-to-AOCL conversion "
                        "failed for sequential op ",
                        i);
                return st == status_t::success ? status_t::failure : st;
            }
            chain_weight[i] = native_aocl_leases[i].get();
            exec_params[i].reorder_format.format = packed_format::aocl_dlp;
            exec_params[i].lowoha_algo = matmul_algo_t::aocl_dlp_blocked;
            exec_params[i].wei_buffer_capacity_bytes = 0;
            exec_params[i].weight_cache_type = 0;
            apilog_verbose("[GRP_MATMUL.CHAIN NATIVE->AOCL] op=", i,
                    " cache=", (cache_hit ? "hit" : "miss"));
        }
        // Under the process-wide blocked native BRGEMM another call may
        // rewrite a raw weight in place while the chain runs, its ops on AOCL
        // (grp_matmul_lowoha_algo): each op reads its raw weight under a
        // native raw hold of its own, dropped before the next op's.
        const bool hold_raw = matmul_config_t::get_native_brgemm_algo()
                == matmul_algo_t::native_brgemm_blocked;
        static unsigned int auto_version = get_auto_tuner_ver();
        for (size_t i = 0; i < num_ops; ++i) {
            matmul_batch_params_t bp;
            bp.Batch_A = 1;
            bp.Batch_B = 1;
            const void *cur_src = (i == 0) ? src[i] : dst[i - 1];
            int cur_lda = (i == 0) ? lda[i] : ldc[i - 1];

            exec_params[i].num_threads = num_threads;
            exec_params[i].lowoha_algo = grp_matmul_lowoha_algo(exec_params[i]);
            matmul_algo_t kernel = kernel_select(exec_params[i], bp.Batch_A,
                    bp.Batch_B, 1, M[i], N[i], K[i], num_threads, bias[i],
                    is_weights_const[i]);

            native::native_weight_raw_hold_t raw_hold;
            if (hold_raw && M[i] > 0 && chain_weight[i] == weight[i]
                    && exec_params[i].mem_format_b == 'n'
                    && exec_params[i].packing.pack_format_b == 0) {
                const size_t raw_bytes = raw_weight_bytes(layout[i],
                        exec_params[i], K[i], N[i], ldb[i], transB[i]);
                const native::native_raw_read_t held = raw_hold.hold(weight[i],
                        raw_bytes,
                        std::max(raw_bytes,
                                exec_params[i].wei_buffer_capacity_bytes));
                if (held != native::native_raw_read_t::done) {
                    log_error(
                            "group_matmul_direct: a sequential chain cannot "
                            "read op ",
                            i, "'s raw weight: ",
                            held == native::native_raw_read_t::image
                                    ? "the native weight cache rewrote its "
                                      "buffer in place"
                                    : "no memory to hold it");
                    return status_t::failure;
                }
            }
            matmul_execute(layout[i], transA[i], transB[i], M[i], N[i], K[i],
                    alpha[i], cur_src, cur_lda, chain_weight[i], ldb[i],
                    bias[i], beta[i], dst[i], ldc[i], is_weights_const[i],
                    size_of(exec_params[i].dtypes.src),
                    size_of(exec_params[i].dtypes.dst), num_threads, kernel,
                    exec_params[i], bp, auto_version);
        }
        execution_path = "sequential";
    } else {
        // ── Parallel grouped dispatch ─────────────────────────────────────
        const data_type_t act_dtype
                = run_gated_act ? params[0].dtypes.dst : data_type_t::none;

        // N-tile flat parallel packs its calls' expert weights from the
        // caller's buffers, and a GGML pack's from its unpack's, so while it
        // is requested for either phase, the grouped calls it leaves to the
        // other ALGOs (the other phase's) must leave those as they are.
        const bool ntile_flat_parallel_reads_weights = !from_matmul
                && (ntile_flat_parallel_requested(grp_matmul_phase::decode)
                        || ntile_flat_parallel_requested(
                                grp_matmul_phase::prompt));
        const auto leave_weights = [&](matmul_params &p) {
            if (ntile_flat_parallel_reads_weights)
                p.weight_cache_type = std::min<int32_t>(p.weight_cache_type, 1);
        };
        // Whether a GGML pack's unpack `w`, normalized into `p`, holds the
        // native image N-tile flat parallel or the native BRGEMM wrote into
        // it, which the routes below would read as the raw weight.
        const auto unpack_holds_image
                = [](const void *w, const matmul_params &p) {
            if (!native::native_any_weight_packed_in_place()) return false;
            if (native::native_weight_packed_in_place(
                        w, p.wei_buffer_capacity_bytes)) {
                log_error(
                        "group_matmul_direct: a GGML pack's unpack holds a "
                        "native image this route cannot read");
                return true;
            }
            return false;
        };
        for (matmul_params &p : exec_params)
            leave_weights(p);

        // ── Ahead-of-time weight pre-pack ─────────────────────────────────
        // Moved out of this dispatcher entirely: each scheduling ALGO's
        // body in group_matmul_dispatch.cpp / group_matmul_m_tile.cpp /
        // group_matmul_n_tile.cpp now invokes its matching
        // `group_matmul_prepack::prepack_for_algo_X(...)` as the first
        // action.  Under the uniform-eager semantic, the per-ALGO call
        // warms `max(M.size(), params[0].total_matmul)` experts whenever
        // `ZENDNNL_GRP_MATMUL_PREPACK=1` (the default) — both the
        // framework-hint regime (`total_matmul > active_matmul`,
        // production MoE rotating-experts) and the legacy regime
        // (`active = total = 0` → both fall back to `M.size()`,
        // first-iter serial reorder cost).  The new module owns the
        // env-knob (`ZENDNNL_GRP_MATMUL_PREPACK`), the thread-local
        // fingerprint cache, the `resolve_matmul_backend()` gate, and the AOCL /
        // custom-kernel branch logic.  See group_matmul/prepack/prepack.hpp
        // for the public contract.

        // ── Optional M-slice for the parallel dispatch path ──────────────
        // When `num_ops < M.size()` the framework appended prepack-extras
        // to the tail of the per-expert vectors; the dispatchers downstream
        // derive their iteration count from `M.size()`, so we need to
        // present them with an M vector trimmed to the active set.  The
        // other vectors don't need slicing — the dispatcher only indexes
        // them at `[0, num_ops)`, which is valid for any vector that
        // satisfied the size guard above.  When `num_ops == M.size()`
        // (legacy callers, OR new callers whose framework happens to size
        // M to the active count exactly), `M_eff` aliases the caller's
        // vector with no copy.
        std::vector<int> M_active_local;
        const std::vector<int> *M_eff_ptr = &M;
        if (num_ops < M.size()) {
            M_active_local.assign(M.begin(),
                    M.begin()
                            + static_cast<std::vector<int>::difference_type>(
                                    num_ops));
            M_eff_ptr = &M_active_local;
        }
        const std::vector<int> &M_eff = *M_eff_ptr;

        if (fused_moe != nullptr) {
            // ── GGML packed-weight unpack for the fused-MoE path ────────────
            // A GGML MoE expert carries BOTH projections block-quantized:
            //   * Op1 (gate/up) → weight[i]            (K = K[i], N = N[i])
            //   * Op2 (down)    → fused.down_weight[i]  (K = op2_k_for_act(N[i]),
            //                                            N = fused.N_down[i])
            // `params[i].packing.pack_format_b == 1` is the shared signal that
            // both are packed (Op1/Op2 share one quant scheme by contract).
            // Each weight is unpacked out of place and cached once (keyed by
            // pointer/shape).  The pointer + {K/32, N} bf16 scale are redirected
            // into LOCAL copies — the const caller inputs are never mutated.
            // Reorder happens later, on this raw buffer.  GGML weights are
            // per-group (group_size 32), so vertical
            // fusion (M-tile, per-token only) declines and the legacy two-pass
            // runs each pass through the AOCL sym-quant GEMM, with the per-group
            // source dynamic-quant pairing {M, K/32} ⇄ {K/32, N}.
            //
            // The whole block is gated on `fused_any_ggml`: a non-GGML fused
            // call makes no copies and takes the exact same path as before
            // (zero overhead / no behavioral change).  The pack format is uniform
            // across an MoE layer's experts (a model is either all-GGML or none),
            // so one check on params[0] suffices — no need to scan every expert.
            const bool fused_any_ggml
                    = num_ops > 0 && params[0].packing.pack_format_b == 1;

            std::vector<const void *> fused_weight_unpacked;
            std::vector<matmul_params> fused_params_unpacked;
            grp_matmul_fused_moe_params fused_moe_unpacked;
            const std::vector<const void *> *fused_weight_eff = &weight;
            std::vector<matmul_params> *fused_params_eff = &exec_params;
            const grp_matmul_fused_moe_params *fused_moe_eff = fused_moe;

            if (fused_any_ggml) {
                const grp_matmul_gated_act_t fused_act = run_gated_act
                        ? gated_act->act
                        : grp_matmul_gated_act_t::none;
                // Unpack always returns raw s8 and clears pack_format_b.
                // prepare_op2_dispatch() therefore takes its plain branch
                // and gives Op2 mem_format_b='n'.  Both projections are reordered
                // later from those raw buffers.
                fused_weight_unpacked = weight;
                fused_params_unpacked = exec_params;
                fused_moe_unpacked = *fused_moe;
                // down_scale must be num_ops-sized so the Op2 params build reads the
                // unpacked per-group weight scale below; default entries (nullptr,
                // empty dims) reproduce the "un-quantized Op2 weight" state for any
                // non-GGML expert, matching the prior empty-vector behaviour.
                if (fused_moe_unpacked.down_scale.size() < num_ops) {
                    fused_moe_unpacked.down_scale.resize(num_ops);
                }
                if (fused_moe_unpacked.down_zp.size() < num_ops) {
                    fused_moe_unpacked.down_zp.resize(num_ops);
                }
                // Unpack gives each down weight its own writable capacity.
                // The fused struct carries one capacity for the whole pool,
                // which is valid when every expert's unpacked buffer agrees.
                size_t unpacked_down_capacity = 0;
                bool down_capacity_uniform = true;

                for (size_t i = 0; i < num_ops; ++i) {
                    if (fused_params_unpacked[i].packing.pack_format_b != 1) {
                        down_capacity_uniform = false;
                        continue;
                    }

                    // Warm EVERY expert's weights — active OR not — so a later decode
                    // iteration that routes to a currently-cold expert hits the
                    // unpack/reorder cache instead of paying a first-fire unpack
                    // spike (rotating-experts MoE).  Each weight is unpacked and
                    // cached once (keyed by pointer/shape); subsequent calls are
                    // cache hits.  An ACTIVE expert that cannot be unpacked
                    // is a hard error; an inactive (M==0) expert is warmed only
                    // opportunistically and skipped silently when its weights are
                    // absent or not const-cacheable (the GEMM skips M==0 anyway, so
                    // the redirected pointers/scales set below are unused this call).
                    const bool active = (M_eff[i] > 0);
                    const bool warmable = fused_weight_unpacked[i] != nullptr
                            && fused_moe_unpacked.down_weight[i] != nullptr
                            && is_weights_const[i] && transB[i];
                    if (!warmable) {
                        if (!active)
                            continue; // cold expert with no usable weight
                        // Active expert MUST be unpackable — surface the precise reason.
                        if (validate_ggml_packed_inputs(
                                    fused_params_unpacked[i],
                                    is_weights_const[i], 1, transB[i])
                                != status_t::success) {
                            return status_t::failure;
                        }
                        log_error("group_matmul_direct: active GGML expert ", i,
                                " has a null packed weight");
                        return status_t::failure;
                    }
                    // Cold experts are warmed from the packed weight alone.
                    // An active expert must be a sym-quant GEMM, including the
                    // f32/bf16 dynamic_quant entry. Group DQ may already have
                    // rewritten the source to s8.
                    if (active
                            && !ggml_packed_gemm_supported(
                                    fused_params_unpacked[i])) {
                        log_error(
                                "group_matmul_direct: GGML packed weights "
                                "on expert ",
                                i,
                                " require sym-quant per-group int8 "
                                "(s8 source, or f32/bf16 with dynamic_quant, "
                                "and a non-scalar source scale)");
                        return status_t::failure;
                    }

                    // Op1 and Op2 share one GGML scheme.  Snapshot the selectors
                    // before Op1's unpack rewrites its params to materialized s8.
                    const bool expert_superblock
                            = fused_params_unpacked[i].packing.is_superblock;
                    const data_type_t expert_wei
                            = fused_params_unpacked[i].dtypes.wei;

                    // Op1 weight (gate/up): [K[i] → N[i]].
                    const void *w1 = fused_weight_unpacked[i];
                    const bool expert_const
                            = is_weights_const.empty() || is_weights_const[i];
                    status_t un1 = unpack_ggml_weights_and_cache(w1, N[i], K[i],
                            ldb[i], transB[i] ? 't' : 'n',
                            fused_params_unpacked[i], expert_const);
                    if (un1 != status_t::success) {
                        if (active) return un1;
                        continue; // warming failure on a cold expert: leave it packed
                    }
                    // The unpack hands its buffer over at weight cache mode
                    // 2; Op2 takes Op1's mode.
                    leave_weights(fused_params_unpacked[i]);
                    if (active
                            && unpack_holds_image(w1, fused_params_unpacked[i]))
                        return status_t::failure;
                    fused_weight_unpacked[i] = w1;

                    // Op2 weight (down): [K_down → N_down], K_down follows the act.
                    const int k_down = op2_k_for_act(N[i], fused_act);
                    const void *w2 = fused_moe_unpacked.down_weight[i];
                    matmul_params w2_params;
                    w2_params.packing.pack_format_b = 1;
                    w2_params.packing.is_superblock = expert_superblock;
                    w2_params.packing.ggml_type
                            = fused_params_unpacked[i].packing.ggml_type;
                    w2_params.dtypes.wei = expert_wei;
                    status_t un2 = unpack_ggml_weights_and_cache(w2,
                            fused_moe_unpacked.N_down[i], k_down,
                            fused_moe_unpacked.ldb_down[i],
                            transB[i] ? 't' : 'n', w2_params, expert_const);
                    if (un2 != status_t::success) {
                        if (active) return un2;
                        down_capacity_uniform = false;
                        continue;
                    }
                    if (active && unpack_holds_image(w2, w2_params))
                        return status_t::failure;
                    if (unpacked_down_capacity == 0) {
                        unpacked_down_capacity
                                = w2_params.wei_buffer_capacity_bytes;
                    } else if (w2_params.wei_buffer_capacity_bytes
                            != unpacked_down_capacity) {
                        down_capacity_uniform = false;
                    }
                    fused_moe_unpacked.down_weight[i] = w2;
                    // Hand the unpacked {K_down/32, N_down} bf16 scale to the Op2
                    // params build (it derives Op2's per-group source granularity
                    // from down_scale.dims).
                    grp_matmul_fused_moe_params::down_weight_quant_t ds;
                    ds.buff = w2_params.quant_params.wei_scale.buff;
                    ds.dt = w2_params.quant_params.wei_scale.dt;
                    ds.dims = w2_params.quant_params.wei_scale.dims;
                    fused_moe_unpacked.down_scale[i] = ds;
                    grp_matmul_fused_moe_params::down_weight_quant_t dz;
                    dz.buff = w2_params.quant_params.wei_zp.buff;
                    dz.dt = w2_params.quant_params.wei_zp.dt;
                    dz.dims = w2_params.quant_params.wei_zp.dims;
                    fused_moe_unpacked.down_zp[i] = dz;
                }
                if (down_capacity_uniform && unpacked_down_capacity > 0) {
                    fused_moe_unpacked.down_wei_buffer_capacity_bytes
                            = unpacked_down_capacity;
                }
                fused_weight_eff = &fused_weight_unpacked;
                fused_params_eff = &fused_params_unpacked;
                fused_moe_eff = &fused_moe_unpacked;
            }

            // Note on act=none + fused_moe: Op2 consumes the raw first-half
            // columns of Op1's [M, 2*dim] output as its input.  This is NOT
            // MoE-semantically equivalent to a gated workflow and is a
            // potential footgun for framework integrators — the grp_matmul
            // gtests use this path deliberately as a two-call reference.
            // Frameworks that want "Op1 → activation → Op2" MUST also pass
            // gated_act with a non-none activation.
            //
            // When weighted_reduce is also supplied the fused MoE op runs the
            // weighted-reduce internally as the natural Stage 4 of the
            // pipeline, so the dispatch body has nothing more to do here.
            status_t fused_st = group_matmul_fused_moe_execute(*fused_moe_eff,
                    run_gated_act ? gated_act->act
                                  : grp_matmul_gated_act_t::none,
                    act_dtype, layout, transA, transB, M_eff, N, K, alpha, src,
                    lda, *fused_weight_eff, ldb, bias, beta, dst, ldc,
                    is_weights_const, *fused_params_eff, num_threads,
                    &execution_path, weighted_reduce);
            if (fused_st != status_t::success) { return fused_st; }
        } else {
            // Non-fused path: Op1 + activation (fused where possible) followed
            // by separate Op2 / weighted_reduce as needed.
            //
            // Source dynamic quantization is gated by ZENDNNL_ENABLE_GROUP_DQ
            // (default on).  When on, the grouped pre-pass quantizes all expert
            // sources up front (rewriting `exec_params` to s8 + clearing
            // dynamic_quant) so `execute_expert_slice` does not re-quant.  When
            // off, the pre-pass is skipped and dynamic quant flows through the
            // per-expert `reorder_quantization_wrapper` inside
            // `execute_expert_slice` (legacy behaviour).
            std::vector<const void *> quantized_src;
            std::vector<int> quantized_lda;
            group_reorder_quant_buffers_t &group_quant_buffers
                    = get_thread_local_group_quant_buffers(
                            group_quant_pool_t::unfused);
            bool group_quantized = false;
            if (get_grp_matmul_enable_group_dq()) {
                status_t group_quant_st = group_reorder_quantization_wrapper(
                        src, lda, transA, M_eff, K, num_threads, exec_params,
                        quantized_src, quantized_lda, group_quant_buffers,
                        group_quantized);
                if (group_quant_st != status_t::success) {
                    return group_quant_st;
                }
            }

            // ── GGML packed-weight unpack (per expert) ──────────────────────
            // Unpack reads only the packed weight.  Source quant above may
            // already have rewritten an f32/bf16 activation to s8; when group
            // DQ is off, the per-expert reorder quantizes it later.  Neither
            // is a precondition of decoding the weight.  For every expert
            // flagged `pack_format_b == 1`, unpack the GGML block-quantized
            // weight out of place to a cached raw s8 buffer and fill its
            // per-group `{G, N}` wei_scale.  The GEMM reorders that buffer
            // later.  Unpacked weights + params flow through the normal
            // dispatch unchanged.
            std::vector<const void *> weight_unpacked;
            const std::vector<const void *> *weight_eff = &weight;
            // Pack format is uniform across the group (all GGML or none), so one
            // check on the first expert suffices instead of scanning all of them.
            const bool any_ggml
                    = num_ops > 0 && exec_params[0].packing.pack_format_b == 1;
            if (any_ggml) {
                weight_unpacked = weight;
                for (size_t i = 0; i < num_ops; ++i) {
                    if (exec_params[i].packing.pack_format_b != 1) continue;

                    // Warm EVERY expert's weight — active AND currently-cold (M==0) —
                    // so a later decode iteration that routes to a now-cold expert hits
                    // the unpack/reorder cache instead of paying the first-fire unpack
                    // spike (rotating-experts MoE).  The weight unpack needs only the
                    // packed weight + shape (NOT the src_scale), so a cold expert
                    // whose src_scale is still empty is still warmable.  Its
                    // redirected pointer / {G,N} scale is unused this call (the GEMM
                    // skips M==0) and only primes the cache for a future routing.
                    const bool active = (M_eff[i] > 0);
                    if (active) {
                        if (validate_ggml_packed_inputs(exec_params[i],
                                    is_weights_const[i], 1, transB[i])
                                != status_t::success) {
                            return status_t::failure;
                        }
                        if (!ggml_packed_gemm_supported(exec_params[i])) {
                            log_error(
                                    "group_matmul_direct: GGML packed weights "
                                    "on expert ",
                                    i,
                                    " require sym-quant per-group int8 "
                                    "(s8 source, or f32/bf16 with "
                                    "dynamic_quant, "
                                    "and a non-scalar source scale)");
                            return status_t::failure;
                        }
                    } else {
                        // Cold expert: warm opportunistically; skip silently when its
                        // weight is absent or not const-cacheable.
                        const bool warmable = weight_unpacked[i] != nullptr
                                && (is_weights_const.empty()
                                        || (i < is_weights_const.size()
                                                && is_weights_const[i]))
                                && transB[i];
                        if (!warmable) continue;
                    }

                    const void *w = weight_unpacked[i];
                    const bool expert_const
                            = is_weights_const.empty() || is_weights_const[i];
                    status_t un = unpack_ggml_weights_and_cache(w, N[i], K[i],
                            ldb[i], transB[i] ? 't' : 'n', exec_params[i],
                            expert_const);
                    if (un != status_t::success) {
                        if (active) return un;
                        continue; // cold-expert warming failure: leave it packed
                    }
                    // The unpack hands its buffer over at weight cache mode 2.
                    leave_weights(exec_params[i]);
                    if (active && unpack_holds_image(w, exec_params[i]))
                        return status_t::failure;
                    weight_unpacked[i] = w;
                }
                weight_eff = &weight_unpacked;
            }

            const bool act_fused = group_matmul_execute(layout, transA, transB,
                    M_eff, N, K, alpha, group_quantized ? quantized_src : src,
                    group_quantized ? quantized_lda : lda, *weight_eff, ldb,
                    bias, beta, dst, ldc, is_weights_const, exec_params,
                    num_threads, &execution_path,
                    run_gated_act ? gated_act->act
                                  : grp_matmul_gated_act_t::none,
                    act_dtype);

            // Abort-class sentinels: an executor that cannot leave the
            // caller's dst in a defined state reports it through `execution_path`
            // (see `execution_path_is_error`).  Fail the call rather than let the
            // caller consume an unwritten or partly-written dst.
            if (execution_path_is_error(execution_path)) {
                if (std::strcmp(execution_path, kGrpMatmulErrPrepackedNoCk)
                        == 0) {
                    log_error(
                            "group_matmul_direct: a pre-reordered weight "
                            "(mem_format_b='r') could not be consumed by the "
                            "custom "
                            "kernel (CK disabled or unsupported shape/host). "
                            "Such "
                            "a "
                            "weight is VNNI-packed and has no safe fallback "
                            "path.");
                } else if (std::strcmp(execution_path,
                                   kGrpMatmulErrWc2PhaseSplitUnsupported)
                        == 0) {
                    log_error(
                            "group_matmul_direct: WEIGHT_CACHE=2 does not "
                            "support a global ALGO pin split by a phase "
                            "override for multi-expert BF16/FP16 or "
                            "capacity-declared INT8 weights. Use "
                            "WEIGHT_CACHE=1, remove the phase override, or "
                            "select global AUTO.");
                } else {
                    log_error(
                            "group_matmul_direct: the executor could not "
                            "produce a defined destination (execution_path=",
                            execution_path, ").");
                }
                return status_t::failure;
            }

            if (run_gated_act && !act_fused) {
                status_t act_st = group_matmul_moe_act_execute(
                        gated_act, dst, M_eff, N, ldc, act_dtype, num_threads);
                if (act_st != status_t::success) { return act_st; }
            }

            if (weighted_reduce != nullptr) {
                // Reduce over Op1's OUTPUT width, which a gated activation
                // halves -- see the `moe_D` note in the validator.  The two
                // must use the same expression or a call that validates will
                // then reduce a different number of columns.
                const int postop_d = op2_k_for_act(N[0],
                        run_gated_act ? gated_act->act
                                      : grp_matmul_gated_act_t::none);
                status_t moe_st
                        = group_matmul_moe_postop_execute(weighted_reduce,
                                postop_d, num_threads, params[0].dtypes.dst);
                if (moe_st != status_t::success) { return moe_st; }
            }
        }
    }

    return finish_success();
}

} // namespace

status_t group_matmul_direct(const std::vector<char> &layout,
        const std::vector<bool> &transA, const std::vector<bool> &transB,
        const std::vector<int> &M, const std::vector<int> &N,
        const std::vector<int> &K, const std::vector<float> &alpha,
        const std::vector<const void *> &src, const std::vector<int> &lda,
        const std::vector<const void *> &weight, const std::vector<int> &ldb,
        const std::vector<const void *> &bias, const std::vector<float> &beta,
        const std::vector<void *> &dst, const std::vector<int> &ldc,
        const std::vector<bool> &is_weights_const,
        const std::vector<matmul_params> &params,
        const group_matmul_moe_postop_params *weighted_reduce,
        const grp_matmul_gated_act_params *gated_act,
        const grp_matmul_fused_moe_params *fused_moe) {
    return run_group_matmul_direct(layout, transA, transB, M, N, K, alpha, src,
            lda, weight, ldb, bias, beta, dst, ldc, is_weights_const, params,
            weighted_reduce, gated_act, fused_moe, false);
}

status_t group_matmul_direct_from_matmul(const std::vector<char> &layout,
        const std::vector<bool> &transA, const std::vector<bool> &transB,
        const std::vector<int> &M, const std::vector<int> &N,
        const std::vector<int> &K, const std::vector<float> &alpha,
        const std::vector<const void *> &src, const std::vector<int> &lda,
        const std::vector<const void *> &weight, const std::vector<int> &ldb,
        const std::vector<const void *> &bias, const std::vector<float> &beta,
        const std::vector<void *> &dst, const std::vector<int> &ldc,
        const std::vector<bool> &is_weights_const,
        const std::vector<matmul_params> &params,
        const grp_matmul_gated_act_params *gated_act) {
    return run_group_matmul_direct(layout, transA, transB, M, N, K, alpha, src,
            lda, weight, ldb, bias, beta, dst, ldc, is_weights_const, params,
            nullptr, gated_act, nullptr, true);
}

} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
