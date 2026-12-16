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

/**
 * @file group_matmul_direct.hpp
 * @brief Group matmul: MoE post-op, parallel dispatch, and direct-path helpers.
 *
 * Stability contract:
 *
 *   - PUBLIC (stable) user-facing API surface is declared in
 *     `lowoha_matmul.hpp`: the @c group_matmul_direct entry point plus
 *     the three parameter structs it needs (@c group_matmul_moe_postop_params,
 *     @c grp_matmul_gated_act_params, @c grp_matmul_fused_moe_params) and
 *     the associated enum `grp_matmul_gated_act_t`.  Those are guaranteed
 *     API/ABI across patch versions.
 *
 *   - The symbols declared in THIS header (`group_matmul_moe_act_execute`,
 *     `apply_gated_act_inplace`, `apply_swiglu_oai_tile_rows`,
 *     `apply_swiglu_oai_tile_rows_out_of_place`, `group_matmul_fused_moe_execute`
 *     [both overloads], `validate_group_matmul_moe_postop`,
 *     `group_matmul_moe_postop_execute`,
 *     `group_matmul_moe_postop_bf16_cols`, `group_matmul_moe_postop_f16_cols`,
 *     and the internal dispatch /
 *     planner plumbing) are LIBRARY-INTERNAL: they are split across
 *     multiple translation units (group_matmul_direct.cpp,
 *     group_matmul_dispatch.cpp, group_matmul_moe_postop.cpp,
 *     group_matmul_fused_moe.cpp, group_matmul_moe_act.cpp) and the
 *     declarations here exist so those TUs can link against a common
 *     signature.  They are NOT part of the stable external API and are
 *     not covered by the compatibility guarantee.
 *
 * Implementation note: the entire `include/` tree (including this file)
 * is installed into the package's public include directory because the
 * build system installs by prefix.  External callers CAN observe these
 * symbols, but SHOULD treat everything except the
 * `group_matmul_direct`-related interface above as implementation
 * detail that may change without notice.
 */

#ifndef LOWOHA_GROUP_MATMUL_DIRECT_HPP
#define LOWOHA_GROUP_MATMUL_DIRECT_HPP

#include <cstdint>
#include <vector>

#include "common/error_status.hpp"
#include "lowoha_operators/matmul/lowoha_common.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {

// --- MoE post-op: weighted-reduce after parallel expert GEMMs ---

/**
 * @brief Optional MoE post-op parameters for parallel group matmul.
 *
 * When supplied to @c group_matmul_direct (parallel mode only), the post-op
 * performs a weighted-reduce over pre-gathered expert output rows:
 *
 *   For each token t and hidden dim d:
 *     output[t, d] = Σ_k  topk_weights[t, k] * row_ptrs[t*topk+k][d]
 *
 * When @c skip_weighted is true, all weights are implicitly 1.0.
 *
 * The caller builds @c row_ptrs during the token-to-expert scatter step,
 * fusing scatter + gather in one pass on the frontend side.  Each entry
 * is a pointer to the start of a D-wide row in an expert dst buffer.
 * This design allows future fusion with the expert GEMM kernels.
 *
 * Constraints checked by validation:
 *   - @c row_ptrs and @c output must be non-null.
 *   - @c num_tokens > 0 and @c topk > 0.
 *   - @c ldc_output >= D (hidden dimension).
 *   - dst dtype must be FP32, BF16, or F16.  The weighted-reduce post-op
 *     itself runs on AVX-512F (with a scalar fallback) for all three
 *     dtypes and has no AVX-512-FP16 requirement of its own, so F16 works
 *     here even on AVX-512F-only hosts (and via the scalar path).  The
 *     AVX-512-FP16 requirement and the @c status_t::isa_unsupported
 *     rejection apply only to the F16 GEMM path: when invoked through the
 *     full @c group_matmul_direct flow, F16 is gated upstream by that GEMM
 *     ISA check, not by this post-op.
 *   - @c topk_weights required unless @c skip_weighted is true.
 */
struct group_matmul_moe_postop_params {
    /// Number of input tokens (rows in the output buffer).
    int num_tokens = 0;

    /// Number of experts selected per token.
    int topk = 0;

    /// Output buffer: row-major [num_tokens, ldc_output].
    /// First D columns of each row are written (FP32, BF16, or F16).
    void *output = nullptr;

    /// Leading dimension of the output buffer (>= D).
    int ldc_output = 0;

    /// Routing weights: tightly packed [num_tokens, topk] (row-major).
    /// Entry [t * topk + k] is the weight for token t's k-th expert.
    /// Required unless @c skip_weighted is true.
    const float *topk_weights = nullptr;

    /// When true, every routing weight is implicitly 1.0 and
    /// @c topk_weights may be nullptr (plain gather-sum, no weighting).
    bool skip_weighted = false;

    /// Pre-gathered row pointers: flat array of size num_tokens * topk.
    /// Entry row_ptrs[t * topk + k] points to the start of a D-wide row
    /// (FP32, BF16, or F16) in an expert dst buffer — the row that
    /// contributes to token t's k-th expert slot.
    ///
    /// The caller builds this during token-to-expert scatter:
    ///   row_ptrs[t * topk + k] = dst[expert_id] + row_j * ldc[expert_id]
    /// (with appropriate element-size scaling for the dst dtype).
    const void **row_ptrs = nullptr;
};

status_t validate_group_matmul_moe_postop(
        const group_matmul_moe_postop_params *postop, int D,
        data_type_t dst_elem);

status_t group_matmul_moe_postop_execute(
        const group_matmul_moe_postop_params *postop, int D, int num_threads,
        data_type_t dst_elem);

/// BF16 weighted reduce of columns [d0, d0 + n) of token `t` on the calling
/// thread, numerically identical to `group_matmul_moe_postop_execute`.  For
/// callers that are already inside a parallel region: it allocates nothing.
/// Requires AVX-512.
void group_matmul_moe_postop_bf16_cols(
        const group_matmul_moe_postop_params *postop, int t, int d0, int n);

/// `group_matmul_moe_postop_bf16_cols` for an F32 output and F32 rows.
void group_matmul_moe_postop_f32_cols(
        const group_matmul_moe_postop_params *postop, int t, int d0, int n);

/// `group_matmul_moe_postop_bf16_cols` for an F16 output and F16 rows.
void group_matmul_moe_postop_f16_cols(
        const group_matmul_moe_postop_params *postop, int t, int d0, int n);

// --- MoE gated activation: fused act(gate) * up after GEMM ---

/**
 * @brief Gated activation type for MoE fused gate+up GEMM.
 *
 * Applied after the GEMM that uses fused [gate_W | up_W] weights.
 * The GEMM output dst[M, 2*dim] is split into gate[:, 0:dim] and
 * up[:, dim:2*dim].  The activation computes in-place:
 *   dst[:, 0:dim] = act(gate) * up
 * The second half (up columns) becomes garbage after activation.
 * The caller passes ldc=2*dim to the subsequent down_proj GEMM as lda.
 */
enum class grp_matmul_gated_act_t : int {
    none = 0, ///< No gated activation (down_proj or unfused).
    silu_and_mul = 1, ///< SiLU(gate) * up — split-halves [gate | up] layout.
    gelu_and_mul = 2, ///< GELU(gate) * up — split-halves [gate | up] layout.
    swiglu_oai_mul = 3 ///< SwigluOAI — interleaved [g0,u0,g1,u1,...] layout.
};

/**
 * @brief Parameters for MoE gated activation post-op.
 *
 * Single struct (not per-expert) — all experts in a group_matmul call
 * use the same activation type.  The activation operates on each expert's
 * dst buffer in-place.
 */
struct grp_matmul_gated_act_params {
    grp_matmul_gated_act_t act; ///< Activation type (or none).

    grp_matmul_gated_act_params() : act(grp_matmul_gated_act_t::none) {}
};

/**
 * @brief Apply gated activation to all experts' dst buffers.
 *
 * For each expert e: dst[e][:, 0:dim] = act(dst[e][:, 0:dim]) * dst[e][:, dim:2*dim]
 * where dim = N[e] / 2.
 *
 * @param act_params  Activation type (nullptr or act==none → no-op).
 * @param dst         Per-expert output buffers from GEMM [M_e, N_e].
 * @param M           Per-expert row counts.
 * @param N           Per-expert column counts (must be even: N = 2*dim).
 * @param ldc         Per-expert leading dimensions of dst.
 * @param dst_dtype   Data type of dst buffers (FP32, BF16, or F16).
 *                    The activation runs on AVX-512F (with a scalar
 *                    fallback) for all three dtypes and has no
 *                    AVX-512-FP16 requirement of its own.  The
 *                    AVX-512-FP16 requirement applies only to the F16
 *                    GEMM path: in the full `group_matmul_direct` flow
 *                    F16 is gated upstream by that GEMM ISA check, not
 *                    by this activation post-op.
 * @param num_threads OMP thread count for parallel execution.
 */
status_t group_matmul_moe_act_execute(
        const grp_matmul_gated_act_params *act_params,
        const std::vector<void *> &dst, const std::vector<int> &M,
        const std::vector<int> &N, const std::vector<int> &ldc,
        data_type_t dst_dtype, int num_threads);

/**
 * @brief Apply gated activation in-place on a row range of a single expert.
 *
 * Serial by default — that is what callers already inside an OMP parallel
 * region need (ALGO 2 M-tile, ALGO 5/6 per-expert), since those parallelise
 * across tiles / experts and a nested team here would oversubscribe.
 *
 * Pass `num_threads > 1` ONLY from a serial context to spread this expert's
 * rows across a team.  ALGO 1 does that: its expert loop is serial with each
 * GEMM owning the whole team, so the activation would otherwise run on one
 * thread.  Doing it per expert inside the loop (rather than once after it)
 * keeps `dst` hot in L3 from the GEMM that just wrote it.
 *
 *
 * @param act         Activation type (none is a no-op).
 * @param dst         Expert output buffer [M, ldc].
 * @param row_start   First row to process (inclusive).
 * @param row_end     Last row to process (exclusive).
 * @param N           Total columns (must be even: N = 2*dim).
 * @param ldc         Leading dimension of dst.
 * @param dst_dtype   Data type of dst (f32, bf16, or f16).
 * @param num_threads Team size for the row loop; 1 (default) = serial.
 */
void apply_gated_act_inplace(grp_matmul_gated_act_t act, void *dst,
        int row_start, int row_end, int N, int ldc, data_type_t dst_dtype,
        int num_threads = 1);

/**
 * @brief Apply swiglu_oai_mul to an M x pairs interleaved tile, in-place.
 *
 * Used by the ALGO 3 N-tile fused-swiglu-oai path.  Each OMP thread owns a
 * pair-aligned column range [col_start, col_start + 2*pairs) of the matmul
 * output.  After an OMP barrier separates matmul from activation, this
 * function reads the thread's `pairs` interleaved (g, u) pairs from those
 * columns of every row and writes `pairs` activated values into columns
 * [col_start/2, col_start/2 + pairs) of the same rows.
 *
 * In-place safety: at col_start == 0 the read-ahead property (read 2n, 2n+1
 * before writing n) prevents self-corruption; at col_start > 0 the write
 * range is strictly to the left of the read range and cannot stomp it.
 * Cross-thread correctness relies on the caller placing a barrier between
 * the matmul writes and the first call into this function.
 *
 * Only swiglu_oai_mul is supported here (interleaved gate/up layout).
 * Split-halves activations (silu_and_mul / gelu_and_mul) reach this
 * non-custom tile path only on the WIDE caller layout (`ldc ≥ N`)
 * after the parallel dispatcher routes them away from the fused-CK
 * path; in that case the dispatcher runs the activation as a separate
 * post-pass over the wide [M, N] arena via
 * `group_matmul_moe_act_execute` (see the
 * `if (run_gated_act && !act_fused)` block in
 * `group_matmul_direct.cpp` — that block invokes the activation
 * module, which internally fans out to the per-expert vectorised
 * row helpers `execute_act_rows_avx512` (AVX-512 path) or
 * `execute_act_rows_scalar` (scalar fallback) in
 * `group_matmul_moe_act.cpp`), so this helper is never called with
 * silu / gelu.  (Note: the sibling helper `apply_gated_act_inplace`
 * in the same TU IS used by ALGO 1 / 2 / 5 / 6 dispatcher paths
 * and by the ALGO 3 Sequential strategy's tight-split-halves
 * fallback — but it is NOT called from inside
 * `group_matmul_moe_act_execute`.)  For the TIGHT caller layout the
 * fused-CK kernel handles all three gated kinds; when CK refuses on
 * silu / gelu (e.g. +bias), `n_tile_execute` routes the call to the
 * Sequential strategy fallback (see the `TIGHT_SPLIT_HALVES_FALLBACK`
 * comment in `n_tile_execute`).
 *
 * @param dst_buf    Expert output buffer (base pointer to row 0, col 0).
 * @param M          Number of rows in the expert's output.
 * @param col_start  First column in the interleaved buffer (must be even).
 * @param pairs      Number of (g, u) pairs this thread owns.
 * @param ldc        Leading dimension of dst_buf (elements, not bytes).
 * @param dtype      Buffer element type (f32, bf16, or f16).
 */
void apply_swiglu_oai_tile_rows(void *dst_buf, int M, int col_start, int pairs,
        int ldc, data_type_t dtype);

/**
 * @brief Out-of-place per-thread tile activation for swiglu_oai_mul.
 *
 * Reads pairs interleaved (g, u) elements per row from src_buf
 * starting at column src_col_start (must be even), applies swiglu_oai
 * (clamp + α-swish + (1 + u) factor), and writes `pairs` activated
 * values to dst_buf starting at column dst_col_start.  src_buf and
 * dst_buf can be different buffers with different strides — used by
 * the I-only fused MoE path where the matmul writes a wide tile to
 * per-thread scratch and the activation packs the half-width
 * activated result directly into a tight output arena, skipping the
 * round-trip through a global wide intermediate buffer.
 *
 * @param src_buf       Source buffer (per-thread scratch from wide matmul).
 * @param src_ldc       Leading dimension of src_buf (elements, not bytes).
 * @param src_col_start First column to read from src (must be even).
 * @param dst_buf       Destination buffer (tight output arena).
 * @param dst_ldc       Leading dimension of dst_buf (elements, not bytes).
 * @param dst_col_start First column to write in dst.
 * @param M             Row count.
 * @param pairs         Number of (g, u) pairs to process (= dst cols written).
 * @param dtype         Buffer element type (f32, bf16, or f16).
 */
void apply_swiglu_oai_tile_rows_out_of_place(const void *src_buf, int src_ldc,
        int src_col_start, void *dst_buf, int dst_ldc, int dst_col_start, int M,
        int pairs, data_type_t dtype);

// --- AOCL DLP-backed gated activations (implemented in
//     group_matmul_moe_act_dlp.cpp).  Same row-range contract as
//     apply_gated_act_inplace; callers can swap on a per-activation
//     basis once an ISA / env gate decides to use DLP. ---
//
// Layout (shared by silu_and_mul_dlp and gelu_and_mul_dlp):
//   gate occupies dst columns [0, dim), up occupies [dim, 2*dim),
//   where dim = N / 2.  The whole [m_rows × dim] block is processed in
//   a single DLP call.

/**
 * @brief Apply silu_and_mul to a row range via AOCL DLP.
 *
 * Effect (per row m in [row_start, row_end)):
 *   dst[m, 0:dim) = silu(dst[m, 0:dim)) * dst[m, dim:2*dim)
 *
 * @param dst       Expert output buffer [M, ldc].
 * @param row_start First row to process (inclusive).
 * @param row_end   Last row to process (exclusive).
 * @param N         Total columns (must be positive and even: N = 2*dim).
 * @param ldc       Leading dimension of dst (elements, not bytes).
 * @param dst_dtype Data type of dst (f32 or bf16).
 */
// Returns true on success (or no-op for empty range/null dst); false
// when DLP setup/execution fails and the caller must fall back to
// apply_gated_act_inplace().
bool silu_and_mul_dlp(void *dst, int row_start, int row_end, int N, int ldc,
        data_type_t dst_dtype);

/**
 * @brief Apply gelu_and_mul to a row range via AOCL DLP.
 *
 * Effect (per row m in [row_start, row_end)):
 *   dst[m, 0:dim) = gelu(dst[m, 0:dim)) * dst[m, dim:2*dim)
 *
 * AOCL chain: ELTWISE(GELU_ERF) + MATRIX_MUL(up half, ldm=ldc).
 *
 * Matches the exact-erf form used by gelu_scalar / gelu_avx512 in
 * group_matmul_moe_act.cpp, so results should agree with the AVX-512
 * kernel within rounding tolerance.
 *
 * @param dst       Expert output buffer [M, ldc].
 * @param row_start First row to process (inclusive).
 * @param row_end   Last row to process (exclusive).
 * @param N         Total columns (must be positive and even: N = 2*dim).
 * @param ldc       Leading dimension of dst (elements, not bytes).
 * @param dst_dtype Data type of dst (f32 or bf16).
 */
// Returns true on success (or no-op for empty range/null dst); false
// when DLP setup/execution fails and the caller must fall back to
// apply_gated_act_inplace().
bool gelu_and_mul_dlp(void *dst, int row_start, int row_end, int N, int ldc,
        data_type_t dst_dtype);

// Common DLP entry point.  Returns false when DLP can't handle the
// activation (currently: swiglu_oai_mul); caller must fall back to
// apply_gated_act_inplace().
bool apply_gated_act_inplace_dlp(grp_matmul_gated_act_t act, void *dst,
        int row_start, int row_end, int N, int ldc, data_type_t dst_dtype);

// --- Fused MoE: Op1(gate+up) → activation → Op2(down_proj) in one pass ---

/**
 * @brief Parameters for fused MoE execution (Op1 → Act → Op2).
 *
 * When provided to group_matmul_direct, the entire MoE block is executed
 * as a single API call.
 *
 * Current implementation — four possible outcomes, in dispatch order:
 *   1. Fused M-tile pipeline (ALGO 2): `try_fused_m_tile` executes
 *      Op1 → activation → Op2 per row slice for an eligible BF16,
 *      WOQ-INT4, or DQ-INT8 layer. It declines without writes.
 *   2. Fused per-expert pipeline (ALGO 5 only, default ON via
 *      ZENDNNL_GRP_MATMUL_ALGO5_VERTICAL_FUSION): Op1 → activation →
 *      Op2 for each expert in a single OMP region, so the W13
 *      intermediate stays cache-resident.  Engaged by
 *      try_fused_expert_parallel; a clean decline continues to path 3,
 *      while a failure after writes is terminal.
 *   3. Two-pass via group_matmul_execute: Pass 1 runs
 *      Op1 + gated activation (fused into the epilogue on ALGO 1/2/5/6,
 *      separate sub-pass on ALGO 3); Pass 2 runs Op2.  Both passes
 *      honour ZENDNNL_GRP_MATMUL_ALGO.
 *   4. Error — the call returns status_t::failure (e.g. prepacked
 *      custom-kernel weight on a non-ALGO-3 path).
 *
 * The weighted-reduce (moe_postop) always runs in a separate pass after
 * Op2 since it requires all experts' outputs to be complete.
 *
 * All vectors must have size num_ops (one entry per expert).
 *
 * Constraints:
 *   - N must be even when a gated activation (swiglu/silu/gelu_and_mul)
 *     is selected — those activations collapse pairs of cols.  N may be
 *     any positive value for act=none.
 *   - dst_down[i] must be at least [M[i], N_down[i]].
 *   - Op2's K-dimension (the row count of `down_weight[i]`) follows
 *     the activation:
 *         act gated   →  K_down = N[i] / 2  (down_weight is [N/2, N_down]).
 *         act = none  →  K_down = N[i]      (down_weight is [N,   N_down]).
 *     The caller's `down_weight[i]` and `ldb_down[i]` MUST be sized
 *     accordingly.  See `op2_k_for_act` in group_matmul_fused_moe.cpp
 *     for the formal contract.
 *   - Op2 inherits the caller-provided per-expert layout from Op1;
 *     transA=false is hardcoded for Op2, transB is inherited from Op1
 *     (typically both false for MoE row-major weights).
 *   - Op2's alpha/beta are hardcoded to 1.0/0.0 (down_proj is a clean
 *     overwrite-style GEMM; caller-provided alpha/beta apply to Op1
 *     only).
 */
struct grp_matmul_fused_moe_params {
    /// Per-expert down_proj weights — shape depends on activation
    /// (see the contract above): [N/2, N_down[i]] for gated acts,
    /// [N, N_down[i]] for act=none.
    /// Must use same dtype as Op1 weights (params[i].dtypes.wei), and their
    /// layout: native BRGEMM prepacks when Op1's are (params[i] with
    /// mem_format_b 'r' and a native_brgemm tag, or `any` where that
    /// resolves to native BRGEMM), GGML packs when Op1's are
    /// (packing.pack_format_b 1), and raw weights otherwise.
    std::vector<const void *> down_weight;
    std::vector<int> N_down; ///< Per-expert output columns of down_proj.
    std::vector<int> ldb_down; ///< Leading dimension of down_weight per expert.
    /// Bytes writable at EACH `down_weight[i]`, or 0 (default) for "exactly
    /// the logical extent".  The Op1 sibling is
    /// `matmul_params::wei_buffer_capacity_bytes`; this exists separately
    /// because Op2 weights travel in this struct rather than in `params[]`.
    /// Non-zero only when the caller allocated per-expert trailing slack,
    /// which is what lets an int8 down_proj reorder IN PLACE instead of
    /// holding a second full copy — its blocked layout is `N_down*4` bytes
    /// larger than the logical weight (a mandatory VPDPBUSD compensation
    /// row), so without slack the in-place gate can never fire.
    ///
    /// Scalar, unlike its per-expert neighbours above, because the extent
    /// is a property of the ALLOCATION rather than of an expert: callers
    /// carve `down_weight[]` out of one `[E, ...]` tensor, so every expert
    /// gets the same stride.  A caller holding genuinely separate
    /// per-expert allocations must leave this 0.
    std::vector<const void *>
            bias_down; ///< Per-expert bias for down_proj (nullptr OK).
    data_type_t bias_dt_down
            = data_type_t::none; ///< Bias dtype for Op2 (none = no bias).

    /// Declared AFTER the pre-existing members on purpose.  This is a public
    /// aggregate, so inserting a field ahead of `bias_down` would rebind
    /// positional initialisers such as
    /// `{down_weight, N_down, ldb_down, bias_down, bias_dt_down}` -- the
    /// `std::vector` would be matched against this `size_t` and downstream
    /// callers (zentorch among them) would stop compiling.  Appending keeps
    /// every existing initialiser valid and leaves this defaulted to 0.
    size_t down_wei_buffer_capacity_bytes = 0;

    // ─── Op2 (down_proj) weight quantization (optional) ──────────────────
    //
    // The fused-MoE dispatcher inherits the quant *scheme* knobs from
    // the caller's `params[i]` for Op2 — same `dtypes.wei`, same
    // `dtypes.compute`, same per-token `src_scale.dims`.
    //
    // `dynamic_quant` is the ONE exception: it is DERIVED for Op2, not
    // inherited.  Op2's source is always the float Op1 output, never the
    // caller's `src[]`, so it needs a source quant pass when its own
    // compute dtype is s8/u8 — but only for a `bf16` or `f32` Op1 output,
    // matching what the dynamic-quant reorder actually accepts.  An `f16`
    // intermediate is EXCLUDED: setting the flag there would hand Op2's s8
    // GEMM an unquantized source, so fused MoE leaves such a call on its
    // un-quantized dispatch instead.  A PRE-QUANTIZED s8 Op1 source
    // arrives with `dynamic_quant == false` yet Op2 must still narrow its
    // bf16 intermediate; there is no API to supply an Op2 source scale
    // because that buffer is library-internal.
    //
    // NOT EXPRESSIBLE: a mixed-precision MoE (e.g. INT8 W13 with a BF16
    // W2) — Op2 inherits `dtypes.wei` and `dtypes.compute` from Op1, so
    // both projections share one quant regime.  That would need separate
    // `down_wei_dt` / `down_compute_dt` fields here.
    //
    // Also carried separately is the down_weight scale
    // (and optional zero-point) tensor itself, because `down_weight[i]`
    // is a different tensor from Op1's `weight[i]` and therefore has
    // its own per-channel / per-group / per-tensor scale buffer.
    //
    // The two fields below carry exactly that:
    //   * `down_scale[i]` — per-expert weight scale for `down_weight[i]`.
    //   * `down_zp[i]`    — per-expert weight zero-point (asymmetric only;
    //                     leave default-constructed / `dims.empty()`
    //                     for symmetric quant).
    //
    // Both vectors are OPTIONAL and default-empty.  Behaviour matrix:
    //
    //   `params[i].dynamic_quant` | `params[i].dtypes.wei` | `down_scale` | Op2 scheme
    //   ─────────────────────────── ───────────────────────  ─────────── ────────────
    //   false                     | bf16 / f32             | empty      | Un-quantized (legacy default)
    //   false                     | s4 / u4                | populated  | WOQ S4 / U4 on Op2
    //   false                     | s8                     | populated  | (limited — see note below)
    //   true                      | s8                     | populated  | Dynamic INT8 on Op2 (runtime BF16→S8 reorder)
    //
    // One more admissible row, keyed on `dtypes.src` not `dynamic_quant`:
    //
    //   dynamic_quant=false AND dtypes.src=s8 AND dtypes.wei=s8
    //     → PRE-QUANTIZED Op1 source ("quantize once, then group" on the
    //       caller side).  Op1 consumes the s8 rows plus
    //       `quant_params.src_scale.buff` directly, the grouped DQ
    //       pre-pass early-exits, and Op2 derives `dynamic_quant=true`.
    //       Requires a caller-allocated `dst_down[]` — see the mode (2)
    //       CONSTRAINT below.
    //
    // The Op2-side runtime reorder for dynamic INT8 inherits its
    // `src_scale.dims` (and `dt`) from `params[i].quant_params.src_scale`
    // and lets the kernel allocate the runtime scratch internally —
    // the caller never sees nor manages an Op2-side `src_scale.buff`.
    //
    // Source granularity: per-tensor (`{1}` / `{1, 1}`) and per-token
    // (`{M, 1}`) dims are K-independent and are copied to Op2 verbatim.
    // Per-group (`{M, ngroups}` with `ngroups > 1`) is ACCEPTED but not
    // copied: Op1 reduces over `K[i]` (= K_in) while Op2 reduces over
    // `op2_k_for_act(N[i], act)` (= K_down), and K_in != K_down in
    // general, so Op1's ngroups cannot transfer verbatim (the invariant
    // at `docs/operator/low_overhead_operator/lowoha_matmul_operator.md:227`
    // requires source- and weight-side ngroups to match along K *per
    // pass*).  Op2 instead DERIVES its group count from the paired
    // `down_scale[i]`: dims `{G2, N_down}` (or `{1, G2, N_down}`) give
    // an Op2 source scale of `{M, G2}`, with `G2 = 1` when `down_scale`
    // is absent or not per-group.  A per-group source forces the
    // two-pass route, since vertical fusion requants per token only.
    // Per-group source ZERO-points are the case that is rejected — the
    // down-proj re-quant path is symmetric s8 only.
    //
    // Note on pure WOQ-S8: AOCL DLP's WOQ fast path is gated to s4/u4
    // only (see `aocl_postop.cpp::is_woq`); a bf16-src + s8-wei combo
    // without a caller-provided src_scale falls into the BF16-INT8
    // pre-quant path and is rejected.  Prefer S4 for WOQ or pair S8
    // weights with `dynamic_quant = true` on `params[i]`.
    //
    // Each per-expert quantization vector is validated independently:
    // if `down_scale` is non-empty it MUST hold at least `num_ops`
    // entries, and if `down_zp` is non-empty it MUST likewise hold at
    // least `num_ops` entries. Partial vectors are rejected up front to
    // avoid silently leaving tail experts un-quantized.
    struct down_weight_quant_t {
        const void *buff; ///< Pointer to quantization data buffer
        data_type_t dt; ///< Data type of the buffer
        std::vector<int64_t> dims; ///< Dimensions of the quantization tensor

        down_weight_quant_t() : buff(nullptr), dt(data_type_t::none), dims() {}
    };

    std::vector<down_weight_quant_t>
            down_scale; ///< Per-expert Op2 weight scale (down_weight[i]'s scale tensor).
    std::vector<down_weight_quant_t>
            down_zp; ///< Per-expert Op2 weight zero-point (asymmetric quant only; empty for sym).
    /// Per-expert Op2 f32 `wei_global_scale`, which an NVFP4 down weight
    /// requires and every other format refuses; same sizing rule as above.
    std::vector<down_weight_quant_t> down_global_scale;

    // ─── Op2 output mode selection (dst_down behaviour) ──────────────────
    //
    // The fused MoE op supports TWO modes for the down_proj output:
    //
    //   (1) Legacy / caller-allocated mode (BACKWARD COMPATIBLE):
    //       Caller allocates per-expert dst_down[i] buffers and supplies
    //       ldc_down[i] strides.  The library writes Op2 output there and
    //       returns.  Caller (or moe_postop) reads from dst_down[i].
    //       Engaged when dst_down is non-empty.
    //
    //   (2) Internal-alloc + src-reuse mode:
    //       Caller leaves dst_down empty.  The library:
    //         (a) obtains Op1 output scratch sized [M[i], N[i]] (wide)
    //             or [M[i], N[i]/2] (tight / swiglu_oai-compact) per
    //             expert in dst dtype;
    //         (b) runs Op1 + activation into the scratch;
    //         (c) runs Op2 reading from the scratch and writing BACK
    //             INTO the caller's src[] buffer (in-place reuse);
    //         (d) releases the scratch back to the library's internal
    //             per-thread arena for reuse.  The arena keeps its
    //             high-water capacity for subsequent calls.
    //       Caller then reads Op2 output from the same src[] buffer.
    //       Caller's `dst` parameter is ignored in this mode (typically
    //       passed as a vector of nullptrs or an empty vector).
    //
    //       CONSTRAINT for mode (2): per expert, `dtypes.src` ==
    //       `dtypes.dst`.  Op2 writes into src[] at row stride lda
    //       measured in DST elements.  A NARROWER src element (e.g. a
    //       pre-quantized s8 input with bf16 output) would overrun the
    //       allocation and, since src[] holds per-expert offsets into one
    //       grouped buffer, the next expert's rows; over-allocating src[]
    //       does not lift this, because the hazard is the pointer spacing
    //       and not the total size.  A WIDER src element is spacing-safe
    //       but is a mixed src/dst fused-MoE configuration that the
    //       dispatch does not compute, so equality rather than element-size
    //       parity is the gate.  Use mode (1), which composes freely with
    //       an internally-allocated Op1 dst.
    //
    //       Memory-lifetime note for mode (2):
    //         - The library does NOT call `free()` on the scratch at
    //           end-of-call.  Instead, Op1 scratch is allocated from a
    //           `static thread_local` arena (see `FusedMoEIntermediateArena` in
    //           group_matmul_fused_moe.cpp) that grows on demand to
    //           the largest sizeof(M * N * dst_elem) seen on THIS
    //           thread across all calls, and is retained for the
    //           lifetime of the thread (freed in the thread-local
    //           destructor when the thread exits).
    //         - Similarly, the Op1 setup-side scratch (dst-ptr arrays,
    //           per-expert ldc vectors, etc.) lives in a thread-local
    //           `FusedMoEDispatchScratch` whose std::vectors keep their
    //           allocated capacity across calls.
    //         - Net per-call allocator traffic in steady state is
    //           O(num_ops) field writes — no malloc/free on the hot
    //           path.
    //         - Per-thread resident-set footprint reflects the largest
    //           fused-MoE shape that thread has ever executed; across
    //           a pool of N worker threads the total resident footprint
    //           is bounded above by
    //             N × max_seen(M_total × N_max × sizeof(dst_elem)).
    //           Frameworks that briefly run an outsized MoE shape on
    //           many worker threads and do not want the footprint
    //           persisted should either (a) use mode (1) (caller-
    //           allocated dst_down) where the framework owns buffer
    //           lifetime directly, or (b) execute such shapes on a
    //           dedicated thread that can be torn down afterwards.
    //
    //       Caller-side preconditions for mode (2):
    //         - src[i] must point to WRITABLE memory.  The const_cast
    //           inside the library is well-defined because the caller
    //           opted in by clearing dst_down and dst[].
    //         - lda[i] >= N_down[i] so the Op2 row stride (which equals
    //           lda[i] in mode 2) fits within the original src row
    //           stride.  Naturally holds for MoE layers with
    //           hidden_dim = K_input = N_down.
    //         - **DTYPE EQUALITY REQUIRED** (gate G3):
    //           params[i].dtypes.src == params[i].dtypes.dst.
    //           Op2 writes dst-typed elements at row stride lda[i] (in
    //           dst-element units) into the caller's src[i] buffer, so a
    //           wider dst (e.g. bf16 src + f32 dst) makes the per-row
    //           write footprint exceed the per-row allocation and
    //           corrupts memory.  A wider SRC is spacing-safe but is
    //           rejected as well, because a mixed src/dst fused-MoE
    //           configuration is not a dispatch the library computes —
    //           hence equality, not element-size parity.  Enforced as an
    //           always-on guard in group_matmul_fused_moe_execute(); any
    //           mixed-dtype caller must use mode (1), where dst_down is
    //           sized for dst dtype independently of src.
    //         - src[i] buffer size must be at least
    //               M[i] * lda[i] * sizeof(dtypes.dst) bytes
    //           — the Op2 row-pitched write footprint.
    //
    // Mode (2) is targeted at frameworks that do their own token-grouping
    // scatter on src (so src is already a writable scratch), and their
    // own weighted-reduce gather on the Op2 output.  ZenDNN allocating
    // Op1 scratch internally (and freeing it at end-of-call) avoids
    // forcing the framework to size and own the W13 intermediate.
    std::vector<void *> dst_down; ///< Empty → mode (2); non-empty → mode (1).
    std::vector<int> ldc_down; ///< Stride for dst_down (mode (1) only).
};

/**
 * @brief Execute fused MoE: Op1(gate+up) → activation → Op2(down_proj)
 *        → optional MoE post-op (weighted reduce).
 *
 * Attempts the fused per-expert pipeline (try_fused_expert_parallel)
 * first when eligible; otherwise falls back to two passes of
 * group_matmul_execute, both honouring
 * ZENDNNL_GRP_MATMUL_ALGO.  See grp_matmul_fused_moe_params (above)
 * for the full design note.
 *
 * When `moe_postop` is non-null, the weighted-reduce post-op is invoked
 * automatically after Op2 with `D = fused.N_down[0]` (the planner has
 * already validated that N_down is uniform across experts in this
 * combination).  Passing `moe_postop = nullptr` skips the post-op so the
 * caller can read the per-expert Op2 outputs from `fused.dst_down[]`
 * and run their own gather elsewhere.
 *
 * @param execution_path_out If non-null, receives a string literal for logging.
 */
// Primary signature: takes optional moe_postop for the integrated
// weighted-reduce post-op.  No default on moe_postop so the older
// 5-trailing-arg overload below remains unambiguous.
status_t group_matmul_fused_moe_execute(
        const grp_matmul_fused_moe_params &fused, grp_matmul_gated_act_t act,
        data_type_t act_dtype, const std::vector<char> &layout,
        const std::vector<bool> &transA, const std::vector<bool> &transB,
        const std::vector<int> &M, const std::vector<int> &N,
        const std::vector<int> &K, const std::vector<float> &alpha,
        const std::vector<const void *> &src, const std::vector<int> &lda,
        const std::vector<const void *> &weight, const std::vector<int> &ldb,
        const std::vector<const void *> &bias, const std::vector<float> &beta,
        const std::vector<void *> &dst, const std::vector<int> &ldc,
        const std::vector<bool> &is_weights_const,
        std::vector<matmul_params> &params, int num_threads,
        const char **execution_path_out,
        const group_matmul_moe_postop_params *moe_postop);

// Legacy ABI-preserving overload: same as the original (pre-postop)
// signature.  Kept as a separate exported symbol so binaries linked
// against the older library version continue to find their mangled
// name; internally forwards to the primary overload with
// moe_postop = nullptr.  Source-level callers that previously relied
// on `execution_path_out`'s default get the same default here.
status_t group_matmul_fused_moe_execute(
        const grp_matmul_fused_moe_params &fused, grp_matmul_gated_act_t act,
        data_type_t act_dtype, const std::vector<char> &layout,
        const std::vector<bool> &transA, const std::vector<bool> &transB,
        const std::vector<int> &M, const std::vector<int> &N,
        const std::vector<int> &K, const std::vector<float> &alpha,
        const std::vector<const void *> &src, const std::vector<int> &lda,
        const std::vector<const void *> &weight, const std::vector<int> &ldb,
        const std::vector<const void *> &bias, const std::vector<float> &beta,
        const std::vector<void *> &dst, const std::vector<int> &ldc,
        const std::vector<bool> &is_weights_const,
        std::vector<matmul_params> &params, int num_threads,
        const char **execution_path_out = nullptr);

/**
 * @brief Release all fused-MoE thread-local scratch held by the
 *        current OMP thread team.
 *
 * Fused-MoE execution maintains two persistent thread-local surfaces
 * per worker (the Op1 arena slab and the Op2 dispatch-metadata
 * scratch vectors).  Each grows monotonically to the high-water
 * footprint that worker has seen and is freed only on thread exit.
 * For long-running model servers sharing an OMP thread pool with the
 * host process (vLLM, zentorch, ServerSocket, etc.), this means
 * fused-MoE scratch persists across workload phases — useful for
 * steady-state perf but undesirable when the host wants to bound
 * resident set size during quiescent windows.
 *
 * This API spawns a small OMP parallel region (`omp parallel`) so
 * EVERY worker thread in the current pool runs the per-thread reset
 * on its own TLS.  After return:
 *   * Op1 arena: `posix_memalign`-allocated slab is `free()`-d on
 *     every worker; the next fused-MoE call will re-allocate to
 *     fit.
 *   * Op2 scratch: every `std::vector` member's underlying allocation
 *     is released deterministically via the "swap with empty
 *     temporary" idiom (the temporary's dtor frees the old buffer at
 *     end of statement).  This is preferred over `shrink_to_fit()`
 *     because `shrink_to_fit()` is a non-binding REQUEST per the C++
 *     standard and some libstdc++ / allocator configurations may
 *     no-op it, which would defeat the purpose of this API.
 *   * Dynamic-quant pools: the per-expert and grouped source
 *     quantization buffers are freed; the next quantized call
 *     re-grows them.
 *
 * LIMITATION: the per-thread scratches inside the M-tile vertical
 * fusion executor and the N-tile tight-fused-epilogue path (both
 * `AlignedTileScratch` instances) are FUNCTION-local statics inside
 * OMP regions and CANNOT be reached from outside the executor without
 * re-entering it.  They are NOT released by this API; they remain
 * live until OMP thread exit.  For an absolute scratch reset, also
 * tear down the OMP pool (host-application concern).
 *
 * Intended for single-threaded use from a host-process "quiescent
 * window".  If called from inside an OMP parallel region it silently
 * no-ops (detected via `omp_in_parallel()`); the impl deliberately
 * avoids opening a nested `omp parallel` region whose semantics would
 * depend on `OMP_NESTED` and were never the intent of this API.
 * Thread-safe with respect to OTHER concurrent fused-MoE calls only
 * if those calls do not also use the thread pool this function is
 * sweeping.
 */
void clear_fused_moe_scratch();

// --- Parallel expert dispatch ---

/**
 * @brief Run independent expert GEMMs (parallel group matmul path).
 *
 * @param execution_path_out  If non-null, receives a static string literal for logging
 *                       ("sequential_execute", "m_tile_execute", "n_tile_execute",
 *                       "multilevel", or "per_expert").
 */
/**
 * @return true if the gated activation was fused into the ALGO's epilogue
 *         (caller should skip the separate activation pass).  false if
 *         the caller must apply activation separately.  Today:
 *           ALGO 1 / 2 / 5 / 6 — always fuse any supported activation.
 *           ALGO 3 N-tile      — fuses swiglu_oai_mul only (interleaved
 *                                layout); silu_and_mul / gelu_and_mul are
 *                                returned unfused because their split-
 *                                halves layout does not colocate (g, u)
 *                                pairs on the same thread's N-tile.
 */
/**
 * @brief Apply the grouped-AUTO WC=2 safety policy before any prepack/compute.
 *
 * `secondary_params` lets fused-MoE treat Op1 and Op2 as one weight pool.
 * Under AUTO, a pool whose every `matmul_params::weight_cache_type` is below 2
 * cannot be written in place, so it returns false without touching the
 * process-wide weight-cache mode or the mixed flag.
 * Returns true only when this call is authorised to register the single
 * in-place AOCL mutation used by mixed prompt/decode caching.
 * `auto_algo3_layer` marks a BF16/FP16 ALGO-3 MoE call
 * (`grp_matmul_auto_algo3_family`) or a single expert covered in both phases;
 * when the process keeps mixed mode and no phase can send the call off
 * ALGO 3, `*ck_inplace_licence` reports that, if the call runs ALGO 3, its
 * AOCL layouts must stay out-of-place and its custom-kernel pack may use
 * in-place storage where that family supports it (BF16 and FP16).
 */
bool prepare_auto_weight_cache(std::vector<matmul_params> &params,
        bool custom_kernel_effective,
        std::vector<matmul_params> *secondary_params = nullptr,
        bool auto_algo3_layer = false, bool *ck_inplace_licence = nullptr,
        bool strict_stable_decode_plan = false);

bool group_matmul_execute(const std::vector<char> &layout,
        const std::vector<bool> &transA, const std::vector<bool> &transB,
        const std::vector<int> &M, const std::vector<int> &N,
        const std::vector<int> &K, const std::vector<float> &alpha,
        const std::vector<const void *> &src, const std::vector<int> &lda,
        const std::vector<const void *> &weight, const std::vector<int> &ldb,
        const std::vector<const void *> &bias, const std::vector<float> &beta,
        const std::vector<void *> &dst, const std::vector<int> &ldc,
        const std::vector<bool> &is_weights_const,
        std::vector<matmul_params> &params, int num_threads,
        const char **execution_path_out,
        grp_matmul_gated_act_t fused_act = grp_matmul_gated_act_t::none,
        data_type_t act_dtype = data_type_t::none);

} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif
