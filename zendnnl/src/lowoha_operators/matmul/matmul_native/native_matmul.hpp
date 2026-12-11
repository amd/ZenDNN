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

#ifndef MATMUL_NATIVE_NATIVE_MATMUL_HPP
#define MATMUL_NATIVE_NATIVE_MATMUL_HPP

#include "common/profiler.hpp"
#include "lowoha_operators/matmul/lowoha_common.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The layout-rule query of a matmul call: a bf16 or f32 source the call
/// quantizes dynamically to u8 / s8 (over a weight whose format's contract
/// quantizes the source, native_contract_t::dynamic_quant) counts as that
/// type, and a {G > 1, N} weight scale as per-group.
native_layout_query_t native_layout_query_for(
        const matmul_params &params, int K, int N, int ldb, bool transB);

inline bool is_native_brgemm_algo(matmul_algo_t algo) {
    return algo == matmul_algo_t::native_brgemm_blocked
            || algo == matmul_algo_t::native_brgemm;
}

/// Whether an otherwise-unselected raw single MatMul belongs to the implicit
/// native default: on a CPU of the instruction set of its weight's layout
/// (native_default_isa), the process default of its weight type's route
/// (native_weight_route_t::default_call, in the module of its format:
/// formats/<fmt>/<fmt>_route.hpp).  A type without a route, or whose route
/// has no process default, keeps its existing execution route.
bool is_default_native_matmul(const matmul_params &params);

/// The default route has a kernel for a call of a src source (the type it
/// quantizes the source to, for a call it quantizes), a wei weight and a dst
/// destination (native_weight_route_t::default_kernel of the weight's route).
/// For other types it returns success with dst not written.
bool default_route_has_kernel(
        data_type_t src, data_type_t wei, data_type_t dst);

/// Why a process-wide native call the native BRGEMM does not serve keeps its
/// error instead of taking the default route: for these the default route
/// returns success with a dst that is wrong or not written, or it does not
/// implement the activation (the gaps of the weight's route,
/// native_weight_route_t::default_gap, among them).  Null for any other call.
const char *kept_from_default_route(char layout, int M, int N, float alpha,
        bool is_weights_const, matmul_gated_act_t gated_act,
        const matmul_params &params);

inline packed_format effective_prepacked_format(
        const matmul_params &params, matmul_algo_t configured) {
    return resolve_runtime_packed_format(params.reorder_format,
            params.dtypes.wei, prepacked_effective_src_dtype(params),
            configured);
}

/// The native BRGEMM looks at a native-tagged prepack, an explicit native
/// selection, or an otherwise-unset supported default-native call.
inline bool native_brgemm_selected(const matmul_params &params) {
    if (params.mem_format_b == 'r') {
        const auto configured = static_cast<matmul_algo_t>(
                matmul_config_t::instance().get_algo());
        return params.reorder_format.valid()
                && effective_prepacked_format(params, configured)
                == packed_format::native_brgemm;
    }
    const matmul_algo_t process = static_cast<matmul_algo_t>(
            matmul_config_t::instance().get_algo());
    // A process-native GGML call must enter the native ownership check even
    // when an explicit non-native API algorithm wins execution. With a raw
    // normalization it is handed back to that API backend; with a WC=2 native
    // image it fails closed instead of letting another backend read the image.
    if (params.packing.pack_format_b == 1 && is_native_brgemm_algo(process))
        return true;
    // Per-call API policy outranks the process environment for raw weights.
    // A concrete non-native request must not enter native merely because the
    // process is pinned to ALGO 3 and rely on a later hand-back.
    if (params.lowoha_algo != matmul_algo_t::none)
        return is_native_brgemm_algo(params.lowoha_algo);
    if (is_native_brgemm_algo(process)) return true;
    return process == matmul_algo_t::none && is_default_native_matmul(params);
}

/// The native algorithm requested by this call. Explicit policy wins;
/// otherwise an unset supported single call defaults to blocked native.
inline matmul_algo_t native_brgemm_requested_algo(
        const matmul_params &params, int batch_count) {
    if (params.mem_format_b == 'r') {
        const auto configured = static_cast<matmul_algo_t>(
                matmul_config_t::instance().get_algo());
        if (!params.reorder_format.valid()
                || effective_prepacked_format(params, configured)
                        != packed_format::native_brgemm)
            return matmul_algo_t::none;
        if (is_native_brgemm_algo(params.lowoha_algo))
            return params.lowoha_algo;
        const matmul_algo_t process = matmul_config_t::get_native_brgemm_algo();
        return is_native_brgemm_algo(process)
                ? process
                : matmul_algo_t::native_brgemm_blocked;
    }
    if (is_native_brgemm_algo(params.lowoha_algo)) return params.lowoha_algo;
    if (params.lowoha_algo == matmul_algo_t::none && batch_count == 1) {
        const matmul_algo_t process = static_cast<matmul_algo_t>(
                matmul_config_t::instance().get_algo());
        if (is_native_brgemm_algo(process)) return process;
        if (process == matmul_algo_t::none && is_default_native_matmul(params))
            return matmul_algo_t::native_brgemm_blocked;
    }
    return matmul_algo_t::none;
}

inline bool native_brgemm_requested(
        const matmul_params &params, int batch_count) {
    return native_brgemm_requested_algo(params, batch_count)
            != matmul_algo_t::none;
}

/// The tiles of a batched call on raw weights run on the native BRGEMM: a
/// call without lowoha_algo where the BMM setting names a native algorithm
/// (3 by default, or 6), or where it is explicitly unset and the process
/// names one for its single calls (ZENDNNL_MATMUL_ALGO=3 or 6), on a CPU
/// with the instruction set every native kernel needs. The batched layer
/// (bmm) then partitions
/// the call as it does for any kernel, and each tile is a call of the native
/// BRGEMM (bmm_native_execute) on a weight packed for the call, under either
/// algorithm: a batched call caches no layout.  A call that names an
/// algorithm, and any call of a process that names no native algorithm,
/// keep the kernel they had.
inline bool native_bmm_environment_selected() {
    const int32_t bmm = matmul_config_t::instance().get_bmm_algo();
    const bool named = is_native_brgemm_algo(static_cast<matmul_algo_t>(bmm))
            || (bmm == static_cast<int32_t>(matmul_algo_t::none)
                    && matmul_config_t::is_native_brgemm_algo());
    return named && native_base_isa();
}

inline bool native_bmm_selected(const matmul_params &params) {
    if (params.lowoha_algo != matmul_algo_t::none) return false;
    return native_bmm_environment_selected();
}

/// Whether process/BMM policy independently selects native prepacked BMM.
/// matmul_direct also routes a concrete native format directly, regardless
/// of this process-policy predicate.
inline bool native_bmm_prepacks_selected() {
    const matmul_algo_t bmm = static_cast<matmul_algo_t>(
            matmul_config_t::instance().get_bmm_algo());
    return (matmul_config_t::is_native_brgemm_algo()
                   || is_native_brgemm_algo(bmm))
            && native_base_isa();
}

/// The native algorithm a batched call on the native tiles logs as its
/// kernel: the one ZENDNNL_BMM_ALGO names, else the one the process names
/// for its single calls, else native_brgemm_blocked.
inline matmul_algo_t native_bmm_algo() {
    const matmul_algo_t bmm = static_cast<matmul_algo_t>(
            matmul_config_t::instance().get_bmm_algo());
    if (is_native_brgemm_algo(bmm)) return bmm;
    const matmul_algo_t process = matmul_config_t::get_native_brgemm_algo();
    return is_native_brgemm_algo(process)
            ? process
            : matmul_algo_t::native_brgemm_blocked;
}

/// The line a call without lowoha_algo logs when the process brings it to
/// the native BRGEMM and it runs on the default route instead, once per
/// reason and process: for a batched call the tiles of which the native
/// BRGEMM does not run.  reason is a string literal.
void native_note_default_route(const char *reason);

/// Runs a matmul_direct call that selects the native BRGEMM
/// (native_brgemm_selected) on it when the call is the native BRGEMM's:
///   * a call with either native lowoha_algo, or a single call without one
///     under a process-wide native algorithm (native_brgemm_requested).
///     A safe unimplemented / isa_unsupported refusal goes back to the caller
///     for AOCL-DLP fallback; a native prepack is converted there first.
///     Wrong arguments, damaged/in-place images and forms AOCL does not
///     compute correctly keep their error;
///   * a call on a buffer an earlier native call rewrote in place (whatever
///     algorithm the call selects);
/// Explicit AOCL-DLP prepacks stay on AOCL-DLP; their API format/algo pair
/// outranks a process-wide native mode.
/// Returns false for any other call, with the weight and dst untouched: the
/// caller continues on its other routes.  Returns true otherwise, with
/// status the call's status.  The native BRGEMM serves a call whose weight
/// decide_native_layout places on the layout (a raw ('n') weight, an image, or
/// a native prepack: mem_format_b 'r' with lowoha_algo native_brgemm, or
/// lowoha_algo unset under process-wide native_brgemm_blocked; the layout a
/// reorder_direct prepack under the same selection wrote, read where it lies
/// with no cache or rewrite),
/// single and row-major, with a plain
/// source, that uses only what the native BRGEMM implements, over the
/// weight's layout: M = 1 on the GEMV kernels, every other M on the native
/// tiles.  Any other call it takes is
/// not served: status is unimplemented
/// (isa_unsupported on a CPU without the instruction set its data types
/// need; failure for a buffer rewritten in place, which no other route
/// reads, or for bad arguments), checked before any work, with dst and the
/// weight untouched. A call that cannot fall back logs one error line.
/// Weight cache mode 2 rewrites a buffer in place only under
/// process-wide native_brgemm_blocked; a per-call blocked selection alone
/// caches out of place. native_brgemm always forces transient packing.
/// A call it takes logs the line matmul_direct logs, batch giving its batch
/// fields (batch_count both when null).
///
/// quiet: the call is one tile of a batched call (bmm_native_execute), which
/// logs the one line of the batched call itself: the tile logs none.
/// handback_reason receives the reason when the call is handed back.  When
/// report_handback is false that hand-back emits no default-route warning;
/// the caller must report the terminal refusal itself.
bool native_layout_matmul(char layout, bool transA, bool transB, int M, int N,
        int K, float alpha, const void *src, int lda, const void *weight,
        int ldb, const void *bias, float beta, void *dst, int ldc,
        bool is_weights_const, int batch_count, int num_threads,
        matmul_gated_act_t gated_act, matmul_params &params,
        zendnnl::profile::profiler_t *profiler, status_t &status,
        const matmul_batch_params_t *batch = nullptr, bool quiet = false,
        const char **handback_reason = nullptr, bool report_handback = true);

/// What native_layout_matmul does with the call, without running it and
/// without a log line: false when the call is not the native BRGEMM's (or
/// goes back to the caller for the default route); true
/// otherwise, with status success when the native BRGEMM serves it, or the
/// status native_layout_matmul returns and reason naming why.  Runs every
/// check of the native BRGEMM up to the point where it would change the
/// weight: dst and the weight stay untouched; a bf16 / f32 source it
/// quantizes goes into the call's own buffers, and the scales and zero
/// points it makes into the buffers of params.
bool native_layout_check(char layout, bool transA, bool transB, int M, int N,
        int K, float alpha, const void *src, int lda, const void *weight,
        int ldb, const void *bias, float beta, void *dst, int ldc,
        bool is_weights_const, int batch_count, int num_threads,
        matmul_gated_act_t gated_act, const matmul_params &params,
        status_t &status, const char *&reason);

class native_matrix_tiles_t; // native_brgemm_looper.hpp

/// native_layout_check of one matrix of a batched call on a weight in the
/// native layout (params as bmm_native_tile_params makes them; weight where
/// native_pack_weight packs or will pack it, no byte of which is read),
/// which keeps the call it checked in tiles: true when tiles.run() and
/// tiles.run_rows() run the matrices of the call's shape and params, false
/// when they run as calls of native_layout_matmul instead, or not at all
/// (native_matrix_tiles_t::prepare; native_layout_check tells which).  Runs
/// nothing and logs nothing.
bool native_layout_prepare(native_matrix_tiles_t &tiles, char layout,
        bool transA, int M, int N, int K, float alpha, const void *src, int lda,
        const void *weight, const void *bias, float beta, void *dst, int ldc,
        const matmul_params &params);

class native_weight_raw_hold_t;

/// For a call of layout native_layout_matmul handed back, or a batched call
/// it does not take (batch, null for a single call): holds the bytes the
/// default route reads of its weight (a GGML pack's blocks, an AOCL-DLP
/// prepack, or the raw weight as the call lays it out; of a batched call
/// its Batch_B matrices, batch_stride_wei elements apart or as the batched
/// kernels lay them out) in hold, which the caller keeps while the default
/// route reads them, as no in-place rewrite of them may run meanwhile,
/// whatever the process's weight cache mode is now.  Returns success;
/// failure, with one error line, when the bytes hold an image an in-place
/// rewrite wrote (no other route reads it), or when no memory holds them.
status_t native_hold_handed_back_weight(native_weight_raw_hold_t &hold,
        char layout, const void *weight, int K, int N, int ldb, bool transB,
        const matmul_params &params,
        const matmul_batch_params_t *batch = nullptr);

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_NATIVE_MATMUL_HPP
