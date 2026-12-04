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

#ifndef MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_BRGEMM_LOOPER_HPP
#define MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_BRGEMM_LOOPER_HPP

#include <cstddef>
#include <cstdint>

#include "lowoha_operators/matmul/lowoha_common.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/common/gemm_descriptor.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_weight_view.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// Native BRGEMM over a native-layout weight: bf16 x bf16, u8 / s8 (or a
/// bf16 / f32 source quantized dynamically) x s8, s8 (or a bf16 / f32
/// source quantized dynamically) x s4, f32 x f32 and f16 x f16, into the
/// dst types its checks take.  A call it turns away before any work returns
/// unimplemented or isa_unsupported (failure for bad arguments), with *why
/// (when why is not null) naming the reason, and leaves dst and the weight
/// as they were; once work started, every error is failure.  desc.K,
/// desc.N and weight.pack_nr must satisfy native_layout_fits (the layout
/// rule's shape); a release build does not check them.  Every call reads the
/// weight's one layout: M = 1 on the GEMV kernels (native_gemv_ukernel.hpp),
/// whose results have the tiles' bits, every other M on the native tiles.
status_t native_brgemm_execute(const GemmDescriptor &desc,
        const native_weight_ref_t &weight, const void *src, void *dst,
        const void *bias, const matmul_params &params,
        const char **why = nullptr, bool quiet = false);

/// native_brgemm_execute with an M = 1 call on the native tiles instead of
/// the GEMV kernels: the reference the tests check the GEMV kernels' bits
/// against.
status_t native_brgemm_execute_on_tiles(const GemmDescriptor &desc,
        const native_weight_ref_t &weight, const void *src, void *dst,
        const void *bias, const matmul_params &params,
        const char **why = nullptr);

/// The status native_brgemm_execute would turn the call away with (success
/// when it would run it), with *why naming the reason, without running it:
/// every check up to the acquisition of the weight's layout.  dst and the
/// weight are not touched; a dynamic quantization of a bf16 / f32 source
/// goes into the call's own buffers, and the scales and zero points it
/// makes into the buffers of params.
status_t native_brgemm_check(const GemmDescriptor &desc,
        const native_weight_ref_t &weight, const void *src, void *dst,
        const void *bias, const matmul_params &params, const char **why);

/// The tiles of the matrices of a batched call: one call of the native
/// BRGEMM, checked, planned and prepared once (prepare), then run on each
/// matrix of the same shape, types and params (run), so that a matrix costs
/// its tiles and no more.  A matrix it runs has the bits
/// native_brgemm_execute gives the same call on it.  One thread at a time
/// uses an object; each thread of a batched call prepares its own.
class native_matrix_tiles_t {
public:
    native_matrix_tiles_t();
    ~native_matrix_tiles_t();
    native_matrix_tiles_t(const native_matrix_tiles_t &) = delete;
    native_matrix_tiles_t &operator=(const native_matrix_tiles_t &) = delete;

    /// Prepares the call native_brgemm_execute would run on these operands
    /// on the calling thread alone, and runs none of it: success, after
    /// which run() runs it; unimplemented for a call run() does not repeat,
    /// which native_brgemm_execute runs matrix by matrix (any but a bf16 or
    /// f32 call of two rows or more on a weight in the native layout the
    /// caller packed, of a source that is not transposed, with no gated
    /// activation and no softmax); else the status and *why of
    /// native_brgemm_check.  params and the buffers it names (a bias, the
    /// operands of the post-ops) outlive the last run(): every matrix
    /// takes them as they are.
    status_t prepare(const GemmDescriptor &desc,
            const native_weight_ref_t &weight, const void *src, void *dst,
            const void *bias, const matmul_params &params, const char **why);

    /// Whether prepare() succeeded.
    bool ready() const { return state_ != nullptr; }

    /// The prepared call on the source rows at src, the weight in the
    /// native layout at packed and the destination at dst, laid out as
    /// those prepare() took.  The first call makes the units of the plan,
    /// which a thread that only reads raw weights (run_rows_raw) never
    /// does.  failure when the thread has no memory for those units or no
    /// scratch for its accumulators, before any work.
    status_t run(const void *src, const void *packed, void *dst);

    /// Rows m0 .. m0 + rows of run(): the outputs of those rows of the
    /// matrix, and no other, with the bits run() gives them (src and dst
    /// are the matrix's first rows; post-op operands a row of the matrix
    /// names are read at that row).
    status_t run_rows(
            const void *src, const void *packed, void *dst, int m0, int rows);

    /// Whether the prepared call reads an f32 weight where the caller holds
    /// it, with nothing packed (run_rows_raw): an f32 call that only stores
    /// its sums to an f32 dst, in one K pass.  The f32 kernels read the K
    /// rows of a tile any stride apart, so they read 32 columns of a raw
    /// [K, N] weight as they read a block of its layout.  The first call
    /// makes the block of the columns past the last whole block of 32, K
    /// rows of 32 floats, when N has some: a call that never asks (one on
    /// prepacks or transposed weights) holds none, and one without memory
    /// for it reads no raw weight (false).
    bool reads_raw();

    /// run_rows() on the raw weight at weight, [K, N] f32 rows ldb floats
    /// apart, read where it lies: the same bits.  Only the columns past the
    /// last whole block of 32, when N has some, are copied (once per
    /// weight) into the block reads_raw() made.  For a call reads_raw()
    /// took; failure before any work for any other with such columns, or
    /// when the thread has no scratch.
    status_t run_rows_raw(const void *src, const void *weight, int ldb,
            void *dst, int m0, int rows);

private:
    struct state_t;
    state_t *state_ = nullptr;
};

/// The plan the paired tiles of a gated call over [gate | up] halves run
/// (native_weight_view_t) at width (native_paired_width): planned's, with
/// tiles width wide when that is wider (paired_wider), and the accumulators
/// of a tile's rows.  Where the wider tiles leave the static deal fewer
/// units than threads, row blocks of fewer rows give back the units the
/// plan was balanced for.
native_plan_t native_paired_plan(const native_plan_t &planned,
        const native_problem_t &problem, int width);

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_BRGEMM_LOOPER_HPP
