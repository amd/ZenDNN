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
