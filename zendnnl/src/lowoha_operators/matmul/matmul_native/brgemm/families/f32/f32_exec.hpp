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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_F32_F32_EXEC_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_F32_F32_EXEC_HPP

#include <cassert>

#include "common/zendnnl_compat.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/fp32/native_fp32_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/gemv/native_gemv_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_exec.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

using native_f32_operands_t
        = native_block_operands_t<float, native_fp32_ukernel_fn_t>;

/// The FP32 source rows (native_prepare_source_rows), then the kernels and
/// the destination (native_take_block_kernels); where the kernels write the
/// destination themselves, also the kernels of 16 columns, which compute a
/// last tile of at most 16 columns (tail_from_sums).
ZENDNNL_ALWAYS_INLINE inline status_t native_f32_prepare(
        const native_execute_call_t &c, const native_plan_t &p, int threads,
        const native_epilogue_t &ep, native_f32_operands_t &op) {
    const status_t st = native_prepare_source_rows(c, p, threads, op);
    if (st != status_t::success) return st;
    if (!native_take_block_kernels<native_kernel_kind_t::f32>(c, p, ep, op)) {
        error_handling::log_error("native BRGEMM: no f32 kernels for 1 .. ",
                p.mr, " rows at nr ", p.nr);
        return status_t::failure;
    }
    const native_kernel_registry_t &kernels = native_kernel_registry();
    if (op.dst != nullptr && op.runs == nullptr
            && kernels.covers(native_kernel_kind_t::f32, p.mr, 16))
        op.runs = kernels.table<native_kernel_kind_t::f32>(16);
    return status_t::success;
}

template <>
struct native_block_traits<native_route_t::f32>
    : native_block_route_traits<native_f32_operands_t, float, float> {
    static constexpr bool tail_from_sums = true;
};

/// The FP32 GEMV kernel of an M = 1 call over the blocks cols, which the
/// core's GEMV driver runs on the call's source row.  The kernels read
/// whole blocks: cols.runs is false (float_gemv in run_tiles).
ZENDNNL_ALWAYS_INLINE inline native_f32_gemv_fn_t native_f32_gemv_kernel(
        const native_gemv_cols_t &cols) {
    assert(!cols.runs);
    return select_native_f32_gemv(cols.nb);
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_F32_F32_EXEC_HPP
