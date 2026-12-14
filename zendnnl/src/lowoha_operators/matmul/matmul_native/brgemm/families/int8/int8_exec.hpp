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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_EXEC_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_EXEC_HPP

#include "common/zendnnl_compat.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_call.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_tile.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_exec.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_partition.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The INT8 call's operands; with direct, the INT8 kernel stores the
/// destination itself (store).
struct native_int8_operands_t {
    native_int8_call_t call;
    native_int8_out_t store;
    bool direct = false;
};

/// The dequantization of the INT8 call takes its bias instead of the
/// epilogue: the plan and the call's decision both allow it.
ZENDNNL_ALWAYS_INLINE inline bool native_int8_bias_in_dequant(
        const native_plan_t &p, const native_int8_decision_t &decision) {
    return p.int8.bias_in_dequant && decision.bias_in_dequant;
}

/// The INT8 tile applies alpha and beta, and the epilogue of the call takes
/// alpha 1 and beta 0: the per-channel tile of the reference order applies
/// them to the integer sum, the group tile before the weight scales that
/// apply after the groups; the epilogue applies those of another per-group
/// call.
ZENDNNL_ALWAYS_INLINE inline bool native_int8_tile_alpha_beta(
        const native_int8_decision_t &decision) {
    return (decision.scheme == native_int8_scheme_t::per_channel
                   && decision.order == native_int8_order_t::reference)
            || decision.scales_after_groups;
}

/// Where the call of plan p, of decision, quantizes its source
/// (native_int8_call_t::dq): in the plan's mode (native_int8_plan_t::dq)
/// where its tile region can quantize it (native_int8_fuses_dq), else
/// before the region.  For a call on the tiles that is not a tile of a
/// batched call.
ZENDNNL_ALWAYS_INLINE inline native_int8_dq_t native_int8_dq(
        const native_execute_call_t &c, const native_int8_decision_t &decision,
        const native_plan_t &p) {
    if (p.int8.dq == native_int8_dq_t::separate
            || !native_int8_fuses_dq(c.desc, c.params, p.route,
                    p.int8.src_u8 && !p.gemv, decision.groups))
        return native_int8_dq_t::separate;
    return p.int8.dq;
}

/// The INT8 call of the plan, of route the plan's route, with its group
/// shifts and chunk claims each in shift_store when it is given and that
/// part fits it, the bias in the dequantization with bias_in_dequant
/// (native_int8_bias_in_dequant), and, when the epilogue is left with only
/// the store, the direct store.  The tiles of a plan of src_u8 read an s8
/// source as the call rewrites it (prepare_int8_call's u8_view); a plan of
/// the GEMV kernels, which read an s8 source as it is, does not.  The
/// caller sets op.call.dq beforehand (native_int8_dq) where the tile region
/// may quantize the source.
ZENDNNL_ALWAYS_INLINE inline status_t native_int8_prepare(
        const native_execute_call_t &c, const native_int8_decision_t &decision,
        const native_plan_t &p, bool bias_in_dequant,
        const native_epilogue_t &ep, native_int8_shift_store_t *shift_store,
        native_int8_operands_t &op, const char **why) {
    const GemmDescriptor &desc = c.desc;
    op.call.shift_store = shift_store;
    // Each worker quantizing the source takes buffers for the workers of
    // the call's units (run_units), not for its whole team.
    const int dq_workers = op.call.dq == native_int8_dq_t::worker
            ? static_cast<int>(std::min<int64_t>(p.threads,
                      native_partition_t(p, desc.M, 0, p.n_tiles).units()))
            : 0;
    const status_t st = prepare_int8_call(desc, c.params, decision, p.route,
            c.src, p.copy_block, p.copy_par_min, op.call, why,
            p.int8.src_u8 && !p.gemv, dq_workers);
    if (st != status_t::success) return st;
    if (desc.beta != 0.0f) {
        op.call.dst = c.dst;
        op.call.dst_dt = desc.dst_dt;
        op.call.ldc = desc.ldc;
    }
    if (bias_in_dequant) {
        op.call.bias = c.bias;
        op.call.bias_dt = c.params.dtypes.bias;
    }
    // An epilogue left with only the store: the INT8 kernel stores the
    // bf16 / f32 destination itself.
    if (p.int8.direct_store && decision.direct_store && ep.store_only) {
        op.store.dst = c.dst;
        op.store.bf16 = desc.dst_dt == data_type_t::bf16;
        op.store.ldc = desc.ldc;
        op.direct = true;
    }
    return status_t::success;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_EXEC_HPP
