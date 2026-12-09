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

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_plan.hpp"

#include <algorithm>
#include <cstdint>

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_tile_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/int8/native_int8_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_utils.hpp"

#include "lowoha_operators/matmul/matmul_native/common/native_numerics.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

namespace {

/// Columns of one vector of an INT8 call (native_int8_call_rows' nv).
constexpr int kVectorCols = 16;

/// The K passes of a channel tile of rows rows: its K pass follows its rows
/// (native_int8_pass_quads).
void channel_row_passes(const native_plan_t &q, const native_problem_t &p,
        const native_tile_terms_t &t, int step_k, int64_t l1_pct_bytes,
        int rows, int &passes, bool &l1_fit) {
    const int k_quads = ceil_div(p.K, step_k);
    const int pass = std::max(
            1, native_int8_pass_quads(q, k_quads, t.pass_cols, rows, t.mr));
    passes = ceil_div(k_quads, pass);
    l1_fit = static_cast<int64_t>(t.pass_cols + t.mr) * pass * step_k * 100
            <= l1_pct_bytes;
}

} // namespace

bool native_int8_tile_terms(const native_plan_t &q, const native_problem_t &p,
        const UarchParams &uarch, const heuristic_params_t &hp,
        const native_tile_inputs_t &in, native_tile_terms_t &t) {
    t.slab_cols = native_int8_wide_col_width(q, q.nr);
    t.pass_cols = native_int8_pass_cols(q);
    t.mr = native_int8_wide_call_rows(q, t.slab_cols / kVectorCols);
    if (t.mr < 1) return false;
    t.l2_share = static_cast<double>(uarch.l2_bytes) * hp.int8.l2_pct / 100.0;
    t.kernel_sets = &native_int8_kernel_sets;
    if (native_route(p.route()).cls == native_route_class_t::group) {
        const int gs = p.wei_group_size > 0 ? p.wei_group_size : p.K;
        t.groups = ceil_div(p.K, std::max(1, gs));
        t.l1_fit
                = (t.pass_cols * in.wei_bytes + t.mr * in.src_bytes) * p.K * 100
                <= static_cast<double>(in.l1_pct_bytes);
    } else {
        t.row_passes = &channel_row_passes;
    }
    return true;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
