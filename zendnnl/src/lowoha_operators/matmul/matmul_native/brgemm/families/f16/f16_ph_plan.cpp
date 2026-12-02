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

#include "lowoha_operators/matmul/matmul_native/brgemm/families/f16/f16_plan.hpp"

#include <algorithm>

#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/gemv/native_gemv_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_grid.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"

#include "lowoha_operators/matmul/matmul_native/common/native_numerics.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

namespace {

constexpr int kSlabCols = native_slab_cols(native_kernel_kind_t::f16_ph);
static_assert(kSlabCols == 2 * kNativeMaxCallCols,
        "an F16_PH slab is two blocks of the widest call of the others");

} // namespace

int native_f16_ph_tile_cols(const native_plan_ctx_t &c) {
    const native_problem_t &p = c.p;
    if (p.M >= c.hp.f16.wide_min_m && p.pack_nr == kNativeMaxCallCols
            && p.N % kSlabCols == 0)
        return kSlabCols;
    return native_pack_tile_cols(c);
}

bool native_f16_ph_gemv_kernels() {
    return select_native_f16_ph_gemv(1) != nullptr;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
