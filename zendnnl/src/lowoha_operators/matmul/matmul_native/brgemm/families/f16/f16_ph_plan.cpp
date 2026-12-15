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
#include <cstdint>
#include <limits>

#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/gemv/native_gemv_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_grid.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_utils.hpp"

#include "lowoha_operators/matmul/matmul_native/common/native_numerics.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

namespace {

constexpr int kSlabCols = native_slab_cols(native_kernel_kind_t::f16_ph);
static_assert(kSlabCols == 2 * kNativeMaxCallCols,
        "an F16_PH slab is two blocks of the widest call of the others");

constexpr int kWideDecodeMinM = 8;
constexpr int kWideBatchM = 32;
constexpr int kWidePrefillMinM = 192;
constexpr int kWideTilesPerThread = 2;
constexpr int kWideMaxWorkerPct = 125;

/// Whether the wide tiles of the call keep the team busy and balanced. The
/// tiles are those the plan will count: its row blocks (the mb pin, else
/// block_rows, as in shaped_plan) times the column tiles of two blocks, and
/// the team is the one native_retained_threads keeps from them.
bool wide_tiles_fit(const native_plan_ctx_t &c) {
    const native_problem_t &p = c.p;
    const heuristic_params_t &hp = c.hp;
    const int mb
            = std::max(1, std::min(p.M, hp.mb > 0 ? hp.mb : hp.block_rows));
    const int64_t tiles
            = static_cast<int64_t>(ceil_div(p.M, mb)) * (p.N / kSlabCols);
    const int64_t threads = c.threads;
    if (threads <= 0 || tiles / threads < kWideTilesPerThread) return false;
    const int64_t workers
            = native_retained_threads(tiles, threads, hp.min_tiles_per_thread);
    // A small remainder can give just a few workers a third tile while the
    // rest wait. Limit the busiest worker's tiles to 125% of the average of
    // the team that min_tiles_per_thread will actually retain.
    return 100 * ceil_div(tiles, workers) * workers
            <= tiles * kWideMaxWorkerPct;
}

/// Whether the plan the automatic rule widened keeps the wide tiles: legal
/// under the call's pins (a col_groups pin the wide grid cannot divide drops
/// the whole override) and, as the makespan rule and the schedule left it, its
/// busiest worker within kWideMaxWorkerPct percent of the average of the
/// threads it keeps. The partition of the blocks schedule and of superblocks
/// cannot be weighed (native_partition_load): a plan of those, which the
/// configs of tuned entries and pins name, keeps its wide tiles.
bool wide_plan_holds(const native_plan_ctx_t &c, const native_plan_t &q) {
    if (validate_native_plan(q, c.p) != nullptr) return false;
    const native_partition_load_t load
            = native_partition_load(q, c.p.M, c.esz, c.wei_esz);
    if (load.work < 0) return true;
    const int64_t total = static_cast<int64_t>(c.p.M) * q.n_tiles * q.nr;
    return 100 * load.work * q.threads <= total * kWideMaxWorkerPct;
}

} // namespace

bool native_f16_ph_narrow_tiles(const native_plan_ctx_t &c,
        const native_plan_t &q, heuristic_params_t &narrow) {
    const heuristic_params_t &hp = c.hp;
    // Only the plan the automatic rule widened below prefill: a pinned nr, a
    // positive f16_wide_min_m and prefill keep theirs.
    if (q.kind != native_kernel_kind_t::f16_ph || q.nr != kSlabCols || hp.nr > 0
            || hp.f16.wide_min_m != 0 || c.p.M >= kWidePrefillMinM
            || wide_plan_holds(c, q))
        return false;
    narrow = hp;
    narrow.f16.wide_min_m = std::numeric_limits<int>::max();
    return true;
}

int native_f16_ph_tile_cols(const native_plan_ctx_t &c) {
    const native_problem_t &p = c.p;
    if (p.pack_nr != kNativeMaxCallCols || p.N % kSlabCols != 0)
        return native_pack_tile_cols(c);
    const int min_m = c.hp.f16.wide_min_m;
    if (min_m > 0) return p.M >= min_m ? kSlabCols : native_pack_tile_cols(c);
    // Single-call decode and the steady 32-row batch benefit from sharing
    // each source broadcast across both blocks. Keep other intermediate row
    // counts narrow: widening can change their K passes and slow them.
    const bool preferred_wide_rows
            = (p.M >= kWideDecodeMinM
                      && p.M <= native_call_rows(
                                 c.hp, kSlabCols, c.fam.tall_cols))
            || p.M == kWideBatchM;
    const int original_n = p.valid_n > 0 ? p.valid_n : p.N;
    const bool wide = p.M >= kWidePrefillMinM
            || (preferred_wide_rows && original_n % kSlabCols == 0
                    && wide_tiles_fit(c));
    return wide ? kSlabCols : native_pack_tile_cols(c);
}

bool native_f16_ph_gemv_kernels() {
    return select_native_f16_ph_gemv(1) != nullptr;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
