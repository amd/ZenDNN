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

#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_partition.hpp"

#include "common/zendnnl_compat.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_family_traits.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_utils.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

native_partition_t::native_partition_t(
        const native_plan_t &plan, int M, int c0, int c1)
    : M_(M)
    , mb_(plan.mb)
    , nr_(plan.nr)
    , m_blocks_(plan.m_blocks)
    , c0_(c0)
    , c1_(c1)
    , col_groups_(plan.col_groups)
    , threads_(plan.threads)
    , row_unit_(plan.row_unit)
    , unit_tiles_(plan.unit_tiles)
    , domain_threads_(std::max(1, plan.domain_threads))
    , sb_blocks_(plan.sb_blocks)
    , traversal_(plan.traversal)
    , any_shape_(native_row_groups_any_shape(plan.kind)) {}

native_partition_kind_t native_partition_t::kind(int workers) const noexcept {
    if (unit_tiles_ > 0) return native_partition_kind_t::blocks;
    return col_groups_ > 0 && col_groups_ <= workers && workers == threads_
                    && c1_ - c0_ >= col_groups_
                    && (any_shape_
                            || (workers % col_groups_ == 0
                                    && (c1_ - c0_) % col_groups_ == 0))
            ? native_partition_kind_t::row_groups
            : native_partition_kind_t::slice;
}

int native_partition_t::deal_unit() const noexcept {
    return mb_ >= row_unit_ ? std::max(1, row_unit_) : 1;
}

int64_t native_partition_t::units() const noexcept {
    if (unit_tiles_ > 0)
        return static_cast<int64_t>(ceil_div(M_, deal_unit()))
                * ceil_div(c1_ - c0_, unit_tiles_);
    return static_cast<int64_t>(m_blocks_) * (c1_ - c0_);
}

void native_partition_t::deal(
        int workers, native_unit_deal_t &deal) const noexcept {
    // Past kNativeMaxUnitCursors domains, wider ones.
    deal.domain_threads = std::max(
            domain_threads_, ceil_div(workers, kNativeMaxUnitCursors));
    deal.count = ceil_div(workers, deal.domain_threads);
    deal.workers = workers;
    const int64_t groups = ceil_div(c1_ - c0_, unit_tiles_);
    // Blocks of whole row units of at most mb rows; units of one row where
    // mb is below the row unit.
    const int unit = deal_unit();
    const int64_t cap = std::max(1, mb_ / unit);
    const int64_t row_units = ceil_div(M_, unit);
    for (int d = 0; d < deal.count; ++d) {
        const int64_t w0 = static_cast<int64_t>(d) * deal.domain_threads;
        const int64_t w1 = std::min<int64_t>(workers, w0 + deal.domain_threads);
        const int64_t dw = w1 - w0;
        const int r0 = static_cast<int>(
                std::min<int64_t>(M_, row_units * w0 / workers * unit));
        const int r1 = static_cast<int>(
                std::min<int64_t>(M_, row_units * w1 / workers * unit));
        const int64_t units = ceil_div(r1 - r0, unit);
        // The fewest blocks of at most cap row units.  Where they give the
        // domain's workers fewer than kFewUnits units each, a unit is a large
        // share of a worker's work: up to dw more blocks where the busiest
        // worker then takes kGainPct percent fewer rows of units.  More
        // blocks read each column group's weight again.
        constexpr int64_t kFewUnits = 64, kGainPct = 3;
        const int64_t fewest = ceil_div(units, cap);
        int64_t blocks = fewest;
        if (fewest > 0 && fewest * groups < kFewUnits * dw) {
            const int64_t first
                    = ceil_div(fewest * groups, dw) * ceil_div(units, fewest);
            int64_t busiest = first;
            for (int64_t b = fewest + 1; b <= std::min(units, fewest + dw);
                    ++b) {
                const int64_t load
                        = ceil_div(b * groups, dw) * ceil_div(units, b);
                if (load < busiest && load * 100 <= first * (100 - kGainPct)) {
                    busiest = load;
                    blocks = b;
                }
            }
        }
        native_unit_cursor_t &c = deal.cursor[d];
        c.next.store(0, std::memory_order_relaxed);
        c.r0 = r0;
        c.r1 = r1;
        c.blocks = static_cast<int>(blocks);
        c.units = static_cast<int>(units);
        c.unit = unit;
        c.end = blocks * groups;
    }
}

void native_partition_t::row_range(
        int w0, int w1, int workers, int &r0, int &r1) const noexcept {
    const int64_t row_units
            = (static_cast<int64_t>(M_) + row_unit_ - 1) / row_unit_;
    r0 = static_cast<int>(
            std::min<int64_t>(M_, row_units * w0 / workers * row_unit_));
    r1 = static_cast<int>(
            std::min<int64_t>(M_, row_units * w1 / workers * row_unit_));
}

namespace {

/// The calling thread's scratch (native_thread_scratch).  Trivially
/// destructible: a call from an exit hook may reach it after the thread's
/// other thread-local objects are destroyed.
struct thread_scratch_t {
    float *p = nullptr;
    size_t floats = 0;
};

thread_local thread_scratch_t t_scratch;

void free_thread_scratch() {
    if (t_scratch.p != nullptr) zendnnl_aligned_free(t_scratch.p);
    t_scratch.p = nullptr;
    t_scratch.floats = 0;
}

/// Frees the thread's scratch at its exit.
struct scratch_owner_t {
    ~scratch_owner_t() { free_thread_scratch(); }
};

} // namespace

float *native_thread_scratch(size_t floats) {
    static thread_local scratch_owner_t owner;
    (void)owner;
    thread_scratch_t &t = t_scratch;
    if (t.floats < floats) {
        free_thread_scratch();
        t.p = static_cast<float *>(zendnnl_aligned_alloc(
                64, (floats * sizeof(float) + 63) & ~size_t {63}));
        t.floats = t.p != nullptr ? floats : 0;
    }
    return t.p;
}

size_t native_thread_scratch_floats() {
    return t_scratch.floats;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
