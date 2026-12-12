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

#ifndef MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_PARTITION_HPP
#define MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_PARTITION_HPP

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>

#include <omp.h>

#include "lowoha_operators/matmul/lowoha_common.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// Rows m0 .. m0 + rows of the output by tiles column tiles of the plan's nr
/// pack columns from n0, over all of K.
struct native_work_unit_t {
    int m0 = 0;
    int rows = 0;
    int n0 = 0;
    int tiles = 1;
};

enum class native_partition_kind_t : uint8_t { slice, row_groups, blocks };

/// The counter of one domain of a blocks run: the next of its units and
/// their count; its rows r0 .. r1, in blocks blocks of units row units of
/// unit rows (block b from row unit b * units / blocks).
struct alignas(64) native_unit_cursor_t {
    std::atomic<int64_t> next;
    int64_t end;
    int r0;
    int r1;
    int blocks;
    int units;
    int unit;
};

/// Domains of a blocks run, hence counters, at most.
inline constexpr int kNativeMaxUnitCursors = 64;

/// The counters of one blocks run of workers workers: each worker w takes
/// units from counter w / domain_threads; the workers of a counter with no
/// units, and every worker of a run of other than workers workers, take
/// them from the others in turn.
struct native_unit_deal_t {
    native_unit_cursor_t cursor[kNativeMaxUnitCursors];
    int count = 0;
    int domain_threads = 1;
    int workers = 0;
};

/// The tiles of column tiles c0 .. c1 of a plan, assigned to the workers of
/// a team: statically, or under the blocks schedule from counters.  Units
/// are generated, never stored.
class native_partition_t {
public:
    native_partition_t(const native_plan_t &plan, int M, int c0, int c1);
    /// blocks when plan.unit_tiles > 0; else row_groups when
    /// plan.col_groups > 0, workers == plan.threads and col_groups is at most
    /// workers and c1 - c0 and, unless the plan's family takes row groups of
    /// any shape (native_row_groups_any_shape), divides both; slice
    /// otherwise.
    native_partition_kind_t kind(int workers) const noexcept;
    /// Units of the range: m_blocks times c1 - c0 tiles, or under the blocks
    /// schedule the most a deal makes, blocks of one row unit (deal_unit())
    /// times the groups of unit_tiles column tiles (the last group may be
    /// narrower): a deal splits a domain's rows into more blocks than
    /// m_blocks where that leaves its busiest worker less work, so a team
    /// of units() workers leaves no unit of a deal of the plan's threads
    /// without a worker.
    int64_t units() const noexcept;
    /// The counters of a blocks run of workers workers: each domain of
    /// domain_threads adjacent workers counts the units of its rows, in
    /// proportion to its workers in whole row units, so that a domain writes
    /// the rows its threads read in a static split of the rows (the next
    /// operator's), column group by column group.  Its rows take blocks of
    /// at most mb rows, and more of them where that leaves its busiest
    /// worker less work.  Keeping a domain's rows on its workers assumes
    /// worker w runs on a core of domain w / domain_threads (threads pinned
    /// in order); otherwise every unit still runs once, but a slower domain
    /// takes no help from the others.
    void deal(int workers, native_unit_deal_t &deal) const noexcept;
    /// Calls f(unit) for every unit of worker w of workers, in execution
    /// order; a blocks run takes its units from deal, filled by deal() of
    /// this partition for this run (a run drains it).  Every unit of the
    /// range goes to exactly one worker.
    template <typename F>
    void for_each(int w, int workers, F &&f,
            native_unit_deal_t *deal = nullptr) const;

private:
    /// The rows of a blocks run's row unit: row_unit, or one where mb is
    /// below it.
    int deal_unit() const noexcept;
    /// Rows r0 .. r1 of the row group of workers w0 .. w1 of workers (whole
    /// row units, in proportion to the group's workers).
    void row_range(
            int w0, int w1, int workers, int &r0, int &r1) const noexcept;

    int M_;
    int mb_;
    int nr_;
    int m_blocks_;
    int c0_;
    int c1_;
    int col_groups_;
    int threads_;
    int row_unit_;
    int unit_tiles_;
    int domain_threads_;
    int sb_blocks_;
    native_traversal_t traversal_;
    bool any_shape_;
};

/// The calling thread's accumulator scratch of at least floats floats,
/// 64-byte aligned; kept for the thread's lifetime and grown, never shrunk,
/// and freed when the thread exits (a call after that, from an exit hook,
/// takes a new one).  nullptr when it cannot be allocated.
float *native_thread_scratch(size_t floats);

/// The floats of the calling thread's scratch; 0 while it has none.
size_t native_thread_scratch_floats();

/// A step every thread of a team region runs once all its units are done:
/// run(ctx, i, n) on thread i of the region's n.
struct native_team_step_t {
    void (*run)(const void *ctx, int i, int n) = nullptr;
    const void *ctx = nullptr;
};

/// A step of a team region before any unit: run(ctx, i, n) on each worker
/// i of the region's n workers, before its first unit; with all, on every
/// thread i of the region's n threads (also those that run no unit), after
/// which they meet at a barrier before any of them runs a unit.
struct native_entry_step_t {
    void (*run)(const void *ctx, int i, int n) = nullptr;
    const void *ctx = nullptr;
    bool all = false;
};

/// The call's OpenMP team: a region of team threads, the caller's team, of
/// which the first workers (at most the threads the runtime gives) run the
/// units of part, worker tid of workers, with their thread-local scratch of
/// scratch_floats floats; the other threads only meet them at the end of the
/// region.  Opening every region with the caller's team keeps one team size
/// across calls, so the runtime never resizes its team between them.  A
/// team of 1, or one worker without a step of all the threads, runs inline;
/// one worker with such a step opens the region, so that every thread of
/// the team runs the step.  team_used, when set, receives the
/// threads of the region (1 inline).  after, when set, runs on every thread
/// of the region (inline: once, 0 of 1) after a barrier past every unit.
/// before, when set, runs before the units (inline: once, 0 of 1): on each
/// worker once it has its scratch, or with all on every thread of the
/// region and then a barrier.  Fails when a worker gets no scratch, after
/// the other workers ran their units.
template <typename Tile>
status_t native_run_cpu_team(const native_partition_t &part, int workers,
        int team, size_t scratch_floats, Tile &&tile, int *team_used = nullptr,
        const native_team_step_t *after = nullptr,
        const native_entry_step_t *before = nullptr);

/// The first of worker w's tiles of a superblock of n tiles over workers
/// workers whose n % workers left-over tiles go to the workers from first
/// on, wrapping round: an even share each, and one more for those.
inline int64_t native_superblock_start(
        int64_t n, int workers, int first, int w) {
    const int64_t extra = n % workers;
    const int64_t before = first + extra <= workers
            ? std::min<int64_t>(std::max<int64_t>(w - first, 0), extra)
            : std::min<int64_t>(w, first + extra - workers)
                    + std::max<int64_t>(w - first, 0);
    return n / workers * w + before;
}

template <typename F>
void native_partition_t::for_each(
        int w, int workers, F &&f, native_unit_deal_t *deal) const {
    auto emit = [&](int m0, int rows, int tile) {
        const native_work_unit_t u {m0, rows, tile * nr_, 1};
        f(u);
    };
    if (kind(workers) == native_partition_kind_t::blocks) {
        assert(deal != nullptr && deal->count > 0);
        const int count = deal->count;
        const int first = std::min(w / deal->domain_threads, count - 1);
        const int span = c1_ - c0_;
        // Units of other domains only when the run has other workers than
        // the deal counted for, whose domains then may miss workers, or the
        // worker's domain was dealt none.
        const int domains
                = workers == deal->workers && deal->cursor[first].end > 0
                ? 1
                : count;
        for (int k = 0; k < domains; ++k) {
            native_unit_cursor_t &c = deal->cursor[(first + k) % count];
            for (;;) {
                const int64_t i
                        = c.next.fetch_add(1, std::memory_order_relaxed);
                if (i >= c.end) break;
                const int group = static_cast<int>(i / c.blocks);
                const int b = static_cast<int>(i % c.blocks);
                // The last block's whole units may end past INT_MAX.
                const int m0 = static_cast<int>(c.r0
                        + static_cast<int64_t>(b) * c.units / c.blocks
                                * c.unit);
                const int m1 = static_cast<int>(std::min<int64_t>(c.r1,
                        c.r0
                                + static_cast<int64_t>(b + 1) * c.units
                                        / c.blocks * c.unit));
                const int t0 = group * unit_tiles_;
                const native_work_unit_t u {m0, m1 - m0, (c0_ + t0) * nr_,
                        std::min(unit_tiles_, span - t0)};
                f(u);
            }
        }
        return;
    }
    if (kind(workers) == native_partition_kind_t::slice) {
        const int64_t tiles = units();
        const int64_t t1 = tiles * (w + 1) / workers;
        if (traversal_ == native_traversal_t::m_inner && sb_blocks_ > 0
                && sb_blocks_ < m_blocks_) {
            // Superblock by superblock, column by column: an even share of
            // each one's tiles, and its left-over tiles to the next workers
            // in turn from where the last superblock's stopped, so that no
            // worker takes more than one tile above another over the call.
            const int64_t cols = c1_ - c0_;
            int64_t dealt = 0;
            for (int r0 = 0; r0 < m_blocks_; r0 += sb_blocks_) {
                const int rows = std::min(sb_blocks_, m_blocks_ - r0);
                const int64_t n = rows * cols;
                const int first = static_cast<int>(dealt % workers);
                const int64_t u1
                        = native_superblock_start(n, workers, first, w + 1);
                for (int64_t u = native_superblock_start(n, workers, first, w);
                        u < u1; ++u) {
                    const int m0 = (r0 + static_cast<int>(u % rows)) * mb_;
                    emit(m0, std::min(mb_, M_ - m0),
                            c0_ + static_cast<int>(u / rows));
                }
                dealt += n;
            }
        } else if (traversal_ == native_traversal_t::m_inner) {
            for (int64_t t = tiles * w / workers; t < t1; ++t) {
                const int m0 = static_cast<int>(t % m_blocks_) * mb_;
                emit(m0, std::min(mb_, M_ - m0),
                        c0_ + static_cast<int>(t / m_blocks_));
            }
        } else {
            const int cols = c1_ - c0_;
            for (int64_t t = tiles * w / workers; t < t1; ++t) {
                const int m0 = static_cast<int>(t / cols) * mb_;
                emit(m0, std::min(mb_, M_ - m0),
                        c0_ + static_cast<int>(t % cols));
            }
        }
        return;
    }
    // Row groups of col_groups adjacent workers, the last of those left: a
    // group's rows in whole row units in proportion to its workers, and its
    // tiles (its row blocks of each column tile, column by column) split
    // evenly over its workers, so that a worker takes a run of whole column
    // tiles and parts of at most two more.
    const int g0 = w / col_groups_ * col_groups_;
    const int size = std::min(col_groups_, workers - g0);
    int r0 = 0, r1 = 0;
    row_range(g0, g0 + size, workers, r0, r1);
    const int64_t blocks = (static_cast<int64_t>(r1) - r0 + mb_ - 1) / mb_;
    const int64_t n = blocks * (c1_ - c0_);
    for (int64_t u = n * (w - g0) / size; u < n * (w - g0 + 1) / size; ++u) {
        const int m0 = r0 + static_cast<int>(u % blocks) * mb_;
        emit(m0, std::min(mb_, r1 - m0), c0_ + static_cast<int>(u / blocks));
    }
}

template <typename Tile>
status_t native_run_cpu_team(const native_partition_t &part, int workers,
        int team, size_t scratch_floats, Tile &&tile, int *team_used,
        const native_team_step_t *after, const native_entry_step_t *before) {
    std::atomic<bool> no_scratch {false};
    // The counters of a blocks run; the static schedules leave them unset.
    native_unit_deal_t deal;
    if (part.kind(workers) == native_partition_kind_t::blocks)
        part.deal(std::max(1, workers), deal);
    const native_entry_step_t *const each
            = before != nullptr && !before->all ? before : nullptr;
    const native_entry_step_t *const all
            = before != nullptr && before->all ? before : nullptr;
    auto run = [&](int w, int n) {
        float *acc = native_thread_scratch(scratch_floats);
        if (acc == nullptr) {
            no_scratch.store(true, std::memory_order_relaxed);
            return;
        }
        if (each != nullptr) each->run(each->ctx, w, n);
        part.for_each(w, n, [&](const native_work_unit_t &u) { tile(u, acc); },
                &deal);
    };
    const int wk = std::max(1, workers);
    if (team <= 1 || (wk <= 1 && all == nullptr)) {
        if (all != nullptr) all->run(all->ctx, 0, 1);
        run(0, 1);
        if (team_used != nullptr) *team_used = 1;
        if (after != nullptr && !no_scratch.load(std::memory_order_relaxed))
            after->run(after->ctx, 0, 1);
    } else {
        const int threads = std::max(wk, team);
#pragma omp parallel num_threads(threads)
        {
            const int given = omp_get_num_threads();
            const int n = std::min(wk, given);
            const int tid = omp_get_thread_num();
            if (all != nullptr) {
                all->run(all->ctx, tid, given);
#pragma omp barrier
            }
            if (tid < n) run(tid, n);
            if (tid == 0 && team_used != nullptr) *team_used = given;
            if (after != nullptr) {
#pragma omp barrier
                if (!no_scratch.load(std::memory_order_relaxed))
                    after->run(after->ctx, tid, given);
            }
        }
    }
    return no_scratch.load(std::memory_order_relaxed) ? status_t::failure
                                                      : status_t::success;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_PARTITION_HPP
