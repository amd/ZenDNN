/*******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *******************************************************************************/

/// How the region's threads run a planned unit queue (planner/gmm_planner.hpp
/// plans it): the state they share, how they take units, how they share a
/// unit's chunks and how a unit waits for another's rows.  Nothing here
/// decides how a call runs; it reads the queue.

#ifndef ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_ENGINE_SCHEDULE_HPP
#define ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_ENGINE_SCHEDULE_HPP

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include <omp.h>

#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/engine/scratch.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/ntile_flat_parallel_config.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/gmm_planner.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/tile/nr32_tile.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace ntile_flat_parallel {
namespace detail {

using planner::queue_t;
using planner::share_cols;

inline void spin_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

/// Sets up the state the region's threads share over the planned queue `q`
/// of `S`: each run's W13 units left and readiness, its gather, each unit's
/// claim and, in a shared queue, each unit's chunks over the projections'
/// kernel steps (`p13`, and `p2` when the call is fused).
void prepare_queue(scratch_t &S, const queue_t &q, const nr32::tile_plan &p13,
        const nr32::tile_plan *p2);

/// Waits, pausing and then yielding, until `flag` reaches `value`.
inline void wait_for(const std::atomic<int> &flag, const int value) {
    const int spins = limits().wait_spins;
    for (int spin = 0; flag.load(std::memory_order_acquire) < value; ++spin) {
        if (spin < spins) {
            spin_pause();
        } else {
            std::this_thread::yield();
        }
    }
}

/// Thread t of T, once every unit of the shared queue `q` is taken: `run(u)`
/// for each unit u whose chunks are not all taken, W13 units before W2 units
/// (the end of a run's W13 units starts its W2 units), each projection's in
/// queue order or, with `own` (the threads ran their own units first), first
/// those whose own thread shares t's L3 (planner::l3_team_size).
template <typename Run>
void share_units(const scratch_t &S, const queue_t &q, const int T, const int t,
        const bool own, const Run &run) {
    const int team = own ? planner::l3_team_size(T, q.l3_cores) : T;
    const int lo = t / team * team, hi = std::min(T, lo + team);
    for (int proj = 0; proj < 2; ++proj) {
        const int first = proj == 0 ? 0 : q.n13;
        const int end = proj == 0 ? q.n13 : q.n_units;
        for (const bool own_l3 : {true, false}) {
            // o: the thread whose own unit u is.
            for (int u = first, o = 0; u < end;
                    ++u, o = o + 1 == T ? 0 : o + 1) {
                if ((o >= lo && o < hi) != own_l3) continue;
                if (S.progress[u].col_next.load(std::memory_order_relaxed)
                        < S.queue[u].width) {
                    run(u);
                }
            }
        }
    }
}

/// Runs, with every thread of the calling parallel region, each unit of the
/// queue `q` through `run(u)`, in queue order, or (planner::own_units_first)
/// each thread t of T first running its own units, those u with u % T == t,
/// its W13 units before its W2 units, so a call repeated with the same plan
/// gives each unit the thread, and the L3, that ran it last; then every
/// thread runs the units still unclaimed.  A W2 unit's wait is on W13 units
/// that are running or that their own thread reaches before any W2 unit, and
/// W13 units never wait.  Each unit's `run(u)` runs once, but in a shared
/// queue it takes the unit's chunks still free, and every thread then calls
/// `run(u)` for the units still running (share_units), so `run(u)` may run
/// for one unit on several threads at once, and more than once on a thread.
template <typename Run>
void run_units(scratch_t &S, const queue_t &q, std::atomic<int> &next_unit,
        const Run &run) {
    const int T = omp_get_num_threads(), t = omp_get_thread_num();
    const bool own = planner::own_units_first(T, q);
    if (!own) {
        for (;;) {
            const int u = next_unit.fetch_add(1, std::memory_order_relaxed);
            if (u >= q.n_units) break;
            run(u);
        }
    } else {
        const auto take = [&S](const int u) {
            return S.claimed[u].load(std::memory_order_relaxed) == 0
                    && S.claimed[u].exchange(1, std::memory_order_relaxed) == 0;
        };
        for (int u = t; u < q.n13; u += T) {
            if (take(u)) run(u);
        }
        for (int u = q.n13 + t; u < q.n_units; u += T) {
            if (take(u)) run(u);
        }
        for (int u = 0; u < q.n_units; ++u) {
            if (take(u)) run(u);
        }
    }
    if (q.shared) share_units(S, q, T, t, own, run);
}

} // namespace detail
} // namespace ntile_flat_parallel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_ENGINE_SCHEDULE_HPP
