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

#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/engine/schedule.hpp"

#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/ntile_flat_parallel.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace ntile_flat_parallel {
namespace detail {

void prepare_queue(scratch_t &S, const queue_t &q, const nr32::tile_plan &p13,
        const nr32::tile_plan *p2) {
    if (S.left.size() < static_cast<size_t>(q.num_runs)) {
        const size_t runs = static_cast<size_t>(q.num_runs);
        S.left = std::vector<std::atomic<int>>(runs);
        S.ready = std::vector<std::atomic<int>>(runs);
        S.gather_next = std::vector<std::atomic<int>>(runs);
        S.gather_done = std::vector<std::atomic<int>>(runs);
    }
    for (int r = 0; r < q.num_runs; ++r) {
        S.left[r].store(0, std::memory_order_relaxed);
        S.ready[r].store(0, std::memory_order_relaxed);
        S.gather_next[r].store(0, std::memory_order_relaxed);
        S.gather_done[r].store(0, std::memory_order_relaxed);
    }
    for (int u = 0; u < q.n13; ++u)
        S.left[S.queue[u].run].fetch_add(1, std::memory_order_relaxed);
    if (S.claimed.size() < static_cast<size_t>(q.n_units)) {
        S.claimed = std::vector<std::atomic<uint8_t>>(
                static_cast<size_t>(q.n_units));
    }
    for (int u = 0; u < q.n_units; ++u)
        S.claimed[u].store(0, std::memory_order_relaxed);
    if (q.shared) {
        if (S.progress.size() < static_cast<size_t>(q.n_units)) {
            S.progress = std::vector<unit_progress_t>(
                    static_cast<size_t>(q.n_units));
        }
        for (int u = 0; u < q.n_units; ++u) {
            const int width = S.queue[u].width;
            const int cols = share_cols(width, u < q.n13 ? p13.step : p2->step,
                    q.share_chunks, q.share_min_steps);
            S.progress[u].col_next.store(0, std::memory_order_relaxed);
            S.progress[u].chunks_left.store(
                    (width + cols - 1) / cols, std::memory_order_relaxed);
        }
    }
    if (test_api::s_capture_ntile_flat_parallel.load(
                std::memory_order_relaxed)) {
        test_api::s_ntile_flat_parallel_last_units.store(
                q.n_units, std::memory_order_relaxed);
        test_api::s_ntile_flat_parallel_last_sweep.store(
                q.sweep, std::memory_order_relaxed);
        test_api::s_ntile_flat_parallel_last_shared.store(
                q.shared, std::memory_order_relaxed);
        uint64_t chunks = 0;
        for (int u = 0; u < q.n_units; ++u) {
            chunks += q.shared
                    ? static_cast<uint64_t>(S.progress[u].chunks_left.load(
                              std::memory_order_relaxed))
                    : 1;
        }
        test_api::s_ntile_flat_parallel_last_chunks.store(
                chunks, std::memory_order_relaxed);
    }
}

} // namespace detail
} // namespace ntile_flat_parallel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
