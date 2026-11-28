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

#ifndef MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_ENGINE_SESSION_HPP
#define MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_ENGINE_SESSION_HPP

#include <atomic>

#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_partition.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_engine.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The per-thread state of engine E around a call's units: acquire(shape)
/// before each unit of a thread, with the plan's engine fields (the grid
/// the state is configured for: once per thread, again only when the grid
/// changes; repeats cost a thread-local test), release on every thread of
/// the region once its units are done (native_run_cpu_team_session).  An
/// engine with state defines its session where it is detected; a route of
/// the engine runs its team through native_run_cpu_team_session, and the
/// routes of the other engines call native_run_cpu_team as today.
template <native_engine_t E>
struct native_engine_session_t;

/// The vector engine holds no state across units.
template <>
struct native_engine_session_t<native_engine_t::vec> {
    static constexpr bool kHasState = false;
    static void acquire(const native_plan_engine_t &) {}
    static void release() {}
};

/// native_run_cpu_team for a route whose engine has a Session
/// (native_engine_session_t of the engine), in a region of its own, so that
/// no step of another team decides the release: each worker takes its
/// scratch of scratch_floats floats (scratch: native_thread_scratch, or a
/// source of the same contract), acquires the session for shape before each
/// of its units, and every thread of the region releases it once its units
/// are done, whatever scratch each worker got; the after step runs, after a
/// barrier past every release, only when every worker got its scratch, as
/// native_run_cpu_team runs it.  The release is the team's alone: after is
/// the call's own step (a gated call's pairing of its staged halves), which
/// releases nothing.  Fails when a worker gets no scratch, after the other
/// workers ran their units.
template <typename Session, typename Tile>
status_t native_run_cpu_team_session(const native_partition_t &part,
        int workers, int team, size_t scratch_floats, Tile &&tile,
        int *team_used, const native_team_step_t *after,
        const native_plan_engine_t &shape,
        float *(*scratch)(size_t) = native_thread_scratch) {
    std::atomic<bool> no_scratch {false};
    native_unit_deal_t deal;
    if (part.kind(workers) == native_partition_kind_t::blocks)
        part.deal(std::max(1, workers), deal);
    auto run = [&](int w, int n) {
        float *acc = scratch(scratch_floats);
        if (acc == nullptr) {
            no_scratch.store(true, std::memory_order_relaxed);
            return;
        }
        part.for_each(w, n, [&](const native_work_unit_t &u) {
            Session::acquire(shape);
            tile(u, acc);
        }, &deal);
    };
    if (workers <= 1 || team <= 1) {
        run(0, 1);
        if (team_used != nullptr) *team_used = 1;
        Session::release();
        if (after != nullptr && !no_scratch.load(std::memory_order_relaxed))
            after->run(after->ctx, 0, 1);
    } else {
        const int threads = std::max(workers, team);
#pragma omp parallel num_threads(threads)
        {
            const int given = omp_get_num_threads();
            const int n = std::min(workers, given);
            const int tid = omp_get_thread_num();
            if (tid < n) run(tid, n);
            if (tid == 0 && team_used != nullptr) *team_used = given;
            Session::release();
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

#endif // MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_ENGINE_SESSION_HPP
