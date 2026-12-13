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
 *******************************************************************************/

/// N-tile flat parallel's phase profile, for finding where a call's time
/// goes.  With ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_PROFILE set, each call's
/// threads time its phases; calls of one class (API, format, phase, shape,
/// epilogue, W2, weighted reduce, the team OpenMP gave and a token range) add
/// up, and the process prints one line per class
/// at exit: to stderr when the value is 1, else to `<value>.<pid>.txt`, which
/// it also writes every 1000 calls, for a process stopped by a signal.
/// Unset, a call reads one flag and times nothing.

#ifndef ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_ENGINE_PROFILE_HPP
#define ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_ENGINE_PROFILE_HPP

#include <cstdint>
#include <string>

#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/gmm_problem.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace ntile_flat_parallel {
namespace detail {
namespace prof {

/// A thread's phases of a call: quantizing the call's sources (`quant`) and
/// waiting for the others to (`quant_wait`); copying a run's rows and waiting
/// for them (`gather`); W13 tiles; quantizing a run's W2 sources (`requant`);
/// waiting for a W2 unit's runs (`ready_wait`); W2 tiles; the rest of its time
/// among the units (`claim`: taking units, spinning for them); waiting for the
/// team once its units are done, and once its share of the reduce is (`tail`:
/// until the team's last thread is done); its share of the weighted reduce.
enum phase : int {
    quant,
    quant_wait,
    gather,
    w13,
    requant,
    ready_wait,
    w2,
    claim,
    tail,
    reduce,
    kPhases
};

/// One thread's, on lines of its own: each thread adds to it at every unit.
struct alignas(64) thread_times {
    uint64_t ns[kPhases] = {};
    /// When the thread entered the region, when its last unit ended and when
    /// its share of the reduce did (zero without a reduce).
    uint64_t start = 0;
    uint64_t units_end = 0;
    uint64_t reduce_end = 0;
};

/// Whether ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_PROFILE is set.
bool on();

uint64_t now_ns();

/// Adds a call of problem `p` to its class: the times `t` of the `team`
/// threads OpenMP gave it, the serial planning before the region (`plan_ns`)
/// and the region's wall time.
void record(const planner::gmm_problem_t &p, bool prompt, const thread_times *t,
        int team, uint64_t plan_ns, uint64_t wall_ns);

/// Writes the classes so far to `path` as a snapshot does: through
/// `<path>.tmp`, which replaces it only once written whole; false, with
/// `path` left as it was, when it cannot.
bool write_profile(const std::string &path);

} // namespace prof
} // namespace detail
} // namespace ntile_flat_parallel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif
