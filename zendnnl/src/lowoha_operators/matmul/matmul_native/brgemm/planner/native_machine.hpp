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

#ifndef MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_MACHINE_HPP
#define MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_MACHINE_HPP

#include <algorithm>
#include <cstdint>

#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The cores of an L3 domain past which the planning rules take the domain
/// as wide.
inline constexpr int kNativeWideDomainCores = 16;

/// Physical cores of one L3 domain of the machine: UarchParams::
/// l3_domain_cores, else family_l3_cores; at least 1.  The rules bounded by
/// the cores of an L3 domain read it, whatever domain_threads sets.
/// Defined with the cost model's machine terms (native_cost_model.cpp).
int native_plan_domain_cores(const UarchParams &uarch);

/// The threads of an L3 domain a team of threads threads takes where it has
/// more threads than the physical cores it runs on (UarchParams::
/// physical_cores; its threads share cores): the cores of a domain
/// (native_plan_domain_cores) times the team's threads a core, rounded up;
/// 0 for another team or unknown cores.  The plan takes it as a
/// domain_threads pin where none is set; as every domain map, it takes
/// thread w in domain w / domain_threads, as a compact binding gives, and
/// a binding that puts the threads of a core in different domains is
/// outside it.
int native_team_domain_threads(int threads, const UarchParams &uarch);

/// The conditions of the machine the planning rules read, from its model
/// (UarchParams) only.
struct native_machine_t {
    /// An L3 domain of more than kNativeWideDomainCores cores
    /// (native_plan_domain_cores).
    bool wide_domain = false;
    /// UarchParams::physical_cores: the cores of the team, one L2 cache a
    /// core, of which the plan's workers use theirs (native_plan_l2_caches).
    int physical_cores = 0;
    /// UarchParams::int8_wide_dot: INT8 dot products issue well beyond the
    /// rate of the other paths, faster than a call of 32 columns, which
    /// broadcasts or flips its source once per two of them, keeps up with.
    bool int8_wide_dot = false;
};

inline native_machine_t native_machine(const UarchParams &uarch) {
    native_machine_t m;
    m.wide_domain = native_plan_domain_cores(uarch) > kNativeWideDomainCores;
    m.physical_cores = uarch.physical_cores;
    m.int8_wide_dot = uarch.int8_wide_dot;
    return m;
}

/// Whether a team of threads threads, dt to an L3 domain, fills every
/// domain it spans.
inline bool native_team_fills_domains(int threads, int dt) {
    return threads % dt == 0;
}

/// The physical cores threads threads of a team of team threads run on, of
/// the cores the team runs on: on more threads than those cores (its
/// threads share them) the team takes them in order, as its domains do
/// (native_team_domain_threads), threads times cores over team, rounded up;
/// else one a thread, at most the cores; threads where the cores are unknown.
inline int native_team_threads_cores(int threads, int team, int cores) {
    if (cores <= 0) return threads;
    if (team <= cores) return threads < cores ? threads : cores;
    return static_cast<int>(
            (static_cast<int64_t>(threads) * cores + team - 1) / team);
}

/// The physical cores the first threads threads of a team of team threads
/// run on, of place_cores, the physical cores of the first n of its places
/// at n - 1 (places entries) of regular places (native_place_cores: no two
/// share a core, each holds the same number of cores): of each place, the
/// cores it adds to those before it, at most the threads the team binds
/// there (one a place; on more threads than places, team / places each,
/// one more on the first team % places).
inline int native_places_threads_cores(
        int threads, int team, const int *place_cores, int places) {
    const int share = team > places ? team / places : 1;
    const int rest = team > places ? team % places : 0;
    int left = threads, cores = 0, before = 0;
    for (int i = 0; i < places && left > 0; ++i) {
        const int held = std::min(left, share + (i < rest ? 1 : 0));
        cores += std::min(held, place_cores[i] - before);
        before = place_cores[i];
        left -= held;
    }
    return cores;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_MACHINE_HPP
