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

/// The conditions of the machine the planning rules read, from its model
/// (UarchParams) only.
struct native_machine_t {
    /// An L3 domain of more than kNativeWideDomainCores cores
    /// (native_plan_domain_cores).
    bool wide_domain = false;
    /// UarchParams::physical_cores: the L2 caches of a team, one a core
    /// (native_plan_l2_caches).
    int physical_cores = 0;
};

inline native_machine_t native_machine(const UarchParams &uarch) {
    native_machine_t m;
    m.wide_domain = native_plan_domain_cores(uarch) > kNativeWideDomainCores;
    m.physical_cores = uarch.physical_cores;
    return m;
}

/// Whether a team of threads threads, dt to an L3 domain, fills every
/// domain it spans.
inline bool native_team_fills_domains(int threads, int dt) {
    return threads % dt == 0;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_MACHINE_HPP
