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

#ifndef MATMUL_NATIVE_COMMON_NATIVE_HW_HPP
#define MATMUL_NATIVE_COMMON_NATIVE_HW_HPP

#include <string>
#include <string_view>

#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// Hardware facts of the process.  The built-in heuristic reads
/// native_plan_uarch(*this): uarch, the physical cores of one L3 domain
/// (l3_domain_threads / smt) and physical_cores.  The other topology fields
/// feed only tuning-file matching and rule features, the CPU identity only
/// tuning-file matching.  A count that could not be detected is 0; an
/// identity field, empty or -1.  A cache size CPUID does not report holds
/// detect_uarch()'s default, which tuning-file matching treats as not
/// reported.  base_isa feeds only the ISA checks of the layout rule and of
/// native_brgemm_execute.
struct native_hw_t {
    UarchParams uarch; ///< detect_uarch()
    /// AVX-512 F, BW, VL and DQ and FMA (native_base_isa).
    bool base_isa = false;
    std::string vendor; ///< CPUID vendor string
    int family = -1; ///< CPUID family, extended family included
    int model = -1; ///< CPUID model, extended model included
    int stepping = -1; ///< CPUID stepping
    int logical_cpus = 0; ///< online logical CPUs, from the OS
    int smt = 0; ///< logical CPUs per core
    int physical_cores = 0; ///< logical_cpus / smt
    int l3_domain_threads = 0; ///< logical CPUs sharing the L3 of CPU 0
};

/// Detected once per process, on first use: by the layout rule, a native
/// BRGEMM plan or a tuning file.
const native_hw_t &native_hw();

/// What the native BRGEMM plan reads on hw: hw.uarch with l3_domain_cores =
/// l3_domain_threads / smt (smt 1 when unknown; at least 1), or 0 when
/// l3_domain_threads is unknown, where the plan uses family_l3_cores
/// instead; physical_cores = hw.physical_cores (0 when unknown); and
/// l3_domain_bytes 0 when CPUID reports no L3, where the plan
/// has no L3.
UarchParams native_plan_uarch(const native_hw_t &hw);

/// native_plan_uarch(native_hw()) with ZENDNNL_MATMUL_NATIVE_UARCH applied
/// (apply_native_uarch; a bad value is ignored), made once: a function of
/// CPUID and the environment alone.  The planner warns once of an ignored
/// value.
const UarchParams &native_plan_uarch();

/// Why native_plan_uarch() ignored ZENDNNL_MATMUL_NATIVE_UARCH; empty when it
/// did not.
const std::string &native_uarch_refusal();

/// The ZENDNNL_MATMUL_NATIVE_UARCH value native_plan_uarch() applied; empty
/// when it is unset or was ignored.
const std::string &native_uarch_text();

/// The bounds of the items of a machine model: a path's ipc above 0 and at
/// most kNativeUarchMaxIpc, its latency 1 to kNativeUarchMaxLatency, its
/// chains 1 to kNativeUarchMaxChains, the memory terms 1 to
/// kNativeUarchMaxCycles.
inline constexpr double kNativeUarchMaxIpc = 64;
inline constexpr int kNativeUarchMaxLatency = 64;
inline constexpr int kNativeUarchMaxChains = 64;
inline constexpr int kNativeUarchMaxCycles = 1 << 20;

/// The memory terms of a machine model, items of their own name.
inline constexpr const char *kNativeUarchMemoryKeys[]
        = {"mem_cycles", "stream_cycles"};

/// Applies a ZENDNNL_MATMUL_NATIVE_UARCH value to u, item by item:
/// "<path>_ipc=v" (dot products a cycle, above 0, at most 64),
/// "<path>_lat=n" (cycles, 1 to 64) and "<path>_chains=n" (independent
/// accumulators, 1 to 64) for a path of kNativeDotPathNames, and
/// "mem_cycles=n" and "stream_cycles=n" (the memory terms, 1 to 2^20), comma
/// separated; dot_source becomes set, so the cost model prices with the
/// result (native_dot_prices).  On a bad item returns false with why and
/// leaves u unchanged.
bool apply_native_uarch(
        UarchParams &u, std::string_view text, std::string &why);

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_COMMON_NATIVE_HW_HPP
