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
#include <vector>
#include <string_view>

#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_engine.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format_desc.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// Hardware facts of the process.  The built-in heuristic reads
/// native_plan_uarch(*this): uarch, the physical cores of one L3 domain and
/// the physical cores the process runs on.  The other topology fields, which
/// describe the machine, feed only tuning-file matching and rule features,
/// the CPU identity only tuning-file matching.  A count that could not be
/// detected is 0; an identity field, empty or -1.  A cache size CPUID does
/// not report holds detect_uarch()'s default, which tuning-file matching
/// treats as not reported.  base_isa feeds only the ISA checks of the layout
/// rule and of native_brgemm_execute.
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
    // Appended at the end: the fields above keep their offsets, which code
    // of every call reads (native_base_isa).
    /// The accel engine; all zero, as nothing detects one yet.  Its cost
    /// terms are the planner's model's (native_plan_accel).
    native_accel_caps_t accel;
    /// The CPUs the process may run on (on Linux those of the OpenMP places,
    /// else the affinity of the thread that detects them, which the threads
    /// it starts inherit: native_affinity_cpus), as native_cpuset_topology
    /// counts them; all zero where not read, where the plan takes the
    /// machine's counts.  Read once, with the rest: a later change of the
    /// affinity or the places, or a call from a thread bound to other CPUs,
    /// plans on the set read then.
    int cpuset_cpus = 0;
    int cpuset_cores = 0;
    int cpuset_l3_threads = 0;
    int cpuset_smt = 0;
    /// The physical cores of the places the threads of a team of the
    /// detecting thread are bound to (native_team_places,
    /// native_team_place_cores): where the runtime binds them to the places
    /// of its partition in order from the thread's own place (close, or
    /// true), place_cores[n - 1] is the physical cores of the first n of
    /// them; where it binds them all to the place of the thread that starts
    /// the team (primary, or master), the one entry is the physical cores of
    /// that place; empty otherwise and for places that are not regular
    /// (native_place_cores), where a team takes the cores of the set.
    std::vector<int> place_cores;
};

/// The topology of a set of CPUs.
struct native_cpuset_t {
    int cpus = 0; ///< CPUs of the set
    int cores = 0; ///< physical cores with a CPU of the set
    /// The most logical CPUs one CPU of the set shares its L3 with, CPUs
    /// outside the set included.
    int l3_threads = 0;
    /// The most logical CPUs a core of the set holds, CPUs outside the set
    /// included.
    int smt = 0;
};

/// The topology of the CPUs cpus as the sysfs CPU directory root describes
/// them: root/cpu<n>/topology/thread_siblings_list and the shared_cpu_list
/// of the level-3 cache under root/cpu<n>/cache/index<i>.  cores and smt
/// are 0 when a CPU's siblings cannot be read, l3_threads when a CPU's L3
/// cannot.
native_cpuset_t native_cpuset_topology(
        const std::vector<int> &cpus, const std::string &root);

/// The physical cores of the first n places of places (each a list of CPUs)
/// at n - 1, as the thread_siblings_list of each CPU under the sysfs CPU
/// directory root gives them, for regular places: no two share a CPU or a
/// physical core and each holds the same number of cores, so the first n
/// hold n times the cores of one.  Empty for places that are not regular
/// (places of one CPU each, the two CPUs of a core in two places, among
/// them) and when a CPU's siblings cannot be read.
std::vector<int> native_place_cores(
        const std::vector<std::vector<int>> &places, const std::string &root);

/// How the OpenMP runtime binds the threads of a team to its places: not
/// in order (none: no binding, or spread, whose threads take places
/// apart), in order from the first place (close, or true), or every thread
/// to the place of the thread that starts the team (primary, or master).
enum class native_place_bind_t { none, in_order, primary };

/// The places a team of a thread on place at takes, in the order the
/// runtime binds its threads to them: of places (each a list of CPUs, by
/// place number) those of the thread's place partition (place numbers,
/// all of places where empty), from place at on, wrapping round; from the
/// partition's first where at is not one of them.
std::vector<std::vector<int>> native_team_places(
        const std::vector<std::vector<int>> &places,
        const std::vector<int> &partition, int at);

/// native_hw_t::place_cores of a team's places in their order
/// (native_team_places), bound as bind says, each CPU's core from its
/// thread_siblings_list under the sysfs CPU directory root: in order, the
/// physical cores of the first n places at n - 1 (native_place_cores);
/// primary, one entry, the physical cores of the first place, the place of
/// the thread that starts the team; empty for none, for no place, for
/// places that are not regular and where a CPU's siblings cannot be read.
std::vector<int> native_team_place_cores(
        const std::vector<std::vector<int>> &places, native_place_bind_t bind,
        const std::string &root);

/// The CPUs the calling thread may run on, in CPU order: its affinity,
/// which the threads it starts inherit; empty where it cannot be read, and
/// off Linux.
std::vector<int> native_affinity_cpus();

/// The physical cores a team of threads threads of the process runs on,
/// where its CPU set is read and holds at least threads CPUs: those of the
/// places the team is bound to (place_cores; all of them for a team of more
/// threads than places, under a primary binding the one place's for any
/// team), else the set's (cpuset_cores); else, and where the set's cores
/// were not read, the machine's (physical_cores); 0 when unknown.
int native_hw_team_cores(const native_hw_t &hw, int threads);

/// hw.place_cores where the process's CPU set is read and holds a team of
/// threads threads (native_hw_team_cores reads them there), else empty.
const std::vector<int> &native_hw_place_cores(
        const native_hw_t &hw, int threads);

/// The physical cores of the process's CPU set (cpuset_cores) where it is
/// read and holds at least threads CPUs, else the machine's
/// (physical_cores); 0 when unknown.  The tuning file's cores key reads it
/// for the default team, of thread_guard::max_threads() threads (the
/// nthreads ICV at the first call into the library, which a call's own team
/// does not change).
int native_hw_process_cores(const native_hw_t &hw, int threads);

/// The physical cores of one L3 domain of the machine hw describes:
/// l3_domain_threads / smt (smt 1 when unknown; at least 1), or
/// family_l3_cores when l3_domain_threads is unknown.  The tuning file's
/// l3_cores key reads it.
int native_hw_domain_cores(const native_hw_t &hw);

/// Whether hw runs kernels of engine: vec, the vector engine, on the base
/// instruction sets; accel when its engine is present.
inline bool native_engine_offered(
        native_engine_t engine, const native_hw_t &hw) {
    return engine == native_engine_t::vec ? hw.base_isa : hw.accel.present();
}

/// Detected once per process, on first use: by the layout rule, a native
/// BRGEMM plan or a tuning file.
const native_hw_t &native_hw();

/// While hidden, native_hw() reports no isa (other than base), as on a CPU
/// without it: the layout rule refuses the calls whose kernels need it
/// (isa_unsupported).  Shown again, it reports the CPU's.  For tests;
/// between calls.
void native_hide_isa(native_isa_t isa, bool hidden);

/// What the native BRGEMM plan reads on hw: hw.uarch with l3_domain_bytes 0
/// when the CPU reports no L3, where the plan has no L3, and the topology of
/// the process's CPU set where it is read (cpuset_cpus): physical_cores its
/// cores (cpuset_cores, else physical_cores; 0 when unknown) and
/// l3_domain_cores the physical cores of one L3 domain of those CPUs
/// (cpuset_l3_threads / cpuset_smt where read, else l3_domain_threads / smt,
/// smt 1 when unknown; at least 1), else, where nothing describes the L3,
/// those cores as one domain sharing one L3 of the size the CPU reports; where
/// the set is not read, the machine's: physical_cores, and l3_domain_cores
/// l3_domain_threads / smt, or 0 where the L3 is not described, where the
/// plan uses family_l3_cores.
UarchParams native_plan_uarch(const native_hw_t &hw);

/// u with the topology a team of threads threads of the process runs on:
/// where the process's CPU set is read and holds at least threads CPUs,
/// physical_cores native_hw_team_cores and l3_domain_cores as
/// native_plan_uarch(hw) gives it; else the machine's, as native_plan_uarch
/// gives it for a set that is not read.
UarchParams native_team_uarch(
        UarchParams u, const native_hw_t &hw, int threads);

/// Whether native_plan_uarch(hw) takes the cores the process runs on as one
/// L3 domain, nothing describing the L3.
bool native_plan_domain_assumed(const native_hw_t &hw);

/// native_plan_uarch(native_hw()) for the default team, of
/// thread_guard::max_threads() threads (native_team_uarch), with
/// ZENDNNL_MATMUL_NATIVE_UARCH applied
/// (apply_native_uarch; a bad value is ignored), made once: a function of
/// the CPU, the CPUs the process may run on and the environment alone.  The
/// planner warns once of an ignored value.
const UarchParams &native_plan_uarch();

/// The accel terms of the model native_plan_uarch() gives: zero terms with
/// the accel items of the ZENDNNL_MATMUL_NATIVE_UARCH value it applied, made
/// with it.
const native_accel_terms_t &native_plan_accel();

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

/// The accel terms of a machine model (native_accel_terms_t), items of
/// their own name: "accel_<op>_rate" for an op of kNativeAccelOpNames, then
/// the latency, drain, panel, session and SMT share, each "accel_" and the
/// name here.  A rate is above 0 and at most kNativeUarchMaxIpc, the latency
/// 1 to kNativeUarchMaxLatency, the share 1 to 100 percent, the other terms
/// 1 to kNativeUarchMaxCycles.
inline constexpr const char *kNativeUarchAccelKeys[]
        = {"lat", "drain", "panel", "session", "smt_pct"};
/// The largest value of each, by kNativeUarchAccelKeys.
inline constexpr int kNativeUarchAccelMax[]
        = {kNativeUarchMaxLatency, kNativeUarchMaxCycles, kNativeUarchMaxCycles,
                kNativeUarchMaxCycles, 100};
static_assert(
        std::size(kNativeUarchAccelMax) == std::size(kNativeUarchAccelKeys),
        "a bound per accel key");

/// Applies a ZENDNNL_MATMUL_NATIVE_UARCH value to u and accel, item by item:
/// "<path>_ipc=v" (dot products a cycle, above 0, at most 64),
/// "<path>_lat=n" (cycles, 1 to 64) and "<path>_chains=n" (independent
/// accumulators, 1 to 64) for a path of kNativeDotPathNames, and
/// "mem_cycles=n" and "stream_cycles=n" (the memory terms, 1 to 2^20), to u;
/// the accel items (kNativeUarchAccelKeys) to accel; comma separated.  With
/// such an item of u, dot_source becomes set, so the cost model prices with
/// the result (native_dot_prices); accel items alone leave u as it is.
/// "<flag>=0|1" for a flag of kNativeUarchFlags (its item, no rate of the
/// cost model) sets that flag of UarchParams::flags and nothing else.  On a
/// bad item returns false with why and leaves u and accel unchanged.
bool apply_native_uarch(UarchParams &u, native_accel_terms_t &accel,
        std::string_view text, std::string &why);

/// apply_native_uarch on u, the accel items checked and dropped.
bool apply_native_uarch(
        UarchParams &u, std::string_view text, std::string &why);

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_COMMON_NATIVE_HW_HPP
