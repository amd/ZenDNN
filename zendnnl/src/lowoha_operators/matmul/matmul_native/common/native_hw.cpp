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

#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>
#include <string_view>

#include <omp.h>

#include "common/zendnnl_cpuid_compat.hpp"
#include "lowoha_operators/common/omp_thread_control.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/native_uarch_flags.hpp"

// After every library header: <windows.h> defines macros (interface, min,
// max) those headers must not see.
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#endif
#endif

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

namespace {

/// Logical CPUs sharing the level-3 cache: EAX[25:14] + 1 of the level-3
/// sub-leaf of a cache-properties leaf; 0 when no sub-leaf reports one.
int cpuid_l3_threads(unsigned leaf) {
    for (unsigned sub = 0; sub < 16; ++sub) {
        unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
        zendnnl_cpuid_count(leaf, sub, eax, ebx, ecx, edx);
        const unsigned type = eax & 0x1Fu;
        if (type == 0) break;
        if (((eax >> 5) & 0x7u) == 3 && (type == 1 || type == 3))
            return static_cast<int>(((eax >> 14) & 0xFFFu) + 1);
    }
    return 0;
}

struct cpuid_topology_t {
    int smt = 0;
    int l3_threads = 0;
};

/// SMT width and L3 sharing from CPUID: the extended topology leaves when
/// CPUID 0x80000001 ECX[22] (topology extensions) is set, else leaves 0xB
/// and 4.
cpuid_topology_t cpuid_topology() {
    cpuid_topology_t t;
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    zendnnl_cpuid(0u, eax, ebx, ecx, edx);
    const unsigned max_leaf = eax;
    zendnnl_cpuid(0x80000000u, eax, ebx, ecx, edx);
    const unsigned max_ext = eax;
    bool topo_ext = false;
    if (max_ext >= 0x80000001u) {
        zendnnl_cpuid(0x80000001u, eax, ebx, ecx, edx);
        topo_ext = (ecx & (1u << 22)) != 0;
    }
    if (topo_ext && max_ext >= 0x8000001Eu) {
        zendnnl_cpuid(0x8000001Eu, eax, ebx, ecx, edx);
        t.smt = static_cast<int>(((ebx >> 8) & 0xFFu) + 1);
    } else if (max_leaf >= 0xBu) {
        zendnnl_cpuid_count(0xBu, 0u, eax, ebx, ecx, edx);
        if (((ecx >> 8) & 0xFFu) == 1) t.smt = static_cast<int>(ebx & 0xFFFFu);
    }
    if (topo_ext && max_ext >= 0x8000001Du)
        t.l3_threads = cpuid_l3_threads(0x8000001Du);
    else if (max_leaf >= 4)
        t.l3_threads = cpuid_l3_threads(4u);
    return t;
}

/// AVX-512 F (detect_uarch()'s, which includes the OS support check) with
/// BW, VL and DQ (leaf 7 EBX) and FMA (leaf 1 ECX).
bool cpuid_base_isa(const UarchParams &uarch) {
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    zendnnl_cpuid(1, eax, ebx, ecx, edx);
    const bool fma = (ecx >> 12) & 1u;
    zendnnl_cpuid_count(7, 0, eax, ebx, ecx, edx);
    const bool dq = (ebx >> 17) & 1u;
    const bool bw = (ebx >> 30) & 1u;
    const bool vl = (ebx >> 31) & 1u;
    return uarch.avx512f && fma && dq && bw && vl;
}

/// Leaf 0's vendor string and leaf 1's family, model and stepping, with the
/// extended fields folded in as the processor manuals define.  A vendor
/// string with a byte that is not printable ASCII is dropped: logs print
/// it.
void cpuid_identity(native_hw_t &hw) {
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    zendnnl_cpuid(0u, eax, ebx, ecx, edx);
    const unsigned max_leaf = eax;
    const unsigned words[3] = {ebx, edx, ecx};
    std::string vendor;
    for (int i = 0; i < 12; ++i) {
        const unsigned c = (words[i / 4] >> (8 * (i % 4))) & 0xFFu;
        if (c < 0x20u || c > 0x7Eu) {
            vendor.clear();
            break;
        }
        vendor += static_cast<char>(c);
    }
    hw.vendor = vendor;
    if (max_leaf < 1) return;
    const native_cpuid_identity_t id = native_cpuid_identity();
    hw.family = id.family;
    hw.model = id.model;
    hw.stepping = id.stepping;
}

/// CPU numbers past which a CPU list or an affinity is not read.
constexpr int kMaxCpus = 1 << 16;

/// Calls range(first, last) for each range of CPUs of the sysfs CPU list in
/// the file path, such as "0-3,8,10-11"; the count of its CPUs, 0 when
/// unreadable.
template <typename F>
int read_cpu_ranges(const char *path, F &&range) {
    std::FILE *f = std::fopen(path, "r");
    if (f == nullptr) return 0;
    char s[4096];
    const bool read = std::fgets(s, sizeof(s), f) != nullptr
            && (std::strchr(s, '\n') != nullptr || std::feof(f));
    std::fclose(f);
    if (!read) return 0;
    int n = 0;
    for (const char *p = s; *p != '\0' && *p != '\n';) {
        char *end = nullptr;
        const long first = std::strtol(p, &end, 10);
        if (end == p || first < 0 || first >= kMaxCpus) return 0;
        long last = first;
        p = end;
        if (*p == '-') {
            last = std::strtol(p + 1, &end, 10);
            if (end == p + 1 || last < first || last >= kMaxCpus) return 0;
            p = end;
        }
        n += static_cast<int>(last - first + 1);
        range(static_cast<int>(first), static_cast<int>(last));
        if (*p == ',')
            ++p;
        else if (*p != '\0' && *p != '\n')
            return 0;
    }
    return n;
}

/// The CPUs of the sysfs CPU list in the file path, each flagged in in
/// (kMaxCpus flags) unless in is null; their count, 0 when unreadable.
int read_cpu_list(const char *path, char *in) {
    return read_cpu_ranges(path, [in](int first, int last) {
        if (in != nullptr) std::memset(in + first, 1, last - first + 1);
    });
}

/// The logical CPUs sharing the level-3 cache of CPU cpu of the sysfs CPU
/// directory root, flagged in in unless in is null; their count, 0 when
/// unknown.
int l3_cpus(const char *root, int cpu, char *in) {
    char path[1024];
    for (int i = 0; i < 16; ++i) {
        std::snprintf(path, sizeof(path), "%s/cpu%d/cache/index%d/level", root,
                cpu, i);
        std::FILE *f = std::fopen(path, "r");
        if (f == nullptr) break;
        int level = 0;
        const bool read = std::fscanf(f, "%d", &level) == 1;
        std::fclose(f);
        if (!read) break;
        if (level == 3) {
            std::snprintf(path, sizeof(path),
                    "%s/cpu%d/cache/index%d/shared_cpu_list", root, cpu, i);
            return read_cpu_list(path, in);
        }
    }
    return 0;
}

#if defined(_WIN32)

int popcount(unsigned long long m) {
    int n = 0;
    for (; m != 0; m &= m - 1)
        ++n;
    return n;
}

struct os_topology_t {
    int logical = 0;
    int smt = 0;
    int cores = 0;
    int l3_threads = 0;
};

os_topology_t os_topology() {
    os_topology_t t;
    t.logical = static_cast<int>(GetActiveProcessorCount(ALL_PROCESSOR_GROUPS));
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationAll, nullptr, &len);
    if (len == 0) return t;
    std::vector<unsigned char> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationAll,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(
                        buf.data()),
                &len))
        return t;
    for (DWORD off = 0; off < len;) {
        const auto *rec = reinterpret_cast<
                const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(
                buf.data() + off);
        if (rec->Relationship == RelationProcessorCore) {
            if (t.cores++ == 0)
                t.smt = popcount(static_cast<unsigned long long>(
                        rec->Processor.GroupMask[0].Mask));
        } else if (rec->Relationship == RelationCache && rec->Cache.Level == 3
                && t.l3_threads == 0) {
            t.l3_threads = popcount(
                    static_cast<unsigned long long>(rec->Cache.GroupMask.Mask));
        }
        if (rec->Size == 0) break;
        off += rec->Size;
    }
    return t;
}

#else

/// The sysfs directory of the CPUs.
constexpr const char *kSysfsCpus = "/sys/devices/system/cpu";

#if defined(__linux__)

/// The OpenMP places by place number, each its CPUs; empty where the runtime
/// has none.
std::vector<std::vector<int>> process_places() {
    std::vector<std::vector<int>> places;
    const int count = omp_get_num_places();
    for (int p = 0; p < count; ++p) {
        const int n = omp_get_place_num_procs(p);
        std::vector<int> ids(static_cast<size_t>(std::max(0, n)));
        if (n > 0) omp_get_place_proc_ids(p, ids.data());
        places.push_back(std::move(ids));
    }
    return places;
}

/// The place numbers of the calling thread's place partition, in order;
/// empty where the runtime gives none.
std::vector<int> process_partition() {
    std::vector<int> ids(
            static_cast<size_t>(std::max(0, omp_get_partition_num_places())));
    if (!ids.empty()) omp_get_partition_place_nums(ids.data());
    return ids;
}

/// The CPUs the threads of the process may run on, in CPU order: those of
/// places where the runtime has places (it binds each thread, whose own
/// affinity is then its place), else the calling thread's affinity
/// (native_affinity_cpus); empty when unreadable.
std::vector<int> process_cpus(const std::vector<std::vector<int>> &places) {
    if (places.empty()) return native_affinity_cpus();
    std::vector<int> cpus;
    std::vector<char> in(kMaxCpus, 0);
    for (const std::vector<int> &ids : places)
        for (const int c : ids)
            if (c >= 0 && c < kMaxCpus) in[static_cast<size_t>(c)] = 1;
    for (int c = 0; c < kMaxCpus; ++c)
        if (in[static_cast<size_t>(c)] != 0) cpus.push_back(c);
    return cpus;
}

/// omp_proc_bind_primary, which OpenMP 5.1 names for omp_proc_bind_master:
/// a runtime's header may lack either name, and later headers deprecate
/// the old one.
constexpr int kBindPrimary = 2;

/// How the runtime binds the threads of the next team to the places.
native_place_bind_t process_bind() {
    const int bind = static_cast<int>(omp_get_proc_bind());
    if (bind == omp_proc_bind_close || bind == omp_proc_bind_true)
        return native_place_bind_t::in_order;
    return bind == kBindPrimary ? native_place_bind_t::primary
                                : native_place_bind_t::none;
}

#endif

#endif

native_hw_t detect_hw() {
    native_hw_t hw;
    hw.uarch = detect_uarch();
    hw.base_isa = cpuid_base_isa(hw.uarch);
    cpuid_identity(hw);
#if defined(_WIN32)
    const os_topology_t os = os_topology();
    hw.logical_cpus = os.logical;
    hw.smt = os.smt;
    hw.physical_cores = os.cores;
    hw.l3_domain_threads = os.l3_threads;
#else
    const long online = sysconf(_SC_NPROCESSORS_ONLN);
    hw.logical_cpus = online > 0 ? static_cast<int>(online) : 0;
    char siblings[64];
    std::snprintf(siblings, sizeof(siblings),
            "%s/cpu0/topology/thread_siblings_list", kSysfsCpus);
    hw.smt = read_cpu_list(siblings, nullptr);
    hw.l3_domain_threads = l3_cpus(kSysfsCpus, 0, nullptr);
#endif
    if (hw.smt <= 0 || hw.l3_domain_threads <= 0) {
        const cpuid_topology_t c = cpuid_topology();
        if (hw.smt <= 0) hw.smt = c.smt;
        if (hw.l3_domain_threads <= 0) hw.l3_domain_threads = c.l3_threads;
    }
    if (hw.physical_cores <= 0 && hw.smt > 0)
        hw.physical_cores = hw.logical_cpus / hw.smt;
#if defined(__linux__)
    const std::vector<std::vector<int>> places = process_places();
    const native_cpuset_t set
            = native_cpuset_topology(process_cpus(places), kSysfsCpus);
    hw.cpuset_cpus = set.cpus;
    hw.cpuset_cores = set.cores;
    hw.cpuset_l3_threads = set.l3_threads;
    hw.cpuset_smt = set.smt;
    hw.place_cores = native_team_place_cores(
            native_team_places(
                    places, process_partition(), omp_get_place_num()),
            process_bind(), kSysfsCpus);
#endif
    return hw;
}

} // namespace

native_cpuset_t native_cpuset_topology(
        const std::vector<int> &cpus, const std::string &root) {
    native_cpuset_t t;
    t.cpus = static_cast<int>(cpus.size());
    // The CPUs of the cores and of the L3 domains counted so far; a list
    // without its own CPU leaves the counts unknown.
    std::vector<char> in_core(kMaxCpus, 0), in_l3(kMaxCpus, 0);
    bool cores_read = true, l3_read = true;
    char path[1024];
    for (const int c : cpus) {
        if (c < 0 || c >= kMaxCpus) return native_cpuset_t {t.cpus, 0, 0, 0};
        const size_t at = static_cast<size_t>(c);
        if (cores_read && in_core[at] == 0) {
            std::snprintf(path, sizeof(path),
                    "%s/cpu%d/topology/thread_siblings_list", root.c_str(), c);
            const int n = read_cpu_list(path, in_core.data());
            cores_read = n > 0 && in_core[at] != 0;
            ++t.cores;
            t.smt = std::max(t.smt, n);
        }
        if (l3_read && in_l3[at] == 0) {
            const int n = l3_cpus(root.c_str(), c, in_l3.data());
            l3_read = n > 0 && in_l3[at] != 0;
            t.l3_threads = std::max(t.l3_threads, n);
        }
    }
    if (!cores_read) t.cores = t.smt = 0;
    if (!l3_read) t.l3_threads = 0;
    return t;
}

std::vector<int> native_place_cores(
        const std::vector<std::vector<int>> &places, const std::string &root) {
    int top = -1;
    for (const std::vector<int> &place : places)
        for (const int c : place) {
            if (c < 0 || c >= kMaxCpus) return {};
            top = std::max(top, c);
        }
    // core[c]: the CPU whose siblings list holds CPU c, -1 before it is
    // read; held[k]: 1 + the place holding the core of CPU k, 0 none.
    const size_t cpus = static_cast<size_t>(top + 1);
    std::vector<int> cores, core(cpus, -1), held(cpus, 0);
    char path[1024];
    int count = 0, size = 0;
    for (size_t p = 0; p < places.size(); ++p) {
        const int mark = static_cast<int>(p) + 1;
        int own = 0;
        for (const int c : places[p]) {
            const size_t at = static_cast<size_t>(c);
            if (core[at] < 0) {
                std::snprintf(path, sizeof(path),
                        "%s/cpu%d/topology/thread_siblings_list", root.c_str(),
                        c);
                const auto sibling = [&](int first, int last) {
                    for (int s = first; s <= std::min(last, top); ++s)
                        core[static_cast<size_t>(s)] = c;
                };
                if (read_cpu_ranges(path, sibling) <= 0 || core[at] != c)
                    return {};
            }
            int &place = held[static_cast<size_t>(core[at])];
            if (place == mark) continue;
            if (place != 0) return {};
            place = mark;
            ++own;
        }
        if (p > 0 && own != size) return {};
        size = own;
        count += own;
        cores.push_back(count);
    }
    return cores;
}

std::vector<std::vector<int>> native_team_places(
        const std::vector<std::vector<int>> &places,
        const std::vector<int> &partition, int at) {
    std::vector<int> ids;
    for (const int p : partition)
        if (p >= 0 && static_cast<size_t>(p) < places.size()) ids.push_back(p);
    if (ids.empty())
        for (size_t p = 0; p < places.size(); ++p)
            ids.push_back(static_cast<int>(p));
    const size_t start = static_cast<size_t>(
            std::find(ids.begin(), ids.end(), at) - ids.begin());
    std::vector<std::vector<int>> team;
    for (size_t k = 0; k < ids.size(); ++k)
        team.push_back(places[static_cast<size_t>(
                ids[(start < ids.size() ? start + k : k) % ids.size()])]);
    return team;
}

std::vector<int> native_team_place_cores(
        const std::vector<std::vector<int>> &places, native_place_bind_t bind,
        const std::string &root) {
    if (bind == native_place_bind_t::none) return {};
    std::vector<int> cores = native_place_cores(places, root);
    // erase, not resize(1): GCC 15 -O2 flags the resize with -Warray-bounds.
    if (bind == native_place_bind_t::primary && !cores.empty())
        cores.erase(cores.begin() + 1, cores.end());
    return cores;
}

std::vector<int> native_affinity_cpus() {
    std::vector<int> cpus;
#if defined(__linux__)
    for (int n = 1024; n <= kMaxCpus; n *= 2) {
        cpu_set_t *set = CPU_ALLOC(n);
        if (set == nullptr) break;
        const size_t size = CPU_ALLOC_SIZE(n);
        CPU_ZERO_S(size, set);
        const bool read = sched_getaffinity(0, size, set) == 0;
        const bool wider = !read && errno == EINVAL;
        for (int c = 0; read && c < n; ++c)
            if (CPU_ISSET_S(c, size, set)) cpus.push_back(c);
        CPU_FREE(set);
        if (!wider) break;
    }
#endif
    return cpus;
}

int native_hw_domain_cores(const native_hw_t &hw) {
    if (hw.l3_domain_threads <= 0) return hw.uarch.family_l3_cores;
    return std::max(1, hw.l3_domain_threads / (hw.smt > 0 ? hw.smt : 1));
}

namespace {

/// native_hw()'s object.
native_hw_t &hw_object() {
    // Never destroyed: calls may still plan while static objects are
    // destroyed.
    static native_hw_t *const hw = new native_hw_t(detect_hw());
    return *hw;
}

} // namespace

const native_hw_t &native_hw() {
    return hw_object();
}

void native_hide_isa(native_isa_t isa, bool hidden) {
    UarchParams &u = hw_object().uarch;
    static const UarchParams detected = u;
    switch (isa) {
        case native_isa_t::base: return;
        case native_isa_t::avx512_bf16:
            u.avx512bf16 = !hidden && detected.avx512bf16;
            return;
        case native_isa_t::avx512_vnni:
            u.avx512vnni = !hidden && detected.avx512vnni;
            return;
        case native_isa_t::avx512_fp16:
            u.avx512fp16 = !hidden && detected.avx512fp16;
            return;
    }
}

namespace {

/// The physical cores of the process's CPU set: cpuset_cores, else the
/// machine's; 0 when unknown.
int process_cores(const native_hw_t &hw) {
    return std::max(
            0, hw.cpuset_cores > 0 ? hw.cpuset_cores : hw.physical_cores);
}

/// Whether the process's CPU set is read and holds threads CPUs.
bool set_holds(const native_hw_t &hw, int threads) {
    return hw.cpuset_cpus > 0 && threads <= hw.cpuset_cpus;
}

/// The machine's topology on u: physical_cores, and l3_domain_threads / smt
/// (smt 1 when unknown; at least 1), or 0 where the L3 is not described.
void machine_topology(UarchParams &u, const native_hw_t &hw) {
    u.physical_cores = std::max(0, hw.physical_cores);
    u.l3_domain_cores = hw.l3_domain_threads > 0
            ? std::max(1, hw.l3_domain_threads / std::max(1, hw.smt))
            : 0;
}

} // namespace

int native_hw_process_cores(const native_hw_t &hw, int threads) {
    return set_holds(hw, threads) ? process_cores(hw)
                                  : std::max(0, hw.physical_cores);
}

int native_hw_team_cores(const native_hw_t &hw, int threads) {
    if (!set_holds(hw, threads)) return std::max(0, hw.physical_cores);
    if (!hw.place_cores.empty())
        return hw.place_cores[static_cast<size_t>(std::clamp(threads, 1,
                                      static_cast<int>(hw.place_cores.size())))
                - 1];
    return process_cores(hw);
}

const std::vector<int> &native_hw_place_cores(
        const native_hw_t &hw, int threads) {
    static const std::vector<int> none;
    return set_holds(hw, threads) ? hw.place_cores : none;
}

UarchParams native_plan_uarch(const native_hw_t &hw) {
    UarchParams u = hw.uarch;
    if (!u.l3_detected) u.l3_domain_bytes = 0;
    if (hw.cpuset_cpus <= 0) {
        machine_topology(u, hw);
        return u;
    }
    const bool set = hw.cpuset_l3_threads > 0;
    const int threads = set ? hw.cpuset_l3_threads : hw.l3_domain_threads;
    const int smt = set && hw.cpuset_smt > 0 ? hw.cpuset_smt : hw.smt;
    u.physical_cores = process_cores(hw);
    u.l3_domain_cores = threads > 0 ? std::max(1, threads / std::max(1, smt))
                                    : u.physical_cores;
    return u;
}

UarchParams native_team_uarch(
        UarchParams u, const native_hw_t &hw, int threads) {
    if (!set_holds(hw, threads)) {
        machine_topology(u, hw);
        return u;
    }
    u.l3_domain_cores = native_plan_uarch(hw).l3_domain_cores;
    u.physical_cores = native_hw_team_cores(hw, threads);
    return u;
}

bool native_plan_domain_assumed(const native_hw_t &hw) {
    return hw.cpuset_cpus > 0 && hw.cpuset_l3_threads <= 0
            && hw.l3_domain_threads <= 0 && process_cores(hw) > 0;
}

namespace {

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t'))
        s.remove_suffix(1);
    return s;
}

/// One accel item of a machine model, key "accel_<name>" with value v,
/// applied to out; false for a bad one.
bool apply_accel_item(native_accel_terms_t &out, std::string_view name,
        double v, bool whole) {
    constexpr std::string_view rate = "_rate";
    if (name.size() > rate.size()
            && name.substr(name.size() - rate.size()) == rate) {
        const std::string_view op = name.substr(0, name.size() - rate.size());
        for (int i = 0; i < kNativeAccelOps; ++i)
            if (op == kNativeAccelOpNames[i] && v > 0
                    && v <= kNativeUarchMaxIpc) {
                out.rate[i] = v;
                return true;
            }
        return false;
    }
    if (!whole || v < 1 || v > kNativeUarchMaxCycles) return false;
    const int n = static_cast<int>(v);
    int *const terms[] = {
            &out.latency, &out.drain, &out.panel, &out.session, &out.smt_pct};
    static_assert(std::size(terms) == std::size(kNativeUarchAccelKeys),
            "a term per accel key");
    for (size_t i = 0; i < std::size(kNativeUarchAccelKeys); ++i)
        if (name == kNativeUarchAccelKeys[i] && n <= kNativeUarchAccelMax[i]) {
            *terms[i] = n;
            return true;
        }
    return false;
}

/// One item of a ZENDNNL_MATMUL_NATIVE_UARCH value applied to out, or for
/// an accel item to accel; false for a bad item.  A value is a finite
/// decimal number without spaces, as the tuner's --uarch reads it
/// (schema.Uarch.with_overrides).
bool apply_uarch_item(UarchParams &out, native_accel_terms_t &accel,
        std::string_view item, bool &model) {
    const size_t eq = item.find('=');
    const size_t us = item.rfind('_', eq);
    if (eq == std::string_view::npos || us == std::string_view::npos)
        return false;
    const std::string_view key = item.substr(0, eq);
    int path = -1;
    for (int i = 0; i < kNativeDotPaths; ++i)
        if (item.substr(0, us) == kNativeDotPathNames[i]) path = i;
    const std::string_view field = item.substr(us + 1, eq - us - 1);
    const std::string_view value = item.substr(eq + 1);
    char text[32];
    if (value.empty() || value.size() >= sizeof(text)
            || value.find_first_not_of("0123456789.eE+-")
                    != std::string_view::npos)
        return false;
    value.copy(text, value.size());
    text[value.size()] = '\0';
    char *end = nullptr;
    const double v = std::strtod(text, &end);
    if (end != text + value.size() || !std::isfinite(v)) return false;
    const bool whole = v == std::floor(v);
    constexpr std::string_view accel_prefix = "accel_";
    if (key.substr(0, accel_prefix.size()) == accel_prefix)
        return apply_accel_item(
                accel, key.substr(accel_prefix.size()), v, whole);
    // A flag's item: no rate of the cost model, so the model's rates keep
    // their source.
    if (const native_uarch_flag_desc_t *f = native_uarch_flag_named(key)) {
        if (v != 0 && v != 1) return false;
        out.flags = v == 1 ? out.flags | native_flag_bit(f->id)
                           : out.flags & ~native_flag_bit(f->id);
        return true;
    }
    if ((key == kNativeUarchMemoryKeys[0] || key == kNativeUarchMemoryKeys[1])
            && whole && v >= 1 && v <= kNativeUarchMaxCycles)
        (key == kNativeUarchMemoryKeys[0] ? out.mem_cycles : out.stream_cycles)
                = static_cast<int>(v);
    else if (path >= 0 && field == "ipc" && v > 0 && v <= kNativeUarchMaxIpc)
        out.dot[path].ipc = v;
    else if (path >= 0 && field == "lat" && whole && v >= 1
            && v <= kNativeUarchMaxLatency)
        out.dot[path].latency = static_cast<int>(v);
    else if (path >= 0 && field == "chains" && whole && v >= 1
            && v <= kNativeUarchMaxChains)
        out.dot[path].chains = static_cast<int>(v);
    else
        return false;
    out.dot_source = native_dot_source_t::set;
    model = true;
    return true;
}

/// Why the process's ZENDNNL_MATMUL_NATIVE_UARCH was ignored.
std::string &uarch_refusal() {
    static std::string why;
    return why;
}

/// The process's ZENDNNL_MATMUL_NATIVE_UARCH value, once applied.
std::string &uarch_text() {
    static std::string text;
    return text;
}

} // namespace

bool apply_native_uarch(UarchParams &u, native_accel_terms_t &accel,
        std::string_view text, std::string &why) {
    UarchParams out = u;
    native_accel_terms_t accel_out = accel;
    bool model = false;
    for (size_t at = 0; at <= text.size();) {
        size_t end = text.find(',', at);
        if (end == std::string_view::npos) end = text.size();
        const std::string_view item = trim(text.substr(at, end - at));
        at = end + 1;
        if (!apply_uarch_item(out, accel_out, item, model)) {
            std::string flags;
            for (const native_uarch_flag_desc_t &f : kNativeUarchFlags)
                flags.append(f.name).append("=0|1, ");
            char text[480];
            std::snprintf(text, sizeof(text),
                    "bad item '%.*s' (<path>_ipc=(0..64], <path>_lat=1..64, "
                    "<path>_chains=1..64, mem_cycles=1..2^20, "
                    "stream_cycles=1..2^20, %saccel_<op>_rate=(0..64], "
                    "accel_lat=1..64, accel_drain, accel_panel or "
                    "accel_session=1..2^20, or accel_smt_pct=1..100)",
                    static_cast<int>(std::min<size_t>(item.size(), 64)),
                    item.data(), flags.c_str());
            why = text;
            return false;
        }
    }
    if (model)
        out.fma_ports = std::max(1,
                static_cast<int>(std::lround(
                        out.dot[static_cast<int>(native_dot_path_t::bf16)]
                                .ipc)));
    u = out;
    accel = accel_out;
    return true;
}

bool apply_native_uarch(
        UarchParams &u, std::string_view text, std::string &why) {
    native_accel_terms_t dropped;
    return apply_native_uarch(u, dropped, text, why);
}

namespace {

/// The model native_plan_uarch() and native_plan_accel() give.
struct plan_model_t {
    UarchParams uarch;
    native_accel_terms_t accel;
};

const plan_model_t &plan_model() {
    static const plan_model_t m = [] {
        const native_hw_t &hw = native_hw();
        plan_model_t p {native_team_uarch(native_plan_uarch(hw), hw,
                                thread_guard::max_threads()),
                {}};
        const char *text = std::getenv("ZENDNNL_MATMUL_NATIVE_UARCH");
        if (text != nullptr && *text != '\0'
                && apply_native_uarch(p.uarch, p.accel, text, uarch_refusal()))
            uarch_text() = text;
        return p;
    }();
    return m;
}

} // namespace

const UarchParams &native_plan_uarch() {
    return plan_model().uarch;
}

const native_accel_terms_t &native_plan_accel() {
    return plan_model().accel;
}

const std::string &native_uarch_refusal() {
    native_plan_uarch();
    return uarch_refusal();
}

const std::string &native_uarch_text() {
    native_plan_uarch();
    return uarch_text();
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
