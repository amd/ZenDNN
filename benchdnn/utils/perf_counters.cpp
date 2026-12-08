/*******************************************************************************
 * Copyright (c) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "perf_counters.hpp"
#include "benchdnn_utils.hpp"

#ifdef __linux__
#include <cerrno>
#include <cstring>
#include <unistd.h>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#endif

#ifdef __x86_64__
#include <cpuid.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <initializer_list>

namespace zendnnl {
namespace benchdnn {

// ════════════════════════════════════════════════════════════════════════════
// Architecture detection and constants
// ════════════════════════════════════════════════════════════════════════════

static const ArchConstants ARCH_ZEN4 = {
        ZenArch::ZEN4, "Zen4", 0x19,
        32 * 1024, // L1d = 32 KB
        1024 * 1024, // L2  = 1 MB
        32 * 1024 * 1024, // L3  = 32 MB per CCD
        32, // L2 fill BW = 32 B/cycle
        3.7, // nominal boost (varies by SKU)
        6, // 6-wide dispatch
};

static const ArchConstants ARCH_ZEN5 = {
        ZenArch::ZEN5, "Zen5", 0x1A,
        48 * 1024, // L1d = 48 KB
        1024 * 1024, // L2  = 1 MB
        32 * 1024 * 1024, // L3  = 32 MB per CCD
        64, // L2 fill BW = 64 B/cycle (2x Zen4)
        4.121, // EPYC 9B45 boost
        8, // 8-wide dispatch
};

static const ArchConstants ARCH_UNKNOWN = {
        ZenArch::UNKNOWN,
        "Unknown",
        0,
        32 * 1024,
        1024 * 1024,
        32 * 1024 * 1024,
        32,
        3.5,
        6,
};

ZenArch detect_zen_arch() {
#ifdef __x86_64__
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx)) return ZenArch::UNKNOWN;

    // Check for "AuthenticAMD"
    if (ebx != 0x68747541 || edx != 0x69746e65 || ecx != 0x444d4163)
        return ZenArch::UNKNOWN;

    __get_cpuid(1, &eax, &ebx, &ecx, &edx);
    unsigned int base_family = (eax >> 8) & 0xF;
    unsigned int ext_family = (eax >> 20) & 0xFF;
    unsigned int family = base_family + ((base_family >= 0xF) ? ext_family : 0);

    if (family == 0x19) return ZenArch::ZEN4;
    if (family == 0x1A) return ZenArch::ZEN5;
#endif
    return ZenArch::UNKNOWN;
}

const ArchConstants &get_arch_constants(ZenArch arch) {
    if (arch == ZenArch::UNKNOWN) arch = detect_zen_arch();
    switch (arch) {
        case ZenArch::ZEN4: return ARCH_ZEN4;
        case ZenArch::ZEN5: return ARCH_ZEN5;
        default: return ARCH_UNKNOWN;
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Profile name parsing
// ════════════════════════════════════════════════════════════════════════════

PerfProfile parse_perf_profile(const char *str) {
    if (!str || !*str || std::strcmp(str, "cache") == 0)
        return PerfProfile::CACHE;
    if (std::strcmp(str, "tlb") == 0) return PerfProfile::TLB;
    if (std::strcmp(str, "stalls") == 0) return PerfProfile::STALLS;
    if (std::strcmp(str, "mem") == 0) return PerfProfile::MEM;
    if (std::strcmp(str, "core") == 0) return PerfProfile::CORE;
    static bool warned = false;
    if (!warned) {
        fprintf(stderr, "[PERF] Unknown profile '%s', using 'cache'\n", str);
        warned = true;
    }
    return PerfProfile::CACHE;
}

const char *perf_profile_name(PerfProfile p) {
    switch (p) {
        case PerfProfile::CACHE: return "cache";
        case PerfProfile::TLB: return "tlb";
        case PerfProfile::STALLS: return "stalls";
        case PerfProfile::MEM: return "mem";
        case PerfProfile::CORE: return "core";
    }
    return "cache";
}

// ════════════════════════════════════════════════════════════════════════════
// PMU event definitions — uniform across Zen4 (Family 19h) and Zen5 (1Ah)
//
// Verified via LIKWID perfmon_zen4_events.txt and AMD PPR for Family 1Ah.
// All core PMC event codes (PMCx0xx) are identical between Zen4 and Zen5.
// ════════════════════════════════════════════════════════════════════════════

#ifdef __linux__

struct EventDef {
    const char *name; // internal name for find_val()
    const char *
            perf_name; // name matching `perf stat` output for analyze_benchmark.py
    uint32_t type;
    uint64_t config;
};

// ── CACHE profile (6 events) ────────────────────────────────────────────────
// PMCx064 L2CacheReqStat — demand requests from L1 to L2 (excludes PF); its
// hits plus misses are the L1 data misses, which keeps the profile within
// the six counters so no event is time-shared and scaled.
// PMCx070-072 — L2 prefetcher outcome counters
static const EventDef EVENTS_CACHE[] = {
        {"L1_loads", "L1-dcache-loads", PERF_TYPE_HW_CACHE,
                (PERF_COUNT_HW_CACHE_L1D) | (PERF_COUNT_HW_CACHE_OP_READ << 8)
                        | (PERF_COUNT_HW_CACHE_RESULT_ACCESS << 16)},
        {"L2_DC_hit", "rF064", PERF_TYPE_RAW, 0xF064}, // PMCx064 umask=0xF0
        {"L2_DC_miss", "r0864", PERF_TYPE_RAW, 0x0864}, // PMCx064 umask=0x08
        {"L2PF_hit_L2", "rFF70", PERF_TYPE_RAW, 0xFF70}, // PMCx070
        {"L2PF_miss_L2_L3", "rFF71", PERF_TYPE_RAW, 0xFF71}, // PMCx071
        {"L2PF_miss_all", "rFF72", PERF_TYPE_RAW, 0xFF72}, // PMCx072
};
static constexpr int NUM_EVENTS_CACHE
        = sizeof(EVENTS_CACHE) / sizeof(EVENTS_CACHE[0]);

// ── TLB profile (6 events) ─────────────────────────────────────────────────
// PMCx045 L1DtlbMiss — L1 DTLB miss outcomes
// PMCx0C0 retired instructions, PMCx076 unhalted cycles → IPC
static const EventDef EVENTS_TLB[] = {
        {"L1_loads", "L1-dcache-loads", PERF_TYPE_HW_CACHE,
                (PERF_COUNT_HW_CACHE_L1D) | (PERF_COUNT_HW_CACHE_OP_READ << 8)
                        | (PERF_COUNT_HW_CACHE_RESULT_ACCESS << 16)},
        {"L1_misses", "L1-dcache-load-misses", PERF_TYPE_HW_CACHE,
                (PERF_COUNT_HW_CACHE_L1D) | (PERF_COUNT_HW_CACHE_OP_READ << 8)
                        | (PERF_COUNT_HW_CACHE_RESULT_MISS << 16)},
        {"DTLB_L2_hit", "r0F45", PERF_TYPE_RAW,
                0x0F45}, // PMCx045 umask=0x0F (any L2 DTLB hit)
        {"DTLB_L2_miss", "rF045", PERF_TYPE_RAW,
                0xF045}, // PMCx045 umask=0xF0 (any L2 DTLB miss → page walk)
        {"ret_insn", "r00C0", PERF_TYPE_RAW,
                0x00C0}, // PMCx0C0 retired instructions
        {"cycles", "r0076", PERF_TYPE_RAW, 0x0076}, // PMCx076 unhalted cycles
};
static constexpr int NUM_EVENTS_TLB
        = sizeof(EVENTS_TLB) / sizeof(EVENTS_TLB[0]);

// ── STALLS profile (6 events) ──────────────────────────────────────────────
// PMCx0AE dispatch resource stalls, PMCx0AF retire stalls
static const EventDef EVENTS_STALLS[] = {
        {"ret_insn", "r00C0", PERF_TYPE_RAW,
                0x00C0}, // PMCx0C0 retired instructions
        {"cycles", "r0076", PERF_TYPE_RAW, 0x0076}, // PMCx076 unhalted cycles
        {"fp_reg_stall", "r20AE", PERF_TYPE_RAW,
                0x20AE}, // PMCx0AE umask=0x20 FP regfile full
        {"fp_sched_stall", "r40AE", PERF_TYPE_RAW,
                0x40AE}, // PMCx0AE umask=0x40 FP scheduler full
        {"lq_stall", "r02AE", PERF_TYPE_RAW,
                0x02AE}, // PMCx0AE umask=0x02 load queue full
        {"retire_stall", "r20AF", PERF_TYPE_RAW,
                0x20AF}, // PMCx0AF umask=0x20 retire token stall
};
static constexpr int NUM_EVENTS_STALLS
        = sizeof(EVENTS_STALLS) / sizeof(EVENTS_STALLS[0]);

// ── MEM profile (6 events) ─────────────────────────────────────────────────
// PMCx165 L2FillRspSrc — lines filled into L2 (demand and prefetch) by the
// source that supplied them: the core's own L3 (local CCX), another CCD's
// cache on this socket (near cache), a cache on the other socket (far
// cache), or DRAM. The event number is above 0xFF, so its high nibble goes
// in config bits 35:32. PMCx044 LsAnyFillsFromSys umask 0x01 counts L1 fills
// the core's L2 served.
static constexpr uint64_t L2_FILL_RSP_SRC(uint64_t umask) {
    return 0x65 | (umask << 8) | (uint64_t(0x1) << 32);
}
static const EventDef EVENTS_MEM[] = {
        {"L1_fill_L2", "r0144", PERF_TYPE_RAW, 0x0144},
        {"L2_fill_L3", "r100000265", PERF_TYPE_RAW, L2_FILL_RSP_SRC(0x02)},
        {"L2_fill_near_cache", "r100000465", PERF_TYPE_RAW,
                L2_FILL_RSP_SRC(0x04)},
        {"L2_fill_far_cache", "r100001065", PERF_TYPE_RAW,
                L2_FILL_RSP_SRC(0x10)},
        {"L2_fill_dram_near", "r100000865", PERF_TYPE_RAW,
                L2_FILL_RSP_SRC(0x08)},
        {"L2_fill_dram_far", "r100004065", PERF_TYPE_RAW,
                L2_FILL_RSP_SRC(0x40)},
};
static constexpr int NUM_EVENTS_MEM
        = sizeof(EVENTS_MEM) / sizeof(EVENTS_MEM[0]);

// ── CORE profile (2 events) ────────────────────────────────────────────────
// PMCx076 unhalted cycles per CPU give the clock and the spread of work
// across the team; PMCx0C0 retired instructions give IPC.
static const EventDef EVENTS_CORE[] = {
        {"cycles", "r0076", PERF_TYPE_RAW, 0x0076},
        {"ret_insn", "r00C0", PERF_TYPE_RAW, 0x00C0},
};
static constexpr int NUM_EVENTS_CORE
        = sizeof(EVENTS_CORE) / sizeof(EVENTS_CORE[0]);

static const EventDef *get_events(PerfProfile p, int &count) {
    switch (p) {
        case PerfProfile::CORE: count = NUM_EVENTS_CORE; return EVENTS_CORE;
        case PerfProfile::CACHE: count = NUM_EVENTS_CACHE; return EVENTS_CACHE;
        case PerfProfile::TLB: count = NUM_EVENTS_TLB; return EVENTS_TLB;
        case PerfProfile::STALLS:
            count = NUM_EVENTS_STALLS;
            return EVENTS_STALLS;
        case PerfProfile::MEM: count = NUM_EVENTS_MEM; return EVENTS_MEM;
    }
    count = NUM_EVENTS_CACHE;
    return EVENTS_CACHE;
}

static long perf_event_open_syscall(struct perf_event_attr *attr, pid_t pid,
        int cpu, int group_fd, unsigned long flags) {
    return syscall(__NR_perf_event_open, attr, pid, cpu, group_fd, flags);
}
#endif // __linux__

// ════════════════════════════════════════════════════════════════════════════
// PerfCounterGroup implementation
// ════════════════════════════════════════════════════════════════════════════

PerfCounterGroup::PerfCounterGroup(PerfProfile profile)
    : profile_(profile)
    , arch_(ZenArch::UNKNOWN)
    , available_(false)
    , opened_(false) {
#ifdef __linux__
    arch_ = detect_zen_arch();
    available_ = true;
#endif
}

PerfCounterGroup::~PerfCounterGroup() {
    close();
}

bool PerfCounterGroup::open() {
#ifdef __linux__
    if (opened_) return true;

    int num_events = 0;
    const EventDef *events = get_events(profile_, num_events);

    const auto &ac = get_arch_constants(arch_);
    static bool printed_banner = false;
    if (!printed_banner) {
        fprintf(stderr,
                "[PERF] Detected %s (Family 0x%02X), profile=%s, "
                "L2 fill BW=%d B/cycle\n",
                ac.name, ac.family, perf_profile_name(profile_),
                ac.l2_bw_bytes_per_cycle);
        printed_banner = true;
    }

    counters_.clear();
    counters_.reserve(num_events);
    for (int i = 0; i < num_events; ++i) {
        counters_.push_back({events[i].name, events[i].type, events[i].config});
    }

    const auto attr_of = [&](int i) {
        struct perf_event_attr attr;
        std::memset(&attr, 0, sizeof(attr));
        attr.size = sizeof(attr);
        attr.type = events[i].type;
        attr.config = events[i].config;
        attr.disabled = 1;
        attr.exclude_kernel = 1;
        attr.exclude_hv = 1;
        // More events than counters are time-shared; the enabled and
        // running times let read() scale each count to the full window.
        attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED
                | PERF_FORMAT_TOTAL_TIME_RUNNING;
        return attr;
    };
    const auto raise_fd_limit = [](size_t fds) {
        // A large team needs more fds than the usual soft limit of 1024.
        struct rlimit files;
        const rlim_t needed = static_cast<rlim_t>(fds) + 256;
        if (getrlimit(RLIMIT_NOFILE, &files) == 0 && files.rlim_cur < needed) {
            files.rlim_cur = std::min(needed, files.rlim_max);
            setrlimit(RLIMIT_NOFILE, &files);
        }
    };
    int failed_event = -1, failed_errno = 0;

    // Count on every CPU the team may run on: the counts cover whatever
    // thread runs there, including threads the OpenMP runtime creates after
    // this (it replaces workers after a narrower or nested region), as long
    // as nothing else runs on those CPUs.
    const std::vector<int> cpus = team_cpu_list();
    if (!cpus.empty()) {
        raise_fd_limit(cpus.size() * num_events);
        fds_.assign(cpus.size(), std::vector<int>(num_events, -1));
        for (size_t c = 0; c < cpus.size() && failed_event < 0; ++c) {
            for (int i = 0; i < num_events; ++i) {
                struct perf_event_attr attr = attr_of(i);
                const int fd = static_cast<int>(
                        perf_event_open_syscall(&attr, -1, cpus[c], -1, 0));
                if (fd < 0) {
                    failed_event = i;
                    failed_errno = errno;
                    break;
                }
                fds_[c][i] = fd;
            }
        }
        if (failed_event < 0) {
            results_.resize(num_events);
            opened_ = true;
            return true;
        }
        close_fds();
        failed_event = -1;
    }

    // Without the right to count CPUs (perf_event_paranoid > 0 and no
    // CAP_PERFMON), each team thread opens its own events (pid 0 is the
    // calling thread). Threads the runtime creates later are not counted.
    int team = 1;
#ifdef _OPENMP
    team = omp_get_max_threads();
#endif
    raise_fd_limit(static_cast<size_t>(team) * num_events);
    fds_.assign(team, std::vector<int>(num_events, -1));
#pragma omp parallel num_threads(team)
    {
        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif
        for (int i = 0; i < num_events; ++i) {
            struct perf_event_attr attr = attr_of(i);
            const int fd = static_cast<int>(
                    perf_event_open_syscall(&attr, 0, -1, -1, 0));
            if (fd < 0) {
#pragma omp critical(perf_open_failure)
                {
                    if (failed_event < 0) {
                        failed_event = i;
                        failed_errno = errno;
                    }
                }
                break;
            }
            fds_[thread][i] = fd;
        }
    }
    // A team smaller than asked for leaves rows unopened.
    bool short_team = false;
    for (const auto &row : fds_)
        if (row[0] < 0) short_team = true;
    if (failed_event >= 0 || short_team) {
        if (failed_event < 0) {
            fprintf(stderr,
                    "[PERF] Warning: the OpenMP team ran fewer threads than "
                    "%d; counters disabled.\n",
                    team);
        } else if (failed_errno == EMFILE || failed_errno == ENFILE) {
            fprintf(stderr,
                    "[PERF] Warning: failed to open counter '%s': too many "
                    "open files (raise ulimit -n).\n",
                    events[failed_event].name);
        } else {
            fprintf(stderr,
                    "[PERF] Warning: failed to open counter '%s' "
                    "(errno=%d: %s). Run with sudo or set "
                    "perf_event_paranoid<=1.\n",
                    events[failed_event].name, failed_errno,
                    strerror(failed_errno));
        }
        close();
        available_ = false;
        return false;
    }
    static bool noted = false;
    if (!noted) {
        noted = true;
        fprintf(stderr,
                "[PERF] Note: counting per thread (no right to count per CPU: "
                "run with sudo or perf_event_paranoid<=0 for that); threads "
                "the "
                "OpenMP runtime creates after a narrower or nested region are "
                "not "
                "counted.\n");
    }

    results_.resize(num_events);
    opened_ = true;
    return true;
#else
    return false;
#endif
}

void PerfCounterGroup::close_fds() {
#ifdef __linux__
    for (auto &row : fds_)
        for (int fd : row)
            if (fd >= 0) ::close(fd);
    fds_.clear();
    time_base_.clear();
#endif
}

void PerfCounterGroup::close() {
#ifdef __linux__
    close_fds();
    counters_.clear();
    opened_ = false;
#endif
}

void PerfCounterGroup::reset() {
#ifdef __linux__
    time_base_.assign(fds_.size(), {});
    for (size_t t = 0; t < fds_.size(); ++t) {
        time_base_[t].assign(fds_[t].size(), {0, 0});
        for (size_t i = 0; i < fds_[t].size(); ++i) {
            const int fd = fds_[t][i];
            if (fd < 0) continue;
            ioctl(fd, PERF_EVENT_IOC_RESET, 0);
            uint64_t value[3] = {0, 0, 0}; // count, time enabled, running
            if (::read(fd, value, sizeof(value))
                    == static_cast<ssize_t>(sizeof(value))) {
                time_base_[t][i] = {value[1], value[2]};
            }
        }
    }
#endif
}

void PerfCounterGroup::enable() {
#ifdef __linux__
    for (auto &row : fds_)
        for (int fd : row)
            ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);
#endif
}

void PerfCounterGroup::disable() {
#ifdef __linux__
    for (auto &row : fds_)
        for (int fd : row)
            ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
#endif
}

bool PerfCounterGroup::read() {
#ifdef __linux__
    if (!opened_) return false;
    unit_cycles_.clear();
    unit_enabled_sec_.clear();
    for (size_t i = 0; i < counters_.size(); ++i) {
        // Sum over the CPUs (or threads), each count scaled up for the share
        // of the window its event was not on a counter. An event enabled but
        // never on a counter has no count at all.
        const bool is_cycles = counters_[i].name == "cycles";
        if (is_cycles) {
            unit_cycles_.assign(fds_.size(), -1);
            unit_enabled_sec_.assign(fds_.size(), 0.0);
        }
        double total = 0.0;
        bool valid = true;
        for (size_t t = 0; t < fds_.size(); ++t) {
            uint64_t value[3] = {0, 0, 0}; // count, time enabled, running
            if (::read(fds_[t][i], value, sizeof(value))
                    != static_cast<ssize_t>(sizeof(value))) {
                valid = false;
                break;
            }
            // Times since the last reset(), as the count is.
            if (t < time_base_.size() && i < time_base_[t].size()) {
                value[1] -= std::min(value[1], time_base_[t][i][0]);
                value[2] -= std::min(value[2], time_base_[t][i][1]);
            }
            if (value[2] > 0) {
                const double scaled = static_cast<double>(value[0])
                        * (static_cast<double>(value[1]) / value[2]);
                total += scaled;
                if (is_cycles) {
                    unit_cycles_[t] = static_cast<int64_t>(scaled + 0.5);
                    unit_enabled_sec_[t] = value[1] / 1e9;
                }
            } else if (value[1] > 0) {
                valid = false;
                break;
            } else if (is_cycles) {
                unit_cycles_[t] = 0;
            }
        }
        results_[i] = {counters_[i].name, counters_[i].config,
                valid ? static_cast<int64_t>(total + 0.5) : -1};
        if (is_cycles && !valid) {
            unit_cycles_.clear();
            unit_enabled_sec_.clear();
        }
    }
    return true;
#else
    return false;
#endif
}

// ════════════════════════════════════════════════════════════════════════════
// Derived metrics — uniform output regardless of Zen4 or Zen5
// ════════════════════════════════════════════════════════════════════════════

// -1 when the event is not in the profile or was never on a counter.
static int64_t find_val(
        const std::vector<PerfCounterResult> &r, const char *name) {
    for (auto &e : r)
        if (e.name == name) return e.value;
    return -1;
}

static bool counted(std::initializer_list<int64_t> values) {
    for (int64_t v : values)
        if (v < 0) return false;
    return true;
}

// The highest clock the cores may reach, or the arch constant without cpufreq.
static double max_freq_ghz(const ArchConstants &ac) {
    std::ifstream f("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq");
    double khz = 0.0;
    if (f >> khz && khz > 0.0) return khz / 1e6;
    return ac.cpu_freq_ghz;
}

// Two 512-bit multiply-add pipes per core, two operations per multiply-add;
// Zen 4 issues a 512-bit operation over two cycles.
static double peak_ops_per_cycle(const ArchConstants &ac, int op_bits) {
    if (op_bits <= 0) return 0.0;
    const double ops = (512.0 / op_bits) * 2 * 2;
    return ac.arch == ZenArch::ZEN4 ? ops / 2 : ops;
}

PerfCounterDerived PerfCounterGroup::derive(
        double elapsed_sec, int num_threads, double flops, int op_bits) const {
    PerfCounterDerived d = {};
    d.profile = profile_;
    if (results_.empty()) return d;

    const auto &ac = get_arch_constants(arch_);
    const double l2_peak_gbs = ac.l2_bw_bytes_per_cycle * max_freq_ghz(ac);
    const int nt = std::max(num_threads, 1);

    // Lines the L1 missed, per thread, over the counted time.
    const auto l2_bandwidth = [&](int64_t l1_miss) {
        if (elapsed_sec <= 0) return;
        d.l2_bw_meas_gbs = (static_cast<double>(l1_miss) / nt * 64.0)
                / elapsed_sec / 1e9;
        d.l2_bw_meas_pct = d.l2_bw_meas_gbs / l2_peak_gbs * 100.0;
    };
    // HW_CACHE L1 loads can undercount on AMD Zen (streaming stores are not
    // tracked), so the larger of the two is the denominator.
    const auto l1_miss_rate = [&](int64_t l1_ld, int64_t l1_miss) {
        const int64_t denom = std::max(l1_ld, l1_miss);
        d.l1_miss_pct
                = denom > 0 ? std::min(100.0, 100.0 * l1_miss / denom) : 0.0;
    };

    switch (profile_) {
        case PerfProfile::CACHE: {
            const int64_t l1_ld = find_val(results_, "L1_loads");
            const int64_t l2_hit = find_val(results_, "L2_DC_hit");
            const int64_t l2_miss = find_val(results_, "L2_DC_miss");
            const int64_t pf_l2 = find_val(results_, "L2PF_hit_L2");
            const int64_t pf_l3 = find_val(results_, "L2PF_miss_L2_L3");
            const int64_t pf_dram = find_val(results_, "L2PF_miss_all");

            if (counted({l2_hit, l2_miss})) {
                const int64_t l1_miss = l2_hit + l2_miss;
                if (counted({l1_ld})) l1_miss_rate(l1_ld, l1_miss);
                l2_bandwidth(l1_miss);
            }
            if (counted({l2_hit, l2_miss, pf_l2, pf_l3, pf_dram})) {
                const int64_t l2_all_miss = l2_miss + pf_l3 + pf_dram;
                const int64_t l2_total = l2_hit + pf_l2 + l2_all_miss;
                d.l2_miss_pct
                        = l2_total > 0 ? 100.0 * l2_all_miss / l2_total : 0.0;
            }
            if (counted({pf_l2, pf_l3, pf_dram})) {
                const int64_t pf_total = pf_l2 + pf_l3 + pf_dram;
                d.pf_l2_pct = pf_total > 0 ? 100.0 * pf_l2 / pf_total : 0.0;
                d.pf_l3_pct = pf_total > 0 ? 100.0 * pf_l3 / pf_total : 0.0;
                d.pf_dram_pct = pf_total > 0 ? 100.0 * pf_dram / pf_total : 0.0;
                const int64_t pf_l2_miss = pf_l3 + pf_dram;
                d.pf_l3_miss_pct
                        = pf_l2_miss > 0 ? 100.0 * pf_dram / pf_l2_miss : 0.0;
            }
            break;
        }
        case PerfProfile::TLB: {
            const int64_t l1_ld = find_val(results_, "L1_loads");
            const int64_t l1_miss = find_val(results_, "L1_misses");
            const int64_t dtlb_hit = find_val(results_, "DTLB_L2_hit");
            const int64_t dtlb_miss = find_val(results_, "DTLB_L2_miss");
            const int64_t ret_insn = find_val(results_, "ret_insn");
            const int64_t cycles = find_val(results_, "cycles");

            if (counted({l1_ld, l1_miss})) l1_miss_rate(l1_ld, l1_miss);
            if (counted({l1_miss})) l2_bandwidth(l1_miss);
            if (counted({l1_ld, dtlb_hit, dtlb_miss}) && l1_ld > 0) {
                d.dtlb_l2_hit_pct = 100.0 * dtlb_hit / l1_ld;
                d.dtlb_l2_miss_pct = 100.0 * dtlb_miss / l1_ld;
            }
            if (counted({ret_insn, cycles}) && cycles > 0)
                d.ipc = static_cast<double>(ret_insn) / cycles;
            break;
        }
        case PerfProfile::STALLS: {
            const int64_t ret_insn = find_val(results_, "ret_insn");
            const int64_t cycles = find_val(results_, "cycles");
            if (!counted({cycles}) || cycles <= 0) break;
            const auto share = [&](const char *name) {
                const int64_t v = find_val(results_, name);
                return v >= 0 ? 100.0 * v / cycles : kNotCounted;
            };
            if (counted({ret_insn}))
                d.ipc = static_cast<double>(ret_insn) / cycles;
            d.fp_reg_stall_pct = share("fp_reg_stall");
            d.fp_sched_stall_pct = share("fp_sched_stall");
            d.lq_stall_pct = share("lq_stall");
            d.retire_stall_pct = share("retire_stall");
            break;
        }
        case PerfProfile::MEM: {
            const double line_gb = 64.0 / 1e9;
            const auto gb = [&](const char *name) {
                const int64_t v = find_val(results_, name);
                return v >= 0 ? v * line_gb : kNotCounted;
            };
            d.l1_from_l2_gb = gb("L1_fill_L2");
            d.l2_from_l3_gb = gb("L2_fill_L3");
            d.l2_from_ccd_gb = gb("L2_fill_near_cache");
            d.l2_from_socket_gb = gb("L2_fill_far_cache");
            d.l2_from_dram_gb
                    = gb("L2_fill_dram_near") + gb("L2_fill_dram_far");
            if (elapsed_sec > 0) d.dram_gbs = d.l2_from_dram_gb / elapsed_sec;
            break;
        }
        case PerfProfile::CORE: {
            const int64_t cycles = find_val(results_, "cycles");
            const int64_t ret_insn = find_val(results_, "ret_insn");
            if (counted({cycles, ret_insn}) && cycles > 0)
                d.ipc = static_cast<double>(ret_insn) / cycles;
            if (!counted({cycles}) || unit_cycles_.empty() || elapsed_sec <= 0)
                break;
            const auto top = std::max_element(
                    unit_cycles_.begin(), unit_cycles_.end());
            const int64_t busiest = *top;
            if (busiest <= 0) break;
            // The counting window also spans the loop and the counter
            // toggles between the timed calls: the clock is the cycles over
            // that window, and the calls' share of it is elapsed / window.
            const size_t u = top - unit_cycles_.begin();
            const double window
                    = u < unit_enabled_sec_.size() && unit_enabled_sec_[u] > 0
                    ? unit_enabled_sec_[u]
                    : elapsed_sec;
            d.ghz = busiest / window / 1e9;
            const double call_cycles
                    = busiest * std::min(1.0, elapsed_sec / window);
            // The mean is over the team, not the CPUs counted: CPUs of the
            // affinity mask no thread ran on count no cycles.
            const double mean = static_cast<double>(cycles) / nt;
            d.imbalance_pct
                    = std::clamp(100.0 * (1.0 - mean / busiest), 0.0, 100.0);
            const double peak = peak_ops_per_cycle(ac, op_bits);
            if (flops > 0 && peak > 0) {
                d.flops_per_cycle = flops / nt / call_cycles;
                d.flops_peak_pct = 100.0 * d.flops_per_cycle / peak;
            }
            break;
        }
    }
    return d;
}

// ════════════════════════════════════════════════════════════════════════════
// Printing — uniform format across architectures
// ════════════════════════════════════════════════════════════════════════════

namespace {

struct Metric {
    const char *header; // console column
    const char *csv; // CSV column
    double PerfCounterDerived::*field;
    const char *fmt; // console value format
    int width; // console width of n/a
};

const std::vector<Metric> &metrics_of(PerfProfile p) {
    using D = PerfCounterDerived;
    static const std::vector<Metric> cache = {
            {"L1miss%", "l1_miss_pct", &D::l1_miss_pct, "%5.1f%%", 6},
            {"L2miss%", "l2_miss_pct", &D::l2_miss_pct, "%5.1f%%", 6},
            {"PF_L3miss%", "pf_l3_miss_pct", &D::pf_l3_miss_pct, "%5.1f%%", 6},
            {"PF_L2%", "pf_l2_pct", &D::pf_l2_pct, "%5.1f%%", 6},
            {"PF_L3%", "pf_l3_pct", &D::pf_l3_pct, "%5.1f%%", 6},
            {"PF_DR%", "pf_dram_pct", &D::pf_dram_pct, "%5.1f%%", 6},
            {"L2BW%m", "l2_bw_meas_pct", &D::l2_bw_meas_pct, "%5.1f%%", 6},
    };
    static const std::vector<Metric> tlb = {
            {"L1miss%", "l1_miss_pct", &D::l1_miss_pct, "%5.1f%%", 6},
            {"DTLB_hit%", "dtlb_l2_hit_pct", &D::dtlb_l2_hit_pct, "%5.2f%%", 6},
            {"DTLB_walk%", "dtlb_l2_miss_pct", &D::dtlb_l2_miss_pct, "%5.3f%%",
                    6},
            {"IPC", "ipc", &D::ipc, "%5.2f", 5},
            {"L2BW%m", "l2_bw_meas_pct", &D::l2_bw_meas_pct, "%5.1f%%", 6},
    };
    static const std::vector<Metric> stalls = {
            {"IPC", "ipc", &D::ipc, "%5.2f", 5},
            {"FP_reg%", "fp_reg_stall_pct", &D::fp_reg_stall_pct, "%5.1f%%", 6},
            {"FP_sch%", "fp_sched_stall_pct", &D::fp_sched_stall_pct, "%5.1f%%",
                    6},
            {"LQ%", "lq_stall_pct", &D::lq_stall_pct, "%5.1f%%", 6},
            {"Retire%", "retire_stall_pct", &D::retire_stall_pct, "%5.1f%%", 6},
    };
    static const std::vector<Metric> mem = {
            {"L1<-L2_GB", "l1_from_l2_gb", &D::l1_from_l2_gb, "%.4f", 0},
            {"L2<-L3_GB", "l2_from_l3_gb", &D::l2_from_l3_gb, "%.4f", 0},
            {"L2<-CCD_GB", "l2_from_ccd_gb", &D::l2_from_ccd_gb, "%.4f", 0},
            {"L2<-socket_GB", "l2_from_socket_gb", &D::l2_from_socket_gb,
                    "%.4f", 0},
            {"L2<-DRAM_GB", "l2_from_dram_gb", &D::l2_from_dram_gb, "%.4f", 0},
            {"DRAM_GB/s", "dram_gbs", &D::dram_gbs, "%.1f", 0},
    };
    static const std::vector<Metric> core = {
            {"GHz", "ghz", &D::ghz, "%5.2f", 5},
            {"IPC", "ipc", &D::ipc, "%5.2f", 5},
            {"FLOP/cyc", "flops_per_cycle", &D::flops_per_cycle, "%7.1f", 7},
            {"Peak%", "flops_peak_pct", &D::flops_peak_pct, "%5.1f%%", 6},
            {"Imbal%", "imbalance_pct", &D::imbalance_pct, "%5.1f%%", 6},
    };
    switch (p) {
        case PerfProfile::CACHE: return cache;
        case PerfProfile::TLB: return tlb;
        case PerfProfile::STALLS: return stalls;
        case PerfProfile::MEM: return mem;
        case PerfProfile::CORE: return core;
    }
    return cache;
}

} // namespace

void PerfCounterGroup::print_header(bool tab) const {
    const char *sep = tab ? "\t" : "  ";
    for (const Metric &m : metrics_of(profile_))
        printf("%s%s", sep, m.header);
}

void PerfCounterGroup::print_values(
        const PerfCounterDerived &d, bool tab) const {
    const char *sep = tab ? "\t" : "  ";
    for (const Metric &m : metrics_of(profile_)) {
        const double v = d.*m.field;
        printf("%s", sep);
        if (std::isnan(v))
            printf("%*s", m.width, "n/a");
        else
            printf(m.fmt, v);
    }
}

void PerfCounterGroup::print_raw_counters() const {
#ifdef __linux__
    int num_events = 0;
    const EventDef *events = get_events(profile_, num_events);
    if (static_cast<int>(results_.size()) < num_events) return;

    const auto &ac = get_arch_constants(arch_);
    printf("  [ARCH] %s (Family 0x%02X) profile=%s max_freq=%.3fGHz\n", ac.name,
            ac.family, perf_profile_name(profile_), max_freq_ghz(ac));

    // perf stat marks an event it could not count the same way.
    for (int i = 0; i < num_events; ++i) {
        if (results_[i].value < 0)
            printf("  %16s      %s\n", "<not counted>", events[i].perf_name);
        else
            printf("  %16lld      %s\n",
                    static_cast<long long>(results_[i].value),
                    events[i].perf_name);
    }
#endif
}

void PerfCounterGroup::csv_header(std::ostream &os) const {
    for (const Metric &m : metrics_of(profile_))
        os << "," << m.csv;
#ifdef __linux__
    int num_events = 0;
    const EventDef *events = get_events(profile_, num_events);
    for (int i = 0; i < num_events; ++i)
        os << "," << events[i].name;
#endif
}

void PerfCounterGroup::csv_values(
        std::ostream &os, const PerfCounterDerived &d) const {
    for (const Metric &m : metrics_of(profile_)) {
        const double v = d.*m.field;
        os << ",";
        if (std::isnan(v))
            os << "n/a";
        else
            os << v;
    }
#ifdef __linux__
    int num_events = 0;
    get_events(profile_, num_events);
    for (int i = 0; i < num_events; ++i) {
        os << ",";
        if (i < static_cast<int>(results_.size()) && results_[i].value >= 0)
            os << results_[i].value;
        else
            os << "n/a";
    }
#endif
}

} // namespace benchdnn
} // namespace zendnnl
