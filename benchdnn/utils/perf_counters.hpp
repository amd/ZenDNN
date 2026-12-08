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

#ifndef BENCHDNN_PERF_COUNTERS_HPP
#define BENCHDNN_PERF_COUNTERS_HPP

#include <array>
#include <cstdint>
#include <limits>
#include <ostream>
#include <string>
#include <vector>

namespace zendnnl {
namespace benchdnn {

// Supported AMD Zen microarchitectures
enum class ZenArch : int {
    UNKNOWN = 0,
    ZEN4 = 4, // Family 19h (EPYC 9004 Genoa / 97x4 Bergamo)
    ZEN5 = 5, // Family 1Ah (EPYC 9005 Turin)
};

// Per-architecture constants for derived metric calculations
struct ArchConstants {
    ZenArch arch;
    const char *name;
    int family; // CPUID family (0x19 = Zen4, 0x1A = Zen5)
    int l1d_bytes; // L1 data cache size per core
    int l2_bytes; // L2 cache size per core
    int l3_bytes_per_ccd; // L3 size per CCD
    int l2_bw_bytes_per_cycle; // L2 fill bandwidth (bytes/cycle)
    double cpu_freq_ghz; // nominal boost frequency
    int dispatch_width; // dispatch slots per cycle
};

// Detect the running CPU's Zen generation via CPUID
ZenArch detect_zen_arch();

// Get architecture constants for the detected (or specified) arch
const ArchConstants &get_arch_constants(ZenArch arch = ZenArch::UNKNOWN);

// Counter profiles: each collects a different set of events
// optimized for specific analysis (within the 6-PMC hardware limit).
enum class PerfProfile : int {
    CACHE = 0, // L1/L2 hit-miss + L2 prefetcher (current default)
    TLB = 1, // DTLB misses + IPC (retired insn / cycles)
    STALLS = 2, // Backend dispatch stalls + IPC
    MEM = 3, // Where L2 fills come from: own L3, other CCDs, DRAM
    CORE = 4, // Clock, IPC, FLOPs/cycle and per-thread cycle spread
};

PerfProfile parse_perf_profile(const char *str);
const char *perf_profile_name(PerfProfile p);

struct PerfCounterResult {
    std::string name;
    uint64_t raw_event;
    int64_t value;
};

// A metric whose counters were not counted is NaN and prints as n/a.
inline constexpr double kNotCounted = std::numeric_limits<double>::quiet_NaN();

struct PerfCounterDerived {
    PerfProfile profile;

    // ── cache profile ──
    double l1_miss_pct = kNotCounted;
    double l2_miss_pct = kNotCounted;
    double pf_l3_miss_pct = kNotCounted; // L2 prefetches that missed L2 and L3
    double pf_l2_pct = kNotCounted;
    double pf_l3_pct = kNotCounted;
    double pf_dram_pct = kNotCounted;
    double l2_bw_meas_gbs = kNotCounted;
    double l2_bw_meas_pct = kNotCounted;

    // ── tlb profile ──
    double dtlb_l2_hit_pct = kNotCounted; // L1 DTLB miss → L2 DTLB hit %
    double dtlb_l2_miss_pct = kNotCounted; // L1+L2 DTLB miss → page walk %
    double ipc = kNotCounted; // retired instructions / unhalted cycles

    // ── stalls profile ──
    double fp_reg_stall_pct
            = kNotCounted; // FP register file full stall cycles %
    double fp_sched_stall_pct = kNotCounted; // FP scheduler full stall cycles %
    double lq_stall_pct = kNotCounted; // load queue full stall cycles %
    double retire_stall_pct = kNotCounted; // retire token stall cycles %

    // ── mem profile (GB over the counted iterations) ──
    double l1_from_l2_gb = kNotCounted; // L1 fills served by the core's L2
    double l2_from_l3_gb = kNotCounted; // L2 fills from the core's own L3 (CCD)
    double l2_from_ccd_gb
            = kNotCounted; // L2 fills from another CCD's cache, same socket
    double l2_from_socket_gb
            = kNotCounted; // L2 fills from a cache on the other socket
    double l2_from_dram_gb = kNotCounted; // L2 fills from DRAM (near and far)
    double dram_gbs = kNotCounted; // DRAM fill bandwidth over the counted time

    // ── core profile ──
    double ghz
            = kNotCounted; // cycles of the busiest thread over the counted time
    double flops_per_cycle
            = kNotCounted; // per thread, over the busiest thread's cycles
    double flops_peak_pct
            = kNotCounted; // flops_per_cycle over the SIMD peak per cycle
    double imbalance_pct
            = kNotCounted; // 100 * (1 - mean cycles / busiest cycles)
};

class PerfCounterGroup {
public:
    explicit PerfCounterGroup(PerfProfile profile = PerfProfile::CACHE);
    ~PerfCounterGroup();
    PerfCounterGroup(const PerfCounterGroup &) = delete;
    PerfCounterGroup &operator=(const PerfCounterGroup &) = delete;

    bool open();
    void close();
    void reset();
    void enable();
    void disable();
    bool read();

    bool is_available() const { return available_; }
    PerfProfile profile() const { return profile_; }
    ZenArch arch() const { return arch_; }

    const std::vector<PerfCounterResult> &results() const { return results_; }

    // flops is the work done in the counted time and op_bits the width of
    // the multiplied elements (32, 16 or 8); either 0 leaves FLOPs/cycle n/a.
    PerfCounterDerived derive(double elapsed_sec, int num_threads = 1,
            double flops = 0.0, int op_bits = 0) const;

    void print_header(bool tab_separated = false) const;
    void print_values(
            const PerfCounterDerived &d, bool tab_separated = false) const;
    void print_raw_counters() const;

    // Derived metrics then raw counts, comma separated with a leading comma.
    void csv_header(std::ostream &os) const;
    void csv_values(std::ostream &os, const PerfCounterDerived &d) const;

private:
    struct Counter {
        std::string name;
        uint32_t type;
        uint64_t config;
    };

    PerfProfile profile_;
    ZenArch arch_;
    std::vector<Counter> counters_;
    // One fd per event for every CPU the OpenMP team may run on, or, without
    // the right to count CPUs, for every thread of the team (opened by that
    // thread), so the counts cover the whole team.
    std::vector<std::vector<int>> fds_;
    // Time enabled and running of each fd at the last reset(), which clears
    // the count only.
    std::vector<std::vector<std::array<uint64_t, 2>>> time_base_;
    std::vector<PerfCounterResult> results_;
    // Cycles of each CPU (or thread) at the last read(); -1 if not counted.
    std::vector<int64_t> unit_cycles_;
    // Time each CPU's (or thread's) cycles event was enabled, in seconds.
    std::vector<double> unit_enabled_sec_;
    bool available_;
    bool opened_;

    void close_fds();
};

} // namespace benchdnn
} // namespace zendnnl

#endif // BENCHDNN_PERF_COUNTERS_HPP
