# BenchDNN Performance Counter Support

## Overview

BenchDNN supports **in-process hardware performance counter collection** for the
matmul and grp_matmul (group GEMM / MoE) drivers using the Linux
`perf_event_open()` API. This provides per-shape cache behavior analysis
without external profiling tools, measuring **only the timed iterations**
(excluding warmup, tensor init, process startup overhead, and the cache-mode
flushes; see the "Execution Flow" note below).

> **Scope of measurement**: the events are opened on every CPU the
> OpenMP team may run on (or, without the right to count CPUs, by every
> thread of the team for itself), and the `[PERF]` line sums them, each
> scaled for the share of the window its event was on a counter. The
> counts cover the whole team, and the
> cold and warm flushes (and grp_matmul's source restore) are outside the
> counted window. See
> [What the counters actually measure](#what-the-counters-actually-measure-important).

**Supported architectures:** AMD Zen 4 (EPYC 9004 / Family 19h) and Zen 5 (EPYC 9005 / Family 1Ah).
Architecture is auto-detected at runtime via CPUID; constants (L2 bandwidth,
cache sizes) are selected accordingly to ensure uniform, comparable metrics.

## Counter Profiles

Five profiles are available, each optimized for a different analysis scenario.
The `cache`, `tlb`, `stalls` and `mem` profiles use 6 events and `core` uses 2,
all within the AMD 6-PMC hardware limit. A watchdog may hold a counter too;
the kernel then time-shares the counters, and each count is scaled by its
event's enabled / running time.

| Profile | Events | Primary Use Case |
|:--------|:-------|:-----------------|
| **cache** (default) | L1 loads, L2 demand hit/miss (together the L1 misses), L2 PF→L2/L3/DRAM | Cache hierarchy analysis, L2 BW utilization |
| **tlb** | L1 loads/misses, DTLB L2 hit/miss, retired insn, cycles | TLB pressure, IPC, page walk rate |
| **stalls** | Retired insn, cycles, FP reg/sched stalls, LQ stall, retire stall | Backend bottleneck identification |
| **mem** | L1 fills from L2; L2 fills from own L3, another CCD, the other socket, DRAM | Where the data came from: checks what a cache mode left cached |
| **core** | Cycles of each CPU, retired insn | Clock under load, IPC, FLOPs/cycle against the SIMD peak, work spread across the team |

## Execution Flow

The same high-level phases apply to both matmul and grp_matmul;
substitute `matmul_direct(...)` with `group_matmul_direct(...)` for
grp_matmul. The perf-counter open/reset strategy differs, however:
grp_matmul opens once per process and reuses across configs, while
matmul opens per shape.

```
  FOR EACH SHAPE / CONFIG in input file:
  ┌───────────────────────────────────────────────────────────────┐
  │ Phase 1: Setup (NOT MEASURED)                                 │
  │   Parse shape/dtype → Allocate tensors                        │
  │   detect_zen_arch() → select ArchConstants (Zen4 or Zen5)     │
  │   Open perf fds (disabled), one set per OpenMP team thread    │
  ├───────────────────────────────────────────────────────────────┤
  │ Phase 2: Warmup (NOT MEASURED, counters disabled)             │
  │   for j = 1..warmup_iters: matmul_direct / group_matmul_direct│
  ├───────────────────────────────────────────────────────────────┤
  │ perf_ctrs.reset() + enable()              ◄── START counting  │
  │ ╔═══════════════════════════════════════════════════════════╗  │
  │ ║ Phase 3: Measurement (COUNTERS ACTIVE on every team thread)║ │
  │ ║   for j = 1..iters:                                      ║  │
  │ ║     [counters off] cold/warm flush, grp_matmul restore   ║  │
  │ ║     matmul_direct / group_matmul_direct  ◄── measured   ║  │
  │ ╚═══════════════════════════════════════════════════════════╝  │
  │ perf_ctrs.disable() + read()              ◄── STOP counting  │
  ├───────────────────────────────────────────────────────────────┤
  │ Phase 4: Output                                               │
  │   Print timing (GFLOPS) + [PERF] derived + [ARCH] + raw ctrs │
  └───────────────────────────────────────────────────────────────┘
```

The cold-mode flush (matmul and grp_matmul), matmul's warm-mode flush
before each call, and grp_matmul's `restore_src()` (the in-place src refill
used in `use_internal_alloc=1` mode) sit inside the iter loop but outside
both the timer and the counters: the counters are disabled around them, so
the `[PERF]` line describes the timed calls only.

### What the counters actually measure (important)

`open()` opens the profile's events on every CPU the OpenMP team may
run on (the union of its threads' affinity masks), one set per CPU
(`perf_event_open(attr, -1, cpu, -1, 0)`). The counts then cover
whichever thread runs on those CPUs, including threads the OpenMP runtime
creates after `open()` (libgomp replaces workers after a narrower or
nested parallel region), as long as nothing else runs there: run on
dedicated, pinned CPUs. Counting CPUs needs `perf_event_paranoid` <= 0 or
`CAP_PERFMON` (root). Without it, each team thread opens its own events
(`perf_event_open(attr, 0, -1, -1, 0)`) and a note says so: threads the
runtime creates later are then not counted. `enable()`, `disable()` and
`reset()` act on every event, and `read()` sums them, scaling each count
by `time_enabled / time_running` when the kernel time-shared its counter;
an event that was never on a counter reads as unavailable.

What is not counted:

- CPUs outside the team's affinity masks (per thread: threads outside
  the team, or created after `open()`);
- kernel time (`exclude_kernel=1`), such as page faults.

Ratios and absolute counts are therefore team-wide. `T` CPUs (or threads)
open up to `T` × 6 fds; `open()` raises the soft open-file limit toward the
hard limit when the default (1024) is too small.

## Architecture Support

### Auto-Detection

The CPU family is detected at runtime via CPUID (leaf 1):

| CPU Family | Architecture | L1d | L2 | L3/CCD | L2 Fill BW | Dispatch |
|:-----------|:-------------|:----|:---|:-------|:-----------|:---------|
| 0x19 (25) | Zen 4 | 32 KB | 1 MB | 32 MB | **32 B/cycle** | 6-wide |
| 0x1A (26) | Zen 5 | 48 KB | 1 MB | 32 MB | **64 B/cycle** | 8-wide |

The key difference for performance analysis is L2 fill bandwidth: Zen 5 doubled it
from 32 to 64 bytes/cycle. All derived metrics (L2BW%m) automatically use the
correct peak bandwidth for the detected architecture.

### PMU Event Compatibility

All PMC event codes are **identical** between Zen 4 and Zen 5:

| Event | Code | Zen 4 | Zen 5 | Description |
|:------|:-----|:------|:------|:------------|
| PMCx064 | rF064 / r0864 | ✓ | ✓ | L2 demand DC hit / miss |
| PMCx070 | rFF70 | ✓ | ✓ | L2 prefetcher hit in L2 |
| PMCx071 | rFF71 | ✓ | ✓ | L2 prefetcher miss L2, hit L3 |
| PMCx072 | rFF72 | ✓ | ✓ | L2 prefetcher miss L2+L3 (DRAM) |
| PMCx045 | r0F45 / rF045 | ✓ | ✓ | DTLB L2 hit / L2 miss (page walk) |
| PMCx0C0 | r00C0 | ✓ | ✓ | Retired instructions |
| PMCx076 | r0076 | ✓ | ✓ | CPU unhalted cycles |
| PMCx0AE | r20AE / r40AE / r02AE | ✓ | ✓ | Dispatch stalls (FP reg/sched, LQ) |
| PMCx0AF | r20AF | ✓ | ✓ | Retire token stall |
| PMCx044 | r0144 | ✓ | ✓ | L1 data fills served by the core's L2 |
| PMCx165 | r100000265 / r100000465 / r100001065 / r100000865 / r100004065 | ✓ | ✓ | L2 fills (demand and prefetch) from own L3 / another CCD's cache / the other socket's cache / DRAM near / DRAM far |

Source: LIKWID `perfmon_zen4_events.txt`, AMD PPR for Family 1Ah (Zen 5).
PMCx165 is above 0xFF, so its high nibble goes in config bits 35:32. The
`mem` profile's PMCx165 and PMCx044 encodings were checked on Zen 5 only;
on Zen 4 confirm them against that generation's PPR before relying on
them. The PPR splits DRAM fills into near and far by the NUMA node of the
address, so with NPS2/NPS4 "far" also covers other nodes of the same
socket.

## Derived Metrics

A metric whose counters were not counted (the event never got a counter)
prints `n/a`, and the raw counter line reads `<not counted>`, as `perf stat`
marks it; a count of 0 is a real zero.

### Cache Profile

`L1_misses` = `DC_hit + DC_miss` (PMCx064): the demand requests the L1 sends
to the L2. Counting them instead of the HW_CACHE L1 miss event keeps the
profile on six counters, so no event is time-shared.

| Metric | Formula | Description |
|:-------|:--------|:------------|
| **L1miss%** | `min(100, L1_misses / max(L1_loads, L1_misses) × 100)` | L1 data cache miss rate (clamped; AMD HW_CACHE may undercount loads) |
| **L2miss%** | `(DC_miss + PF→L3 + PF→DRAM) / (DC_hit + DC_miss + PF→L2 + PF→L3 + PF→DRAM) × 100` | Total L2 miss rate |
| **PF_L3miss%** | `PF→DRAM / (PF→L3 + PF→DRAM) × 100` | L2 prefetches that missed L3 too, of those that missed L2 |
| **PF→L2%** | `rFF70 / (rFF70+rFF71+rFF72) × 100` | Prefetcher found data in L2 |
| **PF→L3%** | `rFF71 / (rFF70+rFF71+rFF72) × 100` | Prefetcher fetched from L3 |
| **PF→DRAM%** | `rFF72 / (rFF70+rFF71+rFF72) × 100` | Prefetcher fetched from DRAM |
| **L2BW%m** | `(L1_misses/threads × 64B) / elapsed / L2_peak × 100` | Measured L2 BW utilization; `L2_peak` = fill B/cycle × `cpuinfo_max_freq` (the arch constant without cpufreq) |

### TLB Profile

| Metric | Formula | Description |
|:-------|:--------|:------------|
| **L1miss%** | `min(100, L1_misses / max(L1_loads, L1_misses) × 100)` | L1 data cache miss rate (clamped) |
| **DTLB_hit%** | `DTLB_L2_hit / L1_loads × 100` | L1 DTLB miss rate (resolved by L2 DTLB, ~7 cycle penalty) |
| **DTLB_walk%** | `DTLB_L2_miss / L1_loads × 100` | Full page walk rate (~100+ cycles, performance killer) |
| **IPC** | `retired_insn / unhalted_cycles` | Instructions per cycle (higher = better compute utilization) |
| **L2BW%m** | Same as cache profile | Measured L2 BW utilization |

### Stalls Profile

| Metric | Formula | Description |
|:-------|:--------|:------------|
| **IPC** | `retired_insn / unhalted_cycles` | Instructions per cycle |
| **FP_reg%** | `fp_regfile_stall_cycles / total_cycles × 100` | FP register file full (too many live ZMM registers) |
| **FP_sch%** | `fp_scheduler_stall_cycles / total_cycles × 100` | FP scheduler full (execution unit back-pressure) |
| **LQ%** | `load_queue_stall_cycles / total_cycles × 100` | Load queue full (too many outstanding loads) |
| **Retire%** | `retire_token_stall_cycles / total_cycles × 100` | Retire buffer full (instruction retirement bottleneck) |

### Mem Profile

Gigabytes over all counted iterations (divide by the iteration count for one
call), lines × 64 B.

| Metric | Formula | Description |
|:-------|:--------|:------------|
| **L1<-L2_GB** | `r0144 × 64 / 1e9` | L1 fills the core's L2 served |
| **L2<-L3_GB** | `PMCx165.local_ccx × 64 / 1e9` | L2 fills from the core's own L3 |
| **L2<-CCD_GB** | `PMCx165.near_cache × 64 / 1e9` | L2 fills from another CCD's cache on this socket |
| **L2<-socket_GB** | `PMCx165.far_cache × 64 / 1e9` | L2 fills from a cache on the other socket |
| **L2<-DRAM_GB** | `(PMCx165.dram_io_near + dram_io_far) × 64 / 1e9` | L2 fills from DRAM |
| **DRAM_GB/s** | `L2<-DRAM_GB / elapsed` | DRAM fill bandwidth over the timed calls |

### Core Profile

The cycles of each CPU (or thread) are read separately, with the time its
event was enabled (`window`); the busiest one sets the clock and the scale of
the other metrics. The window also spans the loop and the counter toggles
between the timed calls, so the calls' cycles are `max_cpu(cycles) ×
elapsed / window`.

| Metric | Formula | Description |
|:-------|:--------|:------------|
| **GHz** | `max_cpu(cycles) / window / 1e9` | Clock of the busiest thread while counted |
| **IPC** | `retired_insn / cycles` | Instructions per cycle over the team |
| **FLOP/cyc** | `FLOPs / threads / (max_cpu(cycles) × elapsed / window)` | Work per cycle of the timed calls per thread (matmul: `2·BS·M·K·N` per layer and iteration) |
| **Peak%** | `FLOP/cyc / ((512 / op_bits) × 2 × 2) × 100` | Share of two 512-bit multiply-add pipes (half on Zen 4); op_bits 32 f32 and f16 (no AVX512-FP16: the f16 kernels widen to f32), 16 bf16 and 4-bit weight-only (also a dynamic 4-bit weight with a 3D bf16 source, which runs weight-only), 8 int8 and dynamically quantized 2D single-layer sources; n/a where the layers mix widths (a dynamically quantized pipeline) or the width is not known |
| **Imbal%** | `100 × (1 − mean_team(cycles) / max_cpu(cycles))` | Spread of work across the team |

Peak% uses the measured clock, so it separates a kernel short of its
instruction rate from a lower clock (which the timing-based Comp% of
`analyze_benchmark.py` folds together). A thread spinning at a barrier
counts cycles, so Imbal% understates waiting under a spin-wait policy.
grp_matmul prints GHz, IPC and Imbal% and leaves FLOP/cyc n/a.

Checking a cache mode: per call, `L2<-DRAM_GB` should be close to zero in
`hot` for weights that fit in the caches, close to source + weights +
output in `warm`, and somewhat less in `cold` (the L3 keeps part of the
weight set cold re-reads).

## Usage

### In-process counters (recommended)

```bash
# matmul — cache profile (default), L1/L2 hit-miss analysis
sudo benchdnn --op=matmul --lowoha=true --perf-counters \
    --input_file=benchdnn/input/matmul/benchmark_gemv_sweep_bf16.txt

# matmul — TLB profile, page walk analysis + IPC
sudo benchdnn --op=matmul --lowoha=true --perf-counters=tlb \
    --input_file=benchdnn/input/matmul/benchmark_gemv_sweep_bf16.txt

# matmul — stalls profile, dispatch bottleneck analysis
sudo benchdnn --op=matmul --lowoha=true --perf-counters=stalls \
    --input_file=benchdnn/input/matmul/benchmark_gemv_sweep_bf16.txt

# matmul — mem profile: where the data came from, one run per cache mode
for mode in hot warm cold; do
  sudo benchdnn --op=matmul --lowoha=true --perf-counters=mem --cache_mode=$mode \
      --m=1 --k=4096 --n=14336 --sdt=bf16 --wdt=bf16 --ddt=bf16 --iters=200
done

# matmul — core profile: clock, IPC, share of the SIMD peak; one CSV row per
# configuration (--perf-csv turns the counters on)
sudo benchdnn --op=matmul --lowoha=true --perf-counters=core --perf-csv=core.csv \
    --input_file=benchdnn/input/matmul/benchmark_gemv_sweep_bf16.txt

# grp_matmul (group GEMM / MoE) — same profiles
sudo benchdnn --op=grp_matmul --perf-counters \
    --input_file=benchdnn/input/grp_matmul/grp_matmul_prompt.txt
sudo benchdnn --op=grp_matmul --perf-counters=tlb \
    --input_file=benchdnn/input/grp_matmul/grp_matmul_prompt.txt
sudo benchdnn --op=grp_matmul --perf-counters=stalls \
    --input_file=benchdnn/input/grp_matmul/grp_matmul_prompt.txt

# Via the benchmark script (matmul)
sudo bash scripts/run_matmul_benchmark_sweep.sh -a 1 -t 1 -P -i bf16          # cache (default)
sudo bash scripts/run_matmul_benchmark_sweep.sh -a 1 -t 1 -P tlb -i bf16      # TLB + IPC
sudo bash scripts/run_matmul_benchmark_sweep.sh -a 1 -t 128 -P stalls -i bf16  # dispatch stalls
sudo bash scripts/run_matmul_benchmark_sweep.sh -a 3 -t 128 -P core -i bf16    # clock, IPC, peak
```

`--perf-csv=FILE` (matmul) appends one row per configuration: shape, data
type, kernel, cache mode, threads, profile and elapsed seconds, then the
profile's derived metrics and raw counts (`n/a` where not counted). The
header is written when the file is new or empty.

**Output per shape (cache profile):**
```
1, 512, 512, 100, bf16:bf16:bf16, ..., 0.231933
  [PERF]  L1miss%  L2miss%  PF_L3miss%  PF_L2%  PF_L3%  PF_DR%  L2BW%m
  [PERF]    1.2%    1.3%    1.5%   99.8%    0.2%    0.0%   66.7%
  [ARCH] Zen5 (Family 0x1A) profile=cache
          57327491      L1-dcache-loads
            685744      rF064
             11599      r0864
            214062      rFF70
               407      rFF71
                 6      rFF72
```

**Output per shape (tlb profile):**
```
1, 4096, 4096, 100, bf16:bf16:bf16, ..., 4.123456
  [PERF]  L1miss%  DTLB_hit%  DTLB_walk%  IPC  L2BW%m
  [PERF]   42.3%   0.15%  0.002%   2.31   38.2%
  [ARCH] Zen5 (Family 0x1A) profile=tlb
         123456789      L1-dcache-loads
          52300000      L1-dcache-load-misses
            185000      r0F45
              2500      rF045
         987654321      r00C0
         426739130      r0076
```

### External perf stat (alternative: cache, tlb, stalls or core events)

```bash
sudo bash scripts/run_matmul_benchmark_sweep.sh -t 1 -p -i bf16 1
```

### Analyze results

```bash
python3 scripts/analyze_benchmark.py --perf output_file.txt
python3 scripts/analyze_benchmark.py --perf -v -b output_file.txt
python3 scripts/analyze_benchmark.py --perf -t 64 -b output_file.txt
python3 scripts/analyze_benchmark.py --perf --ceilings ceilings.json output_64c.txt
```

The analyze script auto-detects the architecture from the `[ARCH]` line and
uses the corresponding constants (L2 BW, cache sizes). The cache sizes,
the cores per L3 and the clock come from the files when BenchDNN printed
them: the `[CACHE]` line (sysfs topology of the machine that ran) and the
`[ARCH]` line's `max_freq` (the clock BenchDNN priced `L2BW%m` at).
Command-line values (`--l1d`, `--l2`, `--l3`, `--cores-per-l3`, `--freq`)
win over both. It computes the
cache-profile metrics; a metric whose counters another profile did not
collect shows `n/a`. `-t` (default: the `_<N>c` of the sweep runner's file
name) sets the team the roofs and peaks are scaled to: compute, L2 and L3
per core, DRAM per CCD spanned (a CCD's cores share its link to memory).
`--ceilings` takes them from the op perf utility's measured `ceilings.json`
instead of the constants.

## Implementation Details

### Files

| File | Purpose |
|:-----|:--------|
| `benchdnn/utils/perf_counters.hpp` | `PerfCounterGroup`, `ZenArch`, `PerfProfile`, `ArchConstants` |
| `benchdnn/utils/perf_counters.cpp` | CPUID detection, event tables, `perf_event_open()`, derive, print |
| `benchdnn/matmul/matmul_lowoha.cpp` | Integration into matmul measurement loop |
| `benchdnn/grp_matmul/grp_matmul_benchdnn.cpp` | Integration into grp_matmul (group GEMM / MoE) measurement loop |
| `benchdnn/benchdnn.cpp` | `--perf-counters[=profile]` and `--perf-csv=FILE` CLI flags |
| `scripts/analyze_benchmark.py` | Offline analysis with `--perf` mode |
| `scripts/run_matmul_benchmark_sweep.sh` | `-P [profile]` flag for internal perf |

### perf_event_open() Configuration

```c
attr.type     = PERF_TYPE_RAW;      // or PERF_TYPE_HW_CACHE for L1
attr.config   = 0xFF70;             // AMD raw event (umask << 8 | event)
attr.disabled = 1;                  // Start disabled, enable explicitly
attr.exclude_kernel = 1;            // User-space only
attr.exclude_hv = 1;                // Exclude hypervisor
attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED
        | PERF_FORMAT_TOTAL_TIME_RUNNING;  // scale time-shared counts

#pragma omp parallel num_threads(omp_get_max_threads())
fd[thread][event] = perf_event_open(&attr, 0, -1, -1, 0);  // this thread
```

### Multi-thread Support

The counts are summed over the OpenMP team (see
["What the counters actually measure"](#what-the-counters-actually-measure-important)),
so `derive()` normalizes bandwidth to one core with the thread count:

```
L2BW%m = (total_L1_misses / num_threads × 64B) / elapsed_sec / L2_peak × 100
```

Where `L2_peak` is architecture-specific: Zen 4 = 32 × freq, Zen 5 = 64 × freq.

Ratio metrics (L1miss%, L2miss%, PF→L2/L3/DRAM, DTLB%, stall%) are team
averages, since numerator and denominator are summed over the same
threads. External `perf stat ./benchdnn ...` remains available for events
outside these profiles; it also counts the flush and setup.

### Limitations

1. **The OpenMP team only**: events are opened by the
   `omp_get_max_threads()` threads of one parallel region. Threads a
   library creates outside that team, or a parallel region wider than
   it, are not counted.
2. **AMD Zen 4/5 only**: Other CPU families show `[ARCH] Unknown` and use
   conservative defaults (32 B/cycle L2 BW). Events may not work on non-AMD CPUs.
3. **PF_L3miss% covers prefetches only**: the cache profile does not count
   where demand misses were served; the `mem` profile counts L2 fills by
   source, demand and prefetch together.
4. **Requires elevated privileges**: `sudo` or `perf_event_paranoid <= 1`.
5. **Linux only**: Guarded by `#ifdef __linux__`; non-Linux builds compile but
   counters are disabled.
6. **CPU frequency**: L2BW%m prices the L2 at `cpuinfo_max_freq`; without
   cpufreq it falls back to 3.7 GHz (Zen 4) or 4.121 GHz (Zen 5). The
   `core` profile measures the clock the timed calls actually ran at.
7. **6 PMC limit**: Hardware exposes 6 programmable counters and every
   profile fits within it. A counter held elsewhere (a watchdog) makes the
   kernel time-share them; each count is then scaled to the full window,
   which estimates it from a sample. Run multiple profiles sequentially for
   comprehensive analysis.

### Interpreting Results for Matmul Optimization

| Observation | Likely Bottleneck | Action |
|:------------|:------------------|:-------|
| L1miss% > 50%, L2miss% < 5% | Good L2 reuse, L1 capacity miss | Tile to fit L1d (32/48KB) |
| L2miss% > 30%, PF→L3% > 50% | Data spilling to L3 | Reduce B-panel blocking (NB) |
| PF→DRAM% > 20% | Data exceeds L3 | Consider CCD-aware tiling |
| DTLB_walk% > 0.01% | Frequent page walks | Use 2MB hugepages |
| FP_sch% > 20% | FP execution units saturated | Reduce K-unroll factor |
| LQ% > 20% | Too many outstanding loads | Fewer prefetch instructions |
| IPC < 1.0 | Memory-bound | Focus on cache optimization |
| IPC > 3.0 | Compute-bound | Focus on VNNI/FMA throughput |
