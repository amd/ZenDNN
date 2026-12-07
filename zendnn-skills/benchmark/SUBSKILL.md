---
name: benchmark
description: >-
  Benchmark ZenDNN operators with BenchDNN: pick the cache mode that answers
  the question (hot, warm or cold), run on pinned, idle CPUs, read the medians
  and the hardware counters, and check a mode against a real model with the
  model replay. Use when asked to measure operator performance, run BenchDNN
  or its sweep script, collect counters, or tie BenchDNN numbers to a model.
  gtests belong to the running-tests sub-skill; bounds and efficiency to
  op-perf-utility.
---

# Benchmark

Run BenchDNN from the repository documentation, using only commands it
documents. Paths are relative to the ZenDNN checkout. `benchdnn/README.md`,
`benchdnn/doc/<operator>.md`, `benchdnn/doc/matmul_sweep.md` and
`benchdnn/doc/perf_counters.md` are authoritative. Where documents disagree,
the build files under `cmake/` and the source are authoritative. Say which one
you followed. Don't invent flags or commands the documents don't contain.

## Inputs

- The operator, and its shapes: a command line, an input file or a model
  file (`benchdnn/input/`).
- The cache mode (see below).
- The thread count and CPUs, and the allocator and OpenMP runtime of the
  deployment the numbers are for.
- For counters, the profile: `cache`, `tlb`, `stalls` or `mem`.

## Build

A BenchDNN build is described in `docs/zendnnl_build.md`
(`-DZENDNNL_BUILD_BENCHDNN=ON`; the top-level `CMakeLists.txt` sets the CMake
version it needs). Use that when BenchDNN has not been built. Confirm with
the user before replacing an existing build directory. To compare two
versions, build both with the same options and dependencies, and keep each
binary.

## Choose the cache mode

`benchdnn/doc/matmul.md` (section 5) defines the modes. In a model, a matmul's
weights were last read a forward pass ago and have since been pushed out by
the other layers' weights, and the ops that ran since the previous matmul
left its source, output and the library's buffers out of cache.

| Mode | Source and output | Weights | Use it for |
|------|-------------------|---------|------------|
| `hot` | cached | cached | a kernel's compute (large M); layers whose weights stay cached between uses |
| `warm` | from memory, caches holding other data | from memory | a model's layer (models whose weights exceed the caches) |
| `cold` | from memory | from memory, one weight set | a flushed call that re-reads the same weights |

BenchDNN prepacks constant LOWOHA weights into buffers it owns by default
(`--weights_prepack=true`), so the flushes reach every weight byte the call
reads; each configuration's `[WEIGHTS]` line says which layout each layer
runs on, or why it runs on raw weights. With `--weights_prepack=false` the
call reads the library's packed copy, which only the sweep reaches, and
raw `cold` is faster than warm on memory-bound shapes.

- Work for a model: use `warm`, and check it with the model replay below
  before trusting it for a new model or machine.
- Calls with small M (decode, up to about 32 rows) are memory-bound. Don't
  report them in `hot`: it keeps the weights cached, which a model's decode
  never does. Give `warm`.
- Comparing kernels' compute: `hot` on large M.
- Comparing two binaries or settings: one mode for both, and every other
  variable held (see the review orchestrator's Phase 6).

## Run

1. Time on dedicated CPUs. Another job on any CPU of the team delays one
   OpenMP thread, and every parallel region waits for it, which adds a
   near-constant delay to each call. Check the load first (per-CPU, not just
   `uptime`). The sweep script warns about busy CPUs.
2. Pin the threads. With libgomp set `OMP_PROC_BIND=close OMP_PLACES=cores`;
   with libiomp5, `KMP_AFFINITY`. Unpinned threads on a shared node can run
   orders of magnitude slower.
3. Use the deployment's OpenMP runtime and allocator (`LD_PRELOAD`).
   BenchDNN keeps freed memory mapped (glibc and jemalloc), so buffers the
   library allocates inside a call do not fault in again on every timed
   call, as they do not in a model.
4. Nothing else heavy on the same socket: cores of a socket share a power
   budget, and a busy neighbour lowers the clock of compute-bound calls.
5. Run BenchDNN directly
   (`build/benchdnn/benchdnn --op=matmul --lowoha=true --input_file=<file> --cache_mode=warm`),
   or through `scripts/run_matmul_benchmark_sweep.sh`, which loops over core
   counts and cache modes (`-t`, `-C`) and forwards the in-binary M and
   data-type sweeps (`-m`, `-d`). The script binds the first N CPUs of the
   process's affinity mask, so it also works inside a container or pod, pins
   libgomp threads, and writes `run_env_<time>_<N>c.txt` beside the results.
   `BENCHDNN_BIN` selects the binary.
6. Check the `[CACHE]` line of warm and cold runs: the CPUs, their L3
   instances and L2s, and the total the per-thread sweeps cover.

## Read the results

- Each row carries its cache mode and the median, fastest, 90th-percentile
  and standard deviation of one iteration. Use the median. GFLOPS is computed
  from the average.
- A median far above the fastest iteration, or a large deviation, means
  noise: rerun on idle CPUs before drawing conclusions.
- `--perf-counters=mem` (sweep script `-P mem`) counts where each L2 fill came
  from: the core's own L3, another CCD, the other socket, or DRAM. Use it to
  confirm a mode did what it says: per call, warm and cold read about every
  operand's bytes from DRAM (raw-weight cold somewhat less: the L3 keeps part
  of the library's copy of its single weight set), and hot almost none for
  weights that fit in the caches.
- A warm call starts with nothing of its working set cached, so its bound is
  the larger of FLOPs over the compute ceiling and compulsory bytes over the
  DRAM bandwidth, for any size: decode shapes against the DRAM roofline,
  prefill shapes against the compute roofline. Falling short of it means
  time lost inside the call (re-reads beyond what L2/L3 serve, or compute
  below the ceiling); `-P mem` shows fills beyond the compulsory bytes.
- `scripts/analyze_benchmark.py` summarizes and compares outputs, and
  analyzes counters (`--perf`). For bounds and efficiency, use the
  op-perf-utility sub-skill's `report`, which reads the cache mode.

## Check a mode against a model

`scripts/benchdnn_model_replay.py` turns a model run into a BenchDNN workload
(`benchdnn/doc/matmul.md`, "Model replay"):

1. Run the model with `ZENDNNL_ENABLE_PROFILER=1 ZENDNNL_PROFILE_LOG_LEVEL=4`.
   This is a custom run: say so when reporting it. Run the matmul threads
   alone on their cores (with vLLM, `VLLM_CPU_OMP_THREADS_BIND` on the
   matmul cores and the process started on those plus spare cores, the
   matmul cores first), with local memory and a quiet socket; otherwise the
   model's matmuls slow down for reasons that have nothing to do with caches.
2. `python3 scripts/benchdnn_model_replay.py extract <log> -o <dir>` writes
   the call classes with the model's times and reuse distances, a BenchDNN
   input file and `replay.sh`, and prints the model's weight footprint.
3. Run `<dir>/replay.sh` (`BENCHDNN_BIN=<binary>`) with the model's thread
   count, CPUs and allocator.
4. `python3 scripts/benchdnn_model_replay.py compare <dir>/model_calls.csv <dir>/bench_*.txt`
   gives each mode's error against the model by phase (decode, mid,
   prefill) and the closest mode.
5. Optimize against the closest mode on the model's shapes, then confirm the
   gain in the model.

The model's ZenDNN and BenchDNN's must route the calls to the same kernels:
compare the kernel names in `model_calls.csv` with the replay's.

## Check a change (A/B)

For a matmul pull request, run `scripts/benchdnn_ab_compare.py run` with the
BenchDNN binaries of the merge base and the head (`benchdnn/doc/matmul_sweep.md`,
"A/B check of a change"):

- `--tier smoke` for every matmul PR; `--tier full` when the PR changes a
  kernel, a default, routing or packing. Both run warm and hot over bf16, W8A8
  and W4A8.
- At least 3 rounds, on dedicated CPUs of one NUMA node with local memory and
  nothing heavy on the socket; heed the busy-socket warning.
- Paste `ab_report.md` into the PR. Explain or fix every regression it lists.

## Report

Give the ZenDNN commit and BenchDNN binary, the operator and input, the cache
mode, the threads and CPUs, the OpenMP runtime and
allocator, any `ZENDNNL_*` variables, and medians. Keep measured numbers,
machine identities, host and pod names out of the repository and commit
messages; PR text gives changes as percentages and ratios, as the A/B report
does (the op-perf-utility sub-skill's machine data rules).

## Related sub-skills

- [build-zendnn](../building/build-zendnn/SUBSKILL.md): the build to benchmark.
- [op-perf-utility](../op-perf-utility/SUBSKILL.md): machine ceilings, and the
  bound and efficiency of BenchDNN results.
- [review](../review/SUBSKILL.md): a PR's performance evidence follows Choose
  the cache mode and Report (`review/matmul.md`, Performance evidence).
- [running-tests](../running-tests/SUBSKILL.md): gtests.

## Failure policy

If a command fails, stop and report the step, the exact command, and the first
real error line. Wait for the user.
