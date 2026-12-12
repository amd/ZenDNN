(Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.)

# moe_replay: routed MoE replay for ALGO 4 tuning

`moe_replay` times `routed_fused_moe_direct` for one MoE layer shape the way
vLLM's zentorch plugin calls it (`run_zendnn_routed_moe`), with realistic
per-expert token counts, cycling through several layers' weights so that they
come back cold. It prints one machine-readable line per result. The tuner runs
one process per configuration: the library reads `ZENDNNL_GRP_MATMUL_ALGO`
(`4` selects ALGO 4, N-tile flat parallel; unset is the default routed path)
and `ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG` once per process, and the
driver only echoes them.

## Build

```sh
nice -n 5 ./build.sh [build dir or worktree] [out-binary]
```

The build dir defaults to `build/` of the worktree holding the script; the output
defaults to `moe_replay` beside the script (a build artifact: do not commit
it). The script links the build's static `libzendnnl_archive.a` and the
dependencies under `<build>/install/deps`, and compiles against the headers of
the source tree named in `<build>/CMakeCache.txt` (`ZENDNNL_SOURCE_DIR`) and
the build's generated `zendnnl.hpp`. `CXX` overrides the compiler (`g++`).

## CLI

```
moe_replay --shape E=<experts>,H=<hidden>,I=<intermediate>,topk=<k>,act=<silu|gelu|swiglu_oai>
           --dtype <bf16|f16|s8|s4> [--group <s4 K group size, 128>]
           --tokens <T>               # ignored by profiled routing
           --routing <uniform | zipf:<s> | profiled:<file>>
           [--layers 4] [--iters 30] [--warmup 3]
           [--threads <t, default omp_get_max_threads()>] [--check 0|1, 1]
           [--name <tag>] [--seed 1]
           [--routings <synthetic draws, 1>] [--scale-dt <f32|bf16, f32>]
           [--compare]
```

- dtypes: `bf16` and `f16` experts (f16 source and output for `f16`), `s8`
  (DA8W8: per-channel scales, dynamic per-token int8 activations), `s4` (W4A8:
  symmetric per-group int4, scales `{E, K / group, N}`). `act=swiglu_oai`
  adds GPT-OSS's expert biases; the other activations have none.
- `uniform`: each token draws `topk` distinct experts. `zipf:<s>`: expert
  popularity `1 / rank^s` over a seeded permutation, `topk` distinct experts
  per token by popularity. `--routings N` draws N such routings.
- `profiled:<file>`: a benchdnn grouped MoE input
  (`benchdnn/input/grp_matmul/moe_fused/<model>/<bf16|int8>/*_fused_profiled.txt`).
  Each routing line gives one call: `T = sum(M) / topk` tokens, the active
  experts spread over E by a seeded permutation, weighted by its `# freq=N`.
  Lines whose K, N, N_down, topk, gated_act or total_experts do not match
  `--shape` are skipped with a warning on stderr.
- `--compare` (for checking, not tuning) runs the first call (layer 0, first
  routing) and compares it with a scalar FP32 reference that quantizes s8 / s4
  activations as the API does; it prints a `COMPARE` line and exits 0 when
  `max_rel <= 3e-2` and `rel_mae <= 1e-2`, else 3.

All data comes from `--seed` through a counter-based generator, so it is the
same at any thread count and for any `--layers`.

## Timing and output

Warm-up passes, then timed passes. A pass calls every routing on every layer
(routing-major, layers round-robin), and its figure is the mean call time
(`std::chrono::steady_clock` around each call), weighted by `freq` for
profiled routing. Every value goes on one line of space-separated `key=value`
fields; spaces in values are written as `%20`.

```
CONFIG name=<tag> algo=<ZENDNNL_GRP_MATMUL_ALGO|unset> config=<..._NTILE_FLAT_PARALLEL_CONFIG|unset> threads=<t> dtype=<d> E=<E> H=<H> I=<I> topk=<k> act=<act> routing=<spec> layers=<L> routings=<n> tokens=<freq-weighted mean T>
RESULT name=<tag> passes=<iters> median_us=<x> mean_us=<x> min_us=<x> p90_us=<x> mad_us=<x>
CHECK name=<tag> hash=<16 hex digits>
ERROR name=<tag> status=<int> what=<text>
```

The RESULT statistics are taken over the passes' figures: the median
(interpolated for an even count), the mean, the minimum, the 90th percentile
(linear interpolation) and the median absolute deviation from the median.
CHECK is the FNV-1a 64-bit hash of the output bytes of every call of the first
timed pass, in call order. It is the same for repeated runs, and for ALGO 4 it
does not change with ALGO 4's scheduling settings. ERROR's status is the API's
`status_t` (success is 1, for example `-1` unimplemented, `-21`
isa_unsupported), or `-100` for a failure of the driver itself (bad argument,
unreadable file, no usable routing line); the exit code is 2 for bad arguments
and 1 otherwise. A one-line routing summary and warnings go to stderr.

## Examples

```sh
# Synthetic routing on this host (8 threads).
OMP_NUM_THREADS=8 ZENDNNL_GRP_MATMUL_ALGO=4 ./moe_replay \
    --shape E=16,H=512,I=256,topk=4,act=silu --dtype s8 --tokens 8 --routing uniform

# Check a path against the reference.
OMP_NUM_THREADS=8 ./moe_replay --shape E=16,H=512,I=256,topk=4,act=swiglu_oai \
    --dtype s4 --tokens 8 --routing uniform --compare

# Qwen3.6-35B-A3B int8 decode, profiled routing, an ALGO 4 candidate setting.
B=../../../benchdnn/input/grp_matmul/moe_fused
OMP_NUM_THREADS=8 ZENDNNL_GRP_MATMUL_ALGO=4 \
ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG=units=3,share_chunks=8 ./moe_replay \
    --shape E=256,H=2048,I=512,topk=8,act=silu --dtype s8 \
    --routing profiled:$B/qwen3_6/int8/qwen3_6_moe_decode_bs8_fused_profiled.txt \
    --layers 2 --iters 3

# A 31-core pod, threads pinned one per core.
OMP_NUM_THREADS=31 OMP_PROC_BIND=close OMP_PLACES=cores ZENDNNL_GRP_MATMUL_ALGO=4 \
    ./moe_replay --shape E=32,H=2880,I=2880,topk=4,act=swiglu_oai --dtype s8 \
    --routing profiled:$B/gpt_oss/int8/gpt_oss_moe_decode_bs8_fused_profiled.txt
```

f16 needs AVX-512 FP16: without it the call fails with `isa_unsupported`
(default path) or `unimplemented` (ALGO 4, `reason=no_kernel` in the API log).
