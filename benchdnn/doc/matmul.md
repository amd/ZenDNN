(Copyright (c) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.)

# Matmul Operator

## Overview
This describes all ways to provide input for the matmul benchmark in BenchDNN, including required parameters and example usage for each method.

---

## Usage
Run the matmul benchmark using one of the following input methods:

```sh
./install/benchdnn/bin/benchdnn --op=matmul [--input_file=inputs.txt] [--input_model_file=model_file] [command-line options] [--ndims=3] [--lowoha=true/false] [--cache_mode=cold|warm|hot] [--num_weight_buffers=<n>] [--weights_prepack=true|false]
```

> **Note:**
> - When `--ndims=3` is specified, the benchmark runs in batched matmul (BMM) mode. In this case, `bs` (batch size) must be provided.
> - The `--lowoha` option controls benchmarking for low overhead API. User can pass either `--lowoha=true` or `--lowoha=false`. If not specified, it is enabled by default.
> - Algorithm selection can be overridden via environment variables `ZENDNNL_MATMUL_ALGO` (matmul) and `ZENDNNL_BMM_ALGO` (BMM).
> - Cache behavior for matmul is selected at runtime with `--cache_mode` (see [Cache mode](#5-cache-mode) below). Default is `hot`.
> - `--num_weight_buffers` is only used when `--cache_mode=warm` (see [Cache mode](#5-cache-mode)).
> - `--weights_prepack` (LOWOHA, default `true`) packs constant weights into buffers BenchDNN owns and flushes (see [Prepacked weights](#prepacked-weights---weights_prepack)); `false` passes raw weights the library packs into its own cache.

### 1. Input File (`--input_file`)
Provide a file with one configuration per line. Each line should contain:
- `bs` (Batch Size) *(required for BMM, i.e., when `--ndims=3`)*
- `m` (Rows in src)
- `k` (Columns in src / rows in weights)
- `n` (Columns in weights; colon-separated for multi-layer)
- `iters` (Number of iterations)
- `dt` (Data types: src:weights:dst)
- `bias` (true/false)
- `bias_dt` (Data type for bias)
- `post_ops` (Post-operations, e.g., relu, gelu, binary_mul)
- `post_op_dt` (Data type for binary post-operations, e.g. `f32`, `bf16`; used when `post_ops` include binary ops; defaults to `f32`. Can be empty when no binary post-ops.)
- `kernel` (Kernel backend)
- `is_weights_const` (Whether weights are constant: `true`/`false` or `1`/`0`. If empty: default is `true` for 2D-Matmul, `false` for BMM.)
- `isTransA` (Transpose flag for src)
- `isTransB` (Transpose flag for weights)
- `alpha` (Alpha parameter for the matmul operation)
- `beta` (Beta parameter for the matmul operation)
- `weight_scale_granularity` (Weight scale granularity: `per-channel`/`channel`, `per-group`/`group`, `per-tensor`/`tensor`; defaults to per-channel)
- `weight_group_size` (Group size for per-group weight scaling; ignored otherwise. If empty or 0, defaults to K. Must be even; odd values fall back to per-channel.)
- `weight_scale_dt` (Data type for the weight scale tensor, e.g., `f32` or `bf16`; defaults to `f32`)
- `warmup_iters` (optional)
- `src_dynamic_quant` (optional; `true`/`false` or `1`/`0`. Enables dynamic source quantization on the LOWOHA path. Defaults to `false`.)
- `src_scale_granularity` (optional; `per-tensor` / `per-token` / `per-group`. Defaults to `per-tensor`.)
- `src_group_size` (optional; K-direction group size for `per-group`. Falls back to per-token if `K % src_group_size != 0`. Defaults to `0`.)
- `src_scale_dt` (optional; data type of the source scale tensor, `f32` or `bf16`. Defaults to `f32`.)

**Example usage:**
```sh
./install/benchdnn/bin/benchdnn --op=matmul --input_file=inputs.txt
```

**Example input file (`inputs.txt`):**

- Single-layer matmul:
  ```
  128, 9216, 4096, 1, f32:f32:f32, true, f32, relu, , aocl_dlp_blocked, false, false, false, 1.0, 0.0, per-channel, , f32, 30
  128, 9216, 4096, 100, bf16:s4:bf16, true, f32, binary_add:relu, f32, aocl_dlp_blocked, true, false, false, 2.0, 1.0, per-group, 256, bf16, 30
  ```
- Multi-layer (pipeline) matmul:
  ```
  768, 3072, 512:256, 100, f32:f32:f32, true, f32, gelu_erf, , aocl_dlp_blocked, true, false, false, 1.0, 0.0, per-channel, , f32, 30
  4096, 768, 256:3072:512, 100, bf16:s4:f32, true, f32, gelu_erf, , aocl_dlp_blocked, true, false, false, 1.5, 0.0, per-group, 128, f32, 30
  ```
- INT8 dynamic source quantization (W8A8, symmetric):
  ```
  # Per-token activation scales, bf16 src, s8 weights
  4096, 4096, 4096, 100, bf16:s8:bf16, false, f32, , , aocl_dlp, true, false, false, 1.0, 0.0, per-channel, , f32, 30, true, per-token, 0, f32

  # Per-group activation scales (group of 128 along K), bf16 scale dtype
  4096, 4096, 4096, 100, bf16:s8:bf16, false, f32, , , aocl_dlp, true, false, false, 1.0, 0.0, per-channel, , f32, 30, true, per-group, 128, bf16
  ```
- Batched matmul (BMM):
  ```
  100, 100, 3456, 512, 100, f32:f32:f32, true, f32, , , aocl_dlp, true, false, false, 1.0, 0.0, , , f32, 20
  ```
  > **Note:** For BMM, ensure you specify `--ndims=3` on the command line and provide `bs` in the input file.

---

### 2. Model File (`--input_model_file`)
Provide a model file with the following parameters:
- `modelname` (Name of the model)
- `bs` (Batch Size) *(required for BMM, i.e., when `--ndims=3`)*
- `m` (Rows in src) *(optional; can be specified in the file or via the `--m` command-line option)*
- `k` (Columns in src / rows in weights)
- `n` (Columns in weights)
- `postops` (Post-operations)
- `bias` (true/false)

Other options (e.g., `iters`, `dt`, etc.) can be provided via command-line arguments.

**Example usage:**
```sh
./install/benchdnn/bin/benchdnn --op=matmul --input_model_file=../benchdnn/input/matmul/pytorch_hugging_face_bmm.txt --iters=100 --sdt=f32 --ddt=f32 --wdt=f32 --bias_dt=f32 --kernel_name=aocl_dlp --isTransA=false --isTransB=false --warmup_iters=100
```

```sh
./install/benchdnn/bin/benchdnn --op=matmul --input_model_file=../benchdnn/input/matmul/recsys.txt --m=256 --iters=100 --sdt=f32 --ddt=f32 --wdt=f32 --bias_dt=f32 --kernel_name=aocl_dlp --isTransA=false --isTransB=false --warmup_iters=100
```

---

### 3. Command-Line Arguments
All configuration parameters can be provided directly via command-line options.

**Example usage:**
```sh
./install/benchdnn/bin/benchdnn --op=matmul --bs=128 --m=9216 --k=4096 --n=512 --iters=100 --sdt=f32 --ddt=f32 --wdt=f32 --bias=true --bias_dt=f32 --post_ops=relu --post_op_dt=f32 --kernel_name=aocl_dlp --is_weights_const=true --isTransA=false --isTransB=false --alpha=1.0 --beta=0.0 --weight_scale_granularity=per-group --weight_group_size=256 --weight_scale_dt=bf16 --warmup_iters=30 --ndims=3
```
> **Note:** For BMM benchmarking, always specify `--ndims=3` and provide `bs`.

**Dynamic source quantization (W8A8 and W4A8, symmetric)** can be enabled with these additional flags (LOWOHA, 2D only):

- `--dynamic_quant=true|false`
- `--src_scale_granularity=per-tensor|per-token|per-group`
- `--src_group_size=<int>` (only used with `per-group`; falls back to per-token if K is not divisible).
  Source and weight group sizes are kept in sync only for per-group source scales:
  per-token source scales keep `src_group_size=0`. If both group sizes are given
  for per-group source scales, they must match.
- `--src_scale_dt=f32|bf16`

```sh
# Per-token W8A8
./install/benchdnn/bin/benchdnn --op=matmul --m=4096 --k=4096 --n=4096 --iters=100 \
  --sdt=bf16 --wdt=s8 --ddt=bf16 --kernel_name=aocl_dlp \
  --dynamic_quant=true --src_scale_granularity=per-token --src_scale_dt=f32

# Per-group W8A8 (K=4096, group=128 -> 32 groups along K)
./install/benchdnn/bin/benchdnn --op=matmul --m=4096 --k=4096 --n=4096 --iters=100 \
  --sdt=bf16 --wdt=s8 --ddt=bf16 --kernel_name=aocl_dlp \
  --dynamic_quant=true --src_scale_granularity=per-group --src_group_size=128 --src_scale_dt=bf16

# Per-token W4A8 (dynamic bf16 activations + symmetric s4 weights)
./install/benchdnn/bin/benchdnn --op=matmul --m=128 --k=4096 --n=6144 --iters=100 \
  --sdt=bf16 --wdt=s4 --ddt=bf16 --kernel_name=aocl_dlp_blocked \
  --weight_scale_granularity=per-group --weight_group_size=4096 --weight_scale_dt=bf16 \
  --dynamic_quant=true --src_scale_granularity=per-token --src_scale_dt=bf16
```

Constraints:
- LOWOHA path only (`--lowoha=true`, the default).
- 2D only (`--ndims=2`); BMM and grp_matmul are not supported in this mode.
- W8A8: `src` must be `bf16` or `f32`; `wei` must be `s8`.
- W4A8: `src` and `dst` must be `bf16` or `f32`; `wei` must be `s4`; weight scales must be per-group `{G, N}` with `K/G` divisible by 4.
- Compute target is fixed to `s8` (symmetric).
- Source zero-points are not used.

---

### 4. Algorithm selection via environment variables

The matmul benchmark reads algorithm selection from environment variables. When set, these override the `kernel` (input file) or `--kernel_name` (command line) for the backend used at runtime.

If the variable is unset, algorithm selection falls back to the `kernel` / `--kernel_name` from the input file or command line.

**Example usage:**
```sh
export ZENDNNL_MATMUL_ALGO=4
./install/benchdnn/bin/benchdnn --op=matmul --m=9216 --k=4096 --n=512 --iters=100 --sdt=f32 --ddt=f32 --wdt=f32
export ZENDNNL_BMM_ALGO=auto
./install/benchdnn/bin/benchdnn --op=matmul --ndims=3 --input_file=bmm_inputs.txt
```

---

### 5. Cache mode

Use `--cache_mode=<value>` on the command line. The value is case-insensitive and must be one of `cold`, `warm`, or `hot`. If omitted, the default is `hot`.

The three modes differ in where a timed call finds its operands. In a model, a matmul's weights were last read a whole forward pass ago and have been pushed out of every cache by the other layers' weights (once the model's weights exceed the caches). Its source was written by the previous op, and the ops that ran since the previous matmul (attention, norms, activations, the framework) filled the caches with their own data, so the call finds neither its source and output nor the library's own buffers cached. Every mode keeps the operands' pages mapped and the weights packed before timing (BenchDNN prepacks them by default, see [Prepacked weights](#prepacked-weights---weights_prepack)), as a model that has already run once does, so no page faults and no packing are timed.

| Mode | Source and output | Weights (and their scales) | Before each timed call | Stands for |
|------|-------------------|----------------------------|------------------------|------------|
| `hot` (default) | cached | cached: one weight set | nothing | the compute ceiling of a kernel; a layer whose weights stay cached between uses |
| `warm` | from memory | from memory: three weight sets in rotation | the operands and the weight set the call reads flushed by address, every cache swept | a model's layer |
| `cold` | from memory (in a pipeline, the first layer's source; later layers read the previous layer's output from cache) | from memory, one weight set | every operand flushed by address, every cache swept (once per iteration) | a flushed call that re-reads the same weights |

- **`hot`**: one weight set, no flush. For shapes whose weights fit in cache this is faster than any model will be, and for memory-bound shapes (decode) it is far from a model, which never finds its weights cached.
- **`warm`**: before each timed call, outside the timer and outside the `--perf-counters` window:
  1. the call's operands (source, output, bias, binary post-op tensors) and the weight set it reads (the prepacked buffer, scales and zero points) are evicted by address with `clflush`;
  2. every team thread reads twice its share of the caches it sits behind: its core's L1d, its share of the L2, and its share of the L3 among the team threads on that L3.

  The call then reads its weights from a pool of three weight sets used in turn. The sets are copies of the first set (the factory fills every tensor from the same seed, so a copy is identical), each packed into its own buffer, and each runs twice outside the timed region, so no first-use work is timed. In a multi-layer pipeline the flush and the reads come before every layer's call. The process prints the topology the reads use in a `[CACHE]` line (every matmul run prints it): the CPUs of the affinity mask, their L3 and L2 caches read from sysfs, the cores that share one L3 on the machine, and the highest clock (`cpuinfo_max_freq`). `scripts/analyze_benchmark.py` takes its cache sizes, cores per L3 and clock from that line.
- **`cold`**: before each timed iteration every operand BenchDNN owns (source, prepacked weights, output, bias, scales, zero points, binary post-op tensors) is evicted by address with `clflush`, which holds whatever the allocator did, and then every team thread reads twice its share of the caches, which pushes out what BenchDNN cannot address (the library's per-call buffers). The reads leave clean lines, so the timed call does not pay for write-backs of the flush. The flush is outside the timer and outside the `--perf-counters` window. With prepacked weights the flush reaches every weight byte the call reads, so a cold call brings its weights from memory as a warm call does. With raw weights (`--weights_prepack=false`) the call reads the library's packed copy, which only the reads reach, and an L3 whose replacement policy keeps lines that are read again and again keeps part of that copy, so raw `cold` is faster than `warm`, and than a model, on memory-bound shapes.

Each CSV and console result row carries its cache mode, and the median, fastest, 90th-percentile and standard deviation of one iteration, before the total and average times; the printed summary line carries the cache mode and the median before the total. Prefer the median: an iteration preempted by other work moves the average, not the median.

#### Why warm is built this way

- **Flush the operands and the weights, then sweep the caches.** Between two of a model's matmuls the other ops run; their data replaces what the previous call left, including the library's per-call buffers (a dynamically quantized source, packing buffers). Back-to-back calls with nothing in between would find all of that cached and run faster than in a model. The flush covers what BenchDNN can address, which with prepacked weights is every weight byte; the sweep covers the rest. Sweeping only the cores' private caches is not enough: the library's buffers then stay in the L3.
- **Rotate the weights as well.** An L3 that keeps lines read again and again keeps part of a weight set that every call re-reads through a sweep (this is why raw `cold` is fast). The flush of a prepacked set already evicts it; with the sets in turn, no set is read by consecutive calls either, so the result does not depend on the L3's replacement policy or on whether the weights are prepacked.
- **Three sets, whatever the size.** Once every call starts from swept caches, the pool size does not change what the call finds cached, so the pool does not grow with the caches or shrink with the weights. A larger pool only costs memory and adds weights for the library to look up: the native weight cache memoizes a bounded number of layouts per thread, and a pool of small weights past that takes a slower lookup on every call. `--num_weight_buffers` overrides the count.
- **Outside the timer and the counters, before every call.** The flush and the reads stand for other ops' work, not the call's, so they are neither timed nor counted.
- **Freed memory stays mapped** (all modes; see the [README](../README.md#allocator)). A loop of identical calls would otherwise fault the library's per-call buffers in on every call, which a model does not.

#### Warm and the roofline

A warm call starts with nothing of its working set cached, so each of its compulsory bytes (source, weights, output, once each) comes from DRAM, and whatever the kernel reuses within the call then comes from its caches. Its bound is therefore the larger of its FLOPs over the compute ceiling and its compulsory bytes over the DRAM bandwidth, for any size:

- memory-bound shapes (small M: decode) approach the DRAM roofline;
- compute-bound shapes (large M: prefill) approach the compute roofline;
- shapes between the two take whichever of the two is larger.

A kernel that falls short of that bound loses time inside the call: re-reading more than its caches serve (an L2 or L3 bandwidth limit, which `--perf-counters=mem` shows as fills from the L3 or DRAM beyond the compulsory bytes), or computing below the ceiling. `scripts/analyze_benchmark.py` and the op perf utility's `report` price warm and cold rows this way. A raw-weight cold row can read above that bound on memory-bound shapes: the L3 keeps part of the library's copy of the weight set cold re-reads.

#### Prepacked weights (`--weights_prepack`)

By default (`--weights_prepack=true`) the LOWOHA driver packs every constant 2D weight with the reorder prepack (`weight_prepack_size`, then `reorder_direct` with `is_prepack`) into a buffer BenchDNN owns, and calls `matmul_direct` with `mem_format_b = 'r'`, the same `reorder_format` tag, the layout's format-directed reader (`native_brgemm_blocked` or `aocl_dlp_blocked`) and `weight_cache_type = 0`. The kernel reads that buffer where it lies (the profile line says `weight_cache=prepacked`): the library looks nothing up, packs, converts or caches nothing, and keeps no copy. All three modes use it.

- **Why.** With raw weights the kernel reads the copy the library packs into its weight cache, which has no address BenchDNN can flush, so only the sweep reaches it, and a copy read every call partly survives a sweep in the L3. A prepacked buffer is flushed by address like every other operand, so `clflush` reaches every weight byte and the sweep is left with the library's per-call buffers and other data. It is also how zentorch passes its weights, and it takes the weight cache's lookups and capacity out of warm.
- **Layout.** The tag follows the call's kernel: `any`, which follows `ZENDNNL_MATMUL_ALGO` (native BRGEMM under `3`); AOCL-DLP for a row whose kernel is `aocl_dlp_blocked` and for weight-only S4 / U4, which only AOCL-DLP runs, so the library never derives a copy of its own. The prepack's source type is the one the kernel multiplies with: the weight's own type for F32 / BF16 / F16 weights, S8 (U8 with a source zero point) after dynamic quantization, the source type of a static INT8 call. The symmetric group follows the weight scale's shape: `{G, N}` gives K / G, `{1, N}` gives K.
- **Checked.** A prepack must match its call exactly, or the result is silently wrong. Each layer's prepack is checked once, before timing: the same call runs on the raw weights (without the weight cache, so the library keeps nothing and does not rewrite them) and on the prepacked buffer, and the outputs must agree within the rounding of their type: no NaN, matching infinities, no element far outside the bound and at most one in a thousand slightly outside it. A raw call that leaves its output unchanged proves nothing and keeps the layer on raw weights. A prepack that is refused or disagrees is followed by the next candidate (AOCL-DLP, then group 0), and a layer none matches runs on its raw weights with a warning. In a pipeline each layer is checked on the previous layer's real output, and every output is put back as created before warm-up.
- **Reported.** Each configuration prints a `[WEIGHTS]` line per layer: the layout, source type and group it runs on, or why it runs on raw weights.
- **Raw weights.** Non-constant weights, batched calls, kernels that read raw weights (`onednn`, `onednn_blocked`, `aocl_dlp`, `batched_sgemm`, `reference`, `auto_tuner`, `dynamic_dispatch`), weight types without a prepack, and `--weights_prepack=false`.
- **Limits.** Each warm weight set holds its raw and its packed weights.

#### `--num_weight_buffers` (warm mode only)

Use `--num_weight_buffers=<n>` with `--cache_mode=warm` to set the number of weight sets (default three). In `cold` and `hot` modes this option has no effect. When a layer runs on raw weights (LOWOHA, constant weights), persistent weight caching must be enabled and `ZENDNNL_LRU_CACHE_CAPACITY` must hold at least `num_weight_buffers * number_of_layers` entries; incompatible settings are rejected before warmup so timed iterations cannot repack or consume an evicted in-place weight. Prepacked weights need neither. The pool is capped at what fits in a quarter of the available memory (`MemAvailable`, bounded by what the process's cgroup still allows; each set holds its raw weights and a packed copy), with a warning when that leaves fewer sets.

**Example usage:**
```sh
./install/benchdnn/bin/benchdnn --op=matmul --m=9216 --k=4096 --n=512 --iters=100 --cache_mode=cold --sdt=f32 --ddt=f32 --wdt=f32
./install/benchdnn/bin/benchdnn --op=matmul --ndims=3 --input_file=bmm_inputs.txt --cache_mode=warm
./install/benchdnn/bin/benchdnn --op=matmul --m=1 --k=4096 --n=14336 --iters=200 --cache_mode=warm --sdt=bf16 --ddt=bf16 --wdt=bf16
```

#### Which mode to use

- Optimizing for a model, or predicting its matmul time: use `warm`, and check it against the model with the replay below. Warm assumes the model's weights exceed the caches; for a model whose weights fit in them, `hot` is the closer bound.
- Comparing kernels' compute: `hot` on compute-bound shapes (large M). On such shapes all three modes are close.
- Memory-bound shapes (decode, M up to 32): `hot` is far from a model; use `warm`.

#### Model replay: checking a mode against a real model

`scripts/benchdnn_model_replay.py` turns a model run into a BenchDNN workload and measures how well each mode predicts it:

```sh
# 1. Run the model with the per-call profiler (one "LOWOHA matmul_direct:" line per call)
ZENDNNL_ENABLE_PROFILER=1 ZENDNNL_PROFILE_LOG_LEVEL=4 <model command> > model.log 2>&1
# 2. Call classes and a replay input file (the model's weight footprint is printed)
python3 scripts/benchdnn_model_replay.py extract model.log -o replay/
# 3. Replay hot, warm and cold with the model's thread count, CPU binding and allocator
BENCHDNN_BIN=./build/benchdnn/benchdnn replay/replay.sh
# 4. The error of each mode, per call class and by phase (decode, mid, prefill)
python3 scripts/benchdnn_model_replay.py compare replay/model_calls.csv replay/bench_*.txt
```

The comparison only means something if the model and the replay run under the same conditions:

- The matmul threads run alone on their cores. A serving framework's other threads (the engine loop, the frontend, tokenization) must not share those cores: one preempted thread stalls every parallel region at its barrier, which slows the model's matmuls in every phase and has nothing to do with caches. With vLLM, set `VLLM_CPU_OMP_THREADS_BIND` to the matmul cores and start the process on those cores plus spare ones, the matmul cores first (vLLM binds memory to the NUMA node of the first CPU it may run on), for example `numactl --physcpubind=<node cores>,<spare cores> --membind=<node>`.
- Memory is local to the matmul cores, in the model and in the replay.
- Nothing else heavy runs on the same socket while either is measured. Cores of one socket share a power budget, so a busy neighbour lowers the clock and slows compute-bound calls.

A call that `matmul_direct` hands to the grouped path logs `kernel=group_matmul`. BenchDNN cannot name that kernel, so the replay row names the kernel `none`, which lets the library route it the same way.

Classes a BenchDNN row cannot express are listed in `model_calls.csv` but not replayed: batched calls, gated activations, strided operands (leading dimensions other than dense ones), and clip or binary post-ops (the profile line logs neither clip's bounds nor a binary operand's shape). `compare` lists every class it could not compare, with the reason and its share of the model's matmul time.

`model_calls.csv` also reports each class's median reuse distance: the bytes of other weights read between two uses of one weight. Compared with the `[CACHE]` total it says whether that layer's weights could still be cached when it runs again.

---

### 6. In-binary sweep (`--sweep`)

Expand a compact input file across **M**, **dtype/quant**, and optionally **cache mode** inside one benchdnn process. Useful with the shape files in `input/matmul/benchmark_sweep/`.

See **[matmul_sweep.md](matmul_sweep.md)** for flags, dtype catalog, M defaults, shell-wrapper usage, and coverage notes.

Quick example:

```sh
./build/benchdnn/benchdnn --op=matmul --lowoha=true \
  --sweep=true --m_sweep=1:128:512 --dtype_sweep=all \
  --input_file=benchdnn/input/matmul/benchmark_sweep/llm_matmul_shapes.txt
```

---

## Output

The benchmark prints the following for each input:
- Total execution time
- Achieved GFLOPS for matmul operator
- Detailed timing statistics for all iterations of each input, including:
  - Context creation time
  - Operator creation time
  - Operator execution time

Output is printed to the console and also saved to a CSV file named `timings_<current timestamp>.csv` in the `build` directory.

### Example (batched matmul, console/CSV)
```
BS  M     K    N    Iters  Data_type    Bias_Enabled  Bias_dt  PostOp  PostOp_dt  Kernel_Name  isWeightsConst  isTransA  isTransB  Alpha     Beta      Weight_Scale_Granularity  Weight_Group_Size  Weight_Scale_dt  Warmup_iters  Total_time(ms, all iters)  Avg_time(ms)  GFLOPS  Ctx_Creation(ms_%)  Op_Creation(ms_%)  Op_Execution(ms_%)  
2   1024  256  512  10     f32:f32:f32  1             f32      relu             aocl_dlp     1               0         0         1.000000  0.000000  group                       256                 bf16            30            220.46                     22.05         24.35   0.05 (0.02 %)       0.02 (0.01 %)      220.39 (99.97 %)
```