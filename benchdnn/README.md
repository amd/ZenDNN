(Copyright (c) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.)

# Overview
`benchdnn` is a high-performance benchmarking utility purpose-built to rigorously assess the `efficiency` of Matmul, Reorder, Embedding Bag, Normalization, Group MatMul, Scaled Dot-Product Attention (SDPA) and Gated DeltaNet (GDN) operators within the `ZenDNN (Zen Deep Neural Network)` library. It plays a pivotal role in the ZenDNN ecosystem by enabling detailed performance analysis of deep learning primitives.

# Purpose and Audience
This tool is indispensable for a wide range of users, including `developers`, `researchers`, and `performance engineers`. Whether you're optimizing kernel implementations, experimenting with new data types, or evaluating the impact of various optimization strategies, `benchdnn` provides the precision and flexibility needed to make informed decisions.

# Flexible Configuration
Designed with adaptability in mind, `benchdnn` supports a broad spectrum of configurable parameters. Users can specify matrix dimensions, data types, post-operations (such as activation functions or element-wise operations), and kernel backends. These configurations can be supplied either through intuitive command-line arguments or structured input files, making the tool suitable for both quick tests and large-scale automated benchmarking.

# Extensibility for Innovation
One of the core strengths of `benchdnn` is its extensible architecture. New operators, data types, and post-processing functions can be seamlessly integrated into the framework. This makes it an ideal platform for ongoing development, experimentation, and validation of emerging features within ZenDNN.

# Precision in Performance Measurement
Accuracy is at the heart of `benchdnn`'s design. To ensure that performance metrics reflect real-world behavior, the tool incorporates several advanced features:
- Warmup iterations to eliminate cold-start anomalies.
- Runtime cache behavior via `--cache_mode` (cold, warm for matmul, or hot) to match the scenario under test.
- Detailed timing breakdowns, including:
  - Context creation
  - Operator setup
  - Execution time

These capabilities help isolate performance bottlenecks and provide a reliable foundation for performance tuning and regression analysis

## Supported Features Overview

| Feature              | Supported Values                        |
|----------------------|----------------------------------------|
| Operators            | matmul, reorder, embag, normalization, grp_matmul, sdpa, gdn, conv |
| Multi-layer Matmul   | Supported                               |
| Data Types           | Floating-point: `f32` and `bf16` across all operators; `f16` on reorder (src dtype + dequant dst), normalization (src/dst pairs + gamma/beta), and SDPA (Q/K/V). The `__m512h` FP16-FMA paths in reorder/normalization, and SDPA's `f16` Q/K/V, require AVX512-FP16. Integer / quantized: `s8`, `u8`, `s4` on the matmul / reorder / embag paths; `u8` / `s8` inputs with `s8` filters on conv. See each operator's doc for the exact per-op support matrix. |
| Timing Modes         | end-to-end, detailed timing breakdowns  |
| Cache Modes          | `hot`, `cold`; matmul also `warm` (`--cache_mode`, default `hot`; `cold` for gdn) |
| Warmup Iterations    | Supported (configurable)                |
| Batched Matmul (BMM) | Supported (via 'bs' field and --ndims=3)         |
| HW Perf Counters     | matmul, grp_matmul (`--perf-counters[=cache|tlb|stalls]`, AMD Zen 4 / Zen 5 only) |

## Flow Diagram

Below is a high-level flow diagram illustrating the benchmarking process:

<img src="./images/BenchDNNFlow_diagram.png" alt="BenchDNN Flow Diagram" width="700"/>

### Benchmark Workflow Diagram

#### Cache mode (runtime)
Cache behavior is selected at run time with `--cache_mode=<value>`. Values are case-insensitive; default is `hot`.

- **`hot`**: No flush between timed iterations: operands stay cached, as far as they fit (the compute-bound ceiling).
- **`cold`**: Before each timed iteration, empty the caches of every core in the OpenMP team (each thread reads twice its share of the L2 and L3 it sits behind), outside the timer and the perf counters. Matmul also evicts its operands by address first, so nothing the call touches is cached (the memory-bound floor).
- **`warm`** (matmul only): Each call finds the state a model's matmul finds: before each call, outside the timer and the perf counters, its operands and the weight set it reads are evicted by address and every team thread sweeps its share of the caches, as the other ops a model runs between two matmuls do, and the call reads its weights from one of three weight sets used in turn. Every compulsory byte then comes from DRAM, for any problem size. See [matmul](doc/matmul.md#5-cache-mode) for which mode to use and for checking a mode against a real model.

Matmul (LOWOHA) prepacks constant weights into buffers BenchDNN owns by default (`--weights_prepack=true`), so the flushes reach every weight byte the call reads; see [matmul](doc/matmul.md#prepacked-weights---weights_prepack).

Matmul supports `cold`, `warm`, and `hot`. All other operators (reorder, embag, normalization, grp_matmul, sdpa, gdn, conv) support `cold` and `hot`; passing `--cache_mode=warm` with any non-matmul `--op` is rejected by `main()`. GDN defaults to `cold` when `--cache_mode` is not given, because back-to-back calls would keep its state pools in cache (see [gdn](doc/gdn.md)). Operator-specific examples are in the linked operator documentation.

#### Allocator
The library allocates some buffers inside a call (a dynamically quantized matmul source, for one) and frees them before it returns. In a model the other live allocations keep such a block in use, so the next call gets it back already mapped; in a loop of identical calls, an allocator that hands freed memory back to the system would make every call fault the block in again. BenchDNN therefore keeps freed memory mapped for the life of the process: at start-up it tells glibc never to trim its heap or map a block on its own (a block a worker thread asks for beyond its arena's heap limit is still mapped), and a preloaded jemalloc never to purge. Other allocators keep their own settings (for gperftools tcmalloc, set `TCMALLOC_RELEASE_RATE=0` to match).

#### Timing Mode Selection
The timing mode is controlled by the macro `MEASURE_INDIVIDUAL_TIMINGS` defined in `benchdnn.hpp`:

- If `MEASURE_INDIVIDUAL_TIMINGS` is set to `1`, individual timings for each operation (context creation, operator creation, operator execution, other operations) are recorded.
- If `MEASURE_INDIVIDUAL_TIMINGS` is set to `0`, only end-to-end timings are recorded.

Set this macro according to your benchmarking needs before building the project.

Below is a workflow diagram showing the main steps in the benchmarking process:


<img src="./images/Benchmark_workflow.png" alt="Benchmark Workflow" width="450" height="450"/>

#### Benchmark Workflow Overview

The flow is split into two main sections:

**1. Individual Timings**
  - Each operation is timed separately using distinct timers:
    - T1: Context Creation
    - T2: Operator Creation
    - T3: Operator Execution
    - T4: Other Operations
  - If `--cache_mode=cold` is set, the CPU cache is flushed before each timed operation where supported.

**2. End-to-End Timings**
  - All operations are timed together using a single timer:
    - T: Measures the total time for Context Creation + Operator Creation + Operator Execution + Other Operations.
  - Cache flushing also occurs here if `--cache_mode=cold` is set.



## Features
- **Operator Selection via Command-Line**: Use `--op=<operator>` to specify the operation to benchmark (e.g., `--op=matmul`, `--op=reorder`, `--op=embag`, `--op=normalization`, `--op=grp_matmul`, `--op=sdpa`, `--op=gdn`, `--op=conv`).
- **Flexible Input File**: Use `--input_file=<filename>` to provide a configuration file tailored to the selected operator.
- **Matmul Benchmarking**: Supports matrix multiplication benchmarks with options for single-layer, multi-layer, and batched matmul.
- **Reorder Benchmarking**: Supports tensor reorder benchmarks with configurable parameters.
- **Embag Benchmarking**: Supports embedding bag benchmarks with configurable parameters.
- **Normalization Benchmarking**: Supports layer_norm, batch_norm, rms_norm, fused_add_rms_norm, and fused_layer_norm_add benchmarks via the LOWOHA API with configurable shapes, data types, thread counts, and in-place operation (enabled by default).
- **SDPA Benchmarking**: Supports Scaled Dot-Product Attention (Flash Attention CPU backend) via the LOWOHA `sdpa_direct` API. Covers self-attention and cross-attention, causal and additive (2D / 4D) masks, `f32`, `bf16` and `f16` Q/K/V (the `f16` path requires AVX512-FP16), and the matching set of mask dtypes (`f32` for `f32`; `f32`/`bf16` for `bf16`; `f32`/`f16` for `f16`).
- **GDN Benchmarking**: Supports the Gated DeltaNet linear-attention core (Qwen3.5 / Qwen3.6 / Qwen3.8) via the LOWOHA `gdn_direct` API: one call per vLLM-style batch of decodes and prefills, `f32` / `bf16` / `f16` activations and SSM state (per line, or for every line with `--src_dt` / `--state_dt`), the kv and vk state layouts, the fused gated RMSNorm, and the recurrent or chunked prefill; timed with a cold cache by default.
- **Conv Benchmarking**: Supports 2D convolution (NHWC) via the LOWOHA `conv_direct` API on the native direct convolution, oneDNN or the reference: u8 inputs with s8 filters (u8, s8, f32 or bf16 outputs) and s8 inputs (s8 or u8 outputs), `bf16` and `f32`, fused ReLU and residual post-ops, pads per side, dilation, grouped and depthwise filters, and the native plan of each line untimed (`CONV_BENCH_PLAN_ONLY=1`); see [conv](doc/conv.md).
- **Multiple Data Types**: Floating-point `f32` and `bf16` across all operators; `f16` on reorder (src dtype + dequant dst), normalization (src/dst pairs + gamma/beta), and SDPA (Q/K/V). The `__m512h` FP16-FMA paths in reorder/normalization and SDPA's `f16` Q/K/V require AVX512-FP16. Integer / quantized paths (`s8`, `u8`, `s4`) on matmul, reorder, and embag, and `u8` / `s8` inputs with `s8` filters on conv. Per-operator support matrices are documented in the linked operator docs (e.g. matmul's `(src, wei, dst)` triplets, normalization's `src_dt:dst_dt` pairs, and SDPA's `(qkv_dt, mask_ndims, mask_dt)` table).
- **Detailed Timing**: Reports total time, GFLOPS, and detailed timing statistics (context creation, operator creation, execution), including percentage breakdowns for each stage (% of total time)
- **Warmup Iterations**: Optional warmup runs to stabilize measurements
- **Cache control**: `--cache_mode` selects hot, cold, or (matmul) warm behavior at run time
- **LOWOHA vs regular API**: `--lowoha=true|false` (or `1`/`0`); default is `true` for every operator. Matmul, reorder, and embag also accept `--lowoha=false` to run their regular (non-LOWOHA) path; normalization, grp_matmul, and sdpa are LOWOHA-only and reject `--lowoha=false`. See operator docs for input format differences when toggling.
- **HW Performance Counters** *(matmul, grp_matmul; AMD Zen 4 / Zen 5)*: `--perf-counters[=cache|tlb|stalls]` collects per-shape PMU counters via `perf_event_open()` and prints `[PERF]` / `[ARCH]` lines with derived L1/L2/L3 miss rates, prefetcher behaviour, L2 bandwidth, IPC, DTLB walks, or dispatch stalls.  See [doc/perf_counters.md](doc/perf_counters.md) for the full event tables and formulas.
- **Comprehensive Output**: Results are printed to the console and saved to a timestamped CSV file for easy analysis


## Build Instructions

From the ZenDNN root directory:

```sh
mkdir build && cd build
cmake .. -DZENDNNL_BUILD_BENCHDNN=ON
cmake --build .
```

## Running the Benchmark

To run a benchmark, specify the operator and input method as command-line arguments from the build directory. For example:

```sh
./install/benchdnn/bin/benchdnn --op=<operator> [--input_file=<file>] [command-line options] [--input_model_file=<model_file>] [--lowoha=true|false] [--cache_mode=cold|warm|hot]
```

- `<operator>`: Operator can be one of the following :
  - [matmul](doc/matmul.md)
  - [reorder](doc/reorder.md)
  - [embag](doc/embag.md)
  - [normalization](doc/normalization.md)
  - [grp_matmul](doc/grp_matmul.md)
  - [sdpa](doc/sdpa.md)
  - [gdn](doc/gdn.md)
  - [conv](doc/conv.md)
- `--input_file=<file>`: Path to a configuration file with one or more test cases.
- `--input_model_file=<model_file>`: (Optional) Path to a model file for model-based benchmarking.
- `[command-line options]`: Command-line arguments to specify all required parameters directly. These can be used in combination with model files.
- `--lowoha`: Select Low Overhead API paths where applicable (`true`/`false` or `1`/`0`; default `true`). See the operator doc for input file layout when toggling.
- `--cache_mode`: `cold`, `hot`, or (matmul only) `warm`; default `hot` (`cold` for gdn).
- `--weights_prepack`: (matmul, LOWOHA) prepack constant weights into BenchDNN-owned buffers (`true`, default) or pass raw weights (`false`).

The output CSV files (`timings_<timestamp>.csv`) are located in the `build` directory.

## Extending
- Add new post-operations or data types by updating enums and parsing logic in the utility and parser modules.
- Follow Doxygen-style documentation and project code style for contributions.

## Documentation & Diagrams
- All major source/header files and functions are documented with Doxygen-style comments.
- See the `benchdnn` directory for high-level and data flow diagrams (if provided).

## License

Licensed under the Apache License, Version 2.0. See the ZenDNN root directory for details.
