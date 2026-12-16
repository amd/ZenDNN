
(Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.)

# LowOHA Group MatMul Operator

## Overview

The **Group MatMul API** (`group_matmul_direct`) executes multiple independent matrix multiplications in a single call.  Each operation can have its own dimensions, data buffers, and parameters — the buffers do **not** need to be contiguous in memory.

It supports two execution modes:

- **Sequential (linear)**: Chained operations where the output of one layer feeds the next (multi-layer perceptrons, transformer FFN stacks).
- **Parallel**: Independent GEMMs run concurrently with CCD-aware thread scheduling.  Use cases include multi-head attention projections, parallel Q/K/V computation, and MoE (Mixture of Experts) expert layers.

An optional **MoE post-op** can be attached to the parallel path to fuse expert outputs into a single token-major result via weighted-reduce, avoiding a separate kernel launch.

An optional **gated activation post-op** can be attached to fuse gate+up projections: after the GEMM (which uses fused `[gate_W | up_W]` weights producing `N = 2*dim` output columns), the activation computes in-place `dst[:, 0:dim] = act(gate) * up`.  Supported activations: `silu_and_mul` (Mixtral, Llama, Qwen), `gelu_and_mul`, `swiglu_oai_mul` (interleaved layout).  Applied after GEMM and before the MoE weighted-reduce (if both are set).

An optional **fused MoE** parameter expresses the entire MoE block — Op1 (gate+up) → gated activation → Op2 (down_proj) — as a single API call.  In the current V1 implementation all `GRP_ALGO` values execute this path as two internal dispatches (Pass 1: Op1 + activation, Pass 2: Op2) behind the single-call interface.  Per-expert or per-M-tile deep fusion that keeps intermediate data hot in cache across all three operations is a future optimization.

Include `lowoha_operators/matmul/lowoha_matmul.hpp` (namespace `zendnnl::lowoha::matmul`).

### Key benefits

- Single API call for multiple independent GEMMs — lower function-call overhead
- Non-contiguous buffers: each operation has its own src, weight, bias, and dst pointers
- Sequential chaining **or** parallel execution in one API
- CCD-aware adaptive parallelization (auto-selects best strategy)
- N-tiling for large-N experts: up to 3.9× faster than sequential for Mixtral gate_proj
- Optional MoE weighted-reduce post-op (`moe_postop`, `nullptr` to disable)
- Optional gated activation post-op (`gated_act`) for fused gate+up projections (silu_and_mul, gelu_and_mul, swiglu_oai_mul)
- Optional single-call fused MoE interface (`fused_moe`) for Op1(gate+up) → activation → Op2(down_proj); internally tries the ALGO 2 M-tile pipeline or the ALGO 5 expert-parallel pipeline, and otherwise runs two passes
- Unified status: `status_t::success` only when everything succeeds

## API signature

```cpp
status_t group_matmul_direct(
  const std::vector<char> &layout,
  const std::vector<bool> &transA,
  const std::vector<bool> &transB,
  const std::vector<int> &M,
  const std::vector<int> &N,
  const std::vector<int> &K,
  const std::vector<float> &alpha,
  const std::vector<const void *> &src,
  const std::vector<int> &lda,
  const std::vector<const void *> &weight,
  const std::vector<int> &ldb,
  const std::vector<const void *> &bias,
  const std::vector<float> &beta,
  const std::vector<void *> &dst,
  const std::vector<int> &ldc,
  const std::vector<bool> &is_weights_const,
  std::vector<matmul_params> &params,
  const group_matmul_moe_postop_params *moe_postop = nullptr,
  const grp_matmul_gated_act_params *gated_act = nullptr,
  const grp_matmul_fused_moe_params *fused_moe = nullptr);
```

### Parameters

Per-op vectors must all have length `num_ops = M.size()`, except `src` whose length selects the execution mode.

| Parameter | Type | Description |
|-----------|------|-------------|
| `layout` | `vector<char>` | `'r'`/`'R'` row-major or `'c'` column-major per op; tiled algos (2/3) require row-major |
| `transA` | `vector<bool>` | Transpose A per op |
| `transB` | `vector<bool>` | Transpose B (weights) per op |
| `M` | `vector<int>` | Rows of A / C per op |
| `N` | `vector<int>` | Columns of B / C per op |
| `K` | `vector<int>` | Inner dimension per op |
| `alpha` | `vector<float>` | Scale for A×B per op |
| `src` | `vector<const void*>` | A pointers; **length selects mode** |
| `lda` | `vector<int>` | Leading dimension of A |
| `weight` | `vector<const void*>` | B (weight) pointers |
| `ldb` | `vector<int>` | Leading dimension of B |
| `bias` | `vector<const void*>` | Bias per op (`nullptr` allowed) |
| `beta` | `vector<float>` | Scale for C accumulation |
| `dst` | `vector<void*>` | C pointers |
| `ldc` | `vector<int>` | Leading dimension of C |
| `is_weights_const` | `vector<bool>` | Weight-caching hint per op. `true` covers the weight's attached quantization metadata (for example W4A8 per-group scales) as well as its data bytes; clear the grouped-matmul caches before recycling either storage. |
| `params` | `vector<matmul_params>&` | dtypes, threads, post-ops (not the `sum` post-op: an operation with one returns `status_t::unimplemented`, dst untouched), plus the optional `active_matmul / total_matmul` prepack-extras hint (see [Framework prepack-extras contract](#framework-prepack-extras-contract)) |
| `moe_postop` | `const group_matmul_moe_postop_params*` | Optional MoE post-op; **`nullptr`** disables (default) |
| `gated_act` | `const grp_matmul_gated_act_params*` | Optional gated activation; **`nullptr`** disables (default). Requires N even, dst dtype f32/bf16/f16. Applied after GEMM, before `moe_postop`. |
| `fused_moe` | `const grp_matmul_fused_moe_params*` | Optional fused MoE: Op1(gate+up) → activation → Op2(down_proj) in one call; **`nullptr`** disables (default). See [Fused MoE](#fused-moe-op1--activation--op2). |

### Return value

- `status_t::success` — all operations (and optional MoE post-op) completed
- `status_t::failure` — validation or kernel failure

## Execution modes

| Condition | Mode | Description |
|-----------|------|-------------|
| `src.size() == 1` | Sequential | Chain: `dst[i-1]` feeds op `i` |
| `src.size() == num_ops` (`> 1`) | Parallel | Independent GEMMs + optional MoE post-op |

`src.size()` must be exactly `1` (sequential) or `num_ops` (parallel); any other size is rejected up front with `status_t::failure`.

## Whole-call selection (`ZENDNNL_GRP_MATMUL_ALGO`)

| ALGO | Name | Strategy | OMP nesting |
|------|------|----------|-------------|
| **0** | Auto | Selects 1, 2, or 3 based on expert count, M, and N | — |
| **1** | Sequential | Experts serial, each GEMM uses all threads. Default for ≤4 experts and large K×N. | None |
| **2** | Adaptive tile | Per-expert M-tile or N-tile decision. No nested OMP — framework-safe. | Flat |
| **3** | N-tile | Pure N-tiling with decode-optimized sequential regime. Up to 3.9× for Mixtral. | Flat |
| **4** | N-tile flat-parallel MoE | `routed_fused_moe_direct` calls and grouped calls (every `group_matmul_direct` call but a sequential chain), of DA8W8, W4A8, BF16 or FP16 experts, on N-tile flat parallel's own packs and kernels (see [Routed fused-MoE direct API](#routed-fused-moe-direct-api)). Requested by a global 4 for each phase whose setting is unset, or by a phase setting of 4; a call it cannot serve fails, and the other phase's calls run as under AUTO. | Flat |
| **5** | Per-expert | Parallel-for over experts, 1 thread each. Best when experts ≥ threads. | Flat |
| **6** | Multilevel | CCD-aware nested OMP. Multi-CCD for large M, round-based for small M. | Nested |

### Auto-select decision tree (ALGO=0)

Auto-select classifies each call by its largest per-expert M into a **decode** or **prompt** phase, then routes to a per-phase default, with a couple of structural guards on top:

```
n_tile_safe ALGO-3 MoE layer (bf16/f16/int8/w4a8, ≥ 2 experts), phase unset → ALGO 3 (N-tile)
num_threads ≤ 1  OR  num_ops == 0      → ALGO 1 (sequential)
num_ops > 256                          → ALGO 1 (N-tile planner capacity ceiling)
max_M ≤ 64   (decode phase)            → ZENDNNL_GRP_MATMUL_AUTO_DECODE_ALGO  (default 3, N-tile)
max_M > 64   (prompt phase)            → ALGO 1 when the prompt setting is unpinned
```

A layer of at least two experts whose every active expert is BF16 or FP16 (matching source and weight dtype, not AOCL-prepacked) or a symmetric DQ-INT8 / W4A8 expert the custom kernel and the prompt tile serve (dtypes listed in `ZENDNNL_GRP_MATMUL_MULTI_EXPERT_ALGO3`, default all; `bf16,f16` under an explicit `ZENDNNL_GRP_MATMUL_ALGO=0`), counting the declared `total_matmul` pool, runs both phases on ALGO 3 when ALGO 3 can serve the call (`n_tile_safe`): the custom kernel serves prompt and decode from one family-specific pack, and ALGO 3 runs a call with more than 256 experts as consecutive slices of at most 256 experts. Every other call -- any other dtype, and a single expert of any dtype such as a routed `matmul_direct` -- takes the per-phase defaults and guards above.

Each phase knob accepts `{0,1,2,3,4,5,6}`. Values `{1,2,3,5,6}` pin that generic ALGO for the phase; `0` defers to the legacy 3-rule cascade. Value `4` requests N-tile flat parallel for that phase's routed MoE calls and its grouped calls, of one operation or more. **The phase knob outranks `ZENDNNL_GRP_MATMUL_ALGO`** whatever the global is set to; the global only governs the phase whose knob is unset. For a sequential chain, which N-tile flat parallel does not take, a `4` behaves as the inherited default—not as an explicit generic pin—so default-policy refinements still run.

```
num_ops ≥ num_threads                  → ALGO 3 (N-tile)
num_ops ≤ 8                            → ALGO 1 (sequential)
prompt (max_M > 64)                    → ALGO 1 (sequential)
decode (max_M ≤ 64)                    → ALGO 3 (N-tile)
```

**Safety clamps:** ALGO 2 requires `m_tile_safe`; ALGO 3 requires `n_tile_safe`; either failure falls back to **ALGO 1**. When the prompt setting is unpinned (unset or `4`), an ALGO-3 MoE layer (BF16, FP16, symmetric DQ-INT8 or W4A8 experts the custom kernel serves; see `ZENDNNL_GRP_MATMUL_MULTI_EXPERT_ALGO3` in `docs/runtime_env.md`) runs ALGO 3 in both phases; every other multi-expert prompt selects ALGO 1. Decode defaults to ALGO 3. An explicitly set phase knob outranks `ZENDNNL_GRP_MATMUL_ALGO`; the global applies only when that phase knob is unset.

**MXFP4 and NVFP4 (`f4_e2m1`) calls** always run ALGO 3, the only scheduler that engages the custom kernel, and nothing clamps them: a pin to another scheduler (ALGO 1, 2, 5 or 6), a call ALGO 3 cannot slice, or one the custom kernel refuses fails with the reason instead of falling back (see MXFP4 in `lowoha_matmul_operator.md`). N-tile flat parallel has no MXFP4 or NVFP4 kernels: such a grouped call fails in a phase that requests it. The MXFP4 admission runs first, so a call it refuses fails with its status (`failure`, or `isa_unsupported` on a CPU without the kernels' instructions) whatever the phase requests, and one it admits fails with `unimplemented` (`unsupported_types`) in a phase that requests N-tile flat parallel.

Tiled algos (2/3) require row-major layout, uniform per-expert dtypes, and standard unpacked A and B (`mem_format_a=='n'`, `mem_format_b=='n'`, `pack_format_b==0`). ALGO 2 (M-tile) additionally supports the full quantization stack (WOQ, static W8A8, and dynamic INT8 with row-local src granularity — `{M, 1}` per-token or `{M, G}` per-group) and most post-ops; it rejects packed B, softmax/pooling, and dynamic-quant with non-row-local src granularity (per-tensor / per-column / per-channel). ALGO 3 (N-tile) supports dynamic or caller-prequantized INT8 when the source scale is row-local (`{M, 1}` per-token or `{M, G}` per-group) and the weight scale resolves the K axis (per-channel `{N}` / `{1, N}` or per-group `{G, N}`). `n_tile_supported` validates the pairing: per-token source works with per-channel or per-group weight scales, while per-group source requires a matching per-group weight scale. Per-group execution uses the AOCL per-tile path rather than the custom INT8 microkernel. Unsupported scale pairings, incompatible zero-points, pre-reordered weights, and unsupported buffer-bearing post-ops fall back safely. See the detailed quantization matrix and `n_tile_supported` for the exact boundaries. Rule 0.7 sends unpinned shape-rule prompts to ALGO 1; ALGO-3 MoE layers (BF16, FP16, symmetric DQ-INT8 or W4A8 experts the custom kernel serves) run ALGO 3 in both phases. Explicit ALGO 2/3 prompt pins remain subject to their safety clamps.

Set the whole-call mode via environment variable: `ZENDNNL_GRP_MATMUL_ALGO=0|1|2|3|4|5|6`.

## Framework prepack-extras contract

For MoE deployments where the framework holds **all** expert weights but only a routing-decided subset is firing on any given call, set two fields on `params[0]` (the dispatcher reads them from the first entry only):

| Field | Type | Meaning |
|---|---|---|
| `params[0].total_matmul` | `uint32_t` | Total expert slots whose weights are present in `weight[]`, `K[]`, `N[]`, `ldb[]`, `transB[]`, `is_weights_const[]`, `bias[]`.  `0` means "no prepack-extras tail" (the dispatcher resolves it to `active_matmul`). |
| `params[0].active_matmul` | `uint32_t` | Number of firing experts (`<= M.size()`).  These occupy the **first `active_matmul`** entries of every weight-side vector.  On the input side, only the **first `active_matmul`** entries are consumed from `M[]`, `src[]`, `lda[]`, `dst[]`, `ldc[]`, ... — see the two accepted sizing patterns below. |

When `active_matmul > 0` the dispatcher accepts weight-side vectors of size `>= active_matmul` (instead of requiring `== num_ops`).  Input-side vectors must satisfy `size >= active_matmul`; two layouts are both legitimate:

- **Compact (vLLM-style):** `M.size() == active_matmul`.  Input vectors carry only the firing experts.  Weight-side vectors carry `total_matmul` entries (firing experts in `[0, active_matmul)`, prepack-extras tail in `[active_matmul, total_matmul)`).
- **Padded (gtest-style):** `M.size() == total_matmul`.  Input vectors are sized to the full pool with `M[active_matmul..total_matmul) == 0` placeholders; the dispatcher skips the zero-M slots and computes only the first `active_matmul` GEMMs.

The library:

1. **Computes** only the first `active_matmul` GEMMs (zero-M placeholders in the padded form are no-ops).
2. **Pre-warms** the inner-kernel weight cache for **all** `total_matmul` slots ahead of time, so any expert that fires on a future call hits a warm cache (no on-the-fly reorder spike).

**MXFP4 (`f4_e2m1`).** An MXFP4 pack embeds the expert's `f8_e8m0` scales, so the warm can pack an idle expert only from that expert's own `params[i].quant_params.wei_scale` and, in a fused MoE, `fused_moe.down_scale[i]`. Size `params` and `down_scale` to `total_matmul`, each entry with its scales: the warm skips an expert without them, or with a descriptor other than `f8_e8m0` `{K/32, N}` (`skipped_invalid`), and that expert is packed the first time it fires. The warm's log line names the format (`[GRP_MATMUL.PREPACK.W4A8 WARM] fmt=mxfp4`). NVFP4 warms the same way from `f8_e4m3` `{K/16, N}` scales (`fmt=nvfp4`); its global stays out of the pack, so the warm does not need it.

Leave both fields at their default `0` to keep the legacy contract: `num_ops = M.size()`, all weight-side vectors must be exactly `num_ops` long, all of them fire.  The library still pre-warms the firing experts when `ZENDNNL_GRP_MATMUL_PREPACK=1` (default) — see [Environment variables](#environment-variables).

### Example (firing 4 of 8 experts)

```cpp
const int FIRING = 4, TOTAL = 8;

// Weight-side vectors carry all 8 experts; the first 4 are the
// "firing" ones the runtime expert-selection routed to this call,
// the last 4 are pre-pack extras whose weights are warmed but
// not computed.
std::vector<const void *> weight(TOTAL, /*...*/);
std::vector<int> K(TOTAL, /*...*/), N(TOTAL, /*...*/), ldb(TOTAL, /*...*/);
std::vector<bool> transB(TOTAL, false), is_weights_const(TOTAL, true);

// Input-side vectors only carry the firing 4 (M, src, dst, ldas, etc.):
std::vector<int> M(FIRING, /*...*/);
std::vector<const void *> src(FIRING, /*...*/);
std::vector<void *> dst(FIRING, /*...*/);
// ... lda, ldc, alpha, beta, layout, transA also of size FIRING ...

std::vector<matmul_params> params(FIRING);
params[0].active_matmul = FIRING;
params[0].total_matmul  = TOTAL;
// (Other params[i].active_matmul / total_matmul are unused.)

status_t st = group_matmul_direct(
    layout, transA, transB, M, N, K, alpha,
    src, lda, weight, ldb, bias, beta,
    dst, ldc, is_weights_const, params);
```

## Environment variables

User-facing knobs that affect `group_matmul_direct` behaviour.  All are read once and cached on first reference (including `ZENDNNL_GRP_MATMUL_ALGO`).  Set them before the first `group_matmul_direct` call; mid-process changes have no effect.

| Variable | Default | Effect |
|---|---|---|
| `ZENDNNL_GRP_MATMUL_ALGO` | `0` (auto) | Select group matmul execution. `0` = auto. `{1,2,3,5,6}` pin that generic scheduler for any phase whose per-phase knob is unset. `4` requests the N-tile flat-parallel MoE executor for `routed_fused_moe_direct` calls and grouped calls, of one operation or more, of both phases (see [Routed fused-MoE direct API](#routed-fused-moe-direct-api)); a sequential chain runs as under AUTO. An explicit phase knob outranks this global, so a phase `4` still requests N-tile flat parallel under a global generic pin, and a phase knob other than `4` overrides a global `4` for its phase. |
| `ZENDNNL_GRP_MATMUL_AUTO_DECODE_ALGO` | `3` | Forces the ALGO for the decode phase (`max active M <= 64`). Unset, an ALGO-3 MoE layer (BF16, FP16, symmetric DQ-INT8 or W4A8 experts the custom kernel serves; see `ZENDNNL_GRP_MATMUL_MULTI_EXPERT_ALGO3` in `docs/runtime_env.md`) selects ALGO 3. Outranks `ZENDNNL_GRP_MATMUL_ALGO`. `{1,2,3,5,6}` pin that scheduler; `0` selects the legacy cascade; `4` requests N-tile flat parallel for decode-shaped routed MoE calls and grouped calls, and leaves decode sequential chains on the decode default. A declined value inherits the decode default (ALGO 3); an n_tile_safe failure clamps ALGO 3 → **ALGO 1**. A `=5` pin is still subject to the ALGO 5 occupancy/dtype qualifier. |
| `ZENDNNL_GRP_MATMUL_AUTO_PROMPT_ALGO` | unset (ALGO 1 for shape-rule prompts) | Forces the ALGO for the prompt phase (`max active M > 64`) and outranks `ZENDNNL_GRP_MATMUL_ALGO`. When unpinned, an ALGO-3 MoE layer (BF16, FP16, symmetric DQ-INT8 or W4A8 experts the custom kernel serves; see `ZENDNNL_GRP_MATMUL_MULTI_EXPERT_ALGO3` in `docs/runtime_env.md`) selects ALGO 3; every other multi-expert prompt selects ALGO 1. `{1,2,3,5,6}` pin that scheduler with tile-safety clamps; `0` selects the legacy cascade; `4` requests N-tile flat parallel for prompt-shaped routed MoE calls and grouped calls, and leaves prompt sequential chains on the unpinned prompt policy; as an explicit setting it still outranks `ZENDNNL_GRP_MATMUL_ALGO`. A declined `5` redirects to ALGO 3, or ALGO 1 when not N-tile-safe. |
| `ZENDNNL_GRP_MATMUL_PREPACK` | `1` (ON) | Ahead-of-time weight prepack.  When ON, the first call that observes a given configuration eagerly warms the AOCL DLP and custom-kernel weight caches for all expert slots so timed iterations never pay an on-the-fly reorder cost.  Set `0` for lazy-on-first-touch behaviour. |
| `ZENDNNL_MATMUL_WEIGHT_CACHE` | `2` (in-place where supported) | Standard weight-reorder cache for AOCL DLP / BRGEMM. Mode `2` lets paths with in-place support (AOCL blocked reorder, BF16/FP16 custom-kernel packs) reuse the caller's weight buffer; every other path keeps caching out-of-place. Under AUTO, grouped calls keep `2` only with prepack, cross-warm, the custom-kernel decode pack and unlimited LRU capacity available, and otherwise fall back to `1` for the process. An ALGO-3 MoE layer (BF16, FP16, symmetric DQ-INT8 or W4A8 experts the custom kernel serves; see `ZENDNNL_GRP_MATMUL_MULTI_EXPERT_ALGO3` in `docs/runtime_env.md`) with neither phase pinned off ALGO 3 reads one family-specific custom-kernel pack in both phases while its AOCL DLP reorders stay out-of-place. Contiguous FP16 weights and BF16 weights with even K may write that pack in place for every expert at prepack. Every other grouped call, and such a layer under a phase pin that splits its phases, lets only the AOCL prompt reorder write in place after warming the decode layouts out of place. Set `1` to force out-of-place everywhere. Mode `2` writes the caller's weight buffer, so it must be writable: pass a per-call `weight_cache_type` of `1` for read-only weights such as a read-only mmap. A call's `matmul_params::weight_cache_type` caps that call to the lower of the process mode and the per-call value on the grouped AUTO policy, ALGO 3's AOCL per-tile path, and the N-tile FP32 weight-scale memo. A call whose experts are all capped below `2` writes no weight in place. Under AUTO, such a capped call also leaves the process mode and the AUTO mixed in-place state as they are. A generic `ZENDNNL_GRP_MATMUL_ALGO` pin (`{1,2,3,5,6}`; the phase knobs do not count) skips the AUTO policy instead: every call, capped or not, clears the mixed in-place state and leaves the process mode as it is. The GGML Q8_0/Q4_0 unpack cache and the W4A8 plain s8 cache that ALGO 3 reads ignore a per-call `0`. Setting `0` disables both lazy and prepack populations — prepack short-circuits to a no-op rather than wasting CPU on entries that won't be cached. The custom-kernel pack path honours the same knob: `0` allocates caller-owned packed buffers per call (no stale pointer hits). A weight the custom kernel packed in place can then be read only by the custom kernel: a later layout of it (the interleaved silu/gelu order, another `pack_nr`) is packed out of place from the raw weight rebuilt out of that buffer, and a call on it that resolves to another ALGO, or that the custom kernel refuses (for example `alpha != 1`), fails instead of reading the packed bytes as the weight. Use `1`, process-wide or as a call's `matmul_params::weight_cache_type`, for weights that also feed such calls. N-tile flat parallel packs a call's weights for that call alone at `0`, keeping nothing, and keeps its packs out of place at `1`. At `2`, while it is requested for both phases and `ZENDNNL_MATMUL_ALGO=3` (the process-wide blocked native BRGEMM, the only mode in which every matmul checks a weight for an image before it reads it raw) is set, it has the native weight cache write the native image of each BF16, FP16 or S4 weight into the weight's buffer, as the matmul API's native BRGEMM does there (a contiguous `ldb`, N a multiple of 32, and an image that fits the weight's bytes or `wei_buffer_capacity_bytes`), and reads it there from then on, as it does the image of a GGML pack's unpacked weight, S8 too, in the unpack's buffer; it packs the caller's S8 weights, the weights whose image does not fit, the prepack extras whose own `weight_cache_type` is below `2`, and every weight under another matmul algorithm or while it is requested for one phase alone, out of place. A call whose weight buffers overlap (one weight's view starting inside another's, or one buffer named for two layouts), a call on raw weights that names a weight it does not pack (a prepack extra of another layout, shape or type), and a MoE layer of raw and native-prepacked projections, write no image: their weights are packed out of place. A call checks every buffer it would write before it writes one, so a call refused for a buffer writes no weight; only running out of memory once images are written, or another thread rewriting one of the call's buffers meanwhile as the weight of another layout (one buffer serving two weights), can leave some written, each read as its image from then on. Only N-tile flat parallel and the matmul API read such a buffer: a sequential chain on it fails, and so does every call on it after a clear of the native weight cache, until the buffer holds the raw weight again. While it is requested for one phase, the other phase's grouped calls are capped at `1`. |
| `ZENDNNL_GRP_MATMUL_PROMPT_TILE` | `15` (every family) | Prompt tile executor for ALGO 3 prompt calls (`max active M > 64`) on the custom microkernel, as a bitmask of dtype families: `1` BF16, `2` DQ-INT8, `4` W4A8, `8` FP16, `0` off.  Instead of per-round barriers, the call is cut into (expert, M-block, N-slice) tiles that L3-domain thread teams drain from shared queues, stealing from each other when idle.  It reuses the decode `pack_nr` pack, and the output is bitwise identical to the round executor.  Decode, single-active-expert and AOCL-path calls are unaffected.  Clear a family's bit to use the round executor for it. |
| `ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL` | `1` (ON) | Master switch for the in-house AVX-512 custom microkernel under ALGO 3 (`n_tile_execute`).  OFF forces every expert through AOCL DLP / BRGEMM regardless of dtype. |
| `ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL_INT8` | `1` (ON) | Sub-toggle for dynamic per-token INT8 (`s8/u8×s8→{bf16,f32}`) and static per-tensor U8×S8 (`u8×s8→{bf16,f32,u8}` with scalar source metadata, scalar/per-channel weight scales, and optional U8 destination requantization). Cascades under the master switch — effective only when `_CUSTOM_KERNEL=1`. |
| `ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL_F16` | `1` (ON) | Sub-toggle for the native AVX-512-FP16 custom microkernel (`f16×f16→{f16,f32}`).  Cascades under the master switch.  Even when ON, the FP16 path also needs the host to have AVX-512-FP16 at runtime and a toolchain that compiled the FP16 intrinsics (GCC ≥ 12).  Two distinct outcomes when unavailable: (1) if the **host lacks the AVX-512-FP16 ISA**, `group_matmul_direct` rejects any f16 call upstream with `status_t::isa_unsupported` (the whole call fails — there is no AOCL DLP fallback, because no F16 GEMM backend can run without the ISA); (2) if the **ISA is present but the CK kernels were not compiled** (pre-GCC-12 build) or `_CUSTOM_KERNEL_F16=0`, `prepare_for_call` refuses and the call falls back to the AOCL DLP F16 path. |

> **Unsupported WC=2 policy combination:** for a multi-expert BF16/FP16 layer
> (or an INT8 one whose weights declare a writable buffer capacity),
> a non-AUTO global `ZENDNNL_GRP_MATMUL_ALGO` pin may not be split by a
> higher-precedence prompt/decode phase override while
> `ZENDNNL_MATMUL_WEIGHT_CACHE=2`. The call fails before prepack or destination
> writes. Use weight-cache mode `1`, remove the phase override, or select global
> ALGO `0`.

Additional tuning knobs (`ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL_NR`, `_SUBTILE_PER_EXPERT`, `_N_TILE`, `_AOCL_STABLE_NTILE`, etc.) are documented in `group_matmul_parallel_common.hpp` and the [group_matmul gtests README](../../../gtests/group_matmul/README.md) (§5).

## Custom microkernel (ALGO 3)

When ALGO 3 (`n_tile_execute`) is selected and `prepare_for_call()` succeeds, per-thread N-range GEMMs run through the hand-rolled custom microkernel stack in `custom_kernel/` instead of AOCL DLP.  The same path serves plain group_matmul, fused-MoE Op1 (with a gated activation epilogue), and fused-MoE Op2 (`act = none`).  If any expert violates the CK contract, that call falls back cleanly to the standard AOCL DLP path — callers outside the supported envelope see no behaviour change.

Three dtype families share one dispatcher surface (`prepare_for_call` / `dispatch_tile`):

| Family | `(src, wei, dst)` tuples | ISA gate |
|---|---|---|
| BF16 | `bf16:bf16:bf16`, `bf16:bf16:f32` | AVX-512 BF16 (`VDPBF16PS`) |
| DQ-INT8 | `bf16:bf16→s8` hoist × `s8:s8→{bf16,f32}` (sym / asym) | AVX-512 VNNI |
| Static per-tensor INT8 | `u8:s8:{bf16,f32,u8}`; scalar source scale/zp, symmetric scalar or per-channel `{N}` / `{1,N}` weight scale, and either no post-op, one buffer-free ReLU/sigmoid, or exact F32 `[M,N]` binary-mul then binary-add | AVX-512 VNNI |
| **FP16** | **`f16:f16:f16`, `f16:f16:f32`** | **Native AVX-512-FP16** (`_mm512_fmadd_ph`) |

### FP16 family specifics

- **Homogeneous dtypes only** — mixed `bf16` src with `f16` dst (or any non-`f16:f16:*` tuple) resolves to `kUnsupported` and falls back to AOCL DLP.
- **Native FP16 accumulation** — the inner loop accumulates in `__m512h` via `_mm512_fmadd_ph`, not FP32.  Both `f16`-dst and `f32`-dst variants carry this divergence vs an FP32-accumulate reference; callers needing strict FP32-accumulate parity should set `ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL_F16=0`.
- **Pack layout** — plain `[O/pack_nr][K][pack_nr]` slab (no K-pair VNNI doubling), in a disjoint LRU singleton from the BF16 / INT8 pack caches.
- **Gated activations** (`swiglu_oai_mul`, `silu_and_mul`, `gelu_and_mul`) are **`f16`-dst only** — the fused pair-store helpers write F16.  `(gated, f32-dst)` is refused, mirroring the BF16 `(gated, f32)` refusal.
- **Bias** — `none`, `bf16`, `f32`, or `f16`, for **all three CK families** (BF16, DQ-INT8, FP16).  The FP16 microkernel seeds its `f16` accumulator with an `f16` bias directly (and narrows `bf16`/`f32` biases to `f16` at init); the BF16 / DQ-INT8 microkernels widen an `f16` bias to `fp32` via `_mm512_cvtph_ps` (VCVTPH2PS — part of AVX-512F, so no native AVX-512-FP16 ISA/toolchain is required for f16 bias on those families).  `(silu/gelu, +bias)` on split-halves layouts is not fused and falls back to the two-pass route.
- **ISA** — requires AVX-512-FP16 at runtime plus GCC ≥ 12 at build time.  Hosts without the FP16 ISA are rejected **upstream** by `group_matmul_direct` with `status_t::isa_unsupported` (the whole f16 call fails, before the CK dispatcher ever runs) — they are **not** silently routed to AOCL DLP, because no F16 GEMM backend (native or AOCL DLP) can run without the ISA.  The AOCL DLP F16 fallback applies only when the ISA *is* present but the CK path is unavailable (pre-GCC-12 build) or disabled (`_CUSTOM_KERNEL_F16=0`).  This differs from the BF16 / DQ-INT8 families, which have no upstream hard gate and always fall back to AOCL DLP when their CK ISA is missing.

### Activation × destination matrix (BF16 and FP16 families)

The gated-activation cells are parallel across BF16 and FP16 — substitute `bf16` / `f16` for the family's store dtype:

| Activation | BF16 dst | F32 dst |
|---|---|---|
| `none` | CK matmul | CK matmul |
| `swiglu_oai_mul` | CK fused epilogue | AOCL DLP + separate pass |
| `silu_and_mul` / `gelu_and_mul` (no bias) | CK fused epilogue | AOCL DLP + separate pass |
| `silu_and_mul` / `gelu_and_mul` (+ bias) | two-pass fallback | two-pass fallback |

Dynamic per-token INT8 follows the BF16-dst column for gated activations; its `f32` destination is matmul-only (`act = none`). Static per-tensor U8×S8 additionally fuses one buffer-free ReLU/sigmoid or the exact `binary_mul(F32[M,N]) -> binary_add(F32[M,N])` chain; other post-ops keep the call on the standard grouped path.

### Env-var cascade

```
ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL=0          → all CK families off
ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL=1
  && _CUSTOM_KERNEL_INT8=1 (default)        → BF16 + FP16 + DQ/static-INT8 CK on
  && _CUSTOM_KERNEL_F16=0                  → BF16 CK on, FP16 off (INT8 forms still on by default)
  && both sub-toggles = 1                  → all three families on (subject to per-family ISA gates)
```

See `custom_kernel/dispatch.hpp` for the full `resolve_variant()` truth table and `prepare_for_call()` gate cascade.  Direct-surface and e2e test coverage lives in [group_matmul gtests README](../../../gtests/group_matmul/README.md) (§4.6).

## MoE post-op (parallel mode only)

When `moe_postop != nullptr`, a weighted-reduce runs after the parallel expert GEMMs.

### What it does

For each token `t` and hidden dim `d`:

```
output[t, d] = Σ_{k=0}^{topk-1}  topk_weights[t, k] × row_ptrs[t·topk + k][d]
```

When `skip_weighted == true`, every weight is implicitly 1.0 (plain gather-sum).

The library performs **only** the weighted-reduce — not the gather. The caller must pre-build the `row_ptrs` array during the token-to-expert scatter step.

### `group_matmul_moe_postop_params`

```cpp
struct group_matmul_moe_postop_params {
  int num_tokens = 0;           // rows in the output buffer
  int topk = 0;                 // experts per token
  void *output = nullptr;       // [num_tokens, ldc_output] FP32, BF16, or F16
  int ldc_output = 0;           // leading dim of output (>= D)
  const float *topk_weights = nullptr;  // [num_tokens, topk] routing weights
  bool skip_weighted = false;   // true → all weights = 1.0
  const void **row_ptrs = nullptr;      // [num_tokens * topk] pre-gathered row pointers
};
```

| Field | Requirement |
|-------|-------------|
| `num_tokens` | > 0 |
| `topk` | > 0 |
| `output` | Non-null. dtype must match expert `dst` dtype (FP32, BF16, or F16). |
| `ldc_output` | ≥ D (where D = N[0]) |
| `topk_weights` | Required unless `skip_weighted == true` |
| `row_ptrs` | Non-null. Each entry points to a D-wide row in an expert dst buffer. |

### How the caller builds `row_ptrs`

During token-to-expert scatter (grouping tokens into expert batches), build `row_ptrs` alongside the scatter. This fuses the gather pointer construction with the scatter in a single pass:

```text
# Python/Zentorch-side pseudocode
row_ptrs = [None] * (num_tokens * topk)
current_count = [0] * num_experts

for t in range(num_tokens):
    for k in range(topk):
        expert_id = topk_indices[t, k]
        row_j = current_count[expert_id]

        # Scatter: copy token's hidden state into expert's input batch
        expert_src[expert_id][row_j] = hidden_states[t]

        # Gather pointer: where this token's result will be in expert output
        row_ptrs[t * topk + k] = &expert_dst[expert_id][row_j * ldc]

        current_count[expert_id] += 1
```

### C++ MoE post-op example (BF16, 4 experts, topk=2)

```cpp
#include "lowoha_operators/matmul/lowoha_matmul.hpp"
using namespace zendnnl::lowoha::matmul;

// After setting up expert GEMMs (src, weight, dst, params, etc.)...

const int NUM_TOKENS = 8, TOPK = 2, N = 64, NUM_EXPERTS = 4;

// Build row_ptrs: token t → experts (t%4) and ((t+1)%4)
std::vector<const void *> row_ptrs(NUM_TOKENS * TOPK);
std::vector<float> weights(NUM_TOKENS * TOPK, 0.5f);  // equal routing

for (int t = 0; t < NUM_TOKENS; ++t) {
  int e0 = t % NUM_EXPERTS, e1 = (t + 1) % NUM_EXPERTS;
  row_ptrs[t * TOPK + 0] =
      static_cast<const uint16_t *>(dst_ptrs[e0]) + t * N;
  row_ptrs[t * TOPK + 1] =
      static_cast<const uint16_t *>(dst_ptrs[e1]) + t * N;
}

// MoE output buffer
std::vector<uint16_t> moe_output(NUM_TOKENS * N, 0);

// Fill the post-op struct
group_matmul_moe_postop_params moe;
moe.num_tokens = NUM_TOKENS;
moe.topk = TOPK;
moe.output = moe_output.data();
moe.ldc_output = N;
moe.topk_weights = weights.data();
moe.skip_weighted = false;
moe.row_ptrs = row_ptrs.data();

// Execute: expert GEMMs + fused weighted-reduce
status_t st = group_matmul_direct(
    layouts, transAs, transBs, Ms, Ns, Ks, alphas,
    src_ptrs, ldas, weight_ptrs, ldbs, bias_ptrs, betas,
    dst_ptrs, ldcs, is_weights_const, params, &moe);
// moe_output now contains the reduced [NUM_TOKENS, N] tensor
```

See `examples/lowoha_group_matmul_example.cpp` for complete runnable FP32, BF16, MoE post-op, gated activation, and fused MoE examples with verification.

## Gated activation post-op (parallel mode only)

When `gated_act != nullptr`, an in-place gated activation runs after the expert GEMMs and before the MoE weighted-reduce (if both are set).

### What it does

For each expert `e`, row `m`, and output column `d` (where `dim = N/2`):

```
dst[e][m, d] = act(gate[d]) * up[d]
```

The GEMM uses fused `[gate_W | up_W]` weights producing `N = 2*dim` output columns.  The first `dim` columns are the gate projection, the second `dim` columns are the up projection.  After activation, only `dst[:, 0:dim]` is meaningful.

For `swiglu_oai_mul`, the layout is interleaved: `[g0, u0, g1, u1, ...]`.

### `grp_matmul_gated_act_params`

```cpp
enum class grp_matmul_gated_act_t : int {
  none = 0,           // No activation (default).
  silu_and_mul = 1,   // SiLU(gate) * up — Mixtral, Llama, Qwen.
  gelu_and_mul = 2,   // GELU(gate) * up — some GPT variants.
  swiglu_oai_mul = 3  // SwigluOAI — interleaved gate/up layout.
};

struct grp_matmul_gated_act_params {
  grp_matmul_gated_act_t act = grp_matmul_gated_act_t::none;
};
```

### Constraints

| Constraint | Requirement |
|------------|-------------|
| `N` | Must be even (`N = 2 * dim`) for all experts |
| `dst dtype` | Must be FP32, BF16, or F16 (uniform across experts) |
| `layout` | Must be row-major (`'r'` / `'R'`) for all experts |
| Mode | Parallel only (`src.size() > 1`) |

### C++ gated activation example

```cpp
#include "lowoha_operators/matmul/lowoha_matmul.hpp"
using namespace zendnnl::lowoha::matmul;

// After setting up expert GEMMs with N = 2*dim...

grp_matmul_gated_act_params act;
act.act = grp_matmul_gated_act_t::silu_and_mul;

status_t st = group_matmul_direct(
    layouts, transAs, transBs, Ms, Ns, Ks, alphas,
    src_ptrs, ldas, weight_ptrs, ldbs, bias_ptrs, betas,
    dst_ptrs, ldcs, is_weights_const, params,
    nullptr,   // no MoE weighted-reduce
    &act);     // gated activation: silu(gate) * up
// dst[:, 0:dim] now contains the activated output
```

## Fused MoE (Op1 → activation → Op2)

When `fused_moe != nullptr`, the entire MoE block — gate+up projection (Op1), gated activation, and down projection (Op2) — executes as a single fused API call.

### `grp_matmul_fused_moe_params`

```cpp
struct grp_matmul_fused_moe_params {
  std::vector<const void *> down_weight;  // Per-expert down_proj weights [dim, N_down[i]].
  std::vector<int> N_down;                // Per-expert output columns of down_proj.
  std::vector<int> ldb_down;              // Leading dimension of down_weight per expert.
  std::vector<const void *> bias_down;    // Per-expert bias for down_proj (nullptr OK).
  data_type_t bias_dt_down = data_type_t::none;  // Bias dtype for Op2 (none = no bias).

  // ── Optional Op2 (down_proj) weight quantization ─────────────────────
  // Nested helper, same shape as `matmul_quantization_params_t::matmul_quant_t` —
  // kept separate to keep the fused-MoE public API self-contained.
  struct down_weight_quant_t {
    const void *buff;
    data_type_t dt;
    std::vector<int64_t> dims;
    down_weight_quant_t() : buff(nullptr), dt(data_type_t::none), dims() {}
  };
  std::vector<down_weight_quant_t> down_scale;  // Per-expert weight scale for down_weight[i].
  std::vector<down_weight_quant_t> down_zp;     // Per-expert weight zero-point (asymmetric only).
  std::vector<down_weight_quant_t> down_global_scale; // Per-expert f32 global (NVFP4 only).

  std::vector<void *> dst_down;           // Per-expert down_proj output [M, N_down[i]].
  std::vector<int> ldc_down;              // Leading dimension of dst_down per expert.
};
```

> Field order above matches the actual declaration in `zendnnl/src/lowoha_operators/matmul/group_matmul/group_matmul_direct.hpp` — relevant only if you ever do brace / aggregate initialisation against this struct.  The recommended caller pattern is `grp_matmul_fused_moe_params fused;` followed by named-field assignment, which is order-independent.

All required vectors must have size `num_ops` (matching the main Op1 vectors).  `down_scale` / `down_zp` (the quant pair sandwiched between the weight-side metadata and `dst_down`) are **optional**: leave them empty for an un-quantized down_proj (legacy behaviour, fully backward compatible).

| Field | Description |
|-------|-------------|
| `down_weight` | Per-expert weight matrices for the down projection. |
| `N_down` | Per-expert output column count (typically all the same: `hidden_size`). |
| `ldb_down` | Leading dimension of each `down_weight[i]` (>= `N_down[i]`). |
| `bias_down` | Per-expert bias (each entry can be `nullptr` for no bias). |
| `bias_dt_down` | Bias data type for Op2 (`none` = no bias; must match actual bias buffer dtype). |
| `down_scale` | **Optional** per-expert weight scale tensor for `down_weight[i]` (the only Op2-specific quant artefact — every other quant knob except `dynamic_quant`, which Op2 derives, is inherited from `params[i]`).  Each entry holds `{buff, dt, dims}`.  Empty vector ⇒ Op2 weight un-quantized.  When populated, must hold ≥ `num_ops` entries; size-validated against partial-vector hazards.  See [Op2 quantization](#op2-quantization-optional) below. |
| `down_zp`    | **Optional** per-expert weight zero-point for `down_weight[i]` (asymmetric quant only).  Same shape as `down_scale`.  Leave empty (or each entry's `dims` empty) for symmetric quant.  Size-validated independently of `down_scale`. |
| `down_global_scale` | Per-expert f32 `wei_global_scale` for `down_weight[i]`, dims `{}` or `{1}`. Required by an NVFP4 down weight (an `f8_e4m3` `down_scale`), refused for every other format. Leave empty otherwise. See NVFP4 in `lowoha_matmul_operator.md`. |
| `dst_down` | Per-expert output buffers for down_proj results. |
| `ldc_down` | Leading dimension of each `dst_down[i]` (>= `N_down[i]`). |

### Op2 quantization (optional)

The fused-MoE dispatcher enforces **one quant scheme for both passes**: the quantization *knobs* on Op1 (`params[i].dtypes.compute`, `params[i].quant_params.src_scale.dims`, `params[i].dtypes.wei`, etc.) are inherited verbatim by Op2's internal `params_down[i]` inside `group_matmul_fused_moe.cpp`.  The one exception is `dynamic_quant`, which Op2 **derives** rather than inherits: Op2's source is always Op1's float intermediate, so Op2 dynamically quantizes when its compute type is int8 **and** that intermediate is `bf16` or `f32`, regardless of `params[i].dynamic_quant`.  An `f16` Op1 output is excluded, matching what the dynamic-quant reorder accepts — setting the flag there would leave Op2's `s8` GEMM with an unquantized source, so such a call stays on the un-quantized dispatch.  This is what lets a caller hand Op1 a pre-quantized `s8` source (`params[i].dynamic_quant = false`) and still get a correctly quantized Op2.  The other thing that must be carried separately is the weight scale (and optional zero-point) of `down_weight[i]`, because `down_weight[i]` is a different tensor from Op1's `weight[i]` and therefore has its own per-channel / per-group / per-tensor scale buffer.

> **Note**: dynamic *source* quant in the fused path accepts per-tensor, per-token (`{M, 1}`) and per-group (`{M, ngroups}`) granularity.  Op1's `ngroups` cannot transfer to Op2 verbatim, because the two passes reduce over different K; for a per-group source Op2 therefore **derives** its own group count from `fused.down_scale[i]` instead of copying Op1's.  Per-group source *zero-points* are the case that is rejected.  See [Source granularity on dynamic source quant](#source-granularity-on-dynamic-source-quant) below.

That's the entire purpose of `fused.down_scale` and `fused.down_zp` — nothing more.  Behaviour matrix:

| Scheme on Op2 (inherited from Op1, except `dynamic_quant`) | `params[i].dynamic_quant` | `params[i].dtypes.wei` | `fused.down_scale` | `fused.down_zp` | Notes |
|---|---|---|---|---|---|
| Un-quantized (default) | `false` | bf16 / f32 | empty | empty | Legacy behaviour — no source changes for existing callers. |
| WOQ-S4 | `false` | `s4` | populated, per-channel `{1, N_down}` or per-group `{G, N_down}` | usually empty (symmetric) | AOCL DLP's pure WOQ fast path (`is_woq` gate at `aocl_postop.cpp:178`). |
| WOQ-U4 (asymmetric) | `false` | `u4` | populated | populated | Same as S4 but asymmetric — `down_zp[i]` provides the zero-points. |
| **Dynamic INT8 (recommended for Op2 INT8)** | `true` | `s8` | populated, per-channel `{1, N_down}` | usually empty (symmetric s8) | Op2 inherits `dtypes.compute = s8` + `src_scale.dims` (typically per-token `{M[i], 1}`) from `params[i]`, and derives `dynamic_quant = true` from its own float source; kernel allocates the runtime BF16→S8 reorder scratch internally for the Op2 source (= activated Op1 intermediate). |
| **Pre-quantized INT8 Op1 source** | `false` | `s8` | populated, per-channel `{1, N_down}` | usually empty (symmetric s8) | Caller quantizes the token rows to `s8` once before broadcast, so Op1 skips dynamic quant; Op2 still derives `dynamic_quant = true` because its source is Op1's float intermediate.  Requires mode (1) (`dst_down` populated) — see gate G3.  The Op1 arena is unaffected: its tight/wide choice is made from `op1_internal`, the activation kind, and the resolved algo only, never from `dtypes.src`, so a pre-quantized source keeps the tight `I`-column arena wherever a float source would have had it. |

Note on pure WOQ-S8: AOCL DLP's WOQ fast path is gated to `s4 || u4` only — a `bf16 src + s8 wei` combination without a caller-provided `src_scale` falls into the BF16-INT8 pre-quant path and is rejected.  Prefer S4 for WOQ, or pair S8 weights with `dynamic_quant = true` on `params[i]` (the dynamic INT8 row above).

Cross-cutting constraints:

* The dispatcher resets `params_down[i].quant_params` per call from the new fields — a stale scale-buffer pointer from a previous call cannot leak into the persistent thread-local Op2 scratch.
* For quantized Op2, ALGO 3 (N-tile) is **not** selected for per-tensor `down_scale[i]` / `down_zp[i]` (`{}` / `{1}`); those cases still route the down_proj through ALGO 1 / 2 / 5 / 6.  The ALGO 3 quantized path is limited to the documented INT8 configurations: a row-local source granularity (`{M, 1}` per-token, or `{M, G}` per-group) paired with a K-axis-resolved weight scale (per-channel `down_scale.dims = {N}` / `down_zp.dims = {1, N}` when asymmetric, or per-group `{G, N}`).  The admissible pairings are enumerated below; what is excluded is a per-tensor scale on either side.  On the Op1 side `n_tile_supported` accepts two source forms — a runtime-quantized float source (`dynamic_quant = true`) and a caller pre-quantized one (`dynamic_quant = false` with `dtypes.src = s8` and a non-null `src_scale.buff`).  Op2 is always the first form: its source is Op1's float intermediate, so it derives `dynamic_quant = true` from its own int8 compute dtype regardless of which form Op1 used.  Per-group weight quant (`{G, N}` with `G > 1`) does **not** by itself disable Op2 ALGO 3.  `n_tile_supported` enforces granularity *pairing* rather than a blanket rejection: per-token src + per-channel wei and per-token src + per-group wei are both accepted (in the latter case `execute_tile` repacks the weight scale to `{G, n_tile}` for the column slice), per-group src + per-group wei is accepted, and per-group src + per-channel wei is rejected as incoherent.  Three further conditions do send a per-group call to ALGO 1: a non-null source zero-point (the per-group path is symmetric-only), a non-null weight zero-point (rejected on the whole N-tile DQ-INT8 path), and a pre-reordered weight (`mem_format_b != 'n'`), which is not column-sliceable by the `{G, n_tile}` repack.  In that supported Dynamic INT8 case, `n_tile_execute`'s pre-OMP `HoistedSrcQuant` hoist runs the BF16→S8 source reorder once and the per-tile threads share the resulting S8 src; the explicit `dynamic_quant` rejection in `n_tile_supported` was dropped alongside that hoist.
* Op2 copies `src_scale.dims` from `params[i].quant_params.src_scale.dims` when Op1's granularity is K-independent (per-tensor or per-token).  For a per-group Op1 source scale, Op2's group count is **derived** rather than copied — see below.

#### Source granularity on dynamic source quant

Op1 reduces over `K[i]` (= `K_in`); Op2 reduces over `K_down = op2_k_for_act(N[i], act)` (= `N[i]/2` for gated activations, `N[i]` for `act=none`).  The two K values are typically different, so a per-group `src_scale.dims = {M, ngroups_op1}` on `params[i]` does **not** transfer to Op2 verbatim — the documented contract (`docs/operator/low_overhead_operator/lowoha_matmul_operator.md:227`: *"the number of groups (G) must match between source and weight"*) is K-dependent and applies independently per pass.

Rather than reject that case, the dispatcher derives Op2's own group count from the paired down-projection weight scale: a per-group `fused.down_scale[i]` has dims `{G2, N_down}` (or `{1, G2, N_down}`), i.e. `K_down` split into `G2` groups, so the matching Op2 source scale is `{M, G2}` with the weight's group size.  The Op2 source is then quantized per-group independently of Op1.  If `down_scale` is absent or not per-group, `G2` falls back to `1`.

Vertical fusion's inline requant is per-token only, so a per-group source routes the call through the two-pass path.

Source-side `params[i].quant_params.src_scale.dims` when Op2's dynamic quant runs:

| Dims | Granularity | Result |
|---|---|---|
| `{1}` or `{1, 1}` | per-tensor | Copied verbatim to Op2. |
| `{M, 1}` | **per-token** (recommended) | Copied verbatim to Op2 (K-independent). |
| `{M, ngroups}` with `ngroups > 1` | per-group | Op2 scale derived as `{M, G2}` from `down_scale`; routes to two-pass. |

Per-group source **zero-points** (`src_zp.dims = {M, ngroups}` with `ngroups > 1`) remain unsupported and are rejected with a `log_error` and `status_t::failure`, because the down-proj re-quant path is symmetric s8 only.

Per-group activation quantization therefore does not require dropping to the single-matmul layer: the fused wrapper supports it by deriving each pass's grouping independently from that pass's K-dependent weight-scale metadata, rather than reusing Op1's group count for Op2.

The weight side is unaffected by this restriction.  `fused.down_scale[i]` / `fused.down_zp[i]` are caller-provided per-pass for Op2's `down_weight[i]` directly, so the WOQ-S4 / U4 row above can still use per-group weight scales (`{G_down, N_down}` where `G_down = K_down / group_size`) — only the *dynamic source* path is restricted.

### Constraints

| Constraint | Requirement |
|------------|-------------|
| `down_weight.size()` | `== num_ops` (all required fused vectors must match) |
| `N` | Must be even (`N = 2 * dim`) for all experts |
| `K_down` | `= N_gate_up / 2` (the `dim` after gated activation) |
| `dst_down[i]` | Must hold at least `[M[i], N_down[i]]` elements |
| `layout` | Must be row-major (`'r'` / `'R'`) for all experts |
| Mode | Parallel only (`src.size() > 1`) |
| `fused_moe` | Must be `nullptr` to disable; non-null requires all required vectors populated |
| `down_scale` | **Optional**.  Either empty (un-quantized Op2 weight) or size `>= num_ops`.  A non-empty undersized vector is rejected up front — a partial vector would silently leave the tail experts un-quantized and produce wrong numerics. |
| `down_zp`    | **Optional**.  Same size rule as `down_scale`; empty for symmetric quant (sym S4 / s8). |
| `down_global_scale` | NVFP4 only.  Same size rule as `down_scale`; each active expert's entry must be one f32 (`{}` or `{1}`), checked before either projection is packed. |

### C++ fused MoE example

```cpp
#include "lowoha_operators/matmul/lowoha_matmul.hpp"
using namespace zendnnl::lowoha::matmul;

// Op1 params: gate+up projection with N = 2*dim
// (layouts, transAs, transBs, Ms, Ns, Ks, alphas, srcs, ldas,
//  gate_up_weights, ldbs, biases, betas, gate_up_dsts, ldcs,
//  is_weights_const, params already set up)

// Set up fused MoE params for Op2 (down_proj)
grp_matmul_fused_moe_params fused;
fused.down_weight = down_proj_weights;   // vector<const void*>
fused.N_down = std::vector<int>(num_ops, hidden_size);
fused.ldb_down = std::vector<int>(num_ops, hidden_size);
fused.bias_down = std::vector<const void*>(num_ops, nullptr);
fused.dst_down = down_proj_outputs;      // vector<void*>
fused.ldc_down = std::vector<int>(num_ops, hidden_size);

// Gated activation
grp_matmul_gated_act_params act;
act.act = grp_matmul_gated_act_t::silu_and_mul;

// Single call: Op1 → silu(gate)*up → Op2
status_t st = group_matmul_direct(
    layouts, transAs, transBs, Ms, Ns, Ks, alphas,
    srcs, ldas, gate_up_weights, ldbs, biases, betas,
    gate_up_dsts, ldcs, is_weights_const, params,
    nullptr,   // no MoE weighted-reduce (or pass &moe for final reduce)
    &act,      // gated activation
    &fused);   // fused down_proj
// fused.dst_down now contains the down_proj output per expert
```

### C++ fused MoE example — Op2 weight-only INT4 (WOQ-S4)

Builds on the example above by quantising `down_weight` to S4 with a per-channel F32 scale and plumbing the scale through `fused.down_scale`.  Op1 carries its own wei_scale on `params[i].quant_params.wei_scale` (same as a stand-alone WOQ-S4 matmul); only the down_weight scale needs the new field because that tensor is per-pass.

```cpp
// Per-expert s4 down_weights with attached per-channel f32 scale.
// (See test_quant.cpp::WOQ_BF16_S4 for the same pattern at the
// single-matmul level.)
std::vector<tensor_t> down_scale(num_ops), w2_s4(num_ops);
for (int i = 0; i < num_ops; ++i) {
  down_scale[i] = factory.uniform_dist_tensor({1, hidden_size},
                                            data_type_t::f32, 2.0);
  w2_s4[i]    = factory.uniform_dist_tensor({dim, hidden_size},
                                            data_type_t::s4, 7.0,
                                            /*transposed=*/false,
                                            down_scale[i]);
}

std::vector<const void *> down_weight_raw(num_ops);
for (int i = 0; i < num_ops; ++i)
  down_weight_raw[i] = w2_s4[i].get_raw_handle_unsafe();

fused.down_weight = down_weight_raw;       // s4-packed buffers
fused.N_down      = std::vector<int>(num_ops, hidden_size);
fused.ldb_down    = std::vector<int>(num_ops, hidden_size);
fused.bias_down   = std::vector<const void *>(num_ops, nullptr);

// Plumb only the Op2 weight scale through the new field — every
// other quant knob (dtypes.wei = s4, dynamic_quant = false, etc.)
// is inherited from `params[i]` by the fused-MoE setup loop.
fused.down_scale.resize(num_ops);
for (int i = 0; i < num_ops; ++i) {
  auto &q = fused.down_scale[i];
  q.buff = w2_s4[i].get_quant_scale_raw_handle_const();
  q.dt   = w2_s4[i].get_quant_scale_data_type();
  auto sz = w2_s4[i].get_quant_scale_size();
  q.dims.assign(sz.begin(), sz.end());
}
// (Symmetric S4 → leave fused.down_zp empty.  For asymmetric WOQ-U4
//  populate fused.down_zp[i] the same way using
//  `w2_u4[i].get_quant_zero_*()`.)

// `params[i].dtypes.wei = s4` and `params[i].quant_params.wei_scale`
// set the same way on Op1.  The dispatcher routes both passes
// through AOCL DLP's WOQ fast path (`is_woq = true`).
```

### C++ fused MoE example — full dynamic INT8 (Op1 + Op2)

Self-contained example showing **dynamic INT8 on BOTH Op1 and Op2** through a single `group_matmul_direct` call.

| Layer | Dtypes | Quant scheme | Carries scales via |
|---|---|---|---|
| Op1 (gate+up) | BF16 src + S8 wei → BF16 dst | dynamic INT8 (runtime BF16→S8 reorder of the source) | `params[i].dynamic_quant = true` + `params[i].quant_params.{src_scale, wei_scale}` |
| swiglu_oai_mul | BF16 in / BF16 out (gate+up halved to `dim`) | — | `gated_act` param |
| Op2 (down_proj) | BF16 src (activated Op1 dst) + S8 wei → BF16 dst | dynamic INT8 on Op2 (runtime BF16→S8 reorder of the intermediate) | Op2 inherits `dtypes.compute` and `src_scale.dims` from `params[i]` and **derives** `dynamic_quant` from its own float source.  Only the down_weight scale is per-pass — carried via `fused.down_scale[i]` (and optional `fused.down_zp[i]`). |

Pre-conditions:
- No minimum `M[i]`.  Per-token `{M, 1}` src_scale dims are supported down to `M[i] = 1`, which is the MoE decode case this path targets — `dynamic_per_token_quant_*` takes a serial single-row fast path at `M == 1` and the grouped kernel splits any row count over the caller's team.  The example below uses `M = 16` only because it doubles as a prompt-shaped illustration.
- `K_in` (= `H`) and `N_gate_up` (= `2 * dim`) multiples of 4 for clean S8 K-blocking.
- All experts share the same dtype tuple (BF16 src, S8 wei, BF16 dst).

```cpp
#include "lowoha_operators/matmul/lowoha_matmul.hpp"
#include "examples/example_utils.hpp"   // tensor_factory_t, quant_params_compute

using namespace zendnnl::lowoha::matmul;
using zendnnl::common::data_type_t;

const int num_ops    = 4;          // experts
const int dim        = 32;         // Op1 cols halved (N_gate_up = 2*dim)
const int N_gate_up  = 2 * dim;    // Op1 cols
const int H          = 32;         // hidden_size (= K_in = N_down)
const int K_in       = H;
const int K_down     = dim;        // Op2 K (gated activation halves Op1 output)
const int M          = 16;         // tokens per expert (any M >= 1 is valid)

tensor_factory_t factory;

// ─────────────────────────────────────────────────────────────────────
// (1) Op1 source — BF16 with a per-token F32 src_scale attached.
//     The scale tensor is zero-allocated; the dispatcher fills it at
//     runtime when it reorders the BF16 source to S8.
// ─────────────────────────────────────────────────────────────────────
std::vector<tensor_t> src_t(num_ops), src_scale_t(num_ops);
for (int i = 0; i < num_ops; ++i) {
  src_scale_t[i] = factory.zero_tensor(
      {static_cast<uint64_t>(M), static_cast<uint64_t>(1)},  // per-token {M, 1}
      data_type_t::f32);
  src_t[i] = factory.uniform_dist_tensor(
      {static_cast<uint64_t>(M), static_cast<uint64_t>(K_in)},
      data_type_t::bf16, 2.0, /*transposed=*/false,
      src_scale_t[i], tensor_t{});
}

// ─────────────────────────────────────────────────────────────────────
// (2) Op1 + Op2 weights — pre-quantize a BF16 reference to S8 with a
//     per-channel F32 scale via `quant_params_compute`.
// ─────────────────────────────────────────────────────────────────────
std::vector<tensor_t> w1_s8(num_ops), w1_scale(num_ops), w1_zp(num_ops);
std::vector<tensor_t> w2_s8(num_ops), down_scale(num_ops), down_zp(num_ops);
for (int i = 0; i < num_ops; ++i) {
  // Op1 weight: [K_in, N_gate_up], per-channel scale {1, N_gate_up}.
  auto w1_ref = factory.uniform_dist_tensor(
      {static_cast<uint64_t>(K_in), static_cast<uint64_t>(N_gate_up)},
      data_type_t::bf16, 2.0);
  quant_params_compute(factory, w1_ref,
                       data_type_t::bf16, data_type_t::s8,
                       /*scale_dims=*/{1, N_gate_up},
                       data_type_t::f32,
                       w1_scale[i], w1_zp[i], &w1_s8[i]);

  // Op2 weight: [K_down, H], per-channel scale {1, H}.
  auto w2_ref = factory.uniform_dist_tensor(
      {static_cast<uint64_t>(K_down), static_cast<uint64_t>(H)},
      data_type_t::bf16, 2.0);
  quant_params_compute(factory, w2_ref,
                       data_type_t::bf16, data_type_t::s8,
                       /*scale_dims=*/{1, H},
                       data_type_t::f32,
                       down_scale[i], down_zp[i], &w2_s8[i]);
}

// ─────────────────────────────────────────────────────────────────────
// (3) Pull raw pointers + per-call vectors for the dispatcher.
// ─────────────────────────────────────────────────────────────────────
std::vector<const void *> srcs(num_ops), wei1_p(num_ops), wei2_p(num_ops);
for (int i = 0; i < num_ops; ++i) {
  srcs[i]   = src_t[i] .get_raw_handle_unsafe();   // bf16 source
  wei1_p[i] = w1_s8[i] .get_raw_handle_unsafe();   // s8 gate+up
  wei2_p[i] = w2_s8[i] .get_raw_handle_unsafe();   // s8 down_proj
}

std::vector<bfloat16_t> d1_dst_buf(num_ops * M * N_gate_up);
std::vector<bfloat16_t> d2_dst_buf(num_ops * M * H);
std::vector<void *> dst1_p(num_ops), dst2_p(num_ops);
for (int i = 0; i < num_ops; ++i) {
  dst1_p[i] = d1_dst_buf.data() + i * M * N_gate_up;
  dst2_p[i] = d2_dst_buf.data() + i * M * H;
}

const std::vector<char>  layout(num_ops, 'r');
const std::vector<bool>  transA(num_ops, false),  transB(num_ops, false);
const std::vector<int>   Ms(num_ops, M), Ns(num_ops, N_gate_up), Ks(num_ops, K_in);
const std::vector<float> alpha(num_ops, 1.0f),    beta(num_ops, 0.0f);
const std::vector<int>   lda(num_ops, K_in), ldb(num_ops, N_gate_up),
                         ldc(num_ops, N_gate_up);
const std::vector<bool>  is_wc(num_ops, true);    // WOQ requires const weights
const std::vector<const void *> no_bias(num_ops, nullptr);

// ─────────────────────────────────────────────────────────────────────
// (4) Op1 matmul_params — dynamic INT8 contract.
//     `dtypes.compute = s8` arms `reorder_quantization_wrapper`'s
//     BF16→S8 reorder; the kernel writes per-token scales into
//     `src_scale.buff` (which we attached in step (1)) at runtime.
// ─────────────────────────────────────────────────────────────────────
std::vector<matmul_params> params(num_ops);
for (int i = 0; i < num_ops; ++i) {
  auto &p = params[i];
  p.dtypes.src     = data_type_t::bf16;
  p.dtypes.wei     = data_type_t::s8;
  p.dtypes.dst     = data_type_t::bf16;
  p.dtypes.compute = data_type_t::s8;
  p.dynamic_quant  = true;
  // Pull src_scale.{buff, dt, dims} from the bf16 source tensor's
  // attached quant metadata (set by `uniform_dist_tensor(..., scale, …)`).
  p.quant_params.src_scale.buff = src_t[i].get_quant_scale_raw_handle_const();
  p.quant_params.src_scale.dt   = src_t[i].get_quant_scale_data_type();
  auto src_sz = src_t[i].get_quant_scale_size();
  p.quant_params.src_scale.dims.assign(src_sz.begin(), src_sz.end());
  // Pull wei_scale from the s8 weight tensor.
  p.quant_params.wei_scale.buff = w1_s8[i].get_quant_scale_raw_handle_const();
  p.quant_params.wei_scale.dt   = w1_s8[i].get_quant_scale_data_type();
  auto wei_sz = w1_s8[i].get_quant_scale_size();
  p.quant_params.wei_scale.dims.assign(wei_sz.begin(), wei_sz.end());
}

// ─────────────────────────────────────────────────────────────────────
// (5) Gated activation between Op1 and Op2 (swiglu_oai_mul halves the
//     N_gate_up columns down to `dim`, so K_down = dim for Op2).
// ─────────────────────────────────────────────────────────────────────
grp_matmul_gated_act_params act{};
act.act = grp_matmul_gated_act_t::swiglu_oai_mul;

// ─────────────────────────────────────────────────────────────────────
// (6) Op2 quant — only the down_weight scale is per-pass and needs
//     a dedicated carrier on `fused`.  Op2's `dynamic_quant`,
//     `dtypes.compute = s8`, and per-token `src_scale.dims = {M, 1}`
//     are inherited from `params[i]` by the fused-MoE setup loop
//     in `group_matmul_fused_moe.cpp` — same scheme on both passes
//     by construction.  Op2's source is the activated Op1 output
//     (BF16 intermediate), so the dispatcher leaves the inherited
//     `src_scale.buff = nullptr` and the kernel allocates the
//     per-token F32 reorder scratch internally.
// ─────────────────────────────────────────────────────────────────────
grp_matmul_fused_moe_params fused;
fused.down_weight = wei2_p;
fused.N_down      = std::vector<int>(num_ops, H);
fused.ldb_down    = std::vector<int>(num_ops, H);
fused.bias_down   = no_bias;
fused.dst_down    = dst2_p;
fused.ldc_down    = std::vector<int>(num_ops, H);

fused.down_scale.resize(num_ops);
for (int i = 0; i < num_ops; ++i) {
  auto &q = fused.down_scale[i];
  // Per-channel F32 wei_scale attached to the S8 down_weight tensor.
  q.buff = w2_s8[i].get_quant_scale_raw_handle_const();
  q.dt   = w2_s8[i].get_quant_scale_data_type();
  auto sz = w2_s8[i].get_quant_scale_size();
  q.dims.assign(sz.begin(), sz.end());
}
// (Symmetric S8 → leave fused.down_zp empty.)

// ─────────────────────────────────────────────────────────────────────
// (7) Single fused-MoE call.
// ─────────────────────────────────────────────────────────────────────
status_t st = group_matmul_direct(
    layout, transA, transB, Ms, Ns, Ks, alpha,
    srcs, lda, wei1_p, ldb, no_bias, beta,
    dst1_p, ldc, is_wc, params,
    /*moe_postop=*/nullptr,
    &act,        // swiglu_oai_mul between Op1 and Op2
    &fused);     // dynamic INT8 on Op2 via the new fields

// After the call:
//   * `dst1_p[i]` holds the activated [M, dim] intermediate
//     (first `dim` cols are the gated output; cols [dim, 2*dim) are
//     left-over raw matmul state — caller should not read those).
//   * `dst2_p[i]` (= fused.dst_down[i]) holds the final
//     [M, H] down_proj output per expert.
//   * `src_scale_t[i].get_raw_handle_unsafe()` holds the Op1 runtime
//     per-token scales the kernel computed during the BF16→S8 reorder
//     (useful for diagnostics / activation-aware calibration).
```

What the dispatcher actually does under the hood for this call:
1. Validates all per-vector sizes + the new `down_scale` / `down_zp` size guards in `group_matmul_fused_moe.cpp`.
2. **Pass 1** — runs `group_matmul_execute` for Op1.  Whether auto-select picks ALGO 3 (N-tile) or ALGO 1 (sequential_execute) depends on `num_ops` / `num_threads` / `max_M` (see [Auto-select decision](#strategy-selection)); both are correct because dynamic INT8 with row-local source granularity (`{M, 1}` per-token) is supported on both algos.  On ALGO 3, `n_tile_execute`'s pre-OMP hoist runs `reorder_quantization_wrapper` once per expert to produce an S8 src + per-token scale buffer; the per-tile threads then run the S8×S8 GEMM in parallel.  On ALGO 1, `execute_expert_slice` → `reorder_quantization_wrapper` does the same reorder inline per expert.  Activation is fused inline (`swiglu_oai_mul` on the BF16 epilogue) in both paths.
3. **Pass 2** — Op2 setup builds `scratch.params_down[i]` by **inheriting** `dtypes.compute` and `quant_params.src_scale.{dt, dims}` from `params[i]` and **deriving** `dynamic_quant` from its own (always float) source, then copying `fused.down_scale[i]` into `params_down[i].quant_params.wei_scale` (and `fused.down_zp[i]` into `wei_zp` if present).  `src_scale.buff` is left `nullptr` so `reorder_quantization_wrapper` allocates the per-call F32 scratch sized from the `{M, 1}` dims, reorders the activated BF16 intermediate to S8, then runs the S8×S8 down_proj.  Same dispatch path as Op1.
4. Returns `status_t::success`; `dst2_p` holds the final BF16 output.

Set `ZENDNNL_API_LOG_LEVEL=3` to see the dispatch trail; the per-call summary will read:

```
[GRP_MATMUL Level1] num_ops=4 mode=fused_moe_2pass(op1=sequential_execute,op2=sequential_execute)
                    threads=… dtype=bf16>s8>bf16 layout=r transA=N transB=N alpha[0]=1 beta[0]=0
                    wconst[0]=1 lda[0]=32 ldb[0]=64 ldc[0]=64 N[0]=64 K[0]=32 M=[16,16,16,16](sum=64)
                    fused=[act=swiglu_oai_mul,down_proj=N_down[0]=32] sequential_chain=0 …
```

## Routed fused-MoE direct API

`routed_fused_moe_direct` accepts one dense token matrix plus expert-stacked
projection and routing descriptors. The library gathers routed rows and owns
fast-versus-generic dispatch:

- eligible DA8W8 calls use the routed tiny-GEMM executor for both prefill and
  decode;
- valid configurations outside that fast envelope use the unchanged vector
  `group_matmul_direct` implementation internally;
- malformed pointers, dimensions, strides, quantization metadata, or routing
  IDs return their normal error status instead of falling back.

`ZENDNNL_ENABLE_ROUTED_MOE` defaults to `1`, so eligible calls use the fast
executor. Set it to `0` to skip the fast executor and exercise the same
internal vector fallback. This does not bypass common validation and does not
select a grouped algorithm: `ZENDNNL_GRP_MATMUL_ALGO` remains authoritative for
the fallback.

N-tile flat parallel (`ZENDNNL_GRP_MATMUL_ALGO=4` for both phases, or
`ZENDNNL_GRP_MATMUL_AUTO_DECODE_ALGO=4` / `ZENDNNL_GRP_MATMUL_AUTO_PROMPT_ALGO=4`
for one) owns the routed calls of its phases: it runs them on the N-tile
flat-parallel executor in `group_matmul/multi_expert/ntile_flat_parallel`, with
its own kernels over weights in the native BRGEMM layout, and a call it cannot serve fails with
`status_t::unimplemented` and the reason in the API error log instead of running
on another path. A call is a decode call while no expert has more than 64 rows,
else a prompt call. It serves DA8W8, W4A8 and BF16 experts, and FP16 experts on
CPUs with AVX-512 FP16, of any hidden and intermediate size and any expert
count, under SiLU, GELU and SwiGLU-OAI, with BF16, F32 or F16 biases on either
projection. DA8W8 takes per-channel or per-group weight scales and W4A8
per-group ones, in groups of whole K quads (DA8W8) or octets (W4A8) that
divide K, and each quantized projection takes one source scale per token
(`src_scale` dims `{num_tokens, 1}`) or one per token and weight scale group
(`{num_tokens, G}`), which its tokens are quantized to. A DA8W8 or W4A8
layer's token rows are BF16 or, as llama.cpp gives them, F32; a BF16 or FP16
layer's are its own type. Each projection of a DA8W8 or W4A8 layer may carry
one destination scale (`dst_scale`, one F32, BF16 or F16 value) with one S32
zero point (`dst_zp`) or none, which its outputs take as `v * scale + zp`,
as AOCL-DLP (ALGO 1) and the native BRGEMM apply them to an INT8 call's
outputs: W13's before its activation, W2's before the reduce. The scale
joins the rows' source scales and the zero point the bias, so f32 outputs
agree with ALGO 1's to rounding while a row's source scale times the
destination scale is a normal F32: past F32's largest values (rows within
that factor of them, or a caller's S8 scales as large) the outputs
overflow, and below its smallest normal values they lose precision or
flush to zero, where ALGO 1's need not.

Its weights are the native BRGEMM layout of the matmul (`native_brgemm`
prepacks, `matmul_native/common/native_pack.hpp`): each expert's weight in
blocks of 32 output columns, in the weight's own column order, grouped along K
for the kernels' dot products (an s8 block ending in its column sums). It
packs raw weights with the native packer, and reads the caller's native
prepacks (`mem_format_b = 'r'` with a `native_brgemm` or `any` reorder format,
each expert's weight packed by the native reorder as for the matmul) in place,
without a copy; it keeps beside them only the weight sums and FP32 weight
scales per column and scale group of DA8W8 and W4A8 (`pack/nr32_pack.hpp`).
It reads GGML packs (`pack_format_b = 1`) of Q8_0 (S8 weights) and Q4_0 (S4
weights, plain or in 8-row superblocks), `[N, K]` rows K apart with K a
multiple of 32, as their unpack holds them: the raw weight and the BF16
scales, one per 32 along K, that the generic route reads too
(`unpack_ggml_weights_and_cache`, whose buffers stay until a clear that
flushes N-tile flat parallel first). GGML packs are constant and their
unpacks stay in that cache whatever the weight cache mode, on N-tile flat
parallel as on the generic route (a call at mode 0 packs for itself from
the kept unpack), so a host that reloads GGML packs at the same addresses
calls `clear_matmul_weight_caches()` first. Their packs are made from the
unpack once; a call that finds them kept reads neither the GGML pack nor the
unpack. Each operation's own `weight_cache_type` caps N-tile flat parallel
on GGML packs as on other weights: below 1 the call packs for itself, below
2 it writes no image. At weight cache mode 2, while N-tile flat parallel is
requested for both phases under `ZENDNNL_MATMUL_ALGO=3`, the native image is
written into the unpack's buffer, the library's, whatever the weight type, so
a layer keeps one copy of its weights beside the caller's GGML packs. It fails Q4_K packs
(`ggml_q4_k_weights`), GGML packs of another layout (`ggml_weight_layout`)
and GGML packs a call may change (`ggml_weights_not_const`). Other
libraries' packs fail with their reason (`custom_kernel_prepacked_weights`,
`aocl_prepacked_weights`), as does a call mixing raw weights, prepacks and
GGML packs (`mixed_weight_layouts`). Each weight format is
one row of N-tile flat parallel's format table (`formats/formats.hpp`), kept in
its own directory under `formats/` beside its kernels: how the layout stores
it and its scales, the sources and outputs its kernels take, their rows
per call, and the functions that pick its kernels. A call finds its
row by its weight type, the type of the rows its kernels read and its scales'
encoding, so formats may share a weight type; the packs, the plans and both
APIs' checks read the row (the executor's `README.md` lists its files and the
steps to add a weight format). Nothing else about a call (its activation, a
bias, the batch) enters the pack, so one pack serves every activation: the
kernels read SwiGLU-OAI's interleaved (gate, up) pairs from one block, and
SiLU's and GELU's gate and up halves from blocks `I` columns apart.
DA8W8 and W4A8 tokens are quantized once and copied to their slots. Each
expert's rows are cut into blocks of at most 64, and both
projections into units of whole kernel blocks of columns that every thread
takes from one queue, W13 before W2: a decode call's units each cover one
block, and a prompt call's units cover a run of an expert's blocks (a heavily
routed expert is cut into several runs) and sweep them against one L2-sized
chunk of columns at a time, so a unit streams each of its weights once. A
decode call whose weights come to 4 MiB or more per thread shares its units:
a unit's thread takes its columns in up to four chunks of whole kernel
calls, and a thread left without units takes the chunks still free of the
units still running, W13 units first and, where the threads run their own
units first, those of its own L3 domain's threads before the others' (which
takes the team's threads as pinned to the cores in order), so the threads end
the call closer together. A
prompt call's queue takes turns between its heaviest and lightest experts'
units, so compute-bound units run beside weight-streaming ones.
On CPUs where they pay, those whose INT8 dot products issue more than 1.5
times the faster of BF16's and FP32's rates as group matmul measures them once
per process (Zen 6, AMD family 1Ah models 50h-5Fh, among the CPUs measured so
far), DA8W8 layers run the kernels that read source bytes already XOR-ed with
0x80;
`ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG` can set it (`u8_src`), with
N-tile flat parallel's other settings. N-tile flat parallel keeps one
pack per expert weight for routed and grouped calls alike. The first routed
call on a layer, of either phase, takes all of the layer's experts' packs,
packing only the weights no N-tile flat parallel call has packed, so a layer whose weights a
grouped call already read packs nothing; a call with another activation or
bias type plans its tiles over the same packs. The packs stay until
`group_matmul_routed_moe_flush_weight_cache()` or
`clear_grp_matmul_weight_caches()`, either of which drops every N-tile flat parallel pack.
The routed flush waits for the routed calls in flight, N-tile flat parallel's included, and
holds new ones until it returns, so none rewrites the weights it packs or reads
the caller's biases after it. It doesn't wait for grouped calls, so grouped
calls on weights the host will reload or free in place must return before
either flush is called: an N-tile flat parallel grouped call that reaches
`group_matmul_direct` after a flush packs the bytes it finds and keeps those
packs, even when the host made it before the flush. A grouped call already
inside the API while a flush runs finishes on packs made for it alone and
leaves none of them, nor its call site, behind. A pack's blocks and sums depend on the weight
alone: a layer seen with other weight-scale pointers or scale groups keeps
its weights' packs and gives them its new scales, and each weight keeps the
last scales a call gave it, so moved scale tensors cost a copy of the scales,
not a repack. New values at the same addresses are not seen until a
flush. Calls of a phase N-tile flat parallel is not requested for follow the policy above.
A call that requests N-tile flat parallel fails, with its reason in the API log and before
writing anything, for weights packed by another
library (`custom_kernel_prepacked_weights`, `aocl_prepacked_weights`,
`prepacked_weights`: native BRGEMM prepacks and GGML Q8_0 and Q4_0 packs are
served; Q4_K packs fail with `ggml_q4_k_weights`, and a layer of GGML and
other weights with `mixed_weight_layouts`), alpha other than 1 (`alpha`), zero points
other than one S32 destination zero point with its scale (`zero_points`), a
destination scale of a BF16 or FP16 layer or of more than one value
(`destination_scale`), post-ops
(`post_ops`), a bias type other than BF16, F32 or F16 (`unsupported_bias`),
types other than those above, with outputs of the experts' type or F32 (an
F32 output's W2 reads W13's F32 rows) (`unsupported_types`,
`scales_on_16bit_weights`), weight or source scales other than those above
(`unsupported_weight_scale`, `unsupported_source_scale`), projections of
different weight types (`mixed_weight_types`), or a column-major,
transposed or reordered source (`column_major_source`, `transposed_source`,
`reordered_source`: `mem_format_a` other than `'n'`); for weights another path packed or reordered in
place, by the routed fast executor, AOCL-DLP, oneDNN, the custom kernel or the
native BRGEMM (`inplace_storage`, `reordered_in_place`,
`custom_kernel_inplace`, `weights_packed_in_place`), or weights it cannot read
(`weights_unavailable`, `unsupported_weight`); on a CPU
without the instructions its kernels for the layer's type use (`no_kernel`:
AVX-512 BF16 for BF16, AVX-512 FP16 for FP16, AVX-512 VNNI for DA8W8 and
W4A8), checked before anything is packed; and with `memory_bad_storage` when
an allocation fails, after which the next call tries again. A layer's later
calls report the reason its first call found, until an N-tile flat parallel flush or a
call with other weight-scale pointers: a backend's weight cache clear alone
does not serve it again. It serves every layer shape the API takes: W13
with or without a gated activation, with a down projection of any output
width or without one (the final rows are then W13's activated rows), each
token's slot rows
weighted and summed or, with `reduce_output = false`, each slot's row as it
is; a slot whose expert is not resident (a negative `expert_map` entry, as
under expert-parallel sharding) adds zeros. At weight cache mode 0, or when
a projection's weights may change between calls (`weight_is_const` false),
a call packs its experts with rows for itself and keeps nothing. At weight
cache mode 2, while N-tile flat parallel is requested for both phases under
`ZENDNNL_MATMUL_ALGO=3`, a call writes the native image of each BF16, FP16
or S4 expert into the expert's buffer where it fits (see
`ZENDNNL_MATMUL_WEIGHT_CACHE` above) and reads it there from then on. Weights of either layout
(`trans_weight` true or false) and a source layout of `'r'` or `'R'` are
served, raw or as the caller's native BRGEMM prepacks: one per expert, the
native layout's size (`native_packed_bytes`) apart, or
`wei_buffer_capacity_bytes` apart when that is set. While N-tile flat parallel is requested for either phase, the fast executor and the
generic route pack the layer's raw weights out of place, because N-tile flat parallel packs
from them.

N-tile flat parallel also owns the grouped `group_matmul_direct` calls of
its phases (the phase from the largest M of the active operations), one
source per operation or a single operation: every call but a sequential
chain, whose operations are dense matmuls one after another and run on the
matmul API under every ALGO. Each
operation's rows stand for an expert's: it runs them on the same engine and
packs as routed calls, in one parallel region, with the gated activation fused
into W13 and, when the call
carries them, the fused-MoE down projection and the weighted reduce, and fails
a call it cannot serve with `status_t::unimplemented` and the reason in the
API error log, before writing anything. The operations with rows must share
their shapes, types and scale layouts. It serves BF16 and FP16 experts; DA8W8
and W4A8 experts on BF16 or F32 rows (llama.cpp's) it quantizes per row or
per (row, weight scale group), as the dims of the call's `src_scale`
(`{M, 1}` or `{M, G}`) say,
writing the scales to a `src_scale` buffer the call passes, and DA8W8 experts
on the caller's S8 rows with per-row, per-tensor or per-(row, group) scales;
with weight scales per tensor, per channel or per group (whole K quads for
DA8W8, octets for W4A8). A per-group source pairs with the weight's groups;
a fused call quantizes its intermediate per W2 group when the source is per
group and W2 has groups, else per row. BF16, F16 or F32 biases; outputs of
the experts' type (BF16, or F16 for FP16 experts) or F32, Op2 then reading
Op1's F32 rows requantized or converted to its type; Op1 into the
caller's `dst` (with a gated activation, the activation's `N / 2` columns of
each row, at any stride that holds them; the rest of a wider row is not
written) or, for a fused call, the library's rows; and Op2 into `dst_down` or,
when the source rows are of the output type, the caller's source rows (a
fused call on 16-bit rows with an F32 output passes `dst_down`). An
operation of DA8W8 or W4A8 experts may carry one destination scale (one F32,
BF16 or F16 value) with one S32 zero point or none, which its Op1 outputs
take as `v * scale + zp` before the activation, as on the MoE API; Op2 takes
none, as the generic route's fused Op2 takes none. It fails a call with
post-ops, other
zero points, destination scales of BF16 or FP16 experts or of more than one
value, alpha other than 1, beta other than 0, a transposed or
column-major source, a reordered source (`mem_format_a` other than `'n'`,
`reordered_source`), other libraries' packs (AOCL-reordered, custom-kernel
or GGML Q4_K; GGML Q8_0 and Q4_0 packs are served), weight-only S4, F32
sources of BF16 or FP16 experts, F32 weights, or MXFP4, and on a CPU
without its kernels. A fused call's down weights have its gate/up weights' layout: raw,
native BRGEMM prepacks or GGML packs of the same block format when those
are. Prepack extras that come without
their `params` are taken to be raw weights of the call's types, which a call
on native prepacks or GGML packs does not pack; nor does a call pack an extra
whose own `params` ask for weight cache mode 0. At weight cache mode 0, or when an
operation's weights may change between calls, a call packs its operations'
weights for itself and keeps nothing. Each expert weight is packed the
first time an N-tile flat parallel call of either API reads it, and a grouped call packs its
prepack extras' weights (`matmul_params::total_matmul`) with its own, DA8W8
and W4A8 extras that come without their weight scales included: their
scales join the pack the first time a call gives them. The pack, keyed by
the weight and its shape, serves every later routed or grouped call of that
weight and stands for it until either flush above: new values at the same
addresses are not seen until then; a call with other weight scales replaces
the scales the pack holds. A grouped call finds its experts' packs and its
tile plans through its call site, the weights it names (its operations' and
its extras', in any order) with its activation and source scale form, which a
later call naming the same weights so finds again; a call that
gives an expert other scales drops every call site, so no site keeps a pack
the store has replaced. While N-tile flat parallel is requested for either phase, the other
phase's grouped calls write no weight in place.

The generic route preserves the vector API's performance-sensitive contracts,
not just its numerical behavior. Per-projection `lowoha_algo`, thread count,
weight-cache mode, packing format, and quantization metadata pass through
unchanged. Weight vectors use the established active-prefix plus inactive-tail
layout and advertise `active_matmul`/`total_matmul`, so eager prepack still
warms every expert even when only a few receive tokens. Symmetric DA8W8
fallbacks with a contiguous BF16 token source quantize each unique token once
and scatter the S8 row plus scale to its selected experts, matching the
framework's previous grouped call and avoiding top-k-repeated quantization.
This is the path used by valid fast-ineligible configurations such as
bias-bearing GPT-OSS with interleaved `swiglu_oai_mul`.

The API supports primary-only, primary plus gated activation, two projections,
and the normal W13 → gated activation → W2 pipeline. It can write either one
router-weighted row per token or one row per routed slot. Projection
`matmul_params` carry dtype, quantization, algorithm, packing, cache, and thread
configuration; no separate top-level thread count is required.

Each `group_matmul_projection_params` may also declare
`wei_buffer_capacity_bytes`: the writable byte capacity at each expert's weight
slice. A value of `0` means only that expert's logical extent is guaranteed.
For the routed fast executor, a larger capacity is also the source stride
between experts: the one-time pack reads only each expert's logical rows,
skips the trailing padding, and writes the existing contiguous routed layout.
The routed pack remains out-of-place. When a call enters the generic fallback,
ZenDNN forwards the primary value through
`matmul_params::wei_buffer_capacity_bytes` and the secondary value through
`grp_matmul_fused_moe_params::down_wei_buffer_capacity_bytes`, allowing the
existing group-Matmul cache policy to make its normal in-place eligibility
decision.

Because the API owns its projection scratch, both projection `beta` values
must be zero. `skip_weighted` is valid only for `topk == 1`. Raw and GGML
expert stacks are sliceable from their base pointer, and so are native BRGEMM
prepacks (`mem_format_b == 'r'` with a `native_brgemm` or `any` reorder
format): one per expert, made by the native reorder, the native layout's size
(`native_packed_bytes`) apart, or `wei_buffer_capacity_bytes` apart when that
is set. Other backend-preordered `mem_format_b == 'r'` weights require an
expert byte stride and are therefore not accepted by this no-stride contract.
The generic route keeps a layer of native prepacks off the fused grouped call
and runs its projections one at a time, each on its own quantization and
cache settings; so it does a layer of GGML packs whose projections differ in
block format (`ggml_type` or `is_superblock`), as the fused call reads the
down weights by the gate/up weights' format.
Non-reduced slot output is unweighted.

```cpp
status_t routed_fused_moe_direct(char layout_src, bool trans_src,
        const void *token_src, int token_src_ld, int num_tokens,
        int num_experts, int topk, void *moe_output, int moe_output_ld,
        const group_matmul_projection_params &primary,
        const group_matmul_routing_params &routing,
        const group_matmul_projection_params *secondary = nullptr,
        const grp_matmul_gated_act_params *gated_act = nullptr);
```

## Notes and best practices

1. **Vector lengths**: By default all per-op vectors must have length `num_ops = M.size()`; `src` length selects the mode.  When the [framework prepack-extras contract](#framework-prepack-extras-contract) is engaged (`params[0].active_matmul > 0`), the dispatcher accepts weight-side vectors of size `>= active_matmul` while input-side vectors stay at `M.size()`.
2. **Chaining**: In sequential mode `K[i+1] == N[i]`.
3. **Parallel independence**: Each op uses its own `src[i]`, `weight[i]`, `dst[i]`.
4. **MoE**: Pass `nullptr` when not needed. When enabled, provide `row_ptrs` (built during scatter) and `topk_weights`.
5. **Gated activation**: Pass `nullptr` when not needed. When enabled, N must be even and dst dtype must be FP32, BF16, or F16.  Applied after GEMM, before MoE weighted-reduce.
6. **Custom microkernel (FP16)**: Under ALGO 3 with `ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL=1` and `_CUSTOM_KERNEL_F16=1`, homogeneous `f16:f16:f16` (and `f16:f16:f32` with `act = none`) routes through the native AVX-512-FP16 microkernel when the host ISA and build toolchain permit.  Set `_CUSTOM_KERNEL_F16=0` (or the master `_CUSTOM_KERNEL=0`) to force AOCL DLP for FP32-accumulate parity or ISA-poor hosts.  See [Custom microkernel (ALGO 3)](#custom-microkernel-algo-3).
7. **Fused-MoE Op2 quantization**: Op2 (down_proj) uses the **same** quant scheme as Op1 by construction — the dispatcher inherits `dtypes.compute` and `quant_params.src_scale.{dt, dims}` from `params[i]` into Op2's internal `params_down[i]`, and derives `dynamic_quant` from Op2's own source (always Op1's float intermediate) rather than inheriting it, so a pre-quantized `s8` Op1 source still yields a correctly quantized Op2.  The only Op2-specific quant artefact is the down_weight scale (because `down_weight[i]` is a different tensor from Op1's `weight[i]`), carried via the new optional `fused.down_scale` and `fused.down_zp` vectors (see [Op2 quantization](#op2-quantization-optional)).  Both default to empty for backward compatibility.  Use WOQ-S4 or dynamic INT8 on Op2 — pure WOQ-S8 (BF16 src + S8 wei + only `wei_scale`) is rejected by AOCL DLP's `is_woq` gate (s4 / u4 only).
8. **Tiled algos (2/3)**: Both require row-major layout, uniform per-expert dtypes, and standard unpacked A/B. ALGO 2 (M-tile, `m_tile_safe`) additionally supports the full quantization stack — weight-only (S4 sym, U4 asym), static W8A8 (per-tensor / per-channel / per-group / per-token), and **dynamic INT8** (BF16/F32 source quantised at runtime; per-token `{M, 1}` and per-group `{M, G}` activation scales only) — and most post-ops. It blocks: packed B, softmax/pooling, and dynamic-quant with non-row-local source granularity because the per-thread reorder would race on shared scale/zero-point buffers and use slice-local statistics. ALGO 3 (N-tile, `n_tile_safe`) supports buffer-free element-wise post-ops plus the documented row-local INT8 quantization pairings, including supported per-token/per-group source and per-channel/per-group weight scales. It rejects incoherent granularity pairings, incompatible zero-points, pre-reordered weights, and other buffer-bearing post-ops, then falls back safely according to the selected policy.
