
(Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.)

# ZenDNNL Runtime Environment Variables

This document lists all environment variables available for configuring ZenDNNL at runtime.

---

## Configuration File

| Variable | Description | Default | Valid Values |
|----------|-------------|---------|--------------|
| `ZENDNNL_CONFIG_FILE` | Path to a JSON configuration file. When set, configuration is loaded from this file instead of individual environment variables. | None | Valid file path to a JSON config file |

---

## MatMul Algorithm Configuration
| Variable | Description | Default | Valid Values |
|----------|-------------|---------|--------------|
| `ZENDNNL_MATMUL_ALGO` | Selects the MatMul algorithm/kernel to use for 2D matrix multiplication | unset (`none`): supported BF16×BF16, F32×F32, F16×F16, INT8, and eligible DA8W4 default to `native_brgemm_blocked`; A16W4 retains its main-flow kernel | `auto` (auto_tuner)<br>`0` (dynamic_dispatch)<br>`1` (aocl_dlp_blocked)<br>`2` (onednn_blocked)<br>`3` (native_brgemm_blocked; native is preferred for supported single MatMul calls. A native-prepacked call that native cannot serve fails closed, except A16W4 WOQ, which is unreordered once and cached in AOCL-DLP form. Raw-weight safe refusals retain the normal fallback. Batched calls use `ZENDNNL_BMM_ALGO`; grouped BF16 and INT8 unreorder native prepacks to temporary plain weights, then derive cached CK when eligible and cached AOCL-DLP otherwise.)<br>`4` (aocl_dlp)<br>`5` (onednn)<br>`6` (native_brgemm; transient/nonblocked native execution, with the same native-prepacked WOQ-only exception)<br>`7` (batched_sgemm, AOCL-DLP's batch GEMM for batched calls; a single call runs on AOCL-DLP)<br>`8` (auto_tuner)<br>`9` (reference)<br>`11` (moe_custom_kernel, the algorithm of group matmul's MoE custom kernel: a single call on a weight packed for that kernel returns failure, and a single call on any other weight runs on AOCL-DLP)<br>Any other value, `-1` included, names no algorithm and does not select the default: a single call without a per-call `lowoha_algo` then runs on `aocl_dlp` (`reference` in a build without AOCL-DLP) |

> With an `any` input tag, values `1`, `3`, and `11` also select the
> matching prepack format: AOCL-DLP, native BRGEMM, and MoE custom-kernel
> respectively. Unset/other values retain the contract-aware default
> (BF16/F32/F16/INT8/DA8W4 native when ISA-supported; A16W4 AOCL-DLP).
> Explicit API
> `format_tag` / `lowoha_algo` values outrank this environment setting. The
> only legal explicit pairs are
> `aocl_dlp`/`aocl_dlp_blocked`, `native_brgemm`/`native_brgemm_blocked`, and
> `moe_custom_kernel`/`moe_custom_kernel`; a mismatch fails before execution.
> The tag is input-only and the same descriptor is passed to reorder and
> MatMul. `any` A16W4 is already AOCL-DLP. Explicitly native-packed A16W4 WOQ
> uses the existing native-to-AOCL adapter. Other unsupported native-prepacked
> consumers fail closed.

| `ZENDNNL_MATMUL_NATIVE_CONFIG` | Developer override of the native BRGEMM's plan (ALGO 3): clauses `[filters:]key=value,...` separated by `;`, the first clause whose filters hold applies to a call. A call whose N is not a multiple of 32 matches `n` on its width padded to whole 32-column blocks, which the `[MATMUL.NATIVE_BRGEMM]` line shows as `padded_n=`. A call on s4 weights matches `dtype=s4` and `group` on its group size (`group` is 0 for other weights); a call on a GGML weight the call unpacked matches the GGML format instead, `dtype=q4_0`, `q8_0` or `q4_k` (see [Native BRGEMM](operator/low_overhead_operator/lowoha_matmul_operator.md#native-brgemm)). `int8_scheme` is `per_group` for a call on s8 weights whose weight or source scales come in groups of K and for a call on s4 weights, `per_channel` for any other. A bad clause is dropped with one warning; a setting that is illegal for a call is dropped for that call, with one warning the first time; a call never fails because of either. Read once, at the first native call. Takes precedence over `ZENDNNL_MATMUL_NATIVE_TUNING_FILE`. | unset (built-in plan) | e.g. `nr=16,mb=24` or `m=1-16,n=4096:nr=16;dtype=s8:int8_mr=8` |

| `ZENDNNL_MATMUL_NATIVE_F16_ACCUM` | How the native BRGEMM (ALGO 3) accumulates f16 × f16 calls on a CPU with AVX512-FP16. `f16` runs them on its AVX512-FP16 kernels, which read the f16 source as it is and multiply-add in f16, 32 lanes to an instruction, over blocks of 256 K steps, each block's sum added to an f32 sum: a block's rounding error is bounded by its own length whatever K while its partial sums stay in the normal range of f16 (above 65504 a partial sum overflows to infinity; below 2⁻¹⁴ each step is off by up to 2⁻²⁵, so a block of 256 products of 2⁻¹³ × 2⁻¹³ gives 0 instead of 2⁻¹⁸), and the bits do not depend on the plan. `f32` keeps them on the kernels that widen the source and the weight to f32 and add one f32 fused multiply-add per K step, which keep such small products, which a CPU without AVX512-FP16 (or a build whose compiler lacks the AVX512-FP16 intrinsics) always runs, `f16` being ignored there. Case-insensitive; another value keeps the default with one warning. The `[MATMUL.NATIVE_BRGEMM]` line of an f16 call names its kernels (`kernels=f16_ph` or `kernels=f16`). Read once, at the first native call. | `f16` | `f16`, `f32` |
| `ZENDNNL_MATMUL_NATIVE_TUNING_FILE` | Path of a tuning file for the native BRGEMM (ALGO 3): versioned JSON (`zendnnl-native-brgemm-tuning`) with a hardware match by CPU fields and ranges (of them `cores`, the physical cores of the process's CPU set, read once by the thread of the first native call, where it holds the default team of `omp_get_max_threads()` threads at the first call into the library, whatever team a call then runs, else the machine's; a binding that puts the team on fewer cores of the set does not lower it), entries (a problem match and a plan setting) and rules, as the offline tuner `tools/native_brgemm_tuning` writes it: version 2, or version 3, which also carries the machine model the file's plans were tuned under (each compute path's rate, latency and accumulator chains and the memory terms, from the op perf probe run on that machine), applies to that one CPU only and stays in the run directory that made it; a call whose N is not a multiple of 32 matches `n`, and the rule features computed from N, on its padded width (`padded_n=` on the `[MATMUL.NATIVE_BRGEMM]` line); an entry's `int8_scheme` keeps an entry of s8 weights to calls of per-channel or of grouped scales, as in `ZENDNNL_MATMUL_NATIVE_CONFIG`. A file that is unreadable, malformed or made for other hardware is ignored with one warning; a bad entry is dropped with one warning (for the first 16; one line counts the rest). Read once, at the first native call. | unset (built-in plan) | path to a `.json` file |
| `ZENDNNL_BMM_ALGO` | Selects the Batch MatMul algorithm/kernel to use for 3D batch matrix multiplication | `3` (`native_brgemm_blocked`) | `-1` (unset)<br>`0` (dynamic_dispatch)<br>`1` (aocl_dlp_blocked)<br>`2` (onednn_blocked)<br>`4` (aocl_dlp)<br>`5` (onednn)<br>`7` (batched_sgemm)<br>`9` (reference)<br>`3` (native_brgemm_blocked) and `6` (native_brgemm): the tiles of the batched layer run on the native BRGEMM. With no batched algorithm set, `ZENDNNL_MATMUL_ALGO=3` or `6` selects the same tiles. A call that quantizes the source of an s8 weight has its batch quantized once, as for any kernel, and its tiles run on the quantized rows over raw or native-prepacked weights. Native BMM selection is terminal: a form its tiles do not serve returns its status with dst untouched and never falls back to AOCL-DLP. Four-bit weights, AOCL-DLP/GGML packed weights, column-major calls and gated activations are intentionally outside this route; select a non-native BMM algorithm explicitly when those forms must use the normal BMM backend. A batched call carrying a native `reorder_format_tag` runs supported native-BMM forms on those bytes regardless of these algorithm knobs; unsupported shared-weight forms adapt to AOCL-DLP. |
| `ZENDNNL_CACHE_OFF` | Process-wide cache kill switch for covered cache infrastructure. Equivalent JSON knob: top-level `global_cache_off`. | `0` (disabled) | `1`/`true`/`on`/`yes` (force covered caches off)<br>`0`/`false`/`off`/`no` (leave local cache knobs in control) |
| `ZENDNNL_MATMUL_WEIGHT_CACHE` | Weight-reorder caching mode for blocked / auto-tuner algorithms and grouped-matmul custom paths. N-tile flat parallel (see `ZENDNNL_GRP_MATMUL_ALGO`) packs a call's raw weights for that call alone when this is `0` and keeps their native BRGEMM packs out of place at `1`; at `2`, while it is requested for both phases under `ZENDNNL_MATMUL_ALGO=3`, it writes the native layout of a BF16, FP16 or S4 weight into the weight's buffer on the rules of the blocked native BRGEMM below (a prepack extra whose own `weight_cache_type` is below `2` excepted), and keeps the other weights' packs out of place; it reads the caller's native prepacks where they lie under every mode. | `2` (in-place where supported) | `0` (disabled)<br>`1` (out-of-place, enabled)<br>`2` (in-place: reuse the user weight buffer as the reorder destination when the layout is safe, otherwise fall back to out-of-place; the buffer must be writable, so pass a per-call `weight_cache_type` of `1` for read-only weights such as a read-only mmap; auto-downgraded to `1` under auto_tuner / dynamic_dispatch; grouped-matmul AUTO keeps `2` only with prepack, cross-warm, the custom-kernel decode pack and unlimited LRU capacity. A BF16 or FP16 layer of several experts then uses one ALGO 3 custom-kernel layout in both phases and keeps AOCL layouts out-of-place; eligible BF16/FP16 packs may use the caller's buffer. An INT8 / W4A8 ALGO-3 MoE layer uses one out-of-place custom-kernel pack in both phases. Other grouped calls may write only their AOCL prompt reorder in place). INT8 in-place needs `matmul_params::wei_buffer_capacity_bytes` when the blocked size exceeds `k*n` (`0` means exactly `k*n`). A partitioned BMM that shares one weight and has a source zero-point stays out-of-place even when that image already equals `k*n`. A call's `matmul_params::weight_cache_type` caps that call to the lower of this mode and the per-call value; the GGML Q8_0/Q4_0 unpack cache and the W4A8 plain s8 cache that ALGO 3 reads ignore a per-call `0`. The blocked native BRGEMM takes the lower of the two values and rewrites a buffer in place only under `ZENDNNL_MATMUL_ALGO=3`, and then only a bf16, f16 or raw s4 weight, the library's normalization of a GGML pack (the s4 of Q4_0 / Q4_K, the s8 of Q8_0, whose unpack allocates room for the native layout) or an AOCL-DLP blocked prepack whose layout fits the buffer. A weight has one layout, made from the weight alone (no call's M, post-op, thread count or mode changes it), and every call on it reads that layout at every mode, with no other pack of the weight (an M = 1 call on the GEMV kernels of the native BRGEMM, with the tiles' bits, every other M on the native tiles; an M = 1 call whose layout is at most a quarter of the L2 runs on the calling thread): at mode 0 the layout is packed for each call, at mode 1 cached out of place, at mode 2 under `ZENDNNL_MATMUL_ALGO=3` in place where it fits the buffer, else out of place. A bf16, f16 or s4 weight is rewritten only with a contiguous `ldb` (its row length) and N a multiple of 32, and its layout fits when K is even (bf16), at any K (f16) or when K is a multiple of 8 (s4), otherwise only within a stated `matmul_params::wei_buffer_capacity_bytes`. Since mode 2 is the default, a bf16, f16 or s4 weight in a read-only buffer, such as a read-only mmap of a checkpoint, is written to under `ZENDNNL_MATMUL_ALGO=3` unless its calls pass a `weight_cache_type` of `1` (or this variable is `1`). From the first call that rewrites it, the buffer holds the native layout, which only the native BRGEMM and N-tile flat parallel read: a framework that reads, saves, updates or shares the buffer passes a `weight_cache_type` of `1` or `is_weights_const` false from the weight's first call (the matmul operator doc says how to give the buffer its weight again); the first in-place rewrite of a process logs one warning line. An f32 or raw s8 weight (but for a Q8_0 pack's normalization) and a weight whose N is not a multiple of 32 are packed out of place, keeping the raw buffer next to the layout (for an f32 weight, a second K x N x 4-byte copy; the layout of a weight of N below 32 holds 32 columns, about 32 / N times the weight's bytes). A call it hands to the default route under `ZENDNNL_MATMUL_ALGO=3` caches its weight out of place (mode 1 at most), as a later call on the buffer may read it raw on the native BRGEMM, and holds the raw weight until it returns (so does a batched call without a per-call `lowoha_algo`, over every weight it reads): an in-place rewrite of the buffer by a concurrent native call waits for it. |
| `ZENDNNL_MATMUL_CUSTOM_KERNEL` | Routes eligible wide-N `matmul_direct` calls through one-op grouped AUTO: decode-class (`M <= 64`) executes ALGO 3 CK, and a prompt executes the CK prompt tile when `ZENDNNL_GRP_MATMUL_SINGLE_EXPERT_PROMPT_TILE` lists its dtype, else full-weight AOCL while warming the future decode layout. A single-expert call that `ZENDNNL_GRP_MATMUL_SINGLE_EXPERT_PROMPT_TILE` / `..._DECODE_TILE` covers (by default both phases of every dtype) also routes below decode's N-tile count when `..._FORCE_CK` (default `all`) lists its dtype, at any N the custom-kernel pack divides (see the group-matmul notes below): a covered phase executes ALGO 3 CK, and a raw weight routes in both phases so grouped AUTO owns all of its layouts (an AOCL-prepacked weight routes only its covered phases). Supported scalar families are BF16 (BF16 destination), DQ-INT8 (per-token source, per-channel S8 weight scales), W4A8 (per-group S4 weight scales), FP16 (single-expert policy only) and static per-tensor U8×S8 with a positive F32/BF16 source scale, S32 source zero-point, symmetric S8 weights with scalar or per-channel `{N}` / `{1,N}` F32/BF16 scales, and BF16/F32/U8 destination. U8 destination additionally requires a positive F32/BF16 destination multiplier and S32 destination zero-point. Static U8×S8 may use either no post-op, one buffer-free ReLU/sigmoid, or the exact `binary_mul(F32[M,N]) -> binary_add(F32[M,N])` chain. Scalar routing requires the effective backend to resolve to AOCL-DLP blocked; on an AOCL build this includes non-BF16 unset/default calls, BF16 calls handed back by their native default, and explicit `ZENDNNL_MATMUL_ALGO=1`; explicit non-AOCL backends remain configured. Plain and supported caller-prepacked weights retain their representation through AUTO selection. For caller prepack, `mem_format_b='r'` is disambiguated by `matmul_params::reorder_format`; AOCL-DLP, native BRGEMM, and CK-VNNI bytes are never inferred from `lowoha_algo`. Only a validated ALGO-3 custom-kernel path converts supported AOCL-DLP or native-BRGEMM BF16/FP16/INT8/S4 bytes: AOCL unreorders into temporary raw storage and CK packs directly into the final bounded-cache arena, so no persistent raw copy or full-size CK memcpy remains. Plain S8 and dynamic asymmetric INT8 retain the AOCL fallback. Prompt/AOCL and every CK fallback retain the original blocked pointer. Also requires constant weights and compatible cache/threading settings. Equivalent JSON knob: `runtime_variables.matmul.custom_kernel`. | `1` (enabled) | `0` (standard path)<br>`1` (eligible prompt/decode routed through grouped AUTO when the effective backend is AOCL-DLP blocked) |
| `ZENDNNL_DLP_M_HINT` | Expected M dimension for supported AOCL-DLP GEMMs. Equivalent JSON knob: `runtime_variables.matmul.dlp_m_hint`. A valid JSON config replaces environment-variable configuration. | `0` (hints disabled) | Non-negative base-10 integer; `0` disables hints |
| `ZENDNNL_ENABLE_ROUTED_MOE` | Enable the routed-MoE fast executor for eligible calls. Set to `0` to skip the fast executor and use the internal vector `group_matmul_direct` fallback. The grouped fallback still follows `ZENDNNL_GRP_MATMUL_ALGO`. N-tile flat parallel (see `ZENDNNL_GRP_MATMUL_ALGO`) serves the calls of its phases whatever this is set to. Unsupported calls of other phases use the generic fallback regardless of this setting. | `1` (enabled) | `1` (routed fast-then-fallback policy)<br>`0` (disable routed fast and use generic fallback) |
| `ZENDNNL_ZP_COMP_CACHE` | Enable/disable zero-point compensation caching for quantized operations. Forced off when `ZENDNNL_CACHE_OFF=1` or JSON `global_cache_off=true`. | `1` (enabled) | `1`/`true`/`on`/`yes` (enabled)<br>`0`/`false`/`off`/`no` (disabled) |
| `ZENDNNL_ENABLE_POSTOP_CACHE` | Enable/disable AOCL DLP post-op metadata caching for the matmul fast path. When ON, the per-call build of post-op metadata (bias, binary_add, binary_mul, sum scales, src/wei/dst quant scales) is memoized and reused on subsequent calls on the same weight with the same K, N, dtypes, and post-op chain, whatever their M; mutable fields (data pointers, dynamic scale buffers) are refreshed on every hit. When OFF, the cache is cleared on every call and the cold path runs each time. Cached on first read after config resolution. Forced off when `ZENDNNL_CACHE_OFF=1` or JSON `global_cache_off=true`. Recognized spellings are case-insensitive; unrecognized or empty values leave the default untouched. | `1` (enabled) | `1`/`true`/`on`/`yes` (enabled)<br>`0`/`false`/`off`/`no` (disabled) |

> MatMul algorithm ID 10 is retired. Setting `ZENDNNL_MATMUL_ALGO=10` emits
> a warning directing users to ID 3 (`native_brgemm_blocked`).

> **`ZENDNNL_BMM_ALGO` defaults to `3` (`native_brgemm_blocked`).** Set it
> explicitly to another algorithm, or to `-1` to leave it unset and inherit a
> process-wide native MatMul selection.

### Algorithm Details

| Algorithm ID | Name | Description |
|--------------|------|-------------|
| unset | `none` | No algorithm selected (uses default selection logic); setting `-1` does not select it (see `ZENDNNL_MATMUL_ALGO` above) |
| 0 | `dynamic_dispatch` | Dynamic kernel dispatch based on heuristics (supported by LOA) |
| 1 | `aocl_dlp_blocked` | Blocked AOCL DLP algorithm |
| 2 | `onednn_blocked` | Blocked OneDNN algorithm |
| 3 | `native_brgemm_blocked` | Native BRGEMM with cached blocked weights |
| 4 | `aocl_dlp` | AOCL DLP algorithm |
| 5 | `onednn` | OneDNN algorithm |
| 6 | `native_brgemm` | Transient/nonblocked native BRGEMM |
| auto | `auto_tuner` | Auto-tuner (automatically selects best algorithm, supported by LOA) |

---

## Group MatMul Configuration

User-facing knob for `group_matmul_direct` (the grouped GEMM dispatcher used by MoE expert layers and other parallel-GEMM workloads).  See `docs/operator/low_overhead_operator/lowoha_group_matmul_operator.md` for full operator semantics.

| Variable | Description | Default | Valid Values |
|----------|-------------|---------|--------------|
| `ZENDNNL_GRP_MATMUL_ALGO` | Selects the grouped-matmul whole-call mode. Unset, AUTO picks per call and runs every dense single-expert layer, and every MoE layer of BF16, FP16, symmetric DQ-INT8 or W4A8 experts the custom kernel serves, on ALGO 3 with the custom kernel in both phases, AOCL-DLP only where the custom kernel cannot serve the layer. An explicit `0` is AUTO with the earlier routing: the single-expert prompt on AOCL-DLP (ALGO 1) and its decode on ALGO 3 with the custom kernel; BF16 / FP16 MoE layers still on ALGO 3 in both phases; INT8 / W4A8 MoE layers on the shape rules in both phases (prompt Rule 0.7, ALGO 1; decode Rules 0.5 / 0.6). `{1,2,3,5,6}` pin a generic scheduler globally when the active phase knob is unset. `4` gives the N-tile flat-parallel MoE executor, with its own kernels over weights in the native BRGEMM layout (raw weights it packs, or the caller's native prepacks it reads in place), the `routed_fused_moe_direct` calls, of every layer shape that API takes, and the grouped `group_matmul_direct` calls, of one operation or more, of both phases (a decode call has no expert above 64 rows); `ZENDNNL_GRP_MATMUL_AUTO_DECODE_ALGO=4` or `ZENDNNL_GRP_MATMUL_AUTO_PROMPT_ALGO=4` gives it one phase. It serves DA8W8, W4A8 and BF16 experts, and FP16 experts on CPUs with AVX-512 FP16, with outputs of their type or F32, and fails a call it cannot serve instead of running it elsewhere. A sequential chain runs as under AUTO, and while N-tile flat parallel is requested for either phase, the other phase's grouped calls run at weight cache mode `1` at most. The routed fused-MoE section of the group matmul operator page lists what N-tile flat parallel cannot serve and the memory it keeps. Read once and cached on first reference. | unset (AUTO) | `0` (AUTO, single-expert prompt on AOCL-DLP), `1` (sequential), `2` (flat M-tile), `3` (flat N-tile), `4` (N-tile flat parallel, the MoE executor), `5` (per-expert), `6` (multilevel CCD) |
| `ZENDNNL_GRP_MATMUL_AUTO_DECODE_ALGO` | Selects the decode-phase policy (`max active M <= 64`) and, when explicitly set, outranks `ZENDNNL_GRP_MATMUL_ALGO`. Unset, an N-tile-safe call of an ALGO-3 MoE layer (see `ZENDNNL_GRP_MATMUL_MULTI_EXPERT_ALGO3`) runs ALGO 3. `{1,2,3,5,6}` pin that scheduler; `0` selects the legacy cascade; `4` requests N-tile flat parallel for decode-shaped routed MoE calls and grouped calls (see `ZENDNNL_GRP_MATMUL_ALGO`) and leaves decode sequential chains on the decode default (ALGO 3). Tile-safety failures clamp to ALGO 1. | `3` | `0`, `1`, `2`, `3`, `4`, `5`, `6` |
| `ZENDNNL_GRP_MATMUL_AUTO_PROMPT_ALGO` | Selects the prompt-phase policy (`max active M > 64`) and, when explicitly set, outranks `ZENDNNL_GRP_MATMUL_ALGO`. Unset, an N-tile-safe call of an ALGO-3 MoE layer (see `ZENDNNL_GRP_MATMUL_MULTI_EXPERT_ALGO3`) runs ALGO 3; every other multi-expert prompt selects ALGO 1. `{1,2,3,5,6}` pin that scheduler with tile-safety clamps; `0` selects the legacy cascade; `4` requests N-tile flat parallel for prompt-shaped routed MoE calls and grouped calls (see `ZENDNNL_GRP_MATMUL_ALGO`) and leaves prompt sequential chains on the unpinned prompt policy; as an explicit setting it still outranks `ZENDNNL_GRP_MATMUL_ALGO`. | unset (ALGO 1 for shape-rule prompts) | `0`, `1`, `2`, `3`, `4`, `5`, `6` |
| `ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG` | Developer override of N-tile flat parallel's settings (see `ZENDNNL_GRP_MATMUL_ALGO`): clauses `[filters:]key=value,...` separated by `;`, as `ZENDNNL_MATMUL_NATIVE_CONFIG` takes them. For each setting, the first clause whose filters hold and that sets it applies. Filters: `phase=decode` or `prompt`, `dtype=bf16`, `f16`, `s8` or `s4` (the weight type), `api=routed` or `grouped`, `act=none`, `silu`, `gelu` or `swiglu_oai`, and the call's shape, each a value or a range `lo-hi`: `e` (the layer's experts, also for a grouped call that passes only some of them), `active` (experts with rows), `topk`, `h` (W13's K, the hidden size), `i` (the intermediate size), `tokens`, `max_rows` (rows of the busiest expert) and `threads`; a grouped call without a top-k reduce has `tokens` its rows and `topk` 1. Call settings: `units` (decode units per thread, default 2), `prompt_units` (prompt units per thread, 6), `sweep_rows` (rows above which a call's units sweep L2-sized column chunks, 64), `unit_order` (`auto`: a decode call's team that spans several L3 domains runs each thread's own units first, a prompt call's takes queue order; `queue` or `own` in either phase), `heavy_light` (`on`: a sweeping queue alternates its heaviest and lightest experts' units; `off`), `share_mib` (weight MiB per thread of the team a call asks for, from which a call that does not sweep, a decode call by default, shares its units: each unit's thread takes its columns a chunk at a time, and a thread left without units takes the chunks still free of the units still running, W13 units before W2 units and, where the threads run their own units first, those of its own L3 domain's threads first, which takes the team's threads as pinned to the cores in order, as vLLM and `OMP_PROC_BIND` pin them, 4; `0` shares every such call), `share_chunks` (the most chunks a shared unit's columns are cut into, of at least `share_min_steps` kernel calls each but the last, so a unit of that many kernel calls or fewer is not cut, 4; `1` shares none), `share_min_steps` (2), `cost_wei_mult` (a group's cost in the queue's balance is its rows plus this many times its weight bytes per element, 16), `chunk_rows` (source rows a sweeping unit's L2 chunk of columns leaves room for, 64). Plan settings, which take neither a phase nor a shape filter: `l2_frac` (the share of L2 a kernel's weights may fill, 0.8), `subtile_rows` (source rows that L2 budget reserves, 16), `u8_src` (`auto`: DA8W8 reads sources XOR-ed with 0x80 where INT8 dot products issue more than 1.5 times the faster of BF16's and FP32's rates, as on Zen 6; `on`; `off`; of the dtype filters it takes only `dtype=s8`). Group matmul measures each dot-product path's rate once per process, on the first call that needs it (a few milliseconds; not in an MSVC build, where `auto` runs them on AMD family 1Ah models 50h-5Fh only). Process limits, which take no filter: `gather_rows` (16), `wait_spins` (4096), `scratch_keep_mib` (1024), `call_sites` (1024), `warmed_pools` (4096). The defaults come from group matmul's machine view, and leave N-tile flat parallel as it runs without this variable; a setting changes how a call's work is cut, ordered and staged, not what it writes. It overrides the tuning file (`ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_TUNING_FILE`) setting by setting. Read once, at the first N-tile flat parallel call; a bad clause is dropped with one warning in the API log, which at info level also prints the machine view (the caches and the measured rates) and the clauses read, and at level 4 each call's plan line (`[GRP_MATMUL.NTILE_FLAT_PARALLEL.PLAN]`: its problem, its unit queue and where its settings came from). | unset (the defaults) | e.g. `units=4;phase=prompt:prompt_units=8;dtype=s8:u8_src=on` |
| `ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_TUNING_FILE` | A JSON tuning file of N-tile flat parallel's settings (see `ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG` for the settings and filters): `format` `zendnnl-grp-matmul-ntile-flat-parallel-tuning`, `version` 1, an optional `hardware` block matched against this machine (`l1d_kib`, `l2_kib`, `l3_kib`, `l3_cores`, `cores`, each a value, a list or `{min, max}`, and `isa`, a name or a list of names the machine must all have, of `avx512f`, `avx512bf16`, `avx512vnni`, `avx512fp16`; at `ZENDNNL_API_LOG_LEVEL` info the `[GRP_MATMUL.NTILE_FLAT_PARALLEL.CONFIG] hardware:` line gives this machine's values), and `entries` of `{id, match, config}`, whose `match` takes the config's filters (a range as `{min, max}`) and `config` its call and plan settings. A call takes the first entry whose match holds, whole; the config then overrides it setting by setting; a weight's plan settings come from the first entry without a `phase` or shape filter that holds. A file for other hardware, of another format or version, not JSON, not a regular file, with a top-level key other than `format`, `version`, `hardware`, `entries` and `meta`, or with a hardware range other than `min`, `max` or both is not used, with one warning; a bad entry (a key other than `id`, `match` and `config`, a `match` or `config` key that is not a name of `a`-`z`, `0`-`9` and `_`, an `id` other than 1 to 64 of letters, digits, `.`, `_` and `-`, or an earlier entry's `id`) is dropped with one. `tools/grp_matmul_tuning` writes these files. Read once, at the first N-tile flat parallel call. | unset (no file) | e.g. `/path/turin_l3_8_cores.json` |
| `ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_PROFILE` | Developer profile of N-tile flat parallel's calls (see `ZENDNNL_GRP_MATMUL_ALGO`): each call's threads time its phases (`quant`: quantizing the call's sources, `quant_wait`: waiting for the team's share of it, `gather`: copying a run's rows, `w13`, `requant`: quantizing a run's W2 sources, `ready_wait`: a W2 unit waiting for its runs, `w2`, `claim`: the rest of a thread's time among the units, `tail`: waiting for the team's last thread after its last unit and after its share of the reduce, `reduce`: its share of the reduce). Calls of one class (API, format, phase, experts, top-k, hidden and intermediate size, activation, W2's output columns (`w2_cols`, `none` for a call of W13 only), whether it has a weighted reduce, the team OpenMP gave, and a token range: 1, 2-4, 5-8, ...) add up after the class's first 3, and the process prints one `[GRP_MATMUL.NTILE_FLAT_PARALLEL.PROFILE]` line per class at exit: the mean experts with rows (`active`) and rows per call, which with the shape give the weight bytes a call streams, microseconds per call of the region's wall time, the serial planning before it and, per phase, the slowest thread's and the team's mean (`max/mean`); to stderr with `1`, else to `<value>.<pid>.txt`, which is also written every 1000 calls (to `<value>.<pid>.txt.tmp`, which replaces it once written whole) so that a process stopped by a signal (vLLM's engine) leaves its whole profile so far. Unset, a call times nothing. | unset | e.g. `1` or `/tmp/gmm_prof` |
| `ZENDNNL_GRP_MATMUL_MULTI_EXPERT_ALGO3` | Dtype set of the MoE layers (at least two experts) unpinned AUTO keeps on ALGO 3 with the custom kernel in both phases; tokens as for the single-expert knobs (`bf16`, `f16`, `int8`, `w4a8`, `all`, `none`, joined by `,` `+` or spaces; `u8s8` has no effect). An INT8 / W4A8 layer also needs every condition in the group-matmul notes below. A layer whose dtype is not listed keeps the shape rules. Does not change the WEIGHT_CACHE=2 ownership guards. A value with no known token keeps the default. Read once. | `all` (`bf16,f16` under an explicit `ZENDNNL_GRP_MATMUL_ALGO=0`) | dtype set |

**Selector precedence (highest first):**

1. `ZENDNNL_GRP_MATMUL_AUTO_DECODE_ALGO` / `ZENDNNL_GRP_MATMUL_AUTO_PROMPT_ALGO`
   — the knob matching *this call's phase*, when explicitly set. It outranks
   `ZENDNNL_GRP_MATMUL_ALGO` whatever the global is set to, so tuning one phase
   does not require clearing the global first. A phase `4` requests N-tile flat parallel
   for that phase even under a global generic pin; an explicit non-`4` phase
   knob suppresses a global `4` for that phase.
2. `ZENDNNL_GRP_MATMUL_ALGO` — governs the phase whose knob is **unset**. A
   global `4` requests N-tile flat parallel for routed MoE calls and grouped calls of two or
   more operations; a global generic pin
   `{1,2,3,5,6}` pins that scheduler.
3. AUTO heuristics, when neither the matching phase knob nor the global is set.

The knob for the inactive phase has no effect on the current call. Safety
clamps always apply last: ALGO 2 requires `m_tile_safe` and ALGO 3 requires
`n_tile_safe`, and either failure falls back to **ALGO 1**. A phase `=5` pin is
still subject to the ALGO 5 occupancy/dtype qualifier. All three variables are
cached; set them before the first grouped-matmul call.

> With `ZENDNNL_MATMUL_WEIGHT_CACHE=2`, a multi-expert BF16/FP16 layer, an
> INT8 MoE layer whose weights declare a writable buffer capacity, and a
> raw BF16/FP16 single expert whose both phases the single-expert knobs below
> cover, do not support splitting a non-AUTO global ALGO pin with a phase
> override (INT8 and W4A8 custom-kernel packs are always out of place),
> whatever `ZENDNNL_GRP_MATMUL_MULTI_EXPERT_ALGO3` lists. The
> call fails before prepack or destination writes. Use weight-cache mode `1`,
> remove the phase override, or use global ALGO `0`. A phase override of `4`
> (N-tile flat parallel) is no split: that phase's grouped calls run N-tile
> flat parallel, which packs out of place, and the other phase's grouped calls
> write no weight in place.
>
> Internal tuning knobs (planner thresholds, custom-kernel sub-knobs,
> prepack-cache sizing, etc.) live inside the implementation and are
> not part of the user-facing contract.  Shared ones are documented in
> `zendnnl/src/lowoha_operators/matmul/group_matmul/
> common/group_matmul_parallel_common.hpp`; per-ALGO ones live with their ALGO
> (`executors/m_tile/`, `executors/n_tile/`, `multi_expert/expert_parallel/`, `single_expert/`).  Production
> deployments should not need them.  If a workload requires one, file an issue
> describing the problem and we will assess whether to promote the knob
> to user-visible status.
>
> One exception is worth knowing, because it changes what executes
> rather than only how fast it runs: under a resolved ALGO 5, a fused
> MoE call runs W13, the gated activation and W2 in a single per-expert
> pass instead of two passes.  It is on by default for the dtype
> regimes that support it and declines to the two-pass elsewhere.  Set
> `ZENDNNL_GRP_MATMUL_ALGO5_VERTICAL_FUSION=0` to force the two-pass
> everywhere — the A/B baseline, and the escape hatch if a deployment
> sees a regression.
>
> Similarly, under a resolved ALGO 3, prompt calls (`max active M > 64`) on
> the custom microkernel run through the prompt tile executor, which
> schedules (expert, M-block, N-slice) tiles across L3-domain thread teams
> without per-round barriers.  The output is bitwise identical to the round
> executor.  AUTO runs both phases of a layer of at least two experts on
> ALGO 3 (an "ALGO-3 MoE layer") when every active expert has a dtype
> `ZENDNNL_GRP_MATMUL_MULTI_EXPERT_ALGO3` lists and is either BF16 or FP16 on
> a weight the caller did not AOCL-prepack, or symmetric DQ-INT8
> (per-channel S8 weights) or W4A8 (per-group S4 weights, groups a multiple
> of 8) with one source scale per row, no zero point, no post-op, a weight
> the custom kernel packs (`ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL`,
> `..._CUSTOM_KERNEL_INT8`, ISA, K a multiple of 4 for INT8 and at most the
> INT8 accumulation depth, an N the pack divides), not AOCL-prepacked, and a
> family the prompt tile executor serves (its `ZENDNNL_GRP_MATMUL_PROMPT_TILE`
> bit set and `ZENDNNL_GRP_MATMUL_N_TILE_STRATEGY` not `1`).  Any other layer
> keeps the shape rules: prompt on Rule 0.7 (AOCL-DLP, ALGO 1), decode on
> Rules 0.5 / 0.6.  Asymmetric (`compute=u8`) INT8 keeps the shape rules.
> `ZENDNNL_GRP_MATMUL_MULTI_EXPERT_ALGO3` takes the dtype tokens of the
> single-expert knobs below (`bf16`, `f16`, `int8`, `w4a8`, `all`, `none`;
> `u8s8` has no effect) and defaults to `all`, or `bf16,f16` under an
> explicit `ZENDNNL_GRP_MATMUL_ALGO=0`; it is read once per process.  The
> custom-kernel pack of a BF16 / FP16 layer may use the caller's buffer at
> `ZENDNNL_MATMUL_WEIGHT_CACHE=2`; INT8 and W4A8 packs stay out of place and
> those layers keep the mixed WEIGHT_CACHE=2 policy.  The executor needs at least two active experts, an N the
> custom-kernel pack divides and `ZENDNNL_GRP_MATMUL_N_TILE_STRATEGY` at any
> value but `1`.
>
> MXFP4 (`f4_e2m1` weights) runs only on the ALGO 3 custom kernel.
> `ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL=0`, or a grouped scheduler pin to ALGO 1,
> 2, 5 or 6 (`ZENDNNL_GRP_MATMUL_ALGO` or a phase knob), fails an MXFP4 call
> instead of choosing another backend.  N-tile flat parallel has no MXFP4 kernels: an
> MXFP4 grouped call fails in a phase that requests it.  The `w4a8` token of the single-expert knobs
> below and the W4A8 bit of `ZENDNNL_GRP_MATMUL_PROMPT_TILE` also cover
> MXFP4: they can change which custom-kernel executor runs it, never the
> backend.  `ZENDNNL_MATMUL_CUSTOM_KERNEL` and `ZENDNNL_MATMUL_ALGO` do not
> apply: `matmul_direct` sends every MXFP4 call to the custom kernel.
>
> Group-matmul calls of exactly one expert (one expert in the pool, not one
> active expert of an MoE pool) follow a single-expert custom-kernel policy
> of three dtype-set knobs.  A value is a list of tokens joined by `,`, `+`
> or whitespace (case-insensitive): `bf16`, `f16`, `int8` (DQ-INT8), `u8s8`
> (static U8×S8), `w4a8`, `all` / `1` / `on` / `true` / `yes` (every dtype)
> and `none` / `0` / `off` / `false` / `no` (nothing); tokens are OR-ed.
> Unknown tokens are ignored, and a value with no known token keeps the
> knob's default; both log one warning.  The knobs are read once per
> process.  A phase of a call runs ALGO 3 on the custom kernel when a knob
> covering that phase lists the call's dtype, the custom kernel serves it
> (`ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL`, `..._CUSTOM_KERNEL_INT8`, `..._F16`,
> ISA), the custom-kernel pack divides N and the custom kernel takes the
> epilogue:
>
> * `ZENDNNL_GRP_MATMUL_SINGLE_EXPERT_PROMPT_TILE` (default `all`) — the
>   prompt runs ALGO 3 on the prompt tile executor, which splits M across the
>   thread teams.  A BF16 prompt gives every thread one N-slice of its
>   team's rows, sized so the busiest thread of every team carries the same
>   work (`..._SINGLE_EXPERT_PROMPT_BALANCE` below), in runs of up to a
>   quarter more rows than half of L2 holds, unless
>   `ZENDNNL_GRP_MATMUL_PROMPT_TILE_MB` / `_NS` force a size, and at
>   pack NR 32 runs 12-row microkernel calls.  The other dtypes use the
>   multi-expert tile sizing, INT8 / W4A8 on the source quantized once per
>   call, and an FP16 prompt at pack NR 32 runs 12-row calls over two
>   o-blocks.  Not static U8×S8 (the executor does not tile it), and not under
>   `ZENDNNL_GRP_MATMUL_PROMPT_TILE=0`, K-blocking or
>   `ZENDNNL_GRP_MATMUL_N_TILE_STRATEGY=1`; a prompt the executor does not
>   take runs the multi-expert kernels, without the prompt MR bound, K
>   chunks or FP16 prompt kernel.  A dtype it leaves out keeps
>   Rule 0.7 (AOCL-DLP, ALGO 1) for the prompt; a layer whose weights the
>   custom kernel owns should list its dtype, since its prompt then needs
>   no AOCL layout.
> * `ZENDNNL_GRP_MATMUL_SINGLE_EXPERT_PROMPT_KC` (default `4096`) — a prompt
>   tile that can chunk K (act=none BF16 at pack NR 32 with an even K and no
>   bias, or act=none FP16) and is taller than one microkernel call
>   accumulates in K chunks of this depth when the B of one call (one
>   pack-width column block for BF16, two for FP16) over the whole K
>   overflows L2 (deep-K layers such as FFN down projections); the tile
>   planner sizes its M-blocks and N-slices for one chunk.  BF16 caps the
>   chunk so the tile's B chunk stays in L2, and no chunk is shallower than
>   64.  Gated tiles keep the full K.  The result matches the full-K tile
>   bit for bit (an F16-destination FP16 tile sums its chunks in FP32 and
>   narrows once).  `0` keeps the full K.  The prompt tile knob
>   `ZENDNNL_GRP_MATMUL_PROMPT_TILE_KC` (`kc` in
>   `ZENDNNL_GRP_MATMUL_PROMPT_TILE_PROFILE`) sets the chunk per shape.
> * `ZENDNNL_GRP_MATMUL_SINGLE_EXPERT_DECODE_TILE` (default `all`) — the
>   decode runs ALGO 3 on the custom-kernel N-tile path, also at one thread.
>   Off, decode keeps Rule 0.45 (which also picks ALGO 3 unless
>   `ZENDNNL_GRP_MATMUL_DENSE_DECODE_NTILE=0`) and, through `matmul_direct`,
>   main's N-gated routing.
> * `ZENDNNL_GRP_MATMUL_SINGLE_EXPERT_FORCE_CK` (default `all`) — the two
>   phase knobs cover a dtype it lists at any N; any other dtype only at
>   decode's N-tile count (at least two custom-kernel column blocks per
>   thread, the gate `matmul_direct` applies).  It never adds a phase: the
>   phase knobs take precedence.
>
> Two more knobs of the same grammar split a single expert's work evenly at
> any thread count, including counts the thread-team size does not divide
> (15, 31 or 63 threads):
>
> * `ZENDNNL_GRP_MATMUL_SINGLE_EXPERT_PROMPT_BALANCE` (default `bf16`) — a
>   prompt on the prompt tile executor gives every thread of every team one
>   N-slice of its team's rows, with the rows sized so the busiest thread of
>   each team carries the same work.  Otherwise a BF16 prompt splits M into
>   one equal run of blocks per team, and at 15, 31 or 63 threads one thread
>   runs a second whole tile.  The other dtypes keep the multi-expert tile
>   sizing by default, which already scales at those counts.  `u8s8` has no
>   effect (the prompt tile does not take static U8×S8).
> * `ZENDNNL_GRP_MATMUL_SINGLE_EXPERT_DECODE_BALANCE` (default `all`) — a
>   decode on the custom-kernel N-tile path splits N in whole pack-width
>   blocks spread evenly over the threads, when that leaves the busiest
>   thread fewer blocks than the exact-divisor tile (which idles the threads
>   that do not divide N).  Each thread keeps at least
>   `ZENDNNL_GRP_MATMUL_N_TILE_FLOOR` columns.  An explicit
>   `ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL_N_TILE`,
>   `ZENDNNL_GRP_MATMUL_N_TILE_OVERSUB=0` or
>   `ZENDNNL_GRP_MATMUL_N_TILE_STRATEGY` `0` or `1` keeps the tile those
>   knobs select (no balanced split).
>
> Either at `0` restores the previous split, with the same output bit for
> bit.
>
> The defaults therefore run both phases of a single expert on the custom
> kernel, at any N; an explicit `ZENDNNL_GRP_MATMUL_ALGO=0` keeps its prompt
> on AOCL-DLP (the prompt knob reads as empty).  All three policy knobs and
> `..._SINGLE_EXPERT_DECODE_BALANCE` at `0` reproduce main.
> No knob applies under `ZENDNNL_GRP_MATMUL_N_TILE_STRATEGY=0`.  A one-thread
> call stays on ALGO 3 when the knob of its own phase covers it.  The policy
> covers both passes of a dense fused FFN (ZenTorch's fused FFN) and, through
> the `matmul_direct` route, linears at any N for a dtype `FORCE_CK`
> lists.  A raw weight routes in both phases once
> either is covered, so grouped AUTO owns all of its layouts (even where it
> then selects ALGO 1); an AOCL-prepacked weight routes only its covered
> phases.  With both phases covered the layer has one custom-kernel pack:
> out of place at `ZENDNNL_MATMUL_WEIGHT_CACHE=1`; at
> `ZENDNNL_MATMUL_WEIGHT_CACHE=2` a BF16 (even K) or FP16 pack may go in the
> caller's buffer (no AOCL layout is written there), while INT8 and W4A8
> packs stay out of place.  A later call on that buffer that does not reach
> the custom kernel (for example a `matmul_direct` with an F32 destination,
> `beta != 0` or a post-op the route refuses) fails closed rather than read
> the packed bytes.  With one phase covered, the other keeps the AUTO rules
> and grouped AUTO's mixed WEIGHT_CACHE=2 policy.  An AOCL-prepacked weight is
> covered only for BF16 and static U8×S8, which the custom kernel converts.
> An explicit `ZENDNNL_GRP_MATMUL_AUTO_{PROMPT,DECODE}_ALGO` pin still wins.
> Examples: decode on the custom kernel only for layers with decode's N-tile
> count, `..._FORCE_CK=0`; decode on the custom kernel for W4A8 only,
> `..._DECODE_TILE=w4a8`; the prompt on AOCL-DLP,
> `..._PROMPT_TILE=0`; the prompt tile for BF16 only at any N and for
> every other dtype only above the gate, `..._PROMPT_TILE=all
> ..._FORCE_CK=bf16`.  Set all three to `0` for the AUTO shape rules (prompt
> on ALGO 1, Rule 0.45 decode) and main's N-gated
> `matmul_direct` routing.  Output matches the AOCL path to the dtype's
> tolerance, not bitwise.  A single-expert call ignores the family bits of
> `ZENDNNL_GRP_MATMUL_PROMPT_TILE` below; only `0` keeps it off the tile.
> `ZENDNNL_GRP_MATMUL_PROMPT_TILE` is a family bitmask (1 BF16, 2 DQ-INT8,
> 4 W4A8, 8 FP16; default 15, every family); `0` keeps every prompt on the
> round executor.
>
> A lone expert's custom-kernel decode (DQ-INT8 symmetric or BF16, no bias,
> no activation or post-op) can run a blocking plan instead of the N-only
> split:
> * `ZENDNNL_GRP_MATMUL_SINGLE_EXPERT_BLOCK` (default unset: the N-only
>   split) — `key=value` pairs: `split=legacy|remainder|grid`;
>   `mparts=<n>` and `kparts=<n>|auto` (the thread grid is M parts x N parts
>   x K parts, N parts = threads / (M parts x K parts); `remainder` gives
>   every thread its even share of whole column blocks and splits only the
>   remainder blocks along K); `kc=<n>` (K chunk per accumulation);
>   `mr=<n>` (rows per microkernel call, 1-12); `order=n|k` (loop order inside
>   a work unit).  A malformed value is warned once and ignored; a plan the
>   shape cannot take falls back to the N-only split.
> * `ZENDNNL_GRP_MATMUL_SINGLE_EXPERT_KSPLIT` (default `0`) — with no
>   `..._BLOCK` value, `1` gives the `remainder` plan to every decode whose
>   column blocks do not divide evenly over the threads (K ranges of at
>   least 256).
>
> Split K ranges are summed exactly for DQ-INT8 and in f32 for BF16.
>
> Two further ALGO 5 knobs are documented here only because a declined pin
> names them in a default-level warning, so an operator can be pointed at
> them by the library itself:
> `ZENDNNL_GRP_MATMUL_DECODE_ALGO5_GATE` and
> `ZENDNNL_GRP_MATMUL_PROMPT_ALGO5_GATE`, both `{0,1}` defaulting to `1`.
> At `1` an `AUTO_{DECODE,PROMPT}_ALGO=5` pin is honoured only where ALGO 5
> was measured to win (decode also requires s8 weights on every active
> expert; both require the active experts to saturate the thread team).
> Set either to `0` to honour the corresponding pin verbatim.  Both are read
> once and cached, so setting them after the first grouped call has no
> effect.  Any non-numeric or out-of-domain value resolves to the default.
>
> `ZENDNNL_ENABLE_GROUP_DQ` (`{0,1}`, default `1`) selects the grouped
> source-quantization pre-pass; `0` falls back to per-expert quantization.
> It is likewise cached from this release onward — previously it was re-read
> on every call, so an in-process `setenv` no longer takes effect.

### Examples

```bash
# Default: auto-select (recommended for production MoE inference).
./your_app

# Pin ALGO 3 (N-tile) for the whole process (e.g. for A/B
# benchmarking against the auto choice).
export ZENDNNL_GRP_MATMUL_ALGO=3
```

---

## Convolution Configuration

| Environment Variable | Description | Default | Values |
|---------------------|-------------|---------|--------|
| `ZENDNNL_CONV_ALGO` | The algorithm of a `conv_direct` call that sets `conv_algo_t::none`. A valid `ZENDNNL_CONFIG_FILE` replaces it, as it does every variable here: its `runtime_variables.conv.algo` sets the algorithm then. A call that names its algorithm keeps it. An unknown value is ignored with a warning. Read once. | unset (`native`, which hands the calls it declines to the reference) | `native` (or `native_direct`, `10`), `onednn` (`5`), `onednn_blocked` (`2`), `reference` (`9`) |
| `ZENDNNL_CONV_NATIVE_CONFIG` | Developer override of the native direct convolution's plan (algo 10): `key=value` clauses joined by `:` or `,`: `kernel` (`brgemm`, the batch-reduce tiles, or `per_tap`, the native matmul's kernels one tap at a time), `mode` (`rows`, `flat` (a staged input at stride 1 along both axes) or `gemm` (a 1x1 convolution of stride 1 and no padding)), `staged` (`1` copies the input with its padding first; `0` only where a call need not), `tiles_outer` (`1`: every block of output channels inside each tile of pixels), `stream` (`1`: the whole 64-byte aligned rows of a bf16 output that the kernels' fused epilogue writes are streaming stores, which bypass the caches; it applies only to the batch-reduce kernels and to calls whose post-ops they fuse, a residual add or sum and then relu; the heuristic streams where the call's input, output and other operands (a `sum` reads the output itself), at their own element sizes, exceed the L3 of the cores its threads run on), `nr` (output channels per tile: `32`, or `64`, two blocks, with `kernel=brgemm`), `mr` (pixels per tile, 1 to 12, at most 6 at `nr=64`), `oc_threads` (threads across output channels, a divisor of the threads), `oc_blocks` (blocks of 32 output channels a thread runs at a time), `row_group` (output rows per item in `rows`: a border column, whose taps the padding cuts, runs down the item's rows at once), `row_chunks` (runs per output row), `chunk_pixels` (pixels per item in `gemm` and `flat`). The heuristic's constants are keys too, their defaults the built-in plan's: `units_per_thread` (items a thread aims for, 1 to 2^20, 8), `stage_max_ow` (the widest padded output a small convolution stages, 0 to 2^20, 7), `tiles_outer_kib` (the filter KiB of a group that runs tiles outer, 1 to 2^20, 32), `grid_gain_pct` (0 to 100: how much faster the cost model must time another grid, 5) and `chunk_src_kib` (the source KiB of a `gemm` chunk, 1 to 2^20, 64). A clause of another key or of a value out of range is ignored with a warning, and so is an `oc_threads` that does not divide the threads; a `mode` the convolution does not allow is ignored; either way the matching tuning entry's value of the key stands; an `oc_blocks`, `row_group`, `row_chunks` or `chunk_pixels` past what the convolution holds takes all of it. Applies to every native call, over the matching entry of `ZENDNNL_CONV_NATIVE_TUNING_FILE` key by key: its keys win, the entry's others stay (the plan's `source=tuned+override`). Read once, at the first native call. | unset (built-in plan) | e.g. `nr=32:mr=8:oc_threads=4:tiles_outer=1` |
| `ZENDNNL_CONV_NATIVE_TUNING_FILE` | Path of a tuning file for the native direct convolution: JSON of format `zendnnl-native-conv-tuning`, version 2, which applies only on the CPUs its `hardware` block holds on (the keys and rule of `ZENDNNL_MATMUL_NATIVE_TUNING_FILE`'s version 2 files: `vendor`, `family`, `model`, `stepping`, `isa`, `l1d_kib`, `l2_kib`, `l3_kib`, `l3_cores`, `smt`, `l3_threads`, `cores`, `logical_cpus`; a file without one applies everywhere; a version 1 file, whose block is not checked, is still read), and whose entries each match a convolution (by family, source and output types, batch, input and output sizes, channels, filter, strides, dilations, paddings and threads; a key an entry lacks takes any value) and set its plan with `ZENDNNL_CONV_NATIVE_CONFIG` clauses, as `tools/native_conv_tuning` writes it. Match values are names for `family`, `src` and `dst`, and for the other keys an integer, a list of them (any of which matches) or an object of `min` and `max` (either or both, bounds included); an entry may carry an `id`, which warnings name. The path must be a regular file of at most 64 MiB, nesting arrays and objects at most 128 levels deep and of at most 2^21 values (the limits of `ZENDNNL_MATMUL_NATIVE_TUNING_FILE`); the first 65536 entries are read, and the first 16 warnings of its entries logged. The first matching entry applies; a plan it set is logged with `source=tuned`. A file of another format or version, one that cannot be read, or one whose hardware block does not hold on the CPU or cannot be read, is ignored with a warning, and so is an entry whose match is not an object, names a key of no match field, holds a value of the other kind, a name no call has or a number past int64, or that has no config string or sets no key. Read once, at the first native call. | unset (built-in plan) | path to a `.json` file |
| `ZENDNNL_CONV_NATIVE_UARCH` | The machine terms of the native direct convolution's cost model, which ranks the built-in plan's thread grids: comma-separated `name=value` items, each with its range and default: `ghz` (above 0 to 10, 3.5), `int8_ipc` and `bf16_ipc` (512-bit dot products a cycle, above 0 to 64, 2), `loads_per_cycle` (above 0 to 64, 3), `l2_bytes_per_cycle` (above 0 to 4096, 32), `copy_bytes_per_cycle` (above 0 to 4096, 8), `src_bytes_per_cycle` (above 0 to 4096, 16), `tile_cycles` (0 to 10^6, 60), `fork_us` (0 to 10^4, 5), `barrier_us` (0 to 10^4, 2), `stage_remote` (0 to 100, 3), `chunk_l1_kib` (above 0 to 2^20, 48) and `filter_l1_kib` (above 0 to 2^20, 32). Each item is over the int8 and bf16 paths of `ZENDNNL_MATMUL_NATIVE_UARCH` where it sets them, over defaults of Zen 4 and Zen 5 class cores. An `accel_` item sets a term of the accel engine, as `ZENDNNL_MATMUL_NATIVE_UARCH` reads it and over that variable's, which is read once a process: `accel_<op>_rate` for each op of the engine (the `ops` of the tuning schema's `uarch_accel_keys`; above 0 to 64), `accel_lat` (1 to 64), `accel_drain`, `accel_panel` and `accel_session` (1 to 2^20) and `accel_smt_pct` (1 to 100), these five whole numbers; no family of the convolution runs on that engine yet, so these items move no plan. Spaces and tabs around an item are dropped. An item of another name, or not a finite number in its range, is ignored with a warning. Read once, at the first native call. | unset (the defaults) | e.g. `tile_cycles=48,int8_ipc=2` |
| `ZENDNNL_CONV_WEIGHT_CACHE` | How a constant filter (`is_weights_const`) keeps its reordered (oneDNN) or packed (native) copy between calls. A call's `conv_params::weight_cache_type` caps it for that call (the lower of the two applies). At `0` every call reorders or packs its filter. At `2` the native convolution rewrites a filter in its own buffer to the packed layout, once, when the call's `conv_params::wei_buffer_capacity_bytes` holds the layout (`conv_native_packed_bytes`, at a 64-byte aligned buffer; the default `0`, the filter's own bytes, never does), else caches the pack out of place as at `1`. From then on the buffer holds the packed layout, which every call on it reads at every mode, and the oneDNN and reference algorithms read a raw copy rebuilt from it (kept, at `1` or `2`, until `clear_conv_onednn_weight_caches`): the buffer must be writable and read by the library only, so a framework that reads, saves or shares it, or a read-only one, passes a `weight_cache_type` of `1`. Raw weights copied back over the buffer are packed again; a packed layout whose header, first line or last line was overwritten, or bytes that start with the magic but hold another filter's header, fail their calls (a change between those lines is not found). The first rewrite of a process logs one warning line, and so does the first filter past 16384 packed in place, which is packed out of place. Forced to `0` when `ZENDNNL_CACHE_OFF=1` or JSON `global_cache_off=true`. An unrecognized value is ignored with a warning. Read once. See the conv2d operator page. | `2` (in place where the call's buffer holds the layout) | `0`/`false`/`off`/`no` (disabled)<br>`1`/`true`/`on`/`yes` (out of place)<br>`2` (in place) |

## Auto-Tuner Configuration

The auto-tuner automatically selects the best-performing algorithm for matrix multiplication by benchmarking different kernels.

| Variable | Description | Default | Valid Values |
|----------|-------------|---------|--------------|
| `ZENDNNL_AUTO_TUNER_TYPE` | Selects the auto-tuner version/strategy | `1` | `1` (v1 strategy), `2` (v2 strategy) |
| `ZENDNNL_MATMUL_SKIP_ITER` | Number of warmup iterations before algorithm evaluation begins | `2` | Positive integer |
| `ZENDNNL_MATMUL_EVAL_ITER` | Number of evaluation iterations to benchmark each algorithm | `3` | Positive integer |
| `ZENDNNL_MATMUL_AUTO_ALGO_CANDIDATES` | Comma-separated list of algorithm IDs to evaluate | `1,2` | Comma-separated list of algorithm IDs; `0` (dynamic_dispatch), `3`/`6` (native BRGEMM) and `8` (auto_tuner) are skipped |

### Auto-Tuner Phases

1. **Skip Phase** (`ZENDNNL_MATMUL_SKIP_ITER`): Initial warmup iterations to stabilize caches before measurements.
2. **Evaluation Phase** (`ZENDNNL_MATMUL_EVAL_ITER`): Tests multiple algorithms and measures execution times.
3. **Execution Phase**: Uses the cached best-performing algorithm for subsequent calls.

---

## Embedding Bag Kernel Configuration

| Variable | Description | Default | Valid Values |
|----------|-------------|---------|--------------|
| `ZENDNNL_EMBAG_ALGO` | Selects the Embedding Bag kernel to use. `0`, `1`, `auto`, and any unlisted value run the native kernel; `2` runs the scalar reference kernel (debugging only). `3` is no longer a valid value and also runs native. Values are case-insensitive. | `none` (auto-select, native) | `0`, `1` (native kernel), `2` (reference kernel), `auto`

**Breaking change:** the FBGEMM backend was removed. Before this change `2` selected FBGEMM and `3` selected the reference kernel. Scripts that set `ZENDNNL_EMBAG_ALGO=2` now get the reference kernel, which is much slower, and `3` now runs native. The library logs a one-time warning for `2`, `3`, and any unrecognized value. Set `ZENDNNL_EMBAG_ALGO=1` to get the native kernel explicitly.

---

## Embedding Bag Threading Algorithm Configuration

| Variable | Description | Default | Valid Values |
|----------|-------------|---------|--------------|
| `ZENDNNL_EMBAG_THREAD_ALGO` | Selects the Embedding Bag threading algorithm to use | `1` (table_threaded) | `0` (dynamic_dispatch), `1` (table_threaded), `2` (batch_threaded), `3` (ccd_threaded), `4` (hybrid_threaded), `5` or `auto` (auto_tuner). The integer maps directly to the `eb_thread_algo_t` enum; `dynamic_dispatch` and `auto_tuner` both fall back to `table_threaded` at execution time.
---

## Embedding Bag ISA Selection

| Variable | Description | Default | Valid Values |
|----------|-------------|---------|--------------|
| `ZENDNNL_EMBAG_ISA` | Makes the LowOHA Embedding Bag run the AVX2 kernel instead of the native AVX-512 kernels on CPUs that support both, to test the path that CPUs without AVX-512 (e.g. AMD Zen 2 and Zen 3) take. Operations the AVX2 kernel does not cover (FP16, INT8 and INT4 tables) then return `status_t::isa_unsupported` unless they run on the reference kernel, which this variable does not affect. FP16 tables and outputs are rejected with `status_t::isa_unsupported` on a CPU without AVX512-FP16 before a backend is selected. Read on every call. | unset (selected by CPU) | `avx2`
---

## Group MatMul Deep-K Blocking

| Variable | Description | Default | Valid Values |
|----------|-------------|---------|--------------|
| `ZENDNNL_GRP_MATMUL_KBLOCK` | Shared deep-K policy for supported BF16 and symmetric dynamic-INT8 custom-kernel tiles. Automatic mode is limited to single-expert decode; dtype, epilogue, M, and L2-capacity gates still apply. A single-expert prompt tile chunks K under `ZENDNNL_GRP_MATMUL_SINGLE_EXPERT_PROMPT_KC` instead, whatever this is set to; `1` keeps BF16 prompts off the prompt tile executor. Cached on first read. | unset (automatic) | `0` (off), `1` (on where shape gates allow) |
| `ZENDNNL_GRP_MATMUL_INT8_KBLOCK` | Narrow override for the symmetric dynamic-INT8 path only. Useful as an INT8 escape hatch or A/B switch without changing the established BF16 policy. Cached on first read. | unset (defer to shared policy) | `0` (INT8 off), `1` (INT8 on where shape gates allow) |

The INT8 path is native custom-kernel execution; these controls do not add or
select an AOCL fallback. Unsupported shapes continue through the pre-existing
dispatcher.

---

## Group MatMul Gated Activations

Forms of the gated activations (`silu_and_mul`, `gelu_and_mul`, `swiglu_oai_mul`) that `group_matmul_direct` applies to the expert GEMM output. Both variables are off by default, read once on first use, and keep the default for any value other than `0` or `1`.

| Variable | Description | Default | Valid Values |
|----------|-------------|---------|--------------|
| `ZENDNNL_GRP_MATMUL_GELU_TANH` | Computes `gelu_and_mul` with the tanh form of GELU, `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))` (PyTorch `gelu(approximate="tanh")`), instead of the erf form, on every path that computes it: the custom kernel's fused epilogue for BF16, FP16, DQ-INT8, W4A8 and MXFP4 experts, single and multi expert, the separate activation pass, the AOCL-DLP post-op and routed MoE. The two forms differ by at most 4.8e-4. | `0` | `0`, `1` |
| `ZENDNNL_GRP_MATMUL_FAST_ACT` | Shorter AVX-512 forms of SiLU, GELU and SwiGLU-OAI, and of the DQ-INT8 custom kernel's sigmoid post-op: a degree-3 exp polynomial (relative error 8.6e-5, against 5.1e-5) and the 14-bit reciprocal without its Newton step, with GELU in the tanh form. Each activation costs about 1.3–1.5× less on Zen 5; a MoE layer gains less, as the GEMM dominates its time. The AOCL-DLP fallback keeps its exact SiLU, and routed MoE its SiLU, which is a short form already. | `0` | `0`, `1` |

---

## SDPA Flash Kernel Configuration

| Variable | Description | Default | Valid Values |
|----------|-------------|---------|--------------|
| `ZENDNNL_SDPA_BF16_CK` | Runs the BF16 GEMMs of flash SDPA on the BF16 custom-kernel (CK) microkernel instead of AOCL-DLP, packing B on the fly; the rest of the flash loop is unchanged. Applies to every BF16 flash GEMM with alpha 1, beta 0 or 1 and at least 3 rows: Q*K^T and P*V of the BF16 path, and the BF16 P*V of the INT8 path with INT8 Q*K^T only (its scaled BF16 Q*K^T, and one- or two-row GEMMs such as decode, stay on AOCL-DLP). On by default; needs AVX512-BF16, AVX512-BW and AVX512-VL, otherwise AOCL-DLP runs (with a warning only when the variable is set). Cached on first read. | `1` | `0`/`false`/`off`/`no` (AOCL-DLP), `1`/`true`/`on`/`yes` (custom kernel); other values keep the default |
| `ZENDNNL_SDPA_INT8_CK` | Runs the INT8 matmuls of dynamic-INT8 variable-length flash SDPA (`is_qk_quant` / `is_pv_quant`, or ZenTorch's `ZENTORCH_SDPA_QK_QUANT` / `ZENTORCH_SDPA_PV_QUANT`) on the INT8 custom-kernel (CK) `vpdpbusd` microkernel instead of AOCL-DLP, packing B on the fly: the S8 Q*K^T (any rows) and the U8 x S8 P*V (two rows or more; one-row P*V stays on AOCL-DLP). Quantization and the rest of the flash loop are unchanged. Dense flash SDPA always runs its INT8 matmuls on the custom kernel, quantizing K and V while it packs them once per call, and does not read this variable. On by default; needs AVX512-VNNI, AVX512-BW and AVX512-VL, otherwise AOCL-DLP runs (with a warning only when the variable is set). Independent of `ZENDNNL_SDPA_BF16_CK`, which covers the BF16 P*V of the QK-only mode; the PV-only mode's BF16 Q*K^T is scaled through alpha and stays on AOCL-DLP. Cached on first read. | `1` | `0`/`false`/`off`/`no` (AOCL-DLP), `1`/`true`/`on`/`yes` (custom kernel); other values keep the default |

---

## HSTU Attention Configuration

| Variable | Description | Default | Valid Values |
|----------|-------------|---------|--------------|
| `ZENDNNL_HSTU_ATTENTION_KERNEL` | Kernel of `hstu_attention_direct`, overriding `hstu_attention_params::kernel`. Without it the tiled kernel runs when it supports the call (causal mask, BF16 Q/K/V, AVX512-BF16/BW/VL) and the reference kernel otherwise; forcing `tiled` on an unsupported call returns `status_t::unimplemented`. Cached on first read. | unset (automatic) | `tiled`, `reference`; other values are ignored with a warning (then `hstu_attention_params::kernel` applies) |
| `ZENDNNL_HSTU_ATTENTION_FAST_SILU` | Opt-in cheaper silu in the Q*K^T epilogue of the tiled kernel, BF16 and dynamic INT8: a degree-3 polynomial exp with `vscalefps` and `rcp14` without a Newton step (relative error of silu at most 1.2e-4, against 5e-5 by default; P is rounded to BF16, or to S8 per row and 256-key block with INT8 P*V, either way). About 6% faster on DLRM v3 full-attention calls (3–5% on delta-mode and short-sequence calls), with the output error against FP64 unchanged; in the INT8 kernel the error is far below the INT8 rounding of P. The default path is bit-identical to running without the variable; the reference kernel ignores it. Cached on first read. | unset (off) | `0`/`false`/`off`/`no`, `1`/`true`/`on`/`yes`; other values are ignored with a warning (off) |
| `ZENDNNL_HSTU_ATTENTION_VARLEN` | Variable-length attention, overriding `hstu_attention_params::is_varlen`. `0` pads every sequence to `max_seq_len` and runs the kernel on the uniform layout, as without variable-length support: the output is unchanged, the cost is the padded rows and the copies (for comparisons). Full mode only; delta mode stays variable-length with a warning. Cached on first read. | unset (`is_varlen`, default `true`) | `0`/`false`/`off`/`no`, `1`/`true`/`on`/`yes`; other values are ignored with a warning (then `is_varlen` applies) |
| `ZENDNNL_HSTU_ATTENTION_INT8_QK` | Overrides `hstu_attention_params::is_qk_quant`: dynamic INT8 Q*K^T in the tiled kernel (Q and K quantized to S8 per token and head inside the kernel, `vpdpbusd` GEMM). Needs BF16 Q/K/V (otherwise dropped with a warning), `qk_dim` <= 133,144 (otherwise dropped with a warning) and AVX512-VNNI (otherwise the tiled kernel runs on BF16, with a warning); the reference kernel ignores it. Independent of `ZENDNNL_HSTU_ATTENTION_INT8_PV`. Cached on first read. | unset (`is_qk_quant` applies) | `0`/`false`/`off`/`no`, `1`/`true`/`on`/`yes`; other values leave `is_qk_quant` in effect |
| `ZENDNNL_HSTU_ATTENTION_INT8_PV` | Overrides `hstu_attention_params::is_pv_quant`: dynamic INT8 P*V in the tiled kernel (V quantized to S8 per 256-key block and channel, P per row and 256-key block, `vpdpbusd` GEMM). Same requirements and fallbacks as `ZENDNNL_HSTU_ATTENTION_INT8_QK`, except the `qk_dim` limit. Cached on first read. | unset (`is_pv_quant` applies) | `0`/`false`/`off`/`no`, `1`/`true`/`on`/`yes`; other values leave `is_pv_quant` in effect |

---

## GDN Configuration

| Variable | Description | Default | Valid Values |
|----------|-------------|---------|--------------|
| `ZENDNNL_GDN_KERNEL` | Kernel of `gdn_direct` (decodes and prefills alike), overriding `gdn_params::kernel`. Without it the native AVX-512 kernels run when they support the call (AVX512F, AVX512-BW/VL and AVX512-BF16; `head_k_dim` and `head_v_dim` multiples of 16 up to 256; `conv_width` up to 8; the rule `gdn_native_supported` reports, which does not read this variable) and the reference kernel otherwise. Forcing `native` on an unsupported call falls back to the reference kernel with a warning. Cached on first read. | unset (automatic) | `native`, `reference`; other values are ignored with a warning (then `gdn_params::kernel` applies) |
| `ZENDNNL_GDN_VERIFY_STREAM` | Whether the native speculative verify of `gdn_direct` writes the state after each token to its slot with non-temporal stores, from a per-thread copy that stays in cache. It does when the SSM pool's base, slot and head strides, state rows and value tiles are whole 64-byte lines and a sequence of the call stores a state, and uses regular stores otherwise; off always uses regular stores. Both give the same bits, and the API log line of the call says which ran (`verify_store=streamed` or `regular`). Cached on first read. | unset or empty (streamed) | `0`, `false`, `off`, `no` (regular stores); `1`, `true`, `on`, `yes` (streamed), in any case; other values are ignored with a warning (streamed) |
| `ZENDNNL_GDN_PREFILL` | Prefill algorithm of the native `gdn_direct` kernel for the prefill sequences of a call, overriding `gdn_params::prefill_algo`. Without it the chunked delta rule runs once the prefills of the call average at least 16 tokens with bf16 sources, 32 with f16 and 24 with f32 (the decodes of a mixed batch do not count), and the token-recurrent kernel otherwise. The chunked form takes bf16 GEMM operands for bf16 sources and FP32 ones for f16 and f32 sources (FP32 accumulation and state) and needs head dims that are multiples of 32 (and, with a fused norm, `round_core_out`); calls that do not qualify run the recurrent kernel, with a warning if `chunked` was forced. Cached on first read. | unset (automatic) | `recurrent`, `chunked`; other values are ignored with a warning (then `gdn_params::prefill_algo` applies) |

---

## Logging Configuration

Log levels control the verbosity of messages for different modules.

| Variable | Description | Default | Valid Values |
|----------|-------------|---------|--------------|
| `ZENDNNL_COMMON_LOG_LEVEL` | Log level for common module | `2` (warning) | `0` (disabled), `1` (error), `2` (warning), `3` (info), `4` (verbose) |
| `ZENDNNL_API_LOG_LEVEL` | Log level for API module | `2` (warning) | `0` (disabled), `1` (error), `2` (warning), `3` (info), `4` (verbose) |
| `ZENDNNL_TEST_LOG_LEVEL` | Log level for test module | `2` (warning) | `0` (disabled), `1` (error), `2` (warning), `3` (info), `4` (verbose) |
| `ZENDNNL_PROFILE_LOG_LEVEL` | Log level for profile module | `4` (verbose) | `0` (disabled), `1` (error), `2` (warning), `3` (info), `4` (verbose) |
| `ZENDNNL_DEBUG_LOG_LEVEL` | Log level for debug module | `2` (warning) | `0` (disabled), `1` (error), `2` (warning), `3` (info), `4` (verbose) |

### Log Level Descriptions

| Level | Name | Description |
|-------|------|-------------|
| 0 | `disabled` | Print no messages |
| 1 | `error` | Print only error messages |
| 2 | `warning` | Print error and warning messages |
| 3 | `info` | Print error, warning, and info messages |
| 4 | `verbose` | Print all messages |

---

## Profiler Configuration

| Variable | Description | Default | Valid Values |
|----------|-------------|---------|--------------|
| `ZENDNNL_ENABLE_PROFILER` | Enable/disable the profiler functionality | `false` (disabled) | `1` (enabled), any other value (disabled) |

---

## Diagnostics Configuration

The diagnostics layer gates expensive input-validation paths (null-pointer checks, dimension checks, quantization-parameter checks, and fused-MoE / group-MatMul contract checks) inside the low-overhead operators (`matmul`, `group_matmul`, `flash_sdpa`, `normalization`).  See `src/lowoha_operators/common/operator_instrumentation.hpp` for the gate implementation.

| Variable | Description | Default | Valid Values |
|----------|-------------|---------|--------------|
| `ZENDNNL_DIAGNOSTICS_ENABLE` | Master switch for runtime input validation in low-overhead operators.  When enabled, validators run and emit rich `log_error` diagnostics on contract violations.  When disabled, the gate collapses to a single predicted-taken branch with no validator body executed.  Cached on first read. | `1` (enabled) | `0` (disabled); unset or any other value (enabled) |

### Notes

- The gate covers diagnostic-only checks.  Memory-safety checks that are always required (e.g. empty-vector reject in `group_matmul_direct`, post-op `leading_dim` defaulting in `matmul`) execute unconditionally regardless of this flag.
- Profiling and logging are separate subsystems (`ZENDNNL_ENABLE_PROFILER`, `ZENDNNL_*_LOG_LEVEL`) and are NOT controlled by this flag.
- The value is captured once per process via `static const bool`, so in-process `setenv` / `unsetenv` calls after the first validator call have no effect.  Tests that need to deterministically toggle the gate must do so via `fork()` / `execve()` subprocesses (see `[15] TestDispatcherActiveTotalNegative` in `gtests/group_matmul/fused_moe/test_fused_moe.cpp`).

---

## LRU Cache Configuration

The LRU (Least Recently Used) cache stores precomputed data for reuse.

| Variable | Description | Default | Valid Values |
|----------|-------------|---------|--------------|
| `ZENDNNL_LRU_CACHE_CAPACITY` | Maximum number of entries in the LRU cache | `UINT_MAX` (unlimited) | Positive integer (uint32_t) |

### Eviction semantics by cache layer

Four distinct caches are involved in MatMul / Group MatMul execution
with different eviction semantics — readers of `ZENDNNL_LRU_CACHE_CAPACITY`
should know which one is actually governed:

- **AOCL DLP reorder cache** — backed by the generic `lru_cache_t`
  layer.  Default capacity `UINT32_MAX`, so populated entries are
  held for process lifetime and any prior prepack / warm-up
  guarantee holds.  Deployments that lower the capacity via
  `ZENDNNL_LRU_CACHE_CAPACITY` (env or matmul-config JSON) shrink
  the upper bound; prepacked entries can then be evicted under
  steady-state pressure and a subsequent runtime reorder spike
  can return.  Set the LRU capacity high enough to fit your full
  warm working set if you need eager prepack to hold.

- **Custom-kernel pack arena** — process-wide singleton that
  intentionally ignores the LRU eviction path
  (`pack.cpp::clear_custom_kernel_pack_cache_bf16` is the only entry
  that frees entries; regular operation never evicts).
  `ZENDNNL_LRU_CACHE_CAPACITY` does NOT govern this cache.
  Populated entries are held for process lifetime regardless of
  the LRU knob.

- **Blocked native BRGEMM (ALGO 3) layout cache** — process-wide; holds at most
  `ZENDNNL_LRU_CACHE_CAPACITY` layouts by refusing new entries, never by
  evicting: once full, a call on another weight packs it for that call
  only, and the first such call logs one warning line per process.  When
  the bytes at either end of a cached weight change (a weight refilled or
  reloaded at the same address), its next call packs it again.  The call
  after the one that packed a weight also reads all of its bytes, and so
  does the next call of every cached weight once a call finds that a
  weight served since its pack has changed: a change anywhere in the
  weight is then packed again too.  A weight refilled with other bytes
  only between its ends after that keeps giving the old weight's results
  until such a change of another weight is found, or a clear.  The old
  layout counts toward `ZENDNNL_LRU_CACHE_CAPACITY` and may stay allocated
  until a clear: a thread that was served a layout and then makes no call
  (an idle pool thread) keeps every layout dropped after that until it is
  served a cached layout again or exits.
  `clear_matmul_native_weight_caches()` frees the cached and the dropped
  layouts.  Each calling thread also keeps a memo of the layouts it was
  served (about 54 KB, freed at thread exit); the memo holds no layout
  memory, and its entries stop serving after a clear.

- **N-tile flat parallel packs** — one pack per expert weight that an N-tile flat parallel call, routed
  or grouped, reads (about the size of the weight, with columns rounded up to
  a multiple of 32, plus for DA8W8 and W4A8 4 bytes per column and weight
  scale group for its sums, and 4 more for the last weight scales a call gave
  it), made on the first call of either API that reads the weight, or a
  grouped call that names it among its prepack extras, and kept per weight
  and shape: a call with other weight-scale pointers replaces the weight's
  scales, not its pack. A routed layer also keeps a small entry per
  activation, bias types and source-scale form, with its experts' pack
  pointers and tile plans, replaced when the layer is seen with other
  weight-scale pointers or scale groups. A grouped call site (the weights
  its calls name, in any order) keeps pointers to the packs the store holds
  for its experts, under 256 bytes per expert and projection, and its calls'
  tile plans, under 1 KiB: a call that
  gives an expert other scales drops every site, so none keeps a pack the
  store has replaced, and past 1,024 sites they are all dropped. A grouped
  call already inside `group_matmul_direct` while a flush runs leaves no pack
  behind; one that reaches it after the flush packs the bytes it finds, so
  grouped calls on weights the host reloads or frees in place return before
  the flush is called. Each projection pool
  whose prepack extras a grouped call packed keeps an 8-byte fingerprint,
  at most 4,096. None of these uses `ZENDNNL_LRU_CACHE_CAPACITY`. `group_matmul_routed_moe_flush_weight_cache()`
  and `clear_grp_matmul_weight_caches()` each drop every pack, layer entry
  and call site, including the packs of weights no call reads anymore. With the
  process-wide weight-cache mode at `0`, N-tile flat parallel fails its calls without
  packing. A process forked while no N-tile flat parallel call or flush runs keeps these
  and serves its calls from them; a fork during one may leave a lock taken
  in the child.

- **N-tile flat parallel scratch** — per calling thread, about 3H + 3I + 24 bytes per
  (token, slot) pair and H + 4 per token of the largest quantized routed call
  the thread has run, 4H + 2I + 16 per pair of the largest 16-bit one, and
  for grouped calls K + 4 bytes per quantized row (4 per row and scale group
  with per-group source scales), plus the intermediate's rows of a fused call
  and about 100 bytes per unit of the call's queue (64 of them for a shared
  queue's progress).
  It stays until the thread exits or `clear_fused_moe_scratch()` runs; a
  call that needs more than 1 GiB frees it when it returns.

For memory-bounded deployments (multi-tenant, container quotas):

- `ZENDNNL_MATMUL_WEIGHT_CACHE=0` disables AOCL lazy/eager population.
  The grouped custom-kernel path uses per-call caller-owned packs instead of
  publishing persistent entries, and N-tile flat parallel fails its calls.
  Entries created before a runtime mode change are not implicitly reclaimed.
  From an outside-OMP quiescent window,
  `clear_grp_matmul_weight_caches()` releases the weight caches and
  `clear_fused_moe_scratch()` independently releases fused-MoE scratch.
  Under weight-cache mode 2, the weight-cache clear removes the BF16/FP16
  in-place image records but cannot restore the caller's raw weight bytes,
  so weights a call packed in place must be reinitialized before reuse.
  Do not clear and then reuse an already-packed buffer; release/replace it, or
  reload the original raw weights before the next call. For a `1 → 0 → 1`
  transition in which weights may change, quiesce, clear, replace or reload
  the weights, and only then re-enable caching.
- `clear_matmul_native_weight_caches()` clears native layouts and native-derived
  AOCL fallback prepacks before shared GGML normalizations; it retains ordinary
  grp_matmul/CK and AOCL layouts. `clear_matmul_aocl_weight_caches()` clears
  grp_matmul/CK and AOCL layouts before GGML, but retains native layouts. Both
  are process-wide within that scope and cannot restore caller-owned buffers
  rewritten at mode 2: free/replace those buffers, or reload every raw weight,
  before reuse. Library-owned GGML normalizations are recreated from immutable
  packs. The full clear additionally reaches every backend, oneDNN, and the
  calling thread's AOCL post-op metadata. The native BRGEMM keeps a record of
  up to 64 KiB for each buffer it rewrote, which no clear frees.
- `ZENDNNL_LRU_CACHE_CAPACITY=<N>` caps the AOCL reorder cache at
  `N` entries.  Smaller `N` yields lower steady-state memory but
  reintroduces reorder spikes when prepacked entries are evicted
  under capacity pressure.  It also caps the layouts the native BRGEMM
  layout cache holds, dropped ones included.  No effect on the
  custom-kernel pack arena.

---

## Testing/Debug Configuration

| Variable | Description | Default | Valid Values |
|----------|-------------|---------|--------------|
| `AI_GTEST_DEBUG` | Enable debug print output in AI gtests | `false` (disabled) | `1` or `true` (enabled) |

---

## Usage Examples

### Basic Configuration

```bash
# Use AOCL DLP blocked algorithm with weight caching
export ZENDNNL_MATMUL_ALGO=1
export ZENDNNL_MATMUL_WEIGHT_CACHE=1

# Enable verbose logging for debugging
export ZENDNNL_COMMON_LOG_LEVEL=4
export ZENDNNL_API_LOG_LEVEL=4
```

### Auto-Tuner Configuration

```bash
# Enable auto-tuner with custom iteration counts
export ZENDNNL_MATMUL_ALGO=auto
export ZENDNNL_MATMUL_SKIP_ITER=3
export ZENDNNL_MATMUL_EVAL_ITER=5
```

### Using Configuration File

```bash
# Use a JSON configuration file instead of individual env vars
export ZENDNNL_CONFIG_FILE=/path/to/zendnnl_config.json
```

### Performance Logs

```bash
# Enable profiler for performance analysis
export ZENDNNL_ENABLE_PROFILER=1
export ZENDNNL_PROFILE_LOG_LEVEL=4
```

---

## Configuration Priority

1. **JSON Configuration File**: If `ZENDNNL_CONFIG_FILE` is set and the file is valid, configuration is loaded from the file.
2. **Environment Variables**: If no config file is specified, individual environment variables are used.
3. **Default Values**: Built-in defaults are used for any unspecified settings.

---

## See Also

- `config/zendnnl_user_config.json` - Example JSON configuration file
- `zendnnl/src/common/config_manager.cpp` - Configuration manager implementation
- `zendnnl/src/common/op_config.cpp` - MatMul configuration implementation

