# Convolution review checks

Checks for a change to the convolution (`conv_direct`: the native direct
convolution, oneDNN and the reference), under
`zendnnl/src/lowoha_operators/conv/`. Apply them after
[common](common/SUBSKILL.md) and the platform file. A change to the native
matmul kernels or tables the per-tap kernels call also applies
[matmul](matmul.md); pooling's checks are [pooling](pooling.md).

Reference: `docs/operator/low_overhead_operator/lowoha_conv2d_operator.md`.

## Functional correctness

- `native_direct` declines, and the call runs on the reference, every call
  its kernels do not cover: grouped and depthwise filters, a width dilation
  over a filter of few input channels (its rows folded into the reduction,
  `fold_kw`), types other than the INT8 and BF16 families, and an INT8
  reduction past the exact int32 range. A call of no algorithm takes
  `conv_default_algo()` (the configured one, else `native_direct`): only a
  call that names oneDNN runs on it. A declined call is never timed or logged
  as native: benchdnn's row reads `native(declined)` (`env(declined)` for an
  empty `algo`) and plan-only mode prints `[CONV.NATIVE] declined: <why>`
  (#968).
- A call's groups are positive and divide its input and output channels
  (`validate_conv_inputs`). Grouped and depthwise filters take `hwio`, `oihw`
  or `ohwi`; INT8 grouped and depthwise calls run on the reference, and
  oneDNN hands them, and depthwise filters outside `hwio`, to it too.
- Streaming stores (`conv_plan_t::stream`: the whole rows of a bf16 output of
  a call past its threads' L3) are weakly ordered: every thread that writes
  them fences them before the call returns.
- A natively packed filter (`conv_weight_layout_t::native`) is accepted by
  `native_direct` only. Its header (magic, version, family, fold, dims) is
  checked against the call before any byte of it is read.
- Post-ops apply in the call's order: the fused chain in registers (residual
  add or sum, relu, requantization) and the generic epilogue over the f32
  tile give the same chain. A quantized binary operand is dequantized with its
  own scale and zero point.
- Input, filter and output scales are finite and above zero
  (`positive_scales`), checked once per call in validation, not in kernels.

## Numerical correctness

- INT8 sums are exact int32: `kh * kw * ic` products of the input (u8, or s8
  read as u8 + 128) by s8 never exceed int32. A reduction that could is
  declined, not wrapped or split.
- An s8 input's +128 is corrected with the filter's column sums: per segment,
  and per block for blocks of several taps. A change to the packed layout or
  to the fold keeps the sums the kernels read in step with the shift.
- A u8 or s8 output is the requantized f32 value rounded to nearest even
  once. `check_output` (`gtests/conv_native/conv_test_utils.cpp`) accepts the
  other neighbour only within 1e-3 of a step from a half step; a change that
  rounds twice or truncates fails it.

## Memory and lifetime

- Process-wide state (the pack cache, the plan cache, the configuration and
  tuning state, oneDNN's caches) is allocated with `new` and never
  destroyed, and per-thread state is a trivially destructible pointer with an
  owner, so a convolution from an exit handler still plans and runs
  (`ConvNativeTuning.PlansFromAnExitHandler`, `ConvNative.RunsFromExitHandlers`).
- A buffer kept across calls (`conv_kept_buffer`) stays within its bound; the
  pack cache within its filter and byte bounds, with the generation counter
  that keeps a publication in flight from undoing a clear.

## Caches and kept state

- The pack cache keys a filter on its address, layout, family and dims, and
  a sampled fingerprint. `is_weights_const == false` never caches, and
  `ZENDNNL_CONV_WEIGHT_CACHE=0` or `ZENDNNL_CACHE_OFF=1` turn it off
  (`conv_weight_cache_enabled`).
- The plan cache keys every problem field the plan reads (`problem_key`). A
  new input of the plan is a problem field in the key, or process-wide state
  read once that `conv_native_reload_config` re-reads with the cache dropped.

## Concurrency and OpenMP

- A call runs one parallel region of the call's threads. Its grid
  (`oc_threads` across the output channels, the rest across the pixels)
  divides the threads, and each output element has one writer. An
  `oc_threads` that does not divide them is ignored with a warning.
- The input's quantization and staging use the call's thread count, not
  OpenMP's default (`conv_quantize_input`).

## Planner and integer arithmetic

- A change that must not move a plan shows no line but those it names in
  `tools/native_conv_tuning/tune.py plans` of the merge base against the
  head (every line of the ResNet50 inputs and the corpus, at five thread
  counts, under the heuristic and three overrides).
- The planner reads machine facts only from `native_hw()`, the native
  BRGEMM's machine model and `ZENDNNL_CONV_NATIVE_UARCH`. No new figure of a
  machine is typed into the code.
- Config keys, their ranges and defaults live in `kConfigKeys` alone: the
  parser and the schema dump read it, and a key added there refreshes
  `tools/native_conv_tuning/fixtures/schema_dump.json`
  (`tune.py schema --machine-of`).
- A tuning file of version 2 applies only where its `hardware` block holds
  (`native_hardware_refusal`), and is read within the native BRGEMM's limits
  (`native_tuning_text`). A committed tuning file is named by its machine
  type, holds no measured number (a time or a gain), and its block names
  public facts only.
- A config key's value is bounded so that the planner's products of it
  cannot overflow `int64_t` (`kConfigKeys`' `hi`).

## Performance and overhead

- The hot loops are the batch-reduce kernels
  (`conv_native/kernel/conv_native_kernels.cpp`), the native matmul kernels
  of the per-tap kind, and the looper's tile loop. A change to them, or to
  what a call computes before them, needs the ResNet50 per-layer A/B of
  `benchdnn/input/conv/resnet50_int8.txt` and `resnet50_bf16.txt` at batch 1,
  16 and 64, base against head in interleaved runs, within noise.
- Validation and the plan lookup run on every call. A new check there is
  branch-free or done once per filter: the first scale check cost 2% at
  batch 1 until it was vectorized (#960).
- `tune.py objects` of the merge base against the head lists every changed
  object; an object of a hot loop that changes needs the A/B.

## Tests and validation quality

- A new path is checked against the f64 oracle of `conv_test_utils.cpp` on
  each algorithm that reaches it, and on native under the forced plans
  (`plan_configs()` in `test_conv_native.cpp`) at 16 and 5 threads.
- A native test asserts that the native convolution ran
  (`native_conv_runs()`), so it cannot pass on a fallback; a oneDNN test
  asserts that oneDNN ran (`conv_onednn_runs()`), and skips with the reason a
  call oneDNN hands to the reference (`conv_onednn_refusals()`).
- A post-op's parameters in a test are values that change its result (an
  alpha other than 1, an operand's scale other than 1 and zero point other
  than 0), so an algorithm that ignores them fails.
- A change to benchdnn's conv input updates `benchdnn/doc/conv.md` and
  `tools/native_conv_tuning/problems.py` together, and both refuse the same
  lines.

## Validation

- gtests: `--gtest_filter='Conv*:*/Conv*:Pooling*:*/Pooling*'` (the conv and
  pooling suites; PR CI runs every gtest) at 3 and 16 threads; the tuner's
  host tests,
  `python3 -m unittest discover -s tools/native_conv_tuning/tests -t tools`.
- BenchDNN: `benchdnn/doc/conv.md`; plan-only lines with
  `CONV_BENCH_PLAN_ONLY=1`.
- Shapes: `benchdnn/input/conv/resnet50_int8.txt`, `resnet50_bf16.txt`, and
  `tools/native_conv_tuning/gate_corpus.txt`.
- Baseline: the merge base's build, same dependencies and pinning; a ResNet50
  layer slower beyond the noise blocks a merge.
- Paths: `ZENDNNL_CONV_ALGO` (`native`, `onednn`, `reference`),
  `ZENDNNL_CONV_NATIVE_CONFIG`, `ZENDNNL_CONV_NATIVE_TUNING_FILE`,
  `ZENDNNL_CONV_NATIVE_UARCH`, `ZENDNNL_CONV_WEIGHT_CACHE`.
- ISA: native INT8 needs AVX512-VNNI and BF16 AVX512-BF16, beside AVX-512
  F, BW, VL, DQ and FMA; a native test skipped without them is not
  validated.
