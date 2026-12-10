# GDN review checks

Checks for a change to the Gated DeltaNet operator (`gdn_direct`), under
`zendnnl/src/lowoha_operators/gdn/`. Apply them after
[common](common/SUBSKILL.md) and the platform file.

Reference: `docs/operator/low_overhead_operator/lowoha_gdn_operator.md`.

## Functional correctness

- Verify gives the bits of as many decode calls over the same sequences at the
  same `num_threads`: it takes its value tiles from `select_v_splits` as decode
  does and runs decode's tile step and conv (`GdnSpecVerify.MatchesDecodeSteps`).
  A change to the tiles, the tile step or the conv of one path changes the
  other's in the same pull request.
- Native verify streams each token's state to its slot with non-temporal
  stores only when `tiles_stream` holds (pool base, slot and head strides,
  state rows and value tiles on whole 64-byte lines) and a sequence of the call
  stores a state; otherwise, and with `ZENDNNL_GDN_VERIFY_STREAM` off, it takes
  the regular stores. Both give the same bits, and `test_api` counts the calls
  that stream (`GdnSpecVerify.StreamsOnlyWholeLinePools`,
  `GdnSpecVerifyDeathTest.StreamSwitch`).
- Verify continues sequence `i` from slot
  `spec_state_indices[i * spec_state_stride + num_accepted_tokens[i] - 1]` and
  stores the state after its token `t` in slot `t`. `num_accepted_tokens[i]` may
  exceed the row's tokens this step: a draftless row after a full accept
  (`GdnSpecVerify.NextStepContinuesFromTheAcceptedToken`).
- Verify rolls the conv buffer as vLLM does: the `conv_width - 2` taps from tap
  `num_accepted_tokens` move to the front and the row's tokens follow; the taps
  after them keep their values (`expect_conv_rolled`).
- A sequence whose slot is `pad_slot_id` (in verify, its first slot
  `spec_state_indices[i * spec_state_stride]`) touches neither pool. A padded
  decode or verify sequence writes zero output rows; a padded prefill leaves
  its output rows untouched, as does a prefill with no tokens. With the fused
  norm its `z` row, which may hold NaN, is not read
  (`GdnPrefillContract.PadSlotAndEmptySequenceAreSkipped`,
  `GdnSpecVerify.PadAndEmptySequencesAreSkipped`).
- A mixed call gives exactly a decode-only call followed by a prefill-only call,
  and the prefill algorithm is chosen from the prefills alone
  (`GdnMixedContract.EqualsSeparateDecodeAndPrefillCalls`).
- A continued prefill (`has_initial_state`) gives one call's outputs and final
  states bit for bit when the state is FP32 and both calls run the same kernel,
  a pinned `prefill_algo` (not `automatic`, which picks per call) and the same
  rounding options; the chunked form only at a cut on a 32-token chunk
  boundary (`GdnSplitPass`).
- `update_state = false` leaves both pools unchanged. Validation refuses it, a
  separate q / k / v and precomputed gates in a call with decodes, and verify
  takes none of them (`GdnApi.RejectsUpdateStateFalseMisuse`,
  `GdnApi.RejectsInvalidRuleInputs`, `GdnApi.RejectsInvalidSpecVerify`).
- `allow_neg_eigval` doubles beta in decode, verify, both prefill forms and the
  reference kernel, and is refused with precomputed gates
  (`GdnVariants.NegativeEigenvalueGate`).
- `native_supports` (head dims multiples of 16 up to `kMaxHeadDim`, conv width up
  to `kMaxConvWidth`, the ISA) is both what `gdn_native_supported` reports to
  zentorch and what dispatch runs. A forced `native` on a call it does not cover
  runs the reference kernel with a warning
  (`GdnApi.NativeSupportedQuery`, `GdnVariants.UnsupportedShapeFallsBackToReference`).
- The chunked prefill runs only with head dims that are multiples of 32 and,
  with the fused norm, `round_core_out`. Other calls run the recurrent form,
  with a warning when `chunked` was forced.

## Numerical correctness

- In decode and verify each token reads the state the previous token left,
  rounded to `state_dt` (in a per-thread copy when verify streams); the
  recurrent prefill keeps an FP32 tile across the call's tokens and rounds
  once, when it stores the final state. A change keeps each path's rounding:
  verify carrying FP32 from token to token would no longer give decode's bits
  with a bf16 or f16 state.
- The scalar conv (`conv1`, for conv states that neither the SD nor the DS
  vector path takes) runs in decode and in verify. Both call sites give the
  same bits only when the compiler cannot contract their multiply-adds
  differently (#993).
- Native decode and the recurrent prefill sum in different orders and agree to
  FP32 rounding, not bit for bit. Tests across the two use a tolerance; tests
  within one path compare bits.
- The chunked form takes bf16 GEMM operands for bf16 sources and FP32 ones for
  f16 and f32 sources (`chunk::operand_type`), with FP32 accumulation and
  state, so f16 keeps FP32 range (`GdnRuleInputs.F16ChunkedKeepsFp32Range`).
  Its tolerance against the reference kernel reflects that, and its value
  blocks stay bit-exact across splits
  (`GdnChunkedValueBlocks.BitExactAcrossSplits`).
- With the fused norm and `round_core_out`, the core output is rounded to the
  activation type before the gated RMSNorm, as vLLM's unfused core-then-norm
  pipeline reads it (`GdnVariants.FusedNorm`).

## Memory and lifetime

- `scratch_f32` buffers are per calling thread and only grow. A buffer shared
  with a parallel region is requested before it. An id requested inside the
  region is per OpenMP thread and differs from every id the calling thread
  shares with that region, since thread 0 is the calling thread. A new id
  extends `bufs` and states how large it grows.
- Streamed verify keeps one head for each thread that can get recurrence
  units, `workers = min(units, threads)`, counting only the units of the
  sequences that store states: each thread takes a balanced contiguous range
  of those units, so in any team only threads below `workers` get units and
  index the heads. A change to that partition changes the head count with it
  (`GdnSpecVerify.StreamsWithOneHeadPerWorker`).
- Pool accesses use the pool's strides (`ssm_state_slot_stride`,
  `ssm_state_head_stride`, `conv_state_slot_stride`, `conv_state_tap_stride`,
  `conv_state_dim_stride`), so padded slots and the SD and DS conv layouts stay
  supported (`GdnVariants.PaddedConvStateLayouts`,
  `GdnSpecVerify.MatchesDecodeOnAnyConvLayout`).

## Concurrency and OpenMP

- Decode and verify run the conv, the recurrence and the fused norm as loops of
  one parallel region. The norm loop reads every recurrence unit's FP32 rows,
  so it stays behind a barrier.
- A recurrence unit is one (sequence, value head, value tile). It writes only
  its own state and output columns, and tiles stay multiples of 16 columns.
- Streamed stores are weakly ordered: each thread fences (`_mm_sfence`) before
  the region ends, and no loop of the call reads a slot it streamed.
- `gdn_chunk_split` simulates the `schedule(dynamic, 1)` loop the chunked
  prefill runs; a change to either keeps the other in step.

## Performance and overhead

- Decode and verify are bound by SSM state traffic: Qwen3.8-27B's FP32 state is
  3 MiB a sequence and layer, and verify reads it once and stores it once a
  token. A performance claim states the batch, the tokens per sequence,
  `state_dt` and the pod's memory bandwidth per core.
- A change to how verify stores its states, or to when it streams, is measured
  in a model step (vLLM speculative decoding) with `ZENDNNL_GDN_VERIFY_STREAM=0`
  and `=1` on one pod, not only with back-to-back calls, which also pay the
  write-backs of the call before them.
- Calls with few sequences are latency-bound. A change measured at a large
  batch is also measured at one and two sequences.

## Tests and validation quality

- The kernel tests skip when `ZENDNNL_GDN_KERNEL` or `ZENDNNL_GDN_PREFILL` is
  set (`kernel_env_set`, `prefill_env_set`), the store-path checks when
  `ZENDNNL_GDN_VERIFY_STREAM` is set (`stream_env_set`), and the
  `GdnApi.Rejects*` tests when `ZENDNNL_DIAGNOSTICS_ENABLE=0`
  (`GDN_SKIP_UNLESS_VALIDATING`); such a run does not validate them.
- Native verify tests run at 1 and 64 threads (`verify_threads`). A change to the
  tile split adds a thread count at which `select_v_splits` picks another split
  for the test's batch.
- A test that asserts the verify store path with a bf16 or f16 state pins
  `num_threads`: the thread count picks the value tiles, and a 16-column bf16
  or f16 tile is not whole lines. With an FP32 state the split never changes
  the path.
- `GdnSpecVerify.MatchesDecodeOnAnyConvLayout` runs its decode twin on verify's
  conv strides (`verify_layout`); a change to the conv layouts verify accepts,
  or to which conv path a stride selects, adds its layout there.
- A change to decode also runs `GdnSpecVerify`, which must keep decode's bits. A
  change to the chunked prefill runs `GdnChunkedPrefill`,
  `GdnChunkedValueBlocks` and `GdnSplitPass`.

## Code quality and documentation

- The operator doc's guarantees (split passes, verify equal to decode, pad
  slots) and its kernel sections match the code.

## Validation

- gtests: `gtests/test_gdn.cpp` (`--gtest_filter='*Gdn*'`) and
  `gtests/test_gdn_ck_gemm.cpp` (`GdnCk*`).
- BenchDNN: `benchdnn/doc/gdn.md`. It runs non-speculative batches only, so a
  verify change brings its own op-level timing and a model-level run.
- Shapes: `benchdnn/input/gdn/gdn_models.txt` (Qwen3.5-9B, Qwen3.6-35B-A3B and
  Qwen3.8-27B linear-attention layers).
- Baseline: merge-base with the same input lines and build. For verify, a vLLM
  speculative-decoding run (MTP or DFlash) on the same pod, with merge-base
  runs before and after the change's run. The repository sets no regression
  threshold.
- Paths: `ZENDNNL_GDN_KERNEL=native|reference`,
  `ZENDNNL_GDN_PREFILL=recurrent|chunked` and `ZENDNNL_GDN_VERIFY_STREAM=0|1`.
- ISA: the native kernels need AVX512-F, BW, VL and AVX512-BF16
  (`cpu_has_native_isa`). A skip without them is not validated.
