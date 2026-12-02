# Pooling review checks

Checks for a change to pooling (`pooling_direct`: the native u8 / s8 kernels,
oneDNN and the reference) under `zendnnl/src/lowoha_operators/pooling/`.
Apply them after [common](common/SUBSKILL.md) and the platform file.

Reference: `docs/operator/low_overhead_operator/lowoha_pooling_operator.md`.

## Functional correctness

- u8 and s8 tensors run on the native kernels only: another algorithm asked
  for them reports failure instead of leaving the output unwritten
  (`PoolingNative.OtherAlgorithmsReportU8AsFailure`), and native refuses f32
  and a u8 input of an s8 output (`PoolingNative.RefusesWhatItCannotRun`).

## Numerical correctness

- Native average pooling sums in int64 and divides in double past 32768
  positions, and clamps an empty window
  (`PoolingNative.LargeWindowsAverageExactly`, #960).

## Tests and validation quality

- A new path is checked against `PoolingNative.MatchesItsDefinition`, max
  and average pooling as defined, not against another algorithm.

## Validation

- gtests: `--gtest_filter='Pooling*:*/Pooling*'` (PR CI runs every gtest)
  at 3 and 16 threads.
- ISA: the native kernels need AVX-512 F, BW, VL and DQ; a native test
  skipped without them is not validated.
