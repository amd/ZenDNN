<!--
Fill in every section; write "N/A" with a reason where one does not apply.
Report performance as percentages and ratios only: keep absolute timings,
machine and host names and internal paths out of the PR.
-->

## Summary

JIRA: <!-- ZENAI-<id> or LWPZENDNN-<id> -->

<!-- What the change does and why: the problem, the approach, and anything a
reviewer should look at first. For a bug fix, how to reproduce it. -->

## Type of change

- [ ] Bug fix
- [ ] New feature (operator, data type, option, API)
- [ ] Performance
- [ ] Refactor (no change in behavior)
- [ ] Build, CI or dependencies
- [ ] Tests only
- [ ] Documentation, scripts or tools only

## Components

- [ ] Matmul / batched matmul (LowOHA or Tensor API)
- [ ] Grouped matmul / MoE
- [ ] Reorder
- [ ] Convolution / pooling
- [ ] SDPA / softmax / normalization / GDN / HSTU attention
- [ ] Embedding bag
- [ ] Memory, tensor, quantization or common code
- [ ] BenchDNN
- [ ] Build (CMake, dependencies)
- [ ] gtests, examples, docs, scripts or tools

## Changes

<!-- The changes, one bullet each. -->

## Compatibility

- [ ] No change to public APIs, environment variables, defaults, results or output formats

<!-- Otherwise list each change and who it affects: framework plugins (zentorch,
zentf), direct integrations (vLLM, oneDNN), BenchDNN output readers. -->

## Testing

<!-- Commands run and results. Keep what applies; add what is missing. -->

- [ ] Builds cleanly (Release, `-Werror`); the CI covers GCC, Clang and MSVC
- [ ] gtests of the touched components pass, e.g. `./install/gtests/gtests --gtest_filter=<Suite>/<Test>.*`
- [ ] Tests added or updated for this change (a bug fix gets a test that fails without it)
- [ ] BenchDNN runs the affected operator and configurations without errors
- [ ] Examples still build and run (API changes)

## Performance

<!--
Required for a performance change, and for any change to kernels, routing,
packing, threading, memory allocation or defaults. Otherwise write
"Not affected" and why.

Compare the merge base with this PR on the same dedicated CPUs of one NUMA
node (local memory, nothing heavy on the socket), same threads, allocator
and ZENDNNL_* settings, in alternating runs.

- Matmul: paste ab_report.md of the BenchDNN A/B check (smoke tier; full tier
  for kernel, default, routing or packing changes):
    numactl --cpunodebind=<node> --membind=<node> python3 scripts/benchdnn_ab_compare.py run \
        --base-bin <merge-base build>/benchdnn --pr-bin <PR build>/benchdnn --tier smoke -o ab_out
  See benchdnn/doc/matmul_sweep.md, "A/B check of a change".
- Other operators: BenchDNN with the operator's input files (benchdnn/doc/<operator>.md),
  at least three alternating runs per side; give the median change per
  configuration and the geomean, in percent.
- Optional, end to end: framework or serving throughput and latency change
  (zentorch, vLLM) for the affected models.

Explain or fix every regression.
-->

## Checklist

- [ ] Each commit message carries the JIRA ID, `Signed-off-by` and `Change-Id`
- [ ] Code is formatted (`scripts/check_format.sh --check`, clang-format 18)
- [ ] New files have the license header
- [ ] Documentation is updated for user-visible changes (README, `docs/`, `benchdnn/doc/`)
- [ ] I have reviewed my own diff
