# `families/bf16/`: the BF16 module

The calls over a bf16 weight and a bf16 source, on the BF16 kernels
(`brgemm/kernel/bf16/`, the M = 1 kernels in
`kernel/gemv/native_gemv_bf16.cpp`). The weight's format is its module in
`formats/bf16/`. How the core calls a module, and the recipe of an
optimization: `matmul_native/README.md`.

## Planning

Its row of the family table (`native_bf16_family_plan()` in
`bf16_plan.hpp`, from the core's `native_rows_family_plan`) takes the data
of the float families (`tall_cols` of `kNativeMaxCallCols`, alias rows)
and these hooks (`bf16_plan.hpp`, `bf16_plan.cpp`); its row groups of any
team are its traits' (`bf16_traits.hpp`, below):

| Hook | Step |
|---|---|
| `native_bf16_k_passes` | the K passes of rows calls (`native_rows_k_passes`), the L1 pass only up to `decode_m` rows (`native_rows_passes_t::l1_max_m`) |
| `native_bf16_schedule_terms` | the terms of the rows calls, and a small weight, which keeps the slice under the traffic rule and the narrow blocks |
| `native_bf16_schedule` | after the blocks rule: the blocks of a mid-sized slice, the blocks of two column tiles of a wide slice on a team of two to four L3 domains of at most 8 cores, the row groups of a team that is not a multiple of the L3 domain, the blocks of a vocabulary projection; whether the narrow blocks follow |
| `native_bf16_shape` | the traversal of a slice (`bf16_traversal`: also the column walk of a vocabulary projection by several threads of one large L3 domain, and row blocks of a column walk on a large domain cut to each thread's share of L2) and its superblocks (`bf16_superblock`, `sb_kib`) |
| `native_bf16_refine` | tiles of 64 or 128 columns where the 32-column plan has fewer than two column tiles per L3 domain of the team (`bf16_narrow_n`, from `bf16_narrow_n_min_m` rows), planned by every rule at their width |
| `native_bf16_model_plan` | `native_rows_model_plan` with the K bound of the M blocks of long weight streams (`cm_block_k`, `native_rows_model_t::block_k_bound`); a plan of fewer column tiles than threads, which the model leaves to the rules, takes 8 rows per call on a large L3 domain unless its busiest worker gets more work (the short-rows rule) |
| `plan_line_pass` | the core's `native_rows_plan_line_pass` (`kc=`) |

## Keys

`bf16_keys.hpp` (`native_bf16_params_t`, `heuristic_params_t::bf16`):
`bf16_narrow_n`, `bf16_narrow_n_min_m`, `bf16_traversal`,
`bf16_superblock` and `sb_kib` (an older name, without the prefix). The
keys `bf16_l2_pct`, `bf16_copy_par_min`, `bf16_alias`, `bf16_alias_mr` and
`bf16_blocks_min_m` are read by the rules of every float family and are
generic.

## Cost terms and plan fields

The core's rows terms (`native_rows_tile_terms`: the slab, the rows per
call, the K pass, the L1 fit and the `bf16_l2_pct` share of L2). No plan
field of its own: the rules set the generic `traversal` and `sb_blocks`.

## Execution

`bf16_exec.hpp`: `native_bf16_prepare`, once per call
(the source rows, the kernels of the plan's rows per call and, for tiles
that pair gated halves, the paired kernels, the destination of a direct
store; for a call of one K pass whose kernels add no bias and apply no
post-op, the plain kernels themselves, `bf16_brgemm_plain_table`, and for
one whose kernels store its tiles with a bias or a post-op the general
ones, `bf16_brgemm_general_table`, in place of the entries that go on to
them);
`native_block_traits<native_route_t::bf16>` (the operands, the
kernel calls and the direct-store flag, which `route_block` reads at
compile time; the direct and masked store calls stay in `route_block`, on
the BF16 operands and kernel signature, the row calls of a one-pass tile
of full columns into a bf16 dst in a loop of their own, `direct_rows`);
`native_bf16_gemv_kernel` (the M = 1 kernel of the call's blocks, which
the core's GEMV driver runs).
`bf16_traits.hpp`:
`native_family_exec_traits` (the defaults, `native_family_exec_defaults`:
row groups of any team and column count, read by the partition and by the
planner through `native_row_groups_any_shape`).

## Machine conditions

A wide L3 domain (`c.machine.wide_domain`: the least N of the slice's
blocks, the vocabulary column walk, the L2 panel, the short rows), the
cores of a domain (`native_plan_domain_cores`: the wide blocks' domains of
at most 8 cores), the threads of a domain (`c.dt`: the narrow-N rule, the
superblocks, the vocabulary column walk), the L2 caches a team shares
(`native_plan_l2_caches`: the L2 panel), the L2 and L3 bytes of the
machine model.

## Tests and fixture

The module's rules and its cost model's search in
`gtests/matmul_native/families/test_native_cost_model_bf16.cpp`, the rules
it shares with the other float families in `test_native_tuning_rules.cpp`
and `test_native_cost_model.cpp`, M = 1 in `test_native_gemv.cpp`, the docs
of its keys in `families/native_bf16_key_docs.hpp`, its keys in
`NativeConfigSchema.FamilyKeys*` (`test_native_family_keys.cpp`). The tuner's
module `tools/native_brgemm_tuning/plan/families/bf16.py`, its tests
`tests/families/test_bf16.py` and its fixture `fixtures/plan_check_bf16.json`.

A BF16 rule change still edits shared tests:
`NativeTuningRules.BlocksRuleNarrowN` (the narrow-N rule), the BF16
expectations of `EachRuleChangesOnlyItsFields`,
`WorkedExamples`, `DecodePassShares` and `DomainBoundsReadTheMachineCores`
(`test_native_tuning_rules.cpp`, `test_native_cost_model.cpp`, which plan
BF16 problems with the built-in parameters on the synthetic machines,
the wide domain included), the BF16 keys' settings of `kSameBitsSettings`
(`test_native_tuning_exec.cpp`), and the BF16 switches of `kNativeRulesOff`
(`native_brgemm_test_utils.hpp`).
