# `families/int8/`: the INT8 module

The calls over an s8 weight, on the INT8 tile and the INT8 kernels
(`brgemm/kernel/int8/native_int8_ukernel.*`, the M = 1 kernels in
`kernel/gemv/native_gemv_int8.cpp`): per channel (weight scales per column;
a bf16 or f32 source the call quantizes, or a u8 or s8 one) and per group
(weight scales per group along K). The INT8 tile, its call and its cost
terms serve the INT4 module too, which builds on this one. How the core
calls a module, and the recipe of an optimization: `matmul_native/README.md`.

## Planning

Its row of the family table (`native_int8_family_plan()` in
`int8_plan.hpp`, from `native_int8_tile_family_plan`, which INT4's row
takes too): no `tall_cols` (the INT8 kernels' rows per call come from the
route table), and these hooks (`int8_plan.hpp`, `int8_plan.cpp`,
`int8_cost.cpp`):

| Hook | Step |
|---|---|
| `native_int8_schedule_terms` | the blocks rule from `int8_blocks_min_m` rows; at 0 or less (-1 by default) from `kInt8BlocksMinM` rows where the tile's B slab over K fills L1 and the L3 domain is not wide, else from half as many rows more (INT4 takes it too) |
| `native_int8_fields` | the INT8 L1 pass of a per-channel plan (bounded by `l1_pass_max_mb` rows on a wide L3 domain), and the copy threshold of the INT8 source (`int8_copy_par_min`) |
| `native_int8_model_plan` | the cost model's choice for a per-channel plan: two row groups of half an even team that divide the column tiles, or of the larger and the smaller half of an odd team where no L3 domain reads more bytes than in the slice (`native_groups_traffic_holds`); where one core streams slower than its share of the domain's link and `cm_int8_l1_pct` is set, the block of three calls with the L1 pass at that share of L1 |
| `native_int8_validate` | `native_int8_tile_misfit`: a kernel of the call's scheme for the rows per call at an allowed width |
| `native_int8_tile_terms` | the cost terms of the tile: its call and pass widths, rows per call, the `int8_l2_pct` share of L2, the kernels' accumulator sets; per channel the K passes of each tile's rows, per group the groups over K and their L1 fit (INT4 takes it too) |
| `native_int8_plan_line_tile` | `native_int8_plan_line_head` (rows per call, widths; scheme and direct store of a scheme other than per channel), then a per-channel call's K pass, direct store and bias placement |

`native_int8_plan_defaults`, which the core calls for every plan before
`fields`, sets the INT8 tile's fields every plan carries (the rows per call
by the route, the widths, the pass budget, the pinned K pass, the direct
store, the bias placement, the scheme); the plan dump prints them for the
plans of the INT8 tile only, so a change of what it writes rewrites the
INT8 and INT4 fixtures, as a change of this module.
`native_int8_pass_quads` (`int8_plan.cpp`, declared in `int8_tile_plan.hpp`)
gives the quads of a K pass; the channel tile calls it per tile.

## Keys

`int8_keys.hpp` (`native_int8_params_t`, `heuristic_params_t::int8`):
`int8_mr`, `int8_cw`, `int8_l2_pct`, `int8_kc`, `direct_store`,
`bias_in_dequant`, `int8_copy_par_min`, `int8_blocks_min_m` and
`cm_int8_l1_pct`; `direct_store` and `bias_in_dequant` are older names,
without the prefix. `int8_l2_pct`, `int8_kc`, `bias_in_dequant` and
`cm_int8_l1_pct` apply to a per-channel call only: the planner drops them
from the config of a call of another scheme (`native_config_for_scheme`),
every s4 call included. The INT4 tile reads the other keys too.

## Plan fields

`int8_plan_fields.hpp`: `native_int8_plan_t` (`native_plan_t::int8`:
`paired_wider`, the rows per call at both widths, the widths, the pass
budget, the pass quads, the direct store, the bias placement, the scheme),
at fixed offsets of the plan, which every plan carries. The tile's helpers
(`native_int8_col_width`, `native_int8_call_rows`, `native_int8_pass_cols`,
`kNativeInt8MaxCallCols`) are in `int8_tile_plan.hpp`.

## Execution

- `int8_call.hpp`, `int8_call.cpp`: the call's decision (`decide_int8_call`,
  `check_int8_call`: the scheme, the groups, the order of the finish).
- `int8_exec.hpp`: `native_int8_prepare`, once per call
  (the call's operands, its group shifts and chunk claims, the bias in the
  dequantization, the direct store), the rules the core asks
  (`native_int8_bias_in_dequant`, `native_int8_tile_alpha_beta`); the M = 1
  tiles of INT8 and INT4 are the core's GEMV driver's (`gemv_units_call`).
- The epilogue (`common/native_epilogue.cpp`, core) keeps two INT8 rules
  of the same calls: the refusal of INT8 alpha and beta outside the INT8
  tile, the other side of `native_int8_tile_alpha_beta`, and the
  requantization of integer destinations (`ep.requant`). A change of where
  alpha and beta apply edits it too.
- `int8_tile.hpp`, `int8_tile.cpp`, `int8_tile_internal.hpp`: the INT8 tile;
  `int8_channel_tile.cpp` its per-channel tile; `int8_group_tile.cpp` its
  per-group tile and the INT4 group tile (`compute_int4_group_tile`), which
  shares its finish, unit scales and column readers.

## Machine conditions

A wide L3 domain (`c.machine.wide_domain`: the blocks rule's rows, the L1
pass's bound), the threads of a domain (`c.dt`), the L1 and L2 bytes of the
machine model.

## Tests and fixture

`gtests/matmul_native/test_native_brgemm_int8.cpp`,
`test_native_brgemm_int8_group.cpp`, `test_native_brgemm_int8_scales.cpp`,
the call's decision in `gtests/test_quant_layout.cpp`, the cost terms and
the cost model's search in
`gtests/matmul_native/families/test_native_cost_model_int8.cpp`, the tile's
helpers in `families/test_native_tuning_plan_int8.cpp`, the docs of its
keys in `families/native_int8_key_docs.hpp`, its keys in
`NativeConfigSchema.FamilyKeys*` (`test_native_family_keys.cpp`). The tuner's
module `tools/native_brgemm_tuning/plan/families/int8.py`, its tests
`tests/families/test_int8.py` and its fixture `fixtures/plan_check_int8.json`.
