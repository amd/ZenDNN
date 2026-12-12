# `families/int4/`: the INT4 module

The calls over an s4 weight in groups along K, or of one group over K, with
a source the call quantizes, on the INT8 tile and the INT4 kernels
(`brgemm/kernel/int8/native_int4_ukernel.*`, the M = 1 kernels in
`kernel/gemv/native_gemv_int8.cpp`). The weight's format is its module in
`formats/s4/`, its descriptor and decode: int4 is the planning of that
format on the INT8 tile. It builds on the INT8 module: the INT8 tile's
schedule terms, cost terms, fields, call and keys. How the core calls a
module, and the recipe of an optimization: `matmul_native/README.md`.

## Planning

Its row of the family table (`native_int4_family_plan()` in
`int4_plan.hpp`, from INT8's `native_int8_tile_family_plan`: the INT8
tile's `native_int8_schedule_terms` and `native_int8_tile_terms`), and these
hooks (`int4_plan.hpp`, `int4_plan.cpp`):

| Hook | Step |
|---|---|
| `native_int4_fields` | `native_int8_s4_fields` at `int4_l1_pct`: up to `decode_m` rows, the share of L1 the batches of the groups take (at -1 `kInt4FitL1Pct` where the weight fits the L2 caches of the plan's threads and the source rows of its row block fit one L2, else `kInt4StreamL1Pct`), and the copy threshold of the INT8 source (`int8_copy_par_min`) |
| `native_int4_model_plan` | `native_int8_s4_model_plan` at `cm_int4_min_m`: the M blocks of a single row block of that many rows or more whose slice does not divide its column tiles over the threads (2 to `kInt4RowBlocks` blocks), then the K passes of one group over K |
| `native_int4_validate` | `native_int8_tile_misfit` with the message of the INT4 kernels |
| `native_int4_plan_line_tile` | `native_int8_plan_line_head`, then the weight's format, its group size, the order of the group finish and the pass budget |

The rules are the INT8 module's rules of an s4 weight
(`families/int8/int8_s4_plan.hpp`), which the families of the GGML formats
stored as s4 (`families/ggml/q4_0/`, `families/ggml/q4_k/`) call with their own keys:
this module's hooks and keys change none of their plans.
`native_int4_pass_quads` (`int8_s4_plan.cpp`, declared in
`int8_tile_plan.hpp`) gives the quads of a K pass of the one group; the
INT4 tile (`families/int8/int8_group_tile.cpp`) calls it per tile.

## Keys

`int4_keys.hpp` (`native_int4_params_t`, `heuristic_params_t::int4`):
`int4_l1_pct` and `cm_int4_min_m`, both of a per-group call (every s4
call but those of a GGML weight, whose family has keys of its own). The
INT4 tile also reads the INT8 tile's keys of every scheme
(`int8_mr`, `int8_cw`, `direct_store`, `int8_copy_par_min`,
`int8_blocks_min_m`). The INT8 keys of a per-channel call (`int8_l2_pct`,
`int8_kc`, `bias_in_dequant`, `cm_int8_l1_pct`) are dropped from the
config of every s4 call: its pass budget starts from the built-in
`int8_l2_pct` share of L2.

## Cost terms and plan fields

The INT8 tile's terms of the group class (`native_int8_tile_terms`). Its
plan fields are the INT8 tile's (`native_int8_plan_t`); `pass_budget` holds
the batches' budget.

## Execution

The INT8 module's: `native_int8_prepare`, the INT4 group tile in
`families/int8/int8_group_tile.cpp` (`compute_int4_group_tile`,
`native_int4_request_octets`); its M = 1 tiles are the core's GEMV driver's.

## Machine conditions

The L1 and L2 bytes of the machine model and the L2 caches of a team
(`native_plan_l2_caches`, from the physical cores).

## Tests and fixture

`gtests/matmul_native/test_native_brgemm_int4.cpp`, the rules in
`gtests/matmul_native/families/test_native_tuning_rules_int4.cpp`, the cost
terms and the cost model's search in `families/test_native_cost_model_int4.cpp`,
the docs of its keys in `families/native_int4_key_docs.hpp`, its keys in
`NativeConfigSchema.FamilyKeys*` (`test_native_family_keys.cpp`). The tuner's
module `tools/native_brgemm_tuning/plan/families/int4.py` (`BUILDS_ON` int8),
its tests `tests/families/test_int4.py` and its fixture
`fixtures/plan_check_int4.json`, which a change of the INT8 module may
rewrite too.
