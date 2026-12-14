# `families/int8/`: the INT8 module

The calls over an s8 weight, on the INT8 tile and the INT8 kernels
(`brgemm/kernel/int8/native_int8_ukernel.*`, the M = 1 kernels in
`kernel/gemv/native_gemv_int8.cpp`): per channel (weight scales per column;
a bf16 or f32 source the call quantizes, or a u8 or s8 one) and per group
(weight scales per group along K). The weight's format is its module in
`formats/s8/`, its descriptor and decode. The INT8 tile, its call and its
cost terms serve the INT4 module and the modules of the GGML formats
(Q4_0, Q8_0, Q4_K) too, which build on this one. How the core calls a
module, and the recipe of an optimization:
`matmul_native/README.md`.

## Planning

Its row of the family table (`native_int8_family_plan()` in `int8_plan.hpp`,
from `native_int8_tile_family_plan`, which the rows of INT4, Q4_0 and Q4_K
take too; Q8_0's row is this one): no `tall_cols` (the INT8 kernels' rows
per call come from the route table), and these hooks (`int8_plan.hpp`,
`int8_plan.cpp`, `int8_cost.cpp`):

| Hook | Step |
|---|---|
| `native_int8_tile_cols` | the widest tile of a per-channel plan of wide calls: `kNativeInt8WideCols` (64) columns from `int8_wide_min_m` rows, at -1 from 32 rows on a machine of `int8_wide_dot` (a call of at most `l1_pass_max_mb` rows only where the threads take the wide tiles evenly) and never elsewhere; a plain call (not a gated one) over blocks of 32 columns and an N of whole such tiles, whose `int8_cw` allows 32; else the pack width (the INT8 row's only: INT4's takes the core's) |
| `native_int8_schedule_terms` | the blocks rule from `int8_blocks_min_m` rows; at 0 or less (-1 by default) from `kInt8BlocksMinM` rows where the tile's B slab over K fills L1 and the L3 domain is not wide, else from half as many rows more (INT4 takes it too) |
| `native_int8_fields` | the per-channel tile's fields (below); the INT8 L1 pass of a per-channel plan, bounded by `l1_pass_max_mb` rows on a wide L3 domain; and the copy threshold of the INT8 source (`int8_copy_par_min`) |
| `native_int8_model_plan` | the cost model's choice for a per-channel plan: two row groups of half an even team that divide the column tiles, or of the larger and the smaller half of an odd team where no L3 domain reads more bytes than in the slice (`native_groups_traffic_holds`); where one core streams slower than its share of the domain's link and `cm_int8_l1_pct` is set, the block of three calls with the L1 pass at that share of L1 |
| `native_int8_validate` | `native_int8_tile_misfit`: a kernel of the call's scheme for the rows per call at an allowed width; the per-channel tile's fields in a per-channel plan only; wide calls of rows the kernels of 64 columns have |
| `native_int8_tile_terms` | the cost terms of the tile: its call and pass widths, rows per call, the `int8_l2_pct` share of L2, the kernels' accumulator sets; per channel the K passes of each tile's rows, per group the groups over K and their L1 fit (INT4 takes it too) |
| `native_int8_plan_line_tile` | `native_int8_plan_line_head` (rows per call, widths, where a call that quantizes its source did, `int8_dq`; scheme and direct store of a scheme other than per channel), then of a per-channel call the rows of its wide calls (`int8_wide`) and the u8 view (`int8_src=u8`), each where the plan has it, its K pass, direct store and bias placement |

`native_int8_plan_defaults`, which the core calls for every plan before
`fields`, sets the INT8 tile's fields every plan carries (the rows per call
by the route, the widths, the pass budget, the pinned K pass, the direct
store, the bias placement, the scheme, and where the call quantizes a
source it quantizes, below); the plan dump prints them for the
plans of the INT8 tile only, so a change of what it writes rewrites the
fixtures of INT8 and of the families that build on it, as a change of this
module. `native_int8_pass_quads` (`int8_plan.cpp`, declared in
`int8_tile_plan.hpp`) gives the quads of a K pass; the channel tile calls it
per tile.

The rules of the INT8 tile over an s4 weight (`int8_s4_plan.hpp`,
`int8_s4_plan.cpp`) are helpers each family of such a weight calls with the
values of its own keys: `native_int8_s4_fields` (the batches of the groups
and the copy of the source) and `native_int8_s4_model_plan` (the M blocks of
a single row block, then the K passes of one group over K); INT4 calls them
at `int4_l1_pct` and `cm_int4_min_m`, Q4_0 at `q4_0_l1_pct` and
`cm_q4_0_min_m`, Q4_K at `q4_k_l1_pct` and `cm_q4_k_min_m`.
`native_int4_pass_quads` (there too, declared in `int8_tile_plan.hpp`) gives
the quads of a K pass of the one group.

### The per-channel tile's fields

Two fields of the per-channel tile, each a key with a rule at -1, none of
which changes a bit of the result (`native_int8_fields` sets them; a plan
of another route has none, and a gated call, whose tiles pair its halves,
takes no wide calls):

| Field | Key | What the tile does | -1 |
|---|---|---|---|
| `wide_rows` | `int8_wide_min_m` | the calls of a tile of 64 columns or more take 64 columns, two pack blocks of 32 under one broadcast of each source quad, on the kernels of four vectors, at most 6 rows a call (`int8_mr` bounds them) | on a machine of `int8_wide_dot` from 32 rows; a call of at most `l1_pass_max_mb` rows, one row block whose workers take whole column tiles, only where the wide tiles lengthen the busiest worker's share by at most an eighth (`wide_tiles_even`); never elsewhere |
| `src_u8` | `int8_u8_src` | the call rewrites an s8 source once as s8 + 128 (in place where it owns the bytes, else in its copy) and the tiles run the kernels of a u8 source, which do not flip every broadcast; never on the GEMV kernels | on a machine of `int8_wide_dot` from 64 rows, where the call's products (M * N * K) are at least 30 Mi per thread (the rewrite is one more pass over the source) |

The constants of the rules (`kInt8WideMinM`, `kInt8WideUnevenNum` over
`kInt8WideUnevenDen`, `kInt8U8SrcMinM`, `kInt8U8SrcMinWork`) are in
`int8_plan.cpp` with what was measured for each.
A machine without `int8_wide_dot` takes neither by the rules: its
plans are those of a build before them, and the keys give each to any
machine. A call of fewer than 32 rows takes none on any machine: its plan
is the one of a build before them.

### Where a source is quantized

A call that quantizes a bf16 / f32 source to s8, per token or per group
of its groups, on any INT8 route (DA8W8 on the per-channel and per-group
s8 routes, DA8W4 on the s4 routes, of a group or of one group over K, and
the GGML formats Q4_0, Q8_0 and Q4_K on theirs), or to u8 with a zero point
per token on the per-channel routes (asymmetric DA8W8) quantizes it before its
tile region, in the pass of the matmul's reorder quantization, which opens
regions of its own, or in the tile region (`native_int8_dq_t`, the plan
field `dq`, set by `native_int8_plan_defaults`):

| Mode | `int8_dq_fuse` | The region |
|---|---|---|
| `separate` | 0 | none: `prepare_int8_call` quantizes the source first |
| `worker` | 1 | each worker quantizes the whole source, its rows, scales, zero points and group shifts, into buffers of its own (of the calling thread up to `kInt8DqWorkerKeepBytes`, else the call's own) before its units, which read them (`native_int8_source`); worker 0 writes the caller's scale and zero-point buffers |
| `shared` | 2 | every thread of the region (those without units too) quantizes a share of the source's units, the values of one scale each (rows of a source scaled per token, groups of one scaled per group, so that a call of few rows and many groups spreads its groups over the threads), into the call's buffers, allocated before the region as the reorder quantization allocates them, then one barrier; the units read them as those of the pass, the group shifts by `ready_group_shifts` |

At -1 the rule takes the region for 2 to `int8_dq_fuse_max_m` rows (-1:
`kInt8DqFuseMaxM`, 256; 0: none), a share of the source each (shared). The
bound is in `int8_plan.cpp`: on 32 and 64 threads the shared mode ran as
fast as the pass or faster at every M up to 512, most at the fewest rows,
its gain shrinking with M; above the bound a prefill's calls keep the pass.
The per-worker mode (`int8_dq_fuse=1`) beat the shared one only for the
smallest sources, by a few percent with the weights streamed from memory,
and lost from a few rows on. The
plan's mode is a permission: the call (`native_int8_dq`, then
`prepare_int8_call`) quantizes first where the region cannot take its
source (`native_int8_fuses_dq`: scales no quantizer of the region makes,
per tensor, a source zero point of a quantization to s8, a quantization to
u8 off the per-channel routes, rows other than K apart or transposed, K
not whole words, the u8 view of a per-channel plan of a quantization to
s8, weight zero points other than Q4_K's offsets, kernels other than the
reorder's per-token and per-group kernels, a call inside a parallel
region, a tile of a batched call, the GEMV kernels) or where it finds no
memory for the region's buffers, which it takes before the region: the
region allocates nothing and cannot fail. The region's quantizers are the
rows of `kNativeSrcQuants` (`int8_src_quant.hpp`), each by the scales and
zero points of the call's source (`native_src_quant_of`): to s8,
`per_token`, a scale a row ({M, 1}), and `per_group`, a scale per group of
the call's groups ({M, G}, llama.cpp's layout of a GGML call's source among
them); to u8, `per_token_u8`, a scale and an s32 zero point a row. Each
runs the reorder's kernel of its scales on a range of its units (the
values of one scale: a row, or a group of one) on the calling thread, the
same code the pass runs on each thread's share, and each scale is rounded
to the caller's type and read back as the pass does, so every mode gives
the bits of the pass, in the output and in the scales and zero points
written back. The zero points are made in the region, after the call is
prepared: the per-channel tiles take their int64 zero-point term at a K
the int32 sums hold (`wide_zp`), exact for any zero point, where the pass
takes the int32 term for zero points that fit it, which is exact there
too, so the sums are the same. A quantizer of other scales is a row with
its kernels, and the region, the gate and the plan stay as they are. The
region is the call's one region (`native_run_cpu_team` with
an entry step, `native_entry_step_t`). The plan line names the mode each
call took (`int8_dq=`).

## Keys

`int8_keys.hpp` (`native_int8_params_t`, `heuristic_params_t::int8`):
`int8_mr`, `int8_cw`, `int8_l2_pct`, `int8_kc`, `direct_store`,
`bias_in_dequant`, `int8_copy_par_min`, `int8_blocks_min_m`,
`cm_int8_l1_pct`, the per-channel tile's `int8_wide_min_m` and
`int8_u8_src`, and where a source is quantized, `int8_dq_fuse` and
`int8_dq_fuse_max_m`; `direct_store` and
`bias_in_dequant` are older names, without the prefix. `int8_l2_pct`,
`int8_kc`, `bias_in_dequant`, `cm_int8_l1_pct` and the per-channel tile's
two keys apply to a per-channel call only: the planner drops them from the
config of a call of another scheme (`native_config_for_scheme`), every s4
call included. The INT4 tile reads the other keys too, for each family on
it, and Q8_0's calls read all of them: the two keys of the source's
quantization apply to both schemes, so the per-channel s8 calls and the s4
calls (per group) read them.

## Plan fields

`int8_plan_fields.hpp`: `native_int8_plan_t` (`native_plan_t::int8`:
`paired_wider`, the rows per call at both widths, the widths, the pass
budget, the pass quads, the direct store, the bias placement, the scheme,
the per-channel tile's `wide_rows` and `src_u8`, and where a source is
quantized, `dq` (`native_int8_dq_t`), which
lie in the bytes the alignment left free, so the size
and the offsets of the other fields stay), at fixed offsets of the plan,
which every plan carries. The tile's helpers (`native_int8_col_width`,
`native_int8_call_rows`, `native_int8_pass_cols`,
`kNativeInt8MaxCallCols`; and of a plain per-channel tile, which may take
wide calls, `native_int8_wide_col_width`, `native_int8_wide_call_rows` and
`kNativeInt8WideCols`: the per-group, INT4, paired and tail tiles keep the
first ones and their code) are in
`int8_tile_plan.hpp`.

## Execution

- `int8_call.hpp`, `int8_call.cpp`: the call's decision (`decide_int8_call`,
  `check_int8_call`: the scheme, the groups, the order of the finish) and
  its source (`prepare_int8_call`: the quantized or copied rows, and with
  `u8_view` the s8 source rewritten as u8, `src_flipped`; or the buffers of
  a source the tile region quantizes, which `quantize_int8_source` fills in
  the region, and `native_int8_fuses_dq`, whether the region can take it).
- `int8_src_quant.hpp`: the region's quantizers (`kNativeSrcQuants`, a row
  per `native_src_quant_t`, and `native_src_quant_of`, the one of a call's
  source scales and zero points), each with the reorder's kernels of its
  scales (`quantize_rows_per_token`, `quantize_groups`,
  `quantize_rows_per_token_u8` of `common/native_operator_bridge.hpp`), each
  over a range of units on the calling thread.
- `int8_exec.hpp`: `native_int8_dq` (the plan's mode where the region can
  quantize the source, else `separate`), `native_int8_prepare`, once per call
  (the call's operands, with the u8 view of a plan of `src_u8` unless the
  plan is one of the GEMV kernels, its group shifts and chunk claims, the
  bias in the
  dequantization, the direct store), the rules the core asks
  (`native_int8_bias_in_dequant`, `native_int8_tile_alpha_beta`); the M = 1
  tiles of INT8 and INT4 are the core's GEMV driver's (`gemv_units_call`).
- The epilogue (`common/native_epilogue.cpp`, core) keeps two INT8 rules
  of the same calls: the refusal of INT8 alpha and beta outside the INT8
  tile, the other side of `native_int8_tile_alpha_beta`, and the
  requantization of integer destinations (`ep.requant`). A change of where
  alpha and beta apply edits it too.
- `int8_tile.hpp`, `int8_tile.cpp`, `int8_tile_internal.hpp`: the INT8 tile;
  `int8_channel_tile.cpp` its per-channel tile, with the wide calls;
  `int8_group_tile.cpp` its
  per-group tile and the INT4 group tile (`compute_int4_group_tile`), which
  shares its finish, unit scales and column readers.
- The kernels (`kernel/int8/native_int8_ukernel.*`): calls of one, two and
  four vectors (`kNativeInt8WideNv`, at most 6 rows), each for a u8 and an
  s8 source (`select_native_int8_ukernel`).

## Machine conditions

A wide L3 domain (`c.machine.wide_domain`: the blocks rule's rows, the L1
pass's bound), the threads of a domain (`c.dt`), the L1 and L2 bytes of the
machine model, and the flag `int8_wide_dot` of `c.machine.flags`: INT8 dot
products issue well beyond the rate of the other paths, faster than a call
of 32 columns, which broadcasts or flips its source once per two of them,
keeps up with (the rules of the per-channel tile's two fields). The module
declares it (`int8_uarch.hpp`: its name, the CPUs whose identity gives it,
and the predicate `native_int8_wide_dot`, which the rules and group
matmul's u8 source read; no file outside this folder names the flag) and
the registry of the flags lists it
(`brgemm/families/native_uarch_flags.hpp`): detection sets it from the CPU's
identity, and `int8_wide_dot=0|1` of `ZENDNNL_MATMUL_NATIVE_UARCH` or of a
version 3 tuning file's model sets it for any machine; no rate of the cost
model moves with it. The tuner's module declares it too (`FLAGS` of
`int8.py`), and its cases set it (`CASE_MODEL`).

## Tests and fixture

`gtests/matmul_native/test_native_brgemm_int8.cpp`,
`test_native_brgemm_int8_group.cpp`, `test_native_brgemm_int8_scales.cpp`,
the quantization of the source in the tile region (each mode against the
separate pass, its rule and keys, the separate pass without memory for the
region's buffers) in `test_native_brgemm_int8_fused_dq.cpp`,
the call's decision in `gtests/test_quant_layout.cpp`, the cost terms and
the cost model's search in
`gtests/matmul_native/families/test_native_cost_model_int8.cpp`, the tile's
helpers and the rules of the per-channel tile's fields in
`families/test_native_tuning_plan_int8.cpp`, the docs of its
keys in `families/native_int8_key_docs.hpp`, its keys in
`NativeConfigSchema.FamilyKeys*` (`test_native_family_keys.cpp`). The shared
tests that move with a field of the per-channel tile: the fields a test
compares or prints (`families/native_int8_fields.hpp`, `plan_diff` of
`native_tuning_plan_test_utils.hpp`), the settings that keep the bits
(`kSameBitsSettings` of `test_native_tuning_exec.cpp`, the wide tiles of
`test_native_brgemm_any_n.cpp`), and in `test_native_config.cpp` the
key docs, the plan line (`kPlanLineFields`, `PlanLineFields`) and the schema
dump (`int8_wide`, `uarch.int8_wide_dot`, the `flags` of the model's items,
both from the registry of the flags).
The tuner's
module `tools/native_brgemm_tuning/plan/families/int8.py`, its tests
`tests/families/test_int8.py` and its fixture `fixtures/plan_check_int8.json`;
a change of this module may rewrite the fixtures of the families that build
on it (int4, q4_0, q8_0, q4_k) too.
