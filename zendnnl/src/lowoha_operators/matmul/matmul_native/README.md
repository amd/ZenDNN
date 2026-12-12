# `matmul_native/`

This folder implements the native BRGEMM (`ZENDNNL_MATMUL_ALGO=3`,
`matmul_algo_t::native_brgemm_blocked`): the weight formats (`formats/`),
their layouts and the pack (`common/`), the kernels, the kernel registry,
the planner and the looper (`brgemm/`). What it serves is described in
`docs/operator/low_overhead_operator/lowoha_matmul_operator.md` (Native
BRGEMM), its tuner in `tools/native_brgemm_tuning/README.md`.

The first sections below describe the core and the data-type modules on
it, with two recipes: an optimization of one data type, and a further data
type. The later ones say how the core takes a further compute engine, a new
blocked weight format and routes chosen by more than the weight's format.
None of these three is in the library yet: every family, route, kernel and
plan of today is of the vector engine, and every interface below defaults
to today's behaviour.

## The core and the data-type modules

The planning and the execution of each data type live in a module of its
own, `brgemm/families/<type>/`, on a core that owns the steps every data
type takes and calls the modules at fixed points. A module holds the
policy of its data type, its kernels (`brgemm/kernel/<type>/`) the
mechanism:

```
matmul_native/
  formats/                 a module per weight format (bf16, f16, f32, s8, s4): its descriptor
                           (<fmt>_format.hpp) and its decode (<fmt>_decode.hpp); the registry
                           (native_formats.hpp: kNativeFormats) and the decodes
                           (native_decodes.hpp); in ggml/, a module per GGML format (q4_0,
                           q8_0, q4_k) over the format it is stored as, and their registry
                           (native_ggml_formats.hpp); see formats/README.md
  common/                  the format, family and route tables (native_format.hpp, on the
                           descriptor's types of native_format_desc.hpp), blocks, pack,
                           weight cache and view, epilogue, the machine's detection
                           (native_hw) and cost terms (cost_model), native_numerics.hpp
  brgemm/
    planner/               core: problem and plan (native_planner), the pipeline of the
                           rules, grid (native_grid), K passes (native_passes), cost model
                           (native_cost_model), keys (native_config, native_config_fields.hpp,
                           native_tuning_keys.hpp), tuning file, plan-line fields
                           (native_plan_line), machine traits (native_machine.hpp), the
                           family table and the planning context (native_family_plan)
    families/<type>/       a module per data type: bf16, f32, f16 (the F16 and F16_PH
                           kernels), int8 (per channel and per group), int4, and in
                           ggml/ the GGML formats q4_0, q8_0 and q4_k
      <type>_plan.*        the family's planning hooks
      <type>_keys.*        its key table, its parts of the parameters and configs
      <type>_cost.cpp      its cost-model terms
      <type>_exec.*        its operand preparation, block traits and M = 1 kernel choice
      <type>_traits.hpp    its compile-time traits for the partition and the planner
      README.md            its steps, keys, terms, fields, tests and fixture
      int8/                also the INT8 call (int8_call.*) and the INT8 and INT4 tiles
                           (int8_tile.*, int8_channel_tile.cpp, int8_group_tile.cpp,
                           int8_tile_internal.hpp), hot-path code, with the tile's plan
                           helpers and fields (int8_tile_plan.hpp, int8_plan_fields.hpp),
                           and the tile's rules of an s4 weight (int8_s4_plan.*)
      f16/                 also F16_PH's planning (f16_ph_plan.cpp) and the widened F16
                           sources (f16_sources.hpp, f16_exec.cpp)
    kernel/<type>/         the kernels, kernel/gemv/ the M = 1 kernels, the registry, the
                           decodes the kernels take (native_decode.hpp)
    looper/                core: run_tiles, run_team, route_block, the GEMV driver, the
                           partition, the plan line, the types the modules share
```

The core owns the pipeline of the rules and the order of its steps, the
problem and the plan, the grid, K-pass and schedule helpers (each with its
parameters explicit), the cost-model framework, validation, the plan cache
and the layers (rules, table, override), the key framework and the generic
keys, the machine traits, the numerics header, the plan line's framework
and, in the looper, the team, the partition, the dispatch over routes and
the GEMV driver. A module owns its row of the family table and the
functions it names, its keys, its cost terms, its plan fields, the
preparation of a call's operands, its block traits and M = 1 kernels, its
plan-line fields, its module of the tuner, its fixture, its tests and its
README. A module calls the core's helpers with its own parameters; it never
edits a helper of the core to change its own result.

### Weight formats, compute families and format families

The code of a data type takes one of three roles:

- A **weight format** (`formats/<fmt>/`: bf16, f16, f32, s8, s4) is how a
  weight is stored and read: its storage (the geometry of the layout's words
  and the pack's encode), its decode, its contract (the calls over it the
  layout rule takes) and its cache rules, a constexpr descriptor, and the
  decode its kernels take (`formats/README.md`). A GGML format
  (`formats/ggml/q4_0`, `q8_0`, `q4_k`) is stored as one of them (s4, s8): its
  descriptor holds that format, the mark the unpack sets on its weights and
  its contract (its blocks, groups, scale type and affine term).
- A **compute family** (`brgemm/families/bf16`, `f16`, `f32`, `int8`) is the
  arithmetic of its kernels and its planning: its routes, tiles, rules, keys
  and cost terms.
- A **format family** (`brgemm/families/int4`, `ggml/q4_0`, `q8_0`, `q4_k`) is the
  planning of one format on a compute family: int4 plans the s4 format on
  the INT8 tile and builds on int8 (`BUILDS_ON` of its tuner module), whose
  tile and keys it reads; q4_0 and q4_k plan their GGML formats on the INT8
  tile and the INT4 kernels, and q8_0 on the INT8 kernels, each built on int8
  alone (the INT8 tile's rules of an s4 weight at keys of its own), so that
  no key of int4 moves a plan of theirs.

A planner module (`brgemm/families/<type>`) is not a kernel family
(`native_kernel_kind_t`, how a kernel multiplies): int4 plans s4 on the
INT8 tile with kernels of its own, and f16_ph is a kernel family of the f16
module.

A decode runs in the kernel's K loop: the kernel broadcasts the decode's
constants once, holds them in registers and decodes each word it loads. A
decoded panel that the looper keeps per worker, decoded once for the row
calls that read it, would be a further schedule of the planner, chosen by M
and priced by the cost model.

The work on the weight formats comes in phases:

1. The modules of the formats and their registry: a structure that changes
   no plan, plan line, schema dump, output bit or object; and the guard
   against the names of formats outside the modules
   (`test_source_rules.py`), whose baseline holds the names left in the
   planner's, the tuning file's, the blocks' and the pack's headers.
2. The GGML block formats (Q4_0, Q8_0, Q4_K) as modules with planner
   families of their own, so that each is tuned on its own; Q4_K's affine
   term becomes a property of the contract. Each is stored over the type of
   an existing format (s4 or s8), so a format id beyond the weight's type
   comes first: the unpack marks the library's copy of a call's parameters
   with the format it normalized (`pack_format::ggml_type`), the problem's
   `ggml` selects the format's family, keys and tuning-file dtype name, and
   the kernels, layouts and weight caches stay the storage format's; no plan
   of today's calls changes at the built-in keys.
3. The INT8 tile, call and M = 1 kernels without the code of one format
   (the descriptor's properties and templates on the format instead of
   tests of the weight's data type), with the object and timing gates.
4. The decoded-panel schedule, an optimization timed against the decode in
   the K loop.
5. Further formats and scale types: 4-bit float formats with their scale
   types, an exact-accumulation bound per format, a layout tag per format,
   compute path and version.

### The family table

`native_family_plan_t` (`planner/native_family_plan.hpp`) is what a family
adds to the core's steps: one row per kernel kind, in `native_kernel_kind_t`
order, then one per GGML format, in `native_ggml_t` order, each on its
family's engine (all checked at compile time). A planning step reads the
row of its problem, `native_family_plan(p, kind)` (the row of its GGML
format, if it has one, which plans every route of its storage format, each
of the row's kind, as the table's check requires; else the kind's); the
plan line reads the row of the kernels, `native_kernel_family_plan(kind)`:
a GGML format's row takes the plan line of the row of its kernels, so it
sets no plan-line member. Each module builds its rows with
a constexpr function in its header (`native_bf16_family_plan()` in
`bf16_plan.hpp`, `native_f32_family_plan()` in `f32_plan.hpp`,
`native_int8_family_plan()` in `int8_plan.hpp`,
`native_int4_family_plan()` in `int4_plan.hpp`, `native_f16_family_plan()`
and `native_f16_ph_family_plan()` in `f16_plan.hpp`,
`native_q4_0_family_plan()`, `native_q8_0_family_plan()` and
`native_q4_k_family_plan()` in the GGML formats' `<fmt>_plan.hpp`), from the
core's row of
rows calls (`native_rows_family_plan(kind, alias_rows, reasons)`, with the
reasons `validate_native_plan` gives for a plan of the family's calls;
f32's row is it) or the INT8 tile's (`native_int8_tile_family_plan(kind)`);
`native_family_plan.cpp` holds only the table of those rows and its checks.
The table is of the cold path (the planner, the cost model and the
plan-line fields): no TU of the looper or of the kernels includes the
header. A null member takes the core's step.

| Member | Step | Null | Rows |
|---|---|---|---|
| `tall_cols` | the width from which a call takes `tall_rows` rows | 0: `tile_rows` at every width | the float families: `kNativeMaxCallCols` |
| `alias_rows` | fewer rows per call for source rows a multiple of 4 KiB apart (`bf16_alias`) | false | bf16, f32, f16_ph |
| `rows_reasons` | why `validate_native_plan` turns away a plan of the family's rows calls: no kernel for a row count, the K pass, the K block | none: the family of every route of rows calls gives them (checked at compile time) | bf16, f32, f16, f16_ph |
| `tile_cols` | the widest tile of a plan without a pinned `nr` | the pack width, at most `kNativeMaxCallCols` (`native_pack_tile_cols`) | f16_ph; int8 (`native_int8_tile_cols`) |
| `k_passes` | the K passes of rows calls without a pinned `kc` | `native_rows_k_passes` at every M | bf16 |
| `schedule_terms` | the terms of the automatic schedule | `native_rows_schedule_terms` | bf16; int8, int4 and the GGML formats (`native_int8_schedule_terms`) |
| `schedule` | the family's rules after the blocks rule, and whether the narrow blocks follow | `native_narrow_blocks` | bf16 |
| `shape` | the traversal and the superblocks | none | bf16 |
| `fields` | the family's plan fields, after those every plan carries | none | int8, int4, the GGML formats |
| `refine` | a plan in place of the rules' | none | bf16 |
| `tile_plan` | the family's plan for the rules' plan, at every `cost_model` | `native_cost_model_plan`: `model_plan` with `cost_model`, else the rules' plan | none |
| `model_plan` | the cost model's choice among the rules' variants | `native_rows_model_plan` with the defaults of `native_rows_model_t` | bf16, int8, int4, the GGML formats |
| `validate` | the first rule of the family a plan breaks | none | int8, int4, the GGML formats |
| `gemv_kernels` | whether the build has the family's M = 1 kernels | it has | f16_ph |
| `tile_terms` | the cost model's terms of the family's tile | `native_rows_tile_terms` | int8, int4 and the GGML formats (`native_int8_tile_terms`) |
| `plan_line_pass` | the plan-line fields after `mb` (the K pass) | none | the float families |
| `plan_line_tile` | the plan-line fields after the traversal and the superblocks (the tile) | none | int8, int4 |

`native_rules_plan` (`planner/native_planner.cpp`) runs the steps in this
order: the widest tile, the narrowing and the row split, the makespan grid,
the alias rows, the K passes (then the F16_PH K block), the schedule (pins,
row groups, the blocks schedule; automatic: the idle rule,
`schedule_terms`, the traffic and L3 tests, the blocks rule with the
terms, then `schedule`), the traversal key then `shape`, the scratch, the
INT8 tile's fields every plan carries (`native_int8_plan_defaults`, which
the core calls for every plan), `fields`, `refine` and the narrow blocks.
The core's `tile_plan` then takes the family's `tile_plan`, or
`native_cost_model_plan` (`model_plan` with `cost_model`),
`validate_native_plan` takes a family of rows calls' reasons from its row
(`rows_reasons`) and calls `validate` at its place among the core's checks,
and the M = 1 fields read `gemv_kernels`. The hooks call core
helpers such as `native_rows_k_passes`, `native_rows_model_plan`,
`native_cost_model_plan`, `native_take_blocks`, `native_narrow_blocks` and
`native_rules_plan` itself (the BF16 tiles of narrow N plan every rule at
their width). A helper a family sets takes an options struct whose
defaults are the core's step: `native_rows_passes_t` of
`native_rows_k_passes` (`l1_max_m`, the rows up to which a call takes the
L1 pass; `l1_always`, the pass whatever the switch and the rows; `l1_pct`,
its share of L1 where `l1_pct` is at its rule) and `native_rows_model_t` of
`native_rows_model_plan` (`block_k_bound`, BF16's K bound of the M blocks
of long streams; `short_rows`, the variant of `cm_short_rows` rows per
call). A family that needs a further option adds a field whose default
keeps the core's result, in a core commit.

### The planning context

`native_plan_ctx_t`, built once per plan of the rules by `native_plan_ctx`,
holds what every step reads: the problem, the machine model (`uarch`), the
parameters (`hp`), the machine traits (`machine`), the route and its row of
the route table, the family's row (`fam`), whether the route is of the INT8
tile, the element bytes of the source and the weight, the team under
`threads_cap`, the core's rule switches (`on`: makespan, L1 pass, traffic,
alias, blocks; a module reads its own switches in its part of the
parameters), the makespan's byte units and the threads of an L3 domain. A
hook of the rules' steps (the members that take `native_plan_ctx_t`) that
needs a further input reads it from the context, which a core commit
extends. `validate`, `tile_terms`, `gemv_kernels` and the plan-line members
run outside the rules and take what their signatures list.

### Machine traits

The rules read the machine through the context only: `c.uarch`, the
machine model (`UarchParams`: caches, the L3 domain, the dot products of
each compute path, the memory terms), and `c.machine`
(`planner/native_machine.hpp`, `native_machine_t` from the model: a domain
wider than `kNativeWideDomainCores` cores, the physical cores the process
runs on, whose L2 caches `native_plan_l2_caches` counts for the plan's
workers, the first threads of the team, and the flags of the machine model,
`flags`, below), with
`native_team_fills_domains(threads, dt)`; a team of more threads than
those cores plans as a
`domain_threads` pin of `native_team_domain_threads`, which maps its
threads to domains while the memory terms keep the cores of a domain
(`shared_cores`; a `domain_threads` setting keeps its own domains, and the
memory terms the cores of a domain). A call plans on the topology of the
CPUs its team runs on (`native_team_uarch`): where the process's CPU set
(the OpenMP places,
else the affinity of the thread that detects the machine, which the
threads it starts inherit, and the sysfs topology of those CPUs on Linux)
holds the team, the set's cores, or those of the first places of a team
bound to the places in order, or of the one place of a team bound to the
place of its primary thread, where the places are regular (no two share a
CPU or a physical core and each holds the same number of cores; other
places, places of one CPU each with the two CPUs of a core in two places
among them, give the set's cores), and the set's L3 domain; else the
machine's,
as a process that reads no set plans. The set is read once per process,
with the rest of the machine, by the thread of the first native call: a
later change of the affinity or the places, or a call from a thread bound
to other CPUs, plans on the set read then (a read at every call would put
a system call, or a key of the plan cache, on every call). The hardware
fields a tuning file matches describe the machine, but `cores`, the cores of the
process's CPU set where it holds the default team (`native_hw_process_cores`);
the core's L1 pass
(`native_l1_pass_pct`) takes the form of its rule by name
(`native_l1_rule_t`: the rows calls' stream rule, the INT8 pass's fit).
A further machine condition becomes a member of `native_machine_t`
computed from the model, in a core commit; a term the model lacks becomes
an item of the model, which detection, `ZENDNNL_MATMUL_NATIVE_UARCH` or a
version 3 tuning file sets. Prefer a condition derived from a rate the
model already holds or the probe measures (the dot model of each compute
path), which a tuning file's model then sets for any machine. The CPU
identity (vendor, family, model, stepping) is read by the machine's
detection (`common/native_hw.cpp`, `common/cost_model.cpp`) and by the
matching of a tuning file's hardware block
(`planner/native_tuning_file.cpp`) only: never by a planning rule, nor by
`native_plan_uarch`, the planner's model of the machine. A fact only the
identity can give, which the rules of one type read, is a flag of the
machine model (`UarchParams::flags`, a bit per `native_uarch_flag_t`): the
module of that type declares it, its item's name and the CPUs whose
identity sets it (`native_uarch_flag_desc_t` of
`common/native_uarch_flag_desc.hpp`: up to `kNativeMaxFlagCpus` ranges of
models of a vendor and family, counted by `cpu_count`, which the registry
checks; `int8_wide_dot`, of the INT8 family, in
`brgemm/families/int8/int8_uarch.hpp`, with the predicate its readers call,
`native_int8_wide_dot`), and the registry
`brgemm/families/native_uarch_flags.hpp` lists it. Detection (`do_detect`,
`common/cost_model.cpp`, whose `detect_uarch()` group matmul reads too),
the items of `ZENDNNL_MATMUL_NATIVE_UARCH` and of a version 3 tuning
file's model (`<flag>=0|1`, which leave the source of the model's rates as
it is), their error texts and the schema dump's uarch block read the
registry, and the type's rules read the flag of `native_machine_t::flags`
through its module's predicate; no other file of the matmul operators
names a flag: group matmul's u8 source reads the INT8 flag through
`native_int8_wide_dot` (`flag_name_breaks` of the tuner's source rules
scans `lowoha_operators/matmul/` and admits a flag's names only in the
folder of the module that declares it and in the registry). A setting for
one machine type belongs in its tuning file.

A new flag is its enumerator (`native_uarch_flag_t` in
`common/native_types.hpp`, the one shared file it edits: the id enums
there are the shared touch point of a new flag, format or GGML format,
which the source rules leave to them as they list names without `::`), its
descriptor and predicate in its type's module, its row in
`kNativeUarchFlags`, and on the tuner's side the refreshed schema fixture
(the tuner reads the flags from its `uarch_keys.flags`), the flag's name in
`FLAGS` of its tuner module and the items its family's cases set
(`CASE_MODEL`), which `test_isolation.py` requires of every flag; the core
is untouched. The core commit
of a further model item of another kind touches: the `UarchParams` member
and its constructor, `do_detect`, `native_machine_t` and `native_machine()`;
`apply_uarch_item` (`ZENDNNL_MATMUL_NATIVE_UARCH`) and the version 3 tuning
file's model block; the schema dump's uarch block (`uarch_keys`) and
`fixtures/schema_dump.json`; the tuner's `schema.Uarch`, `Machine` and
`machine()` of `plan/core.py`, the case line of `plan_dump` and the draw of
`tests/plan_cases.py`; the machines of `test_native_family_keys.cpp`; and
`tools/op_perf_utility` where the item is measured.

### The numerics header

`common/native_numerics.hpp` keeps every product of the cost arithmetic
rounded on its own (never contracted into a multiply-add), so a plan does
not depend on the compiler and the tuner's mirror reproduces it bit for
bit. It is the last include of every planning and cost TU: the planner's
TUs but `native_config.cpp`, `native_tuning_file.cpp` and
`native_family_plan.cpp` (no planning arithmetic), each module's
`*_plan.cpp` and `*_cost.cpp`, and `common/cost_model.cpp`. No header and
no other TU includes it: its pragma applies to every function defined after
it in the TU, so included earlier it would also apply to the inline
functions of the headers after it, and through a header to the TUs of the
hot path.

### Keys

A key of `ZENDNNL_MATMUL_NATIVE_CONFIG` is a `native_key_entry_t`
(`planner/native_tuning_keys.hpp`): its descriptor (`native_config_key_t`:
name, type, range, step, powers of two only, the INT8 schemes and the
families it applies to)
and its index in the visible order (`format_native_config`, the schema
dump, the `cfg=` of the plan line). The generic keys are `kGenericKeys` in
`planner/native_config.cpp`; a module's are `kNative<Type>Keys` in
`families/<type>/<type>_keys.hpp`, with its part of the parameters
(`native_<type>_params_t`, the member `<type>` of `heuristic_params_t`) and
of the configs (`native_<type>_config_t`, the member `<type>` of
`native_config_t`), and the bindings of its keys to them,
`kNative<Type>KeyFields` in `<type>_keys.cpp` (declared in
`native_config_fields.hpp`). `kTables` in `native_config.cpp` takes the
generic table, then bf16's, f16's, int8's, int4's, q4_0's and q4_k's (f32
and q8_0 have no keys),
and merges them into the visible order at compile time, each index one key.

- The text stays flat (`key=value`) and today's keys keep their names and
  their indices, so the visible order, the plan lines and the schema dump
  keep their text. A new key takes the next free index, whatever its table,
  so a key's place never moves with a key of another table; two changes
  that take the same index fail to build (each index holds one key).
- A new key of a family is named with the family's prefix: `<type>_`, or
  `cm_<type>_` for an input of the cost model. Older names keep theirs:
  `sb_kib` (bf16), `direct_store` and `bias_in_dequant` (int8), and the
  generic keys of every float family's rules that carry `bf16_`:
  `bf16_l2_pct`, `bf16_copy_par_min`, `bf16_alias`, `bf16_alias_mr` and
  `bf16_blocks_min_m`. A generic key takes no family's prefix.
- A family's keys are read by its own rules only; the INT4 tile reads the
  INT8 tile's keys for each family on it (int4, q4_0 and q4_k build on
  int8), and q8_0's calls read the INT8 module's. The keys of the K passes and of
  the cost model's row groups (`min_pass_k`, `l1_pass`, `l1_pct`,
  `l1_pass_max_mb`, `cm_reuse_pct`, `cm_group_*`) are generic: the float
  rules read them as well.
- `native_config_key_t::families` gives every family for each key of
  today; no call filters its keys by it yet.
- An object a header declares `extern const` is defined `const`, never
  `constexpr` (MSVC gives a constexpr object internal linkage without
  `/Zc:externConstexpr`): a table read by several TUs is defined `const`, or
  kept in its TU behind a function, as the family table is.

### Plan fields and the plan line

`native_plan_t` holds the fields the looper and the partition read for
every family (the grid, the schedule, `kc`, `mr`, the traversal, the
superblocks, the scratch, the copy, the M = 1 fields, the engine). The INT8
tile's fields are its member `int8` (`native_int8_plan_t`,
`families/int8/int8_plan_fields.hpp`) at fixed offsets, and its size is
pinned (both checked in `native_planner.hpp`, so a new field fails to
build until its core commit); every plan carries them (a float plan's are
unread), and the plan dump prints them for the plans of the INT8 tile (s8
and s4 weights) only. The INT8 module sets them on every plan of the rules
(`native_int8_plan_defaults`), so a change of what it writes there rewrites
the INT8 and INT4 fixtures only. A further field of a family is a core
commit: the looper's copies of the plan read its size and offsets.

`log_plan_line` (looper) writes the core's fields of the
`[MATMUL.NATIVE_BRGEMM]` line in their order and asks the family for its
two groups of fields (`native_plan_line_pass_fields`,
`native_plan_line_tile_fields` in `planner/native_plan_line.cpp`), which
call `plan_line_pass` and `plan_line_tile`. It asks by the call's type
flags (the pass fields of a BF16, FP32 or F16 call, the tile fields of an
INT8 call), which keep `run_tiles`' code; a family whose calls carry
another flag edits that condition, a change of the looper's hot code. The
hooks format into a stack buffer of `kNativePlanLineFieldChars` with
`std::snprintf` and append it: a small out-of-line function that builds
`std::string` chains takes several times the code of the same text in one
call.

### Execution

The hot path keeps its templates and its inlining: a module gives the core
compile-time traits and functions of a call, never a table read or an
indirect call per block or tile.

- Once per call: `native_<type>_prepare` (the module's `<type>_exec`
  files) prepares the call's source rows, its kernels and its destination
  (`native_bf16_prepare`, `native_f32_prepare`,
  `native_f16_prepare` with the widening and the pool of widened sources,
  `native_f16_ph_prepare`, `native_int8_prepare`, which INT4 takes too);
  `run_tiles` calls the family's.
- Per block or tile, at compile time: `native_block_traits<R>` of each float
  route (`<type>_exec.hpp`: the operands, the columns, the kernel calls, the
  BF16 direct-store flag, whose store calls stay in `route_block` on the
  BF16 operands and kernel signature, the next block of an F16_PH call),
  which `route_block<R>` reads with `if constexpr`; and
  `native_family_exec_traits<K>` (declared without a definition in
  `looper/native_exec_traits.hpp`, specialized for every kind: by a family
  that sets a member in its light `families/<type>/<type>_traits.hpp`, for
  the others from `native_family_exec_defaults` in
  `looper/native_family_traits.hpp`, which gathers them all, so a TU that
  misses a kind's traits fails to build): `row_groups_any_shape`, the
  partition's row groups of any team and column count (every family's by
  default), which the planner
  reads too (the makespan pin, the domain's groups, validation): both
  call `native_row_groups_any_shape`, which folds over the kinds into a
  compare of the kind with the families that set it.
- M = 1: the core's GEMV driver (`gemv_units_call`) runs the kernel a float
  family's module chooses for the call's blocks (`native_<type>_gemv_kernel`,
  inline), and the M = 1 tiles of INT8 and INT4 itself.
- The INT8 rules the core asks: `native_int8_bias_in_dequant`,
  `native_int8_tile_alpha_beta`; the INT8 call and the INT8 and INT4 tiles
  live in `families/int8`. The epilogue (`common/native_epilogue.cpp`)
  keeps two INT8 rules of the same calls: its refusal of INT8 alpha and
  beta outside the INT8 tile (the other side of
  `native_int8_tile_alpha_beta`) and the requantization of integer
  destinations (`ep.requant`); a change of where alpha and beta apply
  edits both.
- The looper keeps what the modules share (`looper/native_exec.hpp`: the
  call, the row and block operands, `native_block_route_traits`, the source
  rows and the destination) and the three switches over the
  families: `run_team` (the routes), `run_tiles` (the preparations) and
  `gemv_units_call` (the M = 1 kernels). It also holds, per family: the
  call's type flags (`native_execute_call_t`, `make_call`), the dtype, ISA
  and destination rules (`check_call_operands`, `check_call`), the families
  whose GEMV kernels pair whole blocks (`float_gemv` in `run_tiles`), the
  type flags under which `log_plan_line` asks the plan-line hooks, and the
  operands of `gemv_call_t`.
- A family's `<type>_exec.hpp` holds inline per-call code: only
  `looper/native_family_exec.hpp` includes it (and the family's own exec
  TU), and only the looper's TU includes that header, so the code is
  compiled once; the partition and the planner read the light traits
  headers.

### The tuner and the guard tests

`tools/native_brgemm_tuning` mirrors the layout: `plan/core.py` the core's
pipeline (its `FAMILY` table is `kNativeFamilyPlans`, merged from the
modules' rows), `plan/families/<type>.py` a module (the hooks under the C++
names without `native_` and the family, its keys, their search values and
the values its cases draw), `cost/` the cost model, one plan fixture per
family (`fixtures/plan_check_<type>.json`) and the tests of each module
(`tests/families/test_<type>.py`); see its README.

| Rule | Test | Run by |
|---|---|---|
| A family's keys at their extreme legal values change no plan of another family, and change plans of their own | `NativeConfigSchema.FamilyKeys*` (`gtests/matmul_native/test_native_family_keys.cpp`, the library); `tests/test_isolation.py` (the mirror) | the PR CI's tuner step (its gtest filter `NativeConfigSchema.*`) and the native-suite run (`--gtest_filter='Native*:*/Native*'`); the tuner's tests |
| A family's fixture changes only with a file of the family, of a family it builds on, or of the core | `plan_cases.py isolation` (on a change); `tests/test_isolation.py` (its rule) | the PR CI's tuner step (against the base it tests the change on); the tuner's tests |
| A family's keys carry its prefix; the numerics header is the last include of the planning and cost TUs and of no other file; only planning code reaches the family table; only the looper's TU compiles the families' per-call code (`<type>_exec.hpp`); no code reads the CPU identity outside detection and tuning-file matching; no object declared `extern const` is defined `constexpr`; every file outside the format modules (`formats/`) and `common/native_format*.hpp` names formats exactly as often as its entry in the baseline and no GGML format, and no file but the GGML formats' registry reads the mark of a GGML weight (`pack_format::ggml_type`); the tuner's family tables are the library's, and the family key tests take every table | `tests/test_source_rules.py` (each check on the sources and on a planted violation) | the tuner's tests |

## Recipe: an optimization of one data type

1. **The hook.** Find the step in the family table: a K-pass policy is
   `k_passes`, the widest tile `tile_cols`, the automatic schedule
   `schedule_terms` and `schedule`, the traversal and superblocks `shape`,
   the family's plan fields and copy threshold `fields`, a plan in place of
   the rules' `refine`, a step after the rules at every `cost_model`
   `tile_plan`, a variant or a filter of the cost model's search
   `model_plan`, its terms `tile_terms`, a check `validate`, plan-line
   fields `plan_line_pass` or `plan_line_tile`. Where the family's member is
   null, the family takes the core's step: set it, in the module's row
   builder (`native_<type>_family_plan()` in `<type>_plan.hpp`), to a
   function of the module that calls the core's helper with the family's
   options (`native_rows_passes_t`, `native_rows_model_t`), so the helper
   keeps its result for every other family. The variants
   `native_rows_model_plan` weighs are built inside it: a filter of them is
   an option of `native_rows_model_t`. On the execution side:
   the family's `native_<type>_prepare` (per call), its block traits (per
   block, at compile time), its `native_<type>_gemv_kernel` (M = 1 of a
   float family) and its kernels.
2. **The files.** `families/<type>/`: the rules in `<type>_plan.cpp` (a
   further planning TU of the module is named `*_plan.cpp` or `*_cost.cpp`
   and ends its includes with `native_numerics.hpp`), a key in
   `<type>_keys.hpp` (an entry at the next free index with the family's
   prefix, its member and default in the module's parts), its binding in
   `<type>_keys.cpp` and its doc in `kNative<Type>KeyDocs`
   (`gtests/matmul_native/families/native_<type>_key_docs.hpp`: the
   families, bits, pin and built-in value the schema dump gives), cost terms in
   `<type>_cost.cpp`, execution in
   `<type>_exec.hpp` and `.cpp`, the kernels in `kernel/<type>/`, new files
   in `families/CMakeLists.txt`, and the module's README. A key of the
   family is also named in the shared test file
   `gtests/matmul_native/test_native_config.cpp`: in
   `KeyDocsMatchTheKeyTable` where its default follows the machine, in
   `RejectsBadTokensAndRanges` with its illegal values, and in `SchemaDump`
   (the rule switches, the defaults, the INT8 schemes); a rule switch also
   goes into `kNativeRulesOff` (`native_brgemm_test_utils.hpp`).
3. **The tuner.** `plan/families/<type>.py` follows the library in its hook
   of the same name; a key goes into its `KEYS`, `SEARCH_VALUES` and
   `CASE_KEYS` (an entry without a place in the draw takes values from the
   family's own stream, so the cases of the other families stay as they
   are), a rule switch also into `SWITCHES` (and `kNativeRulesOff` of
   `gtests/matmul_native/native_brgemm_test_utils.hpp`), a key the
   rules-off configs pin into `RULE_OFF`, a key with an auto value into
   `AUTO`; a plan-line field into the line fields (see the tuner's README,
   Keeping the tuner in sync with the planner).
4. **The fixture and the tests.** Refresh the fixtures from the new build
   (`refresh_fixtures.sh`): only `fixtures/plan_check_<type>.json` changes,
   and those of the families that build on it (int4, q4_0, q8_0 and q4_k on
   int8), which
   `plan_cases.py isolation` shows. A new key changes the schema dump too,
   so the refresh also rewrites `fixtures/schema_dump.json`, whose change
   `plan_cases.py isolation` counts for the family whose keys it adds or
   changes alone (any other change of it for the core). Refresh on a
   machine with every kernel kind: `refresh_fixtures.sh` refuses a
   `SchemaDump` that lacks one of the schema fixture's. Extend the
   family's gtests (its rule and cost tests in
   `gtests/matmul_native/families/`, named after the shared file with the
   type appended; a new test file goes into
   `gtests/matmul_native/CMakeLists.txt`) and `tests/families/test_<type>.py`.
   Shared tests that plan the family's problems with the built-in
   parameters, or that hold a row per rule (`EachRuleChangesOnlyItsFields`,
   `kSameBitsSettings`), move with a rule of the family too; its README
   lists them.
5. **The gates.** The plans of every other family stay: the A/B corpus
   (`ab.py run`) changes only the family's plan lines and outputs, and
   `plan_cases.py compare` finds the mirror giving the library's plans (a
   change of the F16_PH kernels or rules runs both on a machine with the
   F16_PH kernels: elsewhere the corpus and `plan_dump` take the F16 kernels
   and do not see it); the
   native suites (`Native*:*/Native*`) and the tuner's tests pass on GCC
   and Clang builds; `ab.py size` keeps the budget; `ab.py objects` lists
   every object that changes, and an object of the hot path takes
   instruction counts per call and timing against a control of the base:
   `looper/native_brgemm_looper` and `looper/native_partition`, the INT8
   call and tiles (`families/int8/int8_call`, `int8_tile`,
   `int8_channel_tile`, `int8_group_tile`), `families/f16/f16_exec`, the
   kernels, the epilogue, `native_matmul`, the per-call functions of
   `planner/native_planner` (`make_native_problem`, `native_planner`,
   `native_planner_t::plan`, `native_plan_scratch_floats`) and the per-tile
   functions `native_int8_pass_quads` and `native_int4_pass_quads` (in the
   INT8 module's plan objects `int8_plan` and `int8_s4_plan`, the rest of
   which is cold); the entries of
   `tunings/` that the change moves are measured again (`test_tunings.py`
   names them).
6. **When a core commit comes first.** A member the table does not have
   (members come with their first user), an input of the planning context, a
   machine trait, a plan field or a position of the plan line, a trait the
   core's templates read, a different result of a core helper (it changes
   every family's plans) and the visible order of the keys are changes of
   the core, and land first. A new hook, option or trait changes no plan,
   plan line, schema dump, output bit or hot object. A machine-model item,
   a key of the core or a plan field the dump prints for every plan changes
   the schema dump or every fixture's lines without changing a plan
   (`plan_cases.py compare` and the fields of every line before it show
   that); a machine trait also adds its machines to `kMachines` of
   `test_native_family_keys.cpp` (both values of every condition). A different
   result of a core helper changes the plans of every family and is
   reviewed as such. The family's commit then touches its module, its
   kernels, its module of the tuner, its fixture, its tests and its README
   only.

## Recipe: a further data type

1. **The tables**: the weight's format, a module of `formats/` and its row
   of the registry's `kNativeFormats` (`formats/README.md`, Recipe: a new
   weight format: its block in `kNativeFormatBlocks`, its encode and decode
   policies; see Blocked formats), and in `common/native_format.hpp` the
   family (`native_kernel_kind_t`, `kNativeFamilies`,
   `kNativeFamilyEngines`) and its routes (`native_route_t`,
   `kNativeRoutes`, `kNativeRouteRows`, `kNativeRouteBase`).
2. **The planner.** The family's row builder `native_<type>_family_plan()`
   in its `<type>_plan.hpp`, from `native_rows_family_plan` for a family of
   rows calls (with the reasons of its validation, `native_rows_reasons_t`)
   or `native_int8_tile_family_plan` for one of the INT8 tile,
   with its members, and its place in `kNativeFamilyPlans`
   (`native_family_plan.cpp`, rows in `native_kernel_kind_t` order).
3. **The module.** `families/<type>/`: `<type>_plan.hpp` and `.cpp`, its
   keys (`kNative<Type>Keys`, the parts as members of `heuristic_params_t`
   and `native_config_t`, the bindings declared in `native_config_fields.hpp`,
   the table in `kTables` after the others, the keys' docs in
   `gtests/matmul_native/families/native_<type>_key_docs.hpp`, which
   `test_native_config.cpp` takes into `kKeyDocTables`),
   `<type>_cost.cpp` where the
   cost model prices it, `<type>_exec.hpp` and `.cpp` (its preparation, its
   block traits, its M = 1 kernel), `<type>_traits.hpp` where it sets a
   `native_family_exec_traits` member (included by
   `looper/native_family_traits.hpp`; a family that sets none takes
   `native_family_exec_defaults` there), its README; the files in
   `families/CMakeLists.txt`.
4. **The kernels.** `kernel/<type>/` with its CMake list, its registration
   in `native_kernel_registry`, its M = 1 kernels in `kernel/gemv/`.
5. **The looper.** A case in `run_team`, `run_tiles` and `gemv_units_call`;
   the call's type flag (`native_execute_call_t`, `make_call`) and its rules
   in `check_call_operands` and `check_call`; its operands in
   `gemv_call_t`; its kind in `float_gemv` where its GEMV kernels pair whole
   blocks; and its flag in the condition under which `log_plan_line` asks
   the plan-line hooks (`c.bf16 || c.f32 || c.f16` for the pass fields,
   `c.int8` for the tile fields). The epilogue's rules of its calls, where it
   has any (`common/native_epilogue.cpp`: INT8's alpha and beta outside the
   tile, the requantization of integer destinations).
6. **The tuner.** `plan/families/<type>.py` (its rows, keys, search values
   and case keys) in `plan/families/__init__.py`, the kernel kind in
   `schema.py`, the weight type in `problems.py`, the cases and the family's
   files in `tests/plan_cases.py` (its format's module among them;
   `plan_dump` takes a format by its name),
   its fixture `fixtures/plan_check_<type>.json` (written by
   `refresh_fixtures.sh`, with the schema fixture) and
   `tests/families/test_<type>.py`. The weight type's share of the draw
   (`DTYPE_SHARES`) changes the weight type of cases of the other
   families, and its kernel kind enters the kinds every fixture records:
   that is a core commit, before the module, which rewrites every family's
   fixture once while the other families' plans stay (`plan_cases.py
   compare`, and the old fields of every line).
7. **The tests.** The kernels against a reference and the routes in
   `test_native_brgemm_<type>.cpp`, its rule and cost tests in
   `gtests/matmul_native/families/`; its key table and weights in
   `test_native_family_keys.cpp` (`kKeyTables`, `kWeights`);
   `test_source_rules.py` checks the module's keys and planning TUs by their
   names and folder; new test files go into
   `gtests/matmul_native/CMakeLists.txt`.
8. **The compute path.** Kernels of a compute path of their own
   (`kNativeFamilies[].path`) take a `native_dot_path_t` with its name in
   `kNativeDotPathNames` and `ZENDNNL_MATMUL_NATIVE_UARCH`, and its default
   in `UarchParams`' constructor (`common/cost_model.hpp` spells out one
   `dot` entry per path: a missing one prices the path at zero dot products
   a cycle, which `NativeCostModel.EveryDotPathHasItsDefault` catches): a
   change of the machine model, a core commit. Where the cost model prices
   the type, its route row sets `priced`.
9. **The op performance utility and the calibration**, in the same PR
   (`zendnn-skills/review/matmul.md`): in `tools/op_perf_utility`, a probe
   path (`probe/probe.cpp`), `PATHS` (`common/ceilings.py`),
   `compute_path()` (`matmul/bounds.py`), `DTYPE_PATHS` and the weight types
   of `override()` (`matmul/calibrate.py`), the element bytes
   (`matmul/work.py`: `TYPE_BYTES`, `INT_WEIGHTS`; `matmul/benchdnn_ingest.py`);
   in the tuner, `calibration.PRICED` where the cost model prices the type
   and a backend that times it (`backends/benchdnn.py` times bf16 and
   per-channel s8). These lists send an unknown weight type to the FP32
   path without failing.
10. **What lists the served calls.** The Native BRGEMM section of
   `docs/operator/low_overhead_operator/lowoha_matmul_operator.md`, the
   native pairing of `zendnn-skills/review/matmul.md` and the refusal tests
   (`test_native_brgemm_refusal.cpp`, with the calls of the type the native
   BRGEMM still refuses).
11. **The gates.** Those of an optimization, with the objects of the other
   families' paths unchanged and, after the core commit of the draw, every
   other family's fixture; the switches of the looper are of the hot path
   (instruction counts and timing).

## Engines

The kernels of a family run on an engine (`common/native_engine.hpp`):
`vec`, today's kernels, whose sums live in vector registers, or `accel`, a
matrix unit whose accumulators live outside them. A family's engine, where
it holds its sums, how it reads A (rows, or panels) and the operations it
needs of the engine are a row of `kNativeFamilyEngines`; the rows a route's
calls leave for its finish (`native_rows_t`: f32 sums, or the exact int32
sums of the per-channel INT8 route) a row of `kNativeRouteRows`; and the
vec route each route computes a row of `kNativeRouteBase`. These tables lie
beside the family and route tables, so the tables every call reads keep
their stride, and `native_engine_tables_agree` checks them at compile time.

A further engine plugs in by these steps:

- Detection fills `native_hw().accel` (`native_accel_caps_t`: the version,
  the operations, the accumulators of a thread, their rows and row bytes,
  the K values one step of each operation sums, and the permission of the
  OS) and nothing else; the engine's own probe sets its cost terms
  (`native_accel_terms_t`) as items of the machine model. With zero terms
  the engine is not priced, and the built-in planner takes none of its
  plans.
- A family row of the engine (sums in tiles, A in panels, its operations)
  and, after the vec routes, a route row for each vec route it computes,
  with that route as its base: its format, schemes, class and rows are the
  base's, and it is the base's only route of the engine. Its calls then
  take the finish and the INT8 choices of their base route
  (`native_on_family` and `native_of_class` read the base), and a problem's
  route stays a vec route: `native_problem_t::route()` and
  `native_int8_route` take routes of the vector engine only, and a plan of
  the engine runs `native_engine_route(problem route, accel)`.
- With the first such family `kNativeHasAccelFamilies` turns true, and the
  code only accel plans reach compiles in (`if constexpr`): the route
  lookups keep to vec routes; `validate_native_plan` bounds the rows per
  call by the vector kernels for vec plans only and checks an accel plan
  by `native_accel_plan_misfit` (kernels of its route on its grid, found
  by `native_accel_grid`, as the routes of a family register their grids
  apart; mr of `tile_mt` accumulators of the engine's rows and nr of
  `tile_nt` accumulators of its row bytes over 32-bit sums; a route of its
  family that computes the problem's route; the tiles, not the GEMV
  kernels); and a gated call keeps an accel plan at the width of its grid,
  pairing its halves only at that width and otherwise staging its rows.
  Until then none of it is in any object. The commit that adds the family
  measures what then changes (the object gate, instructions per call and
  timing).
- The registry adds the family on an engine with its operations and
  registers each grid of `tile_mt` x `tile_nt` accumulators that fits the
  thread's accumulators (`native_kernel_caps_t` carries the grid).
- The planner chooses the engine (only with priced terms), sets the plan's
  `engine` with its grid and its rows and columns from the caps, and its
  `route` and `kind` from `native_engine_route`; keys of the engine name
  their families (`native_config_key_t::families`).
- The looper prepares the panels `native_panel` describes
  (`native_a_prep`, `native_panel_bytes`), runs the units of its route
  through `native_run_cpu_team_session` with the engine's session
  (`native_engine_session_t`), whose team releases the session on every
  thread itself (a gated call's after step only pairs its staged halves),
  and appends `native_plan_engine_fields` to the plan line.
- The kernels leave the rows of their route where today's kernels leave
  them, with the same values: f32 sums for `apply_epilogue_tile`; for the
  per-channel INT8 route the int32 sums over K of u(a) * w, u(a) = a + 128
  for an s8 source and a for a u8 one, for `finish_int8_channel_tile`. The
  group routes leave f32 rows of one of two kinds, as the call decides
  (`native_int8_call_t`). A per-group call (weight scales per group)
  leaves the sum over the groups of each group's exact sum times its
  source and weight scales, in the order and with the roundings
  `native_int8_call_t::scheme` states, and the epilogue finishes those
  rows, alpha, beta and the bias included. A call whose weight scales
  apply after the groups (`native_int8_call_t::scales_after_groups`: an s4
  weight of one group with alpha other than 1 or beta other than 0, or
  per-tensor, per-channel or no weight scales over source scales by group)
  leaves the sum of its groups taken with unit weight scales and, over an
  s4 weight, unit source scales; `finish_int8_tile_after_groups` applies
  alpha, the scales and beta to them, and the epilogue then runs at alpha 1
  and beta 0 (`prepare_call_epilogue`). Today's finish and epilogue then
  give the call its result bits.

The route sets the tiles test are as wide as the route table
(`native_route_mask_t`: 32 bits up to 32 routes, 64 from the 33rd), so the
routes of a further engine next to new formats fit.

## Blocked formats

A weight format is its module's descriptor, a row of `kNativeFormats` (its
geometry, encode and decode policies and contract; `formats/`), and a row
of `kNativeFormatBlocks` (`common/native_block.hpp`: the columns of a block
and its side tables, the column sums, scales or zero points, their entry
type, where they lie, their order and the K an entry covers), which
`native_blocks_agree` checks against each other. A new format adds the two
rows and its name in the tuning file's dtype key (`kNativeDtypeFormats`),
its encode policy with a writer in the pack and an inverse in the unpack
(`common/native_encode.hpp`, `unpack_layout`) and its decode policy for the
kernels (its module's `<fmt>_decode.hpp`): the pack writes its blocks with
their tail sides, and the pack, the weight cache and the weight view size
them from the description.
The INT8 tiles read the weight scales the call gives; tiles that take them
from a block's tail come with the first format that holds them there.

Two limits are decided with the first format of block scales. The weight
cache packs every weight through the pack without side tables
(`native_pack_weight` without `native_pack_sides_t`), which refuses a
format holding a block-tail side other than its column sums: such a format
needs its side tables in the cache's request, its key and its staleness
digests. And a weight data type has one format (`native_format_of`; the
registry checks it): a second format over an existing type needs a format
id carried from the weight reference to the problem, or a data type of its
own.

## Routes chosen by call properties

A route is chosen today by the weight's format and the INT8 scheme
(`native_problem_t::route()`, `native_int8_route`), and the source a call
may give is a property of the format (`native_contract_t`: one source width
of the kernels and the refused sources). Routes over an existing element
type that differ by the type of the weight scales or by the source operand
the kernels read (an s8 weight with scales of 8-bit exponents next to f32
ones; a 4-bit weight over a 4-bit source next to an s8 one; an 8-bit float
weight over an 8-bit float source next to a 16-bit one) take three pieces,
which come with the first such route:

- The problem: `native_problem_t` gains two fields of one byte each, set
  once by `make_native_problem`, each zero unless the call differs from
  what its format implies. The first is the type of the weight scales
  where it selects a route: `native_scale_t::none` (zero) for each type
  of the format's contract (`native_contract_t::scale_types`, the f32,
  bf16 and f16 scales today's routes take, whose type the call keeps
  reading from its scales as today), the type itself only for a type of
  a route of its own. The second is the source operand the kernels read
  where it is not the format's (the source's element after the call's
  quantization), an enum of its own whose zero is the source the
  format's contract gives its kernels. Every call of today leaves both
  zero. `==` and `hash_native_problem` read them only when one is set, as
  they read the group size of an s4 weight, so today's problems compare
  and hash as before and equal problems still get equal plans (the
  problem holds every property a route depends on).
- A source contract per route: a table beside `kNativeRoutes` with the
  source types a route accepts, the bits its kernels read of a source
  element, the type the call quantizes a source to and each refusal with
  its reason. Each route of today has its format's contract, which a
  compile-time check ties to `native_contract_t`, and the layout rule and
  the call checks read the contract of the route the call takes.
- The lookup: `native_route_of(format, scheme, scale type, source operand)`
  gives the vec route of those properties (with both properties zero, the
  route `native_int8_route` gives), and `native_engine_route` gives that
  route on the plan's engine.

The problem then grows past the bytes its alignment leaves free, and
`make_native_problem`, the comparison and the hash run on every call: the
planner and looper objects change, so that commit measures instructions
per call and timing against a base-against-base control.
