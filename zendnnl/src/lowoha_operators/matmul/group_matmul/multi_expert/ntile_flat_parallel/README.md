# `multi_expert/ntile_flat_parallel/`

N-tile flat parallel, the MoE executor `ZENDNNL_GRP_MATMUL_ALGO=4` selects:
one parallel region per MoE layer call (W13 with its gated activation, W2 and
the top-k weighted reduce) over expert-major rows, for routed and grouped
calls alike. `ntile_flat_parallel.hpp` describes what a call runs and what
the executor keeps between calls. Its packs store a weight in blocks of 32
output columns (`nr32::kNr`), which the `nr32` names refer to.

## Layout

- `ntile_flat_parallel.hpp` declares the entry points (`execute`,
  `execute_grouped`, `flush`) and the test hooks. `ntile_flat_parallel.cpp`
  defines `flush` and the hooks; `api/routed.cpp` and `api/grouped.cpp`
  define `execute` and `execute_grouped`. `ntile_flat_parallel_config.hpp`
  and `.cpp` hold the settings and their layers: the built-in values, the
  tuning file (`ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_TUNING_FILE`) and
  `ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG`, matched on a call's
  problem; and the schema the tuner reads (`schema_json`).
- `planner/` decides how a call is cut, ordered and shared (see Planner
  below); the engine decides only which thread takes which unit as it runs:
  `gmm_problem.hpp` (what a plan reads), `gmm_plan.hpp` (the call plan and
  its unit queue), `gmm_planner` (the core rules: `plan_call`, `plan_queue`,
  the unit order, the plan line), `gmm_family.hpp` and `families/` (one
  planner family per format, the rules where a format differs from the
  core), `gmm_types.hpp` (the small enums the settings share).
- `api/` holds the two APIs. `routed` keeps each routed layer's packs and
  plans and routes a call's tokens to expert-major rows. `grouped` checks a
  grouped call, keeps its call sites and runs it. `api_common` holds what
  both decide alike: the u8 sources, the plan budgets, the epilogues, the
  bias types and the decline and refusal logs.
- `engine/` is the looper: the parallel region both APIs run. `engine.hpp`
  describes a call to the planner, takes its plan and runs its units; it
  names no format, and what it decides as a call runs (which thread takes
  which unit, which threads join a unit the plan lets them share) stays
  within the plan. `schedule` runs a planned queue: the
  state its threads share, how they take units, share a unit's column chunks
  and wait for another unit's rows. `scratch` is the per-thread scratch,
  which also holds a call's planned blocks, runs and units. `source` says
  what each projection's kernels read (`source_spec`), holds the rows a call
  makes for them (`source_rows`) and makes, copies and views those rows; the
  fronts and the engine handle source rows only through it.
- `pack/` holds the packs. Their blocks are the native BRGEMM layout of the
  matmul: `nr32_pack` writes them for a raw weight with the native packer
  (`matmul_native/common/native_pack.hpp`), or takes the caller's native
  prepacks in place (`weight_desc::prepacked`), keeps the weight sums and f32
  scales a scaled format's kernels read beside them, reads them back, and
  refuses a weight whose integer
  sums could wrap: its K, or its scale group's size where the kernels restart
  their sums at each group (`format_desc::max_exact_k`: 131071 for s8, 2097151
  for s4).
  `store` keeps one pack per expert weight until a flush, and attaches a
  weight's scales again (keeping its bare pack) when its scale pointer
  changes, where the fast executor keeps the first scales. At weight cache
  mode 2, while N-tile flat parallel is requested for both phases under the
  process-wide blocked native BRGEMM (`native_images_guarded`), it has the
  native weight cache write a BF16, FP16 or S4 weight's image into the
  weight's buffer (`get_native_layout` at mode 2) and takes the image in
  place as a prepack; S8 weights, which that cache never rewrites, the
  weights whose image does not fit and extras whose own mode is below 2 are
  packed out of place. A call checks every buffer of both projections it
  would write first (`check_buffers`), packs the weights that stay raw (each
  under its own hold, one per thread) before it writes an image, and writes
  no image from a call a flush overtook.  A GGML pack
  (`weight_desc::ggml`, Q8_0 or Q4_0) is keyed by the caller's pointer and
  packed from its unpack (`unpack_ggml_weights_and_cache`): the raw weight
  in the library's buffer, which mode 2 rewrites in place whatever its type,
  and the bf16 scales, one per 32 along K, which the GGML pointer names.  A
  call whose packs the store or a call site holds reads neither. `scales` reads
  the weight scale forms (a per-column or grouped tensor ends in N), and
  `call_sites` keeps the grouped call sites. The store's and the call sites'
  state is private to their files, which export operations on it.
- `tile/nr32_tile` plans a weight's tiles (which kernels run which rows and
  columns) and runs a tile's steps over its source rows (`tile_source`).
- `kernel/nr32_ukernel` is a kernel call (`ukernel_args`) and its selection
  through the format rows. `kernel/nr32_epilogue.hpp` is the epilogue every
  format's kernels share: bias loads, the gated activations and the step
  stores, of the row's `dst` or of F32 (`store_row`, `out_elem`).
- `formats/` holds one directory per weight format: `<format>.hpp` its row
  and `<format>_kernels.cpp` its kernels, which read the native layout.
  `format.hpp` says what a row holds, and `formats.hpp` lists the rows, finds
  a call's row and checks each row at compile time.

## Formats

A format is one row, a `format_desc`. A call finds its row by its key: the
weight type, the type of the source rows its kernels read, and its scales'
encoding (`format_for`). Formats may therefore share a weight type and
differ in their sources or scales: W4A8 and W4A16 are both s4 weights, and
MXFP4 and NVFP4 are both `f4_e2m1` weights with differently encoded scales.
Past that lookup everything reads the row: the packs (`weight_desc::fmt`,
the store's keys), the plans and tiles, the config's `dtype=` filter (a
row's `name`), and both APIs' checks. A row's index (`format_index`) is
found from its key, so keys and tables that hold it agree across modules.

A row says, as `format.hpp` groups its fields:

- how its packs store it: element bits, the words of a block row
  (`word_bytes`, `k_per_word`, `enc`), its scales' encoding (`scales`: none
  or real numbers today, with e8m0 and e4m3 as the MX and NV formats' next
  values), whether it always groups its scales, and whether its packs keep
  weight sums (`sums`);
- what a call over it passes and stores: `src`, `dst`, and whether a call
  may give s8 rows (`s8_rows`);
- its kernels' shape: the instructions they need (`isa`, a set), their row
  limits, and whether they take u8 sources;
- its functions: `narrow`, `wide` and `built` (its packs are the native
  BRGEMM layout's, which the native packer writes).

`format_holds` checks that a row holds together, and `formats_hold` that the
rows' keys and names differ. Both run at compile time.

## Planner

A call runs in three steps. The engine describes it as a problem
(`gmm_problem_t`): the layer's format, API, epilogue, experts and the
projections' K and N, and the call's threads, tokens, top-k, rows, the
busiest expert's rows, the experts with rows and the phase. The planner
turns the problem, its settings and the machine's facts (`gmm_machine_t`)
into a call plan (`plan_call`), and the call plan and the experts' rows into
a unit queue (`plan_queue`). The engine runs the queue. Planning is pure:
`tools/grp_matmul_tuning/plan_dump` plans a case without running it.

Every number a plan reads is a setting (`ntile_flat_parallel_config.hpp`)
whose built-in value is the plan as it ships. A call's settings come in
three layers: the built-in values; the tuning file's first entry whose match
holds for the call, applied whole; then, setting by setting, the config's
first clause that holds and sets it. Both layers take the same filters
(`phase`, `dtype`, `api`, `act` and the problem's shape: `e`, `active`,
`topk`, `h`, `i`, `tokens`, `max_rows`, `threads`) and are read by the same
parser. Call settings take every filter; plan settings, which a weight's
tile plans read once, only `dtype` and `api`; process limits none. A
weight's plan settings come from the tuning file's first entry without a
`phase` or shape filter that holds for it, which can be another entry than
the one a call takes its call settings from. The loader reads a regular file
only; a top-level key other than `format`, `version`, `hardware`, `entries`
and `meta`, a hardware range other than `min`, `max` or both, nesting deeper
than 128 levels or more than 2^21 values leave the file unused, and an entry
with a key other than `id`, `match` and `config`, a `match` or `config` key
that is not a name (`[a-z0-9_]+`), an `id` other than 1 to 64 of letters,
digits, `.`, `_` and `-`, or an earlier entry's `id` is dropped (16 warnings
at most, then a count). Without a
shape filter in either layer a call's settings are one array lookup;
otherwise a thread keeps the tuning entries its last layer's filters hold
for, and a call checks only their call filters (`phase`, `active`, `tokens`,
`max_rows`). `schema_json` describes the settings, filters, formats,
families and the tuning file's fields for the tuner.

A planner family (`planner/families/<format>/`, one per format, in
`kFormats`' order, checked at compile time) is a row of hooks at the core
planner's decision points (`group_cost` and `chunk_col_bytes` today); a null
hook takes the core rule. A family may build on another (f16 on bf16, s4 on
s8). A rule that differs by format goes into its family's hook; a value goes
into a setting, which a tuning entry or a clause scopes by `dtype`.

At `ZENDNNL_API_LOG_LEVEL=4` each call logs its plan line,
`[GRP_MATMUL.NTILE_FLAT_PARALLEL.PLAN]`: the problem, the queue (units, W13
units, runs, sweep, chunks, order, sharing) and where its settings came from
(`source=builtin`, `file:<entry>`, `env`, or both; `cfg=` the settings
given). The queue's fields are the plan's signature, which the tuner reads.
`order=` is the unit order for the team asked for (`threads=`); the call
decides it again for the team OpenMP gives, which differs only when that team
is smaller.

With `ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_PROFILE` set, `engine/profile`
times each call's phases per thread (quantizing the sources and waiting for
the team at the prologue's barrier, gathering a run's rows, W13, quantizing a
run's W2 sources, waiting for them, W2, taking units, the tail, which waits
for the team's last thread after the units and after the reduce, and the
thread's share of the reduce) and prints, at exit, one line per class of calls
(its shape, activation, W2 and weighted reduce, and the team OpenMP gave)
with its mean experts with rows and rows per call (with the shape, the weight
bytes a call streams) and the slowest thread's and the team's mean per phase;
into a file it also writes them every 1000 calls, through a temporary that
replaces the file once written whole, so an engine process stopped by a
signal (vLLM's) leaves its profile. Unset, a call reads one flag.

No setting changes output bits: settings move work between threads and
units. The 64-row M block (`kDecodeMaxM`) is not a setting, since the bf16
kernels' accumulation chains follow the rows a kernel call takes.

### Adding a setting

1. `ntile_flat_parallel_config.hpp`: a field in `call_knobs` (or
   `plan_knobs`) whose default is today's value.
2. `ntile_flat_parallel_config.cpp`: an enumerator before `count`, its row
   in `kSettings` (range, built-in value, meaning) and its case in
   `apply_call` (or `apply_plan`) and `call_value`.
3. `planner/`: the call plan's field and the rule that reads it.
4. gtests: the planner's reference test still passes at the built-in value,
   and a test shows the setting moves the plans it names.

### Adding a family rule

1. `planner/gmm_family.hpp`: a hook in `gmm_family_t` and its core rule,
   which keeps today's plans.
2. `planner/gmm_planner.cpp`: the decision point calls the hook.
3. `planner/families/<format>/`: the family's hook.

## Dependency rules

The layers below are listed lowest first. A file may include anything from
its own layer and the layers before it, and nothing from a later layer.

1. `ntile_flat_parallel.hpp`, `planner/gmm_types.hpp` and
   `kernel/nr32_ukernel.hpp` include nothing from this folder;
   `ntile_flat_parallel_config.hpp` includes only `planner/gmm_types.hpp`,
   and `kernel/nr32_epilogue.hpp` only `kernel/nr32_ukernel.hpp`.
2. `formats/`: `format.hpp` includes `kernel/nr32_ukernel.hpp`; a format's
   files include only its own header, and its kernels also
   `kernel/nr32_epilogue.hpp`. `formats.hpp` includes every format's header.
3. `pack/nr32_pack`, `tile/`, `kernel/nr32_ukernel.cpp`,
   `planner/gmm_problem.hpp`, `planner/gmm_plan.hpp`,
   `planner/gmm_family.hpp`, `planner/families/` and
   `ntile_flat_parallel_config.cpp`; they read rows through
   `formats/formats.hpp`.
4. `pack/store`, `pack/scales`, `pack/call_sites`, `engine/scratch` and
   `engine/source`.
5. `planner/gmm_planner`.
6. `engine/schedule` and `engine/engine.hpp`.
7. `api/`.
8. `ntile_flat_parallel.cpp`.

Outside `formats/`, code names element types (s8 sources, bf16 and f16
outputs, scale and bias types) but no format: it reads a call's format from
its row. Comments elsewhere name today's formats only as examples.

## Adding a weight format

1. The native BRGEMM layout of its weight type (`matmul_native/formats/`,
   `native_pack.hpp`): the packs are the native layout's blocks, which
   `prepack` in `pack/nr32_pack` writes with the native packer (or takes as
   the caller's prepacks); a format with `sums` has `add_sums` there read
   each column's sums per scale group from the blocks.
2. `formats/<format>/<format>.hpp`: in `nr32::<format>`, declare
   `narrow`, `wide` (only with wide kernels) and `built` (only when a build
   may lack its kernels), and define the row `kFormat`, whose words are the
   native layout's; `format.hpp` documents every field.
3. `formats/<format>/<format>_kernels.cpp`: the kernels for every epilogue
   and 1 to `max_mr` rows (1 to `max_mr_wide` for the wide split kernels),
   storing through `store_step` and `store_wide_step` in the row's output
   type (`<format>::kFormat.dst`), and `narrow` and `wide`, which pick them.
4. `formats/formats.hpp`: include the header and add `<format>::kFormat` to
   `kFormats`. The build fails until the row holds together and its key and
   name are its own.
5. `zendnnl/src/lowoha_operators/matmul/group_matmul/CMakeLists.txt`: its
   kernels' source, in `lowoha_group_matmul_sources`.
6. The APIs' admission, when the format's calls take another form: the
   routed gate (`ntile_flat_parallel_projection_refusal` in
   `routed_moe/routed_moe_dispatch.cpp`) takes a scaled format's sources as
   bf16 or f32 rows it quantizes, so a scaled format over 16-bit sources
   (W4A16) adds its case there. The grouped checks (`check_grouped` in
   `api/grouped.cpp`) admit a call by its row's source type.
7. Tests, in `gtests/group_matmul/multi_expert/ntile_flat_parallel/`:
   `test_format.cpp` runs its tests on every row. `test_nr32.cpp` checks
   packs and tiles against a reference over the types its tests list, so add
   the format to those lists, with its weights in `weight_set::build`, rows
   of a new source type in `make_rows`, and its reference in `dot_ref`.
   `test_source.cpp` covers the source rows.

## What else a format may need

Each of these is only for a format that needs it.

- **A scale encoding**, such as MXFP4's e8m0 scale per 32 elements or
  NVFP4's e4m3 scale per 16 with an f32 scale per tensor: a `scale_enc`
  value, and `scale_enc_of`, which maps a caller's scale type to it.
  `pack/scales` reads a scale form (`scale_form`, `pack_group_size`,
  `scale_at`); `add_scales` in `pack/store.cpp` widens per-tensor and f16
  scales to f32; `prepack`, `with_scales` and `fill_scales` in
  `pack/nr32_pack.cpp` take f32 and bf16 scales; and the routed gate's
  `ntile_flat_parallel_weight_groups` checks the form. The packs keep f32
  scales today. A format that keeps its own (e8m0 bytes, a per-tensor scale,
  or Q4_K's scales and minimums inside the weight) adds them to
  `packed_expert`, which `prepack` fills and its kernels read.
- **A word encoding**, such as e2m1 nibbles: an `encode` value, its words
  rule in `format_holds`, and `unpack` in `pack/nr32_pack.cpp`, which the
  round-trip tests read packs back through.
- **Instructions**: an `isa_need` bit and its check in `isa_supported`
  (`kernel/nr32_ukernel.cpp`), and `built` when a compiler may build none of
  the kernels.
- **Another source**, such as bf16 rows against scaled weights (W4A16) or
  s8 rows with per-block sums: `runs_source` in `formats.hpp`;
  `source_spec`, `source_rows` and `nr32::tile_source`, and the functions
  that make and copy rows, in `engine/source`; the engine's W2 requantize;
  `run_tile` and `ukernel_args`; the fronts' scratch sizing (`run_call` in
  `api/routed.cpp`, `run_grouped` in `api/grouped.cpp`); and the admission
  above.
- **Another output**: F32 is every format's second output, which a call
  asks for with `ukernel_args::f32_out` (the engine's `out_f32`); the
  kernels store through `store_row` and `store_wide_row`
  (`kernel/nr32_epilogue.hpp`), Op1's and the staging rows are bytes of the
  output type (`engine/scratch.hpp`), W2 reads Op1's F32 rows requantized
  (`quantize_row`) or converted to its type (`source_spec::convert`), and
  the reduce has its F32 columns. Another output type takes its
  `out_elem` and `store_out`, and these paths.
- **F32 sources**: a scaled format's calls take the caller's F32 rows as
  well as bf16 ones, which `quantize_row` quantizes alike (the grouped
  front's `source_row`, and the routed front's `quantize_token` by
  `moe_call::f32_src`). A 16-bit format's F32 rows would be converted to its
  type (`convert_row`) where the fronts read rows as they are (`w13` in
  `api/grouped.cpp`, `before_w13` in `api/routed.cpp`), and admitted by the
  gates above.
- **Destination scales**: calls over s8 rows take a projection's
  destination scale and zero point (`dst_affine`) without kernels of their
  own: the scale rides on the rows' source scales (`scale_row`, the engine's
  `src2_scale` for W2), and the bias and zero point on f32 biases the call
  writes (`affine_bias_row`, in the scratch's `bias13` and `bias2`, a row
  per operation or per expert with rows). Both gates admit them by the
  format's source type; a format over 16-bit rows, which have no scales,
  would scale in its epilogue and widen those gates.
- **A new data type**: `common/data_types.hpp`.
