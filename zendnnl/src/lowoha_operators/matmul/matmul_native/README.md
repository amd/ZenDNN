# `matmul_native/`

This folder implements the native BRGEMM (`ZENDNNL_MATMUL_ALGO=3`,
`matmul_algo_t::native_brgemm_blocked`): the weight formats, their layouts
and the pack (`common/`), the kernels, the kernel registry, the planner and
the looper (`brgemm/`). What it serves is described in
`docs/operator/low_overhead_operator/lowoha_matmul_operator.md` (Native
BRGEMM), its tuner in `tools/native_brgemm_tuning/README.md`.

These notes say how the core takes a further compute engine, a new blocked
weight format and routes chosen by more than the weight's format. None of
these is in the library yet: every family, route, kernel and plan of today
is of the vector engine, and every interface below defaults to today's
behaviour.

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

A weight format is a row of `kNativeFormats` (its geometry, encode and
decode policies and contract) and a row of `kNativeFormatBlocks`
(`common/native_block.hpp`: the columns of a block and its side tables, the
column sums, scales or zero points, their entry type, where they lie, their
order and the K an entry covers), which `native_blocks_agree` checks
against each other. A new format adds the two rows, its encode policy with
a writer in the pack (`common/native_encode.hpp`) and its decode policy for
the kernels: the pack writes its blocks with their tail sides, and the
pack, the weight cache and the weight view size them from the description.
The INT8 tiles read the weight scales the call gives; tiles that take them
from a block's tail come with the first format that holds them there.

Two limits are decided with the first format of block scales. The weight
cache packs every weight through the pack without side tables
(`native_pack_weight` without `native_pack_sides_t`), which refuses a
format holding a block-tail side other than its column sums: such a format
needs its side tables in the cache's request, its key and its staleness
digests. And a weight data type has one format (`native_format_of`): a
second format over an existing type needs a format id carried from the
weight reference to the problem, or a data type of its own.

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
