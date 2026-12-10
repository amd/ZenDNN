# `conv_native/`

This folder implements the native direct convolution of NHWC tensors
(`ZENDNNL_CONV_ALGO=10`, `conv_algo_t::native_direct`), BF16 and INT8: the
tables of its families, formats and routes (`common/`), the packed filter and
its cache, the kernels and their caps (`kernel/`), the planner (`planner/`)
and the looper (`looper/`). `native_conv.cpp` takes a call, refuses what the
tables do not serve and runs the rest. What it serves is described in
`docs/operator/low_overhead_operator/lowoha_conv2d_operator.md`, its tuner in
`tools/native_conv_tuning/README.md`.

The tables describe the convolution as the native BRGEMM's describe it
(`matmul_native/README.md`), in the same words where they say the same thing:
the engines, the homes of the sums, the rows of a route, the layouts of the
input, the accel caps and the sessions are the native BRGEMM's
(`matmul_native/common/native_engine.hpp`, `native_format.hpp`,
`brgemm/looper/native_engine_session.hpp`), and so are the machine's
detection and model (`native_hw`, read through `ZENDNNL_CONV_NATIVE_UARCH`).
Every family, format, kernel and plan of today is of the vector engine, and
the descriptions of further ones leave today's plans, plan lines, packed
filters and objects as they are.

```
conv_native/
  native_conv.cpp             the call: its family, the refusals, the packed filter, the plan,
                              the preparation of the input, the epilogue's factors
  conv_native_call.hpp        the row of a family's steps of the call
  common/
    conv_native_families.hpp  families, engines, routes, their rows and bases, input
                              preparations, panels
    conv_native_format.hpp    formats and their blocks, the packed geometry and header
    conv_native_pack.*        the packer (a writer per format) and its inverse, the filter
                              cache, the buffers a thread keeps between calls
    conv_native_inplace.*     images: filters rewritten in place in their own buffers
                              (weight cache mode 2), their records and the raw reads held
                              from rewrites
    conv_native_epilogue.*,
    conv_native_fused.hpp     the epilogue, and the fused chain the kernels finish with
  kernel/
    conv_native_registry.hpp  the kernel kinds, the kernels' caps, the fit of a plan
    conv_native_kernels.*     the batch-reduce kernels, their finish, the finish from rows,
                              the quantization of an f32 input
  planner/                    the problem and the plan, the keys, the tuning file, the cost
                              model and machine terms, the plan line, the schema dump;
                              conv_native_family_plan.hpp, the row of a family's planning
  looper/                     the execution of a plan: the loops over blocks, items and runs
                              (conv_native_looper.cpp), the staging and per-channel helpers
                              (conv_native_run.hpp), the hooks of an engine's session
  families/<type>/            a module per family, bf16 and int8: its steps of the looper
                              (<type>_exec.hpp), of the call (<type>_call.hpp) and of the
                              planner (<type>_plan.hpp), and its README
```

## The core and the family modules

The core owns what every family runs the same way: the call's checks, the
packed filter and its cache, the plan, its keys, cost model and tuning file,
the looper's loops over a plan's blocks, items and runs, the epilogue. A
family's module owns what differs by family, as rows of functions the core
calls at fixed points, each table holding a row per family in the families'
order (checked at compile time):

- the looper's steps (`<type>_exec.hpp`, the type `F` of `execute<F>`): the
  staging of the input, the per-channel factors past the bias, and its
  kernels' batch-reduce and per-tap calls;
- the call's steps (`<type>_call.hpp`, `kFamilyCalls` in `native_conv.cpp`):
  its quantization of the execution's arguments, and the type of a bias that
  reaches the native convolution without one (from `conv_kernel_wrapper`'s
  callers: `conv_direct` gives every call's bias its default type before any
  algorithm runs, in `lowoha_conv.cpp`);
- the planner's (`<type>_plan.hpp`, `kFamilyPlans` in the planner): the tile
  width of its plans.

A module never edits the core to change its own family's behaviour, and the
core names no family but in its tables. A module's kernel calls are inlined
into the looper's instantiation for its family, taking the values of each
call in place; its staging is out of line, so that the region's code around
it is the same as one family's loops without it.

## The tables

- `kConvFamilies` (`common/conv_native_families.hpp`), indexed by
  `conv_family_t`: how a family multiplies. The input types its kernels read
  (an f32 input the call quantizes is of the type it is quantized to), the
  type of its sums, the bytes of an element, the K values one step of its
  kernels sums, its filter format, whether it takes an input zero point, the
  instruction set it needs and the refusal of a CPU without it, the dot
  products that price it in the cost model, the largest reduction its sums
  hold exactly and the refusal past it, and the tile the heuristic takes over
  two blocks. A call's family is the one whose kernels read its input type
  over its filter type (`conv_family_of`).
- `kConvFamilyEngines`, parallel to it: the engine of a family's kernels,
  where they hold their sums, how they read the input (rows, or an accel
  engine's panels, `conv_panel`) and the accel operations they need. A
  family is offered where the machine runs its engine and has its
  operations and instruction set (`conv_family_offered`).
- `kConvRoutes`: a family over the outputs its calls write, and the refusal
  of another output where the call's validation does not keep to them.
  `kConvRouteRows`, parallel to it: the rows the kernels of a route leave for
  its finish, f32 sums (BF16) or the exact int32 sums of u(a) * w (INT8,
  u(a) = a + 128 for an s8 input).
- `kConvFormats` (`common/conv_native_format.hpp`), indexed by
  `conv_format_t`: a filter format, its type, the bytes of an element, the K
  values of a 4-byte word and the native BRGEMM format whose words its
  segments hold. `kConvFormatBlocks`, parallel to it: the columns of a block
  and its side tables, the s8 format's column sums at each segment's tail and
  their totals at the block's tail.
- `kConvKernels` (`kernel/conv_native_registry.hpp`): what the kernels of a
  family and kind (`per_tap`, the native BRGEMM's micro-kernels; `brgemm`,
  the convolution's own) offer at each tile width, their engine, the rows of
  their largest tile and an accel engine's grid of accumulators per call. The
  planner takes the tile width where the plan's kernels have it and the rows
  up to theirs, and the plan holds the engine and the grid
  (`conv_plan_t::engine`).
- `conv_a_prep_t`: what the call does to its input before the kernels read
  it, once per call: nothing, a quantization of an f32 input, the looper's
  staged copy, or that copy quantized on the way (`conv_a_prep`).

`conv_tables_agree`, `conv_blocks_agree` and `conv_kernels_agree` check the
tables against each other at compile time, and the packer checks the formats
against the words of the native BRGEMM formats they name. The schema dump
(`conv_native_tuning_schema`, printed by the `ConvNativeTuning.SchemaDump`
gtest) lists every table; the tuner takes the names a match may hold from
it and checks its candidate tiles against the kernels. `ConvNativeFamilies`
tests the tables: the family of each pair of types, the dump, the format a
packed filter's header names, each kernel entry against the kernels'
selection, the plans' engine, the finish from rows and the plan lines.

## Recipe: a further family

1. A row of each table at the index of a new `conv_family_t`: its family row,
   its engine row and a route row with its rows and base; its dot products a
   cycle, a term of the planner's machine model (`kFamilyIpc`, with an item of
   `ZENDNNL_CONV_NATIVE_UARCH`), parallel to the families.
2. Its format, when it is a new one (see Blocked formats).
3. Its kernels, their selection, and an entry of `kConvKernels` for each kind
   and width they offer.
4. Its module, `families/<type>/` as `families/int8/`: its looper steps (a
   type of the members `conv_int8_exec_t` has, added to the looper's
   `execs_t`), its call row (in `kFamilyCalls`) and its planning row (in
   `kFamilyPlans`), and its README. Keys of its own name it in their
   families, so that they concern no plan of another family.
5. Its suites (as `Sweep/ConvNativeInt8` and `Sweep/ConvNativeBf16`), the
   table tests, the tuner's module (`tools/native_conv_tuning/families/`:
   its benchdnn types and the tiles the search tries, a row of `MODULES`) and
   the tuner's fixture, refreshed from a build
   (`tune.py schema --gtests ... --machine-of fixtures/schema_dump.json`).
6. Its types where the API takes them: `validate_conv_types`
   (`lowoha_conv_utils.cpp`), which refuses other types on every algorithm
   before one runs, and `conv_direct`'s default types of a bias and of a
   binary post-op's operand (`lowoha_conv.cpp`).
7. The docs: the native section of
   `docs/operator/low_overhead_operator/lowoha_conv2d_operator.md`, and the
   family's `<type>_ipc` item of `ZENDNNL_CONV_NATIVE_UARCH` in
   `docs/runtime_env.md`.

The core keeps what is of the input types u8 and s8 rather than of a family:
the range of an input zero point and the quantization of an f32 input
(`native_conv.cpp`, `conv_quantize_pixels`). A family of another quantized
input type extends them there.

The gates below then show that the plans and objects of the other families
did not move.

## Engines

A further engine plugs in by these steps, as the native BRGEMM's
(`matmul_native/README.md`, Engines):

- Detection fills `native_hw().accel` (`native_accel_caps_t`), shared with the
  native BRGEMM; the engine's own probe sets its cost terms
  (`native_accel_terms_t`) as items of the machine model, which the planner's
  terms carry (`accel_*` items of `ZENDNNL_CONV_NATIVE_UARCH` over the native
  BRGEMM's, `uarch.accel` of the dump). While they are not priced, no plan of
  the engine is taken.
- A family row of the engine in `kConvFamilyEngines`: its sums in the
  engine's accumulators, its input in panels (`conv_panel`: the engine's
  accumulator rows by K groups of what one step of its operation sums) and
  its operations; and a route row computing a vec route (`kConvRouteBase`):
  its outputs and rows are the base's, a call's family and route stay of the
  vector engine (`conv_family_of`), and a plan of the engine runs
  `conv_engine_route` of the call's route.
- Its entries in `kConvKernels`, each with its grid of `tile_mt` x `tile_nt`
  accumulators and no columns or rows of its own; the plan's engine takes the
  grid, and the plan fits it (`conv_plan_misfit`: kernels of the family on
  the grid, within the accumulators a thread of the machine has, rows and
  columns the grid's on the machine). The planner's choice
  of the engine, with priced terms, comes with the family.
- With the first such family `kConvHasAccelFamilies` turns true, and the
  looper's hooks (`looper/conv_native_session.hpp`: `conv_engine_acquire`
  before each unit of a thread, `conv_engine_release` on every thread of the
  region) call the engine's session (`native_engine_session_t`), which the
  engine defines where it is detected. Until then the looper's calls of them
  compile out (`if constexpr`), and its object is the same as without them.
  The looper takes a call's module from its family (`conv_native_execute`)
  and the planner its kernels by the tile's columns (`make_plan`), which
  hold while every family is of the vector engine; the first such family
  makes the looper take the module of the plan's route (`conv_engine_route`),
  as the native BRGEMM's looper does, and the planner the kernels of the
  engine's grid. A `static_assert` in each stops the build until they do.
- Its kernels leave the rows of their route (`kConvRouteRows`) with the
  values today's kernels sum, and `conv_int8_finish_rows` and
  `conv_bf16_finish_rows` finish them as today's kernels finish their sums,
  with the same bits (`ConvNativeFamilies.FinishFromRowsMatchesTheInt8Kernels`
  and `ConvNativeFamilies.FinishFromRowsMatchesTheBf16Kernels`).

## Blocked formats

A filter format is a row of `kConvFormats` and a row of `kConvFormatBlocks`.
A new format adds both rows and the element type the packer stores
(`format_elem` in `conv_native_pack.cpp`), of its elements' bytes. The packer
writes the elements as they are: the copy encode in one plane, the only one
`formats_follow_their_words` admits of the native BRGEMM format its words
follow; a format of another encode adds its writer to `kPackWriters` and its
encode to that check. The packer then writes its blocks,
sizes them from the description and names the format in the packed header
(the format plus 1; 0 in a filter packed before the field, which reads as
the format its family had then, `kConvFormatsBeforeTheField`, and is refused
once the family's format is another).

## Gates

A change of the tables or the planner is checked against a build of the
base:

```
# every native plan line (or the reason native declined the call) of ResNet50
# and the corpus, at 1, 5, 16, 32 and 64 threads, the same in both builds
python3 tools/native_conv_tuning/tune.py plans --bench-a BASE/build/install/benchdnn/bin/benchdnn \
    --bench-b NEW/build/install/benchdnn/bin/benchdnn
# the conv and pooling objects the same, but those listed
python3 tools/native_conv_tuning/tune.py objects BASE/build NEW/build --parts conv,pooling \
    --list lowoha_operators/conv/conv_native/planner/conv_native_planner.cpp.o
```
