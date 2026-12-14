# `formats/`: the weight formats

A module per weight format of the native BRGEMM (`bf16/`, `f16/`, `f32/`,
`s8/`, `s4/`): how a weight of the format is stored, how the kernels read it,
which calls over it the layout rule takes, what the weight cache does with
it, and what the routes besides the native BRGEMM do with its weight type
(the process default, and the calls the default route computes or not).
How the kernels multiply is a compute family's (`brgemm/families/`), and
the planning of a format on a compute family a format family's (int4, of the
s4 format on int8); see `matmul_native/README.md`, Weight formats, compute
families and format families. A module per GGML format the unpack normalizes
(`ggml/q4_0/`, `ggml/q8_0/`, `ggml/q4_k/`, beside their registry in `ggml/`)
describes the weights of that format over the format they are stored as
(below, The GGML formats).

## What a module holds

- `<fmt>_format.hpp`: the format's descriptor,
  `inline constexpr native_format_desc_t kNative<Fmt>Format`, of the types of
  `common/native_format_desc.hpp`:
  - the geometry (`native_geometry_t`): the bits of an element, the bytes of
    a word and the K values it holds, its nibble planes, the pack's encode
    (`native_encode_t`) and the column sums of a block;
  - the decode (`native_decode_t`) and the offset it adds to each weight
    (`offset_bits`);
  - the contract (`native_contract_t`): the sources the layout rule refuses
    and why, the instruction set, the bits of a source element the kernels
    read and whether the call quantizes the source, the granularities, place
    and types of the weight scales, the bounds of K and of a scale group, and
    the refusals of the INT8 call checks, and the affine terms of a GGML
    format its kernels apply (`offsets`, a mask of `native_offset_bit`: s4's
    group kernels apply an f32 offset per group, no other format's any);
  - the cache rules (`native_cache_rules_t`): rewritten in place, an image in
    place unpacked to the raw weight, the foreign prepack.

  It includes the descriptor's types and the constants of its row only,
  never a `brgemm/` header; `s4_format.hpp` also holds the bound of the
  exact int32 sums of an s4 group (`kMaxSafeInt4GroupK`). No file of a
  module includes a file of another module: a rule two modules share is a
  shared file of `formats/`, as the rules of the default route over an
  INT8 source (`native_int8_source_route.hpp` and `.cpp`), which the s8 and
  the s4 routes include (`format_module_include_breaks` of the tuner's
  source rules).
- `<fmt>_decode.hpp`, for a format whose kernels decode its words (s8,
  `byte_offset`; s4, `nibble_offset`): its specialization of
  `native_decode<D>`, which `common/native_format_desc.hpp` declares with
  the decodes, so that a decode depends on `common/` alone (no `brgemm/`
  header), and the kernels take as `native_decode_of<F>`
  (`brgemm/kernel/native_decode.hpp`).
- `<fmt>_route.hpp` and `<fmt>_route.cpp`: the routes of its weight type
  besides the native BRGEMM (`inline constexpr native_weight_route_t
  kNative<Fmt>Route`, of `common/native_format_desc.hpp`): whether it is an
  integer weight and one whose source the default route quantizes; the
  process default (`default_call`: which single raw calls that name no
  algorithm, in a process that names none, take the native BRGEMM, on a CPU
  of the format's instruction set); the default route's kernels
  (`default_kernel`); and what the default route computes wrongly
  (`default_gap`, by stage: over a float source, over an integer or
  quantized one, and on the reference kernel of a build without AOCL-DLP),
  so that a call the native BRGEMM hands back keeps its error there. The
  rules read the call's parameters, so they are out of line, and only the
  routing includes the registry. The s4 module also gives u4's routes: u4
  weights keep the s4 layout (the route's `storage`, from which
  `native_storage_weight_dtype` takes a weight's layout) and have no
  process default.
- Later, its packers: today the pack's encode policies are in
  `common/native_encode.hpp`, their writers in the pack.

`native_formats.hpp`, the registry, holds `kNativeFormats`: the modules'
descriptors in `native_format_t` order, a compile-time check per row that
row i is the format of id i, one that the table holds a row per format of
`native_format_t` (its last enumerator, `count`, counts them), and one that
no two rows store one weight type, so that a misordered or missing module
fails to compile on every compiler, and so does a format without its row or
over the type of another. `native_decodes.hpp` includes the decode
of each module that has one. `common/native_format.hpp` includes the
registry and keeps the helpers over the table (`native_format`,
`native_format_of`, `native_geometry`, the masks of the quantized and the
grouped types) and the checks of the format, family and route tables
against each other. `native_weight_routes.hpp` holds `kNativeWeightRoutes`:
a row per format, of its weight type over its layout, in `native_format_t`
order, then the rows of the types no format stores (u4), checked at compile
time; `native_weight_route` finds a type's, and `native_storage_weight_dtype`
the weight type of the layout a type is stored in (its route's storage
format's; the type itself without a route), which the prepack, matmul and
group matmul read. The process default (`is_default_native_matmul`), its
instruction set (`native_default_isa`, `native_format_isa`) and the
hand-back to the default route (`default_route_has_kernel`,
`kept_from_default_route`) read it, and name no weight type.

## The GGML formats

The unpack (`lowoha_operators/matmul/ggml_weight_unpack.cpp`) normalizes a
GGML weight into a weight of one of the formats above: Q4_0 and Q4_K into
s4, Q8_0 into s8, with their weight scales per group (and Q4_K's f32 offsets
after them). It marks the library's copy of the call's parameters with the
format it unpacked (`pack_format::ggml_type`: `kGgmlTypeQ4_K` 1,
`kGgmlTypeQ4_0` 2, `kGgmlTypeQ8_0` 8, in `ggml_weight_unpack.hpp`). The
weight's layout, decode, routes, kernels and weight cache are its storage
format's; what is the GGML format's own:

- `<fmt>/<fmt>_format.hpp`: the descriptor,
  `inline constexpr native_ggml_desc_t kNative<Fmt>Format`
  (`common/native_format_desc.hpp`): its id (`native_ggml_t`), its name (the
  weight type's name in the tuning file's dtype key and its planner
  family's), its storage format, its mark and its contract
  (`native_ggml_contract_t`: K in whole blocks of `block_k`, the bytes of
  one block of a column in the pack, `block_bytes`, the scale type of its
  groups of `group_k`, and its affine term, `native_offset_t`: none, or
  Q4_K's f32 offset M' per group, which the INT8 call takes with the group's
  source sum, `S * dot(A, q - 8) - M' * sum(A)`), and whether the native
  BRGEMM serves a single call over its packs (`dense_native`: Q4_0, Q4_K and
  Q8_0). Under ALGO 3 such a call unpacks first. The unpacked weight is the
  library's buffer, which the native BRGEMM rewrites in place at weight
  cache mode 2 under a process-wide blocked native mode, whatever its
  storage format's cache rule (`native_ggml_unpacked`, the weight cache's
  `library_buffer`); a call it hands back takes the default route over that
  weight while it holds no image, and fails over one. Its module pins its id
  (`static_assert`): a tuning file stores it (the rule feature `ggml`).
- `ggml/native_ggml_formats.hpp`, their registry: `kNativeGgmlFormats` in
  `native_ggml_t` order, with checks that a row is the format of its id, that
  every format has its row, that each mark is its own, that each format's
  scales and groups are of its storage format's contract and its affine
  term one its storage format's kernels apply, that its blocks hold more
  bytes than their values take, and that no two GGML formats, nor a GGML
  format and a format, share a name (the tuning file's dtype key finds a
  type by its name); `native_ggml_pack_bytes`, the bytes of a pack
  (`block_bytes` per block of each column), over which a call handed back
  to the default route is held (`handed_back_weight_bytes`); the table of the
  marks (`kNativeGgmlMarks`) and `native_ggml_of`, the GGML format of a
  call's weight from its mark and its type (none for a mark of another
  storage type: a mark is read only with the type it was set with);
  `native_ggml_packed`, the format of a weight a pack still holds (from the
  mark the unpack will give it, `ggml_packed_mark` of
  `ggml_weight_unpack.hpp`), and `native_ggml_dense_native`, whether the
  native BRGEMM serves its single call. A call that selects the blocked
  native BRGEMM over such a pack unpacks it before the native BRGEMM looks at
  it, which serves it or fails it (`lowoha_matmul.cpp`, the preflight and the
  execution, and the mish check of `validate_matmul_direct_inputs`); any
  other call over a pack unpacks on the default route.

`make_native_problem` sets the problem's `ggml` (`native_problem_t::ggml`)
from the mark; it selects the format's planner family
(`brgemm/families/ggml/<fmt>/`, a row of the family table after the kernels'),
its keys and its name in the tuning file's dtype key, so each GGML format is
planned and tuned apart from its storage format and from the others. The
plan line of a GGML weight is its storage format's (`wei=s4` for Q4_0 and
Q4_K).

## Rules

- Constexpr only: a descriptor is a constant, which its readers fold at
  compile time (`native_format(F)` in code templated on the format,
  `native_geometry` of a weight's type): no table read or indirect call per
  block or tile.
- A decode is stateless and inline: the kernel broadcasts its constants once
  and holds them in registers over its K loop, and the decode reads the
  loaded words and those constants only.
- A new scale type (`native_scale_t`) goes into each switch over the scale
  types (in `common/native_types.hpp`, `brgemm/kernel/` and
  `brgemm/families/int8/`), none of which has a default, so each fails to
  compile until it names the new type where switch warnings are errors
  (the GCC and Clang builds). The cases that break fall to the 16-bit read,
  so a type of another width or encoding takes a case of its own that
  returns, and its bytes in `native_scale_bytes`.
- A file of `matmul_native` outside the modules and the registry and
  `common/native_format*.hpp` names formats (`native_format_t::<fmt>`,
  `count` aside) exactly as often as its entry in the baseline of the
  tuner's source rules (`FORMAT_NAME_BASELINE` in
  `tools/native_brgemm_tuning/tests/test_source_rules.py`, the names left in
  the planner's, the tuning file's, the blocks' and the pack's headers): the
  code of one format belongs in its module, and code over the formats reads
  the properties of their descriptors (a decode, `native_decode_t::<kind>`,
  is one of them) or takes the format as a template parameter. A change that
  removes names lowers the entry with them, so the baseline always counts
  the names left. The rule counts the ids of formats; the tests of a
  weight's data type, which phase 3 takes out of the INT8 tile, call and
  M = 1 kernels, are not counted.
- No file of the matmul operators (`lowoha_operators/matmul/`, group matmul
  and the unpack among them) outside the modules and the registry names a
  GGML format (`native_ggml_t::<fmt>`; `none` and `count` aside), and no
  file of `matmul_native` but `ggml/native_ggml_formats.hpp` reads the mark
  (`pack_format::ggml_type`), which outside `matmul_native` is the
  operator's public field: code over the GGML formats reads their
  descriptors (`native_ggml`, `native_ggml_has_offset`,
  `native_ggml_pack_bytes`) or the problem's `ggml` (`ggml_name_breaks` of
  the same source rules).
- The id enums of `common/native_types.hpp` (`native_format_t`,
  `native_ggml_t`, `native_uarch_flag_t`) are the one shared file a new
  format, GGML format or flag edits: the source rules count names with
  `::`, not an enumerator list, and every other fact of the type is its
  module's and its registry row's. `native_ggml_t`'s values are stable and
  append-only (a tuning file's rule feature `ggml` holds them).

## Which recipe

- A weight stored in a way of its own that an existing compute family can
  multiply once the kernel decodes its words (a further integer format, or a
  4-bit float format with block scales whose values a decode maps onto the
  INT8 dot product): a new weight format (below), and a format family that
  plans it on that compute family, as int4 plans s4 on int8.
- A weight a front end hands over in blocks of its own, which the unpack
  normalizes into an existing weight format (the GGML formats Q4_0, Q8_0 and
  Q4_K; later Q6_K, which the K-quant mixes such as Q4_K_M hold beside
  Q4_K): a new GGML format (below), whose family plans it on its storage
  format's compute family.
- A weight that needs arithmetic of its own (another dot product or
  accumulation type): a compute family with its kernels, tiles, routes and
  cost terms (`matmul_native/README.md`, Recipe: a further data type), then
  its weight formats.

Each way gives the type a planner family of its own: its keys with its
prefix, its tuner module and fixture, and its dtype name in a tuning file,
so that it is tuned apart from the other types.

## Recipe: a new weight format

1. **The enumerator**: the format's id in `native_format_t`, before `count`
   (`common/native_types.hpp`, the one shared file it edits).
2. **The module folder** `formats/<fmt>/`: `<fmt>_format.hpp` with the
   descriptor, in `formats/CMakeLists.txt`, of a weight type no other
   format stores (a second format over one type needs a format id first:
   `matmul_native/README.md`, Blocked formats); its files include
   `common/`, their own folder and the shared files of `formats/` only.
3. **The registry row**: the descriptor at its index in `kNativeFormats`
   (`native_formats.hpp`); its blocks in
   `kNativeFormatBlocks` (`common/native_block.hpp`) and its name in the
   tuning file's dtype key (`kNativeDtypeFormats`,
   `brgemm/planner/native_tuning_file.hpp`), both checked against the table
   at compile time. These two tables name every format once, so the new rows
   raise their two entries in `FORMAT_NAME_BASELINE` by one each, until a
   later phase folds the tables into the modules.
4. **The routes of its weight type**: `<fmt>_route.hpp` and
   `<fmt>_route.cpp` (in `formats/CMakeLists.txt`), and the route's row at
   the format's index in `kNativeWeightRoutes` (`native_weight_routes.hpp`):
   no process default (`default_call` null) until its native calls are
   measured (the route test names the formats with one), the default
   route's kernels and what it computes wrongly over the type.
5. **The decode**: where none of the decodes reads its words, a
   `native_decode_t` and `<fmt>_decode.hpp` with its `native_decode`
   specialization, included by `native_decodes.hpp`; where the pack writes
   other words, its encode (`native_encode_t`, `common/native_encode.hpp`),
   its writer in the pack and its inverse in the unpack (`unpack_layout`,
   `common/native_pack.cpp`).
6. **Its planner family** under `brgemm/families/`, which builds on its
   compute family (as int4 on int8), with its routes and kernels:
   `matmul_native/README.md`, Recipe: a further data type.
7. **Its tuner module and fixture**: `plan/families/<type>.py` and
   `fixtures/plan_check_<type>.json` of `tools/native_brgemm_tuning`, with
   the module folder among the family's files (`FAMILY_FILES` of
   `tests/plan_cases.py`).
8. **Its tests**: the descriptor and its routes in
   `gtests/matmul_native/test_native_format.cpp`, its blocks in
   `test_native_block.cpp`, its kind in `kKinds` of `test_native_prepack.cpp`
   (the unreorder round trip), the kernels against a reference, the family's
   rule and cost tests and `tests/families/test_<type>.py`.

## Recipe: a new GGML format

1. **The unpack**: its mark (`kGgmlType<Fmt>` in `ggml_weight_unpack.hpp`,
   other than the marks of the other formats), set where the unpack
   normalizes its weights and given by `ggml_packed_mark` for the packs it
   takes, its block id and its capacity (`ggml_unpack_weight_capacity`),
   and the comment of `pack_format::ggml_type` in `lowoha_common.hpp`. A
   format with an affine term also needs the offset readers of the group
   route, which key it on Q4_K's mark (`group_matmul_n_tile.cpp`,
   `group_matmul_direct.cpp`).
2. **The enumerator**: its id in `native_ggml_t`, the next value, just
   before `count` (`common/native_types.hpp`, the one shared file it
   edits); the values are append-only, as tuning files store them.
3. **The module folder** `formats/ggml/<fmt>/`: `<fmt>_format.hpp` with the
   descriptor over its storage format (its name, other than every format's
   and GGML format's; `block_k` and `block_bytes`, the bytes of one block of
   a column in the pack, which the hand-back holds; its affine term, only
   over a storage format whose kernels apply it, `native_contract_t::offsets`)
   and a `static_assert` that pins its id, in `formats/CMakeLists.txt`, and
   its row in `kNativeGgmlFormats` (`ggml/native_ggml_formats.hpp`), which checks
   them. Its `dense_native` turns on the native BRGEMM for its single calls,
   and the unpack's buffer then holds the native image as the descriptors
   give it (`ggml_unpack_weight_capacity`: the storage format's
   `native_packed_bytes` at `kNativeLayoutPackNr`), so the image is written
   in place.
4. **Its planner family** under `brgemm/families/ggml/<fmt>/`: its row of the
   family table after the other GGML formats' (`native_family_plan.cpp`),
   built on its storage format's compute family, whose kernels every route
   of the storage format must run on (`native_routes_on_family`, checked at
   compile time); its keys, if it has any,
   with its prefix (`matmul_native/README.md`, Recipe: a further data type).
   Its name in the tuning file's dtype key follows from the descriptor (the
   masks of the tuning file's named keys hold sixteen names).
5. **Its tuner module and fixture**: the dump of the schema gives the GGML
   formats (`ggml`, with the id the tuner's rule feature takes);
   `plan/families/ggml/<fmt>.py` and
   `fixtures/plan_check_<fmt>.json` of `tools/native_brgemm_tuning`, its
   files in `FAMILY_FILES` and its cases in the GGML draw (`ggml_cases` of
   `tests/plan_cases.py`).
6. **Its tests**: its numerics against a dequantization of the GGML blocks
   and its block size (`gtests/matmul_native/test_native_brgemm_ggml.cpp`),
   its keys in `NativeConfigSchema.FamilyKeys*`, and
   `tests/families/ggml/test_<fmt>.py` (its plans those of its storage format
   at its keys).
7. **The docs that name the weight types**: the dtype names of
   `docs/operator/low_overhead_operator/lowoha_matmul_operator.md` (Native
   BRGEMM) and `docs/runtime_env.md` (`ZENDNNL_MATMUL_NATIVE_CONFIG`).
