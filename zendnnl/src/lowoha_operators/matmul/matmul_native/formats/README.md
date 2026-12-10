# `formats/`: the weight formats

A module per weight format of the native BRGEMM (`bf16/`, `f16/`, `f32/`,
`s8/`, `s4/`): how a weight of the format is stored, how the kernels read it,
which calls over it the layout rule takes and what the weight cache does with
it. How the kernels multiply is a compute family's (`brgemm/families/`), and
the planning of a format on a compute family a format family's (int4, of the
s4 format on int8); see `matmul_native/README.md`, Weight formats, compute
families and format families.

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
    the refusals of the INT8 call checks;
  - the cache rules (`native_cache_rules_t`): rewritten in place, an image in
    place unpacked to the raw weight, the foreign prepack.

  It includes the descriptor's types and the constants of its row only,
  never a `brgemm/` header; `s4_format.hpp` also holds the bound of the
  exact int32 sums of an s4 group (`kMaxSafeInt4GroupK`).
- `<fmt>_decode.hpp`, for a format whose kernels decode its words (s8,
  `byte_offset`; s4, `nibble_offset`): its specialization of
  `native_decode<D>`, which `common/native_format_desc.hpp` declares with
  the decodes, so that a decode depends on `common/` alone (no `brgemm/`
  header), and the kernels take as `native_decode_of<F>`
  (`brgemm/kernel/native_decode.hpp`).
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
against each other.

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

## Recipe: a new weight format

1. **The enumerator**: the format's id in `native_format_t`, before `count`
   (`common/native_types.hpp`).
2. **The module folder** `formats/<fmt>/`: `<fmt>_format.hpp` with the
   descriptor, in `formats/CMakeLists.txt`, of a weight type no other
   format stores (a second format over one type needs a format id first:
   `matmul_native/README.md`, Blocked formats).
3. **The registry row**: the descriptor at its index in `kNativeFormats`
   (`native_formats.hpp`); its blocks in
   `kNativeFormatBlocks` (`common/native_block.hpp`) and its name in the
   tuning file's dtype key (`kNativeDtypeFormats`,
   `brgemm/planner/native_tuning_file.hpp`), both checked against the table
   at compile time. These two tables name every format once, so the new rows
   raise their two entries in `FORMAT_NAME_BASELINE` by one each, until a
   later phase folds the tables into the modules.
4. **The decode**: where none of the decodes reads its words, a
   `native_decode_t` and `<fmt>_decode.hpp` with its `native_decode`
   specialization, included by `native_decodes.hpp`; where the pack writes
   other words, its encode (`native_encode_t`, `common/native_encode.hpp`),
   its writer in the pack and its inverse in the unpack (`unpack_layout`,
   `common/native_pack.cpp`).
5. **Its planner family** under `brgemm/families/`, which builds on its
   compute family (as int4 on int8), with its routes and kernels:
   `matmul_native/README.md`, Recipe: a further data type.
6. **Its tuner module and fixture**: `plan/families/<type>.py` and
   `fixtures/plan_check_<type>.json` of `tools/native_brgemm_tuning`, with
   the module folder among the family's files (`FAMILY_FILES` of
   `tests/plan_cases.py`).
7. **Its tests**: the descriptor in
   `gtests/matmul_native/test_native_format.cpp`, its blocks in
   `test_native_block.cpp`, its kind in `kKinds` of `test_native_prepack.cpp`
   (the unreorder round trip), the kernels against a reference, the family's
   rule and cost tests and `tests/families/test_<type>.py`.
