# `families/ggml/q4_0/`: the Q4_0 module

The calls over a GGML Q4_0 weight that the unpack normalized
(`lowoha_operators/matmul/ggml_weight_unpack.cpp`) and marked
(`pack_format::ggml_type`, `kGgmlTypeQ4_0`): an s4 weight in groups of 32
along K, with bf16 weight scales, on the INT8 tile and the INT4 kernels, as
the calls of the s4 format (`families/int4/`). The GGML format is its module
in `formats/ggml/q4_0/` over the storage format `formats/s4/`. It builds on the
INT8 module alone: the rules of the INT8 tile over an s4 weight at the
values of its own keys, so the keys and hooks of int4 change none of its
plans. At its keys' defaults its plans are those of the same calls of an s4
weight. How the core calls a module: `matmul_native/README.md`.

## Planning

Its row of the family table (`native_q4_0_family_plan()` in `q4_0_plan.hpp`,
from INT8's `native_int8_tile_family_plan` of the INT4 kernels; a row after
the kernels', which `native_family_plan` of a problem whose `ggml` is
Q4_0 selects), and these hooks (`q4_0_plan.cpp`):

| Hook | Step |
|---|---|
| `native_q4_0_fields` | `native_int8_s4_fields` at `q4_0_l1_pct` |
| `native_q4_0_model_plan` | `native_int8_s4_model_plan` at `cm_q4_0_min_m` |
| `native_q4_0_validate` | `native_int8_tile_misfit` with the message of the INT4 kernels |

The plan line is the INT4 kernels' row's (`wei=s4`).

## Keys

`q4_0_keys.hpp` (`native_q4_0_params_t`, `heuristic_params_t::q4_0`):
`q4_0_l1_pct` and `cm_q4_0_min_m`, of int4's rules and defaults. The INT4
tile also reads the INT8 tile's keys of every scheme, as for an s4 weight;
a tuning file scopes them to Q4_0 with `dtype=q4_0`.

## Tests and fixture

The numerics of plain and x8 Q4_0 weights against a
dequantization of the GGML blocks in
`gtests/matmul_native/test_native_brgemm_ggml.cpp`, the docs of its keys in
`families/native_q4_0_key_docs.hpp`, its keys in
`NativeConfigSchema.FamilyKeys*` (`test_native_family_keys.cpp`). The
tuner's module `tools/native_brgemm_tuning/plan/families/ggml/q4_0.py`
(`BUILDS_ON` int8), its tests `tests/families/ggml/test_q4_0.py` and its fixture
`fixtures/plan_check_q4_0.json`, of the GGML draw.
