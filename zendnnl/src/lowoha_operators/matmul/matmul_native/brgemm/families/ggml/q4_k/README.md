# `families/ggml/q4_k/`: the Q4_K module

The calls over a GGML Q4_K weight that the unpack normalized
(`lowoha_operators/matmul/ggml_weight_unpack.cpp`) and marked
(`pack_format::ggml_type`, `kGgmlTypeQ4_K`): an s4 weight in groups of 32
along K, with f32 weight scales and the f32 offset of each group, on the
INT8 tile and the INT4 kernels, as the calls of the s4 format
(`families/int4/`). The GGML format is its module in `formats/ggml/q4_k/` over
the storage format `formats/s4/`. It builds on the INT8 module alone: the
rules of the INT8 tile over an s4 weight at the values of its own keys, so
the keys and hooks of int4 change none of its plans. At its keys' defaults
its plans are those of the same calls of an s4 weight. How the core calls a
module: `matmul_native/README.md`.

## Planning

Its row of the family table (`native_q4_k_family_plan()` in `q4_k_plan.hpp`,
from INT8's `native_int8_tile_family_plan` of the INT4 kernels; a row after
the kernels', which `native_family_plan` of a problem whose `ggml` is
Q4_K selects), and these hooks (`q4_k_plan.cpp`):

| Hook | Step |
|---|---|
| `native_q4_k_fields` | `native_int8_s4_fields` at `q4_k_l1_pct` |
| `native_q4_k_model_plan` | `native_int8_s4_model_plan` at `cm_q4_k_min_m` |
| `native_q4_k_validate` | `native_int8_tile_misfit` with the message of the INT4 kernels |

The plan line is the INT4 kernels' row's (`wei=s4`).

## Keys

`q4_k_keys.hpp` (`native_q4_k_params_t`, `heuristic_params_t::q4_k`):
`q4_k_l1_pct` and `cm_q4_k_min_m`, of int4's rules and defaults. The INT4
tile also reads the INT8 tile's keys of every scheme, as for an s4 weight;
a tuning file scopes them to Q4_K with `dtype=q4_k`.

## Tests and fixture

The numerics of plain and x8 Q4_K weights, with their offsets against a
dequantization of the GGML blocks in
`gtests/matmul_native/test_native_brgemm_ggml.cpp`, the docs of its keys in
`families/native_q4_k_key_docs.hpp`, its keys in
`NativeConfigSchema.FamilyKeys*` (`test_native_family_keys.cpp`). The
tuner's module `tools/native_brgemm_tuning/plan/families/ggml/q4_k.py`
(`BUILDS_ON` int8), its tests `tests/families/ggml/test_q4_k.py` and its fixture
`fixtures/plan_check_q4_k.json`, of the GGML draw.
