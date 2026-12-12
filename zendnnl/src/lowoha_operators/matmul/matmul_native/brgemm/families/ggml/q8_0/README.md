# `families/ggml/q8_0/`: the Q8_0 module

The calls over a GGML Q8_0 weight that the unpack normalized
(`lowoha_operators/matmul/ggml_weight_unpack.cpp`) and marked
(`pack_format::ggml_type`, `kGgmlTypeQ8_0`): an s8 weight with bf16 weight
scales per group of 32 along K, on the INT8 tile and the INT8 kernels, as
the calls of the s8 format (`families/int8/`). A dense Q8_0 call goes to the
default route, as before; the family plans the marked calls that reach the
native BRGEMM. The GGML format is its module in `formats/ggml/q8_0/` over the
storage format `formats/s8/`. It builds on the INT8 module. How the core
calls a module: `matmul_native/README.md`.

## Planning

Its row of the family table (`native_q8_0_family_plan()` in
`q8_0_plan.hpp`): the INT8 row's hooks, a row after the kernels' that
`native_family_plan` of a problem whose `ggml` is Q8_0 selects. Its plans
are those of the same calls of an s8 weight: per group, but per channel for
a weight of one block (K 32), whose `{1, N}` weight scales
`decide_int8_call` takes as per channel (a tuning file's `int8_scheme`
matches it so). The plan line is the INT8 kernels' row's.

## Keys

None yet: its calls read the INT8 module's keys, which a tuning file scopes
to Q8_0 with `dtype=q8_0`. Keys of its own go in a `q8_0_keys.hpp` with the
prefix `q8_0_` (`matmul_native/README.md`, The keys).

## Tests and fixture

The numerics of a marked Q8_0 weight against a dequantization of the GGML
blocks in `gtests/matmul_native/test_native_brgemm_ggml.cpp`. The tuner's
module `tools/native_brgemm_tuning/plan/families/ggml/q8_0.py` (`BUILDS_ON`
int8), its tests `tests/families/ggml/test_q8_0.py` and its fixture
`fixtures/plan_check_q8_0.json`, of the GGML draw.
