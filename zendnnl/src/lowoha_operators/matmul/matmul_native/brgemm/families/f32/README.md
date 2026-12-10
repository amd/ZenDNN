# `families/f32/`: the FP32 module

The calls over an f32 weight and an f32 source, on the FP32 kernels
(`brgemm/kernel/fp32/`, the M = 1 kernels in
`kernel/gemv/native_gemv_float.cpp`). The weight's format is its module in
`formats/f32/`. How the core calls a module, and the recipe of an
optimization: `matmul_native/README.md`.

## Planning, keys, cost terms and plan fields

Its row of the family table (`native_f32_family_plan()` in `f32_plan.hpp`)
is the core's row of rows calls (`native_rows_family_plan`) with the
reasons of an FP32 plan's validation: the core's steps, `tall_cols` of
`kNativeMaxCallCols`, alias rows and the core's `native_rows_plan_line_pass`
(`kc=`); it has no hook, no key table and no plan field of its own, and no
planning TU. The cost model does not price an FP32 plan: the rules' plan
is the built-in one.

## Execution

`f32_exec.hpp`: `native_f32_prepare`, once per call (the
source rows, then the kernels and the destination, with the kernels of 16
columns where the kernels write the destination themselves);
`native_block_traits<native_route_t::f32>`, which `route_block` reads at
compile time, with `tail_from_sums`: the last tile of a weight of padded
columns, of such a call in one K pass, is stored from its sums with no
epilogue; `native_f32_gemv_kernel` (the M = 1 kernel of the call's
blocks, which the core's GEMV driver runs).

## Machine conditions

None of its own.

## Tests and fixture

`gtests/matmul_native/test_native_brgemm_fp32.cpp`. The tuner's module
`tools/native_brgemm_tuning/plan/families/f32.py` (its row), its tests
`tests/families/test_f32.py` and its fixture `fixtures/plan_check_f32.json`.
