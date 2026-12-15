# `families/f16/`: the F16 module

The calls over an f16 weight and an f16 source, on one of two kernel
families (`brgemm/kernel/f16/`): F16, whose source rows the call widens to
f32, and F16_PH, over the f16 source rows, where the build and the kernel
registry have them (`native_problem_t::route` takes F16_PH then, else F16).
The M = 1 kernels are in `kernel/gemv/native_gemv_float.cpp` (F16) and
`kernel/gemv/native_gemv_f16_ph.cpp` (F16_PH). The weight's format is its
module in `formats/f16/`. How the core calls a module, and the recipe of an
optimization: `matmul_native/README.md`.

## Planning

Two rows of the family table (`native_f16_family_plan()`,
`native_f16_ph_family_plan()` in `f16_plan.hpp`, from the core's
`native_rows_family_plan`), both with the float families' `tall_cols`;
F16_PH with alias rows. The hooks (`f16_plan.hpp`, `f16_plan.cpp`,
`f16_ph_plan.cpp`):

| Hook | Row | Step |
|---|---|---|
| `native_f16_ph_tile_cols` | f16_ph | the widest tile: 32 columns, or 64 where N is whole slabs and the row rule allows it; a 64-column tile shares each source broadcast across two packed blocks |
| `native_f16_ph_gemv_kernels` | f16_ph | whether the build has the F16_PH M = 1 kernels |
| `native_f16_plan_line_pass` | both | the plan-line fields `kc=` and `kernels=` (`f16` or `f16_ph`) |

The K passes of an F16_PH plan are whole blocks of the kernels' f16
accumulation, a step of the core (the family's `k_block`).

## Keys

`f16_keys.hpp` (`native_f16_params_t`, `heuristic_params_t::f16`):
`f16_wide_min_m`, read by the F16_PH plans only. The default `0` allows a
64-column tile when at least 8 rows fit in one kernel call (up to 12 with
default call rows), at exactly 32 rows, and from 192 rows. In the first two
cases the call's original N must be a multiple of 64, there must be at least
two such tiles per requested thread, and the busiest worker retained by
`min_tiles_per_thread` must get at most 125% of the average number of tiles.
The tiles counted are the plan's row blocks times its column tiles (one row
block at the default settings, where a decode or 32-row call is one block).
A positive value is a single lower bound for all row counts. The planner can
still narrow tiles for the team.

## Cost terms and plan fields

The core's rows terms (`native_rows_tile_terms`); no plan field of its
own.

## Execution

`f16_exec.hpp`: `native_f16_prepare`, once per call (the kernels and the
destination, then the source rows widened to f32 once for the call into a
buffer of a pool, rows K apart, or K + 16 where K floats are a multiple of
4 KiB; the widening, the pool and its lease are in `f16_exec.cpp`,
declared in `f16_sources.hpp`, which the release of the weight caches and
the tests include), and
`native_f16_ph_prepare` (the source rows as the call holds them, the
kernels and the destination); `native_block_traits` of `native_route_t::f16`
and of `native_route_t::f16_ph` (a call of 64 columns reads its second 32
columns from the next pack block, or in a paired tile from the up block);
`native_f16_gemv_kernel` and `native_f16_ph_gemv_kernel` (the M = 1 kernels
of the call's blocks, which the core's GEMV driver runs).

## Machine conditions

None of its own: the kernel registry gives F16_PH.

## Tests and fixture

`gtests/matmul_native/test_native_brgemm_f16.cpp` (the F16_PH kernel tests
skip without the kernels), the doc of its key in
`gtests/matmul_native/families/native_f16_key_docs.hpp`, its key in
`NativeConfigSchema.FamilyKeys*`
(`test_native_family_keys.cpp`, which checks its plans only with F16_PH
kernels). The tuner's module `tools/native_brgemm_tuning/plan/families/f16.py`,
its tests `tests/families/test_f16.py` and its fixture
`fixtures/plan_check_f16.json`: the set `main` holds plans of the F16_PH
kernels, the set `nb` plans of the F16 kernels.
