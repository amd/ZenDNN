# Native convolution tuner

Offline tuner of the native direct convolution (`ZENDNNL_CONV_ALGO=native`). It times
`ZENDNNL_CONV_NATIVE_CONFIG` candidates against the built-in plan and writes the
`ZENDNNL_CONV_NATIVE_TUNING_FILE`: a JSON file of format `zendnnl-native-conv-tuning`, version 2,
whose entries match a convolution by its shape, types and threads and set plan fields, and which
applies only on the CPUs its `hardware` block holds on.

Requirements: Python 3.8 or newer, standard library only.

## Layout

| File | Role |
|---|---|
| `schema.py` | Loads the planner's schema (`conv_native_tuning_schema`): config keys and their values, match keys, the fields of the `[CONV.NATIVE]` line, the family and route tables (`families`, `routes`: the names a call has of `family`, `src` and `dst`, and each family's types, instruction set, engine and widest tile), the formats and the kernels' caps (`formats`, `kernels`), the machine's cache sizes. Reads the output of the `ConvNativeTuning.SchemaDump` gtest (between `BEGIN NATIVE CONV TUNING SCHEMA` and `END NATIVE CONV TUNING SCHEMA`), else `fixtures/schema_dump.json`. |
| `families/` | A module per family of the planner (`bf16.py`, `int8.py`, the library's `conv_native/families/<type>/`): the benchdnn types whose calls the family runs and the tiles the search tries for it. The core takes a family's facts from its module only (`MODULES`); a test holds the modules to the schema's families, and another that a module's tiles change no candidate of another family. |
| `problems.py` | Problems: the lines of a benchdnn `--op=conv` input file (pads per side, dilation and groups among them, `benchdnn/doc/conv.md`), and the match of each (every match key). |
| `candidates.py` | The candidate space of a problem (modes, staging, tile shapes, threads across output channels, loop order, runs per row, rows per item) and its deterministic sample: the single-key changes of the built-in plan first, then combinations. |
| `backends/benchdnn.py` | benchdnn as the timer: one run times every problem of a list under one tuning file, each problem under its own entry; plan lines untimed (`CONV_BENCH_PLAN_ONLY=1`). |
| `search.py` | Rounds of candidates against the heuristic (round k: every problem under its k-th candidate, one run), then the confirmation of each winner in alternating runs. |
| `export.py` | The tuning file of the winners, its check against the schema (the names of a match from the schema's families and routes), merging. |
| `ab.py` | A/B of a tuning file against the heuristic: alternating runs, per-problem medians, totals weighted by each problem's count (the `x<count>` suffix of its name). |
| `gate.py`, `gate_corpus.txt` | Gates of a change, one build against another: `plans`, every line's native plan (or why native declined it) the same over ResNet50's convolutions and the corpus (lines of the heuristic's paths: gemm and rows, staged or not, tiles of 32 and 64 columns, the stem's fold, tiles outer, threads across output channels, row groups and chunks; pads per side, dilation, output types, declined calls) at 1, 5, 16, 32 and 64 threads, under the heuristic and under overrides of the paths it never takes on them (`mode=flat`, `kernel=per_tap`, a narrower tile); `objects`, the conv and pooling objects of the archive the same but those listed (`native_brgemm_tuning/ab/ab.py objects`). |
| `tune.py` | Command line. |
| `tunings/` | Tuning files of ResNet50's convolutions, named by the machine type they hold on: `l3_domain_8_cores_32mib.json`, at 32 threads, on L3 domains of 8 cores and 32 MiB (L2 1 MiB, L1d 48 KiB), as `native_brgemm_tuning`'s file of that name; `l3_domain_32_cores_128mib.json`, at 64 threads, on L3 domains of 32 cores and 128 MiB (L2 1 MiB, L1d 48 KiB). |
| `tests/` | Host tests (no binaries): `python3 -m unittest discover -s tools/native_conv_tuning/tests -t tools` from the repository, or `python3 -m unittest native_conv_tuning.tests.test_tool` from `tools/`. |

## Use

```
# the schema of a build (refresh the fixture after a change of the planner's keys or of its family,
# route, format or kernel tables, keeping its example machine's values; a key a machine block gains
# takes this machine's value, which the command names)
python3 tune.py schema --gtests build/install/gtests/gtests --machine-of fixtures/schema_dump.json \
    --out fixtures/schema_dump.json
# the heuristic's plans
python3 tune.py plan --bench build/install/benchdnn/bin/benchdnn \
    --problems ../../benchdnn/input/conv/resnet50_int8.txt --threads 32
# tune, then check the file against the heuristic
python3 tune.py run --bench BENCH --gtests GTESTS --problems P1 --problems P2 --threads 32 \
    --rounds 24 --out tunings/<machine>.json
python3 tune.py ab --bench BENCH --problems P1 --threads 32 --tuning tunings/<machine>.json
# a change against its base: plans, then objects (BUILD: the directory of zendnnl/src)
python3 tune.py plans --bench-a BASE/install/benchdnn/bin/benchdnn \
    --bench-b HEAD/install/benchdnn/bin/benchdnn
python3 tune.py objects BASE HEAD --list conv_native_planner.cpp.o
```

A change that must move no plan passes `plans` (exit status 0; 1 when a plan differs or a line
of the inputs has no plan line in a build, 4 when neither build plans a line, each declined or
none printed, 3 when a benchdnn run fails, 2 for a bad command line or an input line of its own
threads, which the thread counts would not reach; each line of a name compared, a name the
inputs repeat as `name#2`, `name#3` after its first); a change that must move no code passes `objects`, and one that moves the code
of some objects lists them, each then compared function by function. Every benchdnn run of the
tool sets the planner's inputs itself: the caller's `ZENDNNL_CONV_NATIVE_CONFIG`,
`ZENDNNL_CONV_NATIVE_TUNING_FILE`, `ZENDNNL_CONV_NATIVE_UARCH` and `ZENDNNL_MATMUL_NATIVE_UARCH`
are not passed on, so plans and timings are of the default machine terms.

`ab` plans the problems under the file first, printing the planner's lines about it, and times
nothing (exit status 4) when no plan comes of it: the planner ignored the file (another machine's
block, a header it refuses) or no entry matches at `--threads`; a problem no entry covers is
marked. `check` reads a file as the planner's loader does, and names what it would ignore: the
file (not a regular file, larger than 64 MiB, nested deeper than 128 levels counting the root, of
more than 2^21 values, or a format, version or `entries` it refuses), the entries past the first
65536, an entry (not an object, no config string, a
match that is not an object or holds an unknown key, a value of the other kind or a name no call
has, a config that sets no key) or a clause (a value its `strtoll` does not read, out of range,
or an `oc_threads` that does not divide a thread count the entry matches).
The problems are read as benchdnn reads its lines; a line of `f32`, which the native convolution
has no kernels of, is skipped with a note, and a line whose own threads are not `--threads` (or
0) is refused.

Run on the machine the file is for, all of its cores at the thread count the file names (the
planner matches `threads`; `--threads` defaults to the CPUs this process may run on), nothing else
running; the timed runs pin their threads (`OMP_PROC_BIND=close OMP_PLACES=cores` unless the
environment sets them). Each problem's best candidate must beat the heuristic by `--min-gain` (3%)
in the search and again in `--confirm-runs` alternating runs to be kept. A file is used by setting
`ZENDNNL_CONV_NATIVE_TUNING_FILE`; `ZENDNNL_CONV_NATIVE_CONFIG` overrides its entries key by key.
An entry's numeric match values may be an integer, a list of them or a `{"min", "max"}` object
(`run` writes integers, and each entry's problem as its `id`), and its config may set the
heuristic's constants (`units_per_thread`, `stage_max_ow`, `tiles_outer_kib`, `grid_gain_pct`,
`chunk_src_kib`) beside the plan fields; the cost model's machine terms are
`ZENDNNL_CONV_NATIVE_UARCH`'s (`docs/runtime_env.md`; the schema's `uarch_keys`, and the accel
engine's `uarch_accel_keys`).

The `hardware` block takes the native BRGEMM's keys and rule (`native_brgemm_tuning`): each key is
a field of the CPU (`vendor`, `family`, `model`, `stepping`, `isa`, `l1d_kib`, `l2_kib`, `l3_kib`,
`l3_cores`, `smt`, `l3_threads`, `cores`, `logical_cpus`); `vendor` is a string or a list of them,
`isa` the features the CPU must all have, a number a value, a list of values or `{"min", "max"}`.
The planner ignores a file whose block does not hold on the CPU (with a warning naming the first
key that fails), and one whose block it cannot read; a file without a block applies everywhere.
`run` writes the block from the schema dump of `--gtests` (or `--schema`) run on that machine (its
`hw_match`): by default the core and the caches of its L3 domain (`vendor`, `family`, `model`,
`isa`, `l1d_kib`, `l2_kib`, `l3_kib`, `l3_cores`), other keys with `--hw-keys`, no block with
`--hw-match none`; it refuses to write one from the fixture, another machine's dump. A file for
the repository takes the keys of the L3 domain class only (`--hw-keys
isa,l1d_kib,l2_kib,l3_kib,l3_cores`), as the committed ones do: a CPU's family and model can name
a part that is not public. `merge`
refuses files of different blocks. A version 1 file, whose block is not checked, is still read.

Nothing measured is committed (as for `native_brgemm_tuning` and `op_perf_utility`): the schema
fixture describes an example machine (vendor `ExampleVendor`, L3 domains of 8 cores and 32 MiB,
L2 1 MiB, L1d 48 KiB), not the one its dump was made on, and a tuning file records the match and
the settings of each entry, never a measured number: no time and no gain (`check` refuses an
entry of other keys; `run` prints them). A schema dump of a lab machine stays in its run
directory.
