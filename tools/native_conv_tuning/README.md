# Native convolution tuner

Offline tuner of the native direct convolution (`ZENDNNL_CONV_ALGO=native`). It times
`ZENDNNL_CONV_NATIVE_CONFIG` candidates against the built-in plan and writes the
`ZENDNNL_CONV_NATIVE_TUNING_FILE`: a JSON file of format `zendnnl-native-conv-tuning`, version 1,
whose entries match a convolution by its shape, types and threads and set plan fields.

Requirements: Python 3.8 or newer, standard library only.

## Layout

| File | Role |
|---|---|
| `schema.py` | Loads the planner's schema (`conv_native_tuning_schema`): config keys and their values, match keys, the fields of the `[CONV.NATIVE]` line, the machine's cache sizes. Reads the output of the `ConvNativeTuning.SchemaDump` gtest (between `BEGIN NATIVE CONV TUNING SCHEMA` and `END NATIVE CONV TUNING SCHEMA`), else `fixtures/schema_dump.json`. |
| `problems.py` | Problems: the lines of a benchdnn `--op=conv` input file, and the match of each (every match key). |
| `candidates.py` | The candidate space of a problem (modes, staging, tile shapes, threads across output channels, loop order, runs per row, rows per item) and its deterministic sample: the single-key changes of the built-in plan first, then combinations. |
| `backends/benchdnn.py` | benchdnn as the timer: one run times every problem of a list under one tuning file, each problem under its own entry; plan lines untimed (`CONV_BENCH_PLAN_ONLY=1`). |
| `search.py` | Rounds of candidates against the heuristic (round k: every problem under its k-th candidate, one run), then the confirmation of each winner in alternating runs. |
| `export.py` | The tuning file of the winners, its check against the schema, merging. |
| `ab.py` | A/B of a tuning file against the heuristic: alternating runs, per-problem medians, totals weighted by each problem's count (the `x<count>` suffix of its name). |
| `tune.py` | Command line. |
| `tunings/` | Tuning files of ResNet50's convolutions, one per machine type and thread count. |
| `tests/` | Host tests (no binaries): `python3 -m unittest native_conv_tuning.tests.test_tool` from `tools/`. |

## Use

```
# the schema of a build (refresh the fixture after a change of the planner's keys)
python3 tune.py schema --gtests build/install/gtests/gtests --out fixtures/schema_dump.json
# the heuristic's plans
python3 tune.py plan --bench build/install/benchdnn/bin/benchdnn \
    --problems ../../benchdnn/input/conv/resnet50_int8.txt --threads 32
# tune, then check the file against the heuristic
python3 tune.py run --bench BENCH --gtests GTESTS --problems P1 --problems P2 --threads 32 \
    --rounds 24 --out tunings/<machine>.json
python3 tune.py ab --bench BENCH --problems P1 --threads 32 --tuning tunings/<machine>.json
```

Run on the machine the file is for, all of its cores at the thread count the file names (the
planner matches `threads`), nothing else running. The file's `hardware` block, the machine's
caches, is informational: `run` writes it from the schema dump of `--gtests` (or `--schema`) run on
that machine, and leaves it empty without one; the fixture's is another machine's. Each problem's best candidate must beat the
heuristic by `--min-gain` (3%) in the search and again in `--confirm-runs` alternating runs to be
kept. A file is used by setting `ZENDNNL_CONV_NATIVE_TUNING_FILE`; `ZENDNNL_CONV_NATIVE_CONFIG`
overrides it.
