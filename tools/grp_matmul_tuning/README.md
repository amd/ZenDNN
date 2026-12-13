# Group matmul ALGO 4 tuner (v1)

Offline tuner of group matmul's N-tile flat parallel executor for MoE layers
(`ZENDNNL_GRP_MATMUL_ALGO=4`). It times candidate settings
(`ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG` clauses) against the built-in
settings with `moe_replay` on the CI's MoE shapes and routings, keeps only gains
beyond the noise, confirms them, and writes the tuning file the library loads from
`ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_TUNING_FILE` (format
`zendnnl-grp-matmul-ntile-flat-parallel-tuning`, version 1), plus the equivalent
config string. No setting changes output bits (they move work between threads and
units), so every candidate's output hash must equal the built-in run's.

Python 3.8 or newer, standard library only. The pod side is bash and the driver.

## Layout

| File | Role |
|---|---|
| `tune.py` | Command line (below). |
| `settings.py` | The library's settings table (`kSettings`): scope, range, built-in value, phases and dtypes that read each; value text as the library writes it (`%lld`, `%g`, choice names). |
| `config.py` | The config grammar: clauses `[filters:]key=value,...` joined by `;`, the library's reasons for dropping a bad clause, and first-match resolution per setting (call settings per call, plan settings per dtype and API, limits). |
| `problems.py` | The corpus: CI's MoE models (shapes checked against the HF cache), profiled routings, the problem list. |
| `space.py` | A problem's candidates (the grid), and the clauses that apply a candidate to its calls. |
| `planlog.py` | The `[GRP_MATMUL.NTILE_FLAT_PARALLEL.PLAN]` line, the plan signature, whether a candidate applied. |
| `session.py` | Session scripts and manifests; `collect` of their outputs into records. |
| `campaign.py` | The workdir. |
| `results.py` | The results store (JSONL, appended only) and the statistics. |
| `search.py` | The v1 search: grid, pairs, cross. |
| `export.py` | Winners, confirmation, the tuning file, its validation and first-match resolution, as the library's loader reads it. |
| `backends/synthetic.py` | A fake `moe_replay` with a planted cost model, for host tests and dry runs. |
| `tests/` | Host unit tests (no pod, no library build). |
| `replay/` | `moe_replay`, the routed MoE driver every session runs (its own README). |
| `plan_dump/` | Plan lines for given calls, without timing anything. |

## Quick start: a synthetic campaign on any host

The synthetic driver takes `moe_replay`'s arguments and environment and prints its
lines, so every step below is the pod workflow with the cluster swapped out. From
the repository root (about a minute):

```bash
W=/tmp/gmt_demo T=tools/grp_matmul_tuning/tune.py
python3 $T problems -w $W --threads 32 --models granite_h_tiny --dtypes s8 \
    --replay "python3 $PWD/tools/grp_matmul_tuning/backends/synthetic.py"
python3 $T space -w $W --problem granite_h_tiny.s8.decode.bs8
while python3 $T search -w $W | tee $W/search.out && grep -q "^round" $W/search.out; do
    for s in $W/sessions/r*/run.sh; do [ -e "$(dirname $s)/done" ] || bash $s > /dev/null; done
    python3 $T collect -w $W
done
python3 $T status -w $W
python3 $T confirm -w $W
for s in $W/sessions/c*/run.sh; do bash $s > /dev/null; done
python3 $T collect -w $W
python3 $T export -w $W
python3 $T check $W/tuning.json -w $W
```

It finds the synthetic model's planted optima (3 decode units per thread for 64
experts with `cost_wei_mult=32`, `prompt_units=12`, `l2_frac=0.65` for s8) and
writes five entries: one per tokens range of each phase (decode at 8 and 32
tokens, prompt at 512 and 2048) and s8's plan entry. Its numbers mean nothing
about any machine.

## A campaign on a pod

1. **Problems.** `--threads` is the team every run takes (`OMP_NUM_THREADS`, the
   driver's `--threads`); entries match it (`--no-match-threads` drops that). A
   class timed at several token counts takes an entry per tokens range
   (`--no-token-ranges` keeps one for every count; see Winners).
   ```bash
   python3 tools/grp_matmul_tuning/tune.py problems -w $W --threads 32 \
       --dtypes bf16,s8,s4 --batches 8,32 --replay /path/to/moe_replay [--verify-hf]
   ```
   Models (`--models`, default all): `qwen3_6`, `qwen3_30b`, `mixtral`, `gpt_oss`,
   `gemma4` (benchdnn profiled routings of `benchdnn/input/grp_matmul/moe_fused`,
   the int8 folder for s8 and s4, the bf16 folder for bf16 and f16; both hold
   the same routings), `granite_h_small`, `granite_h_tiny`, `lfm2_5` (`zipf:1.0`).
   Decode problems take tokens = batch; prompt problems the profiled prompt
   file's tokens (897 at bs8, 3969 at bs32), else 512 (bs8) and 2048 (bs32).
   A zipf problem's pass calls 8 routing draws (`--routings`, the driver's
   `--routings`; its default is 1).
   gemma4 has no bs32 files: it falls back to zipf. s4 (group 128, `--group`)
   skips gpt-oss (hidden 2880) and gemma4 (intermediate 704). f16 runs on Venice
   only: add it with `--dtypes bf16,f16,s8,s4` there. `--verify-hf [DIR]` compares
   the model table with `config.json` in the HF cache (`text_config` when nested).
   Each problem has a `weight` (1) in `problems.jsonl`: its share in a class's
   geomean. Results are kept per problem definition: `problems` refuses to
   redefine a problem that already has results (another team, routing, group,
   ...) unless `--force`, and the results of the old definition are then left out.
2. **Search.** Each call writes the next round's candidates (`rounds/rNNN.json`)
   and one session per group of problems of one dtype, shape and team:
   ```bash
   python3 tools/grp_matmul_tuning/tune.py search -w $W [--repeats 3] [--settings units,share_chunks,...]
   ```
   It refuses while sessions are not collected (`--force` plans anyway).
3. **Run** each printed `sessions/<id>/run.sh` on the pod, one at a time on the
   cores the campaign is tuned for (for example inside a booked Turin pod:
   `bash $W/sessions/r001_s8_qwen3_30b/run.sh`). The workdir must be visible from
   the pod (NFS); `GMT_REPLAY="<command>"` replaces the driver path baked into the
   script.
4. **Collect** the finished sessions into `results.jsonl`:
   `tune.py collect -w $W` (`--partial` reads a session that was cut off and closes it).
5. Repeat 2 to 4 until `search` says nothing is left (grid, then pairs, then cross),
   then `tune.py status -w $W [--problem PID | --all]`. Status also prints the
   library's view of the machine from the probes' logs (caches, L3 domain, dot
   rates) and the hardware facts a tuning file is matched against, which step 7
   derives the file's hardware block from.
6. **Confirm**: `tune.py confirm -w $W` writes sessions that time each problem's
   winners alone with the built-in settings, 6 repeats (`--repeats`); run and
   collect them.
7. **Export**:
   ```bash
   python3 tools/grp_matmul_tuning/tune.py export -w $W -o tuning.json [--hw l3_cores=8|12]
   ```
   It writes `tuning.json` and `tuning.env` (the same settings as one config string).
   The hardware block is built of the hardware facts the library printed in
   the probes (`l1d_kib`, `l2_kib`, `l3_kib`, `l3_cores` and every ISA the machine
   has; `cores`, the process's CPU set, is left out as it depends on how a process
   is pinned). `--hw FIELD=VALUE` replaces a derived item (`a|b` any of several,
   `lo-hi` a range, either end open; `isa=a+b` the ISAs the machine must all have,
   as the library requires every ISA listed) and must hold on the probes' machine.
   A winner is exported once its confirmation passes; a dtype's plan entry also
   needs each class entry of the dtype to pass together with it, and not to cost
   the class beyond the noise against the class winner alone, as the file applies
   both to the calls they share. Entries match the API the driver times (`api:
   routed`; `problems --api` takes only `routed` until a grouped replay exists).
   What is not exported is listed
   with the reason, in the output and under `meta.not_exported`; `meta` also keeps
   the probes' machine facts, the driver builds of the search and confirm sessions
   (export warns when they ran more than one; an A/B round's two builds do not
   count) and the OpenMP binding and preload libraries they ran with (export
   refuses sessions that bound OpenMP differently). Without hardware facts in the probes, export
   needs `--hw` items or `--any-hardware`.
8. **Check**: `tune.py check tuning.json -w $W` validates the file as the library's
   loader reads it and prints the entries each problem's calls take.

`tune.py session -w $W --problem PID --config units=3 --config units=3,share_chunks=8`
writes an ad-hoc session (an A/B of given settings).

## How a session runs

- **One process per run.** The library reads its config once per process, so the
  built-in settings and every candidate run as separate `moe_replay` processes.
  Each run unsets every `ZENDNNL_*` variable of the caller, then exports
  `ZENDNNL_GRP_MATMUL_ALGO=4`, `OMP_NUM_THREADS=<threads>`, the OpenMP binding,
  the candidate's `ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG` (none for the
  built-in run) and any `--env KEY=VALUE` of the campaign. The binding is
  vLLM's (`--omp iomp`, which `--omp auto`, the default, picks when the preload
  holds libiomp5; without `--preload` the campaign takes vLLM's, tcmalloc and
  `$CONDA_PREFIX/lib/libiomp5.so`, as the host has them) or libgomp's
  `OMP_PROC_BIND=close OMP_PLACES=cores` (`--omp gomp`). Under vLLM's the
  preloaded libiomp5 serves the driver's OpenMP, pinned by
  `KMP_AFFINITY=granularity=fine,explicit,proclist=[...]` over the first `threads`
  CPUs of the run's CPU set, `KMP_BLOCKTIME=5`, `KMP_TPAUSE=0`, and without
  libgomp's variables (unset, should the caller export them), which would pin
  every libiomp5 thread to one CPU. The host that runs a session decides: the
  preload keeps the libraries that host has (a bare name is left to the loader);
  a list the campaign found rather than was given takes that host's tcmalloc and
  `$CONDA_PREFIX/lib/libiomp5.so` where it lacks them (a list found without
  libiomp5 is not kept in the campaign, but found again); and without libiomp5
  `--omp auto` binds as libgomp does, with a warning, while `--omp iomp` does
  not run. A run does not inherit the caller's `LD_PRELOAD`: it preloads the
  session's libraries under vLLM's binding and none under libgomp's. Tune with
  the binding production uses: settings trade scheduling and synchronization
  costs, which the runtime changes. A run's every thread stays on those CPUs
  (`taskset`), so its memory is local, and the session refuses CPUs on more than
  one NUMA node, or a host without `taskset` (`GMT_ALLOW_NUMA_SPAN=1` runs it
  anyway). The script logs the host, its CPU set, the CPUs and NUMA
  node the runs use and `nproc` (with a warning when the team is larger), and keeps the driver's sha256
  in `driver.txt` and the binding and preload libraries its host gave the runs
  in `omp.txt`, which collect puts in the records. A run is stopped after
  `GMT_RUN_TIMEOUT` seconds (1800) and counts as failed.
- **Probes first.** One run per problem and slot at `ZENDNNL_API_LOG_LEVEL=4` with
  `--layers 1 --iters 1 --warmup 0 --check 1` (an A/B's with the timed runs'
  layers, as two builds may differ on any layer's weights); its plan lines go to
  `probe/<pid>.<slot>.plan`, its signature to `.sig`. A probe without a
  well-formed `CHECK` hash fails: its output bits were not checked.
- **Then the timed runs** (`--layers auto --iters auto --warmup auto --check 0`,
  kept in the campaign): `auto` layers are enough (4 to 64) that a routing's
  calls over them read three times the team's L3 in expert weights before a
  layer's weights come again, as serving reads them cold. A call's experts are
  the fewest of a profiled file's medoids, else those its tokens reach by the
  synthetic routing's popularity, at least topk; fewer than 4 layers when what
  a layer holds in a run is big enough that 4 pass 48 GiB, and a problem one
  layer of which passes it is refused. A layer holds its weights and the
  library's packs of them and, for s4, per group of rows and column, the
  driver's scales, the packs' and their compensation (4 bytes each), and 5% more
  (`session.resident_expert_bytes`). The team's L3 is fixed in the campaign,
  `l3_bytes`, at its first sessions: `--l3-mib`, else the probes' hardware facts
  if a round ran, else 256 MiB (a new campaign's first sessions have no probes:
  give `--l3-mib` for a team of more L3, such as 32 threads of Genoa-X, 384 MiB),
  so every round times as many layers. A pass calls
  every routing on every layer, so `auto` passes are per
  problem: enough for 20000 calls (decode) or 2000 (prompt, whose calls are 10
  to 100 times longer), 3 to 30, after warm-up passes of 2000 calls, 1 to 3. A
  profiled decode problem of 200 medoids on 64 layers then runs 3 passes (about
  35 s with its warm-up for Qwen3.6 int4 at bs8 on Turin, where 30 passes took
  4.5 minutes) and a zipf one of 8 draws 30; the
  noise a candidate is judged by is the spread between runs, which the repeats
  give. Per repeat and problem, the built-in run, the candidates (in
  reverse on odd repeats) and the built-in run again, as
  `native_brgemm_tuning/backends/jobs.py` orders them.
- **Twins are timed once.** A candidate whose probe gives the plan signature of
  an earlier slot of its problem (the built-in one included) is not timed
  (`same.txt`); collect gives it that slot's result. Only a probe that succeeded
  and printed its output hash stands for later slots, and a twin counts as
  measured only once its slot has a timed result in the session. The signature
  is every call's queue fields (`units n13 runs sweep chunk13 chunk2 order shared
  share_chunks`, in call order) plus the settings that change the work without
  changing them: `cost_wei_mult`, the plan settings and the phase's unit target
  (`units` or `prompt_units`: two targets can give queues of the same counts)
  always, `heavy_light` when a call sweeps, `share_min_steps` when one shares.
  `--no-dedup` times every candidate. `planlog.signature` and the script's awk compute the same text (a
  test runs both).
- **Outputs.** `out/<run>.txt` (stdout and stderr) and `out/<run>.rc`, `probe/`,
  `same.txt`, `session.log` (the script's own output), `done` at the end. A
  session that ran refuses to run again (`GMT_FORCE=1` reruns it until it is
  collected).

## Candidates and their clauses

A problem searches the call settings its phase's calls read and the plan settings
of its dtype, each changed alone from the built-in value over:

| Setting | Scope | Phase | Grid (built-in) |
|---|---|---|---|
| `units` | call | decode | 1 3 4 6 (2) |
| `unit_order` | call | decode | queue own (auto) |
| `share_mib` | call | decode | 0 1 16 (4) |
| `share_chunks` | call | decode | 1 2 8 16 (4) |
| `share_min_steps` | call | decode | 1 4 (2) |
| `prompt_units` | call | prompt | 3 4 8 12 (6) |
| `sweep_rows` | call | prompt | 32 128 (64) |
| `heavy_light` | call | prompt | off (on) |
| `chunk_rows` | call | prompt | 16 32 128 (64) |
| `cost_wei_mult` | call | both | 4 8 32 64 (16) |
| `l2_frac` | plan | both | 0.5 0.65 0.95 (auto = 0.8) |
| `subtile_rows` | plan | both | 8 32 (16) |
| `u8_src` | plan | both, s8 only | off on (auto) |

A candidate runs as two clauses, because one bad setting drops a whole clause and
plan settings take no phase or shape filter (`act` counts as a shape filter):

```
phase=decode,dtype=s8,act=silu,e=128,topk=8,h=2048,i=768,threads=32:units=3,share_chunks=8;dtype=s8:l2_frac=0.65
```

The call clause's filters are the match its tuning entry would take, so the timed
calls are the calls the entry selects.

The search (`search.py`) runs in stages per problem: the grid; then pairwise
unions of the best value of its 3 best significant settings (`--top`), within one
scope; then **cross**: the candidates significant on another problem of its
tuning entry's class (call settings: same dtype, phase, shape and, unless entries
match any team, team; plan settings: same dtype, any team), so a class winner is
measured on every problem it applies
to. A candidate without a result (its runs failed, or its session had fewer than 2
good built-in runs to judge it by) is proposed again, twice at most
(`--max-attempts`); a round whose session's built-in probe failed, or that proposed
it for another definition of its problem (before `problems --force`), is no attempt.

## Statistics and decisions

As in `native_brgemm_tuning/results.py`: per session, ratio = median(candidate's
run medians) / median(the built-in runs' medians); noise = z * sqrt(rel_mad(built-in)^2
+ rel_mad(candidate)^2) with rel_mad = 1.4826 MAD / median and z = 2; a gain is
significant when 1 - ratio > max(min_gain, noise) in every session (min_gain 2%);
a candidate's ratio is the geomean over its sessions. `--min-gain` and `--z` are
campaign settings.

A probe's status decides whether its timings count:

| Status | Meaning | Judged |
|---|---|---|
| `applied` | every call shows `source=` with `env` and `cfg=` exactly the call settings the clauses give it; calls they do not select show neither | yes |
| `unverified` | plan settings only: they show on no plan line (applied when the queue fields differ from the built-in run's) | yes |
| `dropped` | a dropped-clause warning, or calls the clauses select show no `env` | no |
| `mismatch` | a call shows other settings, or a built-in run shows `env` | no |
| `no_log` | no plan line | no |
| `failed` | no output, an `ERROR` line or a non-zero exit | no |
| `bits_changed` | its `CHECK` hash differs from the built-in probe's | no |

**Winners** (`export.select_winners`): per tuning-entry class, the candidate of the
lowest weighted geomean ratio over the class's problems that was measured on all
of them, is significant on one at least, regresses beyond max(min_gain, noise) on
none and gains more than min_gain overall. Class entries take call settings only;
plan settings win per dtype over every problem of the dtype by the same rule. An
entry is judged on every problem its match holds for: a plan entry's on every team,
and with `--no-match-threads` a class entry's too. A class timed at several token
counts takes a winner per tokens range (`space.token_ranges`): the counts split at
their geometric midpoints, the first range from 1 and the last open above (decode
at 8 and 32 tokens: 1-16 and 17 up; prompt at 512 and 2048: 1-1024 and 1025 up),
each judged on its own problems, so no batch takes settings judged on another;
cross candidates stay within a range. A profiled problem of such a class reads
only its file's medoids of its range's tokens (a medoid's rows over topk), from a
copy `problems` writes under `$W/routings/`, as its calls of other token counts
take another range's entry (the notes say how many were left out; a medoid left
out takes its `# freq=N` line along). A copy is named by its content, so a
problem whose medoids change is a new definition, which `problems` refuses
where results exist (`--force`).
**Confirmation** times each problem's class winner, its dtype's plan winner and the
two together; export keeps a winner only when its confirmation passes the same
rule (`--unconfirmed` exports search winners); a plan winner is also dropped when
the two together fail that rule on a class's problems, or regress beyond the noise
against the class winner alone on one of them.

## A driver A/B

`tune.py ab -w W --driver-a CMD --driver-b CMD [--label-a main --label-b branch]
[--problem PID ...]` times two `moe_replay` builds against each other on the
campaign's problems, both at the built-in settings: each problem's session runs
driver A in the built-in slot and driver B in the next (`REPLAY_0` and
`REPLAY_1` in `run.sh`), probes first, then the timed runs interleaved as a
search session's, every run timed (the builds plan alike by design, so there are
no twins). The probes compare the two builds' output hashes: a B that writes
other bits is excluded (`bits_changed`). `collect` reads the sessions as usual,
and `tune.py ab-report -w W [--round N] [--json]` gives per problem B's time
over A's (below 1: B faster), its noise and the verdict (faster or slower beyond
the noise, or the same), then the problems' weighted geomean speedup of B over
A. The campaign's runs apply (the binding, one NUMA node, cold layers), so an
A/B measures a change as vLLM would run it; `driver.txt` keeps both builds'
sha256.

## The tuning file

```json
{"format": "zendnnl-grp-matmul-ntile-flat-parallel-tuning", "version": 1,
 "hardware": {"l2_kib": 1024, "l3_cores": 8, "isa": "avx512bf16"},
 "entries": [
  {"id": "s8.decode.e64.h1536.i512.k6.silu.t32.tok-16",
   "match": {"phase": "decode", "dtype": "s8", "act": "silu", "e": 64, "topk": 6, "h": 1536, "i": 512,
             "tokens": {"min": 1, "max": 16}, "threads": 32},
   "config": {"units": 3, "unit_order": "auto", "share_mib": 4.0, "share_chunks": 4, "share_min_steps": 2,
              "cost_wei_mult": 32.0}},
  {"id": "s8.plan", "match": {"dtype": "s8"}, "config": {"l2_frac": 0.65, "subtile_rows": 16, "u8_src": "auto"}}],
 "meta": {"tool": "grp_matmul_tuning", "entries": {"...": {"candidate": "units=3,cost_wei_mult=32", "ratio": 0.889,
          "confirmed": true, "problems": {"<pid>": {"ratio": 0.90, "noise": 0.02, "confirm_ratio": 0.91,
          "signature": "<16 hex>", "builtin_signature": "<16 hex>", "calls": 8}}}}}}
```

- A class entry pins every searched call setting of its phase at the winner's or
  the built-in value; a dtype entry every searched plan setting (`l2_frac` auto is
  written 0.8, which the library's budget equals: `l2_plan_bytes * 4 / 5`).
- A ranged entry's id ends in `.tok<lo>-<hi>`, an open end written as nothing
  (`.tok-16`, `.tok17-`); its match gives both bounds, as the loader reads a range
  only with both, the last range's up to 1073741823 (the largest count it reads).
- The library gives a call the settings of the first entry whose match holds,
  whole, and a layer the plan settings of the first entry without a phase or shape
  key that holds; the env config then overrides setting by setting. Dtype entries
  come after every class entry, so they never shadow one.
- `meta` holds each entry's measured and confirmed ratios per problem and the
  digests (sha256, 16 hex) of the winner's and the built-in run's plan
  signatures; `not_exported` the winners whose confirmation failed.
- `check` reads each entry as the loader does (`clause_value`, `entry_text`: a
  value or a two-sided integer range per match key, booleans as on and off, no
  process limits) and reports the library's reason for each entry it would drop,
  hardware values that never hold, and an entry an earlier one shadows.

## Tests

```bash
python3 -m unittest discover -s tools/grp_matmul_tuning/tests -t tools   # from the repository root
cd tools && python3 -m unittest discover -s grp_matmul_tuning/tests -t . # the same from tools/
```

Host only (no pod, no library build), about 12 s:
`test_config.py` (the table, value text, clause round trips and the library's drop
reasons, first-match resolution), `test_planlog.py` (plan lines with and without
the logger's prefix, signatures, verdicts), `test_stats.py` (ratios, noise,
significance, twins, exclusions, the store), `test_session.py` (run order,
`bash -n`, the awk signature against the Python one, bash and in-process runs of
one session giving identical files, a caller's `ZENDNNL_*` variables not reaching
a run), `test_collect.py` (`RESULT`/`CHECK`/`ERROR` lines, failed runs, changed
bits, dropped and mismatched settings through the synthetic driver's fault hooks),
`test_search.py`, `test_export.py` (winners, pinning, the file, its validation and
first-match resolution, profiled calls), `test_problems.py` (the corpus, profiled
files, the HF cache), `test_sync.py` (the settings table, filters, plan line and
tuning-file constants against this checkout's sources; with
`ZENDNNL_GRP_MATMUL_SCHEMA=<SchemaDump JSON or gtest log>` also against the
library's schema dump) and `test_e2e.py` (a synthetic campaign of 8 problems
through the CLI).

## Assumptions to check at integration

- **Driver build.** `moe_replay` must link a build of a tree whose ALGO 4 knows
  the config's filters (`act` among them) and prints the plan line. A driver
  linked against an older build makes every candidate `dropped` ("unknown
  filter 'act'") and every built-in run `no_log`: the session shows it at the
  first `collect`, and nothing is exported. A session whose built-in probe is not
  good counts for nothing (its probe verdicts and timings are left out, and its
  round is not an attempt), so `search` times its candidates again once the
  driver is fixed.
- **Driver.** `moe_replay` takes the arguments of its contract, echoes `--name` in
  its `CONFIG`, `RESULT`, `CHECK` and `ERROR` lines, exits non-zero after `ERROR`,
  prints `CHECK` with `--check 1` (a hash of all outputs, identical for one
  `--seed` across processes, a layer count and any settings), uses `--seed` for its
  routings and data, and its calls ask for `--threads` threads (the call clause and
  the entries match `threads`; a different team shows as `dropped`). For profiled
  routings `--tokens` gets the file's pass tokens (the driver ignores it), and
  `--routings` goes to zipf problems only.
- **API.** Entries match the routed API, the one the replay driver calls
  (`problems --api` takes only `routed` until a grouped replay exists); probes
  record the API the calls logged.
- **Plan line.** Its fields and `source=` (`builtin`, `env`, `file:<id>`,
  `file:<id>+env`) as `gmm_planner.cpp` prints them; probes run without a tuning
  file. Plan settings never show on it (`unverified`).
- **Signature.** The queue fields plus the extras above identify the work; the
  plan dump's unit hash would make that exact (v2).
- **Tuning file.** The reading above is the loader's in this checkout
  (`ntile_flat_parallel_config.cpp`); `test_sync.py` fails when the settings table,
  the filters, the plan line or the file's constants move.

## Before a file ships

v1 is ready for pilot campaigns (one or two models on a pod, to calibrate noise,
run time and the OpenMP binding); a file meant for a release also needs:

- **The production binding and cold weights**, the defaults (`--omp auto` with
  libiomp5 found, `--layers auto`): a campaign whose sessions logged `omp=gomp`
  or ran with a fixed `--layers` tuned under other conditions.
- **Token coverage**: a class's entries split its token counts into ranges, but
  the first and the last range reach every count below and above the batches
  timed (decode 8 and 32: bs1 takes bs8's winner, bs128 bs32's); time the
  batches production runs (decode 1 and 64, say) for entries of their own.
  Scoping by `max_rows` is v2.
- **Cost**: a grid round is about 26 candidates per problem, each timed
  `--repeats` times (a run of `auto` passes takes from seconds to about two
  minutes for the heaviest prompt problems); raise
  `GMT_RUN_TIMEOUT` for the heaviest prompt problems (a problem without results
  keeps its dtype's plan entry out).
- **A pod A/B and a model-level A/B** of the file against the built-in settings
  (`verify`, v2) before it is the default.

## v1 and v2

v1 is the measured loop above: a fixed grid of one-setting changes, same-scope
pairs of the best settings, cross candidates, confirmation, one entry per (dtype,
phase, shape class, tokens range) and per dtype. v2:

- a Python mirror of the planner (`plan_queue`), checked against `plan_dump/`'s
  plan lines and unit hashes, to compute signatures before any run (twins never
  reach a pod) and to explain winners;
- guided search with a surrogate of log(time / built-in) over problem and plan
  features, searches over `max_rows` ranges where one class's problems disagree,
  and one entry for adjacent tokens ranges that agree;
- learned rules: settings as functions of the shape (e, h, i, topk, tokens) that
  generalize to shapes not in the corpus, exported as range entries;
- `verify`: run a tuning file against the built-in settings on a pod and check
  each call's `source=file:<id>`, `cfg=` and signature against `meta`.
