#!/usr/bin/env python3
# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ******************************************************************************
"""Command line of the native convolution tuner.

  tune.py schema --gtests BIN [--out FILE] [--machine-of FIXTURE]
                 dump the planner's schema (refreshing the fixture: keep its example machine)
  tune.py plan   --bench BIN --problems FILE ...  the heuristic's plan of each problem, untimed
  tune.py run    --bench BIN --problems FILE ... --out tuning.json
  tune.py ab     --bench BIN --problems FILE ... --tuning tuning.json
  tune.py check  --tuning tuning.json
  tune.py merge  --out tuning.json FILE...
  tune.py plans  --bench-a BIN --bench-b BIN [--problems FILE ...] [--thread-counts 1,5,16]
                 [--configs ';mode=flat']
                 every line's native plan of two builds the same (gate.py; default: the corpus)
  tune.py objects BUILD_A BUILD_B [--list PATH,...] [--parts conv,pooling]
                 the conv and pooling objects of two build trees the same but those listed
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from native_conv_tuning import ab as ab_mod  # noqa: E402
from native_conv_tuning import export, gate, problems, schema, search  # noqa: E402
from native_conv_tuning.backends import benchdnn  # noqa: E402


def load_problems(paths, threads):
    """The problems of the files, each to run at threads threads; exits on a line benchdnn would
    refuse, or of other threads of its own."""
    out = []
    try:
        for p in paths:
            out += problems.load(p, threads)
    except (OSError, ValueError) as e:
        sys.exit(f"problems: {e}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command", choices=["schema", "plan", "run", "ab", "check", "merge", "plans",
                                        "objects"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--gtests")
    ap.add_argument("--schema", help="a schema dump (default: the fixture)")
    ap.add_argument("--machine-of", help="schema: keep the machine blocks of this schema (the "
                                         "fixture's example machine, when refreshing it)")
    ap.add_argument("--bench", help="the benchdnn binary")
    ap.add_argument("--bench-a", help="plans: the benchdnn binary of build A")
    ap.add_argument("--bench-b", help="plans: the benchdnn binary of build B")
    ap.add_argument("--thread-counts", default=",".join(str(t) for t in gate.THREADS),
                    help="plans: the thread counts, comma separated")
    ap.add_argument("--configs", default=";".join(gate.CONFIGS),
                    help="plans: ZENDNNL_CONV_NATIVE_CONFIG values, ';' separated (an empty one "
                         "is the heuristic's plan)")
    ap.add_argument("--list", help="objects: objects expected to differ, comma separated")
    ap.add_argument("--parts", default=",".join(gate.PARTS),
                    help="objects: directories whose objects are compared, comma separated")
    ap.add_argument("--problems", action="append", default=[])
    # The CPUs this process may run on (a pod's cpuset, not the host's count).
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    ap.add_argument("--threads", type=int, default=cpus)
    ap.add_argument("--rounds", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-gain", type=float, default=0.03)
    ap.add_argument("--confirm-runs", type=int, default=3)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tuning")
    ap.add_argument("--out")
    ap.add_argument("--hw-match", choices=["fields", "none"], default="fields",
                    help="run: the file's hardware block, fields of this machine (from the schema "
                         "of --gtests or --schema), or none (the file applies everywhere)")
    ap.add_argument("--hw-keys", default=",".join(export.HW_DEFAULT_KEYS),
                    help="run: the hardware keys of the block, comma separated")
    a = ap.parse_intermixed_args()
    required = {"plan": ["bench", "problems"], "run": ["bench", "problems", "out"],
                "ab": ["bench", "problems", "tuning"], "check": ["tuning"], "merge": ["out"],
                "plans": ["bench_a", "bench_b"]}
    for name in required.get(a.command, []):
        if not getattr(a, name):
            ap.error(f"{a.command} needs --{name.replace('_', '-')}")
    if a.command == "merge" and not a.files:
        ap.error("merge needs the tuning files to merge")
    if a.command == "schema" and not (a.gtests or a.schema):
        ap.error("schema needs --gtests (or --schema)")
    if a.command == "objects" and len(a.files) != 2:
        ap.error("objects needs the two build trees")

    if a.command == "plans":
        try:
            threads = [int(t) for t in a.thread_counts.split(",") if t.strip()]
        except ValueError:
            ap.error(f"--thread-counts takes integers, comma separated: {a.thread_counts}")
        if not threads or min(threads) < 1:
            ap.error("plans needs thread counts of at least 1")
        configs = [c.strip() for c in a.configs.split(";")]
        try:
            status = gate.plans(a.bench_a, a.bench_b, a.problems or gate.CORPUS, threads, configs)
        except ValueError as e:
            ap.error(str(e))
        except (OSError, RuntimeError) as e:
            print(f"plans: a benchdnn run failed: {e}", file=sys.stderr)
            status = 3
        sys.exit(status)
    if a.command == "objects":
        sys.exit(gate.objects(a.files[0], a.files[1], a.list,
                              [p for p in a.parts.split(",") if p]))

    if a.command == "schema":
        doc = schema.load(gtests=a.gtests) if a.gtests else schema.load(a.schema)
        if a.machine_of:
            taken = []
            doc = schema.with_machine_of(doc, a.machine_of, taken)
            for path in taken:
                print(f"schema: {path} is this machine's value, which {a.machine_of} lacks: "
                      "check that it holds no measured figure", file=sys.stderr)
        text = json.dumps(doc, indent=2)
        if a.out:
            with open(a.out, "w") as f:
                f.write(text + "\n")
        print(text)
        return
    sch = schema.load(gtests=a.gtests) if a.gtests else schema.load(a.schema)
    if a.command == "check":
        try:
            errors = export.check(export.read_file(a.tuning), sch)
        except (OSError, ValueError) as e:
            errors = [f"{a.tuning}: the loader ignores the file: {e}"]
        print("\n".join(errors) or "ok")
        sys.exit(1 if errors else 0)
    if a.command == "merge":
        docs = []
        for path in a.files:
            with open(path) as f:
                docs.append(json.load(f))
        try:
            export.write(a.out, export.merge(docs))
        except ValueError as e:
            sys.exit(f"merge: {e}")
        return
    hardware = None
    if a.command == "run":
        # The machine's fields only from a dump of this machine, not from the fixture.
        if a.hw_match == "none":
            hardware = {}
        elif not (a.gtests or a.schema):
            ap.error("run needs --gtests (or --schema) of this machine for its hardware block, "
                     "or --hw-match none")
        elif schema.is_example(sch):
            ap.error("run: the schema is of the fixture's example machine, not this one: dump "
                     "this machine's (tune.py schema --gtests BIN), or --hw-match none")
        else:
            try:
                hardware = export.hardware_block(sch, [k for k in a.hw_keys.split(",") if k])
            except ValueError as e:
                ap.error(str(e))
    probs = load_problems(a.problems, a.threads)
    if a.command == "plan":
        plans, declined = benchdnn.plan_lines(a.bench, search._unique(probs), a.threads)
        for name, line in plans.items():
            print(f"{name}: {line}")
        for name, why in declined.items():
            print(f"{name}: declined: {why}")
    elif a.command == "run":
        winners = search.tune(probs, a.bench, a.threads, sch, a.rounds, a.seed, a.min_gain,
                              a.confirm_runs)
        doc = export.document(winners, a.threads, sch,
                              {"problems": [os.path.basename(p) for p in a.problems],
                               "rounds": a.rounds, "seed": a.seed, "min_gain": a.min_gain,
                               "threads": a.threads}, hardware)
        export.write(a.out, doc)
        print(f"{len(winners)} entries -> {a.out}")
    elif a.command == "ab":
        if ab_mod.ab(probs, a.bench, a.threads, a.tuning, a.runs) is None:
            sys.exit(gate.NOTHING_COMPARED)


if __name__ == "__main__":
    main()
