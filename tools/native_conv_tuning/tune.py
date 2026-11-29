#!/usr/bin/env python3
# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ******************************************************************************
"""Command line of the native convolution tuner.

  tune.py schema --gtests BIN [--out FILE]        dump the planner's schema
  tune.py plan   --bench BIN --problems FILE ...  the heuristic's plan of each problem, untimed
  tune.py run    --bench BIN --problems FILE ... --out tuning.json
  tune.py ab     --bench BIN --problems FILE ... --tuning tuning.json
  tune.py check  --tuning tuning.json
  tune.py merge  --out tuning.json FILE...
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from native_conv_tuning import ab as ab_mod  # noqa: E402
from native_conv_tuning import export, problems, schema, search  # noqa: E402
from native_conv_tuning.backends import benchdnn  # noqa: E402


def load_problems(paths):
    out = []
    for p in paths:
        out += problems.load(p)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command", choices=["schema", "plan", "run", "ab", "check", "merge"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--gtests")
    ap.add_argument("--schema", help="a schema dump (default: the fixture)")
    ap.add_argument("--bench", help="the benchdnn binary")
    ap.add_argument("--problems", action="append", default=[])
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--rounds", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-gain", type=float, default=0.03)
    ap.add_argument("--confirm-runs", type=int, default=3)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tuning")
    ap.add_argument("--out")
    a = ap.parse_intermixed_args()
    required = {"plan": ["bench", "problems"], "run": ["bench", "problems", "out"],
                "ab": ["bench", "problems", "tuning"], "check": ["tuning"], "merge": ["out"]}
    for name in required.get(a.command, []):
        if not getattr(a, name):
            ap.error(f"{a.command} needs --{name}")
    if a.command == "merge" and not a.files:
        ap.error("merge needs the tuning files to merge")
    if a.command == "schema" and not (a.gtests or a.schema):
        ap.error("schema needs --gtests (or --schema)")

    if a.command == "schema":
        doc = schema.load(gtests=a.gtests) if a.gtests else schema.load(a.schema)
        text = json.dumps(doc, indent=2)
        if a.out:
            with open(a.out, "w") as f:
                f.write(text + "\n")
        print(text)
        return
    sch = schema.load(gtests=a.gtests) if a.gtests else schema.load(a.schema)
    if a.command == "check":
        with open(a.tuning) as f:
            errors = export.check(json.load(f), sch)
        print("\n".join(errors) or "ok")
        sys.exit(1 if errors else 0)
    if a.command == "merge":
        docs = []
        for path in a.files:
            with open(path) as f:
                docs.append(json.load(f))
        export.write(a.out, export.merge(docs))
        return
    probs = load_problems(a.problems)
    if a.command == "plan":
        lines = benchdnn.plan_lines(a.bench, search._unique(probs), a.threads)
        for name, line in lines.items():
            print(f"{name}: {line}")
    elif a.command == "run":
        winners = search.tune(probs, a.bench, a.threads, sch, a.rounds, a.seed, a.min_gain,
                              a.confirm_runs)
        # The machine's caches only from a dump of this machine, not from the fixture.
        hardware = sch.get("hardware", {}) if (a.gtests or a.schema) else {}
        doc = export.document(winners, a.threads, sch,
                              {"problems": [os.path.basename(p) for p in a.problems],
                               "rounds": a.rounds, "seed": a.seed, "min_gain": a.min_gain,
                               "threads": a.threads}, hardware)
        export.write(a.out, doc)
        print(f"{len(winners)} entries -> {a.out}")
    elif a.command == "ab":
        ab_mod.ab(probs, a.bench, a.threads, a.tuning, a.runs)


if __name__ == "__main__":
    main()
