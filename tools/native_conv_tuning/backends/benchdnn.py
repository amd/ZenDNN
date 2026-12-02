# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ******************************************************************************
"""benchdnn --op=conv as the tuner's timer.

One run times every problem of a list under one tuning file (each problem its own entry), so a
round of candidates costs one process.
"""
import json
import os
import shutil
import subprocess
import tempfile

# The planner's inputs a run sets itself rather than inherits: its config and tuning file (the
# arguments of run_file), and the machine terms, the defaults unless env sets them (as the native
# BRGEMM tuner's runs).
CONFIG = "ZENDNNL_CONV_NATIVE_CONFIG"
TUNING_FILE = "ZENDNNL_CONV_NATIVE_TUNING_FILE"
NOT_INHERITED = (CONFIG, TUNING_FILE, "ZENDNNL_CONV_NATIVE_UARCH", "ZENDNNL_MATMUL_NATIVE_UARCH")


def write_tuning(path, entries, hardware=None, meta=None):
    doc = {"format": "zendnnl-native-conv-tuning", "version": 1,
           "hardware": hardware or {}, "meta": meta or {}, "entries": entries}
    with open(path, "w") as f:
        json.dump(doc, f, indent=1)


def parse_table(text):
    """{name: (avg_ms, min_ms)} of a benchdnn conv result table. A row whose native call was
    declined (its algo marked "(declined)") timed another algorithm, and is left out."""
    out, cols = {}, None
    for line in text.splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] == "name" and "avg_ms" in f:
            cols = f
            continue
        if cols and len(f) == len(cols):
            r = dict(zip(cols, f))
            if r.get("algo", "").endswith("(declined)"):
                continue
            try:
                out[r["name"]] = (float(r["avg_ms"]), float(r["min_ms"]))
            except ValueError:
                # A row of the table's width that is not a timing (a wrapped log line).
                continue
    return out


def plan_rows(text):
    """[(name, plan)] of CONV_BENCH_PLAN_ONLY output in its order, plan a [CONV.NATIVE] plan line
    or "declined: why". A plan line a log line moved off its name's line (a warning of the plan,
    which benchdnn before #968 printed after the name) is the name's."""
    rows, pending = [], None
    for line in text.splitlines():
        if pending is not None:
            if line.startswith("[CONV.NATIVE]"):
                line = f"{pending}: {line}"
            elif line.startswith("["):
                continue  # another log line before the name's plan
        pending = None
        if ": " not in line:
            continue
        name, rest = (x.strip() for x in line.split(": ", 1))
        if "CONV.NATIVE" not in line:
            if name and not any(c.isspace() or c in "[]" for c in name):
                pending = name
            continue
        if "declined: " in rest:
            rest = "declined: " + rest.split("declined: ", 1)[1]
        rows.append((name, rest))
    return rows


def parse_plans(text):
    """({name: [CONV.NATIVE] plan line}, {name: why native declined}) of CONV_BENCH_PLAN_ONLY
    output."""
    plans, declined = {}, {}
    for name, plan in plan_rows(text):
        if plan.startswith("declined: "):
            declined[name] = plan[len("declined: "):]
        else:
            plans[name] = plan
    return plans, declined


def plan_text(bench, problems, threads, tuning_file=None, env=None):
    """The output of an untimed run (CONV_BENCH_PLAN_ONLY) of the problems under tuning_file."""
    return run_raw(bench, problems, threads, tuning_file,
                   dict(env or {}, CONV_BENCH_PLAN_ONLY="1"))


def plan_lines(bench, problems, threads, env=None):
    """parse_plans of the problems' plans, untimed (CONV_BENCH_PLAN_ONLY)."""
    return parse_plans(plan_text(bench, problems, threads, None, env))


def _resolve(bench, tuning_file):
    """bench and tuning_file as paths the child, which runs in a temporary directory, finds: a
    bench given with a directory made absolute, a bare one looked up on PATH."""
    if os.sep in bench or (os.altsep and os.altsep in bench):
        bench = os.path.abspath(bench)
    else:
        bench = shutil.which(bench) or bench
    return bench, os.path.abspath(tuning_file) if tuning_file else None


def run_raw(bench, problems, threads, tuning_file, env=None):
    """The output of one benchdnn run of the problems; raises when the run fails."""
    with tempfile.TemporaryDirectory() as d:
        inp = os.path.join(d, "problems.txt")
        with open(inp, "w") as f:
            for p in problems:
                f.write(p.line() + "\n")
        return run_file(bench, inp, threads, tuning_file, env)


def run_file(bench, input_file, threads, tuning_file=None, env=None, config=None):
    """The output of one benchdnn run of a conv input file as it is (in a temporary directory,
    ZENDNNL_CONV_NATIVE_CONFIG config, unset when None or empty; the caller's NOT_INHERITED
    variables dropped; a variable of env that is None unset); raises when the run fails."""
    bench, tuning_file = _resolve(bench, tuning_file)
    input_file = os.path.abspath(input_file)
    with tempfile.TemporaryDirectory() as d:
        e = {k: v for k, v in os.environ.items() if k not in NOT_INHERITED}
        for k, v in (env or {}).items():
            if v is None:
                e.pop(k, None)
            else:
                e[k] = v
        e["OMP_NUM_THREADS"] = str(threads)
        # Pinned: unpinned threads move between the cores and time noise.
        e.setdefault("OMP_PROC_BIND", "close")
        e.setdefault("OMP_PLACES", "cores")
        e.pop(CONFIG, None)
        e.pop(TUNING_FILE, None)
        if config:
            e[CONFIG] = config
        if tuning_file:
            e[TUNING_FILE] = tuning_file
        r = subprocess.run([bench, "--op=conv", "--lowoha=true", f"--input_file={input_file}"],
                           cwd=d, env=e, capture_output=True, text=True, check=False)
        if r.returncode != 0:
            tail = (r.stdout + r.stderr)[-4000:]
            raise RuntimeError(f"{bench} exited with {r.returncode}:\n{tail}")
        return r.stdout + r.stderr


def run(bench, problems, threads, tuning_file=None, env=None):
    """{name: (avg_ms, min_ms)} of the problems under tuning_file (None: the heuristic)."""
    return parse_table(run_raw(bench, problems, threads, tuning_file, env))
