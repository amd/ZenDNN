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


def write_tuning(path, entries, hardware=None, meta=None):
    doc = {"format": "zendnnl-native-conv-tuning", "version": 1,
           "hardware": hardware or {}, "meta": meta or {}, "entries": entries}
    with open(path, "w") as f:
        json.dump(doc, f, indent=1)


def parse_table(text):
    """{name: (avg_ms, min_ms)} of a benchdnn conv result table."""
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
            try:
                out[r["name"]] = (float(r["avg_ms"]), float(r["min_ms"]))
            except ValueError:
                # A row of the table's width that is not a timing (a wrapped log line).
                continue
    return out


def plan_lines(bench, problems, threads, env=None):
    """{name: [CONV.NATIVE] line} of the problems, untimed (CONV_BENCH_PLAN_ONLY)."""
    text = run_raw(bench, problems, threads, None, dict(env or {}, CONV_BENCH_PLAN_ONLY="1"))
    out = {}
    for line in text.splitlines():
        if ": " in line and "CONV.NATIVE" in line:
            name, rest = line.split(": ", 1)
            out[name.strip()] = rest.strip()
    return out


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
    bench, tuning_file = _resolve(bench, tuning_file)
    with tempfile.TemporaryDirectory() as d:
        inp = os.path.join(d, "problems.txt")
        with open(inp, "w") as f:
            for p in problems:
                f.write(p.line() + "\n")
        e = dict(os.environ)
        e.update(env or {})
        e["OMP_NUM_THREADS"] = str(threads)
        e.pop("ZENDNNL_CONV_NATIVE_CONFIG", None)
        if tuning_file:
            e["ZENDNNL_CONV_NATIVE_TUNING_FILE"] = tuning_file
        else:
            e.pop("ZENDNNL_CONV_NATIVE_TUNING_FILE", None)
        r = subprocess.run([bench, "--op=conv", "--lowoha=true", f"--input_file={inp}"],
                           cwd=d, env=e, capture_output=True, text=True, check=False)
        if r.returncode != 0:
            tail = (r.stdout + r.stderr)[-4000:]
            raise RuntimeError(f"{bench} exited with {r.returncode}:\n{tail}")
        return r.stdout + r.stderr


def run(bench, problems, threads, tuning_file=None, env=None):
    """{name: (avg_ms, min_ms)} of the problems under tuning_file (None: the heuristic)."""
    return parse_table(run_raw(bench, problems, threads, tuning_file, env))
