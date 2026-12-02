# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ******************************************************************************
"""Gates of a change to the native convolution, one build against another.

plans    every line's [CONV.NATIVE] plan (or why native declined it) of two benchdnn binaries, over
         benchdnn conv input files, thread counts and ZENDNNL_CONV_NATIVE_CONFIG values (the
         heuristic's plan, and overrides of the paths it never takes: flat rows, the per-tap
         kernels, a narrower tile; CONV_BENCH_PLAN_ONLY=1, without a tuning file): a change that
         must not move a plan moves none.
objects  the objects of the zendnnl archive of two build trees under the conv and pooling
         directories, by their bytes and, where they differ, by function
         (tools/native_brgemm_tuning/ab/ab.py objects): a change that must not move code moves
         none but the objects it lists.
"""
import os
import subprocess
import sys

from .backends import benchdnn

PARTS = ("conv", "pooling")
_HERE = os.path.dirname(os.path.abspath(__file__))
AB = os.path.join(os.path.dirname(_HERE), "native_brgemm_tuning", "ab", "ab.py")
# ResNet50's convolutions, and lines of the heuristic's paths (gemm and rows, staged or not, tiles
# of 32 and 64 columns, the stem's fold, tiles outer, threads across output channels, row groups
# and chunks), pads per side, dilation, the output types, and lines it declines (gate_corpus.txt).
CORPUS = [os.path.join(_HERE, "..", "..", "benchdnn", "input", "conv", name)
          for name in ("resnet50_int8.txt", "resnet50_bf16.txt")] + [
              os.path.join(_HERE, "gate_corpus.txt")]
THREADS = (1, 5, 16, 32, 64)
# The heuristic, and overrides of what it never takes on these lines: flat rows, the per-tap
# kernels, and a tile narrower than the widest with threads across output channels.
CONFIGS = ("", "mode=flat", "kernel=per_tap", "nr=32:mr=5:tiles_outer=1:oc_threads=2")
# The exit status of a gate that compared nothing (argparse's usage errors are 2).
NOTHING_COMPARED = 4


def _keyed(names):
    """[(name, k)] of names in order, k counting the names' repeats from 1 (the ResNet50 inputs
    name each layer once per batch size)."""
    out, seen = [], {}
    for name in names:
        k = seen[name] = seen.get(name, 0) + 1
        out.append((name, k))
    return out


def _plans(text):
    """{(name, k): plan line, or "declined: why"} of CONV_BENCH_PLAN_ONLY output, k the line's
    repeat of its name."""
    rows = benchdnn.plan_rows(text)
    return dict(zip(_keyed(n for n, _ in rows), (p for _, p in rows)))


def _key_text(key):
    name, k = key
    return name if k == 1 else f"{name}#{k}"


def input_rows(path):
    """[(name, threads)] of every line of a benchdnn conv input file but comments and blank lines,
    repeated names and every type kept; threads the line's own threads field ('' for none)."""
    rows = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            fields = [x.strip() for x in s.split(",")]
            positional = [x for x in fields[12:] if "=" not in x]
            rows.append((fields[0], positional[4] if len(positional) > 4 else ""))
    return rows


def _expected(input_files):
    """{file: [(name, k)]} of the lines each file holds; ValueError for a line of its own threads,
    which would plan every thread count the gate asks for at its own."""
    out = {}
    for path in input_files:
        rows = input_rows(path)
        own = [f"{name} ({t})" for name, t in rows if t not in ("", "0")]
        if own:
            raise ValueError(f"{path}: lines of their own threads, which the gate's thread "
                             f"counts would not reach: {', '.join(own)}")
        out[path] = _keyed(name for name, _ in rows)
    return out


def _declined(plan):
    return plan is None or plan.startswith("declined: ")


def plan_diffs(bench_a, bench_b, input_files, threads, configs=CONFIGS, env=None):
    """(lines compared, lines either build planned, [(file, threads, config, name, plan of A, plan
    of B)] of the lines whose plans differ, or that a build neither planned nor declined (None
    for it), every line of the inputs among them). ValueError for an input line of its own
    threads, before any run."""
    expected = _expected(input_files)
    env = dict(env or {}, CONV_BENCH_PLAN_ONLY="1")
    compared, planned, diffs = 0, 0, []
    for path in input_files:
        for t in threads:
            for cfg in configs:
                a = _plans(benchdnn.run_file(bench_a, path, t, None, env, cfg))
                b = _plans(benchdnn.run_file(bench_b, path, t, None, env, cfg))
                for key in sorted(set(a) | set(b) | set(expected[path])):
                    compared += 1
                    pa, pb = a.get(key), b.get(key)
                    planned += not (_declined(pa) and _declined(pb))
                    if pa != pb or pa is None:
                        diffs.append((path, t, cfg, _key_text(key), pa, pb))
    return compared, planned, diffs


def plans(bench_a, bench_b, input_files, threads, configs=CONFIGS, show=20, log=print):
    """Exit status of the plan gate: 0 when every plan is the same, 1 when one differs or a line
    of the inputs has no plan line in a build, NOTHING_COMPARED when neither build planned a
    line (each declined, or none printed).  A benchdnn run that fails raises (tune.py plans exits
    3), and an input line of its own threads raises ValueError (exit 2)."""
    compared, planned, diffs = plan_diffs(bench_a, bench_b, input_files, threads, configs)
    log(f"plans: {compared} lines over {len(input_files)} files at threads "
        f"{', '.join(str(t) for t in threads)} under {len(configs)} configs, {planned} planned "
        f"(the others declined by both builds), {len(diffs)} differ")
    for path, t, cfg, name, a, b in diffs[:show]:
        log(f"  {os.path.basename(path)} threads {t} config '{cfg}' {name}:\n    A {a}\n    B {b}")
    if planned == 0:
        log("plans: no line of the inputs has a native plan in either build")
        return NOTHING_COMPARED
    return 1 if diffs else 0


def objects(build_a, build_b, listed=None, parts=PARTS, show=20):
    """Exit status of ab.py objects over the conv and pooling objects of two build trees (the
    directories holding zendnnl/src/libzendnnl_archive.a and its objects)."""
    cmd = [sys.executable, AB, "objects", build_a, build_b, "--parts", ",".join(parts),
           "--show", str(show)]
    if listed:
        cmd += ["--list", listed]
    return subprocess.run(cmd, check=False).returncode
