#!/usr/bin/env python3
# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ******************************************************************************
"""A/B performance check of a matmul change with BenchDNN.

  run     run a base and a PR BenchDNN binary on the same CPUs, interleaved
          (base, PR, then PR, base, ...) for --repeats rounds, through
          scripts/run_matmul_benchmark_sweep.sh, then write the report
  report  compare the base and PR results of a run directory

The smoke tier runs benchmark_sweep/smoke_matmul_shapes.txt; the full tier the
six input files (the three benchmark_sweep template files with an M sweep, the
three PyTorch model files at their own M). Both run every dtype of --dtypes in
every cache mode of --modes (default warm and hot).

A row's change is the PR median over the base median, each the median of the
row's per-round medians. Its noise is the larger spread (max / min - 1) of the
two sides over the rounds. A row counts as a regression or an improvement only
when its change exceeds both --threshold and --noise-factor times its noise
(three rounds understate the spread; an A/A run, the same binary on both sides,
flags nothing at the defaults). The report gives
changes and noise as percentages only, so it can go into a pull request as is.

Run on dedicated CPUs of one NUMA node with local memory and nothing heavy on
the same socket, e.g.

    numactl --cpunodebind=1 --membind=1 python3 scripts/benchdnn_ab_compare.py run \\
        --base-bin base/benchdnn --pr-bin pr/benchdnn --tier smoke -o ab_out
"""
import argparse
import collections
import csv
import glob
import math
import os
import statistics
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SWEEP = os.path.join(REPO, "scripts", "run_matmul_benchmark_sweep.sh")
INPUT = os.path.join(REPO, "benchdnn", "input", "matmul")
SMOKE = [os.path.join(INPUT, "benchmark_sweep", "smoke_matmul_shapes.txt")]
FULL = [os.path.join(INPUT, f) for f in (
    "benchmark_sweep/llm_matmul_shapes.txt",
    "benchmark_sweep/non_llm_matmul_shapes.txt",
    "benchmark_sweep/prefill_vision_kn_shapes.txt",
    "pytorch_hugging_face_matmul.txt",
    "pytorch_timm_matmul.txt",
    "pytorch_torchbench_matmul.txt")]
# Template files carry M = 1 rows for an M sweep; the others keep their M.
TEMPLATES = {"llm_matmul_shapes.txt", "non_llm_matmul_shapes.txt",
             "prefill_vision_kn_shapes.txt"}
# Columns that do not identify a configuration. The kernel is an outcome: a
# change of routing or of ZENDNNL_MATMUL_ALGO changes the kernel that runs.
NOT_KEY = {"Model_Name", "Iterations", "Warmup iterations", "Kernel name"}
SIDES = ("base", "pr")


# ── run ──────────────────────────────────────────────────────────────────────

def run_cpus(threads):
    """The CPUs the sweep runner binds: the first threads CPUs of this
    process's affinity mask."""
    return set(sorted(os.sched_getaffinity(0))[:threads])


def busy_socket_cpus(mine, threshold=0.2, interval=1.0):
    """CPUs of the sockets of the run's CPUs (mine), outside them, busier than
    threshold over interval: work that shares the socket's power budget and
    slows compute-bound calls."""
    try:
        package = {}
        for path in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology/physical_package_id"):
            cpu = int(path.split("/cpu")[2].split("/")[0])
            package[cpu] = int(open(path).read())
        sockets = {package[c] for c in mine if c in package}
        others = [c for c, p in package.items() if p in sockets and c not in mine]

        def sample():
            out = {}
            for line in open("/proc/stat"):
                if line.startswith("cpu") and line[3].isdigit():
                    f = line.split()
                    vals = list(map(int, f[1:]))
                    out[int(f[0][3:])] = (sum(vals) - vals[3] - vals[4], sum(vals))
            return out
        a = sample()
        time.sleep(interval)
        b = sample()
        busy = []
        for c in others:
            if c in a and c in b and b[c][1] > a[c][1]:
                if (b[c][0] - a[c][0]) / (b[c][1] - a[c][1]) > threshold:
                    busy.append(c)
        return busy
    except (OSError, ValueError, IndexError):
        return []


def parse_env(pairs):
    env = {}
    for p in pairs or []:
        if "=" not in p:
            sys.exit("--base-env/--pr-env take NAME=VALUE, not %r" % p)
        k, v = p.split("=", 1)
        env[k] = v
    return env


def capped_copy(path, outdir, max_iters, max_warmup):
    """A copy of a plain input file with each row's iterations and warm-up
    capped (fields 4 and 19); a model file (name, M, K, N) is used as is."""
    rows, plain = [], False
    with open(path) as f:
        for line in f:
            body, sep, note = line.rstrip("\n").partition("#")
            fields = [x.strip() for x in body.split(",")]
            if len(fields) >= 19 and fields[0].isdigit():
                plain = True
                fields[3] = str(min(int(fields[3] or max_iters), max_iters))
                fields[18] = str(min(int(fields[18] or max_warmup), max_warmup))
                rows.append(", ".join(fields) + (" #" + note if sep else ""))
            else:
                rows.append(line.rstrip("\n"))
    if not plain:
        return path
    os.makedirs(outdir, exist_ok=True)
    copy = os.path.join(outdir, os.path.basename(path))
    with open(copy, "w") as f:
        f.write("\n".join(rows) + "\n")
    return copy


def harness_check(binary, workdir):
    """None if binary runs this check's BenchDNN options and writes its result
    columns (--m_sweep=keep, cache mode, median), else why not."""
    workdir = os.path.abspath(workdir)
    os.makedirs(workdir, exist_ok=True)
    probe = os.path.join(workdir, "probe.txt")
    with open(probe, "w") as f:
        f.write("4, 64, 64, 2, bf16:bf16:bf16, false, , , , none, true, false, false, 1.0, 0.0, "
                "none, 0, f32, 1\n")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    rc = subprocess.call([binary, "--op=matmul", "--lowoha=true", "--input_file=" + probe,
                          "--m_sweep=keep"], cwd=workdir, env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if rc != 0:
        return "it rejects --m_sweep=keep (exit %d)" % rc
    for path in glob.glob(os.path.join(workdir, "timings_*.csv")):
        header = open(path, errors="replace").readline()
        if "Cache mode" in header and "Median time (ms)" in header:
            return None
    return "its results lack the cache mode and median columns"


def cmd_run(a):
    for b in (a.base_bin, a.pr_bin):
        if not os.access(b, os.X_OK):
            sys.exit("not an executable: %s" % b)
    if a.repeats < 2:
        sys.exit("--repeats must be at least 2: one round has no noise estimate")
    a.outdir = os.path.abspath(a.outdir)
    if os.path.isdir(a.outdir) and os.listdir(a.outdir):
        sys.exit("%s is not empty: results of an earlier run would mix into this one" % a.outdir)
    side_env = {"base": parse_env(a.base_env), "pr": parse_env(a.pr_env)}
    bins = {"base": os.path.abspath(a.base_bin), "pr": os.path.abspath(a.pr_bin)}
    for side in SIDES:
        why = harness_check(bins[side], os.path.join(a.outdir, "harness_check", side))
        if why:
            sys.exit("the %s BenchDNN binary cannot run this check: %s. Both binaries need a "
                     "BenchDNN with --m_sweep=keep and the cache-mode result columns; build the "
                     "base from a revision that has them." % (side, why))
    inputs = [capped_copy(p, os.path.join(a.outdir, "inputs"), a.max_iters, a.max_warmup)
              for p in (a.input or (SMOKE if a.tier == "smoke" else FULL))]
    m_sweep = a.m_sweep or "1:32:512:2048"
    mine = run_cpus(a.threads)
    quiet_log = []
    started = time.time()
    for rnd in range(1, a.repeats + 1):
        busy = busy_socket_cpus(mine)
        quiet_log.append(len(busy))
        if busy:
            print("WARNING: round %d: %d CPUs of this socket outside the run are busy; "
                  "compute-bound timings will be slower" % (rnd, len(busy)), file=sys.stderr)
        order = SIDES if rnd % 2 else SIDES[::-1]
        for side in order:
            for path in inputs:
                name = os.path.basename(path)
                out = os.path.join(a.outdir, side, "r%d" % rnd, os.path.splitext(name)[0])
                os.makedirs(out, exist_ok=True)
                # The runner sets ZENDNNL_MATMUL_ALGO from -a: a side's own setting goes there.
                algo = side_env[side].get("ZENDNNL_MATMUL_ALGO", str(a.algo))
                cmd = [SWEEP, "-a", algo, "-i", os.path.abspath(path), "-t", str(a.threads),
                       "-C", a.modes, "-o", out]
                if a.dtypes:
                    cmd += ["-d", a.dtypes]
                # Template rows take the M sweep; the others run at their own M.
                cmd += ["-m", m_sweep if name in TEMPLATES else "keep"]
                prepack = a.base_prepack if side == "base" else a.pr_prepack
                if prepack:
                    cmd += ["--weights-prepack", prepack]
                env = dict(os.environ)
                env.setdefault("ZENDNNL_MATMUL_WEIGHT_CACHE", "1")
                # The OpenMP runtime the frameworks ship (libgomp) unless asked.
                env.setdefault("IOMP_LIB", "")
                env.update(side_env[side])
                env["BENCHDNN_BIN"] = bins[side]
                print("[%s] round %d/%d %s %s" % (time.strftime("%H:%M:%S"), rnd, a.repeats, side, name),
                      flush=True)
                with open(os.path.join(out, "sweep.log"), "w") as log:
                    rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
                if rc != 0:
                    sys.exit("sweep failed (exit %d): see %s" % (rc, os.path.join(out, "sweep.log")))
    with open(os.path.join(a.outdir, "run.txt"), "w") as f:
        f.write("tier: %s\nrepeats: %d\nthreads: %d\nalgo: %s\nmodes: %s\ndtypes: %s\n"
                "m_sweep: %s\ninputs: %s\nbase_env: %s\npr_env: %s\nbusy_socket_cpus: %s\n"
                "minutes: %.1f\niterations: at most %d, warm-up at most %d\n" % (
                    a.tier, a.repeats, a.threads, a.algo, a.modes, a.dtypes, m_sweep,
                    " ".join(os.path.basename(p) for p in inputs),
                    " ".join((a.base_env or []) + (["weights_prepack=" + a.base_prepack]
                                                   if a.base_prepack else [])) or "-",
                    " ".join((a.pr_env or []) + (["weights_prepack=" + a.pr_prepack]
                                                 if a.pr_prepack else [])) or "-",
                    ",".join(map(str, quiet_log)), (time.time() - started) / 60,
                    a.max_iters, a.max_warmup))
    a.dir = a.outdir
    return cmd_report(a)


# ── report ───────────────────────────────────────────────────────────────────

def read_results(side_dir):
    """(input, key) -> {round: median}, key -> row fields, and the rounds."""
    medians = collections.defaultdict(dict)
    fields = {}
    rounds = sorted(os.path.basename(r) for r in glob.glob(os.path.join(side_dir, "r*")))
    for rnd_name in rounds:
        rnd = os.path.join(side_dir, rnd_name)
        per_round = collections.defaultdict(list)
        for path in glob.glob(os.path.join(rnd, "*", "timings_*.csv")):
            inp = os.path.basename(os.path.dirname(path))
            with open(path, newline="", errors="replace") as f:
                reader = csv.reader(f, skipinitialspace=True)
                header = None
                for r in reader:
                    if not r:
                        continue
                    if header is None:
                        header = [h.strip() for h in r]
                        if "Cache mode" not in header or "Median time (ms)" not in header:
                            break
                        col = {h: i for i, h in enumerate(header)}
                        continue
                    if len(r) < len(header) - 3:
                        continue
                    m_field = r[col["M"]].strip()
                    if not m_field.isdigit():
                        continue  # summary rows of pipelines
                    try:
                        median = float(r[col["Median time (ms)"]])
                    except ValueError:
                        continue
                    stop = col["Cache mode"]
                    key = tuple(r[i].strip() for i, h in enumerate(header[:stop + 1])
                                if h not in NOT_KEY)
                    per_round[(inp, key)].append(median)
                    fields[key] = {h: r[i].strip() for i, h in enumerate(header[:stop + 1])}
        # A shape listed by several models is one configuration.
        for k, v in per_round.items():
            medians[k][rnd_name] = statistics.median(v)
    return medians, fields, rounds


def run_record(side_dir):
    for path in sorted(glob.glob(os.path.join(side_dir, "r*", "*", "run_env_*.txt"))):
        rec = {}
        for line in open(path, errors="replace"):
            # "key: value" lines, and NAME=VALUE environment lines (several per line).
            if ":" in line.split("=", 1)[0]:
                k, v = line.split(":", 1)
                rec[k.strip()] = v.strip()
            else:
                for item in line.split():
                    if "=" in item:
                        k, v = item.split("=", 1)
                        rec[k] = v
        return rec
    return {}


def smoke_sources():
    """(M, K, N) -> source file of each smoke row, from the smoke file's
    section comments."""
    out, src = {}, "smoke"
    try:
        for line in open(SMOKE[0]):
            text = line.strip()
            if text.startswith("# ") and text.endswith(".txt"):
                src = os.path.splitext(os.path.basename(text[2:]))[0]
            elif text and text[0].isdigit():
                f = [x.strip() for x in text.split(",")]
                out.setdefault((f[0], f[1], f[2]), src)
    except OSError:
        pass
    return out


def phase(m):
    return "decode (M<=32)" if m <= 32 else "mid (M<=256)" if m <= 256 else "prefill (M>256)"


def pct(x):
    return "%+.1f%%" % (100 * x)


def describe(f):
    s = "%sx%sx%s %s" % (f.get("M"), f.get("K"), f.get("N"), f.get("Data type"))
    extra = [f.get("Post Operation", "")] + (["bias"] if f.get("Bias Enabled") in ("1", "true") else [])
    extra = [e for e in extra if e]
    return s + (" " + "+".join(extra) if extra else "")


def cmd_report(a):
    root = a.dir
    data = {s: read_results(os.path.join(root, s)) for s in SIDES}
    expected = {s: set(data[s][2]) for s in SIDES}
    if not expected["base"] or expected["base"] != expected["pr"]:
        sys.exit("base and PR ran different rounds (%s vs %s)" % (
            ",".join(sorted(expected["base"])) or "none", ",".join(sorted(expected["pr"])) or "none"))
    # A configuration counts only with a result in every round on both sides.
    every = set(data["base"][0]) | set(data["pr"][0])
    keys = sorted(k for k in every if all(set(data[s][0].get(k, {})) == expected[s] for s in SIDES))
    incomplete = len(every) - len(keys)
    if not keys:
        sys.exit("no configuration has results in every round of %s/base and %s/pr" % (root, root))
    thr = a.threshold / 100.0
    sources = smoke_sources()
    rows = []
    for k in keys:
        b, p = list(data["base"][0][k].values()), list(data["pr"][0][k].values())
        mb, mp = statistics.median(b), statistics.median(p)
        if mb <= 0 or mp <= 0:
            continue
        nb = max(b) / min(b) - 1 if len(b) > 1 else 0.0
        npr = max(p) / min(p) - 1 if len(p) > 1 else 0.0
        noise = max(nb, npr)
        change = mp / mb - 1
        bar = max(thr, a.noise_factor * noise)
        verdict = "regression" if change > bar else "improvement" if change < -bar else "neutral"
        f = data["pr"][1][k[1]]
        inp = k[0]
        if inp == "smoke_matmul_shapes":
            inp = "smoke: " + sources.get((f["M"], f["K"], f["N"]), "?")
        rows.append(dict(input=inp, mode=f.get("Cache mode", "?"), dtype=f.get("Data type", "?"),
                         phase=phase(int(f["M"])), desc=describe(f), change=change, noise=noise,
                         verdict=verdict, rounds=min(len(b), len(p))))

    def geomean(xs):
        return math.exp(statistics.mean(math.log(1 + x) for x in xs)) - 1 if xs else 0.0

    out = []
    w = out.append
    rec_b, rec_p = run_record(os.path.join(root, "base")), run_record(os.path.join(root, "pr"))
    run = {}
    if os.path.exists(os.path.join(root, "run.txt")):
        for line in open(os.path.join(root, "run.txt")):
            if ":" in line:
                k, v = line.split(":", 1)
                run[k.strip()] = v.strip()
    regs = [r for r in rows if r["verdict"] == "regression"]
    imps = [r for r in rows if r["verdict"] == "improvement"]
    w("## BenchDNN matmul A/B check\n")
    w("Change = PR median / base median - 1 per configuration (negative is faster). A row is a "
      "regression or improvement only when its change exceeds %.1f%% and %g times its noise "
      "(spread over rounds).\n" % (a.threshold, a.noise_factor))
    w("| | base | PR |")
    w("|---|---|---|")
    w("| ZenDNN source HEAD | `%s` | `%s` |" % tuple(
        rec.get("zendnn_source_head", rec.get("zendnn_commit", "?")) for rec in (rec_b, rec_p)))
    w("| BenchDNN binary | `%s` | `%s` |" % (rec_b.get("benchdnn", "?").rsplit("(", 1)[-1].rstrip(")"),
                                            rec_p.get("benchdnn", "?").rsplit("(", 1)[-1].rstrip(")")))
    if run.get("base_env", "-") != "-" or run.get("pr_env", "-") != "-":
        w("| environment | `%s` | `%s` |" % (run.get("base_env", "-"), run.get("pr_env", "-")))
    w("")
    w("Setup: tier %s, %s rounds, %s threads, `ZENDNNL_MATMUL_ALGO=%s`, modes %s, dtypes %s, "
      "iterations %s; preloaded `%s`; THP `%s`; governor `%s`; socket CPUs busy outside the run "
      "per round: %s." % (
          run.get("tier", "?"), run.get("repeats", "?"), run.get("threads", "?"), run.get("algo", "?"),
          run.get("modes", "?"), run.get("dtypes", "?"), run.get("iterations", "?"),
          ", ".join(os.path.basename(x) for x in rec_p.get("LD_PRELOAD", "").split(":") if x) or "none",
          rec_p.get("thp", "?"),
          rec_p.get("governor", "?"), run.get("busy_socket_cpus", "?")))
    noises = sorted(r["noise"] for r in rows)
    w("\n**%d configurations: %d regressions, %d improvements; geomean change %s; median noise "
      "%s, 90th-percentile noise %s.**%s\n" % (
          len(rows), len(regs), len(imps), pct(geomean([r["change"] for r in rows])),
          pct(noises[len(noises) // 2]), pct(noises[min(len(noises) - 1, int(0.9 * len(noises)))]),
          (" **%d configurations are incomplete** (missing in a round or on one side) and not "
           "compared." % incomplete) if incomplete else ""))
    if len(expected["pr"]) < 2:
        w("**One round only: no noise estimate; changes are judged by the threshold alone.**\n")

    w("### By input, cache mode and dtype\n")
    w("| input | mode | dtype | rows | geomean change | regressions | improvements | worst |")
    w("|---|---|---|---|---|---|---|---|")
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["input"], r["mode"], r["dtype"])].append(r)
    for (inp, mode, dt), rs in sorted(groups.items()):
        worst = max(rs, key=lambda r: r["change"])
        w("| %s | %s | %s | %d | %s | %d | %d | %s (%s) |" % (
            inp, mode, dt, len(rs), pct(geomean([r["change"] for r in rs])),
            sum(r["verdict"] == "regression" for r in rs), sum(r["verdict"] == "improvement" for r in rs),
            pct(worst["change"]), worst["desc"]))
    w("\n### By phase and cache mode\n")
    w("| phase | mode | rows | geomean change | regressions | improvements |")
    w("|---|---|---|---|---|---|")
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["phase"], r["mode"])].append(r)
    for (ph, mode), rs in sorted(groups.items()):
        w("| %s | %s | %d | %s | %d | %d |" % (
            ph, mode, len(rs), pct(geomean([r["change"] for r in rs])),
            sum(r["verdict"] == "regression" for r in rs), sum(r["verdict"] == "improvement" for r in rs)))
    for title, sel, rev in (("Regressions", regs, True), ("Improvements", imps, False)):
        if not sel:
            continue
        w("\n### %s (top %d)\n" % (title, min(a.top, len(sel))))
        w("| input | mode | configuration | change | noise |")
        w("|---|---|---|---|---|")
        for r in sorted(sel, key=lambda r: r["change"], reverse=rev)[:a.top]:
            w("| %s | %s | %s | %s | %s |" % (r["input"], r["mode"], r["desc"], pct(r["change"]), pct(r["noise"])))
    report = "\n".join(out) + "\n"
    with open(os.path.join(root, "ab_report.md"), "w") as f:
        f.write(report)
    with open(os.path.join(root, "ab_rows.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["input", "mode", "dtype", "phase", "desc", "change", "noise",
                                           "verdict", "rounds"])
        wr.writeheader()
        wr.writerows(rows)
    print(report)
    print("wrote %s and %s" % (os.path.join(root, "ab_report.md"), os.path.join(root, "ab_rows.csv")),
          file=sys.stderr)
    if a.fail_on_regression:
        if regs:
            return 1
        if incomplete:
            print("incomplete comparison: %d configurations missing in a round or on one side"
                  % incomplete, file=sys.stderr)
            return 2
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--threshold", type=float, default=3.0,
                        help="smallest change counted, in percent (default 3)")
    common.add_argument("--noise-factor", type=float, default=3.0,
                        help="a change must also exceed this many times its noise (default 3)")
    common.add_argument("--top", type=int, default=10, help="rows listed per regression/improvement table")
    common.add_argument("--fail-on-regression", action="store_true",
                        help="exit 1 when any configuration regressed, 2 when none did but "
                             "the comparison is incomplete")
    r = sub.add_parser("run", parents=[common], help="run base and PR, then report")
    r.add_argument("--base-bin", required=True, help="BenchDNN binary built from the merge base")
    r.add_argument("--pr-bin", required=True, help="BenchDNN binary built from the PR")
    r.add_argument("--base-env", action="append", metavar="NAME=VALUE", help="environment of the base runs")
    r.add_argument("--pr-env", action="append", metavar="NAME=VALUE", help="environment of the PR runs")
    r.add_argument("--base-prepack", choices=("true", "false"),
                   help="--weights_prepack of the base runs (default: the binary's)")
    r.add_argument("--pr-prepack", choices=("true", "false"),
                   help="--weights_prepack of the PR runs (default: the binary's)")
    r.add_argument("--tier", choices=("smoke", "full"), default="smoke")
    r.add_argument("--input", action="append", help="input file instead of the tier's (repeatable)")
    r.add_argument("--modes", default="warm,hot", help="cache modes (default warm,hot)")
    r.add_argument("--dtypes", default="bf16,int8_per_token,int4_dyn_per_group",
                   help="dtype sweep (default bf16,int8_per_token,int4_dyn_per_group)")
    r.add_argument("--m-sweep", help="M sweep of the template files (default 1:32:512:2048)")
    r.add_argument("--algo", default="3", help="ZENDNNL_MATMUL_ALGO (default 3)")
    r.add_argument("--threads", type=int, default=32, help="OpenMP threads (default 32)")
    r.add_argument("--repeats", type=int, default=3, help="interleaved rounds (default 3)")
    r.add_argument("--max-iters", type=int, default=100,
                   help="cap on a plain input row's iterations (default 100)")
    r.add_argument("--max-warmup", type=int, default=20,
                   help="cap on a plain input row's warm-up iterations (default 20)")
    r.add_argument("-o", "--outdir", required=True)
    r.set_defaults(fn=cmd_run)
    q = sub.add_parser("report", parents=[common], help="report a run directory")
    q.add_argument("dir", help="run directory (with base/ and pr/)")
    q.set_defaults(fn=cmd_report)
    a = p.parse_args()
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
