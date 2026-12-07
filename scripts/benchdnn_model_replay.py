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
"""Replay a model's matmul calls in BenchDNN and find the cache mode that
predicts them.

  extract LOG -o DIR
      LOG is the output of a model run with ZENDNNL_ENABLE_PROFILER=1 and
      ZENDNNL_PROFILE_LOG_LEVEL=4: one "LOWOHA matmul_direct:" line per call,
      with its shape, types, kernel, weight address and time. Writes
        DIR/model_calls.csv   one row per call class (shape, types, kernel):
                              calls, layers (distinct weights), the model's
                              median / p10 / p90 time, weight bytes, and the
                              median reuse distance: the bytes of other
                              weights read between two uses of one weight
        DIR/replay_input.txt  BenchDNN input file, one row per 2D class
                              without a gated activation
        DIR/replay.sh         the BenchDNN runs to compare: hot, warm, cold
  compare DIR/model_calls.csv RESULT [RESULT ...]
      RESULT is a BenchDNN CSV (timings_*.csv) or its stdout, from runs of
      replay_input.txt. Prints, per call class, the model's time and each
      mode's median, the classes not compared and their share of the model's
      time, then each mode's error over the compared classes and by phase.

Run the replay with the model's thread count, CPU binding and allocator.
"""

import argparse
import bisect
import collections
import csv
import math
import os
import re
import statistics
import sys

PROFILE_LINE = re.compile(r"LOWOHA matmul_direct:\s*(.*)$")
FIELD = re.compile(r"(\w+)=(\[[^\]]*\]|[^,]*)")
TIME = re.compile(r"([0-9.eE+-]+)\s*(ms|us|s)?")

# Bytes per element; s4/u4 pack two values per byte.
TYPE_BYTES = {"f32": 4, "bf16": 2, "f16": 2, "s8": 1, "u8": 1, "s4": 0.5,
              "u4": 0.5, "s32": 4}
# Kernels BenchDNN can request by name; any other runs on the library's own
# choice ("none"), as the model's call did.
BENCHDNN_KERNELS = {"aocl_dlp_blocked", "onednn_blocked", "native_brgemm_blocked",
                    "aocl_dlp", "onednn", "native_brgemm", "batched_sgemm",
                    "auto", "auto_tuner", "dynamic_dispatch", "reference"}
CLASS_FIELDS = ("m", "k", "n", "batch", "batch_b", "dtypes", "bias_dt", "post_ops",
                "post_op_dt", "trans_a", "trans_b", "layout", "dynamic_quant", "gated_act",
                "kernel", "alpha", "beta", "weights_const")
# Post-ops whose operands the profile line does not describe: clip's bounds,
# and a binary operand's shape (BenchDNN always builds it M x N).
UNREPLAYABLE_POST_OPS = ("clip", "binary_")


def is_gated(row):
    return str(row.get("gated_act", "none")).strip().lower() not in ("", "none")


def layout(m, k, n, trans_a, trans_b, lda, ldb, ldc):
    """"packed" when the leading dimensions are those of dense operands (as
    BenchDNN allocates them), else lda:ldb:ldc."""
    dense = (m if trans_a == "true" else k, k if trans_b == "true" else n, n)
    try:
        lds = tuple(int(x) for x in (lda, ldb, ldc))
    except ValueError:
        return "packed"  # not logged
    return "packed" if lds == dense else "%d:%d:%d" % lds


def replay_skip_reason(row, min_calls=1):
    """Why a call class is not replayed (forms BenchDNN rows cannot express),
    or None."""
    if int(row["batch"]) > 1:
        return "batched"
    if is_gated(row):
        return "gated activation"
    if str(row.get("layout", "packed")) != "packed":
        return "strided operands (lda:ldb:ldc %s)" % row["layout"]
    ops = [o for o in str(row.get("post_ops", "")).lower().split(":") if o]
    bad = [o for o in ops if o.startswith(UNREPLAYABLE_POST_OPS)]
    if bad:
        return "post-op %s (operands not logged)" % bad[0]
    if int(row["calls"]) < min_calls:
        return "fewer than %d calls" % min_calls
    return None


def to_ms(text):
    match = TIME.match(text.strip())
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2) or "ms"
    return value * {"ms": 1.0, "us": 1e-3, "s": 1e3}[unit]


def parse_calls(path):
    """The matmul calls of a profiler log, in order."""
    calls = []
    with open(path, errors="replace") as log:
        for line in log:
            match = PROFILE_LINE.search(line)
            if not match:
                continue
            f = {k: v.strip() for k, v in FIELD.findall(match.group(1))}
            try:
                ms = to_ms(f["time"])
                m, n, k = int(f["M"]), int(f["N"]), int(f["K"])
            except (KeyError, ValueError):
                continue
            if ms is None:
                continue
            # The profiler joins several post-ops with commas; BenchDNN rows
            # are comma-separated and join them with colons.
            post_ops = f.get("post_op", "[none]").strip("[]").replace(" ", "").replace(",", ":")
            post_op_dt = (f.get("post_op_dtype", "[none]").strip("[]").replace(" ", "")
                          .replace(",", ":"))
            bias = f.get("bias", "false") == "true"
            batch_b = int(f.get("Batch_B", "1") or 1)
            calls.append(dict(
                m=m, k=k, n=n,
                batch=max(int(f.get("Batch_A", "1") or 1), batch_b), batch_b=batch_b,
                dtypes="%s:%s:%s" % (f.get("input_dtype", "?"), f.get("weight_dtype", "?"),
                                     f.get("output_dtype", "?")),
                bias_dt=f.get("bias_dtype", "none") if bias else "none",
                post_ops="" if post_ops in ("", "none") else post_ops,
                post_op_dt="" if post_op_dt in ("", "none") else post_op_dt,
                trans_a=f.get("transA", "false"), trans_b=f.get("transB", "false"),
                layout=layout(m, k, n, f.get("transA", "false"), f.get("transB", "false"),
                              f.get("lda", ""), f.get("ldb", ""), f.get("ldc", "")),
                dynamic_quant=f.get("dynamic_quant", "false"),
                gated_act=f.get("gated_act", "none") or "none",
                kernel=f.get("kernel", "none"),
                alpha=f.get("alpha", "1"), beta=f.get("beta", "0"),
                weights_const=f.get("is_weights_const", "true"),
                weight=f.get("weight_address", ""), ms=ms))
    return calls


def weight_bytes(call):
    """Bytes of one call's weights: a weight broadcast over the source's batch
    is stored once."""
    wei = call["dtypes"].split(":")[1]
    return int(call["k"] * call["n"] * call["batch_b"] * TYPE_BYTES.get(wei, 2))


def reuse_distances(calls):
    """For each call, the bytes of distinct other weights read since the
    previous call on the same weight (None for a first use): an LRU stack
    distance, over a Fenwick tree of each weight's bytes at its last use."""
    size = len(calls)
    tree = [0] * (size + 1)

    def add(i, v):
        i += 1
        while i <= size:
            tree[i] += v
            i += i & -i

    def prefix(i):  # sum of positions [0, i)
        s = 0
        while i > 0:
            s += tree[i]
            i -= i & -i
        return s

    last = {}
    out = []
    for i, call in enumerate(calls):
        key, size_b = call["weight"], weight_bytes(call)
        seen = last.get(key)
        if seen is None:
            out.append(None)
        else:
            j, old_b = seen
            out.append(prefix(i) - prefix(j + 1))
            add(j, -old_b)
        add(i, size_b)
        last[key] = (i, size_b)
    return out


def percentile(sorted_values, q):
    if not sorted_values:
        return 0.0
    rank = max(1, math.ceil(q * len(sorted_values)))
    return sorted_values[rank - 1]


def quant_fields(call, args):
    """BenchDNN's weight and source scale fields for a call's types. The
    profile does not print scale granularity, so these follow --wei-scale and
    --src-scale (defaults: per-channel W8A8 with per-token dynamic sources,
    and group-128 INT4)."""
    src, wei, _ = call["dtypes"].split(":")
    dyn = call["dynamic_quant"] == "true"
    if wei == "s8":
        gran, group = args.wei_scale_s8
    elif wei in ("s4", "u4"):
        gran, group = args.wei_scale_s4
    else:
        return "none", "0", "f32", "false", "", "0", ""
    if dyn:
        src_gran, src_group = args.src_scale
        return gran, str(group), "bf16", "true", src_gran, str(src_group), "f32"
    return gran, str(group), "bf16", "false", "", "0", ""


def scale_spec(text):
    if text.startswith("group:"):
        return "group", int(text.split(":")[1])
    if text.startswith("per-group:"):
        return "per-group", int(text.split(":")[1])
    return text, 0


def extract(args):
    calls = parse_calls(args.log)
    if not calls:
        sys.exit("no 'LOWOHA matmul_direct:' profile lines in %s; run the model "
                 "with ZENDNNL_ENABLE_PROFILER=1 ZENDNNL_PROFILE_LOG_LEVEL=4" % args.log)
    distances = reuse_distances(calls)
    groups = collections.OrderedDict()
    for call, dist in zip(calls, distances):
        key = tuple(call[f] for f in CLASS_FIELDS)
        g = groups.setdefault(key, dict(times=[], weights=set(), reuse=[]))
        g["times"].append(call["ms"])
        g["weights"].add(call["weight"])
        if dist is not None:
            g["reuse"].append(dist)

    footprint = {}
    for call in calls:
        footprint.setdefault(call["weight"], weight_bytes(call))
    footprint_bytes = sum(footprint.values())

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for key, g in groups.items():
        times = sorted(g["times"])
        row = dict(zip(CLASS_FIELDS, key))
        row.update(calls=len(times), layers=len(g["weights"]),
                   median_ms=statistics.median(times), p10_ms=percentile(times, 0.1),
                   p90_ms=percentile(times, 0.9), total_ms=sum(times),
                   weight_bytes=weight_bytes(row),
                   median_reuse_bytes=int(statistics.median(g["reuse"])) if g["reuse"] else "")
        rows.append(row)
    rows.sort(key=lambda r: -r["total_ms"])
    with open(os.path.join(args.out, "model_calls.csv"), "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    replay, skipped = [], collections.Counter()
    for r in rows:
        reason = replay_skip_reason(r, args.min_calls)
        if reason:
            skipped[reason.split(" (")[0]] += 1
            continue
        iters = int(min(1000, max(20, math.ceil(args.budget_ms / max(r["median_ms"], 1e-3)))))
        kernel = r["kernel"] if r["kernel"] in BENCHDNN_KERNELS else "none"
        q = quant_fields(r, args)
        bias = r["bias_dt"] != "none"
        # BenchDNN takes one data type, for the binary post-ops.
        binary_dt = next((t for t in r["post_op_dt"].split(":") if t not in ("", "none")), "")
        replay.append(", ".join(str(x) for x in (
            r["m"], r["k"], r["n"], iters, r["dtypes"], "true" if bias else "false",
            r["bias_dt"] if bias else "", r["post_ops"], binary_dt, kernel,
            r["weights_const"], r["trans_a"], r["trans_b"], r["alpha"], r["beta"], q[0], q[1], q[2],
            max(10, iters // 5), q[3], q[4], q[5], q[6])))
    with open(os.path.join(args.out, "replay_input.txt"), "w") as out:
        out.write("# BenchDNN replay of %s: %d call classes (%d skipped%s)\n" % (
            os.path.basename(args.log), len(replay), sum(skipped.values()),
            "".join(", %d %s" % (n, why) for why, n in sorted(skipped.items()))))
        out.write("\n".join(replay) + "\n")
    with open(os.path.join(args.out, "replay.sh"), "w") as out:
        out.write("#!/bin/bash\n# Run with the model's OMP_NUM_THREADS, CPU binding and "
                  "allocator.\nset -e\n"
                  "BIN=\"${BENCHDNN_BIN:-benchdnn}\"\n"
                  "# A relative path is the caller's; a bare name is looked up in PATH.\n"
                  "case \"$BIN\" in\n"
                  "  /*) ;;\n"
                  "  */*) BIN=\"$(cd \"$(dirname \"$BIN\")\" && pwd)/$(basename \"$BIN\")\" ;;\n"
                  "esac\n"
                  "cd \"$(dirname \"$0\")\"\n"
                  "for mode in hot warm cold; do\n"
                  "  \"$BIN\" --op=matmul --lowoha=true --input_file=replay_input.txt "
                  "--cache_mode=$mode > bench_$mode.txt 2>&1\ndone\n")
    os.chmod(os.path.join(args.out, "replay.sh"), 0o755)

    total = sum(r["total_ms"] for r in rows)
    print("%d matmul calls, %.1f ms, %d classes; weights %.1f MiB over %d distinct "
          "addresses" % (len(calls), total, len(rows), footprint_bytes / 2**20, len(footprint)))
    print("wrote %s/{model_calls.csv,replay_input.txt,replay.sh}" % args.out)
    print("\n%6s %6s %6s %-15s %-17s %6s %7s %9s %10s %12s" % (
        "M", "K", "N", "types", "kernel", "calls", "layers", "median_ms", "%_of_time",
        "reuse_MiB"))
    for r in rows[:args.top]:
        reuse = "%.1f" % (r["median_reuse_bytes"] / 2**20) if r["median_reuse_bytes"] != "" else "-"
        print("%6d %6d %6d %-15s %-17s %6d %7d %9.4f %9.1f%% %12s" % (
            r["m"], r["k"], r["n"], r["dtypes"], r["kernel"][:17], r["calls"], r["layers"],
            r["median_ms"], 100 * r["total_ms"] / total, reuse))


def flag(text):
    return str(text).strip().lower() in ("1", "true")


def post_ops_key(text):
    text = str(text).strip().lower().replace(" ", "").replace(",", ":")
    return "" if text in ("", "none") else text


def number(text, default):
    try:
        return float(str(text).strip() or default)
    except ValueError:
        return float(default)


def dtype_key(text):
    """A data type field, or "" for none."""
    text = str(text).strip().lower()
    return "" if text in ("", "none") else text


def binary_dtype_key(text):
    """The one binary post-op data type a replay row carries: the first of a
    call's post-op data types."""
    return next((t for t in (dtype_key(x) for x in str(text).split(":")) if t), "")


def call_key(m, k, n, dtypes, bias, bias_dt, post_ops, post_op_dt, trans_a, trans_b,
             alpha, beta, weights_const, dynamic_quant):
    """What identifies a call class on both sides of a comparison (the kernel
    is matched separately)."""
    bias = flag(bias)
    return (int(m), int(k), int(n), str(dtypes).strip(), bias,
            dtype_key(bias_dt) if bias else "", post_ops_key(post_ops),
            binary_dtype_key(post_op_dt), flag(trans_a), flag(trans_b),
            number(alpha, 1), number(beta, 0), flag(weights_const), flag(dynamic_quant))


def read_bench(path):
    """(cache mode, call_key(), kernel name) -> median ms, from a BenchDNN
    result CSV (header row) or its stdout summary lines."""
    out = {}
    with open(path, errors="replace") as f:
        text = f.read().splitlines()
    header_at = next((i for i, l in enumerate(text) if l.startswith("M, K, N")
                      or l.startswith("Model_Name, M, K, N")), None)
    if header_at is not None:
        reader = csv.reader(text[header_at:], skipinitialspace=True)
        header = [h.strip() for h in next(reader)]
        col = {h: i for i, h in enumerate(header)}

        def get(r, name, default=""):
            return r[col[name]] if name in col else default

        for r in reader:
            if len(r) < len(header) - 3 or not r[col["M"]].strip().isdigit():
                continue
            mode = get(r, "Cache mode", "hot").strip()
            median = (float(r[col["Median time (ms)"]]) if "Median time (ms)" in col
                      else float(r[col["Avg time (ms)"]]))
            key = call_key(r[col["M"]], r[col["K"]], r[col["N"]], r[col["Data type"]],
                           r[col["Bias Enabled"]], get(r, "Bias Data type"),
                           r[col["Post Operation"]], get(r, "PostOp Data type"),
                           r[col["isTransA"]], r[col["isTransB"]], r[col["Alpha"]],
                           r[col["Beta"]], r[col["isWeightsConst"]],
                           get(r, "Src Dynamic Quant", "0"))
            out[(mode, key, r[col["Kernel name"]].strip())] = median
        return out
    # The console output says, in the [WEIGHTS] line before a config's rows,
    # whether its first layer ran on prepacked weights.
    prepacked = False
    for line in text:
        if line.startswith("[WEIGHTS]"):
            note = line[len("[WEIGHTS]"):].strip()
            if note.startswith("layer "):
                if not note.startswith("layer 0:"):
                    continue
                note = note[len("layer 0:"):].strip()
            prepacked = note.startswith("prepacked")
            continue
        f = [x.strip() for x in line.split(",")]
        if len(f) < 25 or not all(x.isdigit() for x in f[:4]) or f[-3] not in (
                "hot", "warm", "cold"):
            continue
        key = call_key(f[0], f[1], f[2], f[4], f[5], f[6], f[7], f[8], f[11], f[12],
                       f[13], f[14], f[10], f[19])
        out[(f[-3], key, f[9] + (PREPACKED if prepacked else ""))] = float(f[-2])
    return out


# Marks a kernel name read from a row whose weights were prepacked.
PREPACKED = "+prepacked"


def match_kernel(by_kernel, model_kernel):
    """The BenchDNN time for a model class among its rows by kernel name. A
    named kernel must match; a native_brgemm class also takes a prepacked row
    of native_brgemm_blocked, the reader BenchDNN reports for a native prepack
    (a raw row of it differs: it may read the library's persistent cache). A
    class replayed on the library's own choice ("none") takes the one kernel
    the replay ran, which BenchDNN may report by its executed name. None when
    missing or ambiguous."""
    by_name = {}
    for kernel, ms in by_kernel.items():
        by_name.setdefault(kernel.split(PREPACKED)[0], ms)
    if model_kernel in BENCHDNN_KERNELS:
        if model_kernel in by_name:
            return by_name[model_kernel]
        if model_kernel == "native_brgemm":
            return by_kernel.get("native_brgemm_blocked" + PREPACKED)
        return None
    if "none" in by_name:
        return by_name["none"]
    return next(iter(by_name.values())) if len(by_name) == 1 else None


def compare(args):
    with open(args.model_calls, newline="") as f:
        model = [r for r in csv.DictReader(f)]
    bench = collections.defaultdict(lambda: collections.defaultdict(dict))
    for path in args.results:
        for (mode, key, kernel), ms in read_bench(path).items():
            bench[mode][key][kernel] = ms  # mode -> key -> kernel -> ms
    labels = [l for l in ("hot", "warm", "cold") if l in bench]
    if not labels:
        sys.exit("no BenchDNN results parsed")

    def phase(m):
        return "decode (M<=32)" if m <= 32 else "mid (M<=256)" if m <= 256 else "prefill (M>256)"

    errors = {l: collections.defaultdict(list) for l in labels}
    weighted = {l: [0.0, 0.0] for l in labels}  # sum |err| * time, sum time
    totals = {l: 0.0 for l in labels}
    model_total = 0.0  # calls x median: the prediction totals' reference
    compared_ms = 0.0  # the model's measured time in compared classes
    omitted = []  # (model time, reason, row)
    print("%6s %6s %6s %-15s %6s %10s " % ("M", "K", "N", "types", "calls", "model_ms")
          + " ".join("%10s" % l for l in labels))
    for r in model:
        m, k, n = int(r["m"]), int(r["k"]), int(r["n"])
        r.setdefault("batch", "1")
        reason = replay_skip_reason(r)
        if reason is None:
            key = call_key(m, k, n, r["dtypes"], dtype_key(r["bias_dt"]) != "", r["bias_dt"],
                           r["post_ops"], r.get("post_op_dt", ""), r["trans_a"],
                           r["trans_b"], r.get("alpha", ""), r.get("beta", ""),
                           r.get("weights_const", "true"), r.get("dynamic_quant", "false"))
            times = {l: match_kernel(bench[l].get(key, {}), r["kernel"]) for l in labels}
            missing = [l for l in labels if times[l] is None]
            if missing:
                reason = "no %s result" % "/".join(missing)
        if reason:
            omitted.append((float(r["total_ms"]), reason, r))
            continue
        calls, model_ms = int(r["calls"]), float(r["median_ms"])
        model_total += calls * model_ms
        compared_ms += float(r["total_ms"])
        cells = []
        for l in labels:
            ms = times[l]
            err = (ms - model_ms) / model_ms
            errors[l][phase(m)].append(err)
            errors[l]["all"].append(err)
            weighted[l][0] += abs(err) * calls * model_ms
            weighted[l][1] += calls * model_ms
            totals[l] += calls * ms
            cells.append("%10.4f" % ms)
        print("%6d %6d %6d %-15s %6d %10.4f " % (m, k, n, r["dtypes"], calls, model_ms)
              + " ".join(cells))
    all_total = compared_ms + sum(t for t, _, _ in omitted)
    if omitted:
        print("\nNot compared: %d of %d classes, %.1f%% of the model's matmul time:" % (
            len(omitted), len(model), 100 * (all_total - compared_ms) / max(all_total, 1e-12)))
        for t, why, r in sorted(omitted, key=lambda o: -o[0])[:10]:
            print("  %6s %6s %6s %-15s %-17s %5.1f%%  %s" % (
                r["m"], r["k"], r["n"], r["dtypes"], r["kernel"][:17],
                100 * t / max(all_total, 1e-12), why))
    if model_total == 0:
        sys.exit("no call class has results for every mode")
    print("\nCompared: %.1f%% of the model's matmul time." % (100 * compared_ms / all_total))
    print("\nError of each mode against the model (BenchDNN median / model median - 1):")
    print("%-18s " % "phase" + " ".join("%22s" % l for l in labels))
    for ph in ("decode (M<=32)", "mid (M<=256)", "prefill (M>256)", "all"):
        if not errors[labels[0]].get(ph):
            continue
        cells = []
        for l in labels:
            e = errors[l][ph]
            cells.append("%+8.1f%% (|%5.1f%%|, n=%d)" % (
                100 * statistics.median(e), 100 * statistics.mean(abs(x) for x in e), len(e)))
        print("%-18s " % ph + " ".join("%22s" % c for c in cells))
    print("%-18s " % "time-weighted |err|" + " ".join(
        "%21.1f%%" % (100 * w[0] / w[1]) for w in (weighted[l] for l in labels)))
    print("%-18s " % "total matmul time" + " ".join(
        "%21.1f%%" % (100 * (totals[l] / model_total - 1)) for l in labels))
    best = min(labels, key=lambda l: weighted[l][0] / weighted[l][1])
    print("\nclosest to the model by time-weighted error: %s" % best)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="profile log -> call classes and a BenchDNN replay")
    e.add_argument("log")
    e.add_argument("-o", "--out", required=True)
    e.add_argument("--min-calls", type=int, default=1,
                   help="skip classes with fewer calls (default 1)")
    e.add_argument("--budget-ms", type=float, default=200.0,
                   help="timed milliseconds per class, which sets its iterations")
    e.add_argument("--top", type=int, default=25, help="classes to print")
    e.add_argument("--wei-scale-s8", type=scale_spec, default=("channel", 0),
                   help="s8 weight scales: channel or group:G (default channel)")
    e.add_argument("--wei-scale-s4", type=scale_spec, default=("group", 128),
                   help="s4/u4 weight scales: channel or group:G (default group:128)")
    e.add_argument("--src-scale", type=scale_spec, default=("per-token", 0),
                   help="dynamic source scales: per-token or per-group:G")
    c = sub.add_parser("compare", help="model times vs BenchDNN cache modes")
    c.add_argument("model_calls")
    c.add_argument("results", nargs="+")
    args = p.parse_args()
    extract(args) if args.cmd == "extract" else compare(args)


if __name__ == "__main__":
    main()
