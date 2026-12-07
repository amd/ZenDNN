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
"""Writes the smoke subset of the matmul performance check.

From each of the six input files of the full check it takes a fixed number of
distinct shapes, evenly spaced by size among those with at most 256 MiB of bf16
weights and 100 GFLOP per call, so the subset spans small to large in every
file: the template files (M = 1 rows meant for an M sweep) give their
(K, N) at M = 1, 32 and 512, the model files their own (M, K, N). The output
is a plain BenchDNN input file meant for a dtype sweep (--dtype_sweep), with
no M sweep. Run it again when the source files change:

    python3 scripts/benchdnn_smoke_shapes.py \\
        > benchdnn/input/matmul/benchmark_sweep/smoke_matmul_shapes.txt
"""
import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT = os.path.join(REPO, "benchdnn", "input", "matmul")
# (file under benchdnn/input/matmul, shapes to take, is a template file)
SOURCES = (
    ("benchmark_sweep/llm_matmul_shapes.txt", 12, True),
    ("benchmark_sweep/non_llm_matmul_shapes.txt", 4, True),
    ("benchmark_sweep/prefill_vision_kn_shapes.txt", 6, True),
    ("pytorch_hugging_face_matmul.txt", 10, False),
    ("pytorch_timm_matmul.txt", 10, False),
    ("pytorch_torchbench_matmul.txt", 10, False),
)
TEMPLATE_M = (1, 32, 512)
ITERS, WARMUP = 50, 10
# Larger shapes cost minutes per round (a warm pool keeps three copies of the
# weights and their packed forms); the full tier covers them.
MAX_WEIGHT_BYTES = 256 << 20  # as bf16
MAX_GFLOP = 100


def shapes(path, template):
    """Distinct (K, N) of a template file, or (M, K, N) of a model file."""
    out = []
    seen = set()
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            fields = [x.strip() for x in line.split(",")]
            try:
                if template:
                    key = (int(fields[1]), int(fields[2]))
                else:
                    key = (int(fields[1]), int(fields[2]), int(fields[3]))
            except (IndexError, ValueError):
                continue
            if key not in seen:
                seen.add(key)
                out.append(key)
    return out


def spaced(items, count, size):
    """count items evenly spaced over items sorted by size (all if fewer)."""
    items = sorted(items, key=lambda s: (size(s), s))
    if len(items) <= count:
        return items
    step = (len(items) - 1) / (count - 1)
    return [items[round(i * step)] for i in range(count)]


def row(m, k, n):
    return ("%d, %d, %d, %d, bf16:bf16:bf16, false, , , , aocl_dlp_blocked, true, "
            "false, false, 1.0, 0.0, none, 0, f32, %d" % (m, k, n, ITERS, WARMUP))


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    lines = [
        "# Smoke subset of the matmul performance check (scripts/benchdnn_ab_compare.py).",
        "# Written by scripts/benchdnn_smoke_shapes.py from the six input files of the",
        "# full check: distinct shapes evenly spaced by size from each file; the template",
        "# files' (K, N) at M = %s, the model files' own (M, K, N); at most %d MiB of" % (
            ", ".join(map(str, TEMPLATE_M)), MAX_WEIGHT_BYTES >> 20),
        "# bf16 weights and %d GFLOP per call (the full tier covers larger shapes)." % MAX_GFLOP,
        "# Run with --dtype_sweep (and no --m_sweep); the kernel is set by",
        "# ZENDNNL_MATMUL_ALGO.",
        "#",
        "# Format: M, K, N, iters, src:wei:dst, bias, bias_dt, postOp, postOp_dt, kernel,"
        " weights_const, transA, transB, alpha, beta, wei_scale_gran, wei_group_size,"
        " wei_scale_dt, warmup_iters",
    ]
    for name, count, template in SOURCES:
        found = [s for s in shapes(os.path.join(INPUT, name), template)
                 if s[-2] * s[-1] * 2 <= MAX_WEIGHT_BYTES
                 and 2 * (max(TEMPLATE_M) if template else s[0]) * s[-2] * s[-1] <= MAX_GFLOP * 1e9]
        if not found:
            sys.exit("no shapes in %s" % name)
        lines.append("")
        lines.append("# %s" % name)
        if template:
            for k, n in spaced(found, count, lambda s: s[0] * s[1]):
                lines.extend(row(m, k, n) for m in TEMPLATE_M)
        else:
            for m, k, n in spaced(found, count, lambda s: s[0] * s[1] * s[2]):
                lines.append(row(m, k, n))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
