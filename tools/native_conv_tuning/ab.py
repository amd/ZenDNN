# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ******************************************************************************
"""A/B of a tuning file against the heuristic: alternating runs, per-problem medians, and the total
weighted by each problem's count in its network (the x<count> suffix of its name)."""
import re
import statistics

from .backends import benchdnn
from .search import _unique


def count_of(name):
    m = re.search(r"_x(\d+)", name)
    return int(m.group(1)) if m else 1


def ab(problems, bench, threads, tuning_file, runs=3, log=print):
    """(heuristic total ms, tuned total ms) over the problems, weighted by count."""
    problems = _unique(problems)
    h_runs, t_runs = [], []
    for _ in range(runs):
        h_runs.append(benchdnn.run(bench, problems, threads))
        t_runs.append(benchdnn.run(bench, problems, threads, tuning_file))
    th = tt = 0.0
    for p in problems:
        if not all(p.name in r for r in h_runs + t_runs):
            continue
        h = statistics.median(r[p.name][0] for r in h_runs)
        t = statistics.median(r[p.name][0] for r in t_runs)
        c = count_of(p.name)
        th += c * h
        tt += c * t
        log(f"{p.name:24s} heuristic {h:8.4f}  tuned {t:8.4f}  ratio {t / h:5.3f}")
    log(f"TOTAL heuristic {th:.3f} ms  tuned {tt:.3f} ms  ratio {tt / max(th, 1e-9):.3f}")
    return th, tt
