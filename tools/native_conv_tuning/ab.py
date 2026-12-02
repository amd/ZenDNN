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


def tuned_names(bench, problems, threads, tuning_file, log=print):
    """The problems whose plan under tuning_file comes of it (source=tuned), untimed; the planner's
    lines of the file (why it ignored the file or skipped an entry) logged."""
    text = benchdnn.plan_text(bench, problems, threads, tuning_file)
    for line in text.splitlines():
        if "ZENDNNL_CONV_NATIVE_TUNING_FILE" in line:
            log(line.strip())
    plans, _ = benchdnn.parse_plans(text)
    return {name for name, plan in plans.items() if " source=tuned" in plan}


def ab(problems, bench, threads, tuning_file, runs=3, log=print):
    """(heuristic total ms, tuned total ms) over the problems, weighted by count; None, untimed,
    when no problem's plan comes of the file (the planner ignored it, or no entry matches)."""
    problems = _unique(problems)
    tuned = tuned_names(bench, problems, threads, tuning_file, log)
    if not tuned:
        log(f"{tuning_file}: no problem's plan at {threads} threads comes of the file (the "
            "planner ignored it, or no entry matches): nothing to compare")
        return None
    h_runs, t_runs = [], []
    for _ in range(runs):
        h_runs.append(benchdnn.run(bench, problems, threads))
        t_runs.append(benchdnn.run(bench, problems, threads, tuning_file))
    th = tt = 0.0
    for p in problems:
        if not all(p.name in r for r in h_runs + t_runs):
            # A failed run, or a call native declined (another algorithm's time).
            log(f"{p.name:24s} left out: not timed natively in every run")
            continue
        h = statistics.median(r[p.name][0] for r in h_runs)
        t = statistics.median(r[p.name][0] for r in t_runs)
        c = count_of(p.name)
        th += c * h
        tt += c * t
        note = "" if p.name in tuned else "  (no entry: the heuristic's plan both times)"
        log(f"{p.name:24s} heuristic {h:8.4f}  tuned {t:8.4f}  ratio {t / h:5.3f}{note}")
    log(f"TOTAL heuristic {th:.3f} ms  tuned {tt:.3f} ms  ratio {tt / max(th, 1e-9):.3f}")
    return th, tt
