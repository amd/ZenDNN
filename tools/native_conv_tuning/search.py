# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ******************************************************************************
"""The search: rounds of candidates against the heuristic, then the confirmation of each winner.

Round k times every problem under its k-th candidate (one tuning file, one benchdnn run). A
problem's best candidate that beats the heuristic by min_gain is confirmed in confirm_runs
alternating runs of the heuristic and the candidate, the median of each kept.
"""
import os
import statistics
import tempfile

from . import candidates
from .backends import benchdnn


def _unique(problems):
    """The problems renamed name_<dt>_n<n> (unique names across files of other types and batch
    sizes; the _x<count> of the name stays), and _<k> after a name that still repeats."""
    out, seen = [], {}
    for p in problems:
        q = type(p)(**{**p.__dict__})
        q.name = f"{p.name}_{p.dt}_n{p.n}"
        k = seen.get(q.name, 0)
        seen[q.name] = k + 1
        if k:
            q.name = f"{q.name}_{k}"
        out.append(q)
    return out


def _one_per_match(problems, threads):
    """The first problem of each planner match: problems that share one (other post-ops) share
    one tuning entry. A grouped or depthwise problem, which native declines, has the match of the
    dense one of its shape and does not stand for it."""
    out, seen = [], set()
    for p in problems:
        m = (tuple(sorted(p.match(threads).items())), p.groups, p.depthwise)
        if m not in seen:
            seen.add(m)
            out.append(p)
    return out


def _entries(problems, configs, threads):
    return [{"match": p.match(threads), "config": c} for p, c in zip(problems, configs) if c]


def tune(problems, bench, threads, schema, rounds=24, seed=0, min_gain=0.03, confirm_runs=3,
         log=print):
    """[(problem, config, heuristic_ms, tuned_ms)] of the confirmed winners."""
    problems = _unique(_one_per_match(problems, threads))
    base_runs = [benchdnn.run(bench, problems, threads) for _ in range(2)]
    base = {p.name: min(r[p.name][0] for r in base_runs if p.name in r) for p in problems
            if all(p.name in r for r in base_runs)}
    untimed = [p.name for p in problems if p.name not in base]
    if untimed:
        log(f"not tuned, no heuristic timing in every baseline run: {', '.join(untimed)}")
    problems = [p for p in problems if p.name in base]
    cands = {p.name: candidates.sample(p, threads, schema, rounds, seed) for p in problems}
    best = {p.name: (base[p.name], "") for p in problems}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "round.json")
        for k in range(rounds):
            configs = [cands[p.name][k] if k < len(cands[p.name]) else "" for p in problems]
            if not any(configs):
                break
            benchdnn.write_tuning(path, _entries(problems, configs, threads))
            res = benchdnn.run(bench, problems, threads, path)
            for p, c in zip(problems, configs):
                if c and p.name in res and res[p.name][0] < best[p.name][0]:
                    best[p.name] = (res[p.name][0], c)
            log(f"round {k + 1}/{rounds}: {len(res)} problems timed")
        # Confirmation: alternate the heuristic and the winners.
        winners = [p for p in problems if best[p.name][1]
                   and best[p.name][0] < base[p.name] * (1.0 - min_gain)]
        if not winners:
            return []
        benchdnn.write_tuning(path, _entries(winners, [best[p.name][1] for p in winners],
                                             threads))
        h_runs, t_runs = [], []
        for _ in range(confirm_runs):
            h_runs.append(benchdnn.run(bench, winners, threads))
            t_runs.append(benchdnn.run(bench, winners, threads, path))
    out = []
    for p in winners:
        h_ms = [r[p.name][0] for r in h_runs if p.name in r]
        t_ms = [r[p.name][0] for r in t_runs if p.name in r]
        if not h_ms or not t_ms:
            log(f"{p.name}: no confirmation timing (dropped)")
            continue
        h, t = statistics.median(h_ms), statistics.median(t_ms)
        keep = t < h * (1.0 - min_gain)
        log(f"{p.name}: heuristic {h:.4f} ms, {best[p.name][1]}: {t:.4f} ms "
            f"({'kept' if keep else 'dropped'})")
        if keep:
            out.append((p, best[p.name][1], h, t))
    return out
