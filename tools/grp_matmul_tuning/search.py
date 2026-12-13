# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ******************************************************************************
"""The v1 search: a round's candidates per problem from the results so far.

Stages, per problem, each once the previous one has nothing left to time:

1. grid: every one-setting change of space.singles().
2. pairs: pairwise unions of the best value of each of its `top` best
   settings with a significant gain, per scope (call settings pair with call
   settings, plan settings with plan settings: a tuning entry holds one
   scope, see export.py).
3. cross: the candidates with a significant gain on another problem of its
   tuning entry (call settings: same dtype, phase, shape and, matching
   threads, team; plan settings: same dtype, any team), once every such
   problem is past its pairs, so that a winner is judged on all the problems
   it would apply to.

A candidate counts as done once it has a result (results.measured_texts); one
proposed max_attempts times without one (its runs failed) is given up.  The
state is the results store and the round files, so a new search resumes.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from . import settings as S
from . import space as SP
from .problems import Problem
from .planlog import GOOD
from .results import ProblemSummary, measured_texts, summarize

GRID, PAIRS, CROSS = "grid", "pairs", "cross"


def best_settings(ps: Optional[ProblemSummary], p: Problem, min_gain: float, top: int,
                  names: Optional[Sequence[str]] = None) -> Dict[str, List[Dict[str, Any]]]:
    """scope -> the best significant one-setting candidates of p's `top` best settings (best first)."""
    out: Dict[str, List[Dict[str, Any]]] = {S.CALL: [], S.PLAN: []}
    if ps is None:
        return out
    best: Dict[str, Tuple[float, Dict[str, Any]]] = {}
    singles = {SP.text(c): c for c in SP.singles(p, names)}
    for text, cs in ps.cands.items():
        cfg = singles.get(text)
        if cfg is None or not cs.significant(min_gain):
            continue
        (name, _), = cfg.items()
        if name not in best or (cs.ratio, text) < (best[name][0], SP.text(best[name][1])):
            best[name] = (cs.ratio, cfg)
    for name, (_, cfg) in sorted(best.items(), key=lambda kv: (kv[1][0], kv[0])):
        lst = out[S.BY_NAME[name].scope]
        if len(lst) < top:
            lst.append(cfg)
    return out


def significant_texts(ps: Optional[ProblemSummary], min_gain: float) -> List[str]:
    if ps is None:
        return []
    return sorted(t for t, cs in ps.cands.items() if cs.significant(min_gain))


def attempts(rounds: Sequence[Dict[str, Any]], records: Sequence[Dict[str, Any]] = (),
             problems: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Dict[str, int]]:
    """pid -> candidate text -> rounds that proposed it, but those whose session for the pid had a built-in
    probe that was not good (a broken driver: its candidates were not tried) and, given the problems'
    definitions (pid -> Problem.to_dict()), those that proposed it for another definition of the pid."""
    broken = {(r.get("round"), r.get("pid")) for r in records
              if r.get("stage") == "search" and r.get("kind") == "probe" and not r.get("text")
              and r.get("status") not in GOOD}
    out: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rounds:
        for pid, entry in r.get("candidates", {}).items():
            if (r.get("round"), pid) in broken:
                continue
            if problems is not None and "problem" in entry and entry["problem"] != problems.get(pid):
                continue
            for t in entry.get("texts", []):
                out[pid][t] += 1
    return out


def plan_round(problems: Sequence[Problem], records: Sequence[Dict[str, Any]], rounds: Sequence[Dict[str, Any]],
               min_gain: float = 0.02, z: float = 2.0, top: int = 3, max_attempts: int = 2,
               names: Optional[Sequence[str]] = None,
               threads: bool = True, ranges: bool = True) -> Dict[str, Tuple[str, List[Dict[str, Any]]]]:
    """pid -> (stage, candidates) of the next round; problems with nothing to time are left out. Cross takes
    a tuning entry's problems as its match holds for them (export.select_winners): a plan entry's on every
    team, a class entry's on every team unless entries match threads, and on its tokens range when ranges."""
    done = measured_texts(records)
    tried = attempts(rounds, records, {p.pid: p.to_dict() for p in problems})
    summ = summarize(records, ("search",), z)

    def todo(p: Problem, cands: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out, seen = [], set()
        for c in cands:
            t = SP.text(c)
            if t and t not in seen and t not in done.get(p.pid, set()) and tried[p.pid][t] < max_attempts:
                seen.add(t)
                out.append(c)
        return out

    early: Dict[str, Tuple[str, List[Dict[str, Any]]]] = {}
    for p in problems:
        g = todo(p, SP.singles(p, names))
        if g:
            early[p.pid] = (GRID, g)
            continue
        best = best_settings(summ.get(p.pid), p, min_gain, top, names)
        pr = todo(p, SP.pairs(best[S.CALL]) + SP.pairs(best[S.PLAN]))
        if pr:
            early[p.pid] = (PAIRS, pr)
    out = dict(early)

    tokens = SP.token_ranges(problems, threads) if ranges else {}

    def class_of(p: Problem) -> Tuple[Any, ...]:
        return (SP.class_of(p, threads), tokens.get(p.pid))
    by_class: Dict[Tuple[Any, ...], List[Problem]] = defaultdict(list)
    by_dtype: Dict[str, List[Problem]] = defaultdict(list)
    for p in problems:
        by_class[class_of(p)].append(p)
        by_dtype[p.dtype].append(p)
    for p in problems:
        if p.pid in early:
            continue
        own: Set[str] = set(SP.searched(p, names))
        cands: List[Dict[str, Any]] = []
        for scope, others in ((S.CALL, by_class[class_of(p)]), (S.PLAN, by_dtype[p.dtype])):
            others = [q for q in others if q.pid != p.pid]
            if any(q.pid in early for q in others):
                continue
            for q in others:
                for t in significant_texts(summ.get(q.pid), min_gain):
                    cfg = SP.parse(t)
                    if S.scope_of(cfg) == scope and set(cfg) <= own:
                        cands.append(cfg)
        cr = todo(p, cands)
        if cr:
            out[p.pid] = (CROSS, cr)
    return out
