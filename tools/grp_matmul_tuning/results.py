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
"""Results store (JSONL, appended only) and the statistics.

Every record has kind, session, stage (search | confirm), round, pid, slot,
text (the candidate's settings, "" for the built-in ones), config and ts:

- probe: the run at ZENDNNL_API_LOG_LEVEL=4: status (planlog.GOOD / BAD),
  reason, sig and digest (the plan signature), calls, hash, run, rc.
- timed: one timed run: repeat, pos, status (ok | failed), reason, median_us,
  mad_us, mean_us, min_us, p90_us, passes, and its slot's probe status, sig
  and hash.
- same: a candidate whose probe planned as an earlier slot's (same_as, that
  slot's text): the session script did not time it, its result is that slot's.

A candidate is judged per session against that session's built-in runs, as
native_brgemm_tuning/results.py does: ratio = median(candidate) /
median(built-in) of the runs' median_us, noise = z * sqrt(rel_mad(built-in)^2
+ rel_mad(candidate)^2), and a gain counts only when 1 - ratio exceeds
max(min_gain, noise) in every session; its ratio is the geomean over sessions.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .planlog import APPLIED, BAD, GOOD, UNVERIFIED

FAILED = "failed"
# Good timed runs that give a spread: a session judges no candidate with fewer built-in runs.
MIN_RUNS = 2


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# median, Stat and CandStat follow native_brgemm_tuning/results.py.
def median(xs: Sequence[float]) -> float:
    s = sorted(xs)
    n = len(s)
    if not n:
        return float("nan")
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def geomean(xs: Sequence[float], weights: Optional[Sequence[float]] = None) -> float:
    if not xs:
        return float("nan")
    w = list(weights) if weights is not None else [1.0] * len(xs)
    return math.exp(sum(wi * math.log(x) for wi, x in zip(w, xs)) / sum(w))


class Stat:
    """Median, spread and count of positive samples."""

    __slots__ = ("values", "n", "median", "rel_mad")

    def __init__(self, values: Iterable[float]):
        self.values = sorted(float(v) for v in values)
        self.n = len(self.values)
        self.median = median(self.values)
        if self.n >= 2 and self.median > 0:
            self.rel_mad = 1.4826 * median([abs(v - self.median) for v in self.values]) / self.median
        else:
            self.rel_mad = 0.0


class CandStat:
    """One candidate of one problem across sessions."""

    def __init__(self, text: str, status: str = APPLIED, same_as: Optional[str] = None):
        self.text = text
        self.status = status
        # The text of the slot whose plan it shares ("": the built-in settings), or None.
        self.same_as = same_as
        self.ratios: List[float] = []
        self.noises: List[float] = []
        self.sessions: List[str] = []

    def add(self, session: str, ratio: float, noise: float) -> None:
        self.ratios.append(ratio)
        self.noises.append(noise)
        self.sessions.append(session)

    @property
    def ratio(self) -> float:
        """Geometric mean of the per-session ratios to the built-in settings."""
        return geomean(self.ratios)

    @property
    def noise(self) -> float:
        return max(self.noises) if self.noises else float("inf")

    def significant(self, min_gain: float) -> bool:
        """Faster than the built-in settings beyond the noise in every session."""
        return bool(self.ratios) and all(1.0 - r > max(min_gain, nz) for r, nz in zip(self.ratios, self.noises))

    def regresses(self, min_gain: float) -> bool:
        """Slower than the built-in settings beyond the noise (over its sessions' geomean)."""
        return bool(self.ratios) and self.ratio - 1.0 > max(min_gain, self.noise)


class ProblemSummary:
    def __init__(self, pid: str, problem: Dict[str, Any]):
        self.pid = pid
        self.problem = problem
        self.builtin_us = float("nan")
        self.builtin_noise = 0.0
        self.sessions = 0
        self.cands: Dict[str, CandStat] = {}
        # text -> "status: reason" of the candidates not judged.
        self.excluded: Dict[str, str] = {}
        self.sigs: Dict[str, str] = {}

    def best(self, min_gain: float = 0.0, significant_only: bool = False) -> Optional[CandStat]:
        pool = [c for c in self.cands.values() if c.ratios and (not significant_only or c.significant(min_gain))]
        return min(pool, key=lambda c: (c.ratio, c.text)) if pool else None


class ResultsDB:
    """An append-only JSONL file."""

    def __init__(self, path: str):
        self.path = path

    def append(self, records: Iterable[Dict[str, Any]]) -> int:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        cut = False
        if os.path.exists(self.path) and os.path.getsize(self.path):
            with open(self.path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                cut = f.read(1) != b"\n"
        n = 0
        with open(self.path, "a", encoding="utf-8") as f:
            if cut:
                f.write("\n")
            for r in records:
                r.setdefault("ts", utc_now())
                f.write(json.dumps(r, sort_keys=True) + "\n")
                n += 1
        return n

    def load(self) -> List[Dict[str, Any]]:
        """The records, each once: a session collected again (collect --force, or a crash between the append
        and the collected marker) adds its records twice."""
        if not os.path.exists(self.path):
            return []
        out = []
        seen: Set[Tuple[Any, ...]] = set()
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line cut by an interrupted writer
                if r.get("session") is not None and r.get("kind") is not None:
                    key = (r["session"], r["kind"], r.get("run"), r.get("pid"), r.get("text"), r.get("repeat"))
                    if key in seen:
                        continue
                    seen.add(key)
                out.append(r)
        return out


def _rank(status: str) -> int:
    """Which of two probe verdicts of one candidate stands: a rejection, then applied, then
    unverified, then a failed run (which says nothing about the candidate)."""
    if status == FAILED:
        return 0
    if status == UNVERIFIED:
        return 1
    if status == APPLIED:
        return 2
    return 3


def broken_sessions(records: Iterable[Dict[str, Any]]) -> Set[Tuple[Any, Any]]:
    """(session, pid) of the sessions whose built-in probe was not good: a broken driver or library, which
    says nothing about the candidates, so their records count for nothing."""
    return {(r.get("session"), r.get("pid")) for r in records
            if r.get("kind") == "probe" and not r.get("text") and r.get("status") not in GOOD}


def probe_status(records: Iterable[Dict[str, Any]]) -> Dict[Tuple[str, str], Tuple[str, str]]:
    """(pid, text) -> (status, reason) over the text's probes, those of broken sessions left out."""
    records = list(records)
    broken = broken_sessions(records)
    out: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for r in records:
        if r.get("kind") != "probe" or (r.get("session"), r.get("pid")) in broken:
            continue
        key = (r["pid"], r.get("text", ""))
        st = (r.get("status") or "no_log", r.get("reason", ""))
        if key not in out or _rank(st[0]) > _rank(out[key][0]):
            out[key] = st
    return out


def summarize(records: Sequence[Dict[str, Any]], stages: Sequence[str] = ("search",),
              z: float = 2.0) -> Dict[str, ProblemSummary]:
    """Per problem: the built-in time and noise, and every judged candidate's per-session ratios; sessions
    whose built-in probe was not good count for nothing."""
    recs = [r for r in records if r.get("stage") in stages]
    broken = broken_sessions(recs)
    # A broken session's candidates, and what its built-in probe said, give the reason a candidate with no
    # other result is excluded for.
    broken_why: Dict[str, str] = {}
    broken_texts: Dict[str, Set[str]] = defaultdict(set)
    for r in recs:
        if (r.get("session"), r.get("pid")) not in broken:
            continue
        if r.get("kind") == "probe" and not r.get("text") and r.get("status") not in GOOD:
            broken_why[r["pid"]] = "%s%s" % (r.get("status") or "no_log",
                                              ": " + r["reason"] if r.get("reason") else "")
        elif r.get("text"):
            broken_texts[r["pid"]].add(r["text"])
    recs = [r for r in recs if (r.get("session"), r.get("pid")) not in broken]
    status = probe_status(recs)
    times: Dict[str, Dict[str, Dict[str, List[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    same: Dict[str, Dict[str, Dict[str, str]]] = defaultdict(lambda: defaultdict(dict))
    problems: Dict[str, Dict[str, Any]] = {}
    sigs: Dict[str, Dict[str, str]] = defaultdict(dict)
    for r in recs:
        pid, sid, text = r["pid"], r.get("session", ""), r.get("text", "")
        problems.setdefault(pid, r.get("problem", {}))
        if r.get("kind") == "probe" and r.get("sig"):
            sigs[pid][text] = r["sig"]
        elif r.get("kind") == "timed" and r.get("status") == "ok" and (r.get("median_us") or 0) > 0:
            times[pid][sid][text].append(float(r["median_us"]))
        elif r.get("kind") == "same":
            same[pid][sid][text] = r.get("same_as", "")
    out: Dict[str, ProblemSummary] = {}
    for pid in sorted(set(times) | set(same) | set(broken_texts)):
        ps = ProblemSummary(pid, problems.get(pid, {}))
        ps.sigs = dict(sigs.get(pid, {}))
        b_st, b_why = status.get((pid, ""), (APPLIED, ""))
        defaults: List[Stat] = []
        few: Dict[str, List[str]] = defaultdict(list)
        for sid in sorted(set(times[pid]) | set(same[pid])):
            texts = times[pid][sid]
            if "" not in texts:
                continue
            b = Stat(texts[""])
            defaults.append(b)

            def judged(text: str) -> bool:
                st, why = status.get((pid, text), (UNVERIFIED, "no probe"))
                if st not in GOOD:
                    ps.excluded[text] = "%s%s" % (st, ": " + why if why else "")
                    return False
                if b_st not in GOOD:
                    ps.excluded[text] = "the built-in run: %s%s" % (b_st, ": " + b_why if b_why else "")
                    return False
                return True

            for text, vals in sorted(texts.items()):
                if not text or not judged(text):
                    continue
                c = Stat(vals)
                if b.n < MIN_RUNS:
                    # One built-in run gives no spread, so no noise estimate.
                    few[text].append("%s (%d built-in run)" % (sid, b.n))
                    continue
                # A candidate timed once has no spread of its own: it is taken to be as noisy as the built-in.
                c_mad = c.rel_mad if c.n >= MIN_RUNS else b.rel_mad
                cs = ps.cands.setdefault(text, CandStat(text, status.get((pid, text), (UNVERIFIED, ""))[0]))
                cs.add(sid, c.median / b.median, z * math.sqrt(b.rel_mad ** 2 + c_mad ** 2))
            for text, twin in sorted(same[pid][sid].items()):
                if not judged(text):
                    continue
                cs = ps.cands.setdefault(text, CandStat(text, status.get((pid, text), (UNVERIFIED, ""))[0], twin))
                if not twin:
                    cs.add(sid, 1.0, z * math.sqrt(2.0) * b.rel_mad)
                    continue
                t = ps.cands.get(twin)
                if t is None or sid not in t.sessions:
                    # This session judges it not; its other sessions still do.
                    if not cs.sessions:
                        ps.cands.pop(text, None)
                        ps.excluded[text] = "plans as %s, which has no result in session %s" % (twin, sid)
                    continue
                k = t.sessions.index(sid)
                cs.add(sid, t.ratios[k], t.noises[k])
        for text, where in sorted(few.items()):
            if text not in ps.cands:
                ps.excluded[text] = "fewer than %d good built-in runs in %s" % (MIN_RUNS, ", ".join(where))
        for text in sorted(broken_texts.get(pid, ())):
            if text not in ps.cands and text not in ps.excluded:
                ps.excluded[text] = "the built-in run: %s" % broken_why.get(pid, "not good")
        for text in [t for t in ps.excluded if t in ps.cands]:
            del ps.excluded[text]
        if defaults:
            ps.builtin_us = median([d.median for d in defaults])
            ps.builtin_noise = max(d.rel_mad for d in defaults)
            ps.sessions = len(defaults)
        out[pid] = ps
    return out


def measured_texts(records: Iterable[Dict[str, Any]], stages: Sequence[str] = ("search",)) -> Dict[str, Set[str]]:
    """pid -> candidate texts with a result, as summarize judges one: a timed run, or a twin of a slot with a
    good probe and a timed run, in a session with MIN_RUNS good built-in runs; or a probe that rejected
    them. A session whose built-in probe was not good (a broken driver or library), or with fewer good
    built-in runs, says nothing about its candidates, so they stay to be timed again."""
    recs = [r for r in records if r.get("stage") in stages]
    broken = broken_sessions(recs)
    ok = [r for r in recs if r.get("kind") == "timed" and r.get("status") == "ok" and (r.get("median_us") or 0) > 0]
    timed = {(r.get("session"), r.get("pid"), r.get("text", "")) for r in ok}
    probed = {(r.get("session"), r.get("pid"), r.get("text", "")) for r in recs
              if r.get("kind") == "probe" and r.get("status") in GOOD}
    builtin_runs: Dict[Tuple[Any, Any], int] = defaultdict(int)
    for r in ok:
        if not r.get("text"):
            builtin_runs[(r.get("session"), r.get("pid"))] += 1
    out: Dict[str, Set[str]] = defaultdict(set)
    for r in recs:
        key = (r.get("session"), r.get("pid"))
        if key in broken:
            continue
        kind, judged = r.get("kind"), builtin_runs.get(key, 0) >= MIN_RUNS
        source = key + (r.get("same_as", ""),)
        if (judged and kind == "timed" and r.get("status") == "ok" and (r.get("median_us") or 0) > 0) or (
                judged and kind == "same" and source in timed and (not source[2] or source in probed)) or (
                kind == "probe" and r.get("status") in BAD and r.get("status") != FAILED):
            out[r["pid"]].add(r.get("text", ""))
    return out
