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
"""Winners, their confirmation, the tuning file and its checks.

Two kinds of entries, as the settings' scopes allow:

- a class entry per (dtype, phase, shape class): call settings, matched on
  dtype, phase, act, e, h, i, topk (and threads, and api when the campaign
  sets them), every searched call setting of the phase pinned at the
  winner's or built-in value;
- a dtype entry: plan settings, which take no phase or shape filter, matched
  on dtype (and api) alone, so its winner is judged over every problem of
  the dtype; written after every class entry, so it never shadows one for a
  call's settings.

A winner is the candidate of the lowest weighted geomean ratio over its
problems that is measured on all of them, gains beyond the noise on one at
least, regresses beyond the noise on none and gains more than min_gain over
all (judge()).  The confirmation re-runs it with more repeats and applies the
same rule to those sessions.

The file: {"format": FORMAT, "version": 1, "hardware": {...}, "entries":
[{"id", "match", "config"}], "meta": {...}}.  The first entry whose match holds
for a call gives its call settings, whole; the first entry whose match holds
and has only dtype and api keys gives a layer's plan settings (resolve()).
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import TOOL_NAME, TOOL_VERSION
from . import config as C
from . import planlog as PL
from . import settings as S
from . import space as SP
from .problems import Problem, read_profiled
from .results import ProblemSummary, geomean, utc_now

FORMAT = "zendnnl-grp-matmul-ntile-flat-parallel-tuning"
VERSION = 1
ENV_FILE = "ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_TUNING_FILE"
HW_FIELDS = ("l1d_kib", "l2_kib", "l3_kib", "l3_cores", "isa", "cores")
# The ISA names the library knows (hw_facts); a listed name it does not have never holds.
KNOWN_ISA = ("avx512f", "avx512bf16", "avx512vnni", "avx512fp16")
# The hardware block export builds of the probes' facts; cores (the process's CPU set) is left out, as it
# depends on how a process is pinned rather than on the machine.
DERIVED_HW = ("l1d_kib", "l2_kib", "l3_kib", "l3_cores", "isa")
TOP_KEYS = ("format", "version", "hardware", "entries", "meta")
ID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")
KEY_RE = re.compile(r"[a-z0-9_]+")
MATCH_KEYS = C.FILTERS
# Match keys whose value varies by call; a problem's layer view does not know them.
CALL_KEYS = ("active", "max_rows")


@dataclass
class Winner:
    kind: str  # S.CALL: a class entry; S.PLAN: a dtype entry
    entry_id: str
    problems: List[str]
    config: Dict[str, Any]
    ratio: float
    per_problem: Dict[str, Dict[str, Any]]
    match: Dict[str, Any]
    pinned: Dict[str, Any]
    models: List[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return SP.text(self.config)


def class_entry_id(p: Problem, threads: bool = True, tokens: Optional[Tuple[int, int]] = None) -> str:
    """dtype.phase.shape[.t<team>][.tok<lo>-<hi>]: a range's open ends (from 1, to MAX_COUNT) written as nothing."""
    out = "%s.%s.e%d.h%d.i%d.k%d.%s" % (p.dtype, p.phase, p.e, p.h, p.i, p.topk, p.act)
    out += ".t%d" % p.threads if threads else ""
    if tokens:
        lo, hi = tokens
        out += ".tok%s-%s" % ("" if lo <= 1 else lo, "" if hi >= C.MAX_COUNT else hi)
    return out


def plan_entry_id(dtype: str) -> str:
    return "%s.plan" % dtype


def json_match(filters: Dict[str, Any]) -> Dict[str, Any]:
    """A clause's filters as an entry's match: shape values as numbers or {"min", "max"}."""
    out: Dict[str, Any] = {}
    for k in MATCH_KEYS:
        if k not in filters:
            continue
        v = filters[k]
        if k in C.SHAPE_FILTERS:
            lo, hi = (v, v) if isinstance(v, int) else v
            out[k] = lo if lo == hi else {"min": lo, "max": hi}
        else:
            out[k] = v
    return out


def judge(cands: Dict[str, Dict[str, Any]], pids: Sequence[str], weights: Dict[str, float],
          min_gain: float) -> Optional[Tuple[float, str]]:
    """The winner among candidate texts -> pid -> CandStat: (weighted geomean ratio, text), or None."""
    best: Optional[Tuple[float, int, str]] = None
    for text, by in cands.items():
        if not text or any(p not in by for p in pids):
            continue
        stats = [by[p] for p in pids]
        if any(cs.regresses(min_gain) for cs in stats) or not any(cs.significant(min_gain) for cs in stats):
            continue
        r = geomean([cs.ratio for cs in stats], [weights.get(p, 1.0) for p in pids])
        if 1.0 - r <= min_gain:
            continue
        key = (r, len(SP.parse(text)), text)
        if best is None or key < best:
            best = key
    return (best[0], best[2]) if best else None


def _stats(ps: ProblemSummary, text: str, min_gain: float) -> Dict[str, Any]:
    cs = ps.cands[text]
    return {"ratio": round(cs.ratio, 5), "noise": round(cs.noise, 5), "significant": cs.significant(min_gain),
            "sessions": len(cs.sessions), "builtin_us": round(ps.builtin_us, 3),
            "signature": PL.digest(ps.sigs.get(text, "")), "builtin_signature": PL.digest(ps.sigs.get("", "")),
            "calls": len(PL.queue_part(ps.sigs.get(text, "")).split(";")) if ps.sigs.get(text) else 0}


def select_winners(summ: Dict[str, ProblemSummary], problems: Sequence[Problem], min_gain: float = 0.02,
                   threads: bool = True, api: Optional[str] = None,
                   names: Optional[Sequence[str]] = None, ranges: bool = True) -> Tuple[List[Winner], List[str]]:
    """(winners, notes): a class winner per (dtype, phase, shape, the team when entries match threads, and,
    when ranges, the tokens range of a class timed at several token counts: space.token_ranges) and a plan
    winner per dtype, each judged on every problem its entry's match holds for (a plan entry matches any
    team) and pinning the settings searched (names: the campaign's subset) at its value or the built-in one."""
    notes: List[str] = []
    winners: List[Winner] = []
    weights = {p.pid: p.weight for p in problems}
    tokens = SP.token_ranges(problems, threads) if ranges else {}
    groups: List[Tuple[str, List[Problem]]] = []
    by_class: Dict[Tuple[Any, ...], List[Problem]] = defaultdict(list)
    by_dtype: Dict[Tuple[Any, ...], List[Problem]] = defaultdict(list)
    for p in problems:
        by_class[(SP.class_of(p, threads), tokens.get(p.pid))].append(p)
        by_dtype[(p.dtype,)].append(p)
    groups += [(S.CALL, v) for _, v in sorted(by_class.items(), key=lambda kv: (str(kv[0][0]), kv[0][1] or (0, 0)))]
    groups += [(S.PLAN, v) for _, v in sorted(by_dtype.items(), key=lambda kv: str(kv[0]))]
    for scope, probs in groups:
        p0 = probs[0]
        eid = class_entry_id(p0, threads, tokens.get(p0.pid)) if scope == S.CALL else plan_entry_id(p0.dtype)
        missing = [p.pid for p in probs if p.pid not in summ or not summ[p.pid].cands]
        if missing:
            notes.append("%s: no results for %s" % (eid, ", ".join(missing)))
            continue
        cands: Dict[str, Dict[str, Any]] = defaultdict(dict)
        for p in probs:
            for text, cs in summ[p.pid].cands.items():
                if S.scope_of(SP.parse(text)) == scope:
                    cands[text][p.pid] = cs
        pick = judge(cands, [p.pid for p in probs], weights, min_gain)
        if pick is None:
            notes.append("%s: no candidate gains beyond the noise without a regression (%d problems)"
                         % (eid, len(probs)))
            continue
        ratio, text = pick
        cfg = SP.parse(text)
        keys = {k for p in probs for k in SP.searched(p, names) if S.BY_NAME[k].scope == scope} | set(cfg)
        pinned = {k: cfg.get(k, S.BY_NAME[k].builtin) for k in keys}
        m = SP.match(p0, threads, api, tokens.get(p0.pid)) if scope == S.CALL else SP.plan_match(p0, api)
        winners.append(Winner(scope, eid, [p.pid for p in probs], cfg, ratio,
                              {p.pid: _stats(summ[p.pid], text, min_gain) for p in probs}, json_match(m),
                              S.ordered(pinned), sorted({p.model for p in probs})))
    return winners, notes


def confirm_candidates(winners: Sequence[Winner], problems: Sequence[Problem]) -> Dict[str, List[Dict[str, Any]]]:
    """pid -> the configs a confirmation times: its class winner, its dtype's plan winner and both."""
    call = {pid: w for w in winners if w.kind == S.CALL for pid in w.problems}
    plan = {pid: w for w in winners if w.kind == S.PLAN for pid in w.problems}
    out: Dict[str, List[Dict[str, Any]]] = {}
    for p in problems:
        c, q = call.get(p.pid), plan.get(p.pid)
        lst = [w.config for w in (c, q) if w is not None]
        if c is not None and q is not None:
            lst.append(S.ordered(dict(c.config, **q.config)))
        if lst:
            out[p.pid] = lst
    return out


def confirmation(w: Winner, summ: Dict[str, ProblemSummary], weights: Dict[str, float],
                 min_gain: float) -> Tuple[bool, str, Dict[str, Dict[str, Any]]]:
    """(confirmed, why not, pid -> its confirmation's ratio, noise and significance) of w."""
    got: Dict[str, Dict[str, Any]] = {}
    by: Dict[str, Any] = {}
    for pid in w.problems:
        ps = summ.get(pid)
        if ps is None or w.text not in ps.cands:
            continue
        cs = ps.cands[w.text]
        by[pid] = cs
        got[pid] = {"ratio": round(cs.ratio, 5), "noise": round(cs.noise, 5), "significant": cs.significant(min_gain),
                    "sessions": len(cs.sessions)}
    missing = [p for p in w.problems if p not in by]
    if missing:
        return False, "not confirmed on %s" % ", ".join(missing), got
    if judge({w.text: by}, w.problems, weights, min_gain) is None:
        return False, "the confirmation gives %s" % ", ".join(
            "%s %.4f (noise %.4f)" % (p, by[p].ratio, by[p].noise) for p in w.problems), got
    return True, "", got


def combined_failures(winners: Sequence[Winner], summ: Dict[str, ProblemSummary], weights: Dict[str, float],
                      min_gain: float) -> Dict[str, str]:
    """plan entry id -> why it is not exported: the file applies a dtype's plan winner together with each class
    winner of the dtype, so over each class's problems the two together must pass judge() in the confirmation,
    as each winner alone did."""
    plan_of = {pid: w for w in winners if w.kind == S.PLAN for pid in w.problems}
    out: Dict[str, str] = {}
    for c in (w for w in winners if w.kind == S.CALL):
        q = plan_of.get(c.problems[0])
        if q is None or q.entry_id in out:
            continue
        both = SP.text(S.ordered(dict(c.config, **q.config)))
        by = {pid: summ[pid].cands[both] for pid in c.problems if pid in summ and both in summ[pid].cands}
        missing = [pid for pid in c.problems if pid not in by]
        if missing:
            out[q.entry_id] = "%s with %s (%s) is not confirmed on %s" % (q.text, c.text, c.entry_id,
                                                                         ", ".join(missing))
        elif judge({both: by}, c.problems, weights, min_gain) is None:
            out[q.entry_id] = "%s with %s (%s) gives %s" % (q.text, c.text, c.entry_id, ", ".join(
                "%s %.4f (noise %.4f)" % (pid, by[pid].ratio, by[pid].noise) for pid in c.problems))
        else:
            # Nor may the plan winner cost a class what its own winner gains.
            for pid in c.problems:
                alone = summ[pid].cands.get(c.text)
                if alone is not None and by[pid].ratio / alone.ratio - 1.0 > max(min_gain, by[pid].noise,
                                                                                  alone.noise):
                    out[q.entry_id] = "%s with %s (%s) gives %s %.4f, %s alone %.4f" % (
                        q.text, c.text, c.entry_id, pid, by[pid].ratio, c.text, alone.ratio)
                    break
    return out


def json_config(config: Dict[str, Any]) -> Dict[str, Any]:
    return {k: S.BY_NAME[k].normal(v) for k, v in S.ordered(config).items()}


def entry_of(w: Winner) -> Dict[str, Any]:
    return {"id": w.entry_id, "match": w.match, "config": json_config(w.pinned)}


def parse_hw(items: Sequence[str]) -> Dict[str, Any]:
    """The hardware block of FIELD=VALUE items: a value, a|b|c (any of them) or lo-hi (either end open); for
    isa, a or a+b+c: the ISAs the machine must all have, as the library requires every one listed."""
    out: Dict[str, Any] = {}
    for item in items:
        k, eq, v = item.partition("=")
        k, v = k.strip(), v.strip()
        if not eq or k not in HW_FIELDS:
            raise ValueError("hardware item %r: FIELD=VALUE with FIELD one of %s" % (item, ", ".join(HW_FIELDS)))
        if k == "isa":
            if "|" in v:
                raise ValueError("hardware item %r: isa lists the ISAs the machine must all have (a+b), "
                                 "not alternatives" % item)
            names = [x.strip() for x in v.split("+") if x.strip()]
            if not names:
                raise ValueError("hardware item %r: no ISA" % item)
            unknown = [x for x in names if x not in KNOWN_ISA]
            if unknown:
                raise ValueError("hardware item %r: %s not among the library's ISA names (%s)"
                                 % (item, ", ".join(unknown), ", ".join(KNOWN_ISA)))
            out[k] = names[0] if len(names) == 1 else names
            continue
        try:
            if "|" in v:
                out[k] = [int(x) for x in v.split("|")]
            elif "-" in v:
                lo, _, hi = v.partition("-")
                out[k] = {kk: int(x) for kk, x in (("min", lo), ("max", hi)) if x.strip()}
                if not out[k]:
                    raise ValueError(v)
            else:
                out[k] = int(v)
        except ValueError:
            raise ValueError("hardware item %r: a number, a|b or lo-hi" % item) from None
    return out


def build_doc(winners: Sequence[Winner], hardware: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    ordered = [w for w in winners if w.kind == S.CALL] + [w for w in winners if w.kind == S.PLAN]
    doc = {"format": FORMAT, "version": VERSION, "hardware": dict(hardware),
           "entries": [entry_of(w) for w in ordered],
           "meta": dict({"tool": TOOL_NAME, "tool_version": TOOL_VERSION, "created": utc_now()}, **meta)}
    return doc


# ---------------------------------------------------------------- the library's reading of a file

def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def clause_value(v: Any) -> str:
    """A JSON value as the library's loader writes it into clause text (clause_value); "" for none."""
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return "%.17g" % v
    if isinstance(v, str):
        return "" if any(ch in v for ch in ",;:=") else v
    if isinstance(v, dict) and set(v) == {"min", "max"} and all(_is_int(x) for x in v.values()):
        return "%d-%d" % (v["min"], v["max"])
    return ""


def entry_clause(e: Any) -> Tuple[Optional[C.Clause], str]:
    """(the clause the library reads entry e as, why it drops the entry): its match and config written
    as clause text (keys in the loader's order, sorted) and read by the config's parser; an entry has
    only id, match and config, its id (if any) is 1 to 64 of letters, digits, '.', '_' and '-', its keys
    are names (a key holding ',', ':' or '=' would write settings of its own) and it may not set a
    process limit."""
    if not isinstance(e, dict):
        return None, "not an object"
    if "id" in e and not (isinstance(e["id"], str) and ID_RE.fullmatch(e["id"])):
        return None, "an id is 1 to 64 of letters, digits, '.', '_' and '-'"
    unknown = sorted(set(e) - {"id", "match", "config"})
    if unknown:
        return None, "unknown key %r" % unknown[0]
    m = e.get("match", {})
    if not isinstance(m, dict):
        return None, "match is not an object"
    filters = []
    for k in sorted(m):
        if not KEY_RE.fullmatch(k):
            return None, "match key %r is not a name" % k
        v = clause_value(m[k])
        if not v:
            return None, "match %s has no clause form" % k
        filters.append("%s=%s" % (k, v))
    cfg = e.get("config")
    if not isinstance(cfg, dict) or not cfg:
        return None, "no config"
    sets = []
    for k in sorted(cfg):
        if not KEY_RE.fullmatch(k):
            return None, "config key %r is not a name" % k
        v = clause_value(cfg[k])
        if not v:
            return None, "config %s has no clause form" % k
        sets.append("%s=%s" % (k, v))
    text = ",".join(sets) if not filters else ",".join(filters) + ":" + ",".join(sets)
    try:
        c = C.parse_clause(text)
    except ValueError as ex:
        return None, str(ex)
    for k in c.settings:
        if S.BY_NAME[k].scope == S.LIMIT:
            return None, "%s is a process limit, which no entry sets" % k
    return c, ""


def env_text(entries: Sequence[Dict[str, Any]]) -> str:
    """ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG of the entries: one clause each, in order."""
    clauses = []
    for e in entries:
        c, why = entry_clause(e)
        if c is None:
            raise ValueError("entry %s: %s" % (e.get("id") if isinstance(e, dict) else e, why))
        clauses.append(c)
    return C.format_config(clauses)


def _range_form(v: Dict[str, Any]) -> bool:
    """The library's range_form: a range has min, max or both and nothing else (a misspelled or missing
    bound would hold for every machine)."""
    return bool(v) and not set(v) - {"min", "max"}


def _number_holds(v: Any, x: int) -> bool:
    """The library's number_holds: v (an integer, a list of them or {min, max}) holds x."""
    if _is_int(v):
        return v == x
    if isinstance(v, list):
        return any(_is_int(e) and e == x for e in v)
    if isinstance(v, dict):
        if not _range_form(v):
            return False
        lo = "min" not in v or (_is_num(v["min"]) and x >= v["min"])
        hi = "max" not in v or (_is_num(v["max"]) and x <= v["max"])
        return lo and hi
    return False


def hardware_holds(hw: Any, facts: Dict[str, Any]) -> Tuple[bool, str]:
    """(whether the hardware block holds on a machine of these facts, why not), as the library's
    hardware_holds reads it: every number field holds, and the machine has every ISA listed."""
    if not isinstance(hw, dict):
        return False, "hardware is not an object"
    for k, v in hw.items():
        if k == "isa":
            need = [v] if isinstance(v, str) else [n if isinstance(n, str) else "?" for n in v] \
                if isinstance(v, list) else []
            for n in need or ["?"]:
                if n not in facts.get("isa", []):
                    return False, "isa %s (the machine has %s)" % (n, "+".join(facts.get("isa", [])) or "none")
            continue
        if k not in HW_FIELDS:
            return False, "unknown hardware field %s" % k
        if k not in facts:
            return False, "%s unknown on the machine" % k
        if isinstance(v, dict) and not _range_form(v):
            return False, "%s takes {min, max}" % k
        if not _number_holds(v, facts[k]):
            return False, "%s is %d" % (k, facts[k])
    return True, ""


def derived_hardware(facts: Dict[str, Any]) -> Dict[str, Any]:
    """The hardware block of the machine of these facts: its caches, L3 domain and every ISA it has."""
    out: Dict[str, Any] = {k: facts[k] for k in DERIVED_HW if k in facts and k != "isa"}
    isa = list(facts.get("isa", []))
    if isa:
        out["isa"] = isa[0] if len(isa) == 1 else isa
    return out


def _hardware_problems(hw: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """(errors, warnings) of a hardware block, as hardware_holds reads one: an error is a field the library
    refuses, a value that never holds or one that makes it throw."""
    errors: List[str] = []
    warnings: List[str] = []
    for k, v in hw.items():
        if k not in HW_FIELDS:
            errors.append("hardware: unknown field %r (the file is not used)" % k)
        elif k == "isa":
            names = v if isinstance(v, list) else [v]
            if not isinstance(v, (str, list)) or not names or not all(isinstance(x, str) and x for x in names):
                errors.append("hardware.isa takes a name or a non-empty list of names")
            else:
                unknown = [x for x in names if x not in KNOWN_ISA]
                if unknown:
                    errors.append("hardware.isa: %s never holds (the library's names: %s)"
                                  % (", ".join(unknown), ", ".join(KNOWN_ISA)))
        elif isinstance(v, list):
            if not any(_is_int(x) for x in v):
                errors.append("hardware.%s: a list without an integer never holds" % k)
            elif not all(_is_int(x) for x in v):
                warnings.append("hardware.%s: list items that are not integers never hold" % k)
        elif isinstance(v, dict):
            if not _range_form(v):
                errors.append("hardware.%s: a range has min, max or both and nothing else (the file is "
                              "not used)" % k)
            elif not all(_is_num(v[b]) for b in ("min", "max") if b in v):
                errors.append("hardware.%s: min and max are numbers" % k)
            elif "min" in v and "max" in v and v["min"] > v["max"]:
                errors.append("hardware.%s: min %s above max %s never holds" % (k, v["min"], v["max"]))
        elif not _is_int(v):
            errors.append("hardware.%s: %r never holds (an integer, a list of them or {\"min\", \"max\"})" % (k, v))
    return errors, warnings


def validate_doc(doc: Any) -> Tuple[List[str], List[str]]:
    """(errors, warnings) of a tuning file: an error is what makes the library ignore the file or drop an
    entry (with the library's reason), a warning what it reads but likely not as meant."""
    errors: List[str] = []
    warnings: List[str] = []
    if not isinstance(doc, dict):
        return ["the file is not a JSON object"], []
    if doc.get("format") != FORMAT:
        errors.append("format %r, not %r" % (doc.get("format"), FORMAT))
    if not _is_int(doc.get("version")) or doc.get("version") != VERSION:
        errors.append("version %r, not %d" % (doc.get("version"), VERSION))
    for k in sorted(set(doc) - set(TOP_KEYS)):
        errors.append("unknown top-level key %r (the file is not used)" % k)
    hw = doc.get("hardware", {})
    if hw == {}:
        warnings.append("no hardware block: the file applies on any CPU")
    elif not isinstance(hw, dict):
        errors.append("hardware is not an object (the file is not used)")
    else:
        e_, w_ = _hardware_problems(hw)
        errors += e_
        warnings += w_
    entries = doc.get("entries")
    if not isinstance(entries, list):
        errors.append("entries is not a list")
        entries = []
    if len(entries) > 65536:
        errors.append("more than 65536 entries")
    taken = set()
    kept: List[Tuple[str, C.Clause]] = []
    for n, e in enumerate(entries):
        eid = e.get("id") if isinstance(e, dict) else None
        where = "entry %d%s" % (n, " (%s)" % eid if isinstance(eid, str) else "")
        if isinstance(e, dict) and "id" not in e:
            warnings.append("%s has no id (the library names it #%d)" % (where, n))
        c, why = entry_clause(e)
        if c is None:
            errors.append("%s: %s" % (where, why))
            continue
        if isinstance(eid, str) and eid in taken:
            errors.append("%s: an earlier entry has this id (the library drops it)" % where)
            continue
        if isinstance(eid, str):
            taken.add(eid)
        kept.append((where, c))
    for n, (where, c) in enumerate(kept):
        for later, d in kept[n + 1:]:
            if _covers(c, d):
                warnings.append("%s comes first and holds for every call %s holds for: %s never applies"
                                % (where, later, later))
    return errors, warnings


def _covers(a: C.Clause, b: C.Clause) -> bool:
    """Whether a's filters hold for every call b's hold for."""
    for k, v in a.filters.items():
        if k not in b.filters:
            return False
        w = b.filters[k]
        if k in C.SHAPE_FILTERS:
            if w[0] < v[0] or w[1] > v[1]:
                return False
        elif v != w:
            return False
    return True


def holds(c: C.Clause, call: C.Call) -> Optional[bool]:
    """Whether c's filters hold for call; None when that depends on a field the call view does not know (0)."""
    unknown = False
    for k, v in c.filters.items():
        got = getattr(call, k)
        if k in CALL_KEYS and got <= 0:
            unknown = True
            continue
        if k in C.SHAPE_FILTERS:
            if not v[0] <= got <= v[1]:
                return False
        elif got != v:
            return False
    return None if unknown else True


def problem_calls(p: Problem) -> List[Tuple[C.Call, float]]:
    """p's calls with their weights: a profiled file's medoids, else the layer view (active and max_rows 0)."""
    view = p.call()
    if not p.routing.startswith("profiled:"):
        return [(view, 1.0)]
    out = []
    for rows, freq in read_profiled(p.routing.split(":", 1)[1]):
        mx = max(rows) if rows else 0
        out.append((C.Call(phase=S.PROMPT if mx > S.DECODE_MAX_ROWS else S.DECODE, dtype=p.dtype, api=view.api,
                           act=p.act, e=p.e, active=len(rows), topk=p.topk, h=p.h, i=p.i,
                           tokens=sum(rows) // max(1, p.topk), max_rows=mx, threads=p.threads), float(freq)))
    return out


def resolve(doc: Dict[str, Any], call: C.Call) -> Tuple[Optional[str], Optional[str], Dict[str, Any], bool]:
    """(call entry id, plan entry id, the settings they give, whether a call-dependent key left it open), as
    the library resolves them over the entries it keeps: a call's settings from the first entry that holds
    for it, whole (one that gives no call setting, a dtype entry after every class entry, counts as none);
    a layer's plan settings from the first entry without a phase or shape filter that holds."""
    entries = []
    for n, e in enumerate(doc.get("entries", [])):
        c, _ = entry_clause(e)
        if c is not None:
            entries.append((e["id"] if isinstance(e.get("id"), str) else "#%d" % n, c))
    open_ = False
    call_id, plan_id, cfg = None, None, {}
    for eid, c in entries:
        h = holds(c, call)
        if h is None:
            open_ = True
            continue
        if h:
            given = {k: v for k, v in c.settings.items() if S.BY_NAME[k].scope == S.CALL}
            call_id = eid if given else None
            cfg.update(given)
            break
    for eid, c in entries:
        if "phase" not in c.filters and not c.has_shape and holds(c, call):
            given = {k: v for k, v in c.settings.items() if S.BY_NAME[k].scope == S.PLAN}
            plan_id = eid if given else None
            cfg.update(given)
            break
    return call_id, plan_id, S.ordered(cfg), open_
