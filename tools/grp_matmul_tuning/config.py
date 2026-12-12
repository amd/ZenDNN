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
"""ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG: clauses `[filters:]key=value,...`
separated by `;`, as ntile_flat_parallel_config.cpp reads them.

A bad clause is dropped whole, with one warning.  For each setting the first
clause whose filters hold and that sets it applies: call settings per call
(every filter), plan settings per (dtype, api) from clauses without a phase or
shape filter, process limits from clauses without any filter.  `act` counts as
a shape filter, as in the library.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import settings as S

ENV = "ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG"
SHAPE_FILTERS = ("e", "active", "topk", "h", "i", "tokens", "max_rows", "threads")
NAME_FILTERS: Dict[str, Tuple[str, ...]] = {"phase": S.PHASES, "dtype": S.DTYPES, "api": S.APIS, "act": S.ACTS}
FILTERS = ("phase", "dtype", "api", "act") + SHAPE_FILTERS
# parse_count: a non-negative integer below 2^30 of at most 10 digits.
MAX_COUNT = (1 << 30) - 1


@dataclass
class Clause:
    """Filters (a name filter -> its name, a shape filter -> (lo, hi)) and settings (typed)."""

    filters: Dict[str, Any] = field(default_factory=dict)
    settings: Dict[str, Any] = field(default_factory=dict)

    @property
    def has_shape(self) -> bool:
        return any(k in SHAPE_FILTERS or k == "act" for k in self.filters)

    @property
    def text(self) -> str:
        return format_clause(self)


def format_filters(filters: Dict[str, Any]) -> str:
    """The filters in FILTERS order; a shape filter as "v" or "lo-hi"."""
    out = []
    for k in FILTERS:
        if k not in filters:
            continue
        v = filters[k]
        if k in SHAPE_FILTERS:
            lo, hi = (v, v) if isinstance(v, int) else v
            out.append("%s=%d" % (k, lo) if lo == hi else "%s=%d-%d" % (k, lo, hi))
        else:
            out.append("%s=%s" % (k, v))
    return ",".join(out)


def format_clause(c: Clause) -> str:
    f, s = format_filters(c.filters), S.format_settings(c.settings)
    return "%s:%s" % (f, s) if f else s


def format_config(clauses: Sequence[Clause]) -> str:
    return ";".join(format_clause(c) for c in clauses if c.settings)


def _count(v: str) -> int:
    if not v or len(v) > 10 or not v.isdigit() or not v.isascii():
        return -1
    n = int(v)
    return n if n <= MAX_COUNT else -1


def parse_range(v: str) -> Optional[Tuple[int, int]]:
    """A value or `lo-hi` (both given, lo <= hi), as parse_range reads it; None when neither."""
    lo_t, dash, hi_t = v.partition("-")
    if not dash:
        n = _count(v)
        return (n, n) if n >= 0 else None
    lo, hi = _count(lo_t.strip()), _count(hi_t.strip())
    return (lo, hi) if lo >= 0 and hi >= lo else None


def _split(text: str, sep: str) -> List[str]:
    return [t.strip(" \t") for t in text.split(sep)]


def scope_problem(filters: Dict[str, Any], name: str) -> Optional[str]:
    """Why a clause of these filters may not set `name` (the library's scope rules), or None."""
    s = S.setting(name)
    shaped = any(k in SHAPE_FILTERS or k == "act" for k in filters)
    if s.scope == S.PLAN and "phase" in filters:
        return "%s is a plan setting and takes no phase filter" % name
    if s.scope == S.PLAN and shaped:
        return "%s is a plan setting and takes no shape filter" % name
    if name == "u8_src" and "dtype" in filters and filters["dtype"] not in s.dtypes:
        return "%s takes only the dtypes with u8-source kernels (s8)" % name
    if s.scope == S.LIMIT and filters:
        return "%s is a process limit and takes no filter" % name
    return None


def parse_clause(text: str) -> Clause:
    """One clause; ValueError with the library's reason for a bad one."""
    c = Clause()
    filters, sets = "", text.strip(" \t")
    head, colon, tail = text.partition(":")
    if colon:
        filters, sets = head.strip(" \t"), tail.strip(" \t")
    if filters:
        for f in _split(filters, ","):
            k, eq, v = f.partition("=")
            if not eq:
                raise ValueError("filter '%s' has no '='" % f)
            k, v = k.strip(" \t"), v.strip(" \t")
            if k in SHAPE_FILTERS:
                if k in c.filters:
                    raise ValueError("filter %s given twice" % k)
                r = parse_range(v)
                if r is None:
                    raise ValueError("filter %s takes no '%s'" % (k, v))
                c.filters[k] = r
                continue
            if k not in NAME_FILTERS:
                raise ValueError("unknown filter '%s'" % k)
            if v not in NAME_FILTERS[k]:
                raise ValueError("filter %s takes no '%s'" % (k, v))
            if k in c.filters:
                raise ValueError("filter %s given twice" % k)
            c.filters[k] = v
    if not sets:
        raise ValueError("no settings")
    for a in _split(sets, ","):
        k, eq, v = a.partition("=")
        if not eq:
            raise ValueError("setting '%s' has no '='" % a)
        k, v = k.strip(" \t"), v.strip(" \t")
        if k not in S.BY_NAME:
            raise ValueError("unknown setting '%s'" % k)
        if k in c.settings:
            raise ValueError("%s given twice" % k)
        value = S.BY_NAME[k].parse(v)
        why = scope_problem(c.filters, k)
        if why:
            raise ValueError(why)
        c.settings[k] = value
    return c


def parse_config(text: Optional[str]) -> Tuple[List[Clause], List[str]]:
    """(clauses kept, warnings of the dropped ones), as build() reads the variable."""
    clauses: List[Clause] = []
    warnings: List[str] = []
    for raw in _split(text or "", ";"):
        if not raw:
            continue
        try:
            clauses.append(parse_clause(raw))
        except ValueError as e:
            warnings.append("%s: dropped clause '%s': %s" % (ENV, raw, e))
    return clauses, warnings


def check_clause(c: Clause) -> Optional[str]:
    """Why the library would drop c, or None (the round trip of format_clause and parse_clause)."""
    try:
        parse_clause(format_clause(c))
    except ValueError as e:
        return str(e)
    return None


@dataclass(frozen=True)
class Call:
    """What a filter reads of one call (planner/gmm_problem.hpp); i is the intermediate size."""

    phase: str
    dtype: str
    api: str = "routed"
    act: str = "none"
    e: int = 0
    active: int = 0
    topk: int = 1
    h: int = 0
    i: int = 0
    tokens: int = 0
    max_rows: int = 0
    threads: int = 0


def holds(c: Clause, call: Call) -> bool:
    for k, v in c.filters.items():
        got = getattr(call, k)
        if k in SHAPE_FILTERS:
            lo, hi = v
            if not lo <= got <= hi:
                return False
        elif got != v:
            return False
    return True


def resolve_call(clauses: Sequence[Clause], call: Call) -> Tuple[Dict[str, Any], Tuple[str, ...]]:
    """(every call setting's value, the settings a clause gave in table order) for call."""
    values = S.builtin_config(S.CALL_SETTINGS)
    given: List[str] = []
    for c in clauses:
        if not holds(c, call):
            continue
        for k, v in c.settings.items():
            if S.BY_NAME[k].scope == S.CALL and k not in given:
                given.append(k)
                values[k] = v
    return values, tuple(sorted(given, key=S.ORDER.__getitem__))


def resolve_plan(clauses: Sequence[Clause], dtype: str, api: str = "routed") -> Tuple[Dict[str, Any], Tuple[str, ...]]:
    """(every plan setting's value, those a clause gave) for the plans of (dtype, api)."""
    values = S.builtin_config(S.PLAN_SETTINGS)
    given: List[str] = []
    for c in clauses:
        if "phase" in c.filters or c.has_shape:
            continue
        if c.filters.get("dtype", dtype) != dtype or c.filters.get("api", api) != api:
            continue
        for k, v in c.settings.items():
            if S.BY_NAME[k].scope == S.PLAN and k not in given:
                given.append(k)
                values[k] = v
    return values, tuple(sorted(given, key=S.ORDER.__getitem__))


def resolve_limits(clauses: Sequence[Clause]) -> Dict[str, Any]:
    values = S.builtin_config(S.LIMIT_SETTINGS)
    seen = set()
    for c in clauses:
        if c.filters:
            continue
        for k, v in c.settings.items():
            if S.BY_NAME[k].scope == S.LIMIT and k not in seen:
                seen.add(k)
                values[k] = v
    return values


def describe_call_settings(values: Dict[str, Any], given: Sequence[str]) -> str:
    """The plan line's cfg=: `key=value` of each given call setting in table order, "-" for none."""
    names = [k for k in S.CALL_SETTINGS if k in given]
    if not names:
        return "-"
    return ",".join("%s=%s" % (k, S.BY_NAME[k].format(values[k])) for k in names)
