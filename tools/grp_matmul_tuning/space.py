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
"""Candidates of a problem and the config clauses that apply them.

A candidate is a partial config (typed values; the settings it leaves out stay
built in), identified by its text: "name=value,..." in table order, "" for the
built-in settings.  A problem searches the call settings its phase's calls
read and the plan settings its dtype reads, over GRID.

A candidate runs as two clauses: its call settings under the problem's match
(dtype, phase and the layer's shape: the filters its tuning entry would take,
but for a tokens range, which every call of the problem's pass is in), its plan
settings under dtype alone (they take no phase or shape filter, and one bad
setting drops a whole clause).
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from . import settings as S
from .config import MAX_COUNT, Clause, format_config
from .problems import Problem

GRID: Dict[str, Tuple[Any, ...]] = {
    "units": (1, 3, 4, 6),
    "prompt_units": (3, 4, 8, 12),
    "sweep_rows": (32, 128),
    "unit_order": ("queue", "own"),
    "heavy_light": ("off",),
    "share_mib": (0.0, 1.0, 16.0),
    "share_chunks": (1, 2, 8, 16),
    "share_min_steps": (1, 4),
    "cost_wei_mult": (4.0, 8.0, 32.0, 64.0),
    "chunk_rows": (16, 32, 128),
    "l2_frac": (0.5, 0.65, 0.95),
    "subtile_rows": (8, 32),
    "u8_src": ("off", "on"),
}


def text(config: Dict[str, Any]) -> str:
    return S.format_settings(config)


def parse(text_: str) -> Dict[str, Any]:
    return S.parse_settings(text_)


def applies(name: str, p: Problem) -> bool:
    """Whether p's calls read setting name (limits: never searched)."""
    s = S.BY_NAME[name]
    return s.scope in (S.CALL, S.PLAN) and p.phase in s.phases and p.dtype in s.dtypes


def searched(p: Problem, names: Optional[Sequence[str]] = None) -> List[str]:
    """The settings searched for p, in table order (names: a subset)."""
    keep = set(names) if names is not None else None
    return [k for k in GRID if applies(k, p) and (keep is None or k in keep)]


def values(p: Problem, names: Optional[Sequence[str]] = None) -> Dict[str, Tuple[Any, ...]]:
    """setting -> the grid values p tries (the built-in value left out)."""
    out = {}
    for k in searched(p, names):
        vs = tuple(v for v in GRID[k] if not S.is_builtin(k, v))
        if vs:
            out[k] = vs
    return out


def singles(p: Problem, names: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """The one-setting changes from the built-in settings, in table and grid order."""
    return [{k: v} for k, vs in values(p, names).items() for v in vs]


def pairs(best: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Pairwise unions of one-setting candidates of distinct settings and one scope."""
    out = []
    for a, b in itertools.combinations(best, 2):
        if set(a) & set(b) or S.scope_of(dict(a, **b)) == "mixed":
            continue
        out.append(S.ordered(dict(a, **b)))
    return out


def class_of(p: Problem, threads: bool = True) -> Tuple[Any, ...]:
    """The problems a class entry may hold for: dtype, phase, shape and, when entries match threads, team."""
    return p.class_key if threads else p.class_key[:-1]


def token_ranges(problems: Sequence[Problem], threads: bool = True) -> Dict[str, Tuple[int, int]]:
    """pid -> the tokens range of its class entry, for the classes timed at two or more token counts: the
    counts split at their geometric midpoints, the first range from 1 and the last to the largest count a
    filter takes (the loader reads a range only with both bounds, and with both no entry hangs on the order
    of the file)."""
    counts: Dict[Tuple[Any, ...], Set[int]] = defaultdict(set)
    for p in problems:
        counts[class_of(p, threads)].add(p.tokens)
    out: Dict[str, Tuple[int, int]] = {}
    for p in problems:
        ts = sorted(counts[class_of(p, threads)])
        if len(ts) < 2:
            continue
        k = ts.index(p.tokens)
        lo = 1 if k == 0 else math.isqrt(ts[k - 1] * ts[k]) + 1
        hi = MAX_COUNT if k == len(ts) - 1 else math.isqrt(ts[k] * ts[k + 1])
        out[p.pid] = (lo, hi)
    return out


def match(p: Problem, threads: bool = True, api: Optional[str] = None,
          tokens: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
    """The filters that select p's calls of its phase: its tuning entry's match (shape values as (v, v)),
    with its tokens range (token_ranges) when given."""
    out: Dict[str, Any] = {"phase": p.phase, "dtype": p.dtype}
    if api:
        out["api"] = api
    out["act"] = p.act
    for k in ("e", "h", "i", "topk"):
        out[k] = (getattr(p, k), getattr(p, k))
    if tokens:
        out["tokens"] = tokens
    if threads:
        out["threads"] = (p.threads, p.threads)
    return out


def plan_match(p: Problem, api: Optional[str] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"dtype": p.dtype}
    if api:
        out["api"] = api
    return out


def clauses(p: Problem, config: Dict[str, Any], threads: bool = True, api: Optional[str] = None) -> List[Clause]:
    """The clauses that give p's calls the candidate: call settings under match(), plan settings under
    plan_match(); limits (never searched) unscoped."""
    call, plan, limit = S.split_scopes(config)
    out = []
    if call:
        out.append(Clause(match(p, threads, api), call))
    if plan:
        out.append(Clause(plan_match(p, api), plan))
    if limit:
        out.append(Clause({}, limit))
    return out


def env(p: Problem, config: Dict[str, Any], threads: bool = True, api: Optional[str] = None) -> str:
    """ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG of the candidate for p; "" for the built-in settings."""
    return format_config(clauses(p, config, threads, api))


def resolved(p: Problem, config: Dict[str, Any]) -> Dict[str, Any]:
    """Every searchable setting's value on p's calls of its phase under the candidate."""
    out = S.builtin_config(S.CALL_SETTINGS + S.PLAN_SETTINGS)
    out.update({k: v for k, v in config.items() if k in out})
    return out


# The settings that change a call's work without changing its plan line's queue fields: always
# (STATIC_EXTRAS), when a call sweeps (heavy_light) or when it shares its units (share_min_steps).
STATIC_EXTRAS = ("cost_wei_mult",) + S.PLAN_SETTINGS
# Each phase's unit target, also in the static part: two targets can give queues of the same counts
# that cut a projection's columns differently.
UNIT_TARGETS = {S.DECODE: "units", S.PROMPT: "prompt_units"}


def extras(p: Problem, config: Dict[str, Any]) -> Tuple[str, str, str]:
    """(static part, heavy_light, share_min_steps) of the candidate's plan signature extras."""
    r = resolved(p, config)
    static = ",".join("%s=%s" % (k, S.BY_NAME[k].format(r[k])) for k in STATIC_EXTRAS + (UNIT_TARGETS[p.phase],)
                      if p.dtype in S.BY_NAME[k].dtypes)
    return (static, S.BY_NAME["heavy_light"].format(r["heavy_light"]),
            S.BY_NAME["share_min_steps"].format(r["share_min_steps"]))
