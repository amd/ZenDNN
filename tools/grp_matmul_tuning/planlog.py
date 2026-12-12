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
"""The plan line every ALGO 4 call prints at ZENDNNL_API_LOG_LEVEL=4, the plan
signature, and whether a candidate applied.

    [GRP_MATMUL.NTILE_FLAT_PARALLEL.PLAN] api=routed fmt=s8 ... units=62 n13=31 runs=29 sweep=0
        chunk13=1408 chunk2=2816 order=own shared=1 share_chunks=4 source=env cfg=units=3

(possibly behind the logger's "[API    ][verbose][<time>]:").  cfg= lists the
call settings a clause gave and source= says whether one did; plan settings
show on neither, so a candidate of plan settings alone is "unverified" unless
its queue fields differ from the built-in run's.

The signature of a run is its calls' queue fields in order, then the settings
that change the work without changing those fields (space.extras).  The
session script computes the same text in awk (session.SIGNATURE_AWK).
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Sequence, Tuple

from . import config as C
from . import settings as S

TAG = "[GRP_MATMUL.NTILE_FLAT_PARALLEL.PLAN]"
CONFIG_TAG = "[GRP_MATMUL.NTILE_FLAT_PARALLEL.CONFIG]"
QUEUE_FIELDS = ("units", "n13", "runs", "sweep", "chunk13", "chunk2", "order", "shared", "share_chunks")

APPLIED, UNVERIFIED = "applied", "unverified"
# Statuses whose timings are judged; the others exclude a candidate.
GOOD = (APPLIED, UNVERIFIED)
BAD = ("dropped", "mismatch", "no_log", "failed", "bits_changed")


def parse_line(line: str) -> Optional[Dict[str, str]]:
    """key -> value of one plan line (a value runs to the next blank: cfg=units=3,share_chunks=8), or None."""
    i = line.find(TAG)
    if i < 0:
        return None
    out: Dict[str, str] = {}
    for tok in line[i + len(TAG):].split():
        k, eq, v = tok.partition("=")
        if eq:
            out[k] = v
    return out


def plan_lines(text: str) -> List[Dict[str, str]]:
    return [f for f in (parse_line(line) for line in text.splitlines()) if f is not None]


def dropped_clauses(text: str) -> List[str]:
    """The config's warnings of dropped clauses."""
    return [line[line.find(C.ENV):].strip() for line in text.splitlines()
            if "dropped clause" in line and C.ENV in line]


def _int(f: Dict[str, str], k: str) -> int:
    try:
        return int(f.get(k, "0"))
    except ValueError:
        return -1


def call_of(f: Dict[str, str]) -> C.Call:
    """What the config's filters read of the call a line logs."""
    return C.Call(phase=f.get("phase", ""), dtype=f.get("fmt", ""), api=f.get("api", ""), act=f.get("act", ""),
                  e=_int(f, "E"), active=_int(f, "active"), topk=_int(f, "topk"), h=_int(f, "h"), i=_int(f, "i"),
                  tokens=_int(f, "tokens"), max_rows=_int(f, "max_rows"), threads=_int(f, "threads"))


def queue_key(f: Dict[str, str]) -> str:
    return ",".join(f.get(k, "") for k in QUEUE_FIELDS)


def queue_part(sig: str) -> str:
    return sig.split("|", 1)[0]


def signature(lines: Sequence[Dict[str, str]], static: str, heavy_light: str, share_min_steps: str) -> str:
    """The run's plan signature; "" without plan lines (such a run is never taken for another's twin)."""
    if not lines:
        return ""
    sig = ";".join(queue_key(f) for f in lines) + "|" + static
    if any(f.get("sweep") == "1" for f in lines):
        sig += "|heavy_light=" + heavy_light
    if any(f.get("shared") == "1" for f in lines):
        sig += "|share_min_steps=" + share_min_steps
    return sig


def digest(sig: str) -> str:
    return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16] if sig else ""


def verdict(lines: Sequence[Dict[str, str]], clauses: Sequence[C.Clause],
            dropped: Sequence[str] = ()) -> Tuple[str, str]:
    """(status, reason) of a probe whose env held clauses (none: a built-in run).

    applied: every call shows the call settings the clauses give it (source=env and cfg= exactly) or,
    where they give none, source without env and cfg=-; dropped: a clause was dropped, or no call took
    the call settings; mismatch: a call shows other settings; no_log: no plan line; unverified: the
    clauses hold plan settings alone, which no plan line shows."""
    if dropped:
        return "dropped", dropped[0]
    if not lines:
        return "no_log", "no %s line" % TAG
    wants_call = any(k in c.settings for c in clauses for k in S.CALL_SETTINGS)
    wants_plan = any(k in c.settings for c in clauses for k in S.PLAN_SETTINGS)
    took = 0
    for n, f in enumerate(lines):
        values, given = C.resolve_call(clauses, call_of(f))
        layers = f.get("source", "").split("+")
        cfg = f.get("cfg", "-")
        if given:
            if "env" not in layers:
                return "dropped", "call %d: source=%s where the clauses give %s" % (
                    n, f.get("source"), C.describe_call_settings(values, given))
            want = C.describe_call_settings(values, given)
            if cfg != want:
                return "mismatch", "call %d: cfg=%s, the clauses give %s" % (n, cfg, want)
            took += 1
        elif "env" in layers or cfg != "-":
            return "mismatch", "call %d: source=%s cfg=%s where no clause gives a call setting" % (
                n, f.get("source"), cfg)
    if wants_call and not took:
        return "dropped", "no call matched the clause's filters"
    if wants_plan and not wants_call:
        return UNVERIFIED, "plan settings do not show on the plan line"
    return APPLIED, ""
