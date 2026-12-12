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
"""ALGO 4's settings, as the library's table has them (kSettings in
ntile_flat_parallel_config.cpp), and the text of their values.

A value is an int (integer settings), a float (real settings) or a choice
name.  The library parses a number in the C locale (a real setting whose
built-in is "auto" also takes "auto"), checks its range before any integer
conversion, and writes integers as %lld and reals as %g; format() writes them
the same way, so a candidate's text is the plan line's cfg= text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

CALL, PLAN, LIMIT = "call", "plan", "limit"
DECODE, PROMPT = "decode", "prompt"
PHASES = (DECODE, PROMPT)
DTYPES = ("bf16", "f16", "s8", "s4")
APIS = ("routed", "grouped")
ACTS = ("none", "silu", "gelu", "swiglu_oai")
# A call is decode when no expert has more rows than this (kDecodeMaxM).
DECODE_MAX_ROWS = 64

_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


@dataclass(frozen=True)
class Setting:
    name: str
    scope: str
    lo: float = 0.0
    hi: float = 0.0
    integer: bool = True
    choices: Tuple[str, ...] = ()
    # The built-in value, typed; for l2_frac the value its "auto" stands for.
    builtin: Any = None
    # The built-in value as the library's table writes it ("auto" for l2_frac).
    builtin_text: str = ""
    # The phases whose calls read a call setting (plan settings: both).
    phases: Tuple[str, ...] = ()
    # The dtypes whose plans read the setting.
    dtypes: Tuple[str, ...] = DTYPES
    meaning: str = ""

    @property
    def kind(self) -> str:
        return "choice" if self.choices else ("int" if self.integer else "real")

    def parse(self, text: str) -> Any:
        """The value of text; ValueError as the library refuses it ("takes no '<text>'")."""
        v = text.strip()
        if self.choices:
            if v not in self.choices:
                raise ValueError("%s takes no '%s'" % (self.name, v))
            return v
        if v == "auto" and self.builtin_text == "auto":
            return self.builtin
        if not _NUMBER.match(v):
            raise ValueError("%s takes no '%s'" % (self.name, v))
        d = float(v)
        if d < self.lo or d > self.hi or (self.integer and d != int(d)):
            raise ValueError("%s takes no '%s'" % (self.name, v))
        return int(d) if self.integer else d

    def format(self, v: Any) -> str:
        if self.choices:
            return str(v)
        if self.integer:
            return "%d" % int(v)
        return "%g" % float(v)

    def check(self, v: Any) -> Optional[str]:
        """Why v is not a value of this setting, or None."""
        if self.choices:
            return None if v in self.choices else "%s takes one of %s, not %r" % (
                self.name, "|".join(self.choices), v)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return "%s takes a number, not %r" % (self.name, v)
        if self.integer and v != int(v):
            return "%s takes an integer, not %r" % (self.name, v)
        if v < self.lo or v > self.hi:
            return "%s takes %s to %s, not %s" % (
                self.name, self.format(self.lo), self.format(self.hi), self.format(v))
        return None

    def normal(self, v: Any) -> Any:
        """v as parse() would give it (an int setting's 3.0 is 3)."""
        if self.choices:
            return v
        return int(v) if self.integer else float(v)


_BOTH = (DECODE, PROMPT)

SETTINGS: Tuple[Setting, ...] = (
    Setting("units", CALL, 1, 256, True, (), 2, "2", (DECODE,),
            meaning="units per thread a decode call's queue aims for"),
    Setting("prompt_units", CALL, 1, 256, True, (), 6, "6", (PROMPT,),
            meaning="units per thread a prompt call cuts each projection into"),
    Setting("sweep_rows", CALL, 1, 1 << 20, True, (), 64, "64", (PROMPT,),
            meaning="rows of the busiest expert above which units sweep L2-sized column chunks"),
    Setting("unit_order", CALL, choices=("auto", "queue", "own"), builtin="auto", builtin_text="auto",
            phases=(DECODE,), meaning="whether a decode call's threads run their own units first"),
    Setting("heavy_light", CALL, choices=("off", "on"), builtin="on", builtin_text="on", phases=(PROMPT,),
            meaning="whether a sweeping queue alternates heavy and light units"),
    Setting("share_mib", CALL, 0, 1 << 20, False, (), 4.0, "4", (DECODE,),
            meaning="weight MiB per thread from which a call that does not sweep shares its units"),
    Setting("share_chunks", CALL, 1, 1024, True, (), 4, "4", (DECODE,),
            meaning="the most chunks a shared unit is cut into"),
    Setting("share_min_steps", CALL, 1, 1024, True, (), 2, "2", (DECODE,),
            meaning="kernel calls a shared unit's chunk takes at least"),
    Setting("cost_wei_mult", CALL, 0, 1e6, False, (), 16.0, "16", _BOTH,
            meaning="weight term of a group's cost: rows + this times weight bytes per element"),
    Setting("chunk_rows", CALL, 0, 1 << 20, True, (), 64, "64", (PROMPT,),
            meaning="source rows a sweeping unit's L2 chunk leaves room for"),
    Setting("l2_frac", PLAN, 0.01, 1.0, False, (), 0.8, "auto", _BOTH,
            meaning="share of L2 a tile's weights may fill (auto: 0.8)"),
    Setting("subtile_rows", PLAN, 1, 1024, True, (), 16, "16", _BOTH,
            meaning="source rows a tile's L2 budget reserves beside its weights"),
    Setting("u8_src", PLAN, choices=("auto", "off", "on"), builtin="auto", builtin_text="auto", phases=_BOTH,
            dtypes=("s8",), meaning="DA8W8's kernels that read sources XOR-ed with 0x80 (s8 only)"),
    Setting("gather_rows", LIMIT, 1, 4096, True, (), 16, "16",
            meaning="rows a W13 unit copies at a time when it shares a run's gather"),
    Setting("wait_spins", LIMIT, 0, 1 << 24, True, (), 4096, "4096",
            meaning="pauses a waiting unit spends before it yields the core"),
    Setting("scratch_keep_mib", LIMIT, 0, 1 << 20, True, (), 1024, "1024",
            meaning="a calling thread's scratch above this many MiB is freed after a call"),
    Setting("call_sites", LIMIT, 1, 1 << 20, True, (), 1024, "1024",
            meaning="grouped call sites kept before they are all dropped"),
    Setting("warmed_pools", LIMIT, 1, 1 << 20, True, (), 4096, "4096",
            meaning="prepack-extras pool fingerprints kept before they are all dropped"),
)

BY_NAME: Dict[str, Setting] = {s.name: s for s in SETTINGS}
ORDER: Dict[str, int] = {s.name: i for i, s in enumerate(SETTINGS)}
CALL_SETTINGS = tuple(s.name for s in SETTINGS if s.scope == CALL)
PLAN_SETTINGS = tuple(s.name for s in SETTINGS if s.scope == PLAN)
LIMIT_SETTINGS = tuple(s.name for s in SETTINGS if s.scope == LIMIT)


def setting(name: str) -> Setting:
    try:
        return BY_NAME[name]
    except KeyError:
        raise ValueError("unknown setting '%s'" % name) from None


def ordered(config: Dict[str, Any]) -> Dict[str, Any]:
    """config in table order."""
    return {k: config[k] for k in sorted(config, key=lambda k: ORDER[k])}


def format_settings(config: Dict[str, Any]) -> str:
    """"name=value,..." in table order; "" for none."""
    return ",".join("%s=%s" % (k, BY_NAME[k].format(v)) for k, v in ordered(config).items())


def parse_settings(text: str) -> Dict[str, Any]:
    """The config of "name=value,..." (no scope check); ValueError on a bad item."""
    out: Dict[str, Any] = {}
    for item in filter(None, (t.strip() for t in text.split(","))):
        k, eq, v = item.partition("=")
        if not eq:
            raise ValueError("setting '%s' has no '='" % item)
        s = setting(k.strip())
        if s.name in out:
            raise ValueError("%s given twice" % s.name)
        out[s.name] = s.parse(v)
    return ordered(out)


def builtin_config(names: Optional[Tuple[str, ...]] = None) -> Dict[str, Any]:
    """Each setting of names (default: all) at its built-in value."""
    return {n: BY_NAME[n].builtin for n in (names or tuple(BY_NAME))}


def is_builtin(name: str, v: Any) -> bool:
    return BY_NAME[name].normal(v) == BY_NAME[name].builtin


def scope_of(config: Dict[str, Any]) -> str:
    """call, plan, mixed or "" (empty) for a candidate's settings; limits count as their own scope."""
    scopes = {BY_NAME[k].scope for k in config}
    if not scopes:
        return ""
    return scopes.pop() if len(scopes) == 1 else "mixed"


def split_scopes(config: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """(call, plan, limit) parts of config, each in table order."""
    parts: Dict[str, Dict[str, Any]] = {CALL: {}, PLAN: {}, LIMIT: {}}
    for k, v in ordered(config).items():
        parts[BY_NAME[k].scope][k] = v
    return parts[CALL], parts[PLAN], parts[LIMIT]
