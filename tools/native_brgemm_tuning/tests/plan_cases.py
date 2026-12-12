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
"""Random problems, machines and configs for checking the plan mirror (plan/) against the
library's planner, and the digests of the library's plans for them.

cases(seed, count) draws the same cases on every Python version.  A plan dump
of the library reads one case per line, "cfg l1d l2 l3 family_l3 dom wei scheme
N K M threads pack_nr group scale_bytes [cores]" (cfg: an override setting list, or -;
l3 0: no L3; wei: a format's name, bf16, s8, s4, f16 or f32; scheme: the INT8
scheme of a quantized weight of other than group scales only (s8); group and
scale_bytes: those of a weight of group scales only (s4), 0 otherwise; cores: the
physical cores the process runs on, 0 or absent where unknown, which only the cases of
the cores draw set: CORES_COUNT cases after the main draw in the cases and compare
commands of the main draw, which the fixtures leave out, the fixture command dropping
them from the end of such a dump), then the items of the machine model the case sets,
"name=value" each as ZENDNNL_MATMUL_NATIVE_UARCH takes them (none: the model's
defaults), builds the
problem of that call with make_native_problem (N not a multiple of 32 is
planned at its padded width) and prints, per line, the problem's N and the
plan of heuristic_plan(p, uarch, apply_native_config({},
parse_native_config(cfg))) with validate_native_plan's verdict, as plan_line()
writes it, or "BADCFG ..." for a config the parser rejects.  A case without a
config plans with the library's defaults, those of its schema (--schema); a
fraction of the cases sets every rule switch to 0, and another every cost-model
input.  --machine fixes the machine of every case.  An item of the machine
model that a family's rules read (its module's CASE_MODEL: int8_wide_dot of
the INT8 module) is drawn for the cases of that family, and of the families
that build on it, from the family's own stream, so that the cases of the
other families stay as they are.  The kernels of an f16 call
follow the registry, so the dump and the schema come from machines of one ISA.
Each family of weight types has a fixture, fixtures/plan_check_<family>.json
(FAMILIES: the kernels of the format's first route, an f16 weight's F16 and
F16_PH kernels one family), whose set "main" holds the SHA-256 of each chunk
of the lines of that family's cases, in the order of the draw, the counts of
their kinds of case and the kernel kinds of the schema given (--schema: the
dump machine's), which the test plans with: a fixture made on a machine
without every kernel kind checks no F16_PH plan; tuner_line() is the same line
from the mirror.  Every case of a draw is in the fixture of its weight type's
family, so a change of one family's plans rewrites that fixture only.

--nb draws the N block's cases instead (their own seed and count): every case
sets nb, half of them the blocks schedule, a quarter unit_tiles too (nb
replaces it), and a share the keys of an M = 1 call, most of them at M = 1,
for which the dump adds the call's GEMV fields.  The set "nb" of each fixture
holds their digests and kernel kinds the same way, from the F16 kernels (a
dump and schema made under ZENDNNL_MATMUL_NATIVE_F16_ACCUM=f32, or on a
machine without the F16_PH kernels), while the set "main" holds the F16_PH
kernels' plans: one set per f16 kernel family.

--domains draws the cases of other L3 domains instead (domain_cases: their own
seed and count): machines of L3 domains of 4, 6, 7 and 12 cores at teams of
whole domains, one thread either side of them, primes and any team up to 256,
half of those from M 2 with one or two of the values the search derives there
(col_groups, threads_cap, domain_threads, mb: value_choices).  Their cases
draw the items of the machine model as the other sets do, each family's from
its own stream.  No fixture holds them: compare them against a plan dump of
the library.

The keys the cases set and their values are the generic ones here and each
family's in its module (CASE_KEYS), each with its place in the draw; a key a
family adds later draws from the family's own stream, for the cases of the
family and of the families that build on it, so that the cases of the other
families stay as they are.  isolation checks that a change rewrote no fixture
of a family whose files did not change: every fixture that differs from the
commit where HEAD left --base is of a family whose files (FAMILY_FILES), or
the files of a family it builds on, changed too, unless a file of the core
did.  A change of the schema fixture counts for the families whose keys it
adds, removes or changes, or whose formats' entries it changes (their routes
and the fields the shared draw reads kept), alone, else for the core.

  plan_cases.py cases   [--nb | --domains] [--seed S] [--count N] [--machine M]       the dump's input
  plan_cases.py compare DUMP [--nb | --domains] [--seed S] [--count N] [--machine M] [--schema]
                                                    the mirror against a dump, field by field
  plan_cases.py fixture DUMP [--nb] [--seed S] [--count N] [--schema] [--out DIR]
                                                    the set of a dump in every family's fixture
  plan_cases.py isolation [--base REF] [--repo DIR] the fixtures a change rewrote, against its families
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from native_brgemm_tuning import schema as schema_mod  # noqa: E402
from native_brgemm_tuning.candidates import parse_settings, value_choices  # noqa: E402
from native_brgemm_tuning.plan import (  # noqa: E402
    FAMILY_MODULES, RULE_SWITCHES, Plan, any_team_build, gemv_kind, heuristic_plan, params_from_config, validate_plan)
from native_brgemm_tuning.problems import FORMATS, Problem, ggml_scheme  # noqa: E402

FIXTURES = os.path.dirname(schema_mod.FIXTURE)
# The families of the weight types, each with a fixture of its cases' plans: those of the formats, then those of
# the GGML formats, whose cases are a draw of their own (ggml_cases).
FAMILIES = ("bf16", "f32", "f16", "int8", "int4", "q4_0", "q8_0", "q4_k")
# The GGML formats (problems.py: each planned as its storage format by its family) and their families.
GGML_DTYPES = tuple(schema_mod.GGML_FAMILIES)
GGML_FAMILIES = tuple(schema_mod.GGML_FAMILIES.values())
# The sets of a fixture: the cases and the N block's cases.
SETS = ("main", "nb")
SEED = 20261023
COUNT = 50000
NB_SEED = 20261121
NB_COUNT = 20000
CORES_SEED = 20261204
CORES_COUNT = 5000
CHUNK = 1000
MASK64 = (1 << 64) - 1
# The cases of other L3 domains (--domains), which no fixture holds: their seed and count, the domains, and the
# primes among their teams.
DOMAINS_SEED = 20261204
DOMAINS_COUNT = 20000
# The cases of the GGML formats (ggml_cases): their seed and count, and those of their N block's cases.  The cases
# command appends them to the fixtures' draws (after the cores draw), and the fixture command writes them into the
# GGML families' fixtures.
GGML_SEED = 20261208
GGML_COUNT = 12000
GGML_NB_SEED = 20261209
GGML_NB_COUNT = 6000
DOMAINS = (4, 6, 7, 12)
PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 127,
          131, 191, 251)
# The keys whose values the search derives from the team and the L3 domain, which SEARCH_PCT percent of the cases
# of other L3 domains from M 2 set (one, or two in a third of them) to a value it offers on the case's machine.
SEARCH_KEYS = ("col_groups", "threads_cap", "domain_threads", "mb")
SEARCH_PCT = 50


def case_keys(table: str) -> Tuple[Tuple[str, List[str]], ...]:
    """The keys of a table of the draw ("rule", "cost" or "pin") and their values, in the order of the draw: the
    generic entries (GENERIC_CASE_KEYS) and those of the family modules (their CASE_KEYS) with a place, each entry
    (its place in the draw, the key, its values)."""
    entries = list(GENERIC_CASE_KEYS[table]) + [e for m in FAMILY_MODULES for e in m.CASE_KEYS.get(table, ())
                                                if e[0] is not None]
    return tuple((key, values) for _, key, values in sorted(entries, key=lambda e: e[0]))


# The family modules by family.
FAMILY_MODULE = {m.__name__.rsplit(".", 1)[1]: m for m in FAMILY_MODULES}


def added_keys(family: str) -> Dict[str, Tuple[Tuple[str, List[str]], ...]]:
    """The keys without a place in the draw (place None: a key added later) of family's CASE_KEYS, then of the
    CASE_KEYS of the families it builds on (BUILDS_ON), and their values, by table.  A case of the family draws
    them from the family's own stream (family_seed), after its other keys, so that no other family's cases
    change, and a key of a family reaches the cases of the families that read it too."""
    out: Dict[str, Tuple[Tuple[str, List[str]], ...]] = {}
    for owner in (family,) + tuple(FAMILY_MODULE[family].BUILDS_ON):
        for table, entries in FAMILY_MODULE[owner].CASE_KEYS.items():
            out[table] = out.get(table, ()) + tuple((key, values) for place, key, values in entries
                                                    if place is None)
    return out


def model_items(family: str) -> Tuple[Tuple[str, int, List[str]], ...]:
    """The items of the machine model the cases of family draw, (item, percent of the cases that set it, values
    in the grammar of ZENDNNL_MATMUL_NATIVE_UARCH) each: those of its module (CASE_MODEL), then of the families it
    builds on (BUILDS_ON).  A case of the family draws them from the family's own stream (family_seed), after its
    keys without a place, so that no other family's cases change."""
    return tuple(e for owner in (family,) + tuple(FAMILY_MODULE[family].BUILDS_ON)
                 for e in getattr(FAMILY_MODULE[owner], "CASE_MODEL", ()))


def flag_breaks(flags: Optional[Sequence[str]] = None) -> List[str]:
    """Where the flags of the machine model (flags; the dump's, schema.MODEL_FLAG_KEYS, when None) and the family
    modules disagree: a flag no module declares (FLAGS) or two do, a module's flag the dump lacks, and a flag no
    module's cases set (CASE_MODEL), whose rules the plan comparison would then never reach."""
    flags = tuple(schema_mod.MODEL_FLAG_KEYS if flags is None else flags)
    owners: Dict[str, List[str]] = {}
    for name, m in FAMILY_MODULE.items():
        for f in getattr(m, "FLAGS", ()):
            owners.setdefault(f, []).append(name)
    drawn = {item for m in FAMILY_MODULE.values() for item, _, _ in getattr(m, "CASE_MODEL", ())}
    out = []
    for f in flags:
        if f not in owners:
            out.append("flag %s: no family module declares it (FLAGS of the module of the type whose rules read it)"
                       % f)
        elif len(owners[f]) > 1:
            out.append("flag %s: declared by the modules %s, not by one" % (f, ", ".join(owners[f])))
        if f not in drawn:
            out.append("flag %s: no family module's cases set it (CASE_MODEL), so the plan comparison never reaches "
                       "the rules that read it" % f)
    for f, names in sorted(owners.items()):
        if f not in flags:
            out.append("flag %s of the module %s: not a flag of the dump (uarch_keys.flags of its tuning file)"
                       % (f, names[0]))
    return out


def family_seed(seed: int, family: str) -> int:
    """The seed of family's own stream of a draw of seed seed."""
    return seed ^ int.from_bytes(hashlib.sha256(family.encode("ascii")).digest()[:8], "little")


# The generic keys a case sets, by table of the draw: the rule keys, each set with the given percent chance, the
# cost model's inputs, each set with its own chance in the cases that vary them, and the pins; values in the
# override grammar.  The keys of the families' tables are in their modules.
GENERIC_CASE_KEYS = {"rule": (
    (0, "makespan", ["0", "1"]), (1, "l1_pass", ["0", "1"]), (2, "traffic_groups", ["0", "1"]),
    (3, "min_gain_pct", ["0", "1", "2", "5", "10", "20", "100"]), (4, "idle_pct", ["1", "5", "10", "25", "50", "100"]),
    (5, "l1_pct", ["1", "50", "75", "100", "133", "150", "200", "1000"]),
    (6, "l1_pass_max_mb", ["1", "24", "32", "64", "128", "192", "256", "8192"]),
    (7, "min_pass_k", ["2", "64", "128", "256", "512", "1024"]),
    (8, "bf16_alias", ["0", "1"]), (9, "bf16_alias_mr", ["1", "4", "6", "8", "12"]),
    (13, "blocks", ["0", "1"]), (14, "bf16_blocks_min_m", ["1", "256", "1024", "4096"]),
    (19, "cost_model", ["0", "1"]), (20, "cm_gain_pct", ["0", "2", "5", "20", "100"]),
), "cost": (
    (0, "cm_short_rows", ["1", "4", "6", "8", "10", "12"]), (1, "cm_fma_pipes", ["0", "1", "2", "4"]),
    (2, "cm_fma_lat", ["1", "4", "6", "12"]), (3, "cm_call_cycles", ["0", "200", "800", "4000"]),
    (4, "cm_tall_pct", ["-1", "0", "25", "50", "100"]), (5, "cm_l2_bytes", ["1", "8", "16", "64"]),
    (6, "cm_l3_cycles", ["0", "10", "40"]), (7, "cm_mem_cycles", ["0", "100", "424", "600", "849", "2400"]),
    (8, "cm_prefetch_kib", ["0", "4", "64"]), (9, "cm_overlap_pct", ["0", "20", "100"]),
    (10, "cm_reuse_pct", ["1", "50", "200", "1000"]), (11, "cm_stream_cycles", ["0", "424", "600", "849", "100000"]),
    (12, "cm_sync_tiles", ["0", "1", "5", "100"]), (13, "cm_group_slab_pct", ["1", "75", "100000"]),
    (14, "cm_group_l3_pct", ["1", "75", "100000"]), (15, "cm_group_skew_pct", ["100", "110", "200"]),
    (16, "cm_group_rows_pct", ["100", "115", "200"]), (17, "cm_drift_kib", ["0", "64", "2048", "4096", "65536"]),
    (18, "cm_pass_kib", ["0", "16", "128", "1024"]), (19, "cm_pass_calls", ["1", "2", "4", "16"]),
    (20, "cm_block_kib", ["0", "1024", "16384", "1073741824"]),
    (21, "cm_block_k", ["0", "1024", "2048", "4096", "1073741824"]),
), "pin": (
    (0, "nr", ["16", "32", "64", "128"]), (1, "mr", ["1", "4", "6", "7", "8", "12"]),
    (2, "mb", ["1", "7", "24", "100", "192", "768"]), (3, "kc", ["2", "64", "256", "1000"]),
    (4, "col_groups", ["0", "1", "2", "4", "8"]), (5, "threads_cap", ["1", "7", "24"]),
    (6, "min_tiles_per_thread", ["1", "2", "8"]), (7, "row_unit", ["1", "5", "8", "12", "48"]),
    (8, "tile_rows", ["1", "4", "6", "7"]), (9, "tall_rows", ["1", "8", "12"]),
    (10, "block_rows", ["24", "100", "192", "768"]), (11, "min_tile_cols", ["16", "32"]),
    (12, "row_split", ["0", "1"]), (13, "bf16_l2_pct", ["1", "50", "200"]), (14, "kc_split", ["budget", "equal"]),
    (15, "l3_pct", ["1", "100", "400"]), (16, "domain_threads", ["1", "2", "8", "16", "32"]),
    (21, "unit_tiles", ["1", "2", "3", "8", "4096"]),
)}
RULE_KEYS = case_keys("rule")
COST_KEYS = case_keys("cost")
PINS = case_keys("pin")
NB_VALUES = ["16", "48", "64", "128", "256", "4096"]
# The keys of an M = 1 call, their built-in values among them, drawn in the nb cases at M = 1 in
# GEMV_PCT percent of them (2 percent at other Ms), each key then with half a chance.
GEMV_KEYS = (("gemv", ["0", "1"]), ("gemv_blocks", ["1", "2", "3", "4"]),
             ("gemv_one_thread_pct", ["0", "1", "25", "100", "400", "1000"]))
GEMV_PCT = 60
# Weight types of the drawn cases and their percent shares; the group sizes of a weight of
# group scales only (0: one group over K).
DTYPE_SHARES = (("bf16", 34), ("s8", 26), ("s4", 22), ("f16", 12), ("f32", 6))
GROUP_SIZES = (0, 0, 32, 64, 128, 128, 256)
SCHEDULES = ("slice", "row_groups", "blocks")
# (N, K) of dense layers and lm_heads, and the Ms of the default M classes.
LAYERS = ((4096, 4096), (6144, 4096), (14336, 4096), (4096, 14336), (11008, 4096), (4096, 11008),
          (2048, 2048), (5120, 5120), (13824, 5120), (5120, 13824), (1536, 1536), (3072, 8192),
          (8192, 3072), (28672, 8192), (8192, 28672), (896, 896), (4864, 896), (896, 4864),
          (151936, 2048), (262144, 1536), (128256, 4096))
LAYER_MS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)


class Rng:
    """SplitMix64: the same draws on every Python version."""

    def __init__(self, seed: int):
        self.state = seed & MASK64

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def below(self, n: int) -> int:
        return self.next() % n

    def randint(self, lo: int, hi: int) -> int:
        return lo + self.below(hi - lo + 1)

    def choice(self, seq: Sequence[Any]) -> Any:
        return seq[self.below(len(seq))]

    def percent(self, p: int) -> bool:
        return self.below(100) < p


class Case(NamedTuple):
    cfg: str
    l1d: int
    l2: int
    l3: int
    family_l3: int
    dom: int
    dtype: str
    scheme: str
    n: int
    k: int
    m: int
    threads: int
    pack_nr: int
    group: int
    scale_bytes: int
    cores: int = 0
    # The items of the machine model the case sets, "name=value" each (none: the model's defaults).
    model: Tuple[str, ...] = ()

    def settings(self) -> Dict[str, str]:
        return dict(item.partition("=")[::2] for item in self.cfg.split(","))

    def rules_off(self) -> bool:
        """The case sets every rule switch to 0."""
        cfg = self.settings()
        return all(cfg.get(s) == "0" for s in RULE_SWITCHES)

    def costs_varied(self) -> bool:
        """The case sets a cost-model input."""
        return any(k in self.settings() for k, _ in COST_KEYS)

    def line(self) -> str:
        line = "%s %d %d %d %d %d %s %s %d %d %d %d %d %d %d" % self[:15]
        return " ".join((line + (" %d" % self.cores if self.cores > 0 else ""),) + self.model)

    def problem(self) -> Problem:
        fmt = FORMATS[self.dtype]
        if fmt["grouped"]:
            return Problem(self.dtype, self.m, self.n, self.k, threads=self.threads, pack_nr=self.pack_nr,
                           group=self.group, scale_bytes=self.scale_bytes)
        return Problem(self.dtype, self.m, self.n, self.k, threads=self.threads, pack_nr=self.pack_nr,
                       int8_scheme=self.scheme if fmt["quantized"] else "per_channel")

    def uarch(self, model: str = "") -> schema_mod.Uarch:
        """The machine of the case: its caches, L3 domain and physical cores over the compute model's values
        model (as ZENDNNL_MATMUL_NATIVE_UARCH gave them to the dump), then the items the case sets, as the dump
        applies them."""
        u = schema_mod.Uarch(l1d_bytes=self.l1d, l2_bytes=self.l2, l3_bytes=self.l3,
                             family_l3_cores=self.family_l3, l3_domain_cores=self.dom, physical_cores=self.cores)
        for items in (model, ",".join(self.model)):
            if items:
                u = u.with_overrides(items)
        return u


def random_config(rng: Rng, m: int, nb: bool = False, family: str = "", own: Optional[Rng] = None) -> str:
    """The settings of a case of M m: those of the shared draw rng and, with own (family's stream), the keys
    family added later (added_keys)."""
    roll = rng.below(100)
    if roll < 15 and not nb:
        return "-"
    cfg: Dict[str, str] = {}
    if roll < 45:
        cfg.update((s, "0") for s in RULE_SWITCHES)
    for key, values in RULE_KEYS:
        if rng.percent(15):
            cfg[key] = rng.choice(values)
    if rng.percent(10):
        cfg["decode_m"] = rng.choice(["0", "8", "128", "4096", str(m), str(m - 1)])
    costs = rng.percent(40)
    if costs:
        for key, values in COST_KEYS:
            if rng.percent(20):
                cfg[key] = rng.choice(values)
    for key, values in PINS:
        if rng.percent(5):
            cfg[key] = rng.choice(values)
    if nb:
        cfg["nb"] = rng.choice(NB_VALUES)
        if rng.percent(25):
            cfg["unit_tiles"] = rng.choice(dict(PINS)["unit_tiles"])
        if rng.percent(50):
            cfg["schedule"] = "blocks"
            cfg.pop("col_groups", None)
    if "col_groups" in cfg and rng.percent(50):
        cfg["schedule"] = "row_groups" if cfg["col_groups"] != "0" else "slice"
    elif rng.percent(6):
        cfg["schedule"] = rng.choice(SCHEDULES)
        cfg.pop("col_groups", None)
    if nb and rng.percent(GEMV_PCT if m == 1 else 2):
        for key, values in GEMV_KEYS:
            if rng.percent(50):
                cfg[key] = rng.choice(values)
    if own is not None:
        added = added_keys(family)
        for key, values in added.get("rule", ()):
            if own.percent(15):
                cfg[key] = own.choice(values)
        for key, values in added.get("cost", ()) if costs else ():
            if own.percent(20):
                cfg[key] = own.choice(values)
        for key, values in added.get("pin", ()):
            if own.percent(5):
                cfg[key] = own.choice(values)
    return ",".join("%s=%s" % kv for kv in cfg.items()) or "-"


def random_dtype(rng: Rng) -> str:
    roll = rng.below(100)
    for dtype, share in DTYPE_SHARES:
        if roll < share:
            return dtype
        roll -= share
    return DTYPE_SHARES[0][0]


# The fields of a format's entry in the schema fixture that random_case reads: how many values a case of the
# format takes from the shared draw, so a change of one moves the cases of every family.
DRAWN = ("grouped", "quantized")


def random_case(rng: Rng, machine: Optional[Tuple[Any, ...]] = None, nb: bool = False,
                streams: Optional[Dict[str, Rng]] = None) -> Case:
    """A case of the shared draw rng; streams: each family's own stream (family_seed), which only the keys a
    family added later and the items of the machine model its cases set (model_items) draw from.  machine
    (parse_machine) fixes the caches, the L3 domain and those items; one whose items are None fixes the caches and
    the L3 domain alone, and the case draws its items."""
    if rng.percent(30):
        n, k = rng.choice(LAYERS)
        m = rng.choice(LAYER_MS) if rng.percent(70) else rng.randint(1, 4096)
        threads = rng.choice([24, 32, 48, 64, 96, 128, 192, 256])
        pack = rng.choice([32, 32, 64])
    else:
        pack = rng.choice([32, 32, 32, 64])
        m = rng.choice([rng.randint(1, 16), rng.randint(17, 160), rng.randint(161, 2000), rng.randint(2001, 8192),
                        rng.randint(8193, 65536)])
        n = pack * rng.choice([1, 2, 3, rng.randint(1, 64), rng.randint(64, 2048)])
        k = rng.choice([1, 7, 64, rng.randint(1, 1024), rng.randint(1024, 32768)])
        threads = rng.choice([1, 8, 24, 32, 33, 64, rng.randint(1, 256)])
    # Any N: a share of the weights are not whole 32-column blocks, vocabulary projections among them.
    if rng.percent(15):
        n = rng.choice([rng.randint(1, 31), rng.randint(33, 4095), rng.randint(4097, 65536),
                        rng.choice([30522, 32005, 50257, 50265, 151937])])
    dtype = random_dtype(rng)
    fmt = FORMATS[dtype]
    scheme = "per_group" if fmt["grouped"] or (fmt["quantized"] and rng.percent(25)) else "per_channel"
    group = scale_bytes = 0
    if fmt["grouped"]:
        # The group size divides K; one group takes all of K.
        group = rng.choice(GROUP_SIZES)
        if group:
            k = group * max(1, k // group)
        else:
            group = k
        scale_bytes = rng.choice([2, 2, 4])
    l1d = rng.choice([32768, 49152])
    l2 = rng.choice([512 << 10, 1 << 20, 2 << 20])
    l3 = rng.choice([16 << 20, 32 << 20, 128 << 20]) if rng.percent(95) else 0
    family_l3 = rng.choice([1, 8])
    dom = rng.choice([0, 8, 16, 32])
    family = family_of(dtype)
    own = streams.get(family) if streams is not None else None
    cfg = random_config(rng, m, nb, family, own)
    model: Tuple[str, ...] = ()
    items: Optional[Tuple[str, ...]] = None
    if machine is not None:
        l1d, l2, l3, family_l3, dom, items = machine
    if items is not None:
        model = items
    elif own is not None:
        model = tuple("%s=%s" % (item, own.choice(values)) for item, pct, values in model_items(family)
                      if own.percent(pct))
    return Case(cfg, l1d, l2, l3, family_l3, dom, dtype, scheme, n, k, m, threads, pack, group, scale_bytes,
                model=model)


def cases(seed: int = SEED, count: int = COUNT,
          machine: Optional[Tuple[Any, ...]] = None, nb: bool = False) -> List[Case]:
    return list(_draw(seed, count, machine, nb))


@functools.lru_cache(maxsize=8)
def _draw(seed: int, count: int, machine: Optional[Tuple[Any, ...]], nb: bool) -> Tuple[Case, ...]:
    rng = Rng(seed)
    streams = {family: Rng(family_seed(seed, family)) for family in FAMILIES}
    return tuple(random_case(rng, machine, nb, streams) for _ in range(count))


@functools.lru_cache(maxsize=2)
def cores_cases(seed: int = CORES_SEED, count: int = CORES_COUNT) -> Tuple[Case, ...]:
    """The cores draw: cases of their own draw that each set the physical cores the process runs on, half the
    case's team rounded up (two threads a core), the team less one, a count up to the team or one from the team
    to twice it, so that the mirror check plans teams on shared cores and the physical cores' cap of the L2
    caches."""
    rng = Rng(seed)
    streams = {family: Rng(family_seed(seed, family)) for family in FAMILIES}
    out = []
    for _ in range(count):
        c = random_case(rng, None, False, streams)
        t = c.threads
        roll = rng.below(4)
        cores = ((t + 1) // 2 if roll == 0 else t - 1 if roll == 1
                 else rng.randint(1, t) if roll == 2 else rng.randint(t, 2 * t))
        out.append(c._replace(cores=max(1, cores)))
    return tuple(out)


def ggml_case(rng: Rng, nb: bool, streams: Dict[str, Rng]) -> Case:
    """A case of a GGML format, drawn as random_case draws a case but of a weight of a GGML format: K of whole
    blocks of the format, the format's groups and the bytes of its scales, and the scheme the library takes for
    the scales its unpack leaves (ggml_scheme: per channel for a Q8_0 weight of one block, which the dump takes
    from the library)."""
    if rng.percent(30):
        n, k = rng.choice(LAYERS)
        m = rng.choice(LAYER_MS) if rng.percent(70) else rng.randint(1, 4096)
        threads = rng.choice([24, 32, 48, 64, 96, 128, 192, 256])
        pack = rng.choice([32, 32, 64])
    else:
        pack = rng.choice([32, 32, 32, 64])
        m = rng.choice([rng.randint(1, 16), rng.randint(17, 160), rng.randint(161, 2000), rng.randint(2001, 8192),
                        rng.randint(8193, 65536)])
        n = pack * rng.choice([1, 2, 3, rng.randint(1, 64), rng.randint(64, 2048)])
        k = rng.choice([32, 64, rng.randint(1, 1024), rng.randint(1024, 32768)])
        threads = rng.choice([1, 8, 24, 32, 33, 64, rng.randint(1, 256)])
    if rng.percent(15):
        n = rng.choice([rng.randint(1, 31), rng.randint(33, 4095), rng.randint(4097, 65536),
                        rng.choice([30522, 32005, 50257, 50265, 151937])])
    dtype = rng.choice(GGML_DTYPES)
    fmt = FORMATS[dtype]
    block = fmt["block"]
    k = block * max(1, k // block)
    group, scale_bytes = fmt["group"], fmt["scale_bytes"][0]
    l1d = rng.choice([32768, 49152])
    l2 = rng.choice([512 << 10, 1 << 20, 2 << 20])
    l3 = rng.choice([16 << 20, 32 << 20, 128 << 20]) if rng.percent(95) else 0
    family_l3 = rng.choice([1, 8])
    dom = rng.choice([0, 8, 16, 32])
    family = family_of(dtype)
    return Case(random_config(rng, m, nb, family, streams.get(family)), l1d, l2, l3, family_l3, dom, dtype,
                ggml_scheme(dtype, k), n, k, m, threads, pack, group, scale_bytes)


@functools.lru_cache(maxsize=4)
def ggml_cases(seed: int = GGML_SEED, count: int = GGML_COUNT, nb: bool = False) -> Tuple[Case, ...]:
    """The cases of the GGML formats: a draw of its own, from seed, each family's keys added later from the
    family's own stream."""
    rng = Rng(seed)
    streams = {family: Rng(family_seed(seed, family)) for family in FAMILIES}
    return tuple(ggml_case(rng, nb, streams) for _ in range(count))


def set_cases(fx: Dict[str, Any], nb: bool) -> List[Case]:
    """The cases of a set of a fixture: of the GGML formats' draw for a set of a GGML family (draw "ggml"), else of
    the fixtures' draw."""
    if fx.get("draw") == "ggml":
        return list(ggml_cases(fx["seed"], fx["count"], nb))
    return cases(fx["seed"], fx["count"], nb=nb)


def draw_of(family: str, nb: bool = False) -> List[Case]:
    """The cases of the draw that holds family's cases: the GGML formats' (or their N block's) for a family of a GGML
    format, else the fixtures' (or the N block's)."""
    if family in GGML_FAMILIES:
        return list(ggml_cases(GGML_NB_SEED, GGML_NB_COUNT, True) if nb else ggml_cases())
    return cases(NB_SEED, NB_COUNT, nb=True) if nb else cases()


def fixture_dump(dump: Sequence[str], count: int) -> Sequence[str]:
    """The lines of the count cases of the main draw in dump: the dump without the cores draw's lines where it is
    the dump of the cases command of the main draw, which ends with them."""
    return dump[:count] if len(dump) == count + len(cores_cases()) else dump


def searched_config(c: Case, rng: Rng, schema: Any) -> Case:
    """c, or in SEARCH_PCT percent of the cases from M 2 c with one or two keys of SEARCH_KEYS set to a value the
    search offers on its team and machine (value_choices, on schema), drawn from rng; a col_groups drawn replaces
    the case's schedule, and half the time names the one it takes."""
    if c.m < 2 or not rng.percent(SEARCH_PCT):
        return c
    cfg = c.settings() if c.cfg != "-" else {}
    keys = [rng.choice(SEARCH_KEYS)]
    if rng.percent(33):
        keys.append(rng.choice(SEARCH_KEYS))
    p, u = c.problem(), c.uarch()
    for key in dict.fromkeys(keys):
        values = value_choices(key, p, schema, u)
        if not values:
            continue
        v = rng.choice(values)
        cfg[key] = schema.key(key).format(v)
        if key == "col_groups":
            cfg.pop("schedule", None)
            if rng.percent(50):
                cfg["schedule"] = "row_groups" if v else "slice"
    return c._replace(cfg=",".join("%s=%s" % kv for kv in cfg.items()) or "-")


def domain_cases(seed: int = DOMAINS_SEED, count: int = DOMAINS_COUNT) -> List[Case]:
    """Cases of machines of L3 domains of DOMAINS cores (those of cases() have 8, 16 or 32, or the family's), each
    at a team of whole domains or one thread either side of them, a prime, or any team up to 256; the problem,
    the config and the items of the machine model of each are drawn as cases() draws them (the items from the
    family's own stream: the machine of a case fixes its caches and L3 domain alone), and then in a share of them
    (searched_config, from a stream of its own, on the fixture's schema) the values the search derives on the
    case's team and domain."""
    rng = Rng(seed)
    streams = {family: Rng(family_seed(seed, family)) for family in FAMILIES}
    searched = Rng(family_seed(seed, "search"))
    schema = schema_mod.load_schema()
    out = []
    for _ in range(count):
        dom = rng.choice(DOMAINS)
        machine = (rng.choice([32768, 49152]), rng.choice([512 << 10, 1 << 20, 2 << 20]),
                   rng.choice([16 << 20, 32 << 20, 128 << 20]) if rng.percent(95) else 0, rng.choice([1, 8]), dom,
                   None)
        team = rng.choice([dom * rng.randint(1, 16) + rng.choice([-1, 0, 1]), rng.choice(PRIMES),
                           rng.randint(1, 256)])
        out.append(searched_config(random_case(rng, machine, False, streams)._replace(threads=max(1, team)),
                                   searched, schema))
    return out


def family_of(dtype: str) -> str:
    """The family whose fixture holds the cases of weight type dtype: a GGML format's family, else the kernels of
    its format's first route (an f16 weight's F16 and F16_PH kernels are one family)."""
    return FORMATS[dtype].get("family") or FORMATS[dtype]["routes"][0]["family"]


def family_cases(cs: Sequence[Case], family: str) -> List[Case]:
    """The cases of cs of family's weight types, in their order."""
    return [c for c in cs if family_of(c.dtype) == family]


def fixture_path(family: str, directory: str = FIXTURES) -> str:
    return os.path.join(directory, "plan_check_%s.json" % family)


def parse_machine(text: str) -> Tuple[Any, ...]:
    """"l1d,l2,l3,family_l3,dom[,item=value...]" in bytes and cores, then the items of the machine model every
    case sets, e.g. 49152,1048576,33554432,8,8 or 49152,1048576,134217728,8,32,int8_wide_dot=1: (l1d, l2, l3,
    family_l3, dom, the items)."""
    parts = text.split(",")
    try:
        v = [int(x) for x in parts[:5]]
        items = tuple(parts[5:])
        if len(v) != 5 or not all("=" in item for item in items):
            raise ValueError(text)
        schema_mod.Uarch(family_l3_cores=None).with_overrides(",".join(items))
    except (ValueError, schema_mod.SchemaError):
        raise ValueError("a machine is l1d,l2,l3,family_l3,dom[,item=value...]: %r" % text) from None
    return v[0], v[1], v[2], v[3], v[4], items


def plan_line(p: Problem, q: Plan, valid: bool, m1: bool = False, sb: bool = True, dq: bool = True) -> str:
    """The dump's line of plan q of p: the INT8 tile's fields for a plan of the INT8 tile (a quantized weight)
    only; with m1 (a config that names a key of an M = 1 call) the GEMV kernels of the call, whether it runs on
    the calling thread and on the GEMV kernels its threads and blocks per kernel call.  Without sb (a build
    before the superblocks, whose dump has no sb_blocks) the line has no sb_blocks, and without dq (a build
    before the quantization of the source in the tile region, dq_build) no dq."""
    int8 = (" rows=%d/%d cw=%d wide=%d u8=%d budget=%d quads=%d direct=%d dequant_bias=%d "
            "scheme=%s%s" % (
                q.int8_rows_nv1, q.int8_rows_nv2, q.int8_cw_mask, q.int8_wide_rows, q.int8_src_u8,
                q.int8_pass_budget, q.int8_pass_quads, q.int8_direct_store,
                q.int8_bias_in_dequant, q.int8_scheme, " dq=%s" % q.int8_dq if dq else "") if p.int8 else "")
    line = ("n=%d nr=%d mr=%d mb=%d m_blocks=%d n_tiles=%d kc=%d kind=%s threads=%d col_groups=%d unit_tiles=%d "
            "domain_threads=%d row_unit=%d traversal=%s%s scratch=%d%s copy_block=%d copy_par_min=%d valid=%d" % (
                p.plan_n, q.nr, q.mr, q.mb, q.m_blocks, q.n_tiles, q.kc, q.kind, q.threads, q.col_groups,
                q.unit_tiles, q.domain_threads, q.row_unit, q.traversal, " sb_blocks=%d" % q.sb_blocks if sb else "",
                q.scratch_floats, int8, q.copy_block, q.copy_par_min, valid))
    if m1:
        line += " gemv=%s one_thread=%d" % (gemv_kind(q, p), q.one_thread)
        if q.gemv:
            line += " gemv_threads=%d gemv_blocks=%d" % (q.gemv_threads, q.gemv_call_blocks)
    return line


def tuner_line(c: Case, schema: Any, model: str = "") -> str:
    """The dump's line for c, from the plan mirror and the tuner's config parser; model: the compute
    model's values (as ZENDNNL_MATMUL_NATIVE_UARCH gave them to the dump)."""
    try:
        cfg = parse_settings(c.cfg, schema) if c.cfg != "-" else {}
    except ValueError:
        return "BADCFG"
    p = c.problem()
    u = c.uarch(model)
    q = heuristic_plan(p, u, params_from_config(cfg, schema), schema)
    return plan_line(p, q, validate_plan(q, p, schema) is None, any(k in cfg for k, _ in GEMV_KEYS),
                     any_team_build(schema), dq_build(schema))


def dq_build(schema: Any) -> bool:
    """Whether the schema's build quantizes a source in the tile region (its key int8_dq_fuse), whose dump then
    names the mode of each INT8 plan (dq)."""
    return "int8_dq_fuse" in schema.key_map


def normalized(line: str) -> str:
    """A dump line as the digests take it: the parser's reason dropped."""
    line = line.strip()
    return "BADCFG" if line.startswith("BADCFG") else line


def digests(lines: Sequence[str], chunk: int = CHUNK) -> List[str]:
    out = []
    for i in range(0, len(lines), chunk):
        text = "".join(normalized(x) + "\n" for x in lines[i:i + chunk])
        out.append(hashlib.sha256(text.encode("ascii")).hexdigest())
    return out


def case_counts(cs: Sequence[Case], family: Optional[str] = None) -> Dict[str, int]:
    """Cases without a config, cases that set every rule switch to 0, cases that set a cost-model
    input, and the cases of each weight type (of family's)."""
    out = {"no_config": sum(c.cfg == "-" for c in cs), "rules_off": sum(c.rules_off() for c in cs),
           "cost_inputs": sum(c.costs_varied() for c in cs)}
    for dtype in [d for d, _ in DTYPE_SHARES] + list(GGML_DTYPES):
        if family is None or family_of(dtype) == family:
            out[dtype] = sum(c.dtype == dtype for c in cs)
    return out


def load_fixture(family: str, directory: str = FIXTURES) -> Dict[str, Any]:
    """The fixture of family: its sets, "main" and "nb"."""
    with open(fixture_path(family, directory), encoding="utf-8") as f:
        return json.load(f)


def write_fixtures(cs: Sequence[Case], dump: Sequence[str], schema: Any, seed: int, count: int, chunk: int,
                   nb: bool, directory: str = FIXTURES, families: Sequence[str] = FAMILIES,
                   draw: str = "") -> List[Tuple[str, int, bool]]:
    """Writes the set of a dump of the cases cs (main, or nb) into the fixture of each family of families in
    directory, the lines of the family's cases in their order, and keeps the fixture's other set: (family, cases,
    whether its bytes changed) per family.  draw names a draw other than the fixtures' (ggml)."""
    if len(dump) != len(cs):
        raise ValueError("%d dump lines for %d cases" % (len(dump), len(cs)))
    name = SETS[1] if nb else SETS[0]
    kernels = sorted({k["kind"] for k in schema.doc["kernels"]})
    done = []
    for family in families:
        lines = [x for c, x in zip(cs, dump) if family_of(c.dtype) == family]
        path = fixture_path(family, directory)
        old = ""
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                old = f.read()
        sets = json.loads(old) if old else {}
        sets[name] = {"seed": seed, "count": count, "chunk": chunk,
                      "cases": case_counts(family_cases(cs, family), family), "kernels": kernels,
                      "sha256": digests(lines, chunk)}
        if draw:
            sets[name] = dict({"draw": draw}, **sets[name])
        doc = {"origin": "plans of the library's planner for the %s cases of plan_cases.py (main) and of its "
                         "N block's cases (nb)" % family, "family": family}
        doc.update((s, sets[s]) for s in SETS if s in sets)
        text = json.dumps(doc, indent=1) + "\n"
        if text != old:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        done.append((family, len(lines), text != old))
    return done


# The files of each family by path in the repository (a path ending in / is a directory's, and a prefix of
# file names one): its planning module (with the builders of its rows of the family table, in its
# <type>_plan.hpp), the module of the weight format it plans (formats/<fmt>/: its descriptor and decode, or a
# GGML format's descriptor and the module of its storage format, whose descriptor plans its weights), its kernels
# (a GGML format's: those of its storage format) and its module of the tuner.  A change to them may change its fixture and those of the families that
# build on it (their modules' BUILDS_ON); a change to a file of the core (CORE_FILES) may change every fixture.
LIBRARY = "zendnnl/src/lowoha_operators/matmul/matmul_native/"
TUNER = "tools/native_brgemm_tuning/"
FAMILY_FILES = {
    "bf16": (LIBRARY + "brgemm/families/bf16/", LIBRARY + "formats/bf16/", LIBRARY + "brgemm/kernel/bf16/",
             LIBRARY + "brgemm/kernel/gemv/native_gemv_bf16.cpp", TUNER + "plan/families/bf16.py"),
    "f32": (LIBRARY + "brgemm/families/f32/", LIBRARY + "formats/f32/", LIBRARY + "brgemm/kernel/fp32/",
            LIBRARY + "brgemm/kernel/gemv/native_gemv_float.cpp", TUNER + "plan/families/f32.py"),
    "f16": (LIBRARY + "brgemm/families/f16/", LIBRARY + "formats/f16/", LIBRARY + "brgemm/kernel/f16/",
            LIBRARY + "brgemm/kernel/gemv/native_gemv_float.cpp", LIBRARY + "brgemm/kernel/gemv/native_gemv_f16_ph.cpp",
            TUNER + "plan/families/f16.py"),
    "int8": (LIBRARY + "brgemm/families/int8/", LIBRARY + "formats/s8/",
             LIBRARY + "brgemm/kernel/int8/native_int8_ukernel.", LIBRARY + "brgemm/kernel/gemv/native_gemv_int8.cpp",
             TUNER + "plan/families/int8.py"),
    "int4": (LIBRARY + "brgemm/families/int4/", LIBRARY + "formats/s4/",
             LIBRARY + "brgemm/kernel/int8/native_int4_ukernel.", TUNER + "plan/families/int4.py"),
    "q4_0": (LIBRARY + "brgemm/families/ggml/q4_0/", LIBRARY + "formats/ggml/q4_0/", LIBRARY + "formats/s4/",
             LIBRARY + "brgemm/kernel/int8/native_int4_ukernel.", TUNER + "plan/families/ggml/q4_0.py"),
    "q8_0": (LIBRARY + "brgemm/families/ggml/q8_0/", LIBRARY + "formats/ggml/q8_0/", LIBRARY + "formats/s8/",
             LIBRARY + "brgemm/kernel/int8/native_int8_ukernel.", LIBRARY + "brgemm/kernel/gemv/native_gemv_int8.cpp",
             TUNER + "plan/families/ggml/q8_0.py"),
    "q4_k": (LIBRARY + "brgemm/families/ggml/q4_k/", LIBRARY + "formats/ggml/q4_k/", LIBRARY + "formats/s4/",
             LIBRARY + "brgemm/kernel/int8/native_int4_ukernel.", TUNER + "plan/families/ggml/q4_k.py"),
}
# The schema fixture, whose change counts for the families whose keys or formats' entries (but for their routes
# and DRAWN fields) it changes alone (schema_parts).
SCHEMA_FIXTURE = TUNER + "fixtures/schema_dump.json"
# The files of the core, which plans read besides the families' files: on the library side the planner, the
# kernels and their registry, the modules' shared files, the shared code, the registry of the weight formats,
# the header of their decodes and the decode they specialize, and the headers outside them that the planning
# code includes (test_isolation checks the closure of its includes), and every build file (core_file); on the
# tuner side the modules the cases and the plan mirror load (test_isolation checks them), the plan dump, the
# refresh and the schema fixture.  No other file of the library or the tuner (the execution, the tuner's
# commands, backends, A/B gate and replay, its tests, tuning files and plan fixtures) and no document changes a
# plan.
CORE_FILES = (LIBRARY + "brgemm/planner/", LIBRARY + "brgemm/kernel/", LIBRARY + "brgemm/families/",
              LIBRARY + "common/", LIBRARY + "formats/native_formats.hpp", LIBRARY + "formats/native_decodes.hpp",
              LIBRARY + "formats/ggml/native_ggml_formats.hpp", LIBRARY + "native_layout_policy.",
              LIBRARY + "brgemm/looper/native_exec_traits.hpp", LIBRARY + "brgemm/looper/native_family_traits.hpp",
              TUNER + "__init__.py", TUNER + "plan/", TUNER + "cost/", TUNER + "schema.py", TUNER + "problems.py",
              TUNER + "candidates.py", TUNER + "tests/plan_cases.py", TUNER + "plan_dump/",
              TUNER + "refresh_fixtures.sh", SCHEMA_FIXTURE)


def core_file(path: str) -> bool:
    """Whether a path of the repository is a file of the core: in CORE_FILES, or a build file of the library."""
    return path.startswith(CORE_FILES) or (path.startswith(LIBRARY) and path.endswith("CMakeLists.txt"))


def schema_parts(old: str, new: str) -> Tuple[bool, List[str]]:
    """(whether the change of the schema fixture from text old to text new is the core's, the families whose keys
    it adds, removes or changes, or whose formats' entries it changes): a change of keys of the family modules'
    KEYS, or of the entry of a format whose routes and DRAWN fields it keeps (the family of its first route,
    which plans it), alone is theirs; any other change (another key, the order of the keys it keeps, a format's
    routes or the fields random_case reads, which move the cases of every family in the shared draw, the set or
    order of the formats, the kernels, the machine's terms, the plan line) is the core's."""
    try:
        a, b = (json.loads(t) if t else {} for t in (old, new))
    except ValueError:
        return True, []
    owner = {k: f for f in FAMILIES for k in FAMILY_MODULE[f].KEYS}
    keys_a = {k["name"]: k for k in a.get("keys", [])}
    keys_b = {k["name"]: k for k in b.get("keys", [])}
    changed = {n for n in set(keys_a) | set(keys_b) if keys_a.get(n) != keys_b.get(n)}
    formats_a = {f["name"]: f for f in a.get("formats", [])}
    formats_b = {f["name"]: f for f in b.get("formats", [])}
    planner = {n: f["routes"][0]["family"] for n, f in formats_b.items()
               if list(formats_a) == list(formats_b) and f != formats_a[n] and f.get("routes")
               and f["routes"] == formats_a[n].get("routes") and f["routes"][0]["family"] in FAMILIES
               and all(f.get(k) == formats_a[n].get(k) for k in DRAWN)}

    def rest(d: Dict[str, Any]) -> Dict[str, Any]:
        return dict(d, keys=[k for k in d.get("keys", []) if k["name"] not in changed],
                    formats=[f for f in d.get("formats", []) if f["name"] not in planner])

    core = rest(a) != rest(b) or any(n not in owner for n in changed)
    return core, sorted({owner[n] for n in changed if n in owner} | set(planner.values()), key=FAMILIES.index)


def changed_parts(paths: Sequence[str], schema: Optional[Tuple[str, str]] = None
                  ) -> Tuple[bool, List[str], List[str]]:
    """(whether a file of the core changed, the families whose files changed, the families whose fixture changed)
    of the changed paths of the repository; schema, the texts of the schema fixture before and after where it
    changed (schema_parts), without which its change is the core's."""
    core, families, fixtures = False, set(), set()
    for path in paths:
        if path.endswith(".md"):
            continue
        if path == SCHEMA_FIXTURE and schema is not None:
            schema_core, owners = schema_parts(*schema)
            core = core or schema_core
            families.update(owners)
            continue
        fixture = [f for f in FAMILIES if path == TUNER + "fixtures/plan_check_%s.json" % f]
        owners = [f for f in FAMILIES if any(path.startswith(prefix) for prefix in FAMILY_FILES[f])]
        fixtures.update(fixture)
        families.update(owners)
        if not owners and core_file(path):
            core = True
    return core, sorted(families, key=FAMILIES.index), sorted(fixtures, key=FAMILIES.index)


def isolation_breaks(paths: Sequence[str], schema: Optional[Tuple[str, str]] = None) -> List[str]:
    """The families whose fixture changed among the changed paths of the repository although no file of theirs,
    of the families they build on, or of the core did: fixture isolation holds where there is none."""
    core, families, fixtures = changed_parts(paths, schema)
    if core:
        return []
    return [f for f in fixtures if not ({f} | set(FAMILY_MODULE[f].BUILDS_ON)) & set(families)]


def _git(repo: str, *args: str) -> str:
    return subprocess.run(["git", "-C", repo] + list(args), check=True, capture_output=True, text=True).stdout


def changed_since(repo: str, base: str) -> Tuple[List[str], Optional[Tuple[str, str]]]:
    """The paths, from the top of the repository of directory repo, that differ in its work tree from the commit
    where HEAD left base (a renamed file by both its paths), the files git does not track and does not ignore
    among them; and the schema fixture's texts at that commit and in the work tree where it differs."""
    top = _git(repo, "rev-parse", "--show-toplevel").strip()
    fork = _git(top, "merge-base", base, "HEAD").strip()
    untracked = _git(top, "ls-files", "--others", "--exclude-standard").split()
    paths = sorted(set(_git(top, "diff", "--no-renames", "--name-only", fork).split() + untracked))
    if SCHEMA_FIXTURE not in paths:
        return paths, None
    known = _git(top, "ls-tree", "--name-only", fork, "--", SCHEMA_FIXTURE).strip()
    old = _git(top, "show", "%s:%s" % (fork, SCHEMA_FIXTURE)) if known else ""
    path = os.path.join(top, SCHEMA_FIXTURE)
    new = ""
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            new = f.read()
    return paths, (old, new)


def _fields(line: str) -> Dict[str, str]:
    return dict(t.partition("=")[::2] for t in normalized(line).split())


def compare(cs: Sequence[Case], dump: Sequence[str], schema: Any, model: str = "") -> Tuple[int, List[str]]:
    """(mismatched cases, the first few as text) of the plan mirror against a dump's lines."""
    if len(dump) != len(cs):
        raise ValueError("%d dump lines for %d cases" % (len(dump), len(cs)))
    bad = 0
    shown: List[str] = []
    for c, lib in zip(cs, dump):
        mine = tuner_line(c, schema, model)
        if normalized(lib) == mine:
            continue
        bad += 1
        if len(shown) < 10:
            a, b = _fields(lib), _fields(mine)
            diff = ["%s lib %s tuner %s" % (k, a.get(k), b.get(k))
                    for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
            shown.append("%s: %s" % (c.line(), ", ".join(diff)))
    return bad, shown


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("cases", "compare", "fixture", "isolation"))
    ap.add_argument("dump", nargs="?", help="the plan dump's output for the cases")
    ap.add_argument("--nb", action="store_true", help="the N block's cases")
    ap.add_argument("--domains", action="store_true",
                    help="the cases of L3 domains of %s cores (domain_cases), which no fixture holds"
                    % ", ".join(map(str, DOMAINS)))
    ap.add_argument("--seed", type=int, help="default %d, %d with --nb, %d with --domains" % (
        SEED, NB_SEED, DOMAINS_SEED))
    ap.add_argument("--count", type=int, help="default %d, %d with --nb, %d with --domains" % (
        COUNT, NB_COUNT, DOMAINS_COUNT))
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--schema", help="schema of the library (default: the fixture)")
    ap.add_argument("--machine", help="l1d,l2,l3,family_l3,dom[,item=value...] of every case: the caches, the L3 "
                    "domain and the items of the machine model (default: drawn per case)")
    ap.add_argument("--uarch", default="", help="compare: the compute model of every case, as the dump's "
                    "ZENDNNL_MATMUL_NATIVE_UARCH (default: the class default)")
    ap.add_argument("--out", help="fixture: the directory of the fixtures (default: fixtures/)")
    ap.add_argument("--base", help="isolation: the commit the changes are of (default: origin/main)")
    ap.add_argument("--repo", help="isolation: the repository (default: this one)")
    a = ap.parse_args(argv)
    if a.machine and a.command == "fixture":
        ap.error("the fixture's cases draw their machines")
    if a.domains and (a.nb or a.machine or a.command not in ("cases", "compare")):
        ap.error("--domains draws machines of its own, without nb, for cases and compare")
    if a.uarch and a.command != "compare":
        ap.error("--uarch is compare's")
    if a.out and a.command != "fixture":
        ap.error("--out is fixture's")
    if (a.base or a.repo) and a.command != "isolation":
        ap.error("--base and --repo are isolation's")
    if a.command == "isolation":
        repo = a.repo or os.path.dirname(os.path.abspath(__file__))
        try:
            paths, schema = changed_since(repo, a.base or "origin/main")
        except subprocess.CalledProcessError as e:
            ap.exit(2, "isolation: git %s failed: %s\n" % (" ".join(e.cmd[3:]), (e.stderr or "").strip()))
        except OSError as e:
            ap.exit(2, "isolation: git: %s\n" % e)
        core, families, fixtures = changed_parts(paths, schema)
        print("%d files changed: the core's %s; of the families %s; their fixtures %s" % (
            len(paths), "too" if core else "not", ", ".join(families) or "none", ", ".join(fixtures) or "none"))
        breaks = isolation_breaks(paths, schema)
        for f in breaks:
            print("%s changed, but no file of %s, of a family it builds on or of the core did" % (
                os.path.basename(fixture_path(f)), f))
        print("fixture isolation %s" % ("broken" if breaks else "holds"))
        return 1 if breaks else 0
    seed = a.seed if a.seed is not None else (NB_SEED if a.nb else DOMAINS_SEED if a.domains else SEED)
    count = a.count if a.count is not None else (NB_COUNT if a.nb else DOMAINS_COUNT if a.domains else COUNT)
    cs = domain_cases(seed, count) if a.domains else cases(seed, count, parse_machine(a.machine) if a.machine else None,
                                                           a.nb)
    main_draw = not a.nb and not a.domains and a.machine is None and a.seed is None and a.count is None
    nb_draw = a.nb and a.machine is None and a.seed is None and a.count is None
    # The GGML formats' cases follow the fixtures' draws (after the cores draw of the main one).
    ggml = list(ggml_cases(GGML_NB_SEED, GGML_NB_COUNT, True) if a.nb else ggml_cases()) \
        if main_draw or nb_draw else []
    if a.command in ("cases", "compare") and main_draw:
        cs = cs + list(cores_cases())
    if a.command in ("cases", "compare"):
        cs = cs + ggml
    if a.command == "cases":
        sys.stdout.write("".join(c.line() + "\n" for c in cs))
        return 0
    if not a.dump:
        ap.error("%s needs the dump's output" % a.command)
    with open(a.dump, encoding="utf-8") as f:
        dump = [x for x in f.read().splitlines() if x.strip()]
    ggml_dump: List[str] = []
    if a.command == "fixture" and ggml:
        if len(dump) < len(ggml):
            raise SystemExit("the dump holds %d lines, fewer than the %d GGML cases" % (len(dump), len(ggml)))
        dump, ggml_dump = dump[:len(dump) - len(ggml)], dump[len(dump) - len(ggml):]
    if a.command == "fixture" and main_draw:
        dump = fixture_dump(dump, len(cs))
    schema = schema_mod.load_schema(a.schema)
    counts = case_counts(cs)
    if a.command == "compare":
        bad, shown = compare(cs, dump, schema, a.uarch)
        for s in shown:
            print(s)
        blocks = sum(" unit_tiles=0 " not in normalized(x) and normalized(x) != "BADCFG" for x in dump)
        print("cases %d: %d without a config, %d with every rule off, %d plans of the blocks schedule; "
              "mismatches %d" % (len(cs), counts["no_config"], counts["rules_off"], blocks, bad))
        return 1 if bad else 0
    out = a.out or FIXTURES
    written = write_fixtures(cs, dump, schema, seed, count, a.chunk, a.nb, out,
                             [f for f in FAMILIES if f not in GGML_FAMILIES])
    if ggml:
        written += write_fixtures(ggml, ggml_dump, schema, GGML_NB_SEED if a.nb else GGML_SEED,
                                  GGML_NB_COUNT if a.nb else GGML_COUNT, a.chunk, a.nb, out, GGML_FAMILIES, "ggml")
    for family, n, changed in written:
        print("%s: %s set, %d cases, %s" % (os.path.basename(fixture_path(family, out)),
                                            SETS[1] if a.nb else SETS[0], n, "rewritten" if changed else "unchanged"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
