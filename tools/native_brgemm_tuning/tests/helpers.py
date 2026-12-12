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
"""Shared test fixtures: the dumped schemas, the machines, shapes and plans of the rule tests, the check of a
family's cases against its plan fixture (LibraryPlans) and records of a fake session."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import os
import random
import sys
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import plan_cases  # noqa: E402
from native_brgemm_tuning import plan as PL  # noqa: E402
from native_brgemm_tuning.plan import families  # noqa: E402
from native_brgemm_tuning.plan.families import bf16 as bf16_family  # noqa: E402
from native_brgemm_tuning import schema as schema_mod  # noqa: E402
from native_brgemm_tuning.candidates import Candidate, parse_settings  # noqa: E402
from native_brgemm_tuning.problems import FORMATS, Problem  # noqa: E402

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
# status_t::isa_unsupported: the status of a call this machine's instruction sets cannot run.
ISA_UNSUPPORTED = -21

SCHEMA = schema_mod.load_schema()
# The machine the tests' plans are worked out for (8-core L3 domains of 32 MiB), whichever
# machine the schema fixture was dumped on.
UARCH = schema_mod.Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=32 << 20, family_l3_cores=8,
                         num_cores=32, l3_domain_cores=8)
# The fixture's machine, as the hardware blocks of a tuning file read it.
HW = SCHEMA.hw_match
# init's schema for the pod backends, which need one: the fixture stands in for a pod's dump.
MACHINE = ["--schema", schema_mod.FIXTURE]
# Written from the design: the schema of an older build, without the rule keys, the
# blocks schedule and hw_match.
DESIGN = schema_mod.load_schema(os.path.join(os.path.dirname(schema_mod.FIXTURE), "schema_design.json"))

# Every rule switch off: the core's and the family modules' switches.
RULES_OFF = ",".join(s + "=0" for s in PL.RULE_SWITCHES)

# The keys of the BF16 rules: the generic keys of the alias rule and the BF16 module's.
BF16_RULE_KEYS = ("bf16_alias", "bf16_alias_mr") + bf16_family.KEYS
BLOCKS_RULE_KEYS = ("blocks", "bf16_blocks_min_m", "int8_blocks_min_m")


def without_bf16_rules(s: schema_mod.Schema) -> schema_mod.Schema:
    """s as a build without BF16 tiles of 64 and 128 columns and without the
    rules bf16_alias and bf16_narrow_n (nor families that state row groups of any team)."""
    doc = dict(s.doc)
    keys = [dict(k, values=[16, 32]) if k["name"] == "nr" else k for k in doc["keys"]
            if k["name"] not in BF16_RULE_KEYS]
    kernels = [k for k in doc["kernels"] if k["kind"] != "bf16" or k["nr"] <= 32]
    families = [{k: v for k, v in f.items() if k != "row_groups_any_team"} for f in doc["families"]]
    return schema_mod.Schema(dict(doc, keys=keys, kernels=kernels, families=families),
                             s.source + " without the BF16 rules")


def without_superblocks(s: schema_mod.Schema) -> schema_mod.Schema:
    """s as a build of the traversal rule before BF16 row groups of any team (no bf16_superblock or
    sb_kib, and families that do not state row groups of any team)."""
    keys = [k for k in s.doc["keys"] if k["name"] not in ("bf16_superblock", "sb_kib")]
    families = [{k: v for k, v in f.items() if k != "row_groups_any_team"} for f in s.doc["families"]]
    return schema_mod.Schema(dict(s.doc, keys=keys, families=families), s.source + " without the superblocks")


def without_blocks(s: schema_mod.Schema) -> schema_mod.Schema:
    """s as a build without the blocks schedule, its nb and unit_tiles pins and its rule."""
    keys = [dict(k, values=[v for v in k["values"] if v != "blocks"]) if k["name"] == "schedule" else k
            for k in s.doc["keys"] if k["name"] not in ("nb", "unit_tiles") + BLOCKS_RULE_KEYS]
    return schema_mod.Schema(dict(s.doc, keys=keys), s.source + " without the blocks schedule")


def without_nb(s: schema_mod.Schema) -> schema_mod.Schema:
    """s as a build whose blocks schedule takes its unit in tiles only (unit_tiles), without nb."""
    keys = [k for k in s.doc["keys"] if k["name"] != "nb"]
    return schema_mod.Schema(dict(s.doc, keys=keys), s.source + " without nb")


def with_bf16_slab_tiles_only(s: schema_mod.Schema) -> schema_mod.Schema:
    """s as a build whose tiles of several slabs are BF16's only: no INT8, INT4, FP32 or F16 tile wider
    than 32 columns and no F16_PH tile wider than its tile of two blocks."""
    kernels = [k for k in s.doc["kernels"]
               if k["kind"] == "bf16" or k["nr"] <= (64 if k["kind"] == "f16_ph" else 32)]
    return schema_mod.Schema(dict(s.doc, kernels=kernels), s.source + " with BF16 tiles of slabs only")


def with_newer_key(s: schema_mod.Schema) -> schema_mod.Schema:
    """s with newer_pct, a key of a newer build that the plan mirror does not read."""
    newer = {"name": "newer_pct", "type": "int", "default": 50, "min": 0, "max": 100, "applies": "both",
             "int8_schemes": ["per_channel", "per_group"], "bits": "same", "kind": "param"}
    return schema_mod.Schema(dict(s.doc, keys=s.doc["keys"] + [newer]), s.source + " with a newer key")


# The accumulators of with_accel_family's engine, synthetic.
ACCEL_ROWS, ACCEL_ROW_BYTES = 5, 32


def with_accel_family(s: schema_mod.Schema) -> schema_mod.Schema:
    """s as a build whose tables hold a family of the accel engine, accel_bf16, on a machine that offers the
    engine: its route of the bf16 format computes the format's vec route (base 0), after it as the library's
    routes of another engine come after the vec ones, and its kernels run on grids of 3 x 2 and 1 x 4
    accumulators of ACCEL_ROWS rows of ACCEL_ROW_BYTES bytes."""
    doc = json.loads(json.dumps(s.doc))
    bf16 = next(f for f in doc["families"] if f["name"] == "bf16")
    doc["families"].append(dict(bf16, name="accel_bf16", engine="accel", acc="tiles", a_layout="panel",
                                accel_ops=["bf16"]))
    fmt = next(f for f in doc["formats"] if f["name"] == "bf16")
    fmt["routes"].append(dict(fmt["routes"][0], family="accel_bf16", base=0))
    for mt, nt in ((3, 2), (1, 4)):
        rows = ACCEL_ROWS * mt
        doc["kernels"].append({"kind": "accel_bf16", "nr": ACCEL_ROW_BYTES // 4 * nt, "mr_mask": (1 << rows) - 1,
                               "max_mr": rows, "k_unit": bf16["k_step"], "int8_schemes": [], "engine": "accel",
                               "tile_mt": mt, "tile_nt": nt})
    doc["hw"]["accel"] = dict(doc["hw"]["accel"], version=1, ops=["bf16"], tiles=6, tile_rows=ACCEL_ROWS,
                              row_bytes=ACCEL_ROW_BYTES, os_ready=True,
                              op_k=dict(doc["hw"]["accel"]["op_k"], bf16=bf16["k_step"]))
    return schema_mod.Schema(doc, s.source + " with an accel family")


def with_accel_int8_family(s: schema_mod.Schema) -> schema_mod.Schema:
    """s as a build whose tables hold an INT8 family of the accel engine, accel_int8, on a machine that offers the
    engine: a route of the s8 format for each of its vec routes (per channel, per group), with that route as its
    base, after the vec routes; the routes register their grids apart, the per-channel kernels on 3 x 2
    accumulators of ACCEL_ROWS rows of ACCEL_ROW_BYTES bytes and the per-group kernels on 1 x 4 only."""
    doc = json.loads(json.dumps(s.doc))
    int8 = next(f for f in doc["families"] if f["name"] == "int8")
    doc["families"].append(dict(int8, name="accel_int8", engine="accel", acc="tiles", a_layout="panel",
                                accel_ops=["int8"]))
    fmt = next(f for f in doc["formats"] if f["name"] == "s8")
    fmt["routes"] += [dict(r, family="accel_int8", base=i) for i, r in enumerate(fmt["routes"])]
    for scheme, mt, nt in (("per_channel", 3, 2), ("per_group", 1, 4)):
        rows = ACCEL_ROWS * mt
        doc["kernels"].append({"kind": "accel_int8", "nr": ACCEL_ROW_BYTES // 4 * nt, "mr_mask": (1 << rows) - 1,
                               "max_mr": rows, "k_unit": int8["k_step"], "int8_schemes": [scheme],
                               "engine": "accel", "tile_mt": mt, "tile_nt": nt})
    doc["hw"]["accel"] = dict(doc["hw"]["accel"], version=1, ops=["int8"], tiles=6, tile_rows=ACCEL_ROWS,
                              row_bytes=ACCEL_ROW_BYTES, os_ready=True,
                              op_k=dict(doc["hw"]["accel"]["op_k"], int8=int8["k_step"]))
    return schema_mod.Schema(doc, s.source + " with an accel INT8 family")


# The schemas of builds without those rules, nb or the other types' tiles of slabs, and of a newer build.
OLDER = without_bf16_rules(SCHEMA)
BEFORE_ANY_TEAM = without_superblocks(SCHEMA)
NO_BLOCKS = without_blocks(SCHEMA)
NO_NB = without_nb(SCHEMA)
BF16_SLABS = with_bf16_slab_tiles_only(SCHEMA)
NEWER = with_newer_key(SCHEMA)
ACCEL = with_accel_family(SCHEMA)
ACCEL_INT8 = with_accel_int8_family(SCHEMA)

# The cache hierarchies and shapes of the library's rule tests.
SMALL = schema_mod.Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=32 << 20, family_l3_cores=1,
                         l3_domain_cores=8)
LARGE = schema_mod.Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=128 << 20, family_l3_cores=1,
                         l3_domain_cores=32)
SHAPES = ((32, 64), (96, 4097), (256, 1536), (1024, 1000), (1536, 4096), (3072, 8192), (5120, 32768),
          (14336, 4096), (28672, 4096))
MS = (1, 7, 8, 12, 24, 32, 64, 65, 128, 193, 1031, 3077, 4096, 8192)
GRID = ("nr", "mr", "mb", "m_blocks", "n_tiles", "threads")
EVERY_RULE = RULES_OFF.replace("=0", "=1")
PASS = ("kc", "int8_pass_quads")
SCHEDULE = ("col_groups", "unit_tiles", "domain_threads")
# The cost model tests' names of the same hierarchies: 48 KiB L1d, 1 MiB L2, an L3 of 32 MiB per 8 cores or
# of 128 MiB per 32 cores.
DOMAINS8, DOMAINS32 = SMALL, LARGE
DOMAINS16 = schema_mod.Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=32 << 20, family_l3_cores=1,
                             l3_domain_cores=16)
BOTH = (DOMAINS8, DOMAINS32)


def builtin(p):
    return PL.builtin_plan(p, UARCH, SCHEMA)


def with_cfg(p, **cfg):
    return PL.heuristic_plan(p, UARCH, PL.params_from_config(cfg, SCHEMA), SCHEMA)


def rules_off(p, **cfg):
    return with_cfg(p, **dict(parse_settings(RULES_OFF, SCHEMA), **cfg))


def plan_of(text, p, uarch=SMALL, schema=SCHEMA):
    return PL.heuristic_plan(p, uarch, PL.params_from_config(parse_settings(text, schema), schema), schema)


def only(rule):
    """Every rule switch off but rule's."""
    return RULES_OFF.replace(rule + "=0", rule + "=1")


def changed_fields(a, b):
    return {f.name for f in dataclasses.fields(a) if getattr(a, f.name) != getattr(b, f.name)}


def params(text=""):
    return PL.params_from_config(parse_settings(text, SCHEMA) if text else {}, SCHEMA)


def plan(u, p, text=""):
    return PL.heuristic_plan(p, u, params(text), SCHEMA)


def bf16(m, n, k, threads=32):
    return Problem("bf16", m, n, k, threads=threads)


def int4(m, n, k, threads, gs, scale_bytes=2):
    return Problem("s4", m, n, k, threads=threads, group=gs, scale_bytes=scale_bytes)


def with_kernels(kind):
    """The fixture's schema as a build whose registry has (or lacks) the F16_PH kernels."""
    doc = dict(SCHEMA.doc)
    f16 = [k for k in doc["kernels"] if k["kind"] == "f16"]
    others = [k for k in doc["kernels"] if k["kind"] != "f16_ph"]
    if kind == "f16_ph":
        others += [dict(k, kind="f16_ph") for k in f16] + [dict(f16[-1], kind="f16_ph", nr=64)]
    return schema_mod.Schema(dict(doc, kernels=others), "%s with the %s kernels" % (SCHEMA.source, kind))


def fixture_schema(fx: Dict[str, Any]) -> schema_mod.Schema:
    """The schema of a set of a plan fixture: the fixture's with the kernel kinds of the machine that made the
    plans (the kernels of an f16 call follow the ISA)."""
    kernels = [k for k in SCHEMA.doc["kernels"] if k["kind"] in fx["kernels"]]
    return schema_mod.Schema(dict(SCHEMA.doc, kernels=kernels))


class FamilyTable:
    """The checks of a family module's table (a mixin of the TestTable of each family's tests): FAMILY, the
    module's name, and KEY_COUNT, the keys of its table."""

    FAMILY = ""
    KEY_COUNT = 0

    def test_its_keys(self):
        # The keys of the family's table, each read by the mirror, none of the core's table; its auto keys,
        # switches, search values and case keys are of its keys, and each value the search tries is legal.
        family = getattr(families, self.FAMILY)
        self.assertEqual(len(family.KEYS), self.KEY_COUNT)
        for k in family.KEYS:
            self.assertTrue(PL.mirrored(k), k)
            self.assertNotIn(k, PL.KEYS)
        keys = set(family.KEYS)
        self.assertLessEqual(set(family.AUTO) | set(family.SEARCH_VALUES), keys)
        self.assertLessEqual(set(family.SWITCHES), keys & set(PL.RULE_SWITCHES))
        self.assertLessEqual({k for entries in family.CASE_KEYS.values() for _, k, _ in entries}, keys)
        for k, values in family.SEARCH_VALUES.items():
            for v in [] if callable(values) else values:
                self.assertIsNone(SCHEMA.key(k).check(v), (k, v))


def ggml_twin_plans(test: Any, dtype: str, storage: str, keys: Dict[str, str], count: int = 400) -> int:
    """Checks that the mirror plans the first count cases of GGML format dtype of the GGML draw (those whose
    config parses) as the same cases of its storage format storage, each key of keys of the family renamed to the
    storage family's key of the same rule and the keys of the storage format's other families (those the family
    does not build on) left out, but for where the call quantizes its source: a GGML weight's calls before the tile
    region (Plan.int8_dq); the cases compared."""
    from native_brgemm_tuning.candidates import parse_settings
    family = plan_cases.family_of(dtype)
    siblings = {plan_cases.family_of(d) for d, f in plan_cases.FORMATS.items() if f.get("storage", d) == storage} \
        - {family} - set(plan_cases.FAMILY_MODULE[family].BUILDS_ON)
    others = {k for f in siblings for k in plan_cases.FAMILY_MODULE[f].KEYS}
    compared = 0
    for c in plan_cases.ggml_cases():
        if c.dtype != dtype:
            continue
        kept = ["%s=%s" % (keys.get(k, k), v) for k, v in c.settings().items() if k not in others]
        twin = c._replace(dtype=storage, cfg=",".join(kept) if c.cfg != "-" and kept else "-")
        try:
            cfg = parse_settings(c.cfg, SCHEMA) if c.cfg != "-" else {}
            twin_cfg = parse_settings(twin.cfg, SCHEMA) if twin.cfg != "-" else {}
        except ValueError:
            continue
        plans = []
        for case, settings in ((c, cfg), (twin, twin_cfg)):
            p = case.problem()
            q = plan_cases.heuristic_plan(p, case.uarch(), plan_cases.params_from_config(settings, SCHEMA), SCHEMA)
            plans.append((dataclasses.asdict(q), plan_cases.validate_plan(q, p, SCHEMA)))
        test.assertEqual(plans[0][0].pop("int8_dq"), "separate", c.line())
        plans[1][0].pop("int8_dq")
        test.assertEqual(plans[0], plans[1], c.line())
        compared += 1
        if compared == count:
            break
    return compared


class LibraryPlans:
    """The plan mirror against the library's plans for a family's cases of plan_cases.py (the random problems,
    machines and configs of its weight types): the mixin of a TestCase whose FAMILY names the family, checked against
    the family's fixture."""

    FAMILY = ""

    def family_plans(self, name):
        """(the fixture's set name, the family's cases of that set, their schema, the mirror's lines of them), the
        case counts checked against the set's."""
        fx = plan_cases.load_fixture(self.FAMILY)[name]
        cs = plan_cases.family_cases(plan_cases.set_cases(fx, name == "nb"), self.FAMILY)
        self.assertEqual(plan_cases.case_counts(cs, self.FAMILY), fx["cases"])
        schema = fixture_schema(fx)
        return fx, cs, schema, [plan_cases.tuner_line(c, schema) for c in cs]

    def check_digests(self, fx, lines, flag=""):
        got = plan_cases.digests(lines, fx["chunk"])
        bad = [i for i, (a, b) in enumerate(zip(got, fx["sha256"])) if a != b]
        self.assertEqual((len(got), bad), (len(fx["sha256"]), []),
                         "%s cases %s differ from the library (plan_cases.py compare%s <dump> shows the fields)" % (
                             self.FAMILY, ", ".join("%d-%d" % (i * fx["chunk"], (i + 1) * fx["chunk"] - 1)
                                                    for i in bad), flag))

    def test_plans_match_the_library(self):
        fx, cs, schema, lines = self.family_plans("main")
        # Tiles of slabs of the family's kernels are among the legal plans.
        wide = {x.split(" kind=")[1].split()[0] for x in lines
                if x.endswith("valid=1") and (" nr=64 " in x or " nr=128 " in x)}
        kinds = {schema.kind_of(d) for d in FORMATS if plan_cases.family_of(d) == self.FAMILY}
        self.assertEqual(wide, kinds)
        self.check_digests(fx, lines)

    def test_nb_plans_match_the_library(self):
        fx, cs, _, lines = self.family_plans("nb")
        self.assertTrue(all("nb" in c.settings() for c in cs))
        self.assertGreater(sum(" unit_tiles=0 " not in x and x != "BADCFG" for x in lines), len(cs) // 4)
        self.check_digests(fx, lines, " --nb")


def fake_cpu_tree(root: str, domains: int, cores: int, smt: int = 1, adjacent: bool = False) -> None:
    """A sysfs CPU tree (root: its /sys/devices/system/cpu) of domains L3 domains of cores cores each, smt
    siblings a core: the siblings of core k are k, k + all cores, ... or, adjacent, k * smt to k * smt + smt - 1."""
    total = domains * cores

    def cpus_of(k: int) -> List[int]:
        return [k * smt + s for s in range(smt)] if adjacent else [k + s * total for s in range(smt)]

    def text(cpus: List[int]) -> str:
        cpus = sorted(cpus)
        runs, start = [], cpus[0]
        for a, b in zip(cpus, cpus[1:] + [None]):
            if b != a + 1:
                runs.append("%d" % start if start == a else "%d-%d" % (start, a))
                start = b
        return ",".join(runs) + "\n"

    for k in range(total):
        domain = [c for j in range(k - k % cores, k - k % cores + cores) for c in cpus_of(j)]
        for c in cpus_of(k):
            d = os.path.join(root, "cpu%d" % c)
            os.makedirs(os.path.join(d, "topology"), exist_ok=True)
            with open(os.path.join(d, "topology", "thread_siblings_list"), "w") as f:
                f.write(text(cpus_of(k)))
            for i, (level, shared) in enumerate(((1, cpus_of(k)), (2, cpus_of(k)), (3, domain))):
                os.makedirs(os.path.join(d, "cache", "index%d" % i), exist_ok=True)
                with open(os.path.join(d, "cache", "index%d" % i, "level"), "w") as f:
                    f.write("%d\n" % level)
                with open(os.path.join(d, "cache", "index%d" % i, "shared_cpu_list"), "w") as f:
                    f.write(text(shared))


def strict_json(text: str) -> Any:
    """text parsed as the library's loader parses a tuning file: NaN and infinities are not JSON."""
    def refuse(name: str) -> Any:
        raise ValueError("%s is not a JSON number" % name)

    return json.loads(text, parse_constant=refuse)


def session_records(problems: Dict[str, Problem], batch: Dict[str, List[Candidate]],
                    ratio: Callable[[Problem, Candidate], float], session: str, phase: str = "search",
                    repeats: int = 2, noise: float = 0.0, seed: int = 0,
                    status: Optional[Callable[[Problem, Candidate], str]] = None) -> List[Dict[str, Any]]:
    """Probe and measure records of one session (A B .. B A per repeat), times = ratio x 1 ms."""
    rng = random.Random("%s/%s" % (seed, session))
    out: List[Dict[str, Any]] = []
    for k, cands in batch.items():
        p = problems[k]
        base = {"session": session, "phase": phase, "backend": "test", "pkey": k, "problem": p.to_dict()}
        out.append(dict(base, kind="probe", text="", status="applied", reason=""))
        for c in cands:
            out.append(dict(base, kind="probe", text=c.text, status=status(p, c) if status else "applied",
                            reason=""))
        for rep in range(repeats):
            seq = [None] + list(cands if rep % 2 == 0 else reversed(cands)) + [None]
            for c in seq:
                t = (ratio(p, c) if c is not None else 1.0) * math.exp(rng.gauss(0.0, noise))
                out.append(dict(base, kind="measure", text=c.text if c else "", time_ms=t, repeat=rep))
    return out
